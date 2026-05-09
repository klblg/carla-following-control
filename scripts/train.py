from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import MPCConfig, ModelConfig, TrainConfig, save_json, dataclass_to_dict
from src.data import FollowingDataset, make_splits
from src.losses import compute_losses
from src.metrics import batch_metrics, average_metric_dict
from src.models import AdaptiveSmoothFollower
from src.utils import set_seed, get_device, move_batch_to_device, ensure_dir, setup_logger, log_cuda_info


def parse_args():
    p = argparse.ArgumentParser(description="Train adaptive smooth following controller.")

    p.add_argument("--processed", type=str, default="outputs/processed/following_samples.npz")
    p.add_argument("--out", type=str, default="outputs/exp_adaptive_smooth")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--hidden", type=int, default=96)
    p.add_argument("--lstm-layers", type=int, default=1)

    # Predictor remains 10 s / 200 steps.
    p.add_argument("--horizon", type=int, default=200)
    p.add_argument("--future-seconds", type=float, default=10.0)

    # MPC becomes 1 s / 20 steps.
    p.add_argument("--mpc-horizon", type=int, default=20)
    p.add_argument("--mpc-seconds", type=float, default=1.0)
    p.add_argument("--mpc-dt", type=float, default=None)

    p.add_argument("--pgd-iters", type=int, default=16)
    p.add_argument("--pgd-step", type=float, default=0.035)
    p.add_argument("--val-seed", type=int, default=3)
    p.add_argument("--limit-samples", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=0)

    p.add_argument("--use-gt-vp", action="store_true")
    p.add_argument("--fixed-weights", type=str, default=None)
    p.add_argument("--predictor-ckpt", type=str, default=None)
    p.add_argument("--freeze-predictor", action="store_true")

    p.add_argument("--num-threads", type=int, default=1)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--no-progress", action="store_true")

    return p.parse_args()


def run_epoch(
    model,
    loader,
    optimizer,
    train_cfg: TrainConfig,
    mpc_cfg: MPCConfig,
    device,
    train: bool,
    epoch: int,
    total_epochs: int,
    logger,
    log_every: int,
    no_progress: bool,
) -> Dict[str, float]:
    model.train(train)

    losses = []
    metrics = []
    mode = "train" if train else "val"
    start = time.time()

    iterator = tqdm(
        loader,
        desc=f"{mode} E{epoch:03d}/{total_epochs:03d}",
        dynamic_ncols=True,
        leave=False,
        disable=no_progress,
    )

    for step, batch in enumerate(iterator, start=1):
        batch = move_batch_to_device(batch, device)

        if train:
            optimizer.zero_grad(set_to_none=True)

        out = model(batch)
        loss_dict = compute_losses(out, batch, train_cfg, mpc_cfg)

        if train:
            loss_dict["loss"].backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
            optimizer.step()
        else:
            grad_norm = torch.tensor(0.0)

        loss_row = {k: float(v.detach().cpu()) for k, v in loss_dict.items()}
        metric_row = batch_metrics(out, batch)

        losses.append(loss_row)
        metrics.append(metric_row)

        iterator.set_postfix(
            loss=f"{loss_row['loss']:.4f}",
            acc_rmse=f"{metric_row['acc_rmse']:.3f}",
            vp_rmse=f"{metric_row['vp_rmse']:.3f}",
        )

        if log_every and (step == 1 or step % log_every == 0 or step == len(loader)):
            if train:
                logger.info(
                    "%s epoch=%03d/%03d step=%04d/%04d loss=%.6f acc_rmse=%.4f vp_rmse=%.4f min_gap=%.3f v_pref=%.3f grad_norm=%.3f",
                    mode,
                    epoch,
                    total_epochs,
                    step,
                    len(loader),
                    loss_row["loss"],
                    metric_row["acc_rmse"],
                    metric_row["vp_rmse"],
                    metric_row["min_gap"],
                    metric_row["mean_v_pref"],
                    float(grad_norm.detach().cpu()),
                )
            else:
                logger.info(
                    "%s epoch=%03d/%03d step=%04d/%04d loss=%.6f acc_rmse=%.4f vp_rmse=%.4f min_gap=%.3f v_pref=%.3f",
                    mode,
                    epoch,
                    total_epochs,
                    step,
                    len(loader),
                    loss_row["loss"],
                    metric_row["acc_rmse"],
                    metric_row["vp_rmse"],
                    metric_row["min_gap"],
                    metric_row["mean_v_pref"],
                )

    avg_loss = average_metric_dict(losses)
    avg_metrics = average_metric_dict(metrics)
    out = {**avg_loss, **avg_metrics}

    logger.info(
        "%s epoch=%03d finished in %.1fs | loss=%.6f acc_rmse=%.4f vp_rmse=%.4f delta_a_rms=%.4f min_gap=%.3f safety_violation=%.6f weights=%s",
        mode,
        epoch,
        time.time() - start,
        out["loss"],
        out["acc_rmse"],
        out["vp_rmse"],
        out["delta_a_rms"],
        out["min_gap"],
        out["safety_violation_mean"],
        np.round(out["mean_weights_wv_wa_wdeltaa_wf"], 4).tolist(),
    )

    return out


def main():
    args = parse_args()

    torch.set_num_threads(args.num_threads)
    try:
        torch.set_num_interop_threads(max(1, args.num_threads))
    except RuntimeError:
        pass

    set_seed(42)

    out_dir = ensure_dir(args.out)
    ckpt_dir = ensure_dir(out_dir / "checkpoints")

    logger = setup_logger(out_dir, name="train", filename="train.log")
    device = get_device(args.device)

    log_cuda_info(logger, device)
    logger.info("args=%s", vars(args))

    npz_path = Path(args.processed)
    splits = make_splits(npz_path, val_seed=args.val_seed)

    train_idx, val_idx = splits["train"], splits["val"]

    if args.limit_samples is not None:
        train_idx = train_idx[: args.limit_samples]
        val_idx = val_idx[: max(1, args.limit_samples // 4)]

    train_ds = FollowingDataset(npz_path, train_idx)
    val_ds = FollowingDataset(npz_path, val_idx)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False,
    )

    logger.info("processed=%s", npz_path)
    logger.info("train_samples=%d val_samples=%d", len(train_ds), len(val_ds))
    logger.info("train_batches=%d val_batches=%d batch_size=%d", len(train_loader), len(val_loader), args.batch_size)

    logger.info(
        "data shapes: past_v_m=%s vp_ref=%s a_ref=%s state=%s",
        train_ds.data["past_v_m"].shape,
        train_ds.data["vp_ref"].shape,
        train_ds.data["a_ref"].shape,
        train_ds.data["state"].shape,
    )

    pred_dt = args.future_seconds / args.horizon
    mpc_dt = args.mpc_seconds / args.mpc_horizon if args.mpc_dt is None else args.mpc_dt

    mpc_cfg = MPCConfig(
        horizon=args.mpc_horizon,
        dt=mpc_dt,
        pgd_iters=args.pgd_iters,
        pgd_step=args.pgd_step,
    )

    if train_ds.data["vp_ref"].shape[1] != args.horizon + 1:
        raise ValueError(
            f"vp_ref shape mismatch: vp_ref={train_ds.data['vp_ref'].shape[1]}, "
            f"but predictor --horizon={args.horizon}. "
            f"Your processed data should be 10s / 200 steps."
        )

    if train_ds.data["a_ref"].shape[1] < args.mpc_horizon:
        raise ValueError(
            f"a_ref shape mismatch: a_ref={train_ds.data['a_ref'].shape[1]}, "
            f"but --mpc-horizon={args.mpc_horizon}."
        )

    if args.mpc_horizon > args.horizon:
        raise ValueError(
            f"--mpc-horizon ({args.mpc_horizon}) must be <= --horizon ({args.horizon})."
        )

    logger.info(
        "predictor horizon=%.2fs steps=%d pred_dt=%.3fs | MPC rolling horizon=%.2fs steps=%d mpc_dt=%.3fs",
        args.future_seconds,
        args.horizon,
        pred_dt,
        args.mpc_seconds,
        args.mpc_horizon,
        mpc_dt,
    )

    model_cfg = ModelConfig(
        hidden=args.hidden,
        lstm_layers=args.lstm_layers,
    )

    train_cfg = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=str(device),
    )

    fixed_weights = None
    if args.fixed_weights:
        fixed_weights = [float(x) for x in args.fixed_weights.split(",")]
        if len(fixed_weights) != 4:
            raise ValueError("--fixed-weights must contain 4 numbers: wv,wa,w_delta_a,wf")

    model = AdaptiveSmoothFollower(
        model_cfg=model_cfg,
        predictor_horizon=args.horizon,
        mpc_cfg=mpc_cfg,
        use_gt_vp=args.use_gt_vp,
        fixed_weights=fixed_weights,
    ).to(device)

    logger.info(
        "model: hidden=%d lstm_layers=%d predictor_horizon=%d mpc_horizon=%d fixed_weights=%s use_gt_vp=%s",
        args.hidden,
        args.lstm_layers,
        args.horizon,
        args.mpc_horizon,
        fixed_weights,
        args.use_gt_vp,
    )

    if args.predictor_ckpt:
        pred_ckpt = torch.load(args.predictor_ckpt, map_location=device)

        if "encoder" in pred_ckpt and "front_speed_head" in pred_ckpt:
            model.encoder.load_state_dict(pred_ckpt["encoder"])
            model.front_speed_head.load_state_dict(pred_ckpt["front_speed_head"])
        elif "model" in pred_ckpt:
            missing, unexpected = model.load_state_dict(pred_ckpt["model"], strict=False)
            logger.info("loaded partial model from checkpoint; missing=%s unexpected=%s", missing, unexpected)
        else:
            raise KeyError(
                "predictor checkpoint must contain 'encoder' and 'front_speed_head' or a partial 'model' state dict"
            )

        logger.info("initialized predictor from %s", args.predictor_ckpt)

    if args.freeze_predictor:
        for p_ in model.encoder.parameters():
            p_.requires_grad_(False)
        for p_ in model.front_speed_head.parameters():
            p_.requires_grad_(False)

        logger.info("encoder and front_speed_head are frozen for outer imitation training")

    trainable_params = [p_ for p_ in model.parameters() if p_.requires_grad]

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=train_cfg.lr,
        weight_decay=train_cfg.weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, args.epochs),
    )

    logger.info("trainable_parameters=%d", sum(p.numel() for p in trainable_params))

    save_json(
        out_dir / "config.json",
        {
            "model_cfg": dataclass_to_dict(model_cfg),
            "predictor_horizon": args.horizon,
            "predictor_seconds": args.future_seconds,
            "predictor_dt": pred_dt,
            "mpc_cfg": dataclass_to_dict(mpc_cfg),
            "mpc_seconds": args.mpc_seconds,
            "train_cfg": dataclass_to_dict(train_cfg),
            "processed": str(npz_path),
            "ablation": {
                "use_gt_vp": args.use_gt_vp,
                "fixed_weights": fixed_weights,
                "predictor_ckpt": args.predictor_ckpt,
                "freeze_predictor": args.freeze_predictor,
            },
        },
    )

    best_val = float("inf")
    history = []
    global_start = time.time()

    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(
            model,
            train_loader,
            optimizer,
            train_cfg,
            mpc_cfg,
            device,
            train=True,
            epoch=epoch,
            total_epochs=args.epochs,
            logger=logger,
            log_every=args.log_every,
            no_progress=args.no_progress,
        )

        va = run_epoch(
            model,
            val_loader,
            optimizer,
            train_cfg,
            mpc_cfg,
            device,
            train=False,
            epoch=epoch,
            total_epochs=args.epochs,
            logger=logger,
            log_every=args.log_every,
            no_progress=args.no_progress,
        )

        scheduler.step()
        lr = scheduler.get_last_lr()[0]

        row = {
            "epoch": epoch,
            "lr": lr,
            **{f"train_{k}": v for k, v in tr.items()},
            **{f"val_{k}": v for k, v in va.items()},
        }
        history.append(row)

        logger.info(
            "EPOCH_SUMMARY epoch=%03d/%03d lr=%.3e train_loss=%.6f val_loss=%.6f val_vp_rmse=%.4f val_acc_rmse=%.4f weights=%s",
            epoch,
            args.epochs,
            lr,
            tr["loss"],
            va["loss"],
            va["vp_rmse"],
            va["acc_rmse"],
            np.round(va["mean_weights_wv_wa_wdeltaa_wf"], 4).tolist(),
        )

        if va["loss"] < best_val:
            best_val = va["loss"]

            torch.save(
                {
                    "model": model.state_dict(),
                    "model_cfg": dataclass_to_dict(model_cfg),
                    "predictor_horizon": args.horizon,
                    "predictor_seconds": args.future_seconds,
                    "mpc_cfg": dataclass_to_dict(mpc_cfg),
                    "mpc_seconds": args.mpc_seconds,
                    "train_cfg": dataclass_to_dict(train_cfg),
                    "epoch": epoch,
                    "val": va,
                    "ablation": {
                        "use_gt_vp": args.use_gt_vp,
                        "fixed_weights": fixed_weights,
                        "predictor_ckpt": args.predictor_ckpt,
                        "freeze_predictor": args.freeze_predictor,
                    },
                },
                ckpt_dir / "best.pt",
            )

            logger.info(
                "new best controller saved: epoch=%03d best_val=%.6f path=%s",
                epoch,
                best_val,
                ckpt_dir / "best.pt",
            )

    save_json(out_dir / "history.json", {"rows": history})

    torch.save(
        {
            "model": model.state_dict(),
            "model_cfg": dataclass_to_dict(model_cfg),
            "predictor_horizon": args.horizon,
            "predictor_seconds": args.future_seconds,
            "mpc_cfg": dataclass_to_dict(mpc_cfg),
            "mpc_seconds": args.mpc_seconds,
            "train_cfg": dataclass_to_dict(train_cfg),
            "epoch": args.epochs,
            "ablation": {
                "use_gt_vp": args.use_gt_vp,
                "fixed_weights": fixed_weights,
                "predictor_ckpt": args.predictor_ckpt,
                "freeze_predictor": args.freeze_predictor,
            },
        },
        ckpt_dir / "last.pt",
    )

    logger.info(
        "DONE best_val=%.6f saved to %s total_time=%.1fs",
        best_val,
        ckpt_dir / "best.pt",
        time.time() - global_start,
    )


if __name__ == "__main__":
    main()