from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import MPCConfig, ModelConfig, save_json, dataclass_to_dict
from src.data import FollowingDataset, make_splits
from src.metrics import average_metric_dict, rmse, mae
from src.models import UpstreamHistoryEncoder, FrontSpeedHead
from src.utils import set_seed, get_device, move_batch_to_device, ensure_dir, setup_logger, log_cuda_info


def parse_args():
    p = argparse.ArgumentParser(description="Standalone pretraining for V_q^{past} -> V_p future-speed predictor.")
    p.add_argument("--processed", type=str, default="outputs/processed/following_samples.npz")
    p.add_argument("--out", type=str, default="outputs/exp_predictor")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--hidden", type=int, default=96)
    p.add_argument("--lstm-layers", type=int, default=1, help="Number of LSTM layers in the speed predictor.")
    p.add_argument("--horizon", type=int, default=200, help="Prediction horizon steps. Raw CARLA dt=0.05s, so 10s uses 200 steps.")
    p.add_argument("--val-seed", type=int, default=3)
    p.add_argument("--limit-samples", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--num-threads", type=int, default=1)
    p.add_argument("--log-every", type=int, default=50, help="Print batch-level logs every N batches. Set 0 to disable batch logs.")
    p.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bars.")
    return p.parse_args()


class SpeedPredictor(torch.nn.Module):
    def __init__(self, model_cfg: ModelConfig, horizon: int):
        super().__init__()
        self.encoder = UpstreamHistoryEncoder(model_cfg)
        self.front_speed_head = FrontSpeedHead(horizon, model_cfg)

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        z = self.encoder(batch["past_v_m"])
        return self.front_speed_head(z)


def run_epoch(model, loader, optimizer, device, train: bool, epoch: int, total_epochs: int, logger, log_every: int, no_progress: bool) -> Dict[str, float]:
    model.train(train)
    rows = []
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
        vp_pred = model(batch)
        vp_ref = batch["vp_ref"]
        loss = F.mse_loss(vp_pred, vp_ref)
        if train:
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        else:
            grad_norm = torch.tensor(0.0)
        row = {
            "loss": float(loss.detach().cpu()),
            "vp_rmse": float(rmse(vp_pred.detach(), vp_ref.detach()).cpu()),
            "vp_mae": float(mae(vp_pred.detach(), vp_ref.detach()).cpu()),
        }
        rows.append(row)
        iterator.set_postfix(loss=f"{row['loss']:.4f}", rmse=f"{row['vp_rmse']:.3f}")
        if log_every and (step == 1 or step % log_every == 0 or step == len(loader)):
            if train:
                logger.info(
                    "%s epoch=%03d/%03d step=%04d/%04d loss=%.6f vp_rmse=%.4f grad_norm=%.3f",
                    mode,
                    epoch,
                    total_epochs,
                    step,
                    len(loader),
                    row["loss"],
                    row["vp_rmse"],
                    float(grad_norm.detach().cpu()),
                )
            else:
                logger.info(
                    "%s epoch=%03d/%03d step=%04d/%04d loss=%.6f vp_rmse=%.4f",
                    mode,
                    epoch,
                    total_epochs,
                    step,
                    len(loader),
                    row["loss"],
                    row["vp_rmse"],
                )
    avg = average_metric_dict(rows)
    logger.info(
        "%s epoch=%03d finished in %.1fs | loss=%.6f vp_rmse=%.4f vp_mae=%.4f",
        mode,
        epoch,
        time.time() - start,
        avg["loss"],
        avg["vp_rmse"],
        avg["vp_mae"],
    )
    return avg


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
    logger = setup_logger(out_dir, name="train_predictor", filename="train_predictor.log")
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
    if train_ds.data["vp_ref"].shape[1] != args.horizon + 1:
        raise ValueError(
            f"Processed data horizon mismatch: vp_ref has length {train_ds.data['vp_ref'].shape[1]}, "
            f"but --horizon={args.horizon}. Re-run prepare_data.py with the same --horizon."
        )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, drop_last=False)
    logger.info("processed=%s", npz_path)
    logger.info("train_samples=%d val_samples=%d", len(train_ds), len(val_ds))
    logger.info("train_batches=%d val_batches=%d batch_size=%d", len(train_loader), len(val_loader), args.batch_size)
    logger.info("data shapes: past_v_m=%s vp_ref=%s a_ref=%s state=%s", train_ds.data["past_v_m"].shape, train_ds.data["vp_ref"].shape, train_ds.data["a_ref"].shape, train_ds.data["state"].shape)

    model_cfg = ModelConfig(hidden=args.hidden, lstm_layers=args.lstm_layers)
    mpc_cfg = MPCConfig(horizon=args.horizon)
    model = SpeedPredictor(model_cfg, args.horizon).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    logger.info("model: hidden=%d lstm_layers=%d horizon=%d", args.hidden, args.lstm_layers, args.horizon)

    save_json(out_dir / "config.json", {
        "model_cfg": dataclass_to_dict(model_cfg),
        "mpc_cfg": dataclass_to_dict(mpc_cfg),
        "processed": str(npz_path),
        "task": "standalone_speed_prediction",
        "outer_loss": "not used here",
    })

    best_val = float("inf")
    history = []
    global_start = time.time()
    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(model, train_loader, optimizer, device, train=True, epoch=epoch, total_epochs=args.epochs, logger=logger, log_every=args.log_every, no_progress=args.no_progress)
        va = run_epoch(model, val_loader, optimizer, device, train=False, epoch=epoch, total_epochs=args.epochs, logger=logger, log_every=args.log_every, no_progress=args.no_progress)
        scheduler.step()
        lr = scheduler.get_last_lr()[0]
        row = {"epoch": epoch, "lr": lr, **{f"train_{k}": v for k, v in tr.items()}, **{f"val_{k}": v for k, v in va.items()}}
        history.append(row)
        logger.info(
            "EPOCH_SUMMARY epoch=%03d/%03d lr=%.3e train_pred_loss=%.6f val_pred_loss=%.6f val_vp_rmse=%.4f",
            epoch,
            args.epochs,
            lr,
            tr["loss"],
            va["loss"],
            va["vp_rmse"],
        )
        if va["loss"] < best_val:
            best_val = va["loss"]
            torch.save({
                "encoder": model.encoder.state_dict(),
                "front_speed_head": model.front_speed_head.state_dict(),
                "model_cfg": dataclass_to_dict(model_cfg),
                "mpc_cfg": dataclass_to_dict(mpc_cfg),
                "epoch": epoch,
                "val": va,
            }, ckpt_dir / "best_predictor.pt")
            logger.info("new best predictor saved: epoch=%03d best_val=%.6f path=%s", epoch, best_val, ckpt_dir / "best_predictor.pt")

    save_json(out_dir / "history.json", {"rows": history})
    torch.save({
        "encoder": model.encoder.state_dict(),
        "front_speed_head": model.front_speed_head.state_dict(),
        "model_cfg": dataclass_to_dict(model_cfg),
        "mpc_cfg": dataclass_to_dict(mpc_cfg),
        "epoch": args.epochs,
    }, ckpt_dir / "last_predictor.pt")
    logger.info("DONE best_val=%.6f saved to %s total_time=%.1fs", best_val, ckpt_dir / "best_predictor.pt", time.time() - global_start)


if __name__ == "__main__":
    main()
