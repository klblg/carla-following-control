from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import MPCConfig, ModelConfig, load_json, save_json
from src.data import FollowingDataset, make_splits
from src.metrics import batch_metrics, average_metric_dict
from src.models import AdaptiveSmoothFollower
from src.utils import get_device, move_batch_to_device, ensure_dir


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate adaptive smooth following controller.")
    p.add_argument("--processed", type=str, default="outputs/processed/following_samples.npz")
    p.add_argument("--ckpt", type=str, default="outputs/exp_adaptive_smooth/checkpoints/best.pt")
    p.add_argument("--out", type=str, default="outputs/exp_adaptive_smooth/eval")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--split", type=str, default="val", choices=["train", "val"])
    p.add_argument("--val-seed", type=int, default=3)
    p.add_argument("--num-examples", type=int, default=4)
    p.add_argument("--num-threads", type=int, default=1, help="CPU torch threads; 1 avoids linalg/OpenMP hang on some machines.")
    return p.parse_args()


def plot_example(out_dir: Path, i: int, batch, out, dt: float):
    t_ref = np.arange(out["vp_pred"].shape[1]) * dt
    t_a = np.arange(out["a_seq"].shape[1]) * dt

    vp_pred = out["vp_pred"][i].detach().cpu().numpy()
    vp_mpc = out.get("vp_mpc", out["vp_pred"])[i].detach().cpu().numpy()
    vp_ref = batch["vp_ref"][i].detach().cpu().numpy()
    a_pred = out["a_seq"][i].detach().cpu().numpy()
    a_ref = batch["a_ref"][i].detach().cpu().numpy()
    d_seq = out["d_seq"][i].detach().cpu().numpy()
    vh_seq = out["vh_seq"][i].detach().cpu().numpy()
    weights = out["weights"][i].detach().cpu().numpy()
    v_pref = float(out["v_pref"][i].detach().cpu().item())

    plt.figure(figsize=(8, 4))
    plt.plot(t_ref, vp_ref, label="front speed label $v_p$")
    plt.plot(t_ref, vp_pred, label="predicted $\\hat v_p$")
    plt.xlabel("time in prediction horizon (s)")
    plt.ylabel("speed (m/s)")
    plt.title("Front vehicle speed prediction")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / f"example_{i}_front_speed.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 4))
    plt.plot(t_a, a_ref, label="expert/actual $a_h$")
    plt.plot(t_a, a_pred, label="MPC output $a_h^*$")
    plt.xlabel("time in control horizon (s)")
    plt.ylabel("acceleration (m/s²)")
    plt.title("Acceleration imitation")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / f"example_{i}_acceleration.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 4))
    plt.plot(t_ref, d_seq, label="gap $d$")
    plt.plot(t_ref, vh_seq, label="ego speed $v_h$")
    plt.xlabel("time in control horizon (s)")
    plt.title(f"MPC rollout, v_pref={v_pref:.2f}, weights(wv,wa,wΔa,wf)={np.round(weights, 3).tolist()}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / f"example_{i}_rollout.png", dpi=160)
    plt.close()


def main():
    args = parse_args()
    torch.set_num_threads(args.num_threads)
    try:
        torch.set_num_interop_threads(max(1, args.num_threads))
    except RuntimeError:
        pass
    out_dir = ensure_dir(args.out)
    device = get_device(args.device)
    ckpt = torch.load(args.ckpt, map_location=device)
    model_cfg = ModelConfig(**ckpt["model_cfg"])
    mpc_cfg = MPCConfig(**ckpt["mpc_cfg"])
    ablation = ckpt.get("ablation", {})
    model = AdaptiveSmoothFollower(
        model_cfg,
        mpc_cfg,
        use_gt_vp=bool(ablation.get("use_gt_vp", False)),
        fixed_weights=ablation.get("fixed_weights", None),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    splits = make_splits(args.processed, val_seed=args.val_seed)
    idx = splits[args.split]
    ds = FollowingDataset(args.processed, idx)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, drop_last=False)

    metric_rows = []
    first_batch = None
    first_out = None
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        out = model(batch)
        metric_rows.append(batch_metrics(out, batch))
        if first_batch is None:
            first_batch = batch
            first_out = out

    metrics = average_metric_dict(metric_rows)
    save_json(out_dir / "metrics.json", metrics)
    print("[METRICS]")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    if first_batch is not None:
        n = min(args.num_examples, first_batch["vp_ref"].shape[0])
        for i in range(n):
            plot_example(out_dir, i, first_batch, first_out, mpc_cfg.dt)
        print(f"[DONE] figures saved to {out_dir}")


if __name__ == "__main__":
    main()
