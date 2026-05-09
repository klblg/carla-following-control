from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import DataConfig
from src.data import preprocess_dataset


def parse_args():
    p = argparse.ArgumentParser(description="Preprocess CARLA following data for adaptive smooth following control.")
    p.add_argument("--data", type=str, required=True, help="Path to data.zip or extracted data directory.")
    p.add_argument("--out", type=str, default="outputs/processed", help="Output directory.")
    p.add_argument("--past-seconds", type=float, default=5.0)
    p.add_argument("--future-seconds", type=float, default=10.0)
    p.add_argument("--horizon", type=int, default=200, help="Prediction/control steps. Raw CARLA dt=0.05s, so 10s uses 200 steps.")
    p.add_argument("--raw-dt", type=float, default=0.05)
    p.add_argument("--sample-stride", type=int, default=5)
    p.add_argument("--max-files", type=int, default=None, help="Debug only: limit raw csv file count.")
    p.add_argument("--no-dedupe", action="store_true", help="Use all csv files, including interrupted duplicates.")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = DataConfig(
        raw_dt=args.raw_dt,
        past_seconds=args.past_seconds,
        future_seconds=args.future_seconds,
        horizon=args.horizon,
        sample_stride=args.sample_stride,
    )
    summary = preprocess_dataset(
        data_path=args.data,
        out_dir=args.out,
        cfg=cfg,
        max_files=args.max_files,
        dedupe_largest=not args.no_dedupe,
    )
    print(f"\n[INFO] future horizon = {cfg.future_seconds:.2f}s, steps = {cfg.horizon}, future_stride = {cfg.future_stride} raw frames, mpc_dt = {cfg.mpc_dt:.3f}s")
    print("\n[DONE] preprocessing summary")
    for k, v in summary.__dict__.items():
        print(f"  {k}: {v}")
    print(f"\nSaved: {Path(args.out) / 'following_samples.npz'}")


if __name__ == "__main__":
    main()
