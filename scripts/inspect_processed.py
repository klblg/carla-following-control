from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser(description="Inspect processed following_samples.npz.")
    ap.add_argument("--processed", type=str, default="outputs/processed/following_samples.npz")
    ap.add_argument("--summary", type=str, default=None, help="Optional preprocess_summary.json path.")
    args = ap.parse_args()
    p = Path(args.processed)
    data = np.load(p, allow_pickle=True)
    print(f"[FILE] {p}")
    for k in data.files:
        print(f"  {k}: {data[k].shape}")
    summary_path = Path(args.summary) if args.summary else p.parent / "preprocess_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        print("\n[SUMMARY]")
        for k, v in summary.items():
            print(f"  {k}: {v}")
        if "horizon" in summary and "mpc_dt" in summary:
            print(f"\n[CHECK] future horizon seconds = horizon * mpc_dt = {summary['horizon']} * {summary['mpc_dt']} = {summary['horizon'] * summary['mpc_dt']:.3f}s")
    else:
        print(f"\n[WARN] summary not found: {summary_path}")
        if "vp_ref" in data.files and "a_ref" in data.files:
            print("vp_ref length = horizon + 1; a_ref length = horizon. The seconds depend on the dt used during preprocessing.")


if __name__ == "__main__":
    main()
