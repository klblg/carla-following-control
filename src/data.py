from __future__ import annotations

import io
import json
import math
import os
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .config import DataConfig, save_json, load_json


REQUIRED_COLUMNS = [
    "time",
    "scenario",
    "seed",
    "gap_front_ego",
    "rel_v_front_ego",
    "veh2_v",   # 上游网联车 m / CHV
    "veh8_v",   # 自车前车 p / IPV
    "veh9_v",   # 自车 h / host
    "veh9_a_fd",
]

OPTIONAL_FILTER_COLUMNS = [
    "valid_flag", "warmup_flag", "collision", "lane_valid_flag", "same_lane_flag",
]


def _iter_csv_from_zip(zip_path: Path) -> Iterable[Tuple[str, io.BytesIO]]:
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = [n for n in zf.namelist() if n.endswith(".csv") and "following_raw" in n]
        for name in sorted(names):
            with zf.open(name, "r") as f:
                yield name, io.BytesIO(f.read())


def _iter_csv_from_dir(data_dir: Path) -> Iterable[Tuple[str, Path]]:
    base = data_dir
    if (base / "following_raw").exists():
        base = base / "following_raw"
    for p in sorted(base.rglob("*.csv")):
        yield str(p), p


def iter_csv_sources(data_path: str | Path) -> Iterable[Tuple[str, object]]:
    """Yield (name, file-like or path) for each raw following csv."""
    data_path = Path(data_path)
    if data_path.is_file() and data_path.suffix.lower() == ".zip":
        yield from _iter_csv_from_zip(data_path)
    elif data_path.is_dir():
        yield from _iter_csv_from_dir(data_path)
    else:
        raise FileNotFoundError(f"data_path must be data.zip or extracted data dir, got: {data_path}")


def parse_run_info(name: str) -> Dict[str, object]:
    base = os.path.basename(name)
    scenario = "unknown"
    for s in ["constant", "sine", "brake", "stop_go", "abnormal"]:
        if f"_{s}_" in base or f"{s}_manual" in base:
            scenario = s
            break
    # run_tag in filenames: constant_s0 / stopgo_s1 / abnormal_s3
    tag_match = re.search(r"_(constant_s\d+|sine_s\d+|brake_s\d+|stopgo_s\d+|abnormal_s\d+)_", base)
    run_tag = tag_match.group(1) if tag_match else scenario
    seed_match = re.search(r"seed(\d+)", base)
    seed = int(seed_match.group(1)) if seed_match else -1
    return {"scenario": scenario, "seed": seed, "run_tag": run_tag, "file": base}


def choose_largest_complete_runs(data_path: str | Path, max_files: Optional[int] = None) -> List[Tuple[str, object]]:
    """
    数据包里有一些中途终止的重复文件。按 run_tag 只保留行数最多的那一份。
    """
    best: Dict[str, Tuple[int, str, object]] = {}
    all_items = list(iter_csv_sources(data_path))
    if max_files is not None:
        all_items = all_items[:max_files]
    for name, source in all_items:
        info = parse_run_info(name)
        key = str(info["run_tag"])
        try:
            # 快速数行；zip 中的 BytesIO 会被消耗，需要复位
            if hasattr(source, "seek"):
                source.seek(0)
            row_count = sum(1 for _ in source) - 1 if not isinstance(source, Path) else sum(1 for _ in open(source, "rb")) - 1
            if hasattr(source, "seek"):
                source.seek(0)
        except Exception:
            row_count = 0
        if key not in best or row_count > best[key][0]:
            best[key] = (row_count, name, source)
    chosen = [(name, source) for _, name, source in sorted(best.values(), key=lambda x: x[1])]
    return chosen


def read_csv_selected(source: object) -> pd.DataFrame:
    if hasattr(source, "seek"):
        source.seek(0)
    df = pd.read_csv(source, usecols=lambda c: c in set(REQUIRED_COLUMNS + OPTIONAL_FILTER_COLUMNS))
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV missing required columns: {missing}")
    return df


def clean_dataframe(df: pd.DataFrame, cfg: DataConfig) -> pd.DataFrame:
    df = df.copy()
    # 基础数值清洗
    for c in REQUIRED_COLUMNS:
        if c not in ["scenario"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    mask = np.ones(len(df), dtype=bool)
    numeric_cols = [c for c in REQUIRED_COLUMNS if c != "scenario"]
    mask &= np.isfinite(df[numeric_cols].to_numpy(dtype=np.float64)).all(axis=1)
    mask &= df["gap_front_ego"].to_numpy(dtype=np.float64) > cfg.min_gap
    mask &= np.abs(df["veh9_a_fd"].to_numpy(dtype=np.float64)) < cfg.max_abs_acc

    if "warmup_flag" in df.columns:
        # warmup_flag=1 表示开头热身段，不参与训练
        mask &= (df["warmup_flag"].fillna(0).to_numpy() == 0)
    if "collision" in df.columns:
        mask &= (df["collision"].fillna(0).to_numpy() == 0)
    if "lane_valid_flag" in df.columns:
        mask &= (df["lane_valid_flag"].fillna(1).to_numpy() == 1)
    if "valid_flag" in df.columns:
        # valid_flag 有些采集开头为 0；若整段都没有有效标记，则不强行过滤到空
        vf = df["valid_flag"].fillna(1).to_numpy()
        if vf.sum() > len(vf) * 0.1:
            mask &= (vf == 1)

    return df.loc[mask].reset_index(drop=True)


@dataclass
class PreprocessSummary:
    num_files: int
    num_samples: int
    scenario_counts: Dict[str, int]
    past_frames: int
    horizon: int
    future_stride: int
    mpc_dt: float


def build_samples_from_df(df: pd.DataFrame, cfg: DataConfig, file_info: Dict[str, object]) -> Dict[str, np.ndarray]:
    past_frames = cfg.past_frames
    N = cfg.horizon
    stride_f = cfg.future_stride
    sample_stride = cfg.sample_stride

    vm = df["veh2_v"].to_numpy(np.float32)
    vp = df["veh8_v"].to_numpy(np.float32)
    vh = df["veh9_v"].to_numpy(np.float32)
    gap = df["gap_front_ego"].to_numpy(np.float32)
    rel = df["rel_v_front_ego"].to_numpy(np.float32)
    ah = df["veh9_a_fd"].to_numpy(np.float32)

    # t 作为当前时刻：需要 t-past_frames+1 ... t 的过去速度，并能看到未来 N*stride_f
    start = past_frames - 1
    end = len(df) - N * stride_f - 1
    if end <= start:
        return {}

    idx = np.arange(start, end, sample_stride, dtype=np.int64)
    M = len(idx)
    if M == 0:
        return {}

    past_v_m = np.empty((M, past_frames), dtype=np.float32)
    vp_ref = np.empty((M, N + 1), dtype=np.float32)
    a_ref = np.empty((M, N), dtype=np.float32)
    state = np.empty((M, 4), dtype=np.float32)
    a_prev = np.empty((M, 1), dtype=np.float32)

    for j, t in enumerate(idx):
        past_v_m[j] = vm[t - past_frames + 1: t + 1]
        # 参考前车速度：k=0..N，对应当前到未来 10s
        vp_ref[j] = vp[t + np.arange(N + 1) * stride_f]
        # 专家/人工自车加速度：k=0..N-1
        a_ref[j] = ah[t + np.arange(N) * stride_f]
        state[j] = np.array([gap[t], vh[t], vp[t], rel[t]], dtype=np.float32)
        a_prev[j, 0] = ah[max(0, t - 1)]

    scenario = str(file_info.get("scenario", "unknown"))
    seed = int(file_info.get("seed", -1))
    run_tag = str(file_info.get("run_tag", "unknown"))
    scenario_arr = np.array([scenario] * M)
    run_tag_arr = np.array([run_tag] * M)
    seed_arr = np.full((M,), seed, dtype=np.int64)

    return {
        "past_v_m": past_v_m,
        "state": state,
        "vp_ref": vp_ref,
        "a_ref": a_ref,
        "a_prev": a_prev,
        "scenario": scenario_arr,
        "seed": seed_arr,
        "run_tag": run_tag_arr,
    }


def preprocess_dataset(
    data_path: str | Path,
    out_dir: str | Path,
    cfg: Optional[DataConfig] = None,
    max_files: Optional[int] = None,
    dedupe_largest: bool = True,
) -> PreprocessSummary:
    cfg = cfg or DataConfig()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if dedupe_largest:
        sources = choose_largest_complete_runs(data_path, max_files=max_files)
    else:
        sources = list(iter_csv_sources(data_path))
        if max_files is not None:
            sources = sources[:max_files]

    bags: Dict[str, List[np.ndarray]] = {k: [] for k in ["past_v_m", "state", "vp_ref", "a_ref", "a_prev", "scenario", "seed", "run_tag"]}
    scenario_counts: Dict[str, int] = {}

    for name, source in sources:
        info = parse_run_info(name)
        df = read_csv_selected(source)
        df = clean_dataframe(df, cfg)
        samples = build_samples_from_df(df, cfg, info)
        if not samples:
            continue
        for k, v in samples.items():
            bags[k].append(v)
        scenario = str(info["scenario"])
        scenario_counts[scenario] = scenario_counts.get(scenario, 0) + len(samples["past_v_m"])
        print(f"[OK] {os.path.basename(name)} -> clean_rows={len(df)} samples={len(samples['past_v_m'])}")

    if not bags["past_v_m"]:
        raise RuntimeError("No valid samples were created. Check data columns or cleaning thresholds.")

    arrays = {k: np.concatenate(v, axis=0) for k, v in bags.items()}
    np.savez_compressed(out_dir / "following_samples.npz", **arrays)

    # 训练用归一化统计：只对神经网络输入做归一化，MPC 仍使用物理单位
    stats = {
        "past_v_m_mean": float(arrays["past_v_m"].mean()),
        "past_v_m_std": float(arrays["past_v_m"].std() + 1e-6),
        "state_mean": arrays["state"].mean(axis=0).astype(float).tolist(),
        "state_std": (arrays["state"].std(axis=0) + 1e-6).astype(float).tolist(),
        "vp_mean": float(arrays["vp_ref"].mean()),
        "vp_std": float(arrays["vp_ref"].std() + 1e-6),
        "a_mean": float(arrays["a_ref"].mean()),
        "a_std": float(arrays["a_ref"].std() + 1e-6),
    }
    save_json(out_dir / "stats.json", stats)

    summary = PreprocessSummary(
        num_files=len(sources),
        num_samples=int(arrays["past_v_m"].shape[0]),
        scenario_counts=scenario_counts,
        past_frames=cfg.past_frames,
        horizon=cfg.horizon,
        future_stride=cfg.future_stride,
        mpc_dt=cfg.mpc_dt,
    )
    save_json(out_dir / "preprocess_summary.json", summary.__dict__)
    return summary


class FollowingDataset(Dataset):
    """
    One sample:
      past_v_m:  (100,)  上游网联车过去 5s 速度
      state:     (4,)    [d, v_h, v_p, rel_v]
      vp_ref:    (N+1,)  前车 p 当前到未来 10s 速度标签
      a_ref:     (N,)    自车 h 未来加速度标签
      a_prev:    (1,)    当前之前一帧自车加速度，用于 jerk 项
    """
    def __init__(self, npz_path: str | Path, indices: Optional[np.ndarray] = None, stats_path: Optional[str | Path] = None):
        self.npz_path = Path(npz_path)
        self.data = np.load(self.npz_path, allow_pickle=True)
        self.indices = np.arange(self.data["past_v_m"].shape[0]) if indices is None else np.asarray(indices, dtype=np.int64)
        if stats_path is None:
            stats_path = self.npz_path.parent / "stats.json"
        self.stats = load_json(stats_path)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> Dict[str, torch.Tensor | str | int]:
        i = int(self.indices[item])
        past = self.data["past_v_m"][i].astype(np.float32)
        state = self.data["state"][i].astype(np.float32)
        vp_ref = self.data["vp_ref"][i].astype(np.float32)
        a_ref = self.data["a_ref"][i].astype(np.float32)
        a_prev = self.data["a_prev"][i].astype(np.float32)

        past_norm = (past - self.stats["past_v_m_mean"]) / self.stats["past_v_m_std"]
        state_norm = (state - np.asarray(self.stats["state_mean"], dtype=np.float32)) / np.asarray(self.stats["state_std"], dtype=np.float32)

        return {
            "past_v_m": torch.from_numpy(past_norm[:, None]),
            "state": torch.from_numpy(state),
            "state_norm": torch.from_numpy(state_norm),
            "vp_ref": torch.from_numpy(vp_ref),
            "a_ref": torch.from_numpy(a_ref),
            "a_prev": torch.from_numpy(a_prev),
            "scenario": str(self.data["scenario"][i]),
            "seed": int(self.data["seed"][i]),
            "run_tag": str(self.data["run_tag"][i]),
        }


def make_splits(npz_path: str | Path, val_seed: int = 3, test_seed: Optional[int] = None) -> Dict[str, np.ndarray]:
    data = np.load(npz_path, allow_pickle=True)
    seeds = data["seed"]
    idx_all = np.arange(len(seeds))
    val_idx = idx_all[seeds == val_seed]
    if test_seed is not None:
        test_idx = idx_all[seeds == test_seed]
        train_idx = idx_all[(seeds != val_seed) & (seeds != test_seed)]
    else:
        test_idx = np.array([], dtype=np.int64)
        train_idx = idx_all[seeds != val_seed]

    # 如果某些数据没有 seed 或 val 为空，则回退到随机 80/20
    if len(val_idx) == 0 or len(train_idx) == 0:
        rng = np.random.default_rng(42)
        perm = rng.permutation(idx_all)
        n_val = max(1, int(0.2 * len(perm)))
        val_idx = perm[:n_val]
        train_idx = perm[n_val:]
    return {"train": train_idx, "val": val_idx, "test": test_idx}
