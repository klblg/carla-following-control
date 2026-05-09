from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.config import ModelConfig, MPCConfig
from src.models import AdaptiveSmoothFollower


# ============================================================
# Fixed experiment setting
# ============================================================

NUM_VEHICLES = 15

Q_ID = 2   # q-CHV, upstream connected vehicle
P_ID = 8   # p-IPV, direct preceding vehicle of h-CAV
H_ID = 9   # h-CAV, controlled vehicle

# Convert 1-based vehicle id to 0-based array index
Q_IDX = Q_ID - 1
P_IDX = P_ID - 1
H_IDX = H_ID - 1


# ============================================================
# Args
# ============================================================

def parse_args():
    p = argparse.ArgumentParser(
        description="OVM baseline vs model-controlled vehicle fair evaluation."
    )

    p.add_argument(
        "--processed",
        type=str,
        default="outputs/processed_10s_rawdt/following_samples.npz",
        help="Processed dataset, used only for optional normalization statistics.",
    )

    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--out", type=str, default="outputs/eval_ovm_model_fair")

    # Model structure
    p.add_argument("--horizon", type=int, default=200)
    p.add_argument("--future-seconds", type=float, default=10.0)
    p.add_argument("--mpc-horizon", type=int, default=20)
    p.add_argument("--mpc-seconds", type=float, default=1.0)
    p.add_argument("--hidden", type=int, default=96)
    p.add_argument("--lstm-layers", type=int, default=1)
    p.add_argument("--pgd-iters", type=int, default=16)
    p.add_argument("--pgd-step", type=float, default=0.035)
    p.add_argument("--device", type=str, default="cuda")

    # Simulation
    p.add_argument("--dt", type=float, default=0.05)
    p.add_argument("--total-time", type=float, default=120.0)
    p.add_argument("--change-time", type=float, default=20.0)
    p.add_argument("--initial-gap", type=float, default=10.0)
    p.add_argument("--initial-speed", type=float, default=10.0)
    p.add_argument("--seed", type=int, default=0)

    # OVM parameters
    p.add_argument("--ovm-alpha", type=float, default=0.6)
    p.add_argument("--ovm-beta", type=float, default=0.9)
    p.add_argument("--ovm-v-max", type=float, default=16.0)
    p.add_argument("--ovm-s-st", type=float, default=5.0)
    p.add_argument("--ovm-s-go", type=float, default=35.0)

    # Physical limits
    p.add_argument("--a-min", type=float, default=-5.0)
    p.add_argument("--a-max", type=float, default=3.0)
    p.add_argument("--v-min", type=float, default=0.0)
    p.add_argument("--v-max", type=float, default=20.0)
    p.add_argument("--d-min", type=float, default=5.0)
    p.add_argument("--ttc-threshold", type=float, default=2.0)

    # Newly added: same jerk limit for OVM and proposed
    p.add_argument(
        "--jerk-limit",
        type=float,
        default=2.5,
        help="Limit acceleration rate |a_t-a_{t-1}|/dt for all vehicles and methods.",
    )

    p.add_argument("--clip-ovm", action="store_true", default=True)
    p.add_argument("--add-noise", action="store_true")
    p.add_argument("--noise-scale", type=float, default=0.05)

    p.add_argument(
        "--scenarios",
        type=str,
        default="constant,sine,brake,stop_go,abnormal",
        help="Comma-separated scenario names.",
    )

    p.add_argument("--head-profile-csv", type=str, default=None)

    # Plot
    p.add_argument("--curve-start", type=float, default=0.0)
    p.add_argument("--curve-end", type=float, default=120.0)
    p.add_argument("--dpi", type=int, default=200)

    return p.parse_args()


# ============================================================
# Utility
# ============================================================

def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(path: Path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def write_csv(path: Path, rows: List[Dict]):
    if not rows:
        return

    # Use the union of all keys, because baseline and proposed may have different extra fields.
    fieldnames = []
    seen = set()

    for row in rows:
        for k in row.keys():
            if k not in seen:
                seen.add(k)
                fieldnames.append(k)

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def rmse(x, y) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    return float(np.sqrt(np.mean((x - y) ** 2) + 1e-9))


def mae(x, y) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    return float(np.mean(np.abs(x - y)))


def safe_std(x) -> float:
    x = np.asarray(x, dtype=np.float64)
    if x.size <= 1:
        return 0.0
    return float(np.std(x))


def clip_value(x: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, x)))


def apply_acc_and_jerk_limit(a_raw: float, a_prev: float, args) -> float:
    """
    Same physical actuator constraint for OVM and proposed.

    |a_t - a_{t-1}| <= jerk_limit * dt
    a_min <= a_t <= a_max
    """
    max_da = args.jerk_limit * args.dt
    a = a_prev + float(np.clip(a_raw - a_prev, -max_da, max_da))
    a = float(np.clip(a, args.a_min, args.a_max))
    return a


def compute_ttc(gap: float, v_h: float, v_p: float) -> float:
    closing = v_h - v_p
    if closing <= 1e-6:
        return 999.0
    return float(gap / closing)


# ============================================================
# Optional normalization
# ============================================================

class Normalizer:
    """
    Try to load training normalization statistics from processed npz.
    If stats are unavailable, use raw values.

    This is kept robust because different prepare_data.py versions may store
    different statistic names.
    """

    def __init__(self, processed_path: str):
        self.enabled = False

        self.past_mean = 0.0
        self.past_std = 1.0
        self.state_mean = np.zeros(4, dtype=np.float32)
        self.state_std = np.ones(4, dtype=np.float32)

        path = Path(processed_path)
        if not path.exists():
            print(f"[WARN] processed file not found: {path}; use raw model inputs.")
            return

        try:
            data = np.load(path, allow_pickle=True)
        except Exception as e:
            print(f"[WARN] cannot load processed npz: {e}; use raw model inputs.")
            return

        # State statistics
        if "state_mean" in data.files and "state_std" in data.files:
            self.state_mean = np.asarray(data["state_mean"], dtype=np.float32).reshape(-1)[:4]
            self.state_std = np.asarray(data["state_std"], dtype=np.float32).reshape(-1)[:4]
            self.state_std = np.maximum(self.state_std, 1e-6)
            self.enabled = True
        elif "state" in data.files:
            state = np.asarray(data["state"], dtype=np.float32)
            if state.ndim == 2 and state.shape[1] >= 4:
                self.state_mean = state[:, :4].mean(axis=0).astype(np.float32)
                self.state_std = state[:, :4].std(axis=0).astype(np.float32)
                self.state_std = np.maximum(self.state_std, 1e-6)
                self.enabled = True

        # Past speed statistics
        if "past_v_m_mean" in data.files and "past_v_m_std" in data.files:
            self.past_mean = float(np.asarray(data["past_v_m_mean"]).reshape(-1)[0])
            self.past_std = float(np.asarray(data["past_v_m_std"]).reshape(-1)[0])
            self.past_std = max(self.past_std, 1e-6)
            self.enabled = True
        elif "past_mean" in data.files and "past_std" in data.files:
            self.past_mean = float(np.asarray(data["past_mean"]).reshape(-1)[0])
            self.past_std = float(np.asarray(data["past_std"]).reshape(-1)[0])
            self.past_std = max(self.past_std, 1e-6)
            self.enabled = True
        elif "past_v_m" in data.files:
            past = np.asarray(data["past_v_m"], dtype=np.float32)
            self.past_mean = float(past.mean())
            self.past_std = float(max(past.std(), 1e-6))
            self.enabled = True

        if self.enabled:
            print("[INFO] normalization loaded/estimated from processed data")
            print("[INFO] state_mean:", self.state_mean.tolist())
            print("[INFO] state_std :", self.state_std.tolist())
            print("[INFO] past_mean :", self.past_mean)
            print("[INFO] past_std  :", self.past_std)
        else:
            print("[WARN] normalization stats unavailable; use raw model inputs.")

    def normalize_past(self, past: np.ndarray) -> np.ndarray:
        return (past - self.past_mean) / self.past_std

    def normalize_state(self, state: np.ndarray) -> np.ndarray:
        return (state - self.state_mean) / self.state_std


# ============================================================
# OVM and head profile
# ============================================================

def ovm_optimal_velocity(gap: float, args) -> float:
    """
    OVM optimal velocity.
    gap <= s_st -> 0
    gap >= s_go -> v_max
    middle -> smooth cosine transition
    """
    s = float(gap)
    if s <= args.ovm_s_st:
        return 0.0
    if s >= args.ovm_s_go:
        return args.ovm_v_max

    ratio = (s - args.ovm_s_st) / max(args.ovm_s_go - args.ovm_s_st, 1e-6)
    v = 0.5 * args.ovm_v_max * (1.0 - math.cos(math.pi * ratio))
    return float(np.clip(v, 0.0, args.ovm_v_max))


def ovm_acceleration(gap: float, ego_v: float, front_v: float, args) -> float:
    v_opt = ovm_optimal_velocity(gap, args)
    rel_v = front_v - ego_v

    a = args.ovm_alpha * (v_opt - ego_v) + args.ovm_beta * rel_v

    if args.clip_ovm:
        a = float(np.clip(a, args.a_min, args.a_max))

    return float(a)


def head_speed_profile(t: float, scenario: str, args) -> float:
    base = args.initial_speed

    if scenario == "constant":
        return base

    if scenario == "sine":
        # Smooth periodic speed disturbance
        return base + 2.0 * math.sin(2.0 * math.pi * (t - args.change_time) / 25.0) if t >= args.change_time else base

    if scenario == "brake":
        # Braking and recovery
        if t < args.change_time:
            return base
        elif t < args.change_time + 5.0:
            return base - 4.0 * (t - args.change_time) / 5.0
        elif t < args.change_time + 15.0:
            return base - 4.0
        elif t < args.change_time + 25.0:
            return base - 4.0 + 4.0 * (t - args.change_time - 15.0) / 10.0
        return base

    if scenario == "stop_go":
        if t < args.change_time:
            return base
        period = 24.0
        tau = (t - args.change_time) % period
        if tau < 6.0:
            return base
        elif tau < 12.0:
            return base * (1.0 - (tau - 6.0) / 6.0)
        elif tau < 16.0:
            return 0.0
        elif tau < 22.0:
            return base * ((tau - 16.0) / 6.0)
        else:
            return base

    if scenario == "abnormal":
        if t < args.change_time:
            return base
        return (
            base
            + 1.5 * math.sin(0.45 * t)
            + 1.0 * math.sin(1.20 * t + 0.8)
            - 3.0 * math.exp(-0.5 * ((t - 55.0) / 4.0) ** 2)
            + 2.0 * math.exp(-0.5 * ((t - 85.0) / 5.0) ** 2)
        )

    return base


# ============================================================
# Model controller
# ============================================================

class ProposedController:
    def __init__(self, args, normalizer: Normalizer):
        self.args = args
        self.normalizer = normalizer

        self.device = torch.device(
            args.device if args.device == "cuda" and torch.cuda.is_available() else "cpu"
        )

        model_cfg = ModelConfig(
            hidden=args.hidden,
            lstm_layers=args.lstm_layers,
        )

        mpc_cfg = MPCConfig(
            horizon=args.mpc_horizon,
            dt=args.mpc_seconds / args.mpc_horizon,
            pgd_iters=args.pgd_iters,
            pgd_step=args.pgd_step,
        )

        self.model = AdaptiveSmoothFollower(
            model_cfg=model_cfg,
            predictor_horizon=args.horizon,
            mpc_cfg=mpc_cfg,
            use_gt_vp=False,
            fixed_weights=None,
        ).to(self.device)

        ckpt = torch.load(args.ckpt, map_location=self.device)

        if "model" not in ckpt:
            raise KeyError("checkpoint must contain key 'model', use scripts/train.py checkpoint best.pt")

        missing, unexpected = self.model.load_state_dict(ckpt["model"], strict=False)

        print("[INFO] loaded checkpoint:", args.ckpt)
        print("[INFO] missing keys:", missing)
        print("[INFO] unexpected keys:", unexpected)

        self.model.eval()

        self.a_prev = 0.0

    @torch.no_grad()
    def step(
        self,
        q_history: np.ndarray,
        gap_89: float,
        v_h: float,
        v_p: float,
        rel_v: float,
    ) -> Tuple[float, Dict[str, float]]:
        """
        q_history: vehicle 2 speed history, length 100 for 5s / 0.05s.
        state: [d_89, v_9, v_8, v_8 - v_9]
        """

        q_history = np.asarray(q_history, dtype=np.float32).reshape(-1)

        past_norm = self.normalizer.normalize_past(q_history).astype(np.float32)
        past_tensor = torch.tensor(
            past_norm,
            dtype=torch.float32,
            device=self.device,
        ).view(1, -1, 1)

        state_raw = np.array([gap_89, v_h, v_p, rel_v], dtype=np.float32)
        state_norm = self.normalizer.normalize_state(state_raw).astype(np.float32)

        state_tensor = torch.tensor(
            state_raw,
            dtype=torch.float32,
            device=self.device,
        ).view(1, 4)

        state_norm_tensor = torch.tensor(
            state_norm,
            dtype=torch.float32,
            device=self.device,
        ).view(1, 4)

        a_prev_tensor = torch.tensor(
            [[self.a_prev]],
            dtype=torch.float32,
            device=self.device,
        )

        # Dummy references are not used by model.forward
        batch = {
            "past_v_m": past_tensor,
            "state": state_tensor,
            "state_norm": state_norm_tensor,
            "a_prev": a_prev_tensor,
        }

        out = self.model(batch)

        a_raw = float(out["a_seq"][0, 0].detach().cpu().item())

        weights = out["weights"][0].detach().cpu().numpy()
        vp_pred = out["vp_pred"][0].detach().cpu().numpy()
        v_pref = float(out["v_pref"][0].detach().cpu().reshape(-1)[0])

        info = {
            "a_raw_model": a_raw,
            "w_v": float(weights[0]),
            "w_a": float(weights[1]),
            "w_delta_a": float(weights[2]),
            "w_f": float(weights[3]),
            "v_pref": v_pref,
            "vp_pred_0": float(vp_pred[0]),
            "vp_pred_1s": float(vp_pred[min(self.args.mpc_horizon, len(vp_pred) - 1)]),
            "vp_pred_10s": float(vp_pred[-1]),
        }

        return a_raw, info


# ============================================================
# Simulation
# ============================================================

def simulate_one(
    scenario: str,
    method: str,
    args,
    controller: ProposedController | None,
) -> List[Dict]:
    """
    method:
      - baseline: all 15 vehicles use OVM
      - proposed: vehicles except 9 use OVM, vehicle 9 uses learned controller

    Same:
      - 15 vehicles
      - same head speed
      - same OVM parameters
      - same physical acceleration and jerk limits
      - same dt and duration
    """

    rng = np.random.default_rng(args.seed)

    n = NUM_VEHICLES
    steps = int(round(args.total_time / args.dt)) + 1
    t_arr = np.arange(steps, dtype=np.float64) * args.dt

    s = np.zeros((steps, n), dtype=np.float64)
    v = np.zeros((steps, n), dtype=np.float64)
    a = np.zeros((steps, n), dtype=np.float64)

    # Initial single-lane platoon: vehicle 1 is the leader, vehicle index increases downstream.
    # s[0, 0] > s[0, 1] > ... > s[0, 14]
    for i in range(n):
        s[0, i] = -i * args.initial_gap
        v[0, i] = args.initial_speed
        a[0, i] = 0.0

    q_history_len = int(round(5.0 / args.dt))
    q_history = [args.initial_speed for _ in range(q_history_len)]

    rows: List[Dict] = []

    for k in range(steps - 1):
        t = t_arr[k]

        u = np.zeros(n, dtype=np.float64)
        extra_info = {
            "a_raw_model": "",
            "w_v": "",
            "w_a": "",
            "w_delta_a": "",
            "w_f": "",
            "v_pref": "",
            "vp_pred_0": "",
            "vp_pred_1s": "",
            "vp_pred_10s": "",
        }

        # Vehicle 1: externally specified head car profile.
        v_head_des = float(np.clip(head_speed_profile(t, scenario, args), args.v_min, args.v_max))
        a_head_raw = (v_head_des - v[k, 0]) / args.dt
        u[0] = apply_acc_and_jerk_limit(
            a_raw=a_head_raw,
            a_prev=a[k - 1, 0] if k > 0 else 0.0,
            args=args,
        )

        # Vehicles 2-15
        for i in range(1, n):
            gap = s[k, i - 1] - s[k, i]
            ego_v = v[k, i]
            front_v = v[k, i - 1]

            if method == "proposed" and i == H_IDX:
                # vehicle 9 controlled by proposed model
                gap_89 = s[k, P_IDX] - s[k, H_IDX]
                v_h = v[k, H_IDX]
                v_p = v[k, P_IDX]
                rel_v = v_p - v_h

                q_hist_np = np.array(q_history[-q_history_len:], dtype=np.float32)

                a_raw, info = controller.step(
                    q_history=q_hist_np,
                    gap_89=gap_89,
                    v_h=v_h,
                    v_p=v_p,
                    rel_v=rel_v,
                )

                a_prev_h = a[k - 1, H_IDX] if k > 0 else 0.0
                u[i] = apply_acc_and_jerk_limit(a_raw, a_prev_h, args)

                controller.a_prev = float(u[i])

                extra_info = info
            else:
                # OVM for normal vehicles and baseline vehicle 9
                a_raw = ovm_acceleration(gap, ego_v, front_v, args)
                a_prev_i = a[k - 1, i] if k > 0 else 0.0
                u[i] = apply_acc_and_jerk_limit(a_raw, a_prev_i, args)

        if args.add_noise:
            u += rng.normal(0.0, args.noise_scale, size=n)
            for i in range(n):
                a_prev_i = a[k - 1, i] if k > 0 else 0.0
                u[i] = apply_acc_and_jerk_limit(u[i], a_prev_i, args)

        # Dynamics update
        for i in range(n):
            a[k, i] = float(np.clip(u[i], args.a_min, args.a_max))

            v_next = v[k, i] + a[k, i] * args.dt
            v_next = float(np.clip(v_next, args.v_min, args.v_max))

            s_next = s[k, i] + v[k, i] * args.dt + 0.5 * a[k, i] * args.dt * args.dt

            v[k + 1, i] = v_next
            s[k + 1, i] = s_next

        # update last acceleration row later
        a[k + 1, :] = a[k, :]

        # update q history with vehicle 2 speed
        q_history.append(float(v[k + 1, Q_IDX]))
        if len(q_history) > q_history_len:
            q_history = q_history[-q_history_len:]

        # Log controlled pair 8-9 and whole platoon
        gap_89 = s[k, P_IDX] - s[k, H_IDX]
        rel_v_89 = v[k, P_IDX] - v[k, H_IDX]
        ttc_89 = compute_ttc(gap_89, v[k, H_IDX], v[k, P_IDX])

        jerk_h = 0.0
        if k > 0:
            jerk_h = (a[k, H_IDX] - a[k - 1, H_IDX]) / args.dt

        row = {
            "method": method,
            "scenario": scenario,
            "time": float(t),

            "s_2_q": float(s[k, Q_IDX]),
            "v_2_q": float(v[k, Q_IDX]),
            "a_2_q": float(a[k, Q_IDX]),

            "s_8_p": float(s[k, P_IDX]),
            "v_8_p": float(v[k, P_IDX]),
            "a_8_p": float(a[k, P_IDX]),

            "s_9_h": float(s[k, H_IDX]),
            "v_9_h": float(v[k, H_IDX]),
            "a_9_h": float(a[k, H_IDX]),
            "jerk_9_h": float(jerk_h),

            "gap_89": float(gap_89),
            "rel_v_89": float(rel_v_89),
            "ttc_89": float(ttc_89),
            "gap_violation_89": int(gap_89 < args.d_min),
            "ttc_violation_89": int(ttc_89 < args.ttc_threshold),

            "collision_flag": int(gap_89 <= 0.0),

            **extra_info,
        }

        # Add all vehicle speeds for heatmap
        for i in range(n):
            row[f"v_{i + 1}"] = float(v[k, i])
            row[f"s_{i + 1}"] = float(s[k, i])
            row[f"a_{i + 1}"] = float(a[k, i])

        rows.append(row)

    return rows


# ============================================================
# Metrics
# ============================================================

def summarize_rows(rows: List[Dict]) -> Dict:
    if not rows:
        return {}

    v_h = np.array([r["v_9_h"] for r in rows], dtype=np.float64)
    v_p = np.array([r["v_8_p"] for r in rows], dtype=np.float64)
    a_h = np.array([r["a_9_h"] for r in rows], dtype=np.float64)
    jerk_h = np.array([r["jerk_9_h"] for r in rows], dtype=np.float64)
    gap = np.array([r["gap_89"] for r in rows], dtype=np.float64)
    ttc = np.array([min(float(r["ttc_89"]), 30.0) for r in rows], dtype=np.float64)

    gap_violation = np.array([r["gap_violation_89"] for r in rows], dtype=np.float64)
    ttc_violation = np.array([r["ttc_violation_89"] for r in rows], dtype=np.float64)
    collision = np.array([r["collision_flag"] for r in rows], dtype=np.float64)

    speed_tv_h = float(np.sum(np.abs(np.diff(v_h)))) if len(v_h) > 1 else 0.0

    return {
        "num_steps": len(rows),

        "speed_rmse_h_p": rmse(v_h, v_p),
        "speed_mae_h_p": mae(v_h, v_p),

        "acc_rms_h": rmse(a_h, np.zeros_like(a_h)),
        "acc_abs_mean_h": float(np.mean(np.abs(a_h))),
        "acc_std_h": safe_std(a_h),

        "jerk_rms_h": rmse(jerk_h, np.zeros_like(jerk_h)),
        "jerk_abs_mean_h": float(np.mean(np.abs(jerk_h))),
        "jerk_max_abs_h": float(np.max(np.abs(jerk_h))),

        "min_gap_89": float(np.min(gap)),
        "mean_gap_89": float(np.mean(gap)),
        "gap_violation_rate": float(np.mean(gap_violation)),

        "min_ttc_89": float(np.min(ttc)),
        "mean_ttc_89": float(np.mean(ttc)),
        "ttc_violation_rate": float(np.mean(ttc_violation)),

        "collision_rate": float(np.mean(collision)),
        "collision_count": int(np.sum(collision)),

        "std_speed_h": safe_std(v_h),
        "std_speed_p": safe_std(v_p),
        "speed_std_ratio_h_over_p": safe_std(v_h) / (safe_std(v_p) + 1e-6),

        "speed_tv_h": speed_tv_h,
    }


# ============================================================
# Plots
# ============================================================

def rows_to_arrays(rows: List[Dict]):
    t = np.array([r["time"] for r in rows], dtype=np.float64)
    out = {"time": t}

    keys = [
        "v_2_q", "v_8_p", "v_9_h",
        "a_9_h", "jerk_9_h",
        "gap_89", "ttc_89",
        "w_v", "w_a", "w_delta_a", "w_f",
        "v_pref", "vp_pred_0", "vp_pred_1s", "vp_pred_10s",
    ]

    for k in keys:
        vals = []
        for r in rows:
            v = r.get(k, np.nan)
            if v == "":
                vals.append(np.nan)
            else:
                vals.append(float(v))
        out[k] = np.array(vals, dtype=np.float64)

    speed_mat = []
    for i in range(NUM_VEHICLES):
        speed_mat.append(np.array([r[f"v_{i + 1}"] for r in rows], dtype=np.float64))
    out["speed_mat"] = np.stack(speed_mat, axis=0)

    return out


def filter_time(rows: List[Dict], start: float, end: float) -> List[Dict]:
    return [r for r in rows if start <= float(r["time"]) <= end]


def plot_scenario(method_rows: Dict[str, List[Dict]], scenario: str, fig_dir: Path, args):
    base_rows = filter_time(method_rows["baseline"], args.curve_start, args.curve_end)
    prop_rows = filter_time(method_rows["proposed"], args.curve_start, args.curve_end)

    if not base_rows or not prop_rows:
        return

    base = rows_to_arrays(base_rows)
    prop = rows_to_arrays(prop_rows)

    t = base["time"]

    # 1 speed curve
    plt.figure(figsize=(12, 5))
    plt.plot(t, base["v_8_p"], label="p-IPV speed v8")
    plt.plot(t, base["v_9_h"], label="h-CAV speed baseline OVM")
    plt.plot(prop["time"], prop["v_9_h"], label="h-CAV speed proposed")
    plt.plot(t, base["v_2_q"], label="q-CHV speed v2", alpha=0.7)
    plt.xlabel("time / s")
    plt.ylabel("speed / m/s")
    plt.title(f"Speed curves - {scenario}")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / f"{scenario}_speed.png", dpi=args.dpi)
    plt.close()

    # 2 acceleration curve
    plt.figure(figsize=(12, 5))
    plt.plot(t, base["a_9_h"], label="baseline OVM")
    plt.plot(prop["time"], prop["a_9_h"], label="proposed")
    plt.xlabel("time / s")
    plt.ylabel("acceleration / m/s²")
    plt.title(f"Acceleration of vehicle 9 - {scenario}")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / f"{scenario}_acceleration.png", dpi=args.dpi)
    plt.close()

    # 3 jerk curve
    plt.figure(figsize=(12, 5))
    plt.plot(t, base["jerk_9_h"], label="baseline OVM")
    plt.plot(prop["time"], prop["jerk_9_h"], label="proposed")
    plt.xlabel("time / s")
    plt.ylabel("jerk / m/s³")
    plt.title(f"Jerk of vehicle 9 - {scenario}")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / f"{scenario}_jerk.png", dpi=args.dpi)
    plt.close()

    # 4 gap curve
    plt.figure(figsize=(12, 5))
    plt.plot(t, base["gap_89"], label="baseline OVM")
    plt.plot(prop["time"], prop["gap_89"], label="proposed")
    plt.axhline(y=args.d_min, linestyle="--", label=f"d_min={args.d_min}m")
    plt.xlabel("time / s")
    plt.ylabel("gap d_89 / m")
    plt.title(f"Gap between vehicle 8 and 9 - {scenario}")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / f"{scenario}_gap.png", dpi=args.dpi)
    plt.close()

    # 5 TTC curve
    plt.figure(figsize=(12, 5))
    plt.plot(t, np.clip(base["ttc_89"], 0, 30), label="baseline OVM")
    plt.plot(prop["time"], np.clip(prop["ttc_89"], 0, 30), label="proposed")
    plt.axhline(y=args.ttc_threshold, linestyle="--", label=f"TTC threshold={args.ttc_threshold}s")
    plt.xlabel("time / s")
    plt.ylabel("TTC / s")
    plt.title(f"TTC between vehicle 8 and 9 - {scenario}")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / f"{scenario}_ttc.png", dpi=args.dpi)
    plt.close()

    # 6 proposed dynamic weights
    plt.figure(figsize=(12, 5))
    plt.plot(prop["time"], prop["w_v"], label="w_v")
    plt.plot(prop["time"], prop["w_a"], label="w_a")
    plt.plot(prop["time"], prop["w_delta_a"], label="w_delta_a")
    plt.plot(prop["time"], prop["w_f"], label="w_f")
    plt.xlabel("time / s")
    plt.ylabel("weight")
    plt.title(f"Dynamic MPC weights - {scenario}")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / f"{scenario}_dynamic_weights.png", dpi=args.dpi)
    plt.close()

    # 7 prediction monitor
    plt.figure(figsize=(12, 5))
    plt.plot(prop["time"], prop["v_8_p"], label="true p-IPV speed v8")
    plt.plot(prop["time"], prop["vp_pred_0"], label="vp_pred_0")
    plt.plot(prop["time"], prop["vp_pred_1s"], label="vp_pred_1s")
    plt.plot(prop["time"], prop["vp_pred_10s"], label="vp_pred_10s")
    plt.xlabel("time / s")
    plt.ylabel("speed / m/s")
    plt.title(f"Prediction monitor - {scenario}")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / f"{scenario}_prediction_monitor.png", dpi=args.dpi)
    plt.close()

    # 8 speed heatmap baseline
    plt.figure(figsize=(12, 5))
    plt.imshow(
        base["speed_mat"],
        aspect="auto",
        origin="lower",
        extent=[base["time"][0], base["time"][-1], 1, NUM_VEHICLES],
    )
    plt.colorbar(label="speed / m/s")
    plt.xlabel("time / s")
    plt.ylabel("vehicle id")
    plt.title(f"Spatial-temporal speed heatmap - baseline - {scenario}")
    plt.tight_layout()
    plt.savefig(fig_dir / f"{scenario}_speed_heatmap_baseline.png", dpi=args.dpi)
    plt.close()

    # 9 speed heatmap proposed
    plt.figure(figsize=(12, 5))
    plt.imshow(
        prop["speed_mat"],
        aspect="auto",
        origin="lower",
        extent=[prop["time"][0], prop["time"][-1], 1, NUM_VEHICLES],
    )
    plt.colorbar(label="speed / m/s")
    plt.xlabel("time / s")
    plt.ylabel("vehicle id")
    plt.title(f"Spatial-temporal speed heatmap - proposed - {scenario}")
    plt.tight_layout()
    plt.savefig(fig_dir / f"{scenario}_speed_heatmap_proposed.png", dpi=args.dpi)
    plt.close()


def plot_summary_heatmap(summary_rows: List[Dict], out_dir: Path, args):
    fig_dir = ensure_dir(out_dir / "figures" / "summary_heatmaps")

    scenarios = sorted(set(r["scenario"] for r in summary_rows))
    methods = ["baseline", "proposed"]

    metrics = [
        "speed_rmse_h_p",
        "acc_rms_h",
        "jerk_rms_h",
        "min_gap_89",
        "gap_violation_rate",
        "min_ttc_89",
        "ttc_violation_rate",
        "speed_std_ratio_h_over_p",
        "speed_tv_h",
    ]

    for method in methods:
        mat = np.full((len(scenarios), len(metrics)), np.nan)

        for i, sc in enumerate(scenarios):
            row = next((r for r in summary_rows if r["method"] == method and r["scenario"] == sc), None)
            if row is None:
                continue
            for j, m in enumerate(metrics):
                mat[i, j] = float(row[m])

        plt.figure(figsize=(13, max(4, len(scenarios) * 0.65)))
        im = plt.imshow(mat, aspect="auto")
        plt.colorbar(im)
        plt.xticks(np.arange(len(metrics)), metrics, rotation=45, ha="right")
        plt.yticks(np.arange(len(scenarios)), scenarios)
        plt.title(f"Metrics heatmap - {method}")
        plt.tight_layout()
        plt.savefig(fig_dir / f"metrics_heatmap_{method}.png", dpi=args.dpi)
        plt.close()

    lower_is_better = {
        "speed_rmse_h_p",
        "acc_rms_h",
        "jerk_rms_h",
        "gap_violation_rate",
        "ttc_violation_rate",
        "speed_std_ratio_h_over_p",
        "speed_tv_h",
    }

    higher_is_better = {
        "min_gap_89",
        "min_ttc_89",
    }

    imp = np.full((len(scenarios), len(metrics)), np.nan)

    for i, sc in enumerate(scenarios):
        base = next((r for r in summary_rows if r["method"] == "baseline" and r["scenario"] == sc), None)
        prop = next((r for r in summary_rows if r["method"] == "proposed" and r["scenario"] == sc), None)

        if base is None or prop is None:
            continue

        for j, m in enumerate(metrics):
            b = float(base[m])
            p = float(prop[m])
            denom = abs(b) + 1e-6

            if m in lower_is_better:
                imp[i, j] = 100.0 * (b - p) / denom
            elif m in higher_is_better:
                imp[i, j] = 100.0 * (p - b) / denom

    plt.figure(figsize=(13, max(4, len(scenarios) * 0.65)))
    im = plt.imshow(imp, aspect="auto", vmin=-100, vmax=100)
    plt.colorbar(im, label="improvement %, positive = proposed better")
    plt.xticks(np.arange(len(metrics)), metrics, rotation=45, ha="right")
    plt.yticks(np.arange(len(scenarios)), scenarios)
    plt.title("Proposed improvement over OVM baseline")
    plt.tight_layout()
    plt.savefig(fig_dir / "improvement_proposed_vs_ovm.png", dpi=args.dpi)
    plt.close()


# ============================================================
# Main
# ============================================================

def main():
    args = parse_args()

    out_dir = ensure_dir(Path(args.out))
    csv_dir = ensure_dir(out_dir / "csv")
    fig_dir = ensure_dir(out_dir / "figures")

    scenarios = [s.strip() for s in args.scenarios.split(",") if s.strip()]

    print("[INFO] output:", out_dir)
    print("[INFO] scenarios:", scenarios)
    print("[INFO] vehicles:", NUM_VEHICLES)
    print(f"[INFO] q={Q_ID}, p={P_ID}, h={H_ID}")
    print("[INFO] dt:", args.dt)
    print("[INFO] total_time:", args.total_time)
    print("[INFO] jerk_limit:", args.jerk_limit)

    normalizer = Normalizer(args.processed)
    controller = ProposedController(args, normalizer)

    all_rows: List[Dict] = []
    summary_rows: List[Dict] = []

    for scenario in scenarios:
        print(f"[INFO] simulate scenario: {scenario}")

        baseline_rows = simulate_one(
            scenario=scenario,
            method="baseline",
            args=args,
            controller=None,
        )

        # Reset model controller previous acceleration before each proposed scenario
        controller.a_prev = 0.0

        proposed_rows = simulate_one(
            scenario=scenario,
            method="proposed",
            args=args,
            controller=controller,
        )

        write_csv(csv_dir / f"{scenario}_baseline.csv", baseline_rows)
        write_csv(csv_dir / f"{scenario}_proposed.csv", proposed_rows)

        all_rows.extend(baseline_rows)
        all_rows.extend(proposed_rows)

        base_sum = summarize_rows(baseline_rows)
        prop_sum = summarize_rows(proposed_rows)

        base_sum["method"] = "baseline"
        base_sum["scenario"] = scenario

        prop_sum["method"] = "proposed"
        prop_sum["scenario"] = scenario

        summary_rows.append(base_sum)
        summary_rows.append(prop_sum)

        plot_scenario(
            method_rows={
                "baseline": baseline_rows,
                "proposed": proposed_rows,
            },
            scenario=scenario,
            fig_dir=fig_dir,
            args=args,
        )

    write_csv(out_dir / "all_rows.csv", all_rows)
    write_csv(out_dir / "summary_by_scenario.csv", summary_rows)

    # Overall summary
    overall_rows = []

    for method in ["baseline", "proposed"]:
        rows = [r for r in all_rows if r["method"] == method]
        row = summarize_rows(rows)
        row["method"] = method
        row["scenario"] = "overall"
        overall_rows.append(row)

    write_csv(out_dir / "summary_overall.csv", overall_rows)

    plot_summary_heatmap(summary_rows, out_dir, args)

    save_json(
        out_dir / "run_config.json",
        {
            "processed": args.processed,
            "ckpt": args.ckpt,
            "num_vehicles": NUM_VEHICLES,
            "q_id": Q_ID,
            "p_id": P_ID,
            "h_id": H_ID,
            "dt": args.dt,
            "total_time": args.total_time,
            "mpc_horizon": args.mpc_horizon,
            "mpc_seconds": args.mpc_seconds,
            "jerk_limit": args.jerk_limit,
            "d_min": args.d_min,
            "ttc_threshold": args.ttc_threshold,
            "scenarios": scenarios,
            "fairness": {
                "baseline": "all 15 vehicles use OVM",
                "proposed": "vehicle 9 uses learned model; all other vehicles use OVM",
                "same_initial_state": True,
                "same_head_profile": True,
                "same_ovm_parameters": True,
                "same_physical_limits": True,
                "same_jerk_limit": True,
            },
        },
    )

    print("[DONE] saved to:", out_dir)
    print("[DONE] summary:", out_dir / "summary_overall.csv")
    print("[DONE] figures:", fig_dir)
    print("[DONE] csv:", csv_dir)


if __name__ == "__main__":
    main()