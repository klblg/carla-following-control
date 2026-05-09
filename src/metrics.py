from __future__ import annotations

from typing import Dict

import torch


def rmse(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(torch.mean((x - y) ** 2) + 1e-9)


def mae(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return torch.mean(torch.abs(x - y))


def batch_metrics(out: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
    a = out["a_seq"]
    vp = out["vp_pred"]

    mpc_horizon = a.shape[1]
    a_ref = batch["a_ref"][:, :mpc_horizon]
    vp_ref = batch["vp_ref"]

    if mpc_horizon > 1:
        delta_a = a[:, 1:] - a[:, :-1]
        delta_a_rms = torch.sqrt(torch.mean(delta_a.detach() ** 2) + 1e-9)
    else:
        delta_a_rms = torch.tensor(0.0, device=a.device)

    weights = out["weights"].detach().mean(dim=0).cpu().tolist()

    return {
        "vp_rmse": float(rmse(vp.detach(), vp_ref.detach()).cpu()),
        "vp_mae": float(mae(vp.detach(), vp_ref.detach()).cpu()),
        "acc_rmse": float(rmse(a.detach(), a_ref.detach()).cpu()),
        "acc_mae": float(mae(a.detach(), a_ref.detach()).cpu()),
        "delta_a_rms": float(delta_a_rms.cpu()),
        "min_gap": float(out["d_seq"].detach().min().cpu()),
        "mean_v_pref": float(out["v_pref"].detach().mean().cpu()),
        "safety_violation_mean": float(out["safety_violation"].detach().mean().cpu()),
        "mean_weights_wv_wa_wdeltaa_wf": [float(x) for x in weights],
    }


def average_metric_dict(items):
    if not items:
        return {}

    out = {}
    for k in items[0].keys():
        if isinstance(items[0][k], list):
            n = len(items[0][k])
            out[k] = [sum(d[k][i] for d in items) / len(items) for i in range(n)]
        else:
            out[k] = sum(d[k] for d in items) / len(items)

    return out