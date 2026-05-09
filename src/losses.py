from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F

from .config import TrainConfig, MPCConfig


def compute_losses(
    out: Dict[str, torch.Tensor],
    batch: Dict[str, torch.Tensor],
    train_cfg: TrainConfig,
    mpc_cfg: MPCConfig,
) -> Dict[str, torch.Tensor]:
    """
    Outer-loop controller loss.

    Prediction loss is NOT used in outer training.
    The only optimized outer loss is imitation loss:

        L_outer = MSE(a_h^*, a_h^demo)

    batch["a_ref"] has 200 steps for 10 s.
    out["a_seq"] has mpc_horizon steps, e.g. 20 steps for 1 s.
    So imitation loss only uses batch["a_ref"][:, :mpc_horizon].
    """
    del train_cfg

    a_pred = out["a_seq"]
    mpc_horizon = a_pred.shape[1]
    a_ref_mpc = batch["a_ref"][:, :mpc_horizon]

    action_loss = F.mse_loss(a_pred, a_ref_mpc)

    with torch.no_grad():
        vp_ref = batch["vp_ref"]
        speed_loss = F.mse_loss(out["vp_pred"], vp_ref)

        safety_violation = out.get("safety_violation")
        if safety_violation is None:
            safety_monitor = torch.tensor(0.0, device=action_loss.device)
        else:
            safety_monitor = safety_violation.mean()

        min_gap_margin = (out["d_seq"] - mpc_cfg.d_min).min()

    return {
        "loss": action_loss,
        "action_loss": action_loss,
        "speed_loss_monitor": speed_loss,
        "safety_violation_monitor": safety_monitor,
        "min_gap_margin_monitor": min_gap_margin,
    }