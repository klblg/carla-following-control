from pathlib import Path
import sys

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import MPCConfig, ModelConfig
from src.models import AdaptiveSmoothFollower


def _grad_norm(module):
    total = 0.0
    for p in module.parameters():
        if p.grad is not None:
            total += float(p.grad.detach().abs().sum())
    return total


def test_backward_reaches_predictor_and_weight_head():
    torch.set_num_threads(1)
    B, past_frames, N = 4, 100, 20
    # Keep v_pref away from clamp saturation so gradients can flow through vp_pred.
    state = torch.tensor([[45.0, 8.0, 8.5, 0.5]]).repeat(B, 1)
    model = AdaptiveSmoothFollower(ModelConfig(hidden=16), MPCConfig(horizon=N, dt=0.5, d_min=5.0, v_max=30.0))
    batch = {
        "past_v_m": torch.randn(B, past_frames, 1),
        "state": state,
        "state_norm": torch.randn(B, 4),
        "vp_ref": torch.ones(B, N + 1) * 8.5,
        "a_ref": torch.zeros(B, N),
        "a_prev": torch.zeros(B, 1),
    }
    out = model(batch)
    loss = F.mse_loss(out["a_seq"], batch["a_ref"])
    loss.backward()
    assert _grad_norm(model.weight_head) > 0.0
    assert _grad_norm(model.front_speed_head) > 0.0
    assert _grad_norm(model.encoder) > 0.0


if __name__ == "__main__":
    test_backward_reaches_predictor_and_weight_head()
    print("smoke_backward passed")
