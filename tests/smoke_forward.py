from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import MPCConfig, ModelConfig
from src.models import AdaptiveSmoothFollower


def test_forward_shapes():
    torch.set_num_threads(1)
    B, past_frames, N = 4, 100, 20
    model = AdaptiveSmoothFollower(ModelConfig(hidden=16), MPCConfig(horizon=N, dt=0.5))
    batch = {
        "past_v_m": torch.randn(B, past_frames, 1),
        "state": torch.tensor([[20.0, 8.0, 8.5, 0.5]]).repeat(B, 1),
        "state_norm": torch.randn(B, 4),
        "vp_ref": torch.ones(B, N + 1) * 8.5,
        "a_ref": torch.zeros(B, N),
        "a_prev": torch.zeros(B, 1),
    }
    out = model(batch)
    assert out["vp_pred"].shape == (B, N + 1)
    assert out["weights"].shape == (B, 4)
    assert out["v_pref"].shape == (B, 1)
    assert out["a_seq"].shape == (B, N)
    assert torch.isfinite(out["a_seq"]).all()


if __name__ == "__main__":
    test_forward_shapes()
    print("smoke_forward passed")
