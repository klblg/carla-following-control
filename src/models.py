from __future__ import annotations

from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn

from .config import ModelConfig, MPCConfig
from .torch_mpc import DifferentiableQPMPCLayer


class UpstreamHistoryEncoder(nn.Module):
    r"""
    LSTM encoder for the upstream historical speed sequence V_q^{past}.

    Input shape:  (B, T_past, 1)
    Output shape: (B, hidden)
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        layers = cfg.rnn_layers
        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=cfg.hidden,
            num_layers=layers,
            batch_first=True,
            dropout=cfg.dropout if layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(cfg.hidden)

    def forward(self, past_v_m_norm: torch.Tensor) -> torch.Tensor:
        _, (h_n, _) = self.lstm(past_v_m_norm)
        return self.norm(h_n[-1])


class FrontSpeedHead(nn.Module):
    r"""
    Predict future speed of the preceding vehicle p:
        V_q^{past} -> LSTM -> MLP -> \hat{V}_p, k=0..N_pred.

    predictor_horizon = 200  -> 10 s prediction at 0.05 s
    mpc_horizon       = 20   -> 1 s MPC at 0.05 s
    """

    def __init__(self, horizon: int, cfg: ModelConfig):
        super().__init__()
        self.v_max = cfg.v_max
        self.horizon = horizon
        self.head = nn.Sequential(
            nn.Linear(cfg.hidden, cfg.hidden),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden, horizon + 1),
        )

    def forward(self, z_m: torch.Tensor) -> torch.Tensor:
        raw = self.head(z_m)
        return self.v_max * torch.sigmoid(raw)


class DynamicMPCWeightHead(nn.Module):
    r"""
    MLP module for dynamic MPC cost weights:
        [LSTM embedding, current state, predicted p-speed shape]
        -> [w_v, w_a, w_delta_a, w_f]

    The weight MLP sees the full predicted 10 s speed sequence,
    while the MPC only uses the first 1 s segment.
    """

    def __init__(self, state_dim: int, cfg: ModelConfig):
        super().__init__()
        in_dim = cfg.hidden + state_dim + 5
        self.net = nn.Sequential(
            nn.Linear(in_dim, cfg.hidden),
            nn.SiLU(),
            nn.LayerNorm(cfg.hidden),
            nn.Linear(cfg.hidden, cfg.hidden),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden, 4),
        )
        self.register_buffer("w_min", torch.tensor([0.05, 0.05, 0.30, 0.05], dtype=torch.float32))
        self.register_buffer("w_max", torch.tensor([6.00, 2.00, 8.00, 8.00], dtype=torch.float32))

    @staticmethod
    def _vp_shape_features(vp_pred: torch.Tensor) -> torch.Tensor:
        vp_mean = vp_pred.mean(dim=1, keepdim=True) / 20.0
        vp_std = vp_pred.std(dim=1, keepdim=True) / 10.0
        vp_slope = (vp_pred[:, -1:] - vp_pred[:, :1]) / 10.0
        vp_min = vp_pred.min(dim=1, keepdim=True).values / 20.0
        vp_max = vp_pred.max(dim=1, keepdim=True).values / 20.0
        return torch.cat([vp_mean, vp_std, vp_slope, vp_min, vp_max], dim=1)

    def forward(self, z_m: torch.Tensor, state_norm: torch.Tensor, vp_pred: torch.Tensor) -> torch.Tensor:
        feats = torch.cat([z_m, state_norm, self._vp_shape_features(vp_pred)], dim=1)
        raw = self.net(feats)
        return self.w_min + (self.w_max - self.w_min) * torch.sigmoid(raw)


class AdaptiveSmoothFollower(nn.Module):
    r"""
    End-to-end longitudinal following model:

        V_q^{past}(5s)
          -> LSTM predictor -> \hat{V}_p(10s, N_pred=200)
          -> dynamic weight MLP uses full \hat{V}_p(10s)
          -> MPC uses first 1s \hat{V}_p^{mpc}, N_mpc=20
          -> a_h^*
    """

    def __init__(
        self,
        model_cfg: ModelConfig,
        predictor_horizon: int | MPCConfig,
        mpc_cfg: Optional[MPCConfig] = None,
        use_gt_vp: bool = False,
        fixed_weights: Optional[Sequence[float]] = None,
    ):
        super().__init__()

        # Backward compatibility:
        # old code called AdaptiveSmoothFollower(model_cfg, mpc_cfg).
        if mpc_cfg is None:
            if not isinstance(predictor_horizon, MPCConfig):
                raise TypeError("When mpc_cfg is omitted, the second argument must be an MPCConfig.")
            mpc_cfg = predictor_horizon
            predictor_horizon = mpc_cfg.horizon

        predictor_horizon = int(predictor_horizon)
        if mpc_cfg.horizon > predictor_horizon:
            raise ValueError(
                f"mpc horizon ({mpc_cfg.horizon}) must be <= predictor horizon ({predictor_horizon})."
            )

        self.use_gt_vp = use_gt_vp
        self.predictor_horizon = predictor_horizon
        self.mpc_horizon = mpc_cfg.horizon

        self.encoder = UpstreamHistoryEncoder(model_cfg)
        self.front_speed_head = FrontSpeedHead(predictor_horizon, model_cfg)
        self.weight_head = DynamicMPCWeightHead(state_dim=4, cfg=model_cfg)
        self.mpc = DifferentiableQPMPCLayer(mpc_cfg)

        if fixed_weights is None:
            self.fixed_weights = None
        else:
            fw = torch.tensor(list(fixed_weights), dtype=torch.float32).view(1, 4)
            self.register_buffer("fixed_weights", fw)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        past = batch["past_v_m"]
        state = batch["state"]
        state_norm = batch["state_norm"]
        a_prev = batch["a_prev"]

        z_m = self.encoder(past)

        # Full 10 s prediction: [B, 201]
        vp_pred = self.front_speed_head(z_m)

        # Dynamic weights use full 10 s future prediction.
        if self.fixed_weights is None:
            weights = self.weight_head(z_m, state_norm, vp_pred)
        else:
            weights = self.fixed_weights.to(device=state.device, dtype=state.dtype).expand(state.shape[0], -1)

        # MPC only uses first 1 s: [B, 21]
        if self.use_gt_vp:
            vp_mpc_full = batch["vp_ref"]
        else:
            vp_mpc_full = vp_pred

        vp_mpc = vp_mpc_full[:, : self.mpc_horizon + 1]

        mpc_out = self.mpc(state, vp_mpc, weights, a_prev)

        return {
            "vp_pred": vp_pred,     # full 10 s prediction
            "vp_mpc": vp_mpc,       # first 1 s used by MPC
            "weights": weights,
            **mpc_out,
        }


UpstreamSpeedPredictor = FrontSpeedHead
DynamicWeightNet = DynamicMPCWeightHead