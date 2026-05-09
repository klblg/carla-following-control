from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn

from .config import MPCConfig


class DifferentiableQPMPCLayer(nn.Module):
    r"""
    Differentiable longitudinal MPC layer for adaptive smooth following.

    Unified notation used in the project:
      h: host / ego vehicle
      p: preceding vehicle, i.e. the direct front vehicle of h

    Inputs:
      state  = [S_p - S_h, v_h, v_p, v_p - v_h] in physical units
      vp_ref = predicted or oracle future preceding-vehicle speed sequence
               [v_{p,0}, ..., v_{p,N}], shape (B, N+1)
      weights = [w_v, w_a, w_delta_a, w_f], shape (B, 4)
      a_prev  = previous acceleration a_{-1}, shape (B, 1)

    Host dynamics:
      S_{h,k+1} = S_{h,k} + v_{h,k} dt + 0.5 a_k dt^2
      v_{h,k+1} = v_{h,k} + a_k dt

    The prediction of p is not tracked directly. It is first converted into a
    safe preferred speed v_pref:

      v_pref = clip((d_0 + dt * sum_k v_{p,k} - d_min) / (N dt), v_min, v_max)

    This means the host tracks a smooth/safe reference speed rather than
    copying the front vehicle's instantaneous speed wave.

    MPC objective:
      J = sum_{k=0}^{N-1} [
            w_v (v_{h,k} - v_pref)^2
          + w_a a_k^2
          + w_delta_a (a_k - a_{k-1})^2
          ] / N
          + w_f (v_{h,N} - v_pref)^2

    Because the dynamics are linear and the cost is quadratic, the unconstrained
    problem is a small QP. This layer builds H a = -g and solves it with
    torch.linalg.solve, so gradients flow through v_pref, predicted v_p, and the
    dynamic weights. Acceleration limits are applied by a smooth tanh squashing
    to [a_min, a_max]. Speed limits are applied in rollout with torch.clamp.
    """

    def __init__(self, cfg: MPCConfig):
        super().__init__()
        self.cfg = cfg
        self._build_constant_matrices()

    def _build_constant_matrices(self) -> None:
        N = self.cfg.horizon
        dt = self.cfg.dt

        # V[k,j] is coefficient of a_j in v_{h,k}, k=0..N.
        V = torch.zeros(N + 1, N, dtype=torch.float32)
        for k in range(N + 1):
            for j in range(N):
                if j < k:
                    V[k, j] = dt

        # Jerk matrix produces [a_0-a_{-1}, a_1-a_0, ..., a_{N-1}-a_{N-2}].
        J = torch.zeros(N, N, dtype=torch.float32)
        J[0, 0] = 1.0
        for k in range(1, N):
            J[k, k] = 1.0
            J[k, k - 1] = -1.0

        self.register_buffer("V_stage", V[:-1])          # (N, N)
        self.register_buffer("V_term", V[-1:])           # (1, N)
        self.register_buffer("I", torch.eye(N, dtype=torch.float32))
        self.register_buffer("J", J)

    def compute_v_pref(self, state: torch.Tensor, vp_ref: torch.Tensor) -> torch.Tensor:
        """Compute v_pref from predicted preceding-vehicle speed in differentiable form."""
        cfg = self.cfg
        N = cfg.horizon
        d0 = state[:, 0:1]
        vp_stage = vp_ref[:, :N]
        front_travel = cfg.dt * vp_stage.sum(dim=1, keepdim=True)
        v_pref_raw = (d0 + front_travel - cfg.d_min) / (N * cfg.dt)
        return torch.clamp(v_pref_raw, min=cfg.v_min, max=cfg.v_max)

    def rollout(self, state: torch.Tensor, vp_ref: torch.Tensor, a_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        cfg = self.cfg
        B, N = a_seq.shape
        d = state[:, 0]
        vh = state[:, 1]
        d_list = [d]
        vh_list = [vh]
        for k in range(N):
            vp_k = vp_ref[:, k]
            a_k = a_seq[:, k]
            # d_k = S_{p,k} - S_{h,k}
            d = d + cfg.dt * (vp_k - vh) - 0.5 * a_k * cfg.dt * cfg.dt
            vh = torch.clamp(vh + cfg.dt * a_k, min=cfg.v_min, max=cfg.v_max)
            d_list.append(d)
            vh_list.append(vh)
        return torch.stack(d_list, dim=1), torch.stack(vh_list, dim=1)

    @staticmethod
    def _mtm(M: torch.Tensor) -> torch.Tensor:
        return M.transpose(0, 1) @ M

    @staticmethod
    def _mtb(M: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        # M: (R,N), b: (B,R) -> (B,N), equal to M^T b for each batch item.
        return b @ M

    def solve_qp(self, state: torch.Tensor, vp_ref: torch.Tensor, weights: torch.Tensor, a_prev: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        B = state.shape[0]
        N = cfg.horizon
        dtype, device = state.dtype, state.device

        V_stage = self.V_stage.to(device=device, dtype=dtype)
        V_term = self.V_term.to(device=device, dtype=dtype)
        I = self.I.to(device=device, dtype=dtype)
        J = self.J.to(device=device, dtype=dtype)

        M_speed = V_stage
        M_acc = I
        M_delta_a = J
        M_term = V_term

        vh0 = state[:, 1:2]
        v_pref = self.compute_v_pref(state, vp_ref)
        v_pref_stage = v_pref.expand(B, N)

        b_speed = vh0 - v_pref_stage
        b_acc = torch.zeros(B, N, device=device, dtype=dtype)
        b_delta_a = torch.zeros(B, N, device=device, dtype=dtype)
        b_delta_a[:, 0:1] = -a_prev
        b_term = vh0 - v_pref

        w_v, w_a, w_delta_a, w_f = [weights[:, i].view(B, 1, 1) for i in range(4)]

        H_base = (
            w_v * self._mtm(M_speed).view(1, N, N) / N
            + w_a * self._mtm(M_acc).view(1, N, N) / N
            + w_delta_a * self._mtm(M_delta_a).view(1, N, N) / N
            + w_f * self._mtm(M_term).view(1, N, N)
        )
        eps = 1e-4
        H = H_base + eps * I.view(1, N, N)

        g = (
            weights[:, 0:1] * self._mtb(M_speed, b_speed) / N
            + weights[:, 1:2] * self._mtb(M_acc, b_acc) / N
            + weights[:, 2:3] * self._mtb(M_delta_a, b_delta_a) / N
            + weights[:, 3:4] * self._mtb(M_term, b_term)
        )

        a_unc = torch.linalg.solve(H, -g.unsqueeze(-1)).squeeze(-1)

        # Smooth asymmetric box constraint for acceleration.
        mid = (cfg.a_max + cfg.a_min) / 2.0
        half = (cfg.a_max - cfg.a_min) / 2.0
        return mid + half * torch.tanh((a_unc - mid) / (half + 1e-6))

    def objective(self, state: torch.Tensor, vp_ref: torch.Tensor, weights: torch.Tensor, a_seq: torch.Tensor, a_prev: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        w_v, w_a, w_delta_a, w_f = [weights[:, i] for i in range(4)]
        d_seq, vh_seq = self.rollout(state, vp_ref, a_seq)
        del d_seq  # d is monitored in forward; it is not part of the current cost.
        vh_stage = vh_seq[:, :-1]
        v_pref = self.compute_v_pref(state, vp_ref)
        speed_cost = ((vh_stage - v_pref) ** 2).mean(dim=1)
        acc_cost = (a_seq ** 2).mean(dim=1)
        delta_a = torch.cat([a_seq[:, :1] - a_prev, a_seq[:, 1:] - a_seq[:, :-1]], dim=1)
        delta_a_cost = (delta_a ** 2).mean(dim=1)
        terminal_cost = (vh_seq[:, -1] - v_pref.squeeze(1)) ** 2
        return w_v * speed_cost + w_a * acc_cost + w_delta_a * delta_a_cost + w_f * terminal_cost

    def forward(self, state: torch.Tensor, vp_ref: torch.Tensor, weights: torch.Tensor, a_prev: torch.Tensor) -> Dict[str, torch.Tensor]:
        a_seq = self.solve_qp(state, vp_ref, weights, a_prev)
        d_seq, vh_seq = self.rollout(state, vp_ref, a_seq)
        v_pref = self.compute_v_pref(state, vp_ref)
        safety_violation = torch.relu(self.cfg.d_min - d_seq)
        return {
            "a_seq": a_seq,
            "d_seq": d_seq,
            "vh_seq": vh_seq,
            "v_pref": v_pref,
            "safety_violation": safety_violation,
            "mpc_cost": self.objective(state, vp_ref, weights, a_seq, a_prev),
        }


# Backward-compatible name used by earlier code.
DifferentiablePGDMPC = DifferentiableQPMPCLayer
