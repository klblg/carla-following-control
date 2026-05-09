from __future__ import annotations

"""
Exact CasADi/OptLayer-style differentiable MPC for the following problem.

Why this file exists:
- The uploaded OptLayer implements the useful idea: solve an MPC inside forward(), then use the
  optimizer sensitivity dU*/dtheta in backward().
- Your following problem needs predicted front speed \hat{v}_{p,k} inside the dynamics
  d_{k+1}=d_k+dt(\hat v_{p,k}-v_{h,k}). The original diffopt.py accepts dyn_fn(x,u) only,
  so this adapter extends it to dyn_fn(x,u,theta,k).

Default training uses src/torch_mpc.py because it runs without CasADi and is easier on Windows.
This file is for OptLayer-based verification/ablation or a smaller-batch training run.
"""

from dataclasses import dataclass
from typing import Callable, List, Optional

import numpy as np
import torch

try:  # optional dependency
    import casadi as ca
except Exception as e:  # pragma: no cover
    ca = None
    _CASADI_IMPORT_ERROR = e

from .config import MPCConfig


@dataclass
class CasadiSolverConfig:
    solver: str = "ipopt"
    opts: Optional[dict] = None


class ThetaDynCasadiMPCProblem:
    """
    Single-sample differentiable MPC with theta-dependent dynamics.

    min_{X,U} Σ l(x_k,u_k,theta,k) + l_T(x_N,theta)
    s.t. x_0=x0, x_{k+1}=f(x_k,u_k,theta,k), bounds.
    """
    def __init__(
        self,
        nx: int,
        nu: int,
        ntheta: int,
        N: int,
        dyn_fn: Callable,
        stage_cost_fn: Callable,
        term_cost_fn: Callable,
        u_lb: np.ndarray,
        u_ub: np.ndarray,
        x_lb: Optional[np.ndarray] = None,
        x_ub: Optional[np.ndarray] = None,
        solver_cfg: CasadiSolverConfig = CasadiSolverConfig(),
    ):
        if ca is None:
            raise ImportError(f"casadi is required for OptLayer MPC: {_CASADI_IMPORT_ERROR}")
        self.nx, self.nu, self.ntheta, self.N = nx, nu, ntheta, N
        self.opti = ca.Opti()
        self.x0 = self.opti.parameter(nx)
        self.theta = self.opti.parameter(ntheta)
        self.X = self.opti.variable(nx, N + 1)
        self.U = self.opti.variable(nu, N)
        self.opti.subject_to(self.X[:, 0] == self.x0)
        for k in range(N):
            self.opti.subject_to(self.X[:, k + 1] == dyn_fn(self.X[:, k], self.U[:, k], self.theta, k))
            self.opti.subject_to(self.U[:, k] >= np.asarray(u_lb).reshape(nu))
            self.opti.subject_to(self.U[:, k] <= np.asarray(u_ub).reshape(nu))
            if x_lb is not None:
                self.opti.subject_to(self.X[:, k] >= np.asarray(x_lb).reshape(nx))
            if x_ub is not None:
                self.opti.subject_to(self.X[:, k] <= np.asarray(x_ub).reshape(nx))
        if x_lb is not None:
            self.opti.subject_to(self.X[:, N] >= np.asarray(x_lb).reshape(nx))
        if x_ub is not None:
            self.opti.subject_to(self.X[:, N] <= np.asarray(x_ub).reshape(nx))

        J = 0
        for k in range(N):
            J += stage_cost_fn(self.X[:, k], self.U[:, k], self.theta, k)
        J += term_cost_fn(self.X[:, N], self.theta)
        self.opti.minimize(J)

        opts = solver_cfg.opts or {"ipopt.print_level": 0, "print_time": 0, "ipopt.sb": "yes"}
        self.opti.solver(solver_cfg.solver, opts)

        self.F = self.opti.to_function(
            "following_F",
            [self.x0, self.theta, self.U, self.X],
            [self.U],
            ["x0", "theta", "U_init", "X_init"],
            ["U_star"],
        )
        U_star_sym = self.F(self.x0, self.theta, self.U, self.X)
        dU_dtheta = ca.jacobian(ca.vec(U_star_sym), self.theta)
        self.B = ca.Function(
            "following_dU_dtheta",
            [self.x0, self.theta, self.U, self.X],
            [dU_dtheta],
            ["x0", "theta", "U_init", "X_init"],
            ["dU_dtheta"],
        )

    def solve_u_np(self, x0, theta, U_init, X_init):
        U_star = self.F(
            np.asarray(x0, dtype=np.float64).reshape(self.nx),
            np.asarray(theta, dtype=np.float64).reshape(self.ntheta),
            np.asarray(U_init, dtype=np.float64).reshape(self.nu, self.N),
            np.asarray(X_init, dtype=np.float64).reshape(self.nx, self.N + 1),
        )
        return np.array(U_star).reshape(self.nu * self.N)

    def dU_dtheta_np(self, x0, theta, U_init, X_init):
        G = self.B(
            np.asarray(x0, dtype=np.float64).reshape(self.nx),
            np.asarray(theta, dtype=np.float64).reshape(self.ntheta),
            np.asarray(U_init, dtype=np.float64).reshape(self.nu, self.N),
            np.asarray(X_init, dtype=np.float64).reshape(self.nx, self.N + 1),
        )
        return np.array(G).reshape(self.nu * self.N, self.ntheta)


class OptLayerFollowingFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, problem: ThetaDynCasadiMPCProblem, x0, theta, U_init, X_init):
        device, dtype = theta.device, theta.dtype
        if x0.dim() == 1:
            x0_b = x0.unsqueeze(0)
            theta_b = theta.unsqueeze(0) if theta.dim() == 1 else theta
            U_b = U_init.unsqueeze(0)
            X_b = X_init.unsqueeze(0)
            squeeze = True
        else:
            x0_b, theta_b, U_b, X_b = x0, theta, U_init, X_init
            squeeze = False
        outs: List[np.ndarray] = []
        sens: List[np.ndarray] = []
        for i in range(x0_b.shape[0]):
            x0_np = x0_b[i].detach().cpu().numpy()
            th_np = theta_b[i].detach().cpu().numpy()
            U_np = U_b[i].detach().cpu().numpy().reshape(problem.nu, problem.N)
            X_np = X_b[i].detach().cpu().numpy().reshape(problem.nx, problem.N + 1)
            outs.append(problem.solve_u_np(x0_np, th_np, U_np, X_np))
            sens.append(problem.dU_dtheta_np(x0_np, th_np, U_np, X_np))
        U = torch.tensor(np.stack(outs), dtype=dtype, device=device)
        dUdtheta = torch.tensor(np.stack(sens), dtype=dtype, device=device)
        ctx.save_for_backward(dUdtheta)
        return U.squeeze(0) if squeeze else U

    @staticmethod
    def backward(ctx, grad_U):
        (dUdtheta,) = ctx.saved_tensors
        if grad_U.dim() == 1:
            grad_U = grad_U.unsqueeze(0)
        grad_theta = torch.einsum("bi,bij->bj", grad_U, dUdtheta)
        return None, None, grad_theta, None, None


class OptLayerFollowingMPC(torch.nn.Module):
    """
    Module interface similar to DifferentiablePGDMPC.
    Input theta is assembled from vp_ref and weights; output has a_seq.
    """
    def __init__(self, cfg: MPCConfig):
        super().__init__()
        self.cfg = cfg
        self.problem = build_following_problem(cfg)

    def forward(self, state, vp_ref, weights, a_prev):
        B, N = vp_ref.shape[0], self.cfg.horizon
        theta = torch.cat([vp_ref, weights], dim=1)
        # OptLayer state includes a_prev so jerk is exact: x=[d,v_h,a_prev]
        x0 = torch.cat([state[:, 0:1], state[:, 1:2], a_prev], dim=1)
        U_init = torch.zeros(B, N, dtype=state.dtype, device=state.device)
        # simple warm start X_init
        X_init = torch.zeros(B, 3 * (N + 1), dtype=state.dtype, device=state.device)
        U = OptLayerFollowingFunction.apply(self.problem, x0, theta, U_init, X_init)
        a_seq = U.reshape(B, N)
        return {"a_seq": a_seq}


def build_following_problem(cfg: MPCConfig) -> ThetaDynCasadiMPCProblem:
    if ca is None:
        raise ImportError(f"casadi is required for OptLayer MPC: {_CASADI_IMPORT_ERROR}")
    N = cfg.horizon
    nx, nu = 3, 1  # x=[d, v_h, a_prev]
    ntheta = (N + 1) + 5  # vp_ref + weights

    def dyn_fn(x, u, theta, k):
        d, vh, _ap = x[0], x[1], x[2]
        vp_k = theta[k]
        a = u[0]
        d_next = d + cfg.dt * (vp_k - vh)
        vh_next = vh + cfg.dt * a
        return ca.vertcat(d_next, vh_next, a)

    def stage_cost(x, u, theta, k):
        d, vh, ap = x[0], x[1], x[2]
        a = u[0]
        vp_k = theta[k]
        w_v, w_d, w_a, w_j = theta[N + 1], theta[N + 2], theta[N + 3], theta[N + 4]
        d_des = cfg.d_min + cfg.tau * vh
        return w_v * (vh - vp_k) ** 2 + w_d * (d - d_des) ** 2 + w_a * a ** 2 + w_j * (a - ap) ** 2

    def term_cost(xN, theta):
        w_T = theta[N + 5]
        return w_T * (xN[1] - theta[N]) ** 2

    return ThetaDynCasadiMPCProblem(
        nx=nx,
        nu=nu,
        ntheta=ntheta,
        N=N,
        dyn_fn=dyn_fn,
        stage_cost_fn=stage_cost,
        term_cost_fn=term_cost,
        u_lb=np.array([cfg.a_min]),
        u_ub=np.array([cfg.a_max]),
        x_lb=np.array([0.0, cfg.v_min, cfg.a_min]),
        x_ub=np.array([250.0, cfg.v_max, cfg.a_max]),
        solver_cfg=CasadiSolverConfig(),
    )
