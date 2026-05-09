# diffopt.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Union

import numpy as np
import casadi as ca
import torch


# -----------------------------
# Typing
# -----------------------------
DynFn = Callable[[ca.MX, ca.MX], ca.MX]
StageCostFn = Callable[[ca.MX, ca.MX, ca.MX, int], ca.MX]
TermCostFn = Callable[[ca.MX, ca.MX], ca.MX]

BoundDict = Dict[str, np.ndarray]
BoundFn = Callable[[int], BoundDict]
PathConstrFn = Callable[[ca.MX, ca.MX, ca.MX, int], Sequence[ca.MX]]


@dataclass
class SolverConfig:
    solver: str = "sqpmethod"
    opts: Optional[dict] = None


# ============================================================
# CasADi MPC Problem (single-sample)
# ============================================================

class CasadiDiffMPCProblem:
    """
    Single-sample MPC:

        min_{X,U}  sum_{k=0}^{N-1} l(x_k,u_k,theta) + l_T(x_N,theta)
        s.t.       x_0 = x0
                   x_{k+1} = f(x_k,u_k)
                   bounds/path constraints

    Notes:
      - This class is SINGLE-sample: theta is a vector (ntheta,)
      - Batch is handled in TorchDiffMPCFunction by looping samples
    """

    def __init__(
        self,
        nx: int,
        nu: int,
        ntheta: int,
        N: int,
        dyn_fn: DynFn,
        stage_cost_fn: StageCostFn,
        term_cost_fn: TermCostFn,
        bound_fn: Optional[BoundFn] = None,
        path_constr_fn: Optional[PathConstrFn] = None,
        solver_cfg: SolverConfig = SolverConfig(),
    ):
        self.nx = int(nx)
        self.nu = int(nu)
        self.ntheta = int(ntheta)
        self.N = int(N)

        self.opti = ca.Opti()

        # parameters
        self.x0 = self.opti.parameter(self.nx)
        self.theta = self.opti.parameter(self.ntheta)

        # decision variables
        self.X = self.opti.variable(self.nx, self.N + 1)
        self.U = self.opti.variable(self.nu, self.N)

        # initial condition
        self.opti.subject_to(self.X[:, 0] == self.x0)

        # dynamics
        for k in range(self.N):
            self.opti.subject_to(self.X[:, k + 1] == dyn_fn(self.X[:, k], self.U[:, k]))

        # bounds (box constraints)
        if bound_fn is not None:
            for k in range(self.N):
                b = bound_fn(k)

                # control bounds at step k
                if "u_lb" in b:
                    u_lb = np.asarray(b["u_lb"]).reshape(self.nu)
                    self.opti.subject_to(self.U[:, k] >= u_lb)
                if "u_ub" in b:
                    u_ub = np.asarray(b["u_ub"]).reshape(self.nu)
                    self.opti.subject_to(self.U[:, k] <= u_ub)

                # state bounds at step k (x_k)
                if "x_lb" in b:
                    x_lb = np.asarray(b["x_lb"]).reshape(self.nx)
                    self.opti.subject_to(self.X[:, k] >= x_lb)
                if "x_ub" in b:
                    x_ub = np.asarray(b["x_ub"]).reshape(self.nx)
                    self.opti.subject_to(self.X[:, k] <= x_ub)

            # optional terminal bounds (x_N)
            bN = bound_fn(self.N)
            if "xN_lb" in bN:
                xN_lb = np.asarray(bN["xN_lb"]).reshape(self.nx)
                self.opti.subject_to(self.X[:, self.N] >= xN_lb)
            if "xN_ub" in bN:
                xN_ub = np.asarray(bN["xN_ub"]).reshape(self.nx)
                self.opti.subject_to(self.X[:, self.N] <= xN_ub)

        # general path constraints
        if path_constr_fn is not None:
            for k in range(self.N-1):
                cons = path_constr_fn(self.X[:, k], self.U[:, k], self.theta, k)
                for c in cons:
                    self.opti.subject_to(c)

        # cost
        J = 0
        for k in range(self.N):
            J += stage_cost_fn(self.X[:, k], self.U[:, k], self.theta, k)
        J += term_cost_fn(self.X[:, self.N], self.theta)

        self.opti.minimize(J)

        # solver
        opts = solver_cfg.opts if solver_cfg.opts else {}
        self.opti.solver(solver_cfg.solver, opts)

        # ---------------- CasADi functions ----------------
        # NOTE: U_init, X_init are used as warm-start initial guess (not decision variables).
        self.F = self.opti.to_function(
            "F",
            [self.x0, self.theta, self.U, self.X],
            [self.U],
            ["x0", "theta", "U_init", "X_init"],
            ["U_star"],
        )

        U_star_sym = self.F(self.x0, self.theta, self.U, self.X)
        dU_dtheta = ca.jacobian(ca.vec(U_star_sym), self.theta)  # (nu*N, ntheta)

        self.B = ca.Function(
            "dU_dtheta",
            [self.x0, self.theta, self.U, self.X],
            [dU_dtheta],
            ["x0", "theta", "U_init", "X_init"],
            ["dU_dtheta"],
        )

    # -------- numpy interface (single sample) --------

    def solve_u_np(
        self,
        x0: np.ndarray,
        theta: np.ndarray,
        U_init: np.ndarray,
        X_init: np.ndarray,
    ) -> np.ndarray:
        """
        x0:     (nx,)
        theta:  (ntheta,)
        U_init: (nu, N)
        X_init: (nx, N+1)
        returns U*: (nu*N,)
        """
        x0 = np.asarray(x0, dtype=np.float64).reshape(self.nx)
        theta = np.asarray(theta, dtype=np.float64).reshape(self.ntheta)
        U_init = np.asarray(U_init, dtype=np.float64).reshape(self.nu, self.N)
        X_init = np.asarray(X_init, dtype=np.float64).reshape(self.nx, self.N + 1)

        U_star = self.F(x0, theta, U_init, X_init)
        return np.array(U_star).reshape(self.nu * self.N)

    def dU_dtheta_np(
        self,
        x0: np.ndarray,
        theta: np.ndarray,
        U_init: np.ndarray,
        X_init: np.ndarray,
    ) -> np.ndarray:
        """
        returns d vec(U*) / dtheta: (nu*N, ntheta)
        """
        x0 = np.asarray(x0, dtype=np.float64).reshape(self.nx)
        theta = np.asarray(theta, dtype=np.float64).reshape(self.ntheta)
        U_init = np.asarray(U_init, dtype=np.float64).reshape(self.nu, self.N)
        X_init = np.asarray(X_init, dtype=np.float64).reshape(self.nx, self.N + 1)

        g = self.B(x0, theta, U_init, X_init)
        return np.array(g).reshape(self.nu * self.N, self.ntheta)


# ============================================================
# Torch autograd bridge (batch loop)
# ============================================================

class TorchDiffMPCFunction(torch.autograd.Function):
    """
    Forward:  for i in batch: solve MPC -> U*_i
    Backward: uses dU*/dtheta from CasADi + chain rule:
              dL/dtheta_i = (dL/dU_i) @ (dU_i/dtheta_i)

    Supports:
      - x0:    (nx,) or (B,nx)
      - theta: (ntheta,) or (B,ntheta)
      - U_init:(nu*N,) or (B,nu*N)
      - X_init:(nx*(N+1),) or (B,nx*(N+1))
    """

    @staticmethod
    def forward(
        ctx,
        problem: CasadiDiffMPCProblem,
        x0: torch.Tensor,
        theta: torch.Tensor,
        U_init: torch.Tensor,
        X_init: torch.Tensor,
    ):
        device = x0.device
        dtype = x0.dtype

        # -------- batch normalize --------
        if x0.dim() == 1:
            x0_b = x0.unsqueeze(0)
            U0_b = U_init.unsqueeze(0)
            X0_b = X_init.unsqueeze(0)
            th_b = theta.unsqueeze(0) if theta.dim() == 1 else theta
            squeeze = True
        else:
            x0_b = x0
            U0_b = U_init
            X0_b = X_init
            th_b = theta if theta.dim() == 2 else theta.unsqueeze(0).expand(x0.size(0), -1)
            squeeze = False

        B = x0_b.size(0)

        U_out_list: List[np.ndarray] = []
        dUdth_list: List[np.ndarray] = []

        for i in range(B):
            x0_np = x0_b[i].detach().cpu().numpy().astype(np.float64).reshape(problem.nx)
            th_np = th_b[i].detach().cpu().numpy().astype(np.float64).reshape(problem.ntheta)

            U0_np = U0_b[i].detach().cpu().numpy().astype(np.float64).reshape(problem.nu, problem.N)
            X0_np = X0_b[i].detach().cpu().numpy().astype(np.float64).reshape(problem.nx, problem.N + 1)

            u_star = problem.solve_u_np(x0_np, th_np, U0_np, X0_np)          # (nu*N,)
            g = problem.dU_dtheta_np(x0_np, th_np, U0_np, X0_np)            # (nu*N, ntheta)

            U_out_list.append(u_star)
            dUdth_list.append(g)

        U_out = torch.tensor(np.stack(U_out_list, axis=0), dtype=dtype, device=device)         # (B, nu*N)
        dUdtheta = torch.tensor(np.stack(dUdth_list, axis=0), dtype=dtype, device=device)     # (B, nu*N, ntheta)

        ctx.save_for_backward(dUdtheta)

        return U_out.squeeze(0) if squeeze else U_out

    @staticmethod
    def backward(ctx, grad_U: torch.Tensor):
        (dUdtheta,) = ctx.saved_tensors  # (B, nu*N, ntheta)

        if grad_U.dim() == 1:
            grad_U = grad_U.unsqueeze(0)

        # (B, nu*N) · (B, nu*N, ntheta) -> (B, ntheta)
        grad_theta = torch.einsum("bi,bij->bj", grad_U, dUdtheta)

        # Return grads aligned with forward inputs:
        # (problem, x0, theta, U_init, X_init)
        return None, None, grad_theta, None, None


# ============================================================
# Torch layer wrapper (no parameters inside)
# ============================================================

class TorchDiffMPCLayer(torch.nn.Module):
    """
    A pure layer:
      U* = layer(x0, theta, U_init, X_init)

    theta can be:
      - (ntheta,) or (B,ntheta)
    """
    def __init__(self, problem: CasadiDiffMPCProblem):
        super().__init__()
        self.problem = problem

    def forward(
        self,
        x0: torch.Tensor,
        theta: torch.Tensor,
        U_init: torch.Tensor,
        X_init: torch.Tensor,
    ) -> torch.Tensor:
        return TorchDiffMPCFunction.apply(self.problem, x0, theta, U_init, X_init)
