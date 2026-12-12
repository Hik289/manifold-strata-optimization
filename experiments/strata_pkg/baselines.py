"""Baseline optimizers: GaLore, Single-Grassmann, and Independent-Grassmann.

Design goal (state budget, paper Eq. (10)): a fair comparison with STRATA at a matched maximum rank R and a matched
optimizer-state budget.

- SingleGrassmannAdamW: one subspace U ∈ Gr(R,d) with low-dimensional AdamW state and online Riemannian
  subspace updates (equivalent to STRATA with K=1). A separate code path, checked against STRATA step by step.
- GaLore: official semantics, i.e., low-rank gradient projection G U, low-dimensional Adam, and periodic SVD refresh of the projection (Zhao et al. 2024).
- IndependentGrassmannAdamW: K independent subspaces (no nesting constraint) with total rank R, each with its own Adam state.
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch
from torch.optim.optimizer import Optimizer

from . import geometry as geo
from .strata_adamw import _init_flag_basis, _orthonormal_sketch, _as_matrix, _ShapeProxy


# =========================================================================== #
# Single-Grassmann (a separate implementation of STRATA with K=1, checked against it step by step)
# =========================================================================== #
class SingleGrassmannAdamW(Optimizer):
    """AdamW in a single Grassmann subspace.

    Corresponds exactly to STRATA with K=1. To keep the two equal step by step:
    - the initialization RNG follows STRATA._init_matrix_state (same seed_base formula)
    - the update arithmetic matches the K=1 branch of STRATA line by line
    """

    def __init__(self, params, lr=1e-3, R=64, rho=0.999, beta1=0.9, beta2=0.999,
                 a=1.0, a_perp=1.0, xi=1e-3, tau=25, gamma=1e-6, p=8, eps=1e-6,
                 weight_decay=0.0, seed=42, adam_betas=(0.9, 0.999)):
        defaults = dict(lr=lr, R=R, rho=rho, beta1=beta1, beta2=beta2, a=a, a_perp=a_perp,
                        xi=xi, tau=tau, gamma=gamma, p=p, eps=eps, weight_decay=weight_decay,
                        seed=seed, adam_betas=adam_betas)
        super().__init__(params, defaults)
        self._param_counter = 0

    def _init_state(self, state, p_tensor, group):
        m, n = p_tensor.shape
        transposed = n > m
        work_rows, d = (n, m) if transposed else (m, n)
        R, p = group["R"], group["p"]
        dtype, device = p_tensor.dtype, p_tensor.device
        seed_base = group["seed"] * 100003 + self._param_counter
        self._param_counter += 1
        gU = torch.Generator(device=device).manual_seed(seed_base)
        gO = torch.Generator(device=device).manual_seed(seed_base + 1)
        state["transposed"] = transposed
        state["d"] = d
        state["U"] = _init_flag_basis(d, R, gU, dtype, device)
        state["M"] = torch.zeros(work_rows, R, dtype=dtype, device=device)
        state["V"] = torch.zeros(work_rows, R, dtype=dtype, device=device)
        state["c_M"] = 0   # M bias-correction counter (kept by the transport, never reset)
        state["c_V"] = 0   # V bias-correction counter (reset at every subspace update)
        s = min(d, R + p)
        state["Omega"] = _orthonormal_sketch(d, s, gO, dtype, device)
        state["Y"] = torch.zeros(d, s, dtype=dtype, device=device)
        state["t"] = 0

    def _update(self, state, G, group):
        transposed = state["transposed"]
        work = G.t().contiguous() if transposed else G
        U = state["U"]
        rho, b1, b2 = group["rho"], group["beta1"], group["beta2"]
        eps, a, a_perp = group["eps"], group["a"], group["a_perp"]
        mw, d = work.shape

        # Nyström sketch
        Gw_Omega = work @ state["Omega"]
        C_Omega = work.t() @ Gw_Omega
        state["Y"] = rho * state["Y"] + (1.0 - rho) * C_Omega

        # Low-dimensional AdamW
        Z = work @ U
        state["M"] = b1 * state["M"] + (1.0 - b1) * Z
        state["V"] = b2 * state["V"] + (1.0 - b2) * (Z * Z)
        state["c_M"] += 1
        state["c_V"] += 1
        Mhat = state["M"] / (1.0 - b1 ** state["c_M"])
        Vhat = state["V"] / (1.0 - b2 ** state["c_V"])
        H = Mhat / (torch.sqrt(Vhat) + eps)
        D = a * (H @ U.t())

        # Residual
        G_perp = work - (work @ U) @ U.t()
        denom = torch.linalg.norm(G_perp) / (mw * d) ** 0.5 + eps
        D = D + a_perp * (G_perp / denom)

        # Subspace update (a single block, i.e., the whole Grassmannian)
        if state["t"] % group["tau"] == 0:
            slices = [slice(0, group["R"])]
            CU = geo.nystrom_apply(state["Y"], state["Omega"], U, group["gamma"])
            Hflag = 2.0 * CU
            H_hor = geo.horizontal_gradient(U, Hflag, slices)
            U_bar = geo.qr_retraction(U, group["xi"] * H_hor)
            O = geo.procrustes(U_bar, U)
            state["U"] = U_bar @ O
            state["M"] = state["M"] @ O.t()
            state["V"] = torch.zeros_like(state["V"])
            state["c_V"] = 0   # only the V counter is reset; c_M is kept

        state["t"] += 1
        return D.t().contiguous() if transposed else D

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr, wd, eps = group["lr"], group["weight_decay"], group["eps"]
            b1, b2 = group["adam_betas"]
            for p_tensor in group["params"]:
                if p_tensor.grad is None:
                    continue
                grad = p_tensor.grad
                state = self.state[p_tensor]
                mat2d, orig_shape = _as_matrix(p_tensor)
                if (mat2d is not None) and (min(mat2d.shape) > group["R"]):
                    if "U" not in state:
                        self._init_state(state, _ShapeProxy(mat2d, p_tensor), group)
                    grad2d = grad.reshape(orig_shape[0], -1) if p_tensor.dim() == 4 else grad
                    D = self._update(state, grad2d, group)
                    if p_tensor.dim() == 4:
                        D = D.reshape(orig_shape)
                    p_tensor.mul_(1.0 - lr * wd)
                    p_tensor.add_(D, alpha=-lr)
                else:
                    _std_adamw(state, p_tensor, grad, lr, wd, eps, b1, b2)
        return loss


# =========================================================================== #
# GaLore (official semantics: low-rank projection with periodic SVD refresh)
# =========================================================================== #
class GaLoreAdamW(Optimizer):
    """GaLore (Zhao et al., ICML 2024) with its official semantics.

    Every tau steps, the projection P is refreshed from an SVD of the gradient (top-R left or right singular vectors);
    Adam runs on the low-dimensional R_t = P^T G, and the update is projected back to the full space as P @ update.
    The scale factor follows the official default.
    """

    def __init__(self, params, lr=1e-3, R=64, tau=200, scale=1.0, beta1=0.9,
                 beta2=0.999, eps=1e-6, weight_decay=0.0, adam_betas=(0.9, 0.999)):
        defaults = dict(lr=lr, R=R, tau=tau, scale=scale, beta1=beta1, beta2=beta2,
                        eps=eps, weight_decay=weight_decay, adam_betas=adam_betas)
        super().__init__(params, defaults)

    def _get_proj(self, G, R):
        # As in official GaLore, project on the smaller side. Returns (P, side): side='right' uses G@P, 'left' uses P^T@G
        m, n = G.shape
        U, S, Vh = torch.linalg.svd(G, full_matrices=False)
        if m >= n:
            # Right projection P = V[:, :R] (n x R), low-dimensional G @ P (m x R)
            return Vh[:R, :].t().contiguous(), "right"
        else:
            # Left projection P = U[:, :R] (m x R), low-dimensional P^T @ G (R x n)
            return U[:, :R].contiguous(), "left"

    def _update(self, state, G, group):
        R, tau = group["R"], group["tau"]
        b1, b2, eps = group["beta1"], group["beta2"], group["eps"]
        if state["t"] % tau == 0:
            state["P"], state["side"] = self._get_proj(G, R)
        P, side = state["P"], state["side"]
        low = (G @ P) if side == "right" else (P.t() @ G)
        if "M" not in state or state["M"].shape != low.shape:
            state["M"] = torch.zeros_like(low)
            state["V"] = torch.zeros_like(low)
        state["M"] = b1 * state["M"] + (1 - b1) * low
        state["V"] = b2 * state["V"] + (1 - b2) * (low * low)
        state["c"] += 1
        c = state["c"]
        Mhat = state["M"] / (1 - b1 ** c)
        Vhat = state["V"] / (1 - b2 ** c)
        Hlow = Mhat / (torch.sqrt(Vhat) + eps)
        D = (Hlow @ P.t()) if side == "right" else (P @ Hlow)
        state["t"] += 1
        return group["scale"] * D

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr, wd, eps = group["lr"], group["weight_decay"], group["eps"]
            b1, b2 = group["adam_betas"]
            for p_tensor in group["params"]:
                if p_tensor.grad is None:
                    continue
                grad = p_tensor.grad
                state = self.state[p_tensor]
                mat2d, orig_shape = _as_matrix(p_tensor)
                if (mat2d is not None) and (min(mat2d.shape) > group["R"]):
                    if "t" not in state:
                        state["t"] = 0
                        state["c"] = 0
                    grad2d = grad.reshape(orig_shape[0], -1) if p_tensor.dim() == 4 else grad
                    D = self._update(state, grad2d, group)
                    if p_tensor.dim() == 4:
                        D = D.reshape(orig_shape)
                    p_tensor.mul_(1.0 - lr * wd)
                    p_tensor.add_(D, alpha=-lr)
                else:
                    _std_adamw(state, p_tensor, grad, lr, wd, eps, b1, b2)
        return loss


# =========================================================================== #
# Independent-Grassmann (K independent subspaces, no nesting constraint, total rank R)
# =========================================================================== #
class IndependentGrassmannAdamW(Optimizer):
    """K mutually independent Grassmann subspaces of ranks q_k with Σ q_k = R (matched total rank).

    Unlike STRATA, the subspaces are not nested (U_1 ⊂ U_2 ⊂ ... is not enforced, and the blocks need not be orthogonal);
    each subspace tracks its own covariance directions online. This is the non-nested control of the paper.
    """

    def __init__(self, params, lr=1e-3, ranks=(16, 32, 64), rhos=(0.999, 0.99, 0.9),
                 beta1s=None, beta2s=None, a_ks=None, a_perp=1.0, xi=1e-3, tau=25,
                 gamma=1e-6, p=8, eps=1e-6, weight_decay=0.0, seed=42, adam_betas=(0.9, 0.999)):
        cum = list(ranks)
        K = len(cum)
        qs = [cum[0]] + [cum[k] - cum[k - 1] for k in range(1, K)]  # rank of each independent block
        if beta1s is None:
            beta1s = [0.9] * K
        if beta2s is None:
            beta2s = [0.999] * K
        if a_ks is None:
            a_ks = [1.0] * K
        defaults = dict(lr=lr, qs=qs, R=cum[-1], rhos=list(rhos), beta1s=list(beta1s),
                        beta2s=list(beta2s), a_ks=list(a_ks), a_perp=a_perp, xi=xi, tau=tau,
                        gamma=gamma, p=p, eps=eps, weight_decay=weight_decay, seed=seed,
                        adam_betas=adam_betas)
        super().__init__(params, defaults)
        self._param_counter = 0

    def _init_state(self, state, p_tensor, group):
        m, n = p_tensor.shape
        transposed = n > m
        work_rows, d = (n, m) if transposed else (m, n)
        qs, p = group["qs"], group["p"]
        K = len(qs)
        dtype, device = p_tensor.dtype, p_tensor.device
        seed_base = group["seed"] * 100003 + self._param_counter
        self._param_counter += 1
        state["transposed"] = transposed
        state["d"] = d
        state["U"] = []
        state["Omega"] = []
        state["Y"] = []
        state["M"] = []
        state["V"] = []
        state["c_M"] = [0] * K
        state["c_V"] = [0] * K
        for k in range(K):
            gU = torch.Generator(device=device).manual_seed(seed_base + 10 * k)
            gO = torch.Generator(device=device).manual_seed(seed_base + 10 * k + 1)
            state["U"].append(_init_flag_basis(d, qs[k], gU, dtype, device))
            s = min(d, qs[k] + p)
            state["Omega"].append(_orthonormal_sketch(d, s, gO, dtype, device))
            state["Y"].append(torch.zeros(d, s, dtype=dtype, device=device))
            state["M"].append(torch.zeros(work_rows, qs[k], dtype=dtype, device=device))
            state["V"].append(torch.zeros(work_rows, qs[k], dtype=dtype, device=device))
        state["t"] = 0

    def _update(self, state, G, group):
        transposed = state["transposed"]
        work = G.t().contiguous() if transposed else G
        qs = group["qs"]
        K = len(qs)
        if "U_union" not in state:
            union, singular, _ = torch.linalg.svd(torch.cat(state["U"], dim=1), full_matrices=False)
            tol = max(work.shape[1], sum(qs)) * torch.finfo(work.dtype).eps * singular.max()
            state["U_union"] = union[:, singular > tol]
        U_res = state["U_union"]
        rhos, b1s, b2s, a_ks = group["rhos"], group["beta1s"], group["beta2s"], group["a_ks"]
        eps, a_perp = group["eps"], group["a_perp"]
        mw, d = work.shape
        D = torch.zeros_like(work)
        for k in range(K):
            Uk = state["U"][k]
            Gw_Omega = work @ state["Omega"][k]
            C_Omega = work.t() @ Gw_Omega
            state["Y"][k] = rhos[k] * state["Y"][k] + (1 - rhos[k]) * C_Omega
            Z = work @ Uk
            state["M"][k] = b1s[k] * state["M"][k] + (1 - b1s[k]) * Z
            state["V"][k] = b2s[k] * state["V"][k] + (1 - b2s[k]) * (Z * Z)
            state["c_M"][k] += 1
            state["c_V"][k] += 1
            Mhat = state["M"][k] / (1 - b1s[k] ** state["c_M"][k])
            Vhat = state["V"][k] / (1 - b2s[k] ** state["c_V"][k])
            Hk = Mhat / (torch.sqrt(Vhat) + eps)
            D = D + a_ks[k] * (Hk @ Uk.t())
            if state["t"] % group["tau"] == 0:
                slices = [slice(0, qs[k])]
                CU = geo.nystrom_apply(state["Y"][k], state["Omega"][k], Uk, group["gamma"])
                H_hor = geo.horizontal_gradient(Uk, 2.0 * CU, slices)
                U_bar = geo.qr_retraction(Uk, group["xi"] * H_hor)
                O = geo.procrustes(U_bar, Uk)
                state["U"][k] = U_bar @ O
                state["M"][k] = state["M"][k] @ O.t()
                state["V"][k] = torch.zeros_like(state["V"][k])
                state["c_V"][k] = 0   # only the V counter is reset
        # Residual must use the true union projector: independent bases overlap.
        # U_res is the old union basis, matching the block coordinates above.
        G_perp = work - (work @ U_res) @ U_res.t()
        D = D + a_perp * G_perp / (torch.linalg.norm(G_perp) / (mw * d) ** 0.5 + eps)
        if state["t"] % group["tau"] == 0:
            union, singular, _ = torch.linalg.svd(torch.cat(state["U"], dim=1), full_matrices=False)
            tol = max(d, sum(qs)) * torch.finfo(work.dtype).eps * singular.max()
            state["U_union"] = union[:, singular > tol]
        state["t"] += 1
        return D.t().contiguous() if transposed else D

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr, wd, eps = group["lr"], group["weight_decay"], group["eps"]
            b1, b2 = group["adam_betas"]
            for p_tensor in group["params"]:
                if p_tensor.grad is None:
                    continue
                grad = p_tensor.grad
                state = self.state[p_tensor]
                mat2d, orig_shape = _as_matrix(p_tensor)
                if (mat2d is not None) and (min(mat2d.shape) > group["R"]):
                    if "U" not in state:
                        self._init_state(state, _ShapeProxy(mat2d, p_tensor), group)
                    grad2d = grad.reshape(orig_shape[0], -1) if p_tensor.dim() == 4 else grad
                    D = self._update(state, grad2d, group)
                    if p_tensor.dim() == 4:
                        D = D.reshape(orig_shape)
                    p_tensor.mul_(1.0 - lr * wd)
                    p_tensor.add_(D, alpha=-lr)
                else:
                    _std_adamw(state, p_tensor, grad, lr, wd, eps, b1, b2)
        return loss


# =========================================================================== #
# Shared: standard AdamW (branch for 1D/bias/norm parameters)
# =========================================================================== #
def _std_adamw(state, p_tensor, grad, lr, wd, eps, b1, b2):
    if "exp_avg" not in state:
        state["exp_avg"] = torch.zeros_like(p_tensor)
        state["exp_avg_sq"] = torch.zeros_like(p_tensor)
        state["step_adam"] = 0
    state["step_adam"] += 1
    m_, v_ = state["exp_avg"], state["exp_avg_sq"]
    m_.mul_(b1).add_(grad, alpha=1 - b1)
    v_.mul_(b2).addcmul_(grad, grad, value=1 - b2)
    bc1 = 1 - b1 ** state["step_adam"]
    bc2 = 1 - b2 ** state["step_adam"]
    denom = (v_ / bc2).sqrt().add_(eps)
    p_tensor.mul_(1.0 - lr * wd)
    p_tensor.addcdiv_(m_ / bc1, denom, value=-lr)
