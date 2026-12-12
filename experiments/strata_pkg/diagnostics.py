"""Diagnostic quantities for training logs, the theory, and synthetic tests.

Provides:
- principal_angles: principal angles between two subspaces
- nesting_gap: δ_nest = Σ_k ‖(I-P_{k+1})P_k‖_F^2
- reconstruction_error: tr[(I-P_k)C]
- commutator_proxy: Comm(i,j) = ‖C_i C_j - C_j C_i‖_F / (‖C_i‖_F ‖C_j‖_F + ε)
- top_r_subspace: top-r eigenspace of a covariance
- flag_distance: d_Flag^2 = Σ_k α_k ‖P̂_k - P_k*‖_F^2
"""

from __future__ import annotations

from typing import List, Sequence

import torch


def top_r_subspace(C: torch.Tensor, r: int) -> torch.Tensor:
    """Top-r eigenvectors (n x r) of a symmetric positive semidefinite C."""
    evals, evecs = torch.linalg.eigh(C)
    idx = torch.argsort(evals, descending=True)
    return evecs[:, idx[:r]].contiguous()


def principal_angles(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Principal angles (radians, ascending) between the spans of orthonormal bases A (n x p) and B (n x q)."""
    Qa, _ = torch.linalg.qr(A)
    Qb, _ = torch.linalg.qr(B)
    s = torch.linalg.svdvals(Qa.transpose(-1, -2) @ Qb)
    s = torch.clamp(s, -1.0, 1.0)
    return torch.arccos(s)


def projection_from_basis(U: torch.Tensor) -> torch.Tensor:
    return U @ U.transpose(-1, -2)


def nesting_gap(bases: Sequence[torch.Tensor]) -> float:
    """δ_nest = Σ_{k=1}^{K-1} ‖(I - P_{k+1}) P_k‖_F^2, the nesting defect of a chain of subspaces.
    bases[k] is an orthonormal basis (n x r_k) of the k-th cumulative subspace, with r_1 < ... < r_K.
    """
    n = bases[0].shape[0]
    I = torch.eye(n, dtype=bases[0].dtype, device=bases[0].device)
    total = 0.0
    for k in range(len(bases) - 1):
        Pk = projection_from_basis(bases[k])
        Pk1 = projection_from_basis(bases[k + 1])
        gap = (I - Pk1) @ Pk
        total += float(gap.pow(2).sum())
    return total


def reconstruction_error(C: torch.Tensor, U: torch.Tensor) -> float:
    """tr[(I - P) C] with P = U U^T: the covariance energy that the subspace misses."""
    n = C.shape[0]
    I = torch.eye(n, dtype=C.dtype, device=C.device)
    P = projection_from_basis(U)
    return float(torch.trace((I - P) @ C))


def commutator_proxy(Ci: torch.Tensor, Cj: torch.Tensor, eps: float = 1e-12) -> float:
    """Comm(i,j) = ‖Ci Cj - Cj Ci‖_F / (‖Ci‖_F ‖Cj‖_F + ε): how far two covariances are from commuting (cf. paper Theorem 4.2)."""
    comm = Ci @ Cj - Cj @ Ci
    denom = torch.linalg.norm(Ci) * torch.linalg.norm(Cj) + eps
    return float(torch.linalg.norm(comm) / denom)


def flag_distance_sq(U_hat: torch.Tensor, U_star: torch.Tensor,
                     ranks: Sequence[int], alphas: Sequence[float] = None) -> float:
    """d_Flag^2 = Σ_k α_k ‖P̂_k - P_k*‖_F^2, a weighted prefix distance (cf. paper Lemma 4.1)."""
    K = len(ranks)
    if alphas is None:
        alphas = [1.0] * K
    total = 0.0
    for k in range(K):
        rk = ranks[k]
        Ph = projection_from_basis(U_hat[:, :rk])
        Ps = projection_from_basis(U_star[:, :rk])
        total += alphas[k] * float((Ph - Ps).pow(2).sum())
    return total


def collect_flag_stats(state, ranks: Sequence[int]) -> dict:
    """Diagnostics of one flag update, read from the optimizer state."""
    U = state["U"]
    bases = [U[:, :ranks[k]] for k in range(len(ranks))]
    return {
        "nesting_gap": nesting_gap(bases),
        "orthogonality": float((U.transpose(-1, -2) @ U -
                                torch.eye(U.shape[1], dtype=U.dtype, device=U.device)).pow(2).sum().sqrt()),
    }


# --------------------------------------------------------------------------- #
# Large-scale δ_nest: the nesting gap between the independently optimal subspaces of the timescales
# (not the nesting gap of STRATA's own flag, which is zero by construction)
# --------------------------------------------------------------------------- #
def _ctilde_from_sketch(Y: torch.Tensor, Omega: torch.Tensor, gamma: float) -> torch.Tensor:
    """Recover C̃_k = Y B^{-1} Y^T, B = sym(Ω^T Y) + γI, from a Nyström sketch (paper Eq. (5))."""
    B = 0.5 * (Omega.transpose(-1, -2) @ Y + (Omega.transpose(-1, -2) @ Y).transpose(-1, -2))
    B = B + gamma * torch.eye(B.shape[0], dtype=Y.dtype, device=Y.device)
    sol = torch.linalg.solve(B, Y.transpose(-1, -2))
    return Y @ sol


def independent_nesting_gap(Cs: Sequence[torch.Tensor], ranks: Sequence[int]):
    """δ_nest between the independently optimal subspaces V̂_k = Top_{r_k}(C_k) of the timescales.

    δ_nest = Σ_{k=1}^{K-1} ‖(I − P̂_{k+1}) P̂_k‖²_F,  P̂_k = V̂_k V̂_k^T

    Returns (delta_nest, per_pair, ranks), to be compared with perfect nesting (= 0) and with a random null.
    Note: each V̂_k is a separate PCA per timescale and is not forced to be nested, so δ_nest > 0 is informative;
    δ_nest ≈ 0 means that the independently optimal subspaces are nested by themselves (a flag structure).
    """
    K = len(ranks)
    n = Cs[0].shape[0]
    dev, dt = Cs[0].device, Cs[0].dtype
    I = torch.eye(n, dtype=dt, device=dev)
    Vs = [top_r_subspace(Cs[k], ranks[k]) for k in range(K)]
    per_pair = []
    total = 0.0
    for k in range(K - 1):
        Pk = Vs[k] @ Vs[k].transpose(-1, -2)
        Pk1 = Vs[k + 1] @ Vs[k + 1].transpose(-1, -2)
        g = float(((I - Pk1) @ Pk).pow(2).sum())
        per_pair.append(g)
        total += g
    return total, per_pair, list(ranks)


def random_nesting_null(ranks: Sequence[int], n: int, dtype, device,
                        n_samples: int = 20, seed: int = 0) -> float:
    """Random null: expected δ_nest between independent random r_k-dimensional subspaces (Monte Carlo).
    Used to decide whether a measured δ_nest is significantly below the structureless baseline.
    """
    K = len(ranks)
    I = torch.eye(n, dtype=dtype, device=device)
    g = torch.Generator(device=device).manual_seed(seed)
    vals = []
    for _ in range(n_samples):
        Vs = []
        for k in range(K):
            Z = torch.randn(n, ranks[k], generator=g, dtype=dtype, device=device)
            Q, _ = torch.linalg.qr(Z)
            Vs.append(Q[:, :ranks[k]])
        tot = 0.0
        for k in range(K - 1):
            Pk = Vs[k] @ Vs[k].transpose(-1, -2)
            Pk1 = Vs[k + 1] @ Vs[k + 1].transpose(-1, -2)
            tot += float(((I - Pk1) @ Pk).pow(2).sum())
        vals.append(tot)
    return float(sum(vals) / len(vals))
