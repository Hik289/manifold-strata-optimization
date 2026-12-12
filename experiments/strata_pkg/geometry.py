"""Geometric primitives on the flag manifold (paper Secs. 2-3 and Appendix B.1).

Conventions (right-side flag, n <= m):
- U ∈ St(n, R), split into blocks U = [U^[1], ..., U^[K]], U^[k] ∈ R^{n x q_k}, U^T U = I_R
- P_k  = U_{1:k} U_{1:k}^T                      (cumulative projector of level k, n x n)
- Π_k  = U^[k] U^[k]^T                          (incremental projector of level k)
- Π_⊥  = I - P_K = I - U U^T                    (residual projector)
- gradient G ∈ R^{m x n}, projected from the right: G Π_k, G Π_⊥

All functions take float64 inputs by default, so that the numerical tests can use tight thresholds. A left-side flag (m < n) is handled by the caller, which transposes G and reuses this module.
"""

from __future__ import annotations

from typing import List, Sequence

import torch


# --------------------------------------------------------------------------- #
# Basic utilities
# --------------------------------------------------------------------------- #
def sym(X: torch.Tensor) -> torch.Tensor:
    """Symmetric part (X + X^T)/2."""
    return 0.5 * (X + X.transpose(-1, -2))


def block_slices(ranks: Sequence[int]) -> List[slice]:
    """Column slices of the blocks in [0, R) for cumulative ranks [r_1,...,r_K] (r_0 = 0 implied)."""
    slices = []
    prev = 0
    for r in ranks:
        slices.append(slice(prev, r))
        prev = r
    return slices


def blkdiag_part(M: torch.Tensor, slices: Sequence[slice]) -> torch.Tensor:
    """Block-diagonal part of an R x R matrix M (its q_k x q_k diagonal blocks); all other entries are set to zero."""
    out = torch.zeros_like(M)
    for s in slices:
        out[s, s] = M[s, s]
    return out


# --------------------------------------------------------------------------- #
# Projectors (paper Eq. (2))
# --------------------------------------------------------------------------- #
def cumulative_projection(U: torch.Tensor, ranks: Sequence[int], k: int) -> torch.Tensor:
    """P_k = U_{1:r_k} U_{1:r_k}^T, with 1-based level k."""
    rk = ranks[k - 1]
    Uk = U[:, :rk]
    return Uk @ Uk.transpose(-1, -2)


def incremental_projection(U: torch.Tensor, slices: Sequence[slice], k: int) -> torch.Tensor:
    """Π_k = U^[k] U^[k]^T, with 1-based level k."""
    Ublk = U[:, slices[k - 1]]
    return Ublk @ Ublk.transpose(-1, -2)


def residual_projection(U: torch.Tensor) -> torch.Tensor:
    """Π_⊥ = I - U U^T."""
    n = U.shape[0]
    return torch.eye(n, dtype=U.dtype, device=U.device) - U @ U.transpose(-1, -2)


def decompose_gradient(G: torch.Tensor, U: torch.Tensor, slices: Sequence[slice]):
    """Gradient decomposition for a right-side flag (paper Eqs. (7)-(8)):
        Z_k = G U^[k]                    (m x q_k, low-dimensional coordinates)
        G_k = Z_k U^[k]^T = G Π_k        (m x n)
        G_⊥ = G - Σ_k G_k = G Π_⊥
    Returns (list[Z_k], list[G_k], G_perp).
    """
    Zs, Gks = [], []
    for s in slices:
        Ublk = U[:, s]
        Z = G @ Ublk
        Zs.append(Z)
        Gks.append(Z @ Ublk.transpose(-1, -2))
    G_perp = G - sum(Gks)
    return Zs, Gks, G_perp


# --------------------------------------------------------------------------- #
# Flag energy and horizontal Riemannian gradient (paper Eqs. (4) and (6))
# --------------------------------------------------------------------------- #
def flag_objective(U: torch.Tensor, A_list: Sequence[torch.Tensor], slices: Sequence[slice]) -> torch.Tensor:
    """Φ(U) = Σ_j tr[ U^[j]^T A_j U^[j] ]  (second form of paper Eq. (4)).
    A_j = Σ_{k>=j} ω_k Ctilde_k, accumulated by the caller and passed as A_list (1-based, j = 1..K).
    """
    val = U.new_zeros(())
    for j, s in enumerate(slices):
        Ublk = U[:, s]
        val = val + torch.trace(Ublk.transpose(-1, -2) @ A_list[j] @ Ublk)
    return val


def flag_ambient_gradient(U: torch.Tensor, A_list: Sequence[torch.Tensor], slices: Sequence[slice]) -> torch.Tensor:
    """Euclidean gradient H = [2 A_1 U^[1], ..., 2 A_K U^[K]] (Γ in paper Eq. (6))."""
    cols = []
    for j, s in enumerate(slices):
        cols.append(2.0 * A_list[j] @ U[:, s])
    return torch.cat(cols, dim=1)


def horizontal_gradient(U: torch.Tensor, H: torch.Tensor, slices: Sequence[slice]) -> torch.Tensor:
    """Horizontal gradient on the flag manifold (the map H_U in paper Eq. (6)):
        H_st  = H - U sym(U^T H)                (projection onto the Stiefel tangent space)
        H_hor = H_st - U blkdiag(U^T H_st)      (removes the vertical, within-block rotations)
    """
    UtH = U.transpose(-1, -2) @ H
    H_st = H - U @ sym(UtH)
    UtH_st = U.transpose(-1, -2) @ H_st
    H_hor = H_st - U @ blkdiag_part(UtH_st, slices)
    return H_hor


# --------------------------------------------------------------------------- #
# QR retraction and blockwise Procrustes alignment (paper Eqs. (6) and (9))
# --------------------------------------------------------------------------- #
def qr_retraction(U: torch.Tensor, Delta: torch.Tensor) -> torch.Tensor:
    """QR retraction qf(U + Δ); the signs are fixed by forcing a positive diagonal in R."""
    Q, R = torch.linalg.qr(U + Delta, mode="reduced")
    d = torch.sign(torch.diagonal(R, dim1=-2, dim2=-1))
    d = torch.where(d == 0, torch.ones_like(d), d)
    Q = Q * d.unsqueeze(-2)
    return Q[:, : U.shape[1]]


def procrustes(U_bar_blk: torch.Tensor, U_blk: torch.Tensor) -> torch.Tensor:
    """Blockwise Procrustes alignment (paper Eq. (9)):
        L Σ R^T = U_bar^[k]^T U^[k],   O_k = L R^T   (q_k x q_k orthogonal)
    makes U_bar^[k] O_k the closest to U^[k] in the Frobenius norm.
    """
    M = U_bar_blk.transpose(-1, -2) @ U_blk
    # Robustness after divergence: for non-finite input, return the identity so that the run is recorded
    # as diverged instead of crashing the driver. Finite inputs are unaffected.
    q = M.shape[-1]
    if not torch.isfinite(M).all():
        return torch.eye(q, dtype=M.dtype, device=M.device)
    try:
        L, _, Rt = torch.linalg.svd(M)
    except Exception:
        return torch.eye(q, dtype=M.dtype, device=M.device)
    return L @ Rt


# --------------------------------------------------------------------------- #
# Multi-timescale Nyström statistics (paper Eq. (5))
# --------------------------------------------------------------------------- #
def nystrom_apply(Y: torch.Tensor, Omega: torch.Tensor, X: torch.Tensor, gamma: float) -> torch.Tensor:
    """Compute Ctilde_k X = Y_k B_k^{-1} (Y_k^T X) with B_k = sym(Ω_k^T Y_k) + γ I.
    Never forms an n x n matrix.
    """
    B = sym(Omega.transpose(-1, -2) @ Y)
    B = B + gamma * torch.eye(B.shape[0], dtype=Y.dtype, device=Y.device)
    YtX = Y.transpose(-1, -2) @ X
    try:
        sol = torch.linalg.solve(B, YtX)
    except Exception:
        # Numerical fallback, used only when B is singular (usually after an upstream divergence put NaN/Inf in Y);
        # healthy runs never reach it, so the bitwise K = 1 equivalence test is unaffected. lstsq is more robust here.
        sol = torch.linalg.lstsq(B, YtX).solution
    return Y @ sol


def nystrom_matrix(Y: torch.Tensor, Omega: torch.Tensor, gamma: float) -> torch.Tensor:
    """Form Ctilde_k = Y B^{-1} Y^T explicitly (tests and diagnostics only; never called in training)."""
    n = Y.shape[0]
    I = torch.eye(n, dtype=Y.dtype, device=Y.device)
    return nystrom_apply(Y, Omega, I, gamma)
