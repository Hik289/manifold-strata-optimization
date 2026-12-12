"""All 12 numerical unit tests of STRATA, plus a stricter step-by-step K=1 equivalence test (test_anchor4).

Each test reports the measured value, the threshold, and whether it passed.
All tests use float64 on the CPU, small synthetic tensors, and seed=42.

Usage:
    python test_numerical.py            # prints the results and writes experiments/unittest_report.json
"""

from __future__ import annotations

import json
import math
import os
import sys
from datetime import datetime, timezone, timedelta

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from strata_pkg import geometry as geo  # noqa: E402
from strata_pkg import diagnostics as diag  # noqa: E402
from strata_pkg.strata_adamw import STRATAAdamW, _init_flag_basis, _orthonormal_sketch  # noqa: E402
from strata_pkg.baselines import SingleGrassmannAdamW  # noqa: E402

torch.set_default_dtype(torch.float64)
JST = timezone(timedelta(hours=9))

SEED = 42
RESULTS = []


def record(test_id, name, measured, threshold, passed, extra=None):
    entry = {
        "test": test_id,
        "name": name,
        "measured": measured,
        "threshold": threshold,
        "passed": bool(passed),
    }
    if extra:
        entry["detail"] = extra
    RESULTS.append(entry)
    status = "PASS" if passed else "FAIL"
    mstr = measured if isinstance(measured, str) else f"{measured:.3e}"
    tstr = threshold if isinstance(threshold, str) else f"{threshold:.1e}"
    print(f"[{status}] Test {test_id:>2}: {name}: measured={mstr}  threshold={tstr}")
    return passed


def make_flag_basis(d, ranks, seed=SEED):
    """Construct a valid flag basis U ∈ St(d,R)."""
    g = torch.Generator().manual_seed(seed)
    return _init_flag_basis(d, ranks[-1], g, torch.float64, torch.device("cpu"))


# ==========================================================================
# Test 1, orthogonality:  ‖U^T U - I‖_F < 1e-5
# ==========================================================================
def test_10_1():
    d, ranks = 40, [8, 16, 24]
    U = make_flag_basis(d, ranks)
    R = ranks[-1]
    err = float((U.t() @ U - torch.eye(R)).norm())
    record("1", "orthogonality ‖UᵀU−I‖_F", err, 1e-5, err < 1e-5)


# ==========================================================================
# Test 2, nesting:  ‖(I - P_{k+1}) P_k‖_F < 1e-5
# ==========================================================================
def test_10_2():
    d, ranks = 40, [8, 16, 24]
    U = make_flag_basis(d, ranks)
    n = d
    I = torch.eye(n)
    max_err = 0.0
    for k in range(1, len(ranks)):
        Pk = geo.cumulative_projection(U, ranks, k)
        Pk1 = geo.cumulative_projection(U, ranks, k + 1)
        err = float(((I - Pk1) @ Pk).norm())
        max_err = max(max_err, err)
    record("2", "nesting ‖(I−P_{k+1})P_k‖_F", max_err, 1e-5, max_err < 1e-5)


# ==========================================================================
# Test 3, decomposition:  ‖G - Σ G Π_k - G Π_⊥‖_F < 1e-6 ‖G‖_F
# ==========================================================================
def test_10_3():
    d, ranks = 40, [8, 16, 24]
    m = 30
    U = make_flag_basis(d, ranks)
    slices = geo.block_slices(ranks)
    g = torch.Generator().manual_seed(SEED + 1)
    G = torch.randn(m, d, generator=g)
    _, Gks, G_perp = geo.decompose_gradient(G, U, slices)
    recon = sum(Gks) + G_perp
    abs_err = float((G - recon).norm())
    rel = abs_err / float(G.norm())
    record("3", "decomposition rel err", rel, 1e-6, rel < 1e-6,
           extra={"abs_err": abs_err, "‖G‖_F": float(G.norm())})


# ==========================================================================
# Test 4, energy conservation:  | ‖G‖² - Σ‖GΠ_k‖² - ‖GΠ_⊥‖² | < 1e-6 ‖G‖²
# ==========================================================================
def test_10_4():
    d, ranks = 40, [8, 16, 24]
    m = 30
    U = make_flag_basis(d, ranks)
    slices = geo.block_slices(ranks)
    g = torch.Generator().manual_seed(SEED + 2)
    G = torch.randn(m, d, generator=g)
    Zs, Gks, G_perp = geo.decompose_gradient(G, U, slices)
    total_energy = float(G.pow(2).sum())
    parts = sum(float(Gk.pow(2).sum()) for Gk in Gks) + float(G_perp.pow(2).sum())
    abs_err = abs(total_energy - parts)
    rel = abs_err / total_energy
    # Also check the identity ‖G‖² = Σ‖Z_k‖² + ‖G_⊥‖²
    zsum = sum(float(Z.pow(2).sum()) for Z in Zs) + float(G_perp.pow(2).sum())
    record("4", "energy conservation rel err", rel, 1e-6, rel < 1e-6,
           extra={"‖G‖²": total_energy, "Σ‖Z_k‖²+‖G⊥‖²": zsum,
                  "Z-identity_rel": abs(total_energy - zsum) / total_energy})


# ==========================================================================
# Test 5, gauge invariance: U^[k] -> U^[k] O_k changes neither P_j, the objective, nor the reconstructed gradient
# ==========================================================================
def test_10_5():
    d, ranks = 40, [8, 16, 24]
    m = 30
    U = make_flag_basis(d, ranks)
    slices = geo.block_slices(ranks)
    K = len(ranks)
    g = torch.Generator().manual_seed(SEED + 3)
    G = torch.randn(m, d, generator=g)

    # Right-multiply each block by a random orthogonal O_k
    U2 = U.clone()
    for k in range(K):
        s = slices[k]
        q = s.stop - s.start
        A = torch.randn(q, q, generator=g)
        Ok, _ = torch.linalg.qr(A)
        U2[:, s] = U[:, s] @ Ok

    # (a) the cumulative projectors P_j are unchanged
    max_P = 0.0
    for j in range(1, K + 1):
        P1 = geo.cumulative_projection(U, ranks, j)
        P2 = geo.cumulative_projection(U2, ranks, j)
        max_P = max(max_P, float((P1 - P2).norm()))
    # (b) the flag objective Φ is unchanged (with the placeholder A_j = C)
    C = (G.t() @ G)
    A_list = [C for _ in range(K)]
    phi1 = float(geo.flag_objective(U, A_list, slices))
    phi2 = float(geo.flag_objective(U2, A_list, slices))
    # (c) the reconstructed gradient Σ G Π_k is unchanged
    _, Gk1, gp1 = geo.decompose_gradient(G, U, slices)
    _, Gk2, gp2 = geo.decompose_gradient(G, U2, slices)
    recon_diff = float((sum(Gk1) + gp1 - (sum(Gk2) + gp2)).norm())

    worst = max(max_P, abs(phi1 - phi2), recon_diff)
    record("5", "gauge invariance (max Δ P_j/Φ/recon)", worst, 1e-10, worst < 1e-10,
           extra={"ΔP_max": max_P, "ΔΦ": abs(phi1 - phi2), "Δrecon": recon_diff})


# ==========================================================================
# Test 6, horizontal projection: the horizontal gradient is orthogonal to the vertical space
# Vertical space = {U B : B block-diagonal and skew-symmetric}; we check that the block-diagonal part of U^T H_hor is 0
# and that sym(U^T H_hor) = 0 (the Stiefel tangent condition)
# ==========================================================================
def test_10_6():
    d, ranks = 40, [8, 16, 24]
    U = make_flag_basis(d, ranks)
    slices = geo.block_slices(ranks)
    g = torch.Generator().manual_seed(SEED + 4)
    H = torch.randn(d, ranks[-1], generator=g)
    H_hor = geo.horizontal_gradient(U, H, slices)
    UtH = U.t() @ H_hor
    # Stiefel condition: sym(U^T H_hor) = 0
    sym_err = float(geo.sym(UtH).norm())
    # Horizontal condition: zero block-diagonal part (no within-block rotation)
    blk = geo.blkdiag_part(UtH, slices)
    blk_err = float(blk.norm())
    worst = max(sym_err, blk_err)
    record("6", "horizontal ⟂ vertical (sym & blkdiag)", worst, 1e-10, worst < 1e-10,
           extra={"‖sym(UᵀH_hor)‖": sym_err, "‖blkdiag(UᵀH_hor)‖": blk_err})


# ==========================================================================
# Test 7, retraction: U_new^T U_new = I after the retraction
# ==========================================================================
def test_10_7():
    d, ranks = 40, [8, 16, 24]
    U = make_flag_basis(d, ranks)
    slices = geo.block_slices(ranks)
    g = torch.Generator().manual_seed(SEED + 5)
    H = torch.randn(d, ranks[-1], generator=g)
    H_hor = geo.horizontal_gradient(U, H, slices)
    U_new = geo.qr_retraction(U, 1e-2 * H_hor)
    R = ranks[-1]
    err = float((U_new.t() @ U_new - torch.eye(R)).norm())
    record("7", "retraction orthonormality", err, 1e-5, err < 1e-5)


# ==========================================================================
# Test 8, transport: for U_new = U the transport reduces to the identity
# Procrustes(U, U) = I, and M -> M O^T = M
# ==========================================================================
def test_10_8():
    d, ranks = 40, [8, 16, 24]
    U = make_flag_basis(d, ranks)
    slices = geo.block_slices(ranks)
    K = len(ranks)
    max_err = 0.0
    for k in range(K):
        s = slices[k]
        O = geo.procrustes(U[:, s], U[:, s])
        q = s.stop - s.start
        err = float((O - torch.eye(q)).norm())
        max_err = max(max_err, err)
    record("8", "transport degenerates to identity", max_err, 1e-10, max_err < 1e-10)


# ==========================================================================
# Test 9, one level: STRATA with K=1 equals Single-Grassmann (step-by-step trajectory)
# test_anchor4 repeats this check with stricter thresholds, more shapes, and more steps
# ==========================================================================
def test_10_9():
    d, m, R = 40, 30, 12
    torch.manual_seed(SEED)
    W1 = torch.randn(m, d)
    W2 = W1.clone()
    W1.requires_grad_(True)
    W2.requires_grad_(True)

    common = dict(lr=1e-3, rho=0.999, xi=1e-3, tau=5, gamma=1e-6, p=8, eps=1e-8,
                  weight_decay=0.01, seed=SEED)
    opt_strata = STRATAAdamW([W1], lr=1e-3, ranks=[R], rhos=[0.999], beta1s=[0.9],
                             beta2s=[0.999], a_ks=[1.0], a_perp=1.0, xi=1e-3, tau=5,
                             gamma=1e-6, p=8, eps=1e-8, weight_decay=0.01, seed=SEED)
    opt_single = SingleGrassmannAdamW([W2], R=R, beta1=0.9, beta2=0.999, a=1.0,
                                      a_perp=1.0, **common)

    g = torch.Generator().manual_seed(SEED + 100)
    Wtar = torch.randn(m, d, generator=g)
    max_diff = 0.0
    for t in range(60):
        loss1 = ((W1 - Wtar) ** 2).sum()
        opt_strata.zero_grad(); loss1.backward(); opt_strata.step()
        loss2 = ((W2 - Wtar) ** 2).sum()
        opt_single.zero_grad(); loss2.backward(); opt_single.step()
        with torch.no_grad():
            diff = float((W1 - W2).abs().max())
        max_diff = max(max_diff, diff)
    record("9", "K=1 ≡ Single-Grassmann (max|ΔW|, 60 steps)", max_diff, 1e-6, max_diff < 1e-6)


# ==========================================================================
# Test 10, full rank: Π_⊥ = 0 when R = d
# ==========================================================================
def test_10_10():
    d = 24
    ranks = [8, 16, 24]  # R = d
    U = make_flag_basis(d, ranks)
    Pi_perp = geo.residual_projection(U)
    err = float(Pi_perp.norm())
    record("10", "full-rank Π_⊥ = 0", err, 1e-10, err < 1e-10)


# ==========================================================================
# Test 11, finite differences: Riemannian directional derivative of the flag objective vs. finite differences
# ==========================================================================
def test_10_11():
    d, ranks = 40, [8, 16, 24]
    U = make_flag_basis(d, ranks)
    slices = geo.block_slices(ranks)
    K = len(ranks)
    g = torch.Generator().manual_seed(SEED + 6)
    # Construct symmetric positive definite A_j
    B = torch.randn(d, d, generator=g)
    C = B @ B.t() / d
    A_list = [C for _ in range(K)]

    # Euclidean gradient -> horizontal gradient (Riemannian gradient)
    H = geo.flag_ambient_gradient(U, A_list, slices)
    H_hor = geo.horizontal_gradient(U, H, slices)

    # Analytic directional derivative along H_hor = <grad Φ, H_hor> = <H_hor, H_hor>
    # (H_hor is the Riemannian gradient of Φ, so the ambient inner product on the tangent space equals ‖grad‖²)
    analytic = float((H_hor * H_hor).sum())

    # Finite difference: (Φ(Retr(U, ε V)) - Φ(Retr(U, -ε V))) / 2ε, V = H_hor
    eps_fd = 1e-6
    Up = geo.qr_retraction(U, eps_fd * H_hor)
    Um = geo.qr_retraction(U, -eps_fd * H_hor)
    phi_p = float(geo.flag_objective(Up, A_list, slices))
    phi_m = float(geo.flag_objective(Um, A_list, slices))
    fd = (phi_p - phi_m) / (2 * eps_fd)

    rel = abs(analytic - fd) / (abs(analytic) + 1e-12)
    record("11", "finite-diff vs Riemannian deriv (rel)", rel, 1e-4, rel < 1e-4,
           extra={"analytic": analytic, "finite_diff": fd})


# ==========================================================================
# Test 12, synthetic checks of the theory (paper Theorems 4.2 and 4.11, Appendix B.2)
# ==========================================================================
def test_10_12():
    detail = {}
    passed_all = True

    # ---- (a) With a shared eigenbasis, the optimal flag assigns directions by their cumulative scores (Theorem 4.2) ----
    d = 30
    ranks = [3, 6, 10]
    K = len(ranks)
    slices = geo.block_slices(ranks)
    omegas = [1.0, 1.0, 1.0]
    g = torch.Generator().manual_seed(SEED + 7)
    # Shared eigenbasis V, C_k = V diag(λ_k) V^T, so the C_k commute
    A = torch.randn(d, d, generator=g)
    V, _ = torch.linalg.qr(A)
    # Choose λ so that the order of the scores s_{j,i} = Σ_{k>=j} ω_k λ_{k,i} is stable and the inner core scores highest
    base = torch.linspace(10, 1, d)  # decreasing: the first directions carry the most energy
    lams = [base * (1.0 + 0.1 * k) for k in range(K)]
    Cs = [V @ torch.diag(lams[k]) @ V.t() for k in range(K)]

    # Optimal flag in theory: blocks follow the scores s_{j,i}, and the inner blocks take the highest-scoring directions
    # Cumulative scores s_{j,i} = Σ_{k>=j} ω_k λ_{k,i}; the order over i is the same for every j (λ is monotone)
    # => the first block (r_1 columns) of the optimal flag holds the top-3 directions, and the blocks are nested in order
    U_star = V[:, :ranks[-1]].contiguous()
    # Numerical optimization: Riemannian ascent from a random start should reach span(V[:, :R]) with the right blocks
    U = make_flag_basis(d, ranks, seed=SEED + 8)
    for _ in range(4000):
        A_list = []
        for j in range(K):
            acc = torch.zeros(d, d)
            for k in range(j, K):
                acc = acc + omegas[k] * Cs[k]
            A_list.append(acc)
        H = geo.flag_ambient_gradient(U, A_list, slices)
        H_hor = geo.horizontal_gradient(U, H, slices)
        U = geo.qr_retraction(U, 5e-3 * H_hor)
    # Compare each cumulative subspace of the converged flag with the optimal one (principal angles)
    max_angle = 0.0
    for k in range(K):
        ang = diag.principal_angles(U[:, :ranks[k]], U_star[:, :ranks[k]])
        max_angle = max(max_angle, float(ang.max()))
    detail["a_theorem1_max_principal_angle"] = max_angle
    a_pass = max_angle < 1e-2
    passed_all &= a_pass

    # ---- (b) A non-optimal critical point has an ascent direction (strict saddle; cf. Appendix B.2, "Hessian at a critical point") ----
    # Construction: a low-score direction in the inner block 1 and a high-score direction in the outer block 3 => an exact critical point (zero gradient)
    # It is a strict saddle: along the geodesic that rotates the swapped inner and outer directions into each other, Φ has positive curvature
    # (for maximizing Φ, positive second-order curvature means an ascent direction, i.e., negative curvature of -Φ).
    U_bad = V[:, :ranks[-1]].clone()
    perm = list(range(ranks[-1]))
    perm[0], perm[ranks[-1] - 1] = perm[ranks[-1] - 1], perm[0]  # the inner block holds the low-score v_{R-1}, the outer block the high-score v_0
    U_bad = U_bad[:, perm].contiguous()
    A_list = []
    for j in range(K):
        acc = torch.zeros(d, d)
        for k in range(j, K):
            acc = acc + omegas[k] * Cs[k]
        A_list.append(acc)

    # (b1) Check that this is a critical point: Riemannian gradient norm ≈ 0
    H = geo.flag_ambient_gradient(U_bad, A_list, slices)
    H_hor = geo.horizontal_gradient(U_bad, H, slices)
    grad_norm = float(H_hor.norm())

    # (b2) Second-order curvature: finite-difference second derivative along the 2-D rotation geodesic of inner column 0 and outer column R-1
    c0 = U_bad[:, 0].clone()
    cl = U_bad[:, ranks[-1] - 1].clone()

    def phi_along(alpha):
        Ua = U_bad.clone()
        Ua[:, 0] = math.cos(alpha) * c0 + math.sin(alpha) * cl
        Ua[:, ranks[-1] - 1] = -math.sin(alpha) * c0 + math.cos(alpha) * cl
        return float(geo.flag_objective(Ua, A_list, slices))

    h = 1e-3
    phi_p, phi_0, phi_m = phi_along(h), phi_along(0.0), phi_along(-h)
    curvature = (phi_p - 2 * phi_0 + phi_m) / (h * h)  # d²Φ/dα² at α=0
    detail["b_saddle_grad_norm"] = grad_norm
    detail["b_second_deriv_curvature"] = curvature
    # Strict saddle: critical (grad ≈ 0) with positive curvature along the swap geodesic (so ascent can escape)
    b_pass = (grad_norm < 1e-6) and (curvature > 1e-3)
    passed_all &= b_pass

    # ---- (c) The error scales with ε/Δ (cf. Appendix B.2, "Residual Davis-Kahan bound") ----
    # Nearly commuting: C_k = C̄_k + ε E; the optimal flag moves by O(ε/Δ)
    d2 = 20
    ranks2 = [4, 8]
    slices2 = geo.block_slices(ranks2)
    g2 = torch.Generator().manual_seed(SEED + 9)
    Vb, _ = torch.linalg.qr(torch.randn(d2, d2, generator=g2))
    lam_a = torch.linspace(10, 1, d2)
    Cbar = [Vb @ torch.diag(lam_a) @ Vb.t() for _ in range(2)]
    E = torch.randn(d2, d2, generator=g2); E = (E + E.t()) / 2; E = E / E.norm()

    def solve_flag(Cs_, ranks_, slices_, steps=3000, lr=5e-3):
        U_ = make_flag_basis(d2, ranks_, seed=SEED + 11)
        Kk = len(ranks_)
        for _ in range(steps):
            Al = []
            for j in range(Kk):
                acc = torch.zeros(d2, d2)
                for kk in range(j, Kk):
                    acc = acc + Cs_[kk]
                Al.append(acc)
            Hh = geo.flag_ambient_gradient(U_, Al, slices_)
            Hhor = geo.horizontal_gradient(U_, Hh, slices_)
            U_ = geo.qr_retraction(U_, lr * Hhor)
        return U_

    U_ref = solve_flag(Cbar, ranks2, slices2)
    offsets = []
    eps_list = [0.05, 0.1, 0.2, 0.4]
    for ev in eps_list:
        Cs_pert = [Cbar[k] + ev * E for k in range(2)]
        U_p = solve_flag(Cs_pert, ranks2, slices2)
        offsets.append(math.sqrt(diag.flag_distance_sq(U_p, U_ref, ranks2)))
    # Check that the shift increases monotonically with ε
    mono = all(offsets[i] <= offsets[i + 1] + 1e-3 for i in range(len(offsets) - 1))
    detail["c_offsets_by_eps"] = {str(e): o for e, o in zip(eps_list, offsets)}
    c_pass = mono
    passed_all &= c_pass

    # ---- (d) The tracking error grows with the drift (Theorem 4.11) ----
    # Rotate the true flag: the larger the drift, the larger the residual after one online step
    d3 = 20
    ranks3 = [4, 8]
    slices3 = geo.block_slices(ranks3)
    g3 = torch.Generator().manual_seed(SEED + 13)
    Vc, _ = torch.linalg.qr(torch.randn(d3, d3, generator=g3))
    lam_c = torch.linspace(10, 1, d3)
    track_errs = []
    drift_list = [0.02, 0.05, 0.1, 0.2]
    for dr in drift_list:
        # Target flag = first R columns of Vc; apply a rotation generator of strength dr
        gen = torch.randn(d3, d3, generator=g3); gen = gen - gen.t()
        Rot = torch.linalg.matrix_exp(dr * gen / gen.norm())
        Vc2 = Rot @ Vc
        U_star_t = Vc2[:, :ranks3[-1]].contiguous()
        # Current online flag = the previous optimum (Vc); measure the distance to the new optimum after one Riemannian step
        C_new = [Vc2 @ torch.diag(lam_c) @ Vc2.t() for _ in range(2)]
        U_cur = Vc[:, :ranks3[-1]].contiguous()
        Al = []
        for j in range(2):
            acc = torch.zeros(d3, d3)
            for kk in range(j, 2):
                acc = acc + C_new[kk]
            Al.append(acc)
        Hh = geo.flag_ambient_gradient(U_cur, Al, slices3)
        Hhor = geo.horizontal_gradient(U_cur, Hh, slices3)
        U_next = geo.qr_retraction(U_cur, 1e-3 * Hhor)
        te = math.sqrt(diag.flag_distance_sq(U_next, U_star_t, ranks3))
        track_errs.append(te)
    mono_d = all(track_errs[i] <= track_errs[i + 1] + 1e-3 for i in range(len(track_errs) - 1))
    detail["d_track_err_by_drift"] = {str(dd): t for dd, t in zip(drift_list, track_errs)}
    d_pass = mono_d
    passed_all &= d_pass

    measured_str = (f"flag_angle={max_angle:.2e}, saddle_curv={curvature:.2e}, "
                    f"eps_mono={mono}, drift_mono={mono_d}")
    record("12", "synthetic theory (optimal flag / saddle / ε-scaling / drift)",
           measured_str, "all 4 sub-tests pass", passed_all, extra=detail)


# ==========================================================================
# test_anchor4 (stronger version of Test 9): K=1 STRATA and Single-Grassmann agree step by step to < 1e-6
# A separate test with several matrix shapes and more steps
# ==========================================================================
def test_anchor4():
    shapes = [(30, 40), (50, 20), (40, 40)]  # right-side flag / left-side flag / square
    R = 10
    max_diff_all = 0.0
    per_shape = {}
    for si, (m, n) in enumerate(shapes):
        torch.manual_seed(SEED + si)
        W1 = torch.randn(m, n)
        W2 = W1.clone()
        W1.requires_grad_(True); W2.requires_grad_(True)
        opt_s = STRATAAdamW([W1], lr=2e-3, ranks=[R], rhos=[0.995], beta1s=[0.9],
                            beta2s=[0.999], a_ks=[1.0], a_perp=1.0, xi=2e-3, tau=7,
                            gamma=1e-6, p=8, eps=1e-8, weight_decay=0.02, seed=SEED)
        opt_g = SingleGrassmannAdamW([W2], lr=2e-3, R=R, rho=0.995, beta1=0.9, beta2=0.999,
                                     a=1.0, a_perp=1.0, xi=2e-3, tau=7, gamma=1e-6, p=8,
                                     eps=1e-8, weight_decay=0.02, seed=SEED)
        g = torch.Generator().manual_seed(SEED + 200 + si)
        Wtar = torch.randn(m, n, generator=g)
        sh_max = 0.0
        for t in range(100):
            l1 = ((W1 - Wtar) ** 2).sum()
            opt_s.zero_grad(); l1.backward(); opt_s.step()
            l2 = ((W2 - Wtar) ** 2).sum()
            opt_g.zero_grad(); l2.backward(); opt_g.step()
            with torch.no_grad():
                sh_max = max(sh_max, float((W1 - W2).abs().max()))
        per_shape[f"{m}x{n}"] = sh_max
        max_diff_all = max(max_diff_all, sh_max)
    record("13", "K=1 STRATA ≡ Single-Grassmann trajectory (max|ΔW|, 100 steps, 3 shapes)",
           max_diff_all, 1e-6, max_diff_all < 1e-6, extra=per_shape)


# ==========================================================================
def main():
    tests = [test_10_1, test_10_2, test_10_3, test_10_4, test_10_5, test_10_6,
             test_10_7, test_10_8, test_10_9, test_10_10, test_10_11, test_10_12,
             test_anchor4]
    print("=" * 70)
    print("STRATA numerical checks: 12 unit tests and the K=1 equivalence test")
    print(f"torch {torch.__version__}, dtype {torch.get_default_dtype()}, seed {SEED}")
    print("=" * 70)
    for tfn in tests:
        try:
            tfn()
        except Exception as e:
            import traceback
            traceback.print_exc()
            RESULTS.append({"test": tfn.__name__, "name": tfn.__name__,
                            "measured": "EXCEPTION", "threshold": "-",
                            "passed": False, "error": str(e)})
            print(f"[FAIL] {tfn.__name__}: EXCEPTION {e}")

    n_pass = sum(1 for r in RESULTS if r["passed"])
    n_total = len(RESULTS)
    print("=" * 70)
    print(f"Total: {n_pass}/{n_total} passed")
    print("=" * 70)

    report = {
        "project_id": "manifoldstrata",
        "phase": "IMPL+UNITTEST",
        "checks": ["tests 1-12: unit tests", "test 13: K=1 trajectory equivalence"],
        "timestamp": datetime.now(JST).isoformat(),
        "torch_version": torch.__version__,
        "dtype": str(torch.get_default_dtype()),
        "seed": SEED,
        "n_passed": n_pass,
        "n_total": n_total,
        "all_passed": n_pass == n_total,
        "tests": RESULTS,
    }
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "unittest_report.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"Report written to: {out}")
    return 0 if n_pass == n_total else 1


if __name__ == "__main__":
    sys.exit(main())
