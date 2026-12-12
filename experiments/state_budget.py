"""Count the scalars in the state of each optimizer (paper Eq. (10)).

Quantifies the matched optimizer-state budgets. Only the extra state that the low-rank methods keep for 2-D matrix
parameters is counted; 1-D, bias, and normalization parameters use standard AdamW in every method and are listed separately.

November revision: counts all persistent tensor categories, including fixed
probes Omega and EMA sketches Y. The Independent baseline also caches an
orthonormal union basis (rank at most R). Formulas apply only to eligible
matrix parameters and omit shared full-Adam fallback parameters, Python
metadata, gradients, activations and temporary workspaces. Historical JSON
reports used a partial count excluding probes and are not rewritten.
"""

from __future__ import annotations

import torch.nn as nn


def _matrix_shapes(model, R):
    """List the matrices that use the low-rank branch (min > R) as (work_rows=max, d=min, numel).
    Convolutions as matrices: a 4-D kernel [out,in,kh,kw] counts as 2-D [out, in*kh*kw].
    """
    shapes = []
    for p in model.parameters():
        if p.dim() == 2:
            m, n = p.shape
        elif p.dim() == 4:
            m, n = p.shape[0], p.shape[1] * p.shape[2] * p.shape[3]
        else:
            continue
        if min(m, n) > R:
            shapes.append((max(m, n), min(m, n), m * n))
    return shapes


def budget_report(model, R, ranks, K, p, seed_note=""):
    """Return a dict with the total number of optimizer-state scalars of each method (2-D matrix branch only)."""
    shapes = _matrix_shapes(model, R)
    full_adamw = 0
    galore = 0
    single_g = 0
    indep_g = 0
    strata = 0
    # Rank of each independent block
    qs = [ranks[0]] + [ranks[k] - ranks[k - 1] for k in range(1, K)]
    sum_rk_plus_p = sum(ranks[k] + p for k in range(K))  # legacy nominal width; actual widths capped below
    for work_rows, d, mn in shapes:
        full_adamw += 2 * mn
        galore += 2 * work_rows * R + d * R
        single_g += 2 * work_rows * R + d * R + 2 * d * min(d, R + p)
        indep_g += 2 * work_rows * R + 2 * d * R + 2 * d * sum(min(d, q + p) for q in qs)
        strata += 2 * work_rows * R + d * R + 2 * d * sum(min(d, rk + p) for rk in ranks)
    return {
        "R": R, "ranks": list(ranks), "K": K, "p": p,
        "n_matrix_params": len(shapes),
        "state_scalars": {
            "full_adamw_2mn": full_adamw,
            "galore": galore,
            "single_grassmann": single_g,
            "independent_grassmann": indep_g,
            "strata": strata,
        },
        "ratio_vs_full": {
            "galore": galore / full_adamw if full_adamw else None,
            "single_grassmann": single_g / full_adamw if full_adamw else None,
            "independent_grassmann": indep_g / full_adamw if full_adamw else None,
            "strata": strata / full_adamw if full_adamw else None,
        },
        "note": seed_note + " November revision: includes fixed probes; independent includes a rank-R upper bound for union cache; eligible matrices only, not whole-model peak memory.",
    }
