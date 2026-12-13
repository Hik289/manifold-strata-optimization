"""Figure 2: why a single covariance memory is not enough.

Plots the leading error a*sqrt(h) + nu/h of an exponentially averaged gradient
covariance (Corollary "memory-drift tradeoff" in the paper) against the
averaging rate h = 1 - rho, normalised by its minimum, for three drift-to-noise
ratios nu/a.  The ratios are chosen so that the optimal memories coincide with
the three memories used by STRATA, rho = (0.999, 0.98, 0.9), i.e.
nu/a = h_opt**1.5 / 2.

Run:  python3 plot_memory_drift.py [OUTPUT_DIR]   (default: this folder)
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import strata_style as S

S.apply()
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent

COLORS = [S.BLUE, S.TEAL, S.ORANGE]
STYLES = ["-", (0, (4.0, 1.6)), (0, (5.0, 1.5, 1.3, 1.5))]
MARKERS = ["o", "s", "D"]
H_OPT = [1e-3, 2e-2, 1e-1]          # optimal rates = 1 - (0.999, 0.98, 0.9)
NAMES = ["slow drift", "medium drift", "fast drift"]
RHO = ["0.999", "0.98", "0.9"]


def leading_error(h, c):
    """sqrt(h) + c / h, normalised by its minimum 3 * 2**(-2/3) * c**(1/3)."""
    return (np.sqrt(h) + c / h) / (3.0 * 2.0 ** (-2.0 / 3.0) * c ** (1.0 / 3.0))


h = np.logspace(np.log10(2e-4), np.log10(0.6), 600)
fig, ax = plt.subplots(figsize=(3.25, 1.72))

handles = []
for h_opt, col, ls, mk, rho in zip(H_OPT, COLORS, STYLES, MARKERS, RHO):
    c = h_opt ** 1.5 / 2.0
    ax.plot(h, leading_error(h, c), color=col, lw=1.7, ls=ls, zorder=3)
    ax.plot([h_opt], [1.0], ls="none", zorder=5, **S.marker_kwargs(mk, col, 5.2))
    ax.text(h_opt, 0.745, rf"$\rho^{{\!\star}}\!={rho}$", fontsize=7.7, color=S.text_color(col),
            ha="center", va="center")
    handles.append(Line2D([], [], color=col, lw=1.7, ls=ls, **S.marker_kwargs(mk, col, 4.6)))

ax.set_xscale("log")
ax.set_yscale("log")
ax.minorticks_off()
ax.set_xlim(2e-4, 0.6)
ax.set_ylim(0.6, 32)
ax.set_xticks([1e-3, 1e-2, 1e-1])
ax.set_xlabel(r"averaging rate $h = 1-\rho$")
ax.set_ylabel("error / optimal error")
ax.set_yticks([1, 3, 10, 30])
ax.set_yticklabels(["1", "3", "10", "30"])
ax.legend(handles, NAMES, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
          handlelength=2.0, columnspacing=0.8, handletextpad=0.35, borderaxespad=0.15,
          borderpad=0.1)

fig.tight_layout(pad=0.2)
issues = S.layout_issues(fig)
print("fig_memory_drift:", "layout clean" if not issues else issues)
S.save(fig, OUT / "fig_memory_drift.pdf")
print("wrote", OUT / "fig_memory_drift.pdf")
