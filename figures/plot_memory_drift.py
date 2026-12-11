"""Figure: why a single covariance memory is not enough.

Plots the leading error a*sqrt(h) + nu/h of an exponentially averaged gradient
covariance (Corollary "memory-drift tradeoff" in the paper) against the
averaging rate h = 1 - rho, normalised by its minimum, for three drift-to-noise
ratios nu/a.  The ratios are chosen so that the optimal memories coincide with
the three memories used by STRATA, rho = (0.999, 0.98, 0.9), i.e.
nu/a = h_opt**1.5 / 2.

Run:  python figures/plot_memory_drift.py   (writes figures/fig_memory_drift.pdf)
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7,
    "axes.labelsize": 7,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.3,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,
    "pdf.fonttype": 42,
})

# Okabe-Ito colours, as in the other figures of the paper.
COLORS = ["#0072B2", "#009E73", "#D55E00"]
STYLES = ["-", "--", "-."]
MARKERS = ["o", "s", "D"]
H_OPT = [1e-3, 2e-2, 1e-1]          # optimal rates = 1 - (0.999, 0.98, 0.9)
NAMES = ["slow drift", "medium drift", "fast drift"]


def leading_error(h, c):
    """sqrt(h) + c / h, normalised by its minimum 3 * 2**(-2/3) * c**(1/3)."""
    return (np.sqrt(h) + c / h) / (3.0 * 2.0 ** (-2.0 / 3.0) * c ** (1.0 / 3.0))


h = np.logspace(np.log10(2e-4), np.log10(0.6), 600)
fig, ax = plt.subplots(figsize=(3.25, 1.72))

for h_opt, col, ls, mk, name in zip(H_OPT, COLORS, STYLES, MARKERS, NAMES):
    c = h_opt ** 1.5 / 2.0
    ax.plot(h, leading_error(h, c), color=col, lw=1.3, ls=ls, label=name)
    ax.plot([h_opt], [1.0], marker=mk, ms=4.2, color=col, mec="white", mew=0.6, zorder=5)

for h_opt, rho in zip(H_OPT, ["0.999", "0.98", "0.9"]):
    ax.text(h_opt, 0.74, rf"$\rho^\star\!={rho}$", fontsize=6.2, color="0.2",
            ha="center", va="center")

ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(2e-4, 0.6)
ax.set_ylim(0.6, 32)
ax.set_xlabel(r"averaging rate $h = 1-\rho$")
ax.set_ylabel("error / optimal error")
ax.set_yticks([1, 3, 10, 30])
ax.set_yticklabels(["1", "3", "10", "30"])
ax.grid(True, which="major", color="0.9", lw=0.5)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)

ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False,
          handlelength=2.4, columnspacing=1.2, borderaxespad=0.1)

fig.tight_layout(pad=0.25)
out = Path(__file__).resolve().parent / "fig_memory_drift.pdf"
fig.savefig(out)
print("wrote", out)
