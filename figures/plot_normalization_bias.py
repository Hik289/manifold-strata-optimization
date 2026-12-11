"""Appendix figure: stationary point of the scalar normalized update.

F(w) = w^2/2, normalized step (w + zeta)/(|w + zeta| + eps).
Skewed zero-mean noise: P(zeta = 3 sigma) = 1/10, P(zeta = -sigma/3) = 9/10, sigma = 0.3.
Its mean field has the unique root (closed form of the paper's lemma)
    w_eps = ( sqrt((8 sigma/3 + 5 eps/4)^2 + 4 sigma^2) - (8 sigma/3 + 5 eps/4) ) / 2,
which tends to sigma/3 as eps -> 0.  Symmetric noise has its root at the optimum, w = 0.
Markers: the six values of eps reported in the text; diamond: mean of the last 5000 of
30000 simulated iterates at eps = 0.01 (9.88e-2).
Run: python figures/plot_normalization_bias.py   (writes figures/fig_normalization_bias.pdf)
"""
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42,
})
OUT = Path(__file__).resolve().parent
SIG = 0.3


def root(eps):
    b = 8 * SIG / 3 + 5 * eps / 4
    return 0.5 * (np.sqrt(b * b + 4 * SIG * SIG) - b)


eps_grid = np.logspace(-4.3, 1.3, 400)
eps_pts = np.array([1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0])
vals = root(eps_pts)
for e, v in zip(eps_pts, vals):
    print(f"eps={e:g}: w_eps={100 * v:.2f} x 1e-2")

fig, ax = plt.subplots(figsize=(3.4, 1.75))
ax.axhline(100 * SIG / 3, color="0.55", lw=0.7, ls=(0, (1.5, 1.5)), zorder=1)
ax.text(2.2e-4, 100 * SIG / 3 + 0.35, r"$\sigma/3$", color="0.4", fontsize=6.5, va="bottom")
ax.plot(eps_grid, np.zeros_like(eps_grid), color="0.45", lw=1.1, ls=(0, (4, 2)), zorder=2,
        label="symmetric noise")
ax.plot(eps_grid, 100 * root(eps_grid), color="#0072B2", lw=1.5, zorder=3,
        label="skewed noise (closed form)")
ax.scatter(eps_pts, 100 * vals, s=20, color="#0072B2", edgecolor="white", linewidth=0.6,
           zorder=4)
ax.scatter([1e-2], [9.88], s=34, marker="D", facecolor="none", edgecolor="#D55E00",
           linewidth=1.0, zorder=5, label="skewed noise (simulation)")
ax.set_xscale("log")
ax.xaxis.set_major_locator(FixedLocator([1e-4, 1e-3, 1e-2, 1e-1, 1, 10]))
ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_xticklabels([r"$10^{-4}$", r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$", r"$1$", r"$10$"])
ax.set_xlim(5e-5, 20)
ax.set_ylim(-0.8, 11.8)
ax.set_yticks([0, 2, 4, 6, 8, 10])
ax.set_xlabel(r"floor $\epsilon$", labelpad=1.5)
ax.set_ylabel(r"stationary point ($\times10^{-2}$)", labelpad=2)
ax.grid(True, axis="y", color="0.91", lw=0.5)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.legend(loc="center left", frameon=False, handlelength=2.2, borderaxespad=0.2,
          bbox_to_anchor=(0.0, 0.42))
fig.tight_layout(pad=0.3)
fig.savefig(OUT / "fig_normalization_bias.pdf")
