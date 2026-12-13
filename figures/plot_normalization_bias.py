"""Appendix figure: stationary point of the scalar normalized update.

F(w) = w^2/2, normalized step (w + zeta)/(|w + zeta| + eps).
Skewed zero-mean noise: P(zeta = 3 sigma) = 1/10, P(zeta = -sigma/3) = 9/10, sigma = 0.3.
Its mean field has the unique root (closed form of the paper's lemma)
    w_eps = ( sqrt((8 sigma/3 + 5 eps/4)^2 + 4 sigma^2) - (8 sigma/3 + 5 eps/4) ) / 2,
which tends to sigma/3 as eps -> 0.  Symmetric noise has its root at the optimum, w = 0.
Markers: the six values of eps reported in the text; diamond: mean of the last 5000 of
30000 simulated iterates at eps = 0.01 (9.88e-2).
The figure is drawn at its printed size (0.56 of the text width).
Run: python3 plot_normalization_bias.py [OUTPUT_DIR]   (default: this folder)
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator

import strata_style as S

S.apply()
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
SIG = 0.3


def root(eps):
    b = 8 * SIG / 3 + 5 * eps / 4
    return 0.5 * (np.sqrt(b * b + 4 * SIG * SIG) - b)


eps_grid = np.logspace(-4.3, 1.3, 400)
eps_pts = np.array([1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0])
vals = root(eps_pts)
for e, v in zip(eps_pts, vals):
    print(f"eps={e:g}: w_eps={100 * v:.2f} x 1e-2")

fig, ax = plt.subplots(figsize=(3.78, 3.78 * 126.0 / 244.8))
sym_style = dict(color=S.GRAY, lw=1.3, ls=(0, (4.0, 1.6)))
ax.axhline(100 * SIG / 3, color=S.MUTED, lw=0.8, ls=(0, (1.0, 1.6)), zorder=1)
ax.text(2.2e-4, 100 * SIG / 3 + 0.35, r"$\sigma/3$", color=S.MUTED, fontsize=8.2, va="bottom")
ax.plot(eps_grid, np.zeros_like(eps_grid), zorder=2, **sym_style)
ax.plot(eps_grid, 100 * root(eps_grid), color=S.BLUE, lw=1.9, zorder=3)
ax.plot(eps_pts, 100 * vals, ls="none", zorder=4, **S.marker_kwargs("o", S.BLUE, 5.4))
sim = dict(marker="D", mfc="none", mec=S.ORANGE, mew=1.3)
ax.plot([1e-2], [9.88], ls="none", ms=7.0, zorder=5, **sim)
ax.set_xscale("log")
ax.xaxis.set_major_locator(FixedLocator([1e-4, 1e-3, 1e-2, 1e-1, 1, 10]))
ax.xaxis.set_minor_locator(NullLocator())
ax.set_xticklabels([r"$10^{-4}$", r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$", r"$1$", r"$10$"])
ax.set_xlim(5e-5, 20)
ax.set_ylim(-0.8, 11.8)
ax.set_yticks([0, 2, 4, 6, 8, 10])
ax.set_xlabel(r"floor $\epsilon$")
ax.set_ylabel(r"stationary point ($\times10^{-2}$)")
handles = [Line2D([], [], **sym_style),
           Line2D([], [], color=S.BLUE, lw=1.9, **S.marker_kwargs("o", S.BLUE, 5.0)),
           Line2D([], [], ls="none", ms=6.2, **sim)]
ax.legend(handles, ["symmetric noise", "skewed noise (closed form)", "skewed noise (simulation)"],
          loc="center left", bbox_to_anchor=(0.0, 0.42), handlelength=2.4, borderaxespad=0.3)
fig.tight_layout(pad=0.25)
issues = S.layout_issues(fig)
print("fig_normalization_bias:", "layout clean" if not issues else issues)
S.save(fig, OUT / "fig_normalization_bias.pdf")
