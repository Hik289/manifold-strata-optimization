"""Learning-curve figures of the STRATA paper.

fig_etth2.pdf     : Figure 3 (main text), ETTh2 forecasting, three panels:
                    (a) training MSE per epoch of the configuration selected on validation,
                    (b) test MSE per epoch (thin: logged value, thick: centered 25-epoch
                        moving average), with the reported window (last 100 epochs) shaded,
                    (c) reported test MSE (mean over the last 100 epochs) against the stored
                        optimizer state relative to AdamW.
fig_movielens.pdf : appendix figure, MovieLens-100K (top) and MovieLens-1M (bottom):
                    training MSE, validation RMSE and test RMSE per epoch.
The per-epoch values were extracted from the run logs into curve_data/*.csv.
Run:  python3 plot_learning_curves.py [OUTPUT_DIR]   (default: this folder)
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter

import strata_style as S

S.apply()
HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
WINDOW = 25     # moving-average window (epochs) of the test curves of ETTh2
REPORTED = 100  # the reported value is the mean over the last 100 epochs


def load(name):
    data = defaultdict(lambda: defaultdict(list))
    with open(HERE / "curve_data" / f"{name}_curves.csv") as f:
        for r in csv.DictReader(f):
            d = data[r["method"]]
            d["epoch"].append(int(r["epoch"]))
            for k in ("train_loss", "val_loss", "test_loss", "val_metric", "test_metric"):
                d[k].append(float(r[k]))
            d["state"] = int(r["optimizer_state_bytes"])
    return {m: {k: (np.asarray(v) if k != "state" else v) for k, v in d.items()} for m, d in data.items()}


def moving_average(y, w):
    """Centered moving average; the window shrinks symmetrically near the ends."""
    h = w // 2
    c = np.concatenate([[0.0], np.cumsum(y)])
    out = np.empty_like(y)
    n = len(y)
    for i in range(n):
        k = min(h, i, n - 1 - i)
        out[i] = (c[i + k + 1] - c[i - k]) / (2 * k + 1)
    return out


def fixed_ticks(ax, ticks, fmt="{:g}"):
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt.format(v)))


def curve_panel(ax, D, key, title, ticks, ylim=None, smooth=False, log=True, band=False, fmt="{:g}"):
    if band:
        ax.axvspan(1000.5 - REPORTED, 1000, color=S.BAND, lw=0, zorder=0)
    for m in S.METHODS[::-1]:
        d = D[m]
        y = d[key]
        if smooth:
            ax.plot(d["epoch"], y, color=S.METHOD_STYLE[m]["color"], lw=0.35, alpha=0.18, zorder=1)
            y = moving_average(y, WINDOW)
        S.plot_method(ax, d["epoch"], y, m)
    if log:
        ax.set_yscale("log")
    fixed_ticks(ax, ticks, fmt)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_xlim(0, 1000)
    ax.set_xticks([0, 250, 500, 750, 1000])
    ax.set_xlabel("Epoch")
    if band:
        lo, hi = ax.get_ylim()
        y_text = hi / 1.03 if log else hi - 0.03 * (hi - lo)
        ax.text(996, y_text, "reported", ha="right", va="top", fontsize=7.3, color=S.MUTED,
                style="italic")
    ax.set_title(title)


def scatter_panel(ax, D, key, title, ylim, ticks, offsets):
    adamw_state = D["AdamW"]["state"]
    pts = {m: (D[m]["state"] / adamw_state, float(D[m][key][-REPORTED:].mean())) for m in S.METHODS}
    for m in S.METHODS[::-1]:
        x, y = pts[m]
        st = S.METHOD_STYLE[m]
        big = m == "STRATA"
        ax.plot([x], [y], ls="none", zorder=st["z"] + 2,
                **S.marker_kwargs(st["marker"], st["color"], 7.6 if big else 5.4))
        dx, dy, ha = offsets[m]
        label = dict(xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                     fontsize=7.8, color=S.text_color(st["color"]))
        if big:
            label.update(fontweight="bold", bbox=dict(boxstyle="round,pad=0.28", fc="white",
                                                      ec=st["color"], lw=0.8))
        ax.annotate(f"{S.SHORT[m]}  {y:.3f}", (x, y), **label)
    ax.set_xlim(0, 1.08)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_ylim(*ylim)
    fixed_ticks(ax, ticks, "{:.1f}")
    ax.set_xlabel("Optimizer state / AdamW")
    ax.set_title(title)
    lo, hi = ylim
    ax.annotate("", xy=(0.035, lo + 0.04 * (hi - lo)), xytext=(0.15, lo + 0.17 * (hi - lo)),
                arrowprops=dict(arrowstyle="-|>", color=S.MUTED, lw=0.7, mutation_scale=7))
    ax.text(0.16, lo + 0.135 * (hi - lo), "better", fontsize=7.5, color=S.MUTED, ha="left",
            va="center", style="italic")
    return pts


def add_legend(fig, y=1.0):
    fig.legend(S.legend_handles(), S.METHODS, loc="upper center", ncol=5,
               bbox_to_anchor=(0.5, y), borderaxespad=0.0, borderpad=0.15,
               columnspacing=2.0, handletextpad=0.55)


def report(fig, name):
    issues = S.layout_issues(fig)
    print(f"{name}: {'layout clean' if not issues else 'LAYOUT ISSUES'}")
    for s in issues:
        print("   ", s)


# Figure 3: ETTh2 (MSE is both the loss and the reported metric)
D = load("etth2")
fig = plt.figure(figsize=(6.75, 1.64))
gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 0.88], wspace=0.25,
                      left=0.043, right=0.992, bottom=0.188, top=0.772)
a, b, c = (fig.add_subplot(gs[0, i]) for i in range(3))
curve_panel(a, D, "train_loss", "(a) Training MSE", [0.02, 0.05, 0.1, 0.2, 0.5, 1.0])
curve_panel(b, D, "test_loss", "(b) Test MSE", [1.0, 1.5, 2.0, 3.0], ylim=(0.82, 3.3),
            smooth=True, band=True)
pts = scatter_panel(c, D, "test_loss", "(c) Test MSE vs. state", (1.45, 2.55),
                    [1.6, 1.8, 2.0, 2.2, 2.4],
                    {"STRATA": (10, -1, "left"), "Single-Grassmann": (7, 0, "left"),
                     "Independent": (7, 2.5, "left"), "GaLore": (-5, 9.5, "left"),
                     "AdamW": (6, -11.5, "right")})
add_legend(fig)
report(fig, "fig_etth2")
S.save(fig, OUT / "fig_etth2.pdf")
plt.close(fig)
for m in S.METHODS:
    print(f"ETTh2 {m:17s} state/AdamW={pts[m][0]:.3f}  reported test MSE={pts[m][1]:.4f}")

# MovieLens (appendix): one figure, one row per data set
fig = plt.figure(figsize=(6.75, 3.05))
gs = fig.add_gridspec(2, 3, wspace=0.25, hspace=0.6, left=0.079, right=0.982,
                      bottom=0.1, top=0.873)
letters = iter("abcdef")
for row, (name, title, val_ticks, val_ylim) in enumerate([
        ("ml100k", "MovieLens-100K", [0.9, 1.0, 1.1], (0.885, 1.165)),
        ("ml1m", "MovieLens-1M", [0.9, 1.0, 1.1, 1.2], (0.85, 1.21))]):
    D = load(name)
    a, b, c = (fig.add_subplot(gs[row, k]) for k in range(3))
    curve_panel(a, D, "train_loss", f"({next(letters)}) Training MSE", [0.1, 0.2, 0.5, 1.0])
    curve_panel(b, D, "val_metric", f"({next(letters)}) Validation RMSE", val_ticks,
                ylim=val_ylim, log=False, band=True, fmt="{:.1f}")
    curve_panel(c, D, "test_metric", f"({next(letters)}) Test RMSE", val_ticks, ylim=val_ylim,
                log=False, band=True, fmt="{:.1f}")
    a.annotate(title, xy=(0, 0.5), xycoords="axes fraction", xytext=(-29, 0),
               textcoords="offset points", rotation=90, ha="center", va="center",
               fontsize=9, fontweight="bold", color=S.INK)
    for m in S.METHODS:
        print(f"{title} {m:17s} val={D[m]['val_metric'][-REPORTED:].mean():.4f}"
              f" test={D[m]['test_metric'][-REPORTED:].mean():.4f}")
add_legend(fig)
report(fig, "fig_movielens")
S.save(fig, OUT / "fig_movielens.pdf")
plt.close(fig)
