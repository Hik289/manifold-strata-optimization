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
Run:  python figures/plot_learning_curves.py   (writes both PDFs to figures/)
"""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7,
    "axes.labelsize": 7,
    "axes.titlesize": 7,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 7,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5,
    "pdf.fonttype": 42,
})
HERE = Path(__file__).resolve().parent
OUT = HERE
INK, MUTED, GRID = "0.2", "0.45", "0.91"
ORDER = ["STRATA", "Single-Grassmann", "Independent", "GaLore", "AdamW"]
COLOR = {  # Okabe-Ito, as in the other figures of the paper
    "STRATA": "#D55E00",
    "Single-Grassmann": "#0072B2",
    "Independent": "#CC79A7",
    "GaLore": "#009E73",
    "AdamW": "#3A3A3A",
}
LABEL = {"STRATA": "STRATA", "Single-Grassmann": "Single-Grassmann",
         "Independent": "Independent", "GaLore": "GaLore", "AdamW": "AdamW"}
SHORT = {"STRATA": "STRATA", "Single-Grassmann": "Single-G",
         "Independent": "Indep.", "GaLore": "GaLore", "AdamW": "AdamW"}
LW = {m: (1.6 if m == "STRATA" else 1.0) for m in ORDER}
Z = {m: (5 if m == "STRATA" else 3) for m in ORDER}
WINDOW = 25  # moving-average window (epochs) of panel (b)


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


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("0.35")
    ax.spines["bottom"].set_color("0.35")
    ax.tick_params(colors="0.25", which="both")
    ax.grid(True, axis="y", which="major", color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def log_ticks(ax, ticks, fmt="{:g}"):
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt.format(v)))


def panel_title(ax, text):
    ax.set_title(text, loc="left", fontsize=7, color=INK, pad=3, fontweight="bold")


def curve_panel(ax, D, key, title, ticks, ylim=None, smooth=False, log=True, band=False):
    if band:
        ax.axvspan(900.5, 1000, color="0.93", lw=0, zorder=0)
    for m in ORDER[::-1]:
        d = D[m]
        y = d[key]
        if smooth:
            ax.plot(d["epoch"], y, color=COLOR[m], lw=0.45, alpha=0.28, zorder=Z[m] - 1)
            y = moving_average(y, WINDOW)
        ax.plot(d["epoch"], y, color=COLOR[m], lw=LW[m], zorder=Z[m], solid_capstyle="round")
    if log:
        ax.set_yscale("log")
        log_ticks(ax, ticks)
    else:
        ax.set_yticks(ticks)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_xlim(0, 1000)
    ax.set_xticks([0, 250, 500, 750, 1000])
    ax.set_xlabel("Epoch", labelpad=1.5)
    if band:
        top = ax.get_ylim()[1]
        ax.text(950, top / 1.025 if log else top - 0.02 * (top - ax.get_ylim()[0]), "reported",
                ha="center", va="top", fontsize=5.6, color=MUTED)
    panel_title(ax, title)
    style(ax)


def scatter_panel(ax, D, key, title, ylim, ticks, offsets):
    adamw_state = D["AdamW"]["state"]
    pts = {m: (D[m]["state"] / adamw_state, float(D[m][key][-100:].mean())) for m in ORDER}
    for m in ORDER[::-1]:
        x, y = pts[m]
        big = m == "STRATA"
        ax.scatter([x], [y], s=95 if big else 28, color=COLOR[m], edgecolor="white",
                   linewidth=0.7, zorder=Z[m] + 1, marker="*" if big else "o")
        dx, dy, ha = offsets[m]
        ax.annotate(f"{SHORT[m]}  {y:.3f}", (x, y), xytext=(dx, dy), textcoords="offset points",
                    ha=ha, va="center", fontsize=6.2, color=COLOR[m] if big else INK,
                    fontweight="bold" if big else "normal")
    ax.set_xlim(0, 1.08)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_ylim(*ylim)
    ax.set_yticks(ticks)
    ax.set_xlabel("Optimizer state / AdamW", labelpad=1.5)
    ax.grid(True, axis="x", color=GRID, lw=0.5)
    panel_title(ax, title)
    style(ax)
    lo, hi = ylim
    ax.annotate("", xy=(0.03, lo + 0.03 * (hi - lo)), xytext=(0.16, lo + 0.16 * (hi - lo)),
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.6, mutation_scale=6))
    ax.text(0.165, lo + 0.13 * (hi - lo), "better", fontsize=5.8, color=MUTED, ha="left",
            va="center")
    return pts


def new_figure(ratios=(1.0, 1.0, 0.86)):
    fig = plt.figure(figsize=(6.75, 1.64))
    gs = fig.add_gridspec(1, 3, width_ratios=list(ratios), wspace=0.34,
                          left=0.052, right=0.985, bottom=0.205, top=0.795)
    return fig, [fig.add_subplot(gs[0, i]) for i in range(3)]


def finish(fig, out, legend_y=1.02):
    handles = [Line2D([], [], color=COLOR[m], lw=LW[m] + 0.2) for m in ORDER]
    fig.legend(handles, [LABEL[m] for m in ORDER], loc="upper center", ncol=5,
               bbox_to_anchor=(0.5, legend_y), frameon=False, handlelength=1.9,
               columnspacing=1.8, handletextpad=0.5, borderaxespad=0.0)
    fig.savefig(OUT / out)
    plt.close(fig)


# Figure 3: ETTh2 (MSE is both the loss and the reported metric)
D = load("etth2")
fig, (a, b, c) = new_figure()
curve_panel(a, D, "train_loss", "(a) Training MSE", [0.02, 0.05, 0.1, 0.2, 0.5, 1.0])
curve_panel(b, D, "test_loss", "(b) Test MSE", [1.0, 1.5, 2.0, 3.0], ylim=(0.82, 3.3),
            smooth=True, band=True)
pts = scatter_panel(c, D, "test_loss", "(c) Test MSE vs. state", (1.45, 2.55),
                    [1.6, 1.8, 2.0, 2.2, 2.4],
                    {"STRATA": (8, -1, "left"), "Single-Grassmann": (6, 0, "left"),
                     "Independent": (6, 3.5, "left"), "GaLore": (0, 8, "center"),
                     "AdamW": (-4, -8, "right")})
finish(fig, "fig_etth2.pdf")
for m in ORDER:
    print(f"ETTh2 {m:17s} state/AdamW={pts[m][0]:.3f}  reported test MSE={pts[m][1]:.4f}")

# MovieLens (appendix): one figure, one row per data set
fig = plt.figure(figsize=(6.75, 3.05))
gs = fig.add_gridspec(2, 3, wspace=0.34, hspace=0.62, left=0.085, right=0.985,
                      bottom=0.105, top=0.875)
letters = iter("abcdef")
for row, (name, title, val_ticks, val_ylim) in enumerate([
        ("ml100k", "MovieLens-100K", [0.9, 1.0, 1.1], (0.885, 1.165)),
        ("ml1m", "MovieLens-1M", [0.9, 1.0, 1.1, 1.2], (0.85, 1.21))]):
    D = load(name)
    a, b, c = (fig.add_subplot(gs[row, k]) for k in range(3))
    curve_panel(a, D, "train_loss", f"({next(letters)}) Training MSE", [0.1, 0.2, 0.5, 1.0])
    curve_panel(b, D, "val_metric", f"({next(letters)}) Validation RMSE", val_ticks,
                ylim=val_ylim, log=False, band=True)
    curve_panel(c, D, "test_metric", f"({next(letters)}) Test RMSE", val_ticks, ylim=val_ylim,
                log=False, band=True)
    a.annotate(title, xy=(0, 0.5), xycoords="axes fraction", xytext=(-38, 0),
               textcoords="offset points", rotation=90, ha="center", va="center",
               fontsize=7.2, fontweight="bold", color=INK)
    for m in ORDER:
        print(f"{title} {m:17s} val={D[m]['val_metric'][-100:].mean():.4f}"
              f" test={D[m]['test_metric'][-100:].mean():.4f}")
finish(fig, "fig_movielens.pdf", legend_y=1.005)
