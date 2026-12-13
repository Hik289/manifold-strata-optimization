"""Shared style of the STRATA figures.

Serif text that matches the paper (STIX, a Times design), light grids on both axes, no top or
right spines, and one color, line style, and marker per method. Every figure is drawn at its
printed size, so the font sizes below are the sizes on the page.
"""
import matplotlib as mpl
from matplotlib.lines import Line2D

INK = "#1b1b1b"
MUTED = "#6a6f78"
GRID = "#d7dde5"
BAND = "#edf1f6"

BLUE, ORANGE, TEAL, PURPLE, GRAY = "#1f77b4", "#fe6100", "#2a9d8f", "#9467bd", "#5c5c5c"
# darker shades of the same hues for text on white
TEXT = {BLUE: "#1a64a0", ORANGE: "#d65200", TEAL: "#1f7d72", PURPLE: "#7a52a6", GRAY: "#444444"}

METHODS = ["STRATA", "Single-Grassmann", "Independent", "GaLore", "AdamW"]
SHORT = {"STRATA": "STRATA", "Single-Grassmann": "Single-G", "Independent": "Indep.",
         "GaLore": "GaLore", "AdamW": "AdamW"}
# offset: epoch of the first marker; markers of different methods are staggered so they do not stack
METHOD_STYLE = {
    "STRATA": dict(color=BLUE, lw=1.9, ls="-", marker="o", ms=4.1, z=6, offset=50),
    "Single-Grassmann": dict(color=ORANGE, lw=1.25, ls=(0, (4.0, 1.6)), marker="x", ms=3.6, z=5,
                             offset=70),
    "Independent": dict(color=TEAL, lw=1.25, ls=(0, (5.0, 1.5, 1.3, 1.5)), marker="s", ms=3.4,
                        z=4, offset=90),
    "GaLore": dict(color=PURPLE, lw=1.35, ls=(0, (1.2, 1.1)), marker="^", ms=4.2, z=3, offset=30),
    "AdamW": dict(color=GRAY, lw=1.15, ls="-", marker="D", ms=3.2, z=2, offset=10),
}


def apply():
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.5,
        "axes.titlesize": 9,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8.3,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": INK,
        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.titlelocation": "left",
        "axes.titlepad": 3.5,
        "axes.labelpad": 2.0,
        "grid.color": GRID,
        "grid.linewidth": 0.45,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.pad": 2.5,
        "ytick.major.pad": 2.5,
        "xtick.minor.visible": False,
        "ytick.minor.visible": False,
        "legend.frameon": False,
        "legend.handlelength": 2.4,
        "legend.handletextpad": 0.5,
        "legend.numpoints": 1,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def text_color(color):
    return TEXT.get(color, color)


def marker_kwargs(marker, color, ms, edge="white"):
    """Filled markers get a thin white rim; the cross is drawn in the line color."""
    if marker in ("x", "+"):
        return dict(marker=marker, ms=ms, mec=color, mfc=color, mew=1.1)
    return dict(marker=marker, ms=ms, mec=edge, mfc=color, mew=0.45)


def plot_method(ax, epochs, y, method, every=100, lw=None, markers=True, first=45):
    """One learning curve in the style of its method, with markers every `every` epochs
    (none before epoch `first`, where the curves are steep and close together)."""
    st = METHOD_STYLE[method]
    kw = dict(color=st["color"], lw=lw or st["lw"], ls=st["ls"], zorder=st["z"])
    if markers:
        idx = [i for i, e in enumerate(epochs) if e >= first and (e - st["offset"]) % every == 0]
        kw.update(marker_kwargs(st["marker"], st["color"], st["ms"]), markevery=idx)
    return ax.plot(epochs, y, **kw)


def legend_handles(methods=METHODS):
    out = []
    for m in methods:
        st = METHOD_STYLE[m]
        out.append(Line2D([], [], color=st["color"], lw=st["lw"], ls=st["ls"],
                          **marker_kwargs(st["marker"], st["color"], st["ms"] + 0.4)))
    return out


def save(fig, path):
    fig.savefig(path, metadata={"CreationDate": None})


def layout_issues(fig, tol=0.5):
    """Texts that leave the canvas or overlap another text (in points); an empty list is clean."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    boxes = []
    for t in fig.findobj(mpl.text.Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        bb = t.get_window_extent(renderer)
        if bb.width == 0 or bb.height == 0:
            continue
        boxes.append((t.get_text(), bb))
    issues = []
    for s, bb in boxes:
        if bb.x0 < -tol or bb.y0 < -tol or bb.x1 > W + tol or bb.y1 > H + tol:
            issues.append(f"outside canvas: {s!r} {tuple(round(v, 1) for v in bb.extents)}")
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            (s1, b1), (s2, b2) = boxes[i], boxes[j]
            ox = min(b1.x1, b2.x1) - max(b1.x0, b2.x0)
            oy = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
            if ox > tol and oy > tol:
                issues.append(f"overlap: {s1!r} / {s2!r}")
    return issues
