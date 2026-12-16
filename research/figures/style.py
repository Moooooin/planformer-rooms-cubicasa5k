"""House style of every Trajanos figure: zinc greys, one black highlight, light dashed y grid."""

import math

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

# Palette: black marks the method in focus, greys the rest
HIGHLIGHT = "#0a0a0c"
DARK = "#52525b"
MID = "#71717a"
GREY = "#a1a1aa"
LIGHT = "#d4d4d8"
GRID = "#e4e4e7"
TEXT = "#18181b"
SERIES = (  # Every other line: (colour, dash); dashes keep them apart in print
    (DARK, "-"),
    (DARK, "--"),
    (MID, "-."),
    (GREY, "-"),
    (LIGHT, "-"),
    (GREY, ":"),
    (MID, "--"),
    (GREY, "-."),
)
BAR_WIDTH = 0.68
FIGSIZE = (10, 4.2)  # 1440 x 605 px at DPI
DPI = 144

RC = {
    "figure.figsize": FIGSIZE,
    "figure.facecolor": "white",
    "font.size": 13,
    "text.color": TEXT,
    "axes.labelcolor": TEXT,
    "axes.edgecolor": GRID,
    "axes.linewidth": 1.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.axisbelow": True,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.prop_cycle": mpl.cycler(color=[HIGHLIGHT] + [color for color, _ in SERIES]),
    "grid.color": GRID,
    "grid.linestyle": "--",
    "grid.linewidth": 0.8,
    "xtick.color": TEXT,
    "ytick.color": TEXT,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "xtick.major.pad": 6,
    "lines.linewidth": 1.8,
    "errorbar.capsize": 6,
    "legend.frameon": False,
    "legend.fontsize": 11,
    "savefig.dpi": DPI,
    "savefig.bbox": "tight",
    "svg.hashsalt": "trajanos",  # Byte-stable SVG ids
}


def apply():
    """Set the house style for every figure drawn after this call."""
    mpl.rcParams.update(RC)


def bars(ax, labels, values, errors=None, highlight=None, light=(), digits=3):
    """Bars with value labels above, optional [low, high] error bars; highlight black + bold."""
    colors = [HIGHLIGHT if label == highlight else LIGHT if label in light else GREY
              for label in labels]
    yerr = None
    if errors is not None:  # [low, high] per bar -> distances below and above the value
        yerr = [[value - low for value, (low, _) in zip(values, errors, strict=True)],
                [high - value for value, (_, high) in zip(values, errors, strict=True)]]
    ax.bar(labels, values, width=BAR_WIDTH, color=colors, yerr=yerr, ecolor=HIGHLIGHT)

    # Value labels (above the error bar if there is one)
    tops = values if errors is None else [high for _, high in errors]
    pad = 0.02 * max(tops)
    for i, (label, value, top) in enumerate(zip(labels, values, tops, strict=True)):
        ax.text(i, top + pad, f"{value:.{digits}f}", ha="center", va="bottom",
                fontweight="bold" if label == highlight else "normal")
    for tick in ax.get_xticklabels():
        tick.set_fontweight("bold" if tick.get_text() == highlight else "normal")


def grouped_bars(ax, groups, series, highlight=None, digits=3, labels=True):
    """Bars per group (x) and series (name -> values per group); highlight series black."""
    names = list(series)
    width = BAR_WIDTH / len(names)
    shades = [GREY, LIGHT, MID, DARK]
    others = iter(shades * len(names))
    for i, name in enumerate(names):
        color = HIGHLIGHT if name == highlight else next(others)
        x = [g + (i - (len(names) - 1) / 2) * width for g in range(len(groups))]
        ax.bar(x, series[name], width=width * 0.92, color=color, label=name)
        if labels:
            for xi, value in zip(x, series[name], strict=True):
                ax.text(xi, value + 0.01, f"{value:.{digits}f}", ha="center", va="bottom",
                        fontsize=9, rotation=90 if len(names) > 2 else 0,
                        fontweight="bold" if name == highlight else "normal")
    ax.set_xticks(range(len(groups)), groups)


def lines(ax, x, series, highlight=None, bands=None):
    """One line per series (name -> y); highlight thick black, the rest grey with dashes."""
    others = iter(SERIES * len(series))
    for name, y in series.items():
        if name == highlight:
            ax.plot(x, y, color=HIGHLIGHT, linewidth=3.2, label=name, zorder=3)
        else:
            color, dash = next(others)
            ax.plot(x, y, color=color, linestyle=dash, label=name)
        if bands and name in bands:  # (low, high) per x, e.g. a bootstrap interval
            low, high = bands[name]
            ax.fill_between(x, low, high, color=GRID, alpha=0.9, linewidth=0, zorder=1)


def zoom(ax, values, top=1.0):
    """Y range from just under the lowest score to top on 0.05 steps (scores near 1 readable)."""
    low = max(0.0, math.floor((min(values) - 0.02) * 20) / 20)
    ax.set_ylim(low, top + (top - low) * 0.02)


def integer_x(ax):
    """Whole-number ticks on x (epochs)."""
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))


def legend_below(ax, ncol=None):
    """Legend in one row centred under the axes, as in the paper figures."""
    handles, names = ax.get_legend_handles_labels()
    ax.legend(handles, names, loc="upper center", bbox_to_anchor=(0.5, -0.18),
              ncol=ncol or len(names), handlelength=2.6, columnspacing=1.6)


def save(fig, path):
    """Write the figure as PNG (and PDF for the paper) with stable metadata, then close it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), metadata={"Software": None})
    fig.savefig(path.with_suffix(".pdf"), metadata={"Creator": None, "Producer": None,
                                                    "CreationDate": None})
    plt.close(fig)
