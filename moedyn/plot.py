"""Shared figure style for all experiment reports (light mode, validated default palette).

Domain colors are fixed: a domain keeps its color in every figure.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
DOMAINS = ["code", "arxiv", "math", "wiki_en", "c4", "wiki_fr"]
DCOL = dict(zip(DOMAINS, SERIES))
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "svg.fonttype": "none", "svg.hashsalt": "moe-inference",
    "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 9,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.titlecolor": TEXT, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "lines.linewidth": 2, "lines.markersize": 5,
    "legend.frameon": False, "text.color": TEXT,
})

EXP = Path("experiments/level-1-characterization")


def save(fig, out, name):
    """Save as SVG (used in the reports) and PNG (slides, previews), without date metadata."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.svg", metadata={"Date": None})
    fig.savefig(out / f"{name}.png", metadata={"Software": None})
    plt.close(fig)
