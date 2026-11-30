"""Shared helpers for the figures of the report (scripts/plots/*.py).

Figures are static (PDF for LaTeX, PNG for a quick look) and labelled in
Portuguese, like the report. Conventions, applied in every script:

- colours follow the entity, in a fixed order that stays distinguishable for
  colour-blind readers: v1 blue, serial orange, trie aqua;
- one y-scale per panel: a second measure gets its own panel, never a twin axis;
- the two workloads are always side-by-side panels;
- every series also differs by marker, and has a legend.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULTS = os.path.join(ROOT, "results")
OUT = os.path.join(RESULTS, "plots")

# Categorical slots, used in this order only.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"
VIOLET, RED = "#6a4ce2", "#ec4647"
SLOTS = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

VERSION_STYLE = {   # entity -> (colour, marker, label); one fixed colour per version in every figure
    "v1": (BLUE, "o", "v1 (GPU)"),
    "serial": (ORANGE, "s", "ipBF serial"),
    "trie": (AQUA, "^", "trie"),
    "v2": (YELLOW, "v", "v2"),
    "v3a": (MAGENTA, "D", "v3a"),
    "v3b": (GREEN, "P", "v3b"),
    "v3c": (VIOLET, "X", "v3c"),
    "v5a": (RED, "*", "v5a (GPU)"),
}
WORKLOADS = ["synthetic", "random"]
FILTERS = ["F1", "F2", "F3", "F4", "R1", "R2", "R3", "R4"]
ROUNDS = ["/32", "/24", "/16", "/8"]


def style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 2.0, "lines.markersize": 6, "legend.frameon": False, "legend.fontsize": 8,
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight", "pdf.fonttype": 42,
    })


def pt(x, digits=None):
    """Number in Brazilian format (decimal comma, thousands dot)."""
    if digits is None:
        digits = 0 if abs(x) >= 100 or float(x).is_integer() else (1 if abs(x) >= 10 else 2)
    s = f"{x:,.{digits}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


PT = FuncFormatter(lambda v, _: pt(v))


def pow10(v, _=None):
    """Tick label for a log axis: 10^k as 10 mil, 1 milhão..."""
    names = {1e4: "10 mil", 3e4: "30 mil", 1e5: "100 mil", 3e5: "300 mil", 1e6: "1 milhão", 3e6: "3 milhões", 1e7: "10 milhões"}
    return names.get(float(v), pt(v))


def load(name):
    return pd.read_csv(os.path.join(RESULTS, name))


def session_medians(df, by, col):
    """Median of `col` per program run (one timestamp each), then median, min and max over the runs."""
    runs = df.groupby(by + ["timestamp"])[col].median().reset_index()
    g = runs.groupby(by)[col]
    return pd.DataFrame({"med": g.median(), "lo": g.min(), "hi": g.max(), "runs": g.size()})


def latest_session(df):
    """Rows of the code version that produced the most recent row."""
    commit = df.loc[df["timestamp"].idxmax(), "git_commit"]
    return df[df["git_commit"] == commit].copy()


def med_iqr(df, by, col):
    g = df.groupby(by)[col]
    return pd.DataFrame({"med": g.median(), "q1": g.quantile(0.25), "q3": g.quantile(0.75)})


def panels(ncols=2, nrows=1, width=7.2, height=2.9, **kw):
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, height * nrows), squeeze=False, **kw)
    return fig, axes


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    # No creation date in the PDF, so regenerating a figure from the same data gives the same file.
    fig.savefig(os.path.join(OUT, name + ".pdf"), metadata={"CreationDate": None})
    fig.savefig(os.path.join(OUT, name + ".png"))
    plt.close(fig)
    print("wrote", os.path.join("results", "plots", name + ".pdf"))


def counters(facts, version="v1", batch=10_000_000):
    """Counter facts of the instrumented runs as one tidy frame."""
    f = facts[(facts["version"] == version) & (facts["batch_size"] == batch)]
    return f


def workload_title(w):
    return {"synthetic": "Carga synthetic", "random": "Carga random"}[w]
