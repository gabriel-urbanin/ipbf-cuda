"""E2: how close the v1 kernel is to the card's ceiling for random reads."""
import os
import re

import numpy as np

from common import BLUE, INK2, PT, RESULTS, WORKLOADS, load, panels, pt, save, style

LARGE = (0, 4, 5)   # F1, R1 and R2: the filters that do not fit in the 1 MiB cache


def random_read_ceiling():
    """G reads/s on the largest buffers, from the output of `make check` (results/check_gpu.txt)."""
    rates = []
    with open(os.path.join(RESULTS, "check_gpu.txt")) as f:
        for line in f:
            m = re.match(r"\s*([0-9.]+) MiB\s+[0-9.]+ G reads/s \([^)]*\)\s+([0-9.]+) G reads/s", line)
            if m and float(m.group(1)) >= 32:
                rates.append(float(m.group(2)))
    return float(np.median(rates))


def main():
    style()
    ceiling = random_read_ceiling()
    v = load("versions.csv")
    v = v[(v["version"] == "v1") & (v["batch_size"] == 10_000_000)]
    v = v[v["git_commit"] == v.loc[v["timestamp"].idxmax(), "git_commit"]]
    f = load("e4_facts.csv")
    g = f[(f["version"] == "v1") & (f["git_commit"] == f.loc[f["timestamp"].idxmax(), "git_commit"])]
    rows = []
    for w in WORKLOADS:
        kernel_s = v[v["workload"] == w]["kernel_ms"].median() / 1e3
        gw = g[g["workload"] == w]
        tested = gw[gw["fact"] == "filters_tested"]
        large = tested[tested["filter"].isin(LARGE)]["value"].sum()
        probes = gw[gw["fact"] == "table_probes"]["value"].sum()
        rows.append((w, (large + probes) / kernel_s / 1e9))

    fig, axes = panels(ncols=1, width=6.0, height=1.9)
    ax = axes[0][0]
    y = np.arange(len(rows))
    vals = [r[1] for r in rows]
    ax.barh(y, vals, height=0.5, color=BLUE)
    for yy, val in zip(y, vals):
        ax.text(ceiling + 0.03, yy, f"{pt(val, 2)}  ({pt(100 * val / ceiling, 0)}% do teto)", va="center", fontsize=8)
    ax.axvline(ceiling, color=INK2, linewidth=0.9, linestyle=(0, (4, 3)))
    ax.annotate(f"teto medido para leituras aleatórias: {pt(ceiling, 2)}", (ceiling, 1.0), xycoords=("data", "axes fraction"),
                xytext=(0, 4), textcoords="offset points", ha="right", fontsize=7, color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels(["carga " + r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, ceiling * 1.6)
    ax.xaxis.set_major_formatter(PT)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Leituras fora da cache feitas pelo kernel da v1 (bilhões por segundo)")
    save(fig, "e2_banda")


if __name__ == "__main__":
    main()
