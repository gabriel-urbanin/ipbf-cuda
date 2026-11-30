"""E7: measured false positives of the /24 round against two estimates."""
import numpy as np

from common import AQUA, BLUE, ORANGE, PT, WORKLOADS, load, panels, save, style, workload_title

KEY = ["workload", "bits_per_item"]
ROUND = 1   # /24, where almost all entries live


def main():
    style()
    f = load("e3_facts.csv")
    g = f[(f["version"] == "v1") & (f["batch_size"] == 10_000_000)]

    def series(fact, **where):
        x = g[g["fact"] == fact]
        for col, val in where.items():
            x = x[x[col] == val]
        return x.groupby(KEY)["value"].first()

    reached = series("filters_tested", round=ROUND, filter=0)
    passed = series("exit_level", round=ROUND, filter=8)
    hits = series("rounds", round=ROUND)
    measured = (passed - hits) / (reached - hits)          # absent keys that passed all eight filters

    build = f[f["fact"].isin(["filter_bits_set", "filter_words"])].groupby(KEY + ["fact", "filter"])["value"].first().unstack("fact")
    fill = (build["filter_bits_set"] / (64 * build["filter_words"])).unstack("filter")
    eight = fill.prod(axis=1)                              # all eight filters independent
    three = fill[0] * fill[4] * fill[5]                    # only F1, R1 and R2, which carry the whole /24 entry

    fig, axes = panels(sharey=True, height=3.0)
    for ax, w in zip(axes[0], WORKLOADS):
        m = measured[w].replace(0, np.nan)
        ax.plot(eight[w].index, eight[w].values, color=AQUA, marker="^", linestyle=":", label="estimativa: 8 filtros independentes")
        ax.plot(three[w].index, three[w].values, color=ORANGE, marker="s", linestyle="--", label="estimativa: só F1, R1 e R2")
        ax.plot(m.index, m.values, color=BLUE, marker="o", label="medido")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_ylim(1e-12, 2)
        ax.xaxis.set_major_formatter(PT)
        ax.set_xlabel("Bits por item (c)")
        ax.set_title(workload_title(w), loc="left")
    axes[0][0].set_ylabel("Chance de uma chave ausente\npassar pelos filtros (rodada /24)")
    axes[0][0].legend(loc="lower left")
    save(fig, "e7_falsos_positivos")


if __name__ == "__main__":
    main()
