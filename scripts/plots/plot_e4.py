"""E4: where lookups stop, and how many threads of a warp are still working."""
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from common import FILTERS, ROUNDS, SLOTS, WORKLOADS, load, panels, pt, save, style, workload_title

# Exit points folded into six groups (more than eight categories cannot be told apart by colour).
GROUPS = [("F1", [0]), ("F2 a F4", [1, 2, 3]), ("R1", [4]), ("R2", [5]), ("R3 e R4", [6, 7]), ("passou: vai à tabela", [8])]
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"])


def main():
    style()
    f = load("e4_facts.csv")
    f = f[f["git_commit"] == f.loc[f["timestamp"].idxmax(), "git_commit"]]   # latest session only
    g = f[f["version"] == "v1"]

    # --- exit level per round ---
    fig, axes = panels(sharey=True, height=2.6)
    for ax, w in zip(axes[0], WORKLOADS):
        ex = g[(g["workload"] == w) & (g["fact"] == "exit_level")].pivot(index="round", columns="filter", values="value") / 1e6
        left = np.zeros(len(ROUNDS))
        y = np.arange(len(ROUNDS))
        for (label, cols), color in zip(GROUPS, SLOTS):
            v = ex[cols].sum(axis=1).values
            ax.barh(y, v, left=left, height=0.6, color=color, edgecolor="white", linewidth=1.5, label=label)
            left += v
        ax.set_yticks(y)
        ax.set_yticklabels(["rodada " + r for r in ROUNDS])
        ax.set_xlim(0, 10.3)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Milhões de consultas que chegaram à rodada")
        ax.set_title(workload_title(w), loc="left")
    axes[0][0].invert_yaxis()   # the y axis is shared: invert once, so /32 is on top
    axes[0][1].legend(title="A rodada parou em", loc="center left", bbox_to_anchor=(1.0, 0.5), title_fontsize=8)
    save(fig, "e4_saidas")

    # --- active lanes per stage ---
    stages = FILTERS + ["tabela"]
    fig, axes = panels(sharey=True, height=2.5, width=7.6)
    for ax, w in zip(axes[0], WORKLOADS):
        gw = g[g["workload"] == w]
        lanes = gw[gw["fact"] == "active_lanes"].pivot(index="round", columns="filter", values="value")
        visits = gw[gw["fact"] == "warp_visits"].pivot(index="round", columns="filter", values="value")
        avg = (lanes / visits).values
        im = ax.imshow(avg, cmap=SEQUENTIAL, vmin=0, vmax=32, aspect="auto")
        for r in range(avg.shape[0]):
            for c in range(avg.shape[1]):
                ax.text(c, r, pt(avg[r, c], 1 if avg[r, c] < 31.95 else 0), ha="center", va="center", fontsize=7,
                        color="white" if avg[r, c] > 14 else "#0b0b0b")
        ax.set_xticks(range(len(stages)))
        ax.set_xticklabels(stages)
        ax.set_yticks(range(len(ROUNDS)))
        ax.set_yticklabels(["rodada " + r for r in ROUNDS])
        ax.grid(False)
        ax.set_xticks(np.arange(-0.5, len(stages)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(ROUNDS)), minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="both", length=0)
        ax.set_title(workload_title(w), loc="left")
        overall = lanes.values.sum() / visits.values.sum()
        ax.set_xlabel(f"Média geral: {pt(overall, 1)} de 32 threads ativas ({pt(100 * overall / 32, 0)}%)")
    cb = fig.colorbar(im, ax=axes[0].tolist(), fraction=0.025, pad=0.02)
    cb.set_label("Threads ativas por warp", fontsize=8)
    cb.outline.set_visible(False)
    save(fig, "e4_threads_ativas")


if __name__ == "__main__":
    main()
