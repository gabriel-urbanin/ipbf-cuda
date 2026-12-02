"""E10: the table-only ablation (v1 without the filters) against v1."""
import numpy as np

from common import BLUE, ORANGE, PT, WORKLOADS, load, panels, pt, save, session_medians, style, workload_title

# The table-only kernel is v1 minus the filters, so it keeps v1's colour and is
# told apart by a dashed line and hollow markers.
ROWS = [("v1", "v1 (com filtros)"), ("v1-table", "v1-table (sem filtros)")]


def latest(name):
    d = load(name)
    return d[d["git_commit"] == d.loc[d["timestamp"].idxmax(), "git_commit"]]


def main():
    style()
    d = latest("e10.csv")
    d = d[d["batch_size"] == 10_000_000]

    # --- end-to-end time at the real table size, split into kernel and the rest ---
    fig, axes = panels(sharey=True, height=1.9, width=7.6)
    for ax, w in zip(axes[0], WORKLOADS):
        dw = d[d["workload"] == w]
        total = session_medians(dw, ["version"], "total_ms")["med"]
        kernel = session_medians(dw, ["version"], "kernel_ms")["med"]
        y = np.arange(len(ROWS))
        for yy, (name, _) in zip(y, ROWS):
            ax.barh(yy, kernel[name], height=0.55, color=BLUE, edgecolor="white", linewidth=1.5,
                    label="kernel" if yy == 0 else None)
            ax.barh(yy, total[name] - kernel[name], left=kernel[name], height=0.55, color=ORANGE, edgecolor="white",
                    linewidth=1.5, label="cópias e chamadas" if yy == 0 else None)
            ax.text(kernel[name] / 2, yy, pt(kernel[name], 1), va="center", ha="center", fontsize=8, color="white")
            ax.text(total[name] + 1.5, yy, pt(total[name], 1), va="center", fontsize=8)
        ax.set_yticks(y)
        ax.set_yticklabels([label for _, label in ROWS])
        ax.set_xlim(0, 118)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Tempo de ponta a ponta (ms)")
        ax.set_title(workload_title(w), loc="left")
    axes[0][0].invert_yaxis()   # shared axis: invert once
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="lower center", ncol=2, bbox_to_anchor=(0.6, -0.3))
    save(fig, "e10_tempo")

    # --- kernel time as the routing table grows: where the two lines cross ---
    s = latest("e10s.csv")
    f = load("e10s_facts.csv")
    f = f[f["version"] == "v1"]   # v1 rows carry the real filter size (table-only rows record 0)
    mem = (f[f["fact"] == "table_bytes"].groupby("num_entries")["value"].first() +
           f[f["fact"] == "filter_bytes"].groupby("num_entries")["value"].first()) / 2**20
    fig, axes = panels(sharey=True, height=3.0)
    for ax, w in zip(axes[0], WORKLOADS):
        m = s[s["workload"] == w].groupby(["num_entries", "version"])["kernel_ms"].median().unstack("version")
        x = mem.reindex(m.index).values
        ax.plot(x, m["v1"].values, color=BLUE, marker="o", label=ROWS[0][1])
        ax.plot(x, m["v1-table"].values, color=BLUE, marker="o", markerfacecolor="white", linestyle="--", label=ROWS[1][1])
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(PT)
        ax.set_xlabel("Memória total: filtros + tabela hash (MiB)")
        ax.set_title(workload_title(w), loc="left")
    axes[0][0].set_ylim(0, s["kernel_ms"].quantile(0.99) * 1.12)
    axes[0][0].set_ylabel("Tempo do kernel (ms)")
    axes[0][0].legend(loc="lower right")
    save(fig, "e10s_tamanho")


if __name__ == "__main__":
    main()
