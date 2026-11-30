"""E5: does the block size matter?"""
from common import BLUE, PT, WORKLOADS, latest_session, load, med_iqr, panels, save, style, workload_title


def main():
    style()
    d = latest_session(load("e5.csv"))
    facts = load("e5_facts.csv")
    occ = facts[facts["fact"] == "occupancy_fraction"].groupby("threads_per_block")["value"].first()
    sizes = sorted(d["threads_per_block"].unique())
    fig, axes = panels(sharey=True)
    for ax, w in zip(axes[0], WORKLOADS):
        s = med_iqr(d[d["workload"] == w], "threads_per_block", "kernel_ms")
        ax.fill_between(range(len(s)), s["q1"], s["q3"], color=BLUE, alpha=0.18, linewidth=0)
        ax.plot(range(len(s)), s["med"], color=BLUE, marker="o")
        ax.set_xticks(range(len(sizes)))
        ax.set_xticklabels([str(int(t)) for t in sizes])
        ax.yaxis.set_major_formatter(PT)
        ax.set_xlabel("Threads por bloco")
        ax.set_title(workload_title(w), loc="left")
    axes[0][0].set_ylabel("Tempo do kernel (ms)")
    axes[0][0].set_ylim(0, d["kernel_ms"].quantile(0.75) * 1.25)   # shared axis: set once
    same = occ.min() == occ.max()
    fig.text(0.5, -0.09, "Ocupação teórica: " + (f"{100 * occ.iloc[0]:.0f}% em todos os tamanhos de bloco" if same else
             ", ".join(f"{int(t)}: {100 * o:.0f}%" for t, o in occ.items())), ha="center", fontsize=8, color="#666666")
    save(fig, "e5_bloco")


if __name__ == "__main__":
    main()
