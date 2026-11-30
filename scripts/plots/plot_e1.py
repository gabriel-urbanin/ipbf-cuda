"""E1 and E6: throughput and speedup versus batch size; where v1's time goes."""
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from common import (AQUA, BLUE, ORANGE, SLOTS, PT, VERSION_STYLE, WORKLOADS, latest_session, load, med_iqr,
                    panels, pow10, pt, save, style, workload_title)


def batch_axis(ax, batches):
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(batches))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(pow10))
    ax.tick_params(axis="x", labelrotation=30)
    ax.set_xlabel("Consultas por lote")


def main():
    style()
    d = latest_session(load("e1.csv"))
    d["ml_total"] = d["batch_size"] / d["total_ms"] / 1e3
    d["ml_kernel"] = d["batch_size"] / d["kernel_ms"] / 1e3
    batches = sorted(d["batch_size"].unique())

    # --- throughput ---
    fig, axes = panels(sharey=True)
    for ax, w in zip(axes[0], WORKLOADS):
        dw = d[d["workload"] == w]
        for v in ("v5a", "v1", "serial", "trie"):
            color, marker, label = VERSION_STYLE[v]
            if not (dw["version"] == v).any():
                continue
            s = med_iqr(dw[dw["version"] == v], "batch_size", "ml_total")
            ax.fill_between(s.index, s["q1"], s["q3"], color=color, alpha=0.18, linewidth=0)
            ax.plot(s.index, s["med"], color=color, marker=marker, label=label + (", ponta a ponta" if v in ("v1", "v5a") else ""))
        k = med_iqr(dw[dw["version"] == "v1"], "batch_size", "ml_kernel")
        ax.plot(k.index, k["med"], color=BLUE, marker="o", markerfacecolor="white", linestyle="--", linewidth=1.4,
                label="v1 (GPU), só o kernel")
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(PT)
        batch_axis(ax, batches)
        ax.set_title(workload_title(w), loc="left")
    axes[0][0].set_ylabel("Milhões de consultas por segundo")
    axes[0][1].legend(loc="center right")
    save(fig, "e1_vazao")

    # --- speedup ---
    fig, axes = panels(sharey=True)
    top = 0.0
    for ax, w in zip(axes[0], WORKLOADS):
        m = d[d["workload"] == w].groupby(["batch_size", "version"])["total_ms"].median().unstack()
        final = "v5a" if "v5a" in m.columns else "v1"
        for ref, color, marker, label in (("serial", ORANGE, "s", "sobre o ipBF serial"), ("trie", AQUA, "^", "sobre a trie")):
            sp = m[ref] / m[final]
            ax.plot(sp.index, sp.values, color=color, marker=marker, label=f"{final} {label}")
            ax.annotate(pt(sp.iloc[-1], 0) + "×", (sp.index[-1], sp.iloc[-1]), textcoords="offset points", xytext=(6, -3),
                        fontsize=8)
            if final != "v1":
                sp1 = m[ref] / m["v1"]
                ax.plot(sp1.index, sp1.values, color=color, marker=marker, markerfacecolor="white", linestyle="--",
                        linewidth=1.4, label=f"v1 {label}")
        top = max(top, float((m["serial"] / m[final]).max()))
        batch_axis(ax, batches)
        ax.set_xlim(batches[0] * 0.7, batches[-1] * 2.2)
        ax.set_title(workload_title(w), loc="left")
    axes[0][0].set_ylabel("Speedup de ponta a ponta")
    axes[0][0].set_ylim(0, top * 1.08)   # shared axis: set once
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.17))
    save(fig, "e1_speedup")

    # --- E6: share of the end-to-end time ---
    parts = [("kernel_ms", "kernel"), ("h2d_ms", "cópia H2D"), ("d2h_ms", "cópia D2H"), ("resto", "chamadas e espera")]
    fig, axes = panels(sharey=True, height=3.0)
    for ax, w in zip(axes[0], WORKLOADS):
        m = d[(d["workload"] == w) & (d["version"] == "v1")].groupby("batch_size")[["h2d_ms", "kernel_ms", "d2h_ms", "total_ms"]].median()
        m["resto"] = (m["total_ms"] - m["h2d_ms"] - m["kernel_ms"] - m["d2h_ms"]).clip(lower=0)
        share = 100 * m[[p for p, _ in parts]].div(m["total_ms"], axis=0)
        x = np.arange(len(share))
        bottom = np.zeros(len(share))
        for (col, label), color in zip(parts, SLOTS):
            ax.bar(x, share[col], bottom=bottom, width=0.62, color=color, edgecolor="white", linewidth=1.5, label=label)
            bottom += share[col].values
        ax.set_xticks(x)
        ax.set_xticklabels([pow10(b) for b in share.index], rotation=30, ha="right")
        ax.set_xlabel("Consultas por lote")
        ax.set_ylim(0, 100)
        ax.grid(axis="x", visible=False)
        ax.set_title(workload_title(w), loc="left")
    axes[0][0].set_ylabel("Parte do tempo total (%)")
    axes[0][1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, "e6_etapas")


if __name__ == "__main__":
    main()
