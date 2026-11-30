"""E2: effective memory bandwidth of the v1 kernel against the card's ceiling."""
import numpy as np

from common import BLUE, INK2, ORANGE, WORKLOADS, latest_session, load, panels, pt, save, style

MEASURED_CEILING, THEORETICAL_PEAK = 92.0, 112.0   # GB/s, from `make check`


def main():
    style()
    t = latest_session(load("e1.csv"))
    t = t[(t["version"] == "v1") & (t["batch_size"] == 10_000_000)]
    f = load("e4_facts.csv")
    g = f[f["version"] == "v1"]
    rows = []
    for w in WORKLOADS:
        kernel_s = t[t["workload"] == w]["kernel_ms"].median() / 1e3
        gw = g[g["workload"] == w]
        filt = gw[gw["fact"] == "filters_tested"]["value"].sum()
        probes = gw[gw["fact"] == "table_probes"]["value"].sum()
        n = 1e7
        requested = n * 8 + filt * 8 + probes * 12            # bytes the code asks for
        sectors = n * 8 + (filt + probes) * 32                # one 32-byte sector per random read
        rows.append((w, requested / kernel_s / 1e9, sectors / kernel_s / 1e9))

    fig, axes = panels(ncols=1, width=6.0, height=2.3)
    ax = axes[0][0]
    y = np.arange(len(rows))
    for k, (label, color) in enumerate((("bytes pedidos pelo código", BLUE), ("setores de 32 bytes por leitura", ORANGE))):
        vals = [r[1 + k] for r in rows]
        ax.barh(y + (k - 0.5) * 0.36, vals, height=0.32, color=color, label=label)
        for yy, v in zip(y + (k - 0.5) * 0.36, vals):
            ax.text(v + 1.2, yy, pt(v, 1), va="center", fontsize=8)
    for x, label, ha, dx in ((MEASURED_CEILING, "teto medido: 92 GB/s", "right", -3),
                             (THEORETICAL_PEAK, "pico teórico: 112 GB/s", "left", 3)):
        ax.axvline(x, color=INK2, linewidth=0.9, linestyle=(0, (4, 3)))
        ax.annotate(label, (x, 1.0), xycoords=("data", "axes fraction"), xytext=(dx, 4), textcoords="offset points",
                    ha=ha, fontsize=7, color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels(["carga " + r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 150)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Largura de banda efetiva do kernel da v1 (GB/s)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2)
    save(fig, "e2_banda")


if __name__ == "__main__":
    main()
