"""E3 and E3b: filter size, table size and what they say about memory."""
import pandas as pd

from common import BLUE, INK2, ORANGE, PT, WORKLOADS, load, panels, save, style, workload_title

KEY = ["workload", "bits_per_item", "num_entries"]


def joined(name):
    """Timings of one size sweep joined with the counters of the same configurations."""
    t, f = load(f"{name}.csv"), load(f"{name}_facts.csv")
    d = t[t["version"] == "v1"].groupby(KEY).agg(kernel_ms=("kernel_ms", "median"), filter_bytes=("filter_bytes", "first"))
    s = t[t["version"] == "serial"].groupby(KEY).agg(serial_ms=("total_ms", "median"), serial_batch=("batch_size", "first"))
    g = f[(f["version"] == "v1") & (f["batch_size"] == 10_000_000)]

    def total(fact, stage=None):
        x = g[g["fact"] == fact]
        if stage is not None:
            x = x[x["filter"] == stage] if stage == 8 else x[x["filter"] < 8]
        return x.groupby(KEY)["value"].sum()

    d = d.join(s)
    d["table_bytes"] = f[f["fact"] == "table_bytes"].groupby(KEY)["value"].first()
    d["reads"] = (total("filters_tested") + total("table_probes")) / 1e7
    d["visits"] = total("warp_visits")
    d["fp_rate"] = (total("filter_passes") - total("table_hits")) / total("filter_passes")
    d["filter_mib"] = d["filter_bytes"] / 2**20
    d["total_mib"] = (d["filter_bytes"] + d["table_bytes"]) / 2**20
    d["gpu_ns_visit"] = d["kernel_ms"] * 1e6 / d["visits"]
    d["cpu_ns_lookup"] = d["serial_ms"] * 1e6 / d["serial_batch"]
    d["cpu_ns_read"] = d["cpu_ns_lookup"] / d["reads"]
    return d.reset_index()


def cache_line(ax, x, label):
    ax.axvline(x, color=INK2, linewidth=0.9, linestyle=(0, (4, 3)))
    ax.annotate(label, (x, 0.0), xycoords=("data", "axes fraction"), xytext=(3, 5), textcoords="offset points",
                fontsize=7, color=INK2)


def grid_of_lines(data, rows, xcol, xlabel, name, height):
    """One row of panels per measure, one column per workload; each row shares its y scale."""
    fig, axes = panels(nrows=len(rows), height=height, sharex=True, sharey="row")
    for r, (col, label, color, marker, cache) in enumerate(rows):
        for c, w in enumerate(WORKLOADS):
            ax = axes[r][c]
            dw = data[data["workload"] == w].sort_values(xcol)
            ax.plot(dw[xcol], dw[col], color=color, marker=marker)
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter(PT)
            ax.yaxis.set_major_formatter(PT)
            if cache:
                cache_line(ax, *cache)
            if r == 0:
                ax.set_title(workload_title(w), loc="left")
            if r == len(rows) - 1:
                ax.set_xlabel(xlabel)
        axes[r][0].set_ylim(0, data[col].max() * 1.1)   # shared across the row: set once, from all the data
        axes[r][0].set_ylabel(label)
    save(fig, name)


def main():
    style()
    e3, e3b = joined("e3"), joined("e3b")

    # --- E3: three measures against the total filter size, one panel each ---
    rows = [("kernel_ms", "v1: tempo do kernel (ms)", BLUE, "o", (1.0, "cache L2 da GPU, 1 MiB")),
            ("cpu_ns_lookup", "Serial: ns por consulta", ORANGE, "s", (9.0, "cache L3 da CPU, 9 MiB")),
            ("fp_pct", "Falsos positivos (%)", INK2, "D", None)]
    e3["fp_pct"] = 100 * e3["fp_rate"]
    grid_of_lines(e3, rows, "filter_mib", "Tamanho total dos oito filtros (MiB)", "e3_filtros", 2.1)

    # --- diagnostic: cost of one step when the whole structure shrinks (E3b) ---
    rows = [("gpu_ns_visit", "v1: ns por etapa de warp", BLUE, "o", (1.0, "cache L2 da GPU, 1 MiB")),
            ("cpu_ns_read", "Serial: ns por leitura", ORANGE, "s", (9.0, "cache L3 da CPU, 9 MiB"))]
    grid_of_lines(e3b, rows, "total_mib", "Memória total: filtros + tabela hash (MiB)", "e3b_memoria", 2.3)

if __name__ == "__main__":
    main()
