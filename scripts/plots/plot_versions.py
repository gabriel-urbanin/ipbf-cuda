"""The optimized versions: time per version, effect of table size, block size, compaction."""
import numpy as np

from common import (BLUE, INK2, ORANGE, PT, VERSION_STYLE, WORKLOADS, load, panels, pt, save, session_medians, style,
                    workload_title)

ORDER = ["v1", "v2", "v3a", "v3b", "v3c", "v5a", "v5b"]
LABEL = {"v1": "v1  ingênua", "v2": "v2  + leitura só-leitura", "v3a": "v3a + memória constante",
         "v3b": "v3b + resto sem divisão", "v3c": "v3c + compactação", "v5a": "v5a = v3b + memória fixada",
         "v5b": "v5b = v5a + streams"}


def final_session(name):
    d = load(name)
    return d[d["git_commit"] == d.loc[d["timestamp"].idxmax(), "git_commit"]]


def main():
    style()
    v = final_session("versions.csv")
    v = v[v["batch_size"] == 10_000_000]

    # --- end-to-end time per version, split into kernel and the rest ---
    fig, axes = panels(sharey=True, height=3.0, width=7.6)
    for ax, w in zip(axes[0], WORKLOADS):
        dw = v[v["workload"] == w]
        total = session_medians(dw, ["version"], "total_ms")["med"]
        kernel = session_medians(dw, ["version"], "kernel_ms")["med"]
        y = np.arange(len(ORDER))
        for yy, name in zip(y, ORDER):
            t = total[name]
            if name in kernel.index and not np.isnan(kernel[name]):
                ax.barh(yy, kernel[name], height=0.6, color=BLUE, edgecolor="white", linewidth=1.5,
                        label="kernel" if yy == 0 else None)
                ax.barh(yy, t - kernel[name], left=kernel[name], height=0.6, color=ORANGE, edgecolor="white",
                        linewidth=1.5, label="cópias e chamadas" if yy == 0 else None)
            else:   # pipelined: phases overlap and are not timed separately
                ax.barh(yy, t, height=0.6, color="#9aa0a6", edgecolor="white", linewidth=1.5,
                        label="kernel e cópias sobrepostos")
            ax.text(t + 1.5, yy, pt(t, 1), va="center", fontsize=8)
        ax.set_yticks(y)
        ax.set_yticklabels([LABEL[n] for n in ORDER])
        ax.invert_yaxis() if w == WORKLOADS[0] else None
        ax.set_xlim(0, total.reindex(ORDER).max() * 1.16)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Tempo de ponta a ponta (ms)")
        ax.set_title(workload_title(w), loc="left")
    handles, labels = [], []
    for ax in axes[0]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h); labels.append(l)
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.6, -0.14))
    save(fig, "versoes_tempo")

    # --- kernel time relative to v1 as the routing table grows ---
    e = final_session("e3v.csv")
    f = load("e3b_facts.csv")
    mem = (f[f["fact"] == "table_bytes"].groupby("num_entries")["value"].first() +
           f[f["fact"] == "filter_bytes"].groupby("num_entries")["value"].first()) / 2**20
    fig, axes = panels(sharey=True, height=3.0)
    for ax, w in zip(axes[0], WORKLOADS):
        m = e[e["workload"] == w].groupby(["num_entries", "version"])["kernel_ms"].median().unstack("version")
        x = mem.reindex(m.index).values
        ax.axhline(1.0, color=BLUE, linewidth=1.6)
        ax.annotate("v1", (x.min(), 1.0), xytext=(-2, 5), textcoords="offset points", fontsize=8)
        for name in ("v2", "v3a", "v3b", "v3c"):
            color, marker, label = VERSION_STYLE[name]
            ax.plot(x, (m[name] / m["v1"]).values, color=color, marker=marker, label=label)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(PT)
        ax.yaxis.set_major_formatter(PT)
        ax.set_ylim(0, 1.25)
        ax.set_xlabel("Memória total: filtros + tabela hash (MiB)")
        ax.set_title(workload_title(w), loc="left")
    axes[0][0].set_ylabel("Tempo do kernel em relação à v1")
    axes[0][0].legend(loc="lower right", ncol=2)
    save(fig, "e3v_tamanho")

    # --- block size on the v3 kernels ---
    b = final_session("e5v.csv")
    sizes = sorted(b["threads_per_block"].unique())
    fig, axes = panels(sharey=True)
    for ax, w in zip(axes[0], WORKLOADS):
        for name in ("v3b", "v3c"):
            color, marker, label = VERSION_STYLE[name]
            s = b[(b["workload"] == w) & (b["version"] == name)].groupby("threads_per_block")["kernel_ms"].median()
            ax.plot(range(len(sizes)), s.reindex(sizes).values, color=color, marker=marker, label=label)
        ax.set_xticks(range(len(sizes)))
        ax.set_xticklabels([str(int(t)) for t in sizes])
        ax.set_xlabel("Threads por bloco")
        ax.set_title(workload_title(w), loc="left")
    axes[0][0].set_ylim(0, b["kernel_ms"].quantile(0.98) * 1.1)
    axes[0][0].set_ylabel("Tempo do kernel (ms)")
    axes[0][0].legend(loc="lower left")
    save(fig, "e5v_bloco")

    # --- compaction: what it changed and what it did not ---
    facts = load("e4_facts.csv")
    facts = facts[facts["git_commit"] == facts.loc[facts["timestamp"].idxmax(), "git_commit"]]
    measures = [("Threads ativas por warp", "lanes"), ("Etapas de warp (milhões)", "visits"),
                ("Tempo do kernel (ms)", "kernel")]
    fig, axes = panels(ncols=3, width=7.6, height=2.6)
    fig.subplots_adjust(wspace=0.32)
    kernel = session_medians(v, ["workload", "version"], "kernel_ms")["med"]
    for ax, (title, what) in zip(axes[0], measures):
        x = np.arange(len(WORKLOADS))
        for k, name in enumerate(("v1", "v3c")):
            color = VERSION_STYLE[name][0]
            vals = []
            for w in WORKLOADS:
                g = facts[(facts["workload"] == w) & (facts["version"] == name)]
                lanes = g[g["fact"] == "active_lanes"]["value"].sum()
                visits = g[g["fact"] == "warp_visits"]["value"].sum()
                vals.append({"lanes": lanes / visits, "visits": visits / 1e6, "kernel": kernel[(w, name)]}[what])
            ax.bar(x + (k - 0.5) * 0.36, vals, width=0.32, color=color, label=name)
            for xx, val in zip(x + (k - 0.5) * 0.36, vals):
                ax.text(xx, val, pt(val, 1), ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels(WORKLOADS)
        ax.grid(axis="x", visible=False)
        ax.set_title(title, loc="left", fontsize=8)
        ax.margins(y=0.15)
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.1))
    save(fig, "v3c_compactacao")


if __name__ == "__main__":
    main()
