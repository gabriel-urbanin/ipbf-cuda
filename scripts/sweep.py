#!/usr/bin/env python3
"""Runs the measurement sweeps of docs/MEASUREMENT.md and records them in results/.

    python3 scripts/sweep.py e5            # threads per block (v1)
    python3 scripts/sweep.py e1            # batch size (v1, serial, trie)
    python3 scripts/sweep.py e3            # bits per item (v1, serial, counters)
    python3 scripts/sweep.py e3b           # table size, one prefix in K (v1, serial, counters)
    python3 scripts/sweep.py e4            # counters and divergence at the defaults
    python3 scripts/sweep.py versions      # every GPU version back to back, and the 16-byte-slot layout
    python3 scripts/sweep.py e3v           # every GPU version at every table size
    python3 scripts/sweep.py e5v           # block size on the v3 kernels
    python3 scripts/sweep.py e6p           # pipeline tuning for v5b (chunk size x streams)
    python3 scripts/sweep.py e10           # table-only ablation: serial, serial-table, trie, v1, v1-table
    python3 scripts/sweep.py e10s          # the same two GPU kernels at every table size
    python3 scripts/sweep.py e10x          # the ablation again with 16-byte table slots
    python3 scripts/sweep.py all --dry-run # list every point and whether it is done

The sweep is resumable: every finished point is logged in
results/sweep_manifest.jsonl together with the commit it was built from, and
points already logged for the current commit are skipped. It can be stopped and
relaunched at any time; --budget stops it cleanly before starting a new point.

Timings are only meaningful on an idle machine: run nothing else meanwhile.
Uses only the standard library.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
MANIFEST = os.path.join(RESULTS, "sweep_manifest.jsonl")
RELEASE = os.path.join("bin", "ip_lookup")
STATS = os.path.join("bin", "ip_lookup_stats")
SLOT16 = os.path.join("bin", "ip_lookup_slot16")
PREFIXES = os.path.join("data", "processed", "prefixes.txt")
QUERIES = {
    "synthetic": os.path.join("data", "processed", "queries.bin"),
    "random": os.path.join("data", "processed", "queries_random.bin"),
}

THREADS_PER_BLOCK = [64, 128, 256, 512, 1024]
BATCHES = [10_000, 30_000, 100_000, 300_000, 1_000_000, 3_000_000, 10_000_000]
BITS_PER_ITEM = [0.0625, 0.125, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64]
PREFIX_SAMPLES = [1, 4, 16, 64, 256, 1024]
GPU_VERSIONS = ["v1", "v2", "v3a", "v3a-shared", "v3b", "v3c", "v5a", "v5b"]   # v4 is v3b at 256 threads   # measured back to back by the `versions` sweep
SERIAL_BATCH_IN_SIZE_SWEEPS = 1_000_000   # serial runs of E3/E3b use fewer queries (time budget)


def point(experiment, workload, version, name, binary, extra, timed=True, facts=False):
    """One program run. `key` identifies it in the manifest."""
    exp = experiment.upper()
    args = [binary, PREFIXES, QUERIES[workload], "--workload", workload, "--experiment", exp] + extra
    if timed:
        args += ["--csv", os.path.join("results", f"{experiment}.csv")]
    if facts:
        args += ["--facts-csv", os.path.join("results", f"{experiment}_facts.csv")]
    return {"key": f"{experiment}/{workload}/{name}/{version}", "args": args, "timed": timed}


def points_e5(workloads):
    return [point("e5", w, "v1", f"tpb={t}", RELEASE, ["--gpu", "--threads-per-block", str(t)], facts=True)
            for w in workloads for t in THREADS_PER_BLOCK]


def points_e1(workloads):
    out = []
    for w in workloads:
        for b in BATCHES:   # the three versions of one batch size run back to back
            lim = ["--limit", str(b)]
            out.append(point("e1", w, "v1", f"batch={b}", RELEASE, lim + ["--gpu"]))
            out.append(point("e1", w, "v5a", f"batch={b}", RELEASE, lim + ["--gpu", "v5a"]))
            out.append(point("e1", w, "serial", f"batch={b}", RELEASE, lim))
            out.append(point("e1", w, "trie", f"batch={b}", RELEASE, lim + ["--time-truth"]))
    return out


def size_sweep(experiment, workloads, names_and_flags):
    out = []
    for w in workloads:
        for name, flags in names_and_flags:
            out.append(point(experiment, w, "v1", name, RELEASE, flags + ["--gpu"], facts=True))
            out.append(point(experiment, w, "serial", name, RELEASE,
                             flags + ["--limit", str(SERIAL_BATCH_IN_SIZE_SWEEPS)]))
            out.append(point(experiment, w, "counters", name, STATS, flags + ["--gpu"], timed=False, facts=True))
    return out


def points_e3(workloads):
    return size_sweep("e3", workloads, [(f"c={c}", ["--bits-per-item", str(c)]) for c in BITS_PER_ITEM])


def points_e3b(workloads):
    return size_sweep("e3b", workloads, [(f"sample={k}", ["--prefix-sample", str(k)]) for k in PREFIX_SAMPLES])


VERSION_ROUNDS = 3   # the whole set is repeated, interleaved, to measure the run-to-run spread


def points_versions(workloads):
    """Every GPU version at the full batch, then the 16-byte-slot layout (GPU and CPU).

    Kernel time differs by a few percent between program runs of the same
    version, more than the spread inside one run. Small effects can only be
    judged against that, so the set is measured VERSION_ROUNDS times in
    interleaved order (rounds are told apart by their timestamp in the CSV).
    """
    out = []
    for k in range(1, VERSION_ROUNDS + 1):
        name = "default" if k == 1 else f"round={k}"
        for w in workloads:
            for v in GPU_VERSIONS:
                out.append(point("versions", w, v, name, RELEASE, ["--gpu", v], facts=(k == 1)))
            out.append(point("versions", w, "v2+s16", name, SLOT16, ["--gpu", "v2"], facts=(k == 1)))
            # Final combination, with its 12-byte twin measured right next to it.
            out.append(point("versions", w, "v5a", f"pair{k}", RELEASE, ["--gpu", "v5a"]))
            out.append(point("versions", w, "v5a+s16", f"pair{k}", SLOT16, ["--gpu", "v5a"], facts=(k == 1)))
            if k == 1:
                # CPU references of the same session: full batch for the speedups,
                # and the two slot layouts on a smaller batch.
                out.append(point("versions", w, "serial", "full", RELEASE, []))
                out.append(point("versions", w, "trie", "full", RELEASE, ["--time-truth"]))
                lim = ["--limit", str(SERIAL_BATCH_IN_SIZE_SWEEPS)]
                out.append(point("versions", w, "serial", name, RELEASE, lim))
                out.append(point("versions", w, "serial+s16", name, SLOT16, lim))
    return out


def points_e6p(workloads):
    """Pipeline tuning for v5b: chunk size x number of streams."""
    out = []
    for w in workloads:
        out.append(point("e6p", w, "v5a", "reference", RELEASE, ["--gpu", "v5a"]))
        for c in (250_000, 1_000_000, 2_500_000, 5_000_000):
            for s in (1, 2, 4):
                out.append(point("e6p", w, "v5b", f"chunk={c}/streams={s}", RELEASE,
                                 ["--gpu", "v5b", "--chunk", str(c), "--streams", str(s)]))
    return out


def points_e3v(workloads):
    """Every kernel version at every table size: where the optimizations pay off and where they stop."""
    out = []
    for w in workloads:
        for k in PREFIX_SAMPLES:
            for v in ["v1", "v2", "v3a", "v3b", "v3c"]:
                out.append(point("e3v", w, v, f"sample={k}", RELEASE, ["--prefix-sample", str(k), "--gpu", v]))
    return out


def points_e5v(workloads):
    """Block size again, on the v3 kernels (v3b one thread per query, v3c with compaction)."""
    return [point("e5v", w, v, f"tpb={t}", RELEASE, ["--gpu", v, "--threads-per-block", str(t)], facts=True)
            for w in workloads for v in ["v3b", "v3c"] for t in THREADS_PER_BLOCK]


E10_GPU_ROUNDS = 3
E10_CPU_ROUNDS = 2


def points_e10(workloads):
    """E10, table-only ablation: do the filters pay for themselves?

    Serial ipBF, serial table-only, trie, GPU v1 and GPU table-only at the full
    batch, in interleaved rounds of one session (the CPU rows take minutes
    each, so they get two rounds and the GPU rows three), then the counters of
    v1 and of the table-only lookup. The 16-byte-slot build is measured the same
    way on the GPU, with its serial rows on a smaller batch.
    """
    out = []
    for k in range(1, E10_GPU_ROUNDS + 1):
        name = f"round={k}"
        for w in workloads:
            if k <= E10_CPU_ROUNDS:
                out.append(point("e10", w, "serial", name, RELEASE, []))
                out.append(point("e10", w, "serial-table", name, RELEASE, ["--table-only"]))
                out.append(point("e10", w, "trie", name, RELEASE, ["--time-truth"]))
            out.append(point("e10", w, "v1", name, RELEASE, ["--gpu", "v1"], facts=(k == 1)))
            out.append(point("e10", w, "v1-table", name, RELEASE, ["--gpu", "v1-table"], facts=(k == 1)))
    for w in workloads:
        for v in ("v1", "v1-table"):
            out.append(point("e10", w, f"counters-{v}", "default", STATS, ["--gpu", v], timed=False, facts=True))
    return out


def points_e10s(workloads):
    """E10 size sweep: v1 against the table-only kernel as the routing table shrinks."""
    out = []
    for w in workloads:
        for k in PREFIX_SAMPLES:
            for v in ("v1", "v1-table"):
                out.append(point("e10s", w, v, f"sample={k}", RELEASE, ["--prefix-sample", str(k), "--gpu", v], facts=True))
    return out


def points_e10x(workloads):
    """E10 with 16-byte table slots (optional): same comparison on the slot16 build."""
    out = []
    lim = ["--limit", str(SERIAL_BATCH_IN_SIZE_SWEEPS)]
    for k in range(1, E10_GPU_ROUNDS + 1):
        name = f"s16/round={k}"
        for w in workloads:
            out.append(point("e10", w, "v1+s16", name, SLOT16, ["--gpu", "v1"]))
            out.append(point("e10", w, "v1-table+s16", name, SLOT16, ["--gpu", "v1-table"]))
            if k == 1:
                out.append(point("e10", w, "serial+s16", name, SLOT16, lim))
                out.append(point("e10", w, "serial-table+s16", name, SLOT16, lim + ["--table-only"]))
    return out


def points_e4(workloads):
    # v1 and, for the effect of compaction on divergence, v3c.
    return [point("e4", w, "counters" if v == "v1" else f"counters-{v}", "default", STATS, ["--gpu", v], timed=False, facts=True)
            for w in workloads for v in ("v1", "v3c")]


SWEEPS = {"e4": points_e4, "e5": points_e5, "e1": points_e1, "e3": points_e3, "e3b": points_e3b,
          "versions": points_versions, "e3v": points_e3v, "e5v": points_e5v, "e6p": points_e6p,
          "e10": points_e10, "e10s": points_e10s, "e10x": points_e10x}


def sh(cmd):
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)


def current_commit():
    # Same rule as git_commit_tag() in src/bench.cuh: the tag follows the code
    # (src/ and the Makefile), not commits that only touch docs or results.
    code = [":(top)src", ":(top)Makefile"]
    commit = sh(["git", "log", "-1", "--format=%h", "--abbrev=7", "--"] + code).stdout.strip()
    dirty = sh(["git", "status", "--porcelain", "--untracked-files=all", "--"] + code).stdout
    return commit, bool(dirty.strip())


def done_keys(commit):
    keys = set()
    if os.path.exists(MANIFEST):
        with open(MANIFEST) as f:
            for line in f:
                rec = json.loads(line)
                if rec["commit"] == commit:
                    keys.add(rec["key"])
    return keys


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sweep", choices=list(SWEEPS) + ["all"])
    ap.add_argument("--workload", choices=list(QUERIES), action="append", help="default: both")
    ap.add_argument("--dry-run", action="store_true", help="list the points and their status, run nothing")
    ap.add_argument("--budget", type=float, default=0, help="stop before starting a point once this many seconds have passed")
    ap.add_argument("--allow-dirty", action="store_true", help="run with uncommitted code (rows get a -dirty tag)")
    a = ap.parse_args()

    workloads = a.workload or list(QUERIES)
    campaign = ["e4", "e5", "e1", "e3", "e3b"]   # `all` is the v1 campaign; `versions` is run on its own
    names = campaign if a.sweep == "all" else [a.sweep]
    todo = [p for n in names for p in SWEEPS[n](workloads)]

    commit, dirty = current_commit()
    tag = commit + ("-dirty" if dirty else "")
    finished = done_keys(tag)

    if a.dry_run:
        for p in todo:
            print(("done    " if p["key"] in finished else "pending ") + p["key"])
        print(f"{sum(p['key'] in finished for p in todo)} of {len(todo)} points done for commit {tag}")
        return 0

    if dirty and not a.allow_dirty:
        sys.exit("src/ or the Makefile has uncommitted changes: commit first, so the rows get a clean commit tag "
                 "(or pass --allow-dirty for a throwaway run).")
    for target in sorted({p["args"][0] for p in todo} | {RELEASE, STATS}):
        if subprocess.run(["make", "-q", target], cwd=ROOT).returncode != 0:
            sys.exit(f"{target} is missing or out of date: run `make` and `make stats` first.")
    os.makedirs(RESULTS, exist_ok=True)

    start = time.time()
    ran = 0
    for p in todo:
        if p["key"] in finished:
            continue
        if a.budget and time.time() - start > a.budget:
            print(f"budget of {a.budget:.0f} s reached; relaunch to continue")
            break
        t0 = time.time()
        r = sh(p["args"])
        out = r.stdout + r.stderr
        if r.returncode != 0 or "identical" not in out:
            print(out[-3000:])
            sys.exit(f"FAILED: {p['key']} (exit code {r.returncode}); nothing was logged for this point")
        summary = ""
        for pattern in (r"H2D .*", r"(Serial ipBF|Ground-truth trie): median [0-9.]+ ms \(IQR [0-9.]+",
                        r"Lane attribution check.*: \w+"):
            m = re.search(pattern, out)
            if m:
                summary = m.group(0).strip()
                break
        entries = re.search(r"-> (\d+) unique entries", out)
        with open(MANIFEST, "a") as f:
            f.write(json.dumps({"key": p["key"], "commit": tag, "seconds": round(time.time() - t0, 1),
                                "num_entries": int(entries.group(1)) if entries else None,
                                "time": time.strftime("%Y-%m-%dT%H:%M:%S")}) + "\n")
        ran += 1
        print(f"[{time.time() - start:6.0f} s] {p['key']:<42} {summary}", flush=True)

    left = sum(p["key"] not in done_keys(tag) for p in todo)
    print(f"{ran} point(s) run now, {left} left of {len(todo)} for commit {tag}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
