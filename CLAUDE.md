# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Final project for APCP (Parallel Computer Architecture and Programming, UFMG): IPv4 IP lookup with ipBF (3D Bloom Filter), comparing a serial CPU implementation against a CUDA implementation on a GTX 1050 Ti.
Full specification, constraints and methodology: @docs/PROPOSAL.md
Algorithm (ipBF paper, errata and decisions): @docs/ipBF.md. Avoid using the PDF in `docs/ref/` as a source: text extraction loses notation (B1 vs. B1′) and the paper's equations contain errors. Open it only when the information is not in `docs/ipBF.md`, and double-check any notation taken from it.

## Which machine is this?

The measurements were made on the author's Windows + WSL2 notebook with the GTX 1050 Ti. Since 2026-11-30 the author continues on a **MacBook, without an NVIDIA GPU**, to study the results, prepare a presentation and finish the report. The execution phase was reopened once on the measurement machine, on 2026-12-01, for experiment E10 only, at the author's request; further runs there need the same explicit request.

On a machine without the GPU and CUDA 12.9:

- **Nothing under `src/` can be built or run**, and `data/` (RIB, prefixes, queries) is not in the repository. Do not try to install CUDA, change the Makefile to "make it build", or re-create measurements. The execution phase is closed.
- What does work: reading code and results, `make plots` (Python only: create a venv from `requirements.txt` and point the Makefile's `.venv/bin/python` at it), and compiling the report in `latex/` (MacTeX, or upload `latex/` and `results/plots/` to Overleaf).
- **Every number comes from the repository**: `results/*.csv` (timings, one row per repetition), `results/*_facts.csv` (counters, sizes, occupancy), `results/logs/*.txt` (full program output of the final runs, self-test, `make check`, `make ptxas`, environment) and `results/check_gpu.txt`. If a number is not there, it was not measured: say so instead of estimating.
- The "Environment rules" and "Commands" sections below describe the measurement machine. Keep them as a record of how the results were produced.

How the author likes to work (stated in the first sessions): new to ipBF and CUDA, wants concepts explained from scratch with an analogy and a small worked example before the technical version; study material in Brazilian Portuguese (`docs/LEARNING_GUIDE.md`), chat in English. For a presentation, the guide's sections 13 and 14 and the report's `conclusao.tex` are the storyline.

## Project state and decisions

- **Every version of the roadmap (v0 to v5) is implemented, validated and measured.** v0 is the serial CPU ipBF. The GPU versions are selected with `--gpu <label>`: `v1` (naive), `v2` (`__ldg`), `v3a` / `v3a-shared` (parameters, F4 and R4 in constant or shared memory), `v3b` (division-free remainders), `v3c` (block-level compaction), `v4` (= v3b at 256 threads), `v5a` (pinned buffers), `v5b` (multi-stream pipeline). All match the ground truth on 100% of 10M queries for both workloads on the 2026-11-01 RIB and produce counters identical to the serial version. **Main finding:** at the real table size the kernel is bound by random memory reads (v1 is at 82 to 93% of the card's ceiling of about 0.9 G random reads/s), so v2, v3a, v3b and v4 change nothing, v3c is slower, and only v5a helps (17% less end-to-end time; 61 to 65× the serial version). Smaller filters (E3) and 16-byte slots are the only things that speed the kernel up. **Table-only ablation (E10, 2026-12-01, decision D11):** a lookup without the filter tests, labels `serial-table` (`--table-only`) and `v1-table` (`--gpu v1-table`), not an ipBF version. At the real table size it does fewer out-of-cache reads per query than v1 (3.0 against 5.5 on synthetic, 4.7 against 5.5 on random) and its kernel is 1.95× faster on synthetic and equal on random (1.7%); on the CPU it is 2.2 to 4× faster than the serial ipBF; with small tables v1 is 3 to 4× faster. Details in `docs/MEASUREMENT.md` section 9. CAIDA traces were never obtained, so `synthetic` and `random` are the definitive workloads. What remains is the report (compile, trim) and the presentation. The roadmap is in section 6 of the proposal; `docs/MEASUREMENT.md` section 8 has the lessons, including two interpretations that later measurements refuted.
- Decisions D1 to D11 in section 4 of `docs/ipBF.md` are all closed by the project author: implement them as written and do not reopen them. Under D1 the ticked option, (b), is the chosen one, and the unticked (a) and (c) are the rejected alternatives. If a new design gap comes up that those decisions do not cover, ask instead of choosing silently, then record the answer in that section.
- Concrete values that the decisions leave free (bits per item `c`, the primes x, y, z, the table load factor) are experiment parameters. Keep them configurable so the sweeps in `docs/MEASUREMENT.md` can vary them.

## Commands

- `make` → builds `bin/ip_lookup` (release, `-O3 -lineinfo`)
- `make check` → environment test (GPU, CC 6.1, SAXPY bandwidth, random-read ceiling). The random-read number, not the SAXPY one, is the ceiling for the lookup kernels.
- `make slot16` → `bin/ip_lookup_slot16`, same program with 16-byte table slots (labels get `+s16`)
- `make debug` → builds `bin/ip_lookup_dbg` (`-O0 -g -G`)
- `make memcheck ARGS="<prefixes> <queries> --gpu --limit 200000 --reps 1 --warmup 0"` → runs the debug build under `compute-sanitizer` (without `--gpu` no kernel runs; keep the batch small, it is slow)
- `make stats` → builds `bin/ip_lookup_stats` with `-DIPBF_STATS` (software counters inside the lookup; never timed)
- `make selftest` → `./bin/ip_lookup --selftest`: hash vectors, prime chooser and hand-written tables compared three ways (ipBF, trie, brute force). Needs no data files, takes a second.
- `./bin/ip_lookup data/processed/prefixes.txt data/processed/queries.bin --workload synthetic` → build, validate against the ground truth (exit code 1 on any mismatch), then time 30 repetitions. Options are listed in README section 4; for a quick check add `--limit 1000000 --reps 3`.
- `./bin/ip_lookup_stats <prefixes> <queries> --gpu` → counters on CPU and GPU, cross-checked, plus the divergence table (active threads per warp at each stage)
- `./bin/ip_lookup <prefixes> <queries> --table-only` (serial) and `--gpu v1-table` (GPU) → the table-only baseline of E10
- `python3 scripts/sweep.py all --dry-run` / `python3 scripts/sweep.py <e1|e3|e3b|e4|e5|all|versions|e3v|e5v|e6p|e10|e10s|e10x>` → the measurement sweeps (resumable; the full grid takes about 40 minutes of an idle machine; `--budget 300` keeps one invocation under the 10-minute tool limit)
- `make plots` → figures from `results/*.csv` into `results/plots/` (versioned; needs only Python, no GPU); `make ptxas` → registers and shared memory per kernel
- `METRICS=trace scripts/win_profile.sh <tag> <args>` → nvprof GPU time summary on native Windows → `results/nvprof_<tag>.csv`
- There is no linter. Correctness is checked with `make selftest`, by the validation every run does against the ground truth (see Conventions), and with `make memcheck` for kernels. When changing lookup or build code, also run both workloads with `--unique-ids`: nested prefixes often share an origin ASN, which can hide a match with the wrong prefix.

Data pipeline, in order (`data/processed/` starts empty):

```bash
scripts/download_routeviews.sh 2026.11 20261101 0000                 # -> data/routeviews/rib.20261101.0000.bz2
scripts/extract_prefixes.sh data/routeviews/rib.20261101.0000.bz2    # -> data/processed/prefixes.txt (needs bgpdump)
source .venv/bin/activate
python scripts/pcap_to_queries.py --synthetic 10000000 --prefixes data/processed/prefixes.txt -o data/processed/queries.bin
python scripts/pcap_to_queries.py --random 10000000 -o data/processed/queries_random.bin
```

## Code structure

- **Single translation unit.** The Makefile compiles only `src/main.cu` (and `src/check_gpu.cu` for `make check`). Everything else is header-only `inline` code in `src/*.cuh`, and the build rule depends on `src/*.cuh`. Add new modules as `.cuh` headers, or extend the Makefile if a second `.cu` is needed.
- **Versions are feature flags.** The lookup functions in `src/ipbf.cuh` are templates on `FEAT` (`IPBF_LDG`, `IPBF_SMALL`, `IPBF_FASTMOD`); the serial path and v1 use `IPBF_BASE`. `src/gpu.cuh` has one kernel template (`lookup_kernel<FEAT, PLACE>`), the compaction kernel (`lookup_kernel_compact`), the version table (`gpu_versions`) and the dispatch switch. A new version is a new flag or placement plus one row in the table and one `case`; it must keep testing all eight filters in order (D9) and its counters must equal the CPU's.
- **Serial and CUDA must share the same code** for the hash, the filter indexing and the table probe (same function, parameters and memory layout, per section 5 of `docs/ipBF.md`). That code is `src/murmur3.cuh` and `src/ipbf.cuh`, all `__host__ __device__` (macro `IPBF_HD`) and reading only through the plain-data `IpbfView`. A kernel should call `ipbf_lookup` with a view whose pointers are device pointers, not reimplement it.
- **Modules:** `ipbf_build.cuh` (host: expansion, sizing, filter and table build, owns the memory in `IpbfIndex`), `lpm_ref.cuh` (host: ground-truth trie and brute force; it must not include any ipBF header), `selftest.cuh`, `bench.cuh` (timing statistics and the CSV writer).
- **Counters:** the `IPBF_STATS` build adds a `LookupStats*` argument to `ipbf_lookup` and `table_find` through the `IPBF_STATS_PARAM` / `IPBF_STATS_ARG` macros. Code that calls them must compile in both builds. Counters are incremented with `IPBF_COUNT(field)`, which is atomic in device code: the stats kernel (`lookup_kernel_stats`) makes all threads of a block count into one `LookupStats` in shared memory. Do not add counting code inside the kernel's table-search loop: it changed the compiler's layout of the loop and with it the divergence being measured (see `table_sectors`, which is CPU-only for that reason). A new counter must be a `uint64_t` field of `LookupStats` (the struct is zeroed and flushed as an array of words) placed before `active_lanes` if it also exists on the CPU, because the CPU/GPU cross-check compares the struct up to that field.
- **LPM is done by prefix expansion (decision D1(b)), which shapes every component:**
  - Build: each `/L` prefix is expanded to the next length in {8, 16, 24, 32}. An entry is `(address with the remaining octets zeroed, length)`, and that pair is both the filter key and the hash table key.
  - When two prefixes expand to the same entry, the one with the longest original length must keep the next hop. Otherwise the result will not match the ground truth.
  - Lookup: up to four rounds per query (/32, then /24, /16, /8). Each round runs the two ipBF chains and, on a filter hit, confirms in the hash table. The first confirmed hit is the answer.
  - The ground-truth LPM must be built from the original, unexpanded prefixes so that it also validates the expansion step.
  - The expansion multiplies the entry count. Print and record that count, and size the filters and the table from it, not from the number of lines in `prefixes.txt`.
- **Data contracts** (`src/io.cuh`):
  - `prefixes.txt`: one `a.b.c.d/len origin_ASN` per line, loaded into `Prefix{addr, len, next_hop}`. The origin ASN stands in for the next hop.
  - `queries.bin`: raw little-endian `uint32`, one destination IP per packet.
  - IPs are in host byte order with the first octet in the top byte (`o1 << 24 | ... | o4`). Octet extraction for the forward and reverse filter keys must follow this.
  - Output is one `uint32_t` per query: the next hop, or `NO_ROUTE` (`0xFFFFFFFF`) for "no route" (decision D6).
- **Workloads:** `--synthetic` queries are drawn inside existing prefixes and `--random` queries are uniform 32-bit IPs, both with a fixed seed (42). Synthetic never exercises the "no route" path; on random, 26.85% of the queries have no route (measured on the 2026-11-01 RIB).
- **Timing** goes through `GpuTimer` (`src/cuda_utils.cuh`), which takes an optional stream. Wrap CUDA calls in `CUDA_CHECK`.

## Environment rules (non-negotiable)

- Pascal GPU, **sm_61**: all code is built with `-gencode arch=compute_61,code=sm_61`. Do not use CC ≥ 7.0 features (tensor cores, `__reduce_*_sync`, cp.async, etc.).
- **CUDA 12.9 only.** Never install CUDA 13, the unversioned `cuda`/`cuda-toolkit` packages, or any NVIDIA driver inside WSL.
- Host compiler: `g++-14` (the Makefile detects it). Do not use `-allow-unsupported-compiler`.
- If `nvcc` fails with "exception specification is incompatible" in `math_functions.h`, the CUDA headers lost their glibc 2.41+ patch (for example after a reinstall). The fix is `scripts/patch_cuda_glibc.sh`, which uses `sudo`: ask the user to run it.
- Profiling: **no hardware counters are available.** Nsight Compute never works here, nothing profiles inside WSL, and `nvprof` metrics fail on driver 582.78 (only `nvprof` tracing works). Do not try to fix this. **Before writing any benchmark, instrumentation or plot, read `docs/MEASUREMENT.md`**: it defines the experiments E1–E9, the `-DIPBF_STATS` software counters, the analytic bytes model and the CSV schema.
- Timings come only from the release build (`make`) with `GpuTimer`/`std::chrono`, using the median of 30 runs. Never time `make stats` builds or profiled runs.
- The GPU also changes speed between sessions (v1 kernel: 84 ms in one, 76 ms in another, same day). Compare versions only within one session, in interleaved rounds (`scripts/sweep.py versions` does this), and call an effect real only if it exceeds the spread between rounds.
- Serial timings on this laptop vary by 10–20% within a run and more between sessions, even when idle (the repetitions alternate between two speed levels, probably power or thermal management). Measure the serial baseline in the same session as the GPU version it is compared with, and do not build or run anything else while a timing run is in progress.
- 4 GiB VRAM and about 5 GB of RAM in WSL: size batches and data structures accordingly.
- Python: use `.venv/bin/python`. The venv was reinstalled on 2026-11-29 after matplotlib and pandas turned out to be installed as empty files; if an import misbehaves again, `pip install --force-reinstall --no-cache-dir -r requirements.txt` inside the venv fixes it.

## Conventions

- C++17/CUDA code. Comments, identifiers and messages in English.
- Exception: the final report lives in `latex/` and is written in Brazilian Portuguese, one `.tex` file per section (section 7 of the proposal).
- The report is `latex/main.tex` plus one file per section (`introducao`, `ambiente`, `dados`, `metodologia`, `experimentos`, `resultados`). It records every decision with its reason and every measured result, and is meant to be trimmed only at the end. When a version or experiment lands, update the matching sections in the same change and replace the `\pendente{...}` markers it resolves. Numbers in the report must come from `results/*.csv` or from program output, never from memory. The report and its figures (`results/plots/`) are versioned. Figures are included from `../results/plots/*.pdf`, so compile from inside `latex/`. No TeX toolchain is installed in the WSL machine; as of 2026-11-30 the report had only been checked with a lint script, never compiled, so expect to fix LaTeX errors on the first real build.
- Second exception: `docs/LEARNING_GUIDE.md`, the author's study guide, is also in Brazilian Portuguese. Keep it in sync when the algorithm, the decisions or the file layout change.
- Every new kernel version must be validated against the CPU reference (100% identical results) before being measured.
- Experiment results go to `results/*.csv` (one row per run). Plots are generated by scripts in `scripts/plots/` from the CSVs. The result tag (`git_commit` column) is the last commit that touched `src/` or the `Makefile`, so commit code before measuring; doc-only commits do not change it. Plot scripts: load the `dataviz` skill first, labels in Portuguese, one y-scale per panel, look at every PNG after rendering.
- Shared headers in `src/*.cuh`; data tools in `scripts/`.

## Files not to read in full

`data/` holds large files (RIB of about 80 MB, about 1M prefixes, binary queries). Inspect only with `head`, `wc -l` or `ls -lh`. `.venv/` and `bin/` are generated.
