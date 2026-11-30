# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Final project for APCP (Parallel Computer Architecture and Programming, UFMG): IPv4 IP lookup with ipBF (3D Bloom Filter), comparing a serial CPU implementation against a CUDA implementation on a GTX 1050 Ti.
Full specification, constraints and methodology: @docs/PROPOSAL.md
Algorithm (ipBF paper, errata and decisions): @docs/ipBF.md. Avoid using the PDF in `docs/ref/` as a source: text extraction loses notation (B1 vs. B1′) and the paper's equations contain errors. Open it only when the information is not in `docs/ipBF.md`, and double-check any notation taken from it.

## Project state and decisions

- **v0 and v1 are done, and v1 has been measured** (sweeps E1, E3, E3b, E4, E5; figures in `results/plots/`). v0 is the serial CPU ipBF; v1 is the naive CUDA kernel in `src/gpu.cuh` (everything in global memory, one thread per query, 256 threads per block, pageable host buffers, default stream), selected with `--gpu`. Both match the ground truth on 100% of 10M queries for both workloads on the 2026-11-01 RIB. The ground-truth trie can be timed with `--time-truth`; on the CPU it is faster than the serial ipBF, so GPU results are compared with both. What the measurements say about priorities for v2 to v5 is in the last subsection of `latex/resultados.tex` and section 13 of the study guide: read it before planning an optimization. The roadmap is v0 to v5 in section 6 of the proposal. Update this bullet as versions land.
- Decisions D1 to D10 in section 4 of `docs/ipBF.md` are all closed by the project author: implement them as written and do not reopen them. Under D1 the ticked option, (b), is the chosen one, and the unticked (a) and (c) are the rejected alternatives. If a new design gap comes up that those decisions do not cover, ask instead of choosing silently, then record the answer in that section.
- Concrete values that the decisions leave free (bits per item `c`, the primes x, y, z, the table load factor) are experiment parameters. Keep them configurable so the sweeps in `docs/MEASUREMENT.md` can vary them.

## Commands

- `make` → builds `bin/ip_lookup` (release, `-O3 -lineinfo`)
- `make check` → environment test (GPU, CC 6.1, bandwidth)
- `make debug` → builds `bin/ip_lookup_dbg` (`-O0 -g -G`)
- `make memcheck ARGS="<prefixes> <queries> --gpu --limit 200000 --reps 1 --warmup 0"` → runs the debug build under `compute-sanitizer` (without `--gpu` no kernel runs; keep the batch small, it is slow)
- `make stats` → builds `bin/ip_lookup_stats` with `-DIPBF_STATS` (software counters inside the lookup; never timed)
- `make selftest` → `./bin/ip_lookup --selftest`: hash vectors, prime chooser and hand-written tables compared three ways (ipBF, trie, brute force). Needs no data files, takes a second.
- `./bin/ip_lookup data/processed/prefixes.txt data/processed/queries.bin --workload synthetic` → build, validate against the ground truth (exit code 1 on any mismatch), then time 30 repetitions. Options are listed in README section 4; for a quick check add `--limit 1000000 --reps 3`.
- `./bin/ip_lookup_stats <prefixes> <queries> --gpu` → counters on CPU and GPU, cross-checked, plus the divergence table (active threads per warp at each stage)
- `python3 scripts/sweep.py all --dry-run` / `python3 scripts/sweep.py <e1|e3|e3b|e4|e5|all>` → the measurement sweeps (resumable; the full grid takes about 40 minutes of an idle machine; `--budget 300` keeps one invocation under the 10-minute tool limit)
- `make plots` → figures from `results/*.csv` into `results/plots/` (not versioned); `make ptxas` → registers and shared memory per kernel
- `METRICS=trace scripts/win_profile.sh <tag> <args>` → nvprof GPU time summary on native Windows → `results/nvprof_<tag>.csv`
- There is no linter. Correctness is checked with `make selftest`, by the validation every run does against the ground truth (see Conventions), and with `make memcheck` for kernels. When changing lookup or build code, also run both workloads with `--unique-ids`: nested prefixes often share an origin ASN, which can hide a match with the wrong prefix.

Data pipeline, in order (`data/processed/` starts empty):

```bash
scripts/download_routeviews.sh 2026.11 20261101 0000                 # -> data/routeviews/rib.20261101.0000.bz2
scripts/extract_prefixes.sh data/routeviews/rib.20261101.0000.bz2    # -> data/processed/prefixes.txt (needs bgpdump)
source .venv/bin/activate
python scripts/pcap_to_queries.py --synthetic 10000000 --prefixes data/processed/prefixes.txt -o data/processed/queries.bin
python scripts/pcap_to_queries.py --random 10000000 -o data/processed/queries_random.bin
# with CAIDA access: python scripts/pcap_to_queries.py data/caida/*.pcap.gz -o data/processed/queries.bin
```

## Code structure

- **Single translation unit.** The Makefile compiles only `src/main.cu` (and `src/check_gpu.cu` for `make check`). Everything else is header-only `inline` code in `src/*.cuh`, and the build rule depends on `src/*.cuh`. Add new modules as `.cuh` headers, or extend the Makefile if a second `.cu` is needed.
- **Serial and CUDA must share the same code** for the hash, the filter indexing and the table probe (same function, parameters and memory layout, per section 5 of `docs/ipBF.md`). That code is `src/murmur3.cuh` and `src/ipbf.cuh`, all `__host__ __device__` (macro `IPBF_HD`) and reading only through the plain-data `IpbfView`. A kernel should call `ipbf_lookup` with a view whose pointers are device pointers, not reimplement it.
- **Modules:** `ipbf_build.cuh` (host: expansion, sizing, filter and table build, owns the memory in `IpbfIndex`), `lpm_ref.cuh` (host: ground-truth trie and brute force; it must not include any ipBF header), `selftest.cuh`, `bench.cuh` (timing statistics and the CSV writer).
- **Counters:** the `IPBF_STATS` build adds a `LookupStats*` argument to `ipbf_lookup` and `table_find` through the `IPBF_STATS_PARAM` / `IPBF_STATS_ARG` macros. Code that calls them must compile in both builds. Counters are incremented with `IPBF_COUNT(field)`, which is atomic in device code: the stats kernel (`lookup_kernel_stats`) makes all threads of a block count into one `LookupStats` in shared memory. A new counter must be a `uint64_t` field of `LookupStats` (the struct is zeroed and flushed as an array of words) placed before `active_lanes` if it also exists on the CPU, because the CPU/GPU cross-check compares the struct up to that field.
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
- Serial timings on this laptop vary by 10–20% within a run and more between sessions, even when idle (the repetitions alternate between two speed levels, probably power or thermal management). Measure the serial baseline in the same session as the GPU version it is compared with, and do not build or run anything else while a timing run is in progress.
- 4 GiB VRAM and about 5 GB of RAM in WSL: size batches and data structures accordingly.
- Python: use `.venv/bin/python`. The venv was reinstalled on 2026-11-29 after matplotlib and pandas turned out to be installed as empty files; if an import misbehaves again, `pip install --force-reinstall --no-cache-dir -r requirements.txt` inside the venv fixes it.

## Conventions

- C++17/CUDA code. Comments, identifiers and messages in English.
- Exception: the final report lives in `latex/` and is written in Brazilian Portuguese, one `.tex` file per section (section 7 of the proposal).
- The report is `latex/main.tex` plus one file per section (`introducao`, `ambiente`, `dados`, `metodologia`, `experimentos`, `resultados`). It records every decision with its reason and every measured result, and is meant to be trimmed only at the end. When a version or experiment lands, update the matching sections in the same change and replace the `\pendente{...}` markers it resolves. Numbers in the report must come from `results/*.csv` or from program output, never from memory. No TeX toolchain is installed in WSL, so the files cannot be compiled here. `latex/` is in `.gitignore`: the report exists only on disk, so never delete or overwrite a `.tex` file wholesale; edit in place.
- Second exception: `docs/LEARNING_GUIDE.md`, the author's study guide, is also in Brazilian Portuguese. Keep it in sync when the algorithm, the decisions or the file layout change.
- Every new kernel version must be validated against the CPU reference (100% identical results) before being measured.
- Experiment results go to `results/*.csv` (one row per run). Plots are generated by scripts in `scripts/plots/` from the CSVs. The result tag (`git_commit` column) is the last commit that touched `src/` or the `Makefile`, so commit code before measuring; doc-only commits do not change it. Plot scripts: load the `dataviz` skill first, labels in Portuguese, one y-scale per panel, look at every PNG after rendering.
- Shared headers in `src/*.cuh`; data tools in `scripts/`.

## Files not to read in full

`data/` holds large files (RIB of about 80 MB, about 1M prefixes, binary queries). Inspect only with `head`, `wc -l` or `ls -lh`. `.venv/` and `bin/` are generated.
