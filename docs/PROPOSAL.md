# Project proposal: IP Lookup via 3D Bloom Filter in CUDA

Final project for **Parallel Computer Architecture and Programming (UFMG)**. Author: Gabriel Urbanin Tavares.
This is the revised version of the original proposal. The profiling methodology was changed because Nsight Compute does not support the available GPU (see section 5).

## 1. Goal

Design, implement and optimize an **IPv4 IP lookup (Longest Prefix Match, LPM) engine** based on the probabilistic **3D Bloom Filter** data structure, in C/C++ with CUDA. The project must:

- populate the filter with a real BGP table (RouteViews);
- process, in batches on the GPU, the destination IPs of real traffic (CAIDA; not obtained, see section 4, so generated workloads were used);
- validate correctness against a CPU reference implementation;
- measure and explain the performance of every optimization.

## 2. Algorithm

### 2.1 Background: LPM with Bloom filters

This is the classic scheme (Dharmapurikar et al., 2003):

1. There is one Bloom filter per prefix length (/0 to /32), each holding the prefixes of that length.
2. For a destination IP, every filter is queried with `ip & mask(L)`. The result is a *match vector* with one bit per length.
3. The exact hash table is probed from the longest flagged length to the shortest, until the real prefix is found. Filter false positives only cost extra probes, never wrong results.
4. The result is the *next hop* of the longest prefix found, or "no route".

### 2.2 3D Bloom Filter: ipBF (base paper)

The implemented algorithm is **ipBF** (Patgiri et al., ISDA 2018): eight 3D Bloom Filters, four over the IP in forward order and four in reverse order, removing one octet per level, plus a hash table with the next hop. The full description, the paper's errata and the **implementation decisions** (mainly how to adapt the algorithm to longest prefix match) are in `docs/ipBF.md`.

The project compares a **serial (CPU) implementation** faithful to the paper with a **CUDA implementation of the same algorithm**.

### 2.3 GPU parallelization (initial plan)

- One thread per queried IP, with batches of millions of queries.
- The filter and the resolution table are built on the CPU and copied once to global memory. Building them on the GPU is optional.
- The kernel reads the filter as read-only data (`const __restrict__` and `__ldg`).

## 3. Environment (fixed constraints)

| Item | Value | Note |
|---|---|---|
| GPU | GTX 1050 Ti notebook, **Pascal, CC 6.1**, 6 SMs, 4 GiB, 1 MiB L2, 48 KiB shared per block | always build with `-gencode arch=compute_61,code=sm_61` |
| CPU / RAM | i7-8750H (6C/12T), 8 GB (WSL limited to about 5 GB) | |
| OS | Windows + WSL2, Ubuntu 26.04 (glibc 2.43) | |
| Driver | **582.78** (R580 branch, the last one supporting Pascal) | do not install 590 or newer |
| CUDA | **12.9** (`/usr/local/cuda-12.9`) | CUDA 13 dropped Pascal; do not upgrade |
| Host compiler | **g++-14** (`nvcc -ccbin g++-14`) | CUDA 12.9 does not accept GCC 15 |
| CUDA headers | patched for glibc 2.41+ (`scripts/patch_cuda_glibc.sh`) | re-apply if CUDA is reinstalled |

Reference measurements (`make check`): theoretical bandwidth of **112 GB/s**. The effective bandwidth measured with SAXPY was **92 GB/s** (82%) and is the practical bandwidth ceiling for the kernels.

## 4. Data

- **Routing table:** a RIB snapshot from RouteViews (`route-views2`). `scripts/extract_prefixes.sh` converts it into `data/processed/prefixes.txt`, one unique IPv4 prefix per line in the format `a.b.c.d/len origin_ASN`. There are about 1 million prefixes. The origin ASN is used as a synthetic next hop.
- **Queries:** `data/processed/queries.bin`, a sequence of little-endian `uint32` holding destination IPs in packet order.
  - **CAIDA traces were not obtained.** Access was requested and never granted, so the definitive workloads are the two generated ones: `synthetic` (`pcap_to_queries.py --synthetic N`, IPs drawn inside the prefixes) and `random` (`--random N`, uniform 32-bit IPs). The pcap conversion path of the script was never used.
  - CAIDA traces are anonymized with CryptoPAn (prefix-preserving, with a key that changes every year). Destination IPs therefore **do not correspond to real RouteViews prefixes**, and the match distribution will differ from a real router's. Experiments must state which workload was used, and results should be compared across both workloads. (Kept for the record: the same caveat would have applied had the traces arrived.)

## 5. Performance methodology (revised: no Nsight Compute)

### 5.1 Why it changed

- **Nsight Compute dropped Pascal (SM 6.x) support in version 2020.1.** No current version runs on the GTX 1050 Ti.
- On **WSL2, NVIDIA's profilers only support Volta or newer**, and `nvprof` event/metric collection does not work under WSL.
- The tool NVIDIA recommends for Pascal is **`nvprof`**, which only collects hardware metrics outside WSL.

### 5.2 Level 1: custom instrumentation (WSL, every experiment)

- **Timing:** `cudaEvent` (`GpuTimer` in `src/cuda_utils.cuh`), measuring H2D, kernel, D2H and end-to-end time separately. The serial version is timed with `std::chrono::steady_clock`.
- **Protocol:** 1 to 3 warm-up runs, then **N = 30** repetitions. Report the **median** and the interquartile range.
- **Derived metrics:**
  - **throughput** in Mlookups/s (kernel and end-to-end);
  - **effective bandwidth** in GB/s (estimated bytes read and written ÷ kernel time), compared to 92 GB/s (measured) and 112 GB/s (theoretical);
  - **theoretical occupancy** via `cudaOccupancyMaxActiveBlocksPerMultiprocessor`, plus registers and shared memory per thread (`-Xptxas -v`);
  - measured **false-positive rate** (filter hits not confirmed by the exact resolution) and average number of probes per lookup;
  - **speedup** of CUDA over the serial ipBF implementation.
- **Sweeps:** batch size (10^4 to 10^7), threads per block (64 to 1024), filter parameters (dimensions x, y, z and bits per item).

### 5.3 Level 2: hardware metrics with `nvprof` (native Windows, launched from WSL)

`scripts/win_profile.sh <tag> [args]` builds the same `.cu` with CUDA 12.9 for Windows + MSVC (`sm_61`), runs `nvprof --csv --metrics ...` through WSL→Windows interop and saves `results/nvprof_<tag>.csv`. One-time setup and troubleshooting are in the README, section 5. Profiling runs use smaller batches (about 10^6 queries) because `nvprof` replays kernels, and their timings are never reported. Planned metrics:

`achieved_occupancy`, `sm_efficiency`, `warp_execution_efficiency`, `branch_efficiency`, `gld_efficiency`, `gld_transactions_per_request`, `dram_read_throughput`, `l2_tex_read_hit_rate`, `tex_cache_hit_rate`, `stall_memory_dependency`, `ipc`.

**Status (tested on 2026-11-28):** `nvprof` **tracing works** on Windows, but **metric/event collection fails** on driver 582.78. `--query-events` lists no events for the GTX 1050 Ti, even as administrator. The R575 (576.xx) fallback has not been tested yet. The analysis is therefore designed **not to depend on hardware counters**: `docs/MEASUREMENT.md` replaces each metric above with a timing experiment or an in-kernel software counter, and `nvprof` metrics (experiment E9) are optional confirmation.

### 5.4 Experiments

The concrete experiments (E1–E9), the software counters, the bytes model and the CSV schema are in `docs/MEASUREMENT.md`.

### 5.5 Correctness

- **Independent exact LPM** (hash per prefix length or a trie) as ground truth: the final GPU result must be **identical** to the serial ipBF result, and both must match the ground truth, for 100% of queries.
- `make memcheck`: `compute-sanitizer` works on Pascal under WSL.

## 6. Optimization plan (every version measured with the protocol in section 5)

1. **v0:** serial ipBF on the CPU (comparison baseline), validated against an independent exact LPM.
2. **v1:** naive kernel, with filters and table in global memory.
3. **v2:** cache-friendly filter layout and `__ldg`/`const __restrict__`.
4. **v3:** small parameters in `__constant__`, small filters (levels 3 and 4) in shared or constant memory, less divergence between the two chains.
5. **v4:** block size and occupancy tuning.
6. **v5:** stream pipeline overlapping H2D, kernel and D2H in batches.

## 7. Expected outputs

- `results/*.csv`: one row per run (version, parameters, batch size, times, throughput, FP rate).
- Plots generated by Python scripts from the CSVs (`matplotlib`). Include relevant plots for parallelization analysis, like scalability, speed-up, etc.
- Final report written in LaTeX, in Brazilian Portuguese. Write it like a student would, with easy-to-read vocabulary and intuitive explanations. Create one `.tex` file per section in the `latex/` directory. Mandatory sections are: Introduction, Environment, Data, Methodology, Experiments, Results.

## 8. Pending items

- CAIDA trace access: **closed, not obtained.** The synthetic and random workloads are definitive.
- R575 (576.xx) driver for `nvprof` metrics (experiment E9): **not done.** The questions it would have answered were answered with software counters and the random-read benchmark.
