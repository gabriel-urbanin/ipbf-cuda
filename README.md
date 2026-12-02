# ipBF-CUDA: IP Lookup via 3D Bloom Filter in the GPU

Environment: i7-8750H · 8 GB RAM · **GTX 1050 Ti (Pascal, CC 6.1)** · Windows + WSL2.

This README covers **installation and usage**. The project specification and the measurement methodology are in [`docs/PROPOSAL.md`](docs/PROPOSAL.md); the algorithm is in [`docs/ipBF.md`](docs/ipBF.md).

> ⚠️ **Three GTX 1050 Ti constraints shape the whole setup**
> 1. **Windows driver: use the R580 branch (581.xx / 582.xx).** From the 590 branch onwards NVIDIA dropped GTX 10 support. Do not upgrade to 590+.
> 2. **CUDA Toolkit: use 12.9.** CUDA 13.0 removed compilation for Maxwell/Pascal/Volta.
> 3. **Nsight Compute does not run on the 1050 Ti.** Pascal support was removed in version 2020.1, and under WSL the profilers only work on Volta and newer. See *Profiling* below.

---

## 1. On Windows (once)

1. **NVIDIA driver from the R580 branch.** At <https://www.nvidia.com/Download/index.aspx> pick *GeForce 10 Series (Notebooks) → GeForce GTX 1050 Ti*, and get the latest **R580-branch** release (582.78 at the time of writing). Install with *Custom → Perform a clean installation*.
   - Do **not** install any NVIDIA driver inside WSL. The Windows driver is already exposed to Linux.
   - Stop Windows Update from replacing the driver: *Settings → System → About → Advanced system settings → Hardware → Device Installation Settings → "No"*.
2. **Optimus laptops (Intel + NVIDIA):** in the NVIDIA Control Panel → *Manage 3D settings*, set the *preferred graphics processor* to "High-performance NVIDIA processor", and keep the charger plugged in during benchmarks.
3. **WSL memory (recommended with 8 GB of RAM).** Create `C:\Users\<you>\.wslconfig`:
   ```ini
   [wsl2]
   memory=5GB
   swap=4GB
   processors=12
   ```
   Then run `wsl --shutdown` in PowerShell and reopen WSL.
4. Update the WSL kernel: `wsl --update` in PowerShell.

## 2. In WSL

Keep this folder in the **Linux filesystem** (e.g. `~/apcp-bloom`). Building under `/mnt/c/...` is much slower.

```bash
cd ~/apcp-bloom
chmod +x setup_wsl_cuda.sh scripts/*.sh
./setup_wsl_cuda.sh
source ~/.bashrc
```

The script:
- checks that the GPU is visible in WSL (`nvidia-smi`) and that the driver is in the right range (576–589, i.e. the R575/R580 branches);
- installs compilers (including GCC 14, required by CUDA 12.9), gdb and `bgpdump` (reads RouteViews RIBs);
- installs **`cuda-toolkit-12-9`** from NVIDIA's WSL repository and pins it with `apt-mark hold`;
- patches the CUDA headers when glibc is 2.41 or newer (`scripts/patch_cuda_glibc.sh`);
- configures `PATH` and `LD_LIBRARY_PATH`;
- creates a Python venv from `requirements.txt` (`numpy`, `pandas`, `matplotlib`, `dpkt`, `tqdm`);
- builds and runs `src/check_gpu.cu`. The output should show `Compute capability : 6.1` and `CUDA environment OK.`

It is safe to re-run the script at any time (for example after an interrupted install).

## 3. Data

### RouteViews (filter contents)
```bash
scripts/download_routeviews.sh 2026.11 20261101 0000     # ~80 MB .bz2
scripts/extract_prefixes.sh data/routeviews/rib.20261101.0000.bz2
# -> data/processed/prefixes.txt  ("a.b.c.d/len ASN"), ~1 million IPv4 prefixes
```
The script also prints the distribution by prefix length, useful for sizing the filters.

### Queries (lookup traffic)
The proposal planned to use anonymized CAIDA traces, but access was never granted, so the project's definitive workloads are generated. (`scripts/pcap_to_queries.py` can still convert `.pcap.gz` files into the query format; that path was not used.)

A synthetic workload drawn from the prefixes themselves:
```bash
python scripts/pcap_to_queries.py --synthetic 10000000 --prefixes data/processed/prefixes.txt -o data/processed/queries.bin
```
Synthetic queries always have a route. To exercise the "no route" path, also generate uniform random IPs (seed 42):
```bash
python scripts/pcap_to_queries.py --random 10000000 -o data/processed/queries_random.bin
```

## 4. Build and run

```bash
make            # bin/ip_lookup  (-arch sm_61, -O3, -lineinfo)
make selftest   # built-in correctness tests, needs no data files
./bin/ip_lookup data/processed/prefixes.txt data/processed/queries.bin --workload synthetic
./bin/ip_lookup data/processed/prefixes.txt data/processed/queries_random.bin --workload random
./bin/ip_lookup data/processed/prefixes.txt data/processed/queries.bin --workload synthetic --gpu   # v1 kernel
make memcheck ARGS="data/processed/prefixes.txt data/processed/queries.bin --gpu --limit 200000 --reps 1 --warmup 0"   # compute-sanitizer
make check      # environment test, sequential bandwidth and random-read ceiling
make stats      # instrumented build with software counters (docs/MEASUREMENT.md); never time it
./bin/ip_lookup_stats data/processed/prefixes.txt data/processed/queries.bin --workload synthetic
```

**Current state: all versions (v0 to v5) implemented and measured.** `bin/ip_lookup` expands the prefixes, builds the eight filters and the hash table on the CPU, and checks the serial result against an exact LPM ground truth. It then times one version with 3 warm-ups and 30 repetitions (median and IQR): the serial ipBF by default, a CUDA kernel with `--gpu <version>`, or the ground-truth trie with `--time-truth`. A GPU result is validated against the ground truth before it is timed, and the program exits with an error on any mismatch. New to the algorithm or to CUDA? Read [`docs/LEARNING_GUIDE.md`](docs/LEARNING_GUIDE.md) (in Portuguese).

| `--gpu` version | What it adds | Measured effect at the real table size |
|---|---|---|
| `v1` | naive kernel, everything in global memory | 51 to 55× the serial version end to end |
| `v2` | read-only loads (`__ldg`) | none |
| `v3a`, `v3a-shared` | parameters, F4 and R4 in constant (or shared) memory | none (25% faster with a small table) |
| `v3b` | remainders by multiplication | none (up to 2× faster with a small table) |
| `v3c` | compaction of surviving queries in each block | 1 to 5% slower |
| `v4` | v3b at the chosen block size | block size makes no difference |
| `v5a` | pinned host buffers | 17% less end-to-end time: 61 to 65× the serial version |
| `v5b` | chunks pipelined over streams | nothing over v5a |
| `v1-table` | not an ipBF version: v1 without the filter tests (ablation, experiment E10) | kernel 1.95× faster than v1 on synthetic, equal on random; 3 to 4× slower with small tables |

The kernel is bound by random memory reads, which is why only the copy optimization shows at full size; see `docs/MEASUREMENT.md` section 8.

| Option | Meaning | Default |
|---|---|---|
| `--bits-per-item C` | filter bits per distinct key (may be fractional) | 16 |
| `--load-factor F` | hash-table load factor, 0 < F < 1 | 0.5 |
| `--seed S`, `--table-seed S` | hash seeds of the filters and of the table | 42, 1042 |
| `--dims Fn=x,y,z` | explicit dimensions for one filter (F1..F4, R1..R4), repeatable | prime rule |
| `--limit N` | use only the first N queries (batch size) | all |
| `--reps N`, `--warmup N` | timed repetitions and untimed warm-up runs | 30, 3 |
| `--workload NAME`, `--experiment ID` | labels written to the CSV | `unspecified`, `adhoc` |
| `--csv PATH` | append one row per timed repetition (schema in `docs/MEASUREMENT.md`) | off |
| `--check-truth N` | check the ground truth by brute force on N queries | off |
| `--unique-ids` | use the prefix index as next hop, so "identical" means "same prefix matched" | off |
| `--gpu [VERSION]` | time a CUDA kernel instead of the serial ipBF: H2D, kernel, D2H and total. The CSV version column gets the version label | off (`v1` when no version is given) |
| `--threads-per-block N` | threads per block for `--gpu` | 256 |
| `--chunk N`, `--streams N` | chunk size and stream count of the pipelined version `v5b` | 2500000, 2 |
| `--prefix-sample K` | keep one prefix in K (smaller routing table, for the size sweeps) | 1 |
| `--facts-csv PATH` | append counters, per-filter sizes and occupancy in long format | off |
| `--table-only` | time the serial lookup without the filters, an ablation baseline (CSV version `serial-table`); its GPU counterpart is `--gpu v1-table` | off |
| `--time-truth` | time the ground-truth trie instead of the serial ipBF (CSV version `trie`) | off |
| `--selftest` | run the built-in tests and exit | |

With `make stats`, `--gpu` also runs the instrumented kernel: it checks that the GPU counters equal the CPU's and prints the average number of active threads per warp at every stage (divergence).

Sweeps and figures:

```bash
python3 scripts/sweep.py all --dry-run   # list the grid and what is already done
python3 scripts/sweep.py all             # run it (resumable; about 40 minutes; keep the machine idle)
python3 scripts/sweep.py versions        # every GPU version in interleaved rounds (also e3v, e5v, e6p)
make slot16                              # bin/ip_lookup_slot16: 16-byte table slots, labels get +s16
make plots                               # results/plots/*.pdf and .png from the CSVs (Python only, no GPU)
make ptxas                               # registers and shared memory per kernel
```

Commit before recording results: the CSV's `git_commit` column follows `src/` and the `Makefile`, and gets a `-dirty` suffix when either has uncommitted changes.

## 5. Profiling

Nsight Compute **does not support the GTX 1050 Ti** in any current version, and under WSL no NVIDIA profiler can read Pascal hardware counters. The plan (see `docs/PROPOSAL.md`, section 5):

- **Level 1, every experiment (WSL):** `cudaEvent` timing, throughput, effective bandwidth, occupancy API, FP rate. Works out of the box.
- **Level 2, native Windows:** `nvprof`, launched **from WSL** by `scripts/win_profile.sh`. On driver 582.78 only tracing works (`METRICS=trace`); hardware metrics fail. Status and the counter-free substitutes are in [`docs/MEASUREMENT.md`](docs/MEASUREMENT.md).

### 5.1 One-time Windows setup for `nvprof`

1. **Visual Studio 2022 Build Tools.** Install from <https://visualstudio.microsoft.com/downloads/> (*Tools for Visual Studio → Build Tools for Visual Studio 2022*) and select the **"Desktop development with C++"** workload. CUDA 12.9 supports VS 2019 and 2022, not VS 2026.
2. **CUDA Toolkit 12.9 for Windows.** From the [CUDA Toolkit archive](https://developer.nvidia.com/cuda-toolkit-archive), open **CUDA Toolkit 12.9.x** and pick *Windows → x86_64 → 10/11 → exe (network)*. In the installer choose **Custom** and **untick "Driver components" / "Display Driver"**, otherwise it replaces your 582.78 driver with an older one. Keep *CUDA → Development, Runtime, Tools* (this includes `nvprof` and CUPTI).
3. **Allow GPU counter access for non-admin users.** NVIDIA Control Panel → *Desktop* menu → enable **Enable Developer Settings** → *Developer → Manage GPU Performance Counters* → **"Allow access to the GPU performance counters to all users"**. This matters because programs launched from WSL do not run as administrator.
4. **Test from WSL:**
   ```bash
   cmd.exe /c ver                                            # WSL -> Windows interop works
   METRICS=trace SRC=src/check_gpu.cu scripts/win_profile.sh smoke   # builds the SAXPY check and traces it
   head results/nvprof_smoke.csv
   ```

### 5.2 Usage

```bash
scripts/win_profile.sh <tag> [program args...]
# e.g.
KERNELS=lookup_kernel scripts/win_profile.sh v1_naive data/processed/prefixes.txt data/processed/queries.bin
# -> results/nvprof_v1_naive.csv
```

Use `METRICS=trace` for a GPU time summary only (no counters). This is the mode that works on driver 582.78.

The script copies `src/` and any file arguments to `C:\apcp-prof`, builds a Windows `.exe` with `nvcc` + MSVC for `sm_61`, runs `nvprof --csv --metrics ...` and copies the CSV back to `results/`. Override `METRICS`, `KERNELS`, `SRC` or `WIN_DIR` through environment variables. nvprof replays each kernel once per metric group, so use a **smaller query batch** (e.g. 10^6) for profiling runs. Timing numbers always come from the Level 1 runs, never from profiled runs.

Do not run WSL benchmarks while a profiling run is active: both use the same GPU.

### 5.3 Troubleshooting

| Symptom | Fix |
|---|---|
| `cupti64_*.dll` not found | The script already adds `extras\CUPTI\lib64` to the PATH; check that CUDA 12.9 for Windows was installed with its Tools components. |
| `ERR_NVGPUCTRPERM` / permission errors | Step 5.1.3 (counter access for all users), then reboot. |
| `Internal profiling error 4212:27`, `CUDA profiling error`, `Event "..." cannot be found on device 0` or "No events/metrics were profiled" (while plain `nvprof app.exe` tracing works) | Known `nvprof` + R580-driver issue reported on Pascal. NVIDIA suggested using an **R575** driver. Install the latest **576.xx** driver for the GTX 1050 Ti (notebook), keeping the R580 driver installer around to switch back. 576.xx still runs CUDA 12.9, and `setup_wsl_cuda.sh` accepts it. |
| `vswhere.exe` / MSVC not found | Step 5.1.1 (Build Tools with the C++ workload). |

If nvprof cannot be made to work, the report can still rely on the Level 1 metrics, and this limitation should be stated.

## 6. Continuing on a machine without the GPU

The measurements are finished and everything needed to analyse them is in the repository. On a machine without an NVIDIA GPU (for example a Mac) nothing under `src/` can be built or run, and `data/` is not versioned. What works:

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
make plots                        # regenerate results/plots/ from the CSVs
cd latex && latexmk -pdf main.tex # needs a TeX distribution (MacTeX); or use Overleaf
```

- Timings: `results/*.csv`, one row per repetition, with the code version in `git_commit`.
- Counters, filter sizes, occupancy: `results/*_facts.csv` (schema in `docs/MEASUREMENT.md`).
- Full program output of the final runs, self-test, `make check`, `make ptxas` and the environment: `results/logs/`.
- Explanations: `docs/LEARNING_GUIDE.md` (Portuguese). Report: `latex/`.

For Overleaf, upload `latex/` and `results/plots/` keeping the two folders side by side, because the report includes figures from `../results/plots/`.

## Layout

```
CLAUDE.md                instructions for Claude Code (imports docs/PROPOSAL.md and docs/ipBF.md)
docs/PROPOSAL.md         project specification and profiling methodology
docs/ipBF.md             base algorithm (ipBF paper), errata and implementation decisions
docs/MEASUREMENT.md      tool status, experiments E1–E9, software counters, CSV schema
docs/LEARNING_GUIDE.md   study guide: the algorithm explained from scratch (Brazilian Portuguese)
docs/ref/                original paper PDF (not versioned)
setup_wsl_cuda.sh        full WSL setup
requirements.txt         Python packages for the data and plotting scripts
Makefile                 sm_61 build (release, selftest, debug, memcheck, stats)
src/check_gpu.cu         environment test (properties, SAXPY bandwidth, random-read benchmark)
src/main.cu              command line, validation and timing of the serial, GPU and trie versions
src/gpu.cuh              kernels of every GPU version, device copy of the index, timing, pipeline
src/murmur3.cuh          MurmurHash3_x86_32 (host + device)
src/ipbf.cuh             filter keys, 3D indexing, table probe, 4-round lookup (host + device)
src/ipbf_build.cuh       prefix expansion, filter sizing, filter and table build (host)
src/lpm_ref.cuh          ground truth: binary trie and brute force (host)
src/selftest.cuh         built-in tests (--selftest)
src/bench.cuh            repetition timing, median/IQR, CSV writer
src/io.cuh               prefix and query loaders
src/cuda_utils.cuh       CUDA_CHECK and GpuTimer
scripts/                 RouteViews -> prefixes; CAIDA pcap -> queries; win_profile.sh (nvprof on Windows);
                         patch_cuda_glibc.sh (patches CUDA headers for glibc 2.41+)
scripts/sweep.py         resumable runner for the measurement sweeps
scripts/plots/           plotting scripts (CSV -> results/plots/)
data/                    raw and processed data (not versioned)
results/                 experiment CSVs, figures (plots/) and saved program output (logs/)
latex/                   final report (Brazilian Portuguese, one .tex per section)
```
