# APCP project: IP Lookup via 3D Bloom Filter (CUDA)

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
- checks that the GPU is visible in WSL (`nvidia-smi`) and that the driver is in the right range (576–589, i.e. the R580 branch);
- installs compilers (including GCC 14, required by CUDA 12.9), CMake, gdb, `bgpdump` (reads RouteViews RIBs) and `libpcap` (reads traces);
- installs **`cuda-toolkit-12-9`** from NVIDIA's WSL repository and pins it with `apt-mark hold`;
- patches the CUDA headers when glibc is 2.41 or newer (`scripts/patch_cuda_glibc.sh`);
- configures `PATH` and `LD_LIBRARY_PATH`;
- creates a Python venv (`numpy`, `pandas`, `matplotlib`, `dpkt`, `mmh3`);
- builds and runs `src/check_gpu.cu`. The output should show `Compute capability : 6.1` and `CUDA environment OK.`

It is safe to re-run the script at any time (for example after an interrupted install).

## 3. Data

### RouteViews (filter contents)
```bash
scripts/download_routeviews.sh 2026.11 20261101 0000     # ~100 MB .bz2
scripts/extract_prefixes.sh data/routeviews/rib.20261101.0000.bz2
# -> data/processed/prefixes.txt  ("a.b.c.d/len ASN"), ~1 million IPv4 prefixes
```
The script also prints the distribution by prefix length, useful for sizing the filters.

### CAIDA (lookup traffic)
Anonymized traces require **registration and acceptance of the usage policy** at <https://www.caida.org/catalog/datasets/request_user_info_forms/passive_dataset_request/> (approval usually takes 2–3 business days). Download only one or two short trace files into `data/caida/` and run:
```bash
source .venv/bin/activate
python scripts/pcap_to_queries.py data/caida/*.pcap.gz -o data/processed/queries.bin
```
Until access is granted, generate a synthetic workload from the prefixes themselves:
```bash
python scripts/pcap_to_queries.py --synthetic 10000000 --prefixes data/processed/prefixes.txt -o data/processed/queries.bin
```

## 4. Build and run

```bash
make            # bin/ip_lookup  (-arch sm_61, -O3, -lineinfo)
./bin/ip_lookup data/processed/prefixes.txt data/processed/queries.bin
make memcheck ARGS="data/processed/prefixes.txt data/processed/queries.bin"   # compute-sanitizer
make check      # re-runs the environment test
```

The skeleton in `src/main.cu` already loads the data, allocates GPU memory and times the kernel with `cudaEvent` (Mlookups/s). The ipBF filters and the kernel are still to be implemented.

## 5. Profiling

The original proposal mentioned Nsight Compute, which **does not support the GTX 1050 Ti** in any current version. Options, from simplest to most complete:

| Option | Runs on | Provides |
|---|---|---|
| **A. Custom instrumentation** | WSL | Kernel time (`cudaEvent`), throughput (Mlookups/s), effective bandwidth compared with the 112 GB/s peak, theoretical occupancy via `cudaOccupancyMaxActiveBlocksPerMultiprocessor`. Already works with this setup. |
| **B. `nvprof` on native Windows** | Windows | Hardware metrics (`achieved_occupancy`, `gld_efficiency`, `dram_read_throughput`, `l2_tex_read_hit_rate`, `branch_efficiency`...). Requires CUDA 12.9 for Windows and Visual Studio 2022 Build Tools (C++). In the NVIDIA Control Panel → *Desktop → Enable Developer Settings* → *Manage GPU Performance Counters* → "Allow access to all users". The same `.cu` builds on Windows with `nvcc -arch=sm_61`. |
| **C. Another GPU (Volta or newer)** | University cluster, Colab, etc. | Full Nsight Compute, as in the original proposal. |

The plan adopted in `docs/PROPOSAL.md` is A for every experiment plus B for hardware metrics.

## Layout

```
CLAUDE.md                instructions for Claude Code (imports docs/PROPOSAL.md and docs/ipBF.md)
docs/PROPOSAL.md         project specification and profiling methodology
docs/ipBF.md             base algorithm (ipBF paper), errata and implementation decisions
docs/ref/                original paper PDF (not versioned)
setup_wsl_cuda.sh        full WSL setup
Makefile                 sm_61 build (release, debug, memcheck)
src/check_gpu.cu         environment test (properties + bandwidth)
src/main.cu              IP lookup skeleton
src/io.cuh               prefix and query loaders
src/cuda_utils.cuh       CUDA_CHECK and GpuTimer
scripts/                 RouteViews -> prefixes; CAIDA pcap -> queries;
                         patch_cuda_glibc.sh (patches CUDA headers for glibc 2.41+)
data/  results/          raw/processed data and experiment results
```
