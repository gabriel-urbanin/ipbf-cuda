#!/usr/bin/env bash
# =============================================================================
#  Collect hardware metrics with nvprof on NATIVE WINDOWS, driven from WSL.
#
#  nvprof cannot read GPU counters under WSL, but WSL can launch Windows
#  programs (interop). This script:
#    1. copies src/ and the input files to a Windows folder (WIN_DIR),
#    2. builds a Windows .exe with nvcc + MSVC (CUDA 12.9 for Windows),
#    3. runs nvprof --metrics ... --csv on it,
#    4. copies the CSV back to results/.
#
#  Usage (from the project root, inside WSL):
#    scripts/win_profile.sh <tag> [program args...]
#  e.g.
#    scripts/win_profile.sh v1_naive data/processed/prefixes.txt data/processed/queries.bin
#
#  Environment overrides:
#    WIN_DIR   Windows work folder seen from WSL (default /mnt/c/apcp-prof)
#    METRICS   comma-separated nvprof metrics (default: list below), or
#              "trace" for a GPU time summary only (no hardware counters; works on
#              driver 582.78, where counter collection fails on Pascal)
#    KERNELS   kernel name filter for nvprof (default: all kernels)
#    SRC       entry .cu file (default src/main.cu)
#
#  One-time Windows requirements (see README, "Profiling"):
#    - CUDA Toolkit 12.9 for Windows (WITHOUT the display driver component)
#    - Visual Studio 2022 Build Tools with "Desktop development with C++"
#    - NVIDIA Control Panel -> Manage GPU Performance Counters -> "Allow access to all users"
# =============================================================================
set -euo pipefail

TAG=${1:?usage: scripts/win_profile.sh <tag> [program args...]}
shift
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WIN_DIR=${WIN_DIR:-/mnt/c/apcp-prof}
SRC=${SRC:-src/main.cu}
METRICS=${METRICS:-achieved_occupancy,sm_efficiency,warp_execution_efficiency,branch_efficiency,gld_efficiency,gld_transactions_per_request,dram_read_throughput,l2_tex_read_hit_rate,tex_cache_hit_rate,stall_memory_dependency,ipc}
KERNELS=${KERNELS:-}

die() { printf "\033[1;31m[ERROR]\033[0m %s\n" "$*"; exit 1; }
info() { printf "\033[1;34m[..]\033[0m %s\n" "$*"; }

command -v cmd.exe >/dev/null || [ -x /mnt/c/Windows/System32/cmd.exe ] || die "Windows interop not available (cmd.exe not found)."
CMD=$(command -v cmd.exe || echo /mnt/c/Windows/System32/cmd.exe)

# --- 1. stage sources and inputs in the Windows folder -----------------------
info "Staging sources in $WIN_DIR ..."
mkdir -p "$WIN_DIR/src" "$WIN_DIR/data" "$WIN_DIR/bin" "$WIN_DIR/results"
cp "$ROOT"/src/*.cu "$ROOT"/src/*.cuh "$WIN_DIR/src/"

# Program arguments that are existing files are copied and rewritten to Windows paths.
WIN_ARGS=()
for a in "$@"; do
    if [ -f "$ROOT/$a" ] || [ -f "$a" ]; then
        f=$([ -f "$ROOT/$a" ] && echo "$ROOT/$a" || echo "$a")
        base=$(basename "$f")
        # copy only if missing or changed (inputs can be large)
        if ! cmp -s "$f" "$WIN_DIR/data/$base" 2>/dev/null; then cp "$f" "$WIN_DIR/data/$base"; fi
        WIN_ARGS+=("data\\$base")
    else
        WIN_ARGS+=("$a")
    fi
done

NAME=$([ "$SRC" = src/main.cu ] && echo ip_lookup || basename "${SRC%.cu}")
EXE="bin\\${NAME}.exe"
OUT_CSV="results\\nvprof_${TAG}.csv"
KFILTER=""
[ -n "$KERNELS" ] && KFILTER="--kernels $KERNELS"

# --- 2. write a batch file that builds and profiles on Windows ----------------
cat > "$WIN_DIR/run_profile.bat" <<EOF
@echo off
setlocal
cd /d "%~dp0"

rem -- locate Visual Studio (vcvars64.bat) via vswhere
set "VSWHERE=%ProgramFiles(x86)%\\Microsoft Visual Studio\\Installer\\vswhere.exe"
if not exist "%VSWHERE%" ( echo [ERROR] vswhere.exe not found: install Visual Studio 2022 Build Tools & exit /b 1 )
for /f "usebackq delims=" %%i in (\`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath\`) do set "VSDIR=%%i"
if not defined VSDIR ( echo [ERROR] MSVC x64 tools not found: add "Desktop development with C++" & exit /b 1 )
call "%VSDIR%\\VC\\Auxiliary\\Build\\vcvars64.bat" >nul || exit /b 1

rem -- CUDA 12.9 for Windows (+ CUPTI, required by nvprof)
if not defined CUDA_PATH_V12_9 ( echo [ERROR] CUDA 12.9 for Windows not installed ^(CUDA_PATH_V12_9 unset^) & exit /b 1 )
set "PATH=%CUDA_PATH_V12_9%\\bin;%CUDA_PATH_V12_9%\\extras\\CUPTI\\lib64;%PATH%"

echo [..] Building $EXE (sm_61)...
nvcc -O3 -std=c++17 -gencode arch=compute_61,code=sm_61 -lineinfo -Wno-deprecated-gpu-targets ^
     -Xcompiler "/O2 /EHsc" -D_CRT_SECURE_NO_WARNINGS $(echo "$SRC" | tr '/' '\\') -o $EXE || exit /b 1

echo [..] nvprof mode: $METRICS
$( [ "$METRICS" = trace ] && echo "nvprof --csv --log-file $OUT_CSV --print-gpu-summary $EXE ${WIN_ARGS[*]}" || echo "nvprof --csv --log-file $OUT_CSV $KFILTER --metrics $METRICS $EXE ${WIN_ARGS[*]}" )
exit /b %ERRORLEVEL%
EOF
sed -i 's/$/\r/' "$WIN_DIR/run_profile.bat"   # CRLF line endings for cmd.exe

# --- 3. run it through Windows interop ----------------------------------------
info "Running build + nvprof on Windows (GPU counters need the Control Panel setting)..."
SRC_CSV="$WIN_DIR/results/nvprof_${TAG}.csv"
rm -f "$SRC_CSV"
status=0
( cd "$WIN_DIR" && "$CMD" /d /c run_profile.bat ) || status=$?
if [ "$status" -ne 0 ]; then
    if [ -s "$SRC_CSV" ]; then
        echo "----- nvprof log ($SRC_CSV) -----"; tr -d '\r' < "$SRC_CSV" | tail -40; echo "---------------------------------"
    fi
    die "Windows build/profile failed with exit code $status (see messages above)."
fi

# --- 4. bring the CSV back ----------------------------------------------------
mkdir -p "$ROOT/results"
[ -s "$SRC_CSV" ] || die "nvprof produced no CSV ($SRC_CSV)."
cp "$SRC_CSV" "$ROOT/results/"
if grep -q "No events/metrics were profiled\|Internal profiling error\|ERR_NVGPUCTRPERM\|cannot be found on device" "$ROOT/results/nvprof_${TAG}.csv"; then
    die "nvprof ran but collected no metrics. See README, Profiling -> Troubleshooting (counter permission or driver branch)."
fi
info "Metrics saved to results/nvprof_${TAG}.csv"
