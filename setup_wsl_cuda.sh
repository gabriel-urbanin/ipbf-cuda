#!/usr/bin/env bash
# =============================================================================
#  CUDA environment setup on WSL2 for the "IP Lookup via 3D Bloom Filter" project
#  Target: GTX 1050 Ti (Pascal, CC 6.1) -> CUDA Toolkit 12.9 (last one with sm_61)
#
#  Usage (inside WSL, from the project folder):
#       chmod +x setup_wsl_cuda.sh && ./setup_wsl_cuda.sh
#  Safe to re-run: steps that are already done are skipped.
# =============================================================================
set -euo pipefail

CUDA_VER="12-9"          # do NOT use 13.x: CUDA 13 dropped Pascal support
CUDA_DIR="/usr/local/cuda-12.9"
KEYRING_URL="https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.1-1_all.deb"

ok()   { printf "\033[1;32m[OK]\033[0m %s\n" "$*"; }
info() { printf "\033[1;34m[..]\033[0m %s\n" "$*"; }
warn() { printf "\033[1;33m[!!]\033[0m %s\n" "$*"; }
die()  { printf "\033[1;31m[ERROR]\033[0m %s\n" "$*"; exit 1; }

# -----------------------------------------------------------------------------
# 0. Sanity check: are we on WSL2 and is the GPU visible?
# -----------------------------------------------------------------------------
info "Checking WSL2 and GPU..."
grep -qi microsoft /proc/version || warn "This does not look like WSL. Continuing anyway."

if ! command -v nvidia-smi >/dev/null 2>&1 && [ -x /usr/lib/wsl/lib/nvidia-smi ]; then
    export PATH="/usr/lib/wsl/lib:$PATH"
fi
command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi not found. Install the NVIDIA driver on WINDOWS (R580 branch) and restart WSL (wsl --shutdown)."

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || die "nvidia-smi failed: the GPU is not being passed through to WSL."
DRV_MAJOR=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
if [ "$DRV_MAJOR" -ge 590 ]; then
    die "Driver $DRV_MAJOR.x detected. The 590+ branch does NOT support Pascal. Install an R580-branch driver (e.g. 582.xx) on Windows."
fi
if [ "$DRV_MAJOR" -lt 576 ]; then
    die "Driver $DRV_MAJOR.x is too old for CUDA 12.9 (minimum 576). Install an R580-branch driver (e.g. 582.xx) on Windows, run 'wsl --shutdown' in PowerShell and try again."
fi
ok "GPU visible in WSL (driver ${DRV_MAJOR}.x)."

# Never install a Linux driver inside WSL
if dpkg -l 2>/dev/null | grep -qE '^ii\s+nvidia-driver-'; then
    warn "An nvidia-driver-* package is installed in WSL. This breaks GPU passthrough; remove it with: sudo apt purge 'nvidia-driver-*'"
fi

# -----------------------------------------------------------------------------
# 1. Base development packages
# -----------------------------------------------------------------------------
info "Installing base packages (compilers, build tools, utilities)..."
sudo apt-get update
sudo apt-get install -y \
    build-essential gcc-14 g++-14 cmake ninja-build pkg-config git wget curl ca-certificates \
    gdb valgrind time htop unzip bzip2 xz-utils \
    libpcap-dev tcpdump \
    bgpdump \
    python3 python3-pip python3-venv
ok "Base packages installed."

# -----------------------------------------------------------------------------
# 2. CUDA Toolkit 12.9 (official NVIDIA WSL-Ubuntu repository)
# -----------------------------------------------------------------------------
if [ -x "$CUDA_DIR/bin/nvcc" ]; then
    ok "CUDA already installed at $CUDA_DIR."
else
    info "Adding the CUDA repository for WSL..."
    tmp=$(mktemp -d)
    wget -q -O "$tmp/cuda-keyring.deb" "$KEYRING_URL"
    sudo dpkg -i "$tmp/cuda-keyring.deb"
    rm -rf "$tmp"
    sudo apt-get update

    info "Installing cuda-toolkit-${CUDA_VER} (toolkit only, NO driver)..."
    # Important: install the versioned package. "cuda" or "cuda-toolkit" would pull 13.x.
    sudo apt-get install -y "cuda-toolkit-${CUDA_VER}"
    ok "CUDA Toolkit installed."
fi

# glibc >= 2.41 (Ubuntu 25.04+) conflicts with the CUDA 12.x math headers
GLIBC_MINOR=$(ldd --version | head -1 | grep -oE '[0-9]+\.[0-9]+$' | cut -d. -f2)
if [ "${GLIBC_MINOR:-0}" -ge 41 ]; then
    info "glibc 2.${GLIBC_MINOR} detected: patching CUDA headers (sinpi/cospi/rsqrt)..."
    CUDA_HOME=$CUDA_DIR bash "$(dirname "${BASH_SOURCE[0]}")/scripts/patch_cuda_glibc.sh"
fi

# Prevent a future 'apt upgrade' from installing CUDA 13 by mistake
sudo apt-mark hold "cuda-toolkit-${CUDA_VER}" >/dev/null 2>&1 || true

# -----------------------------------------------------------------------------
# 3. Environment variables
# -----------------------------------------------------------------------------
MARK="# >>> CUDA 12.9 (APCP project) >>>"
if ! grep -qE '^# >>> CUDA 12\.9 \(' ~/.bashrc; then
    info "Configuring PATH/LD_LIBRARY_PATH in ~/.bashrc..."
    cat >> ~/.bashrc <<EOF

$MARK
export CUDA_HOME=$CUDA_DIR
export PATH=\$CUDA_HOME/bin:/usr/lib/wsl/lib:\$PATH
export LD_LIBRARY_PATH=\$CUDA_HOME/lib64:/usr/lib/wsl/lib:\${LD_LIBRARY_PATH:-}
# <<< CUDA 12.9 (APCP project) <<<
EOF
fi
export CUDA_HOME=$CUDA_DIR
export PATH=$CUDA_HOME/bin:/usr/lib/wsl/lib:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}
nvcc --version | tail -2

# -----------------------------------------------------------------------------
# 4. Python environment (data preprocessing and plots)
# -----------------------------------------------------------------------------
info "Creating Python environment in .venv ..."
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python3 -m venv "$SCRIPT_DIR/.venv"
"$SCRIPT_DIR/.venv/bin/pip" install --upgrade pip -q
"$SCRIPT_DIR/.venv/bin/pip" install -q -r "$SCRIPT_DIR/requirements.txt"
ok "Python ready (activate with: source .venv/bin/activate)."

# -----------------------------------------------------------------------------
# 5. Smoke test: build and run a kernel for sm_61
# -----------------------------------------------------------------------------
info "Building and running the environment check (src/check_gpu.cu)..."
cd "$SCRIPT_DIR"
make check
ok "Environment ready. Open a new terminal (or run 'source ~/.bashrc') to load the PATH."
