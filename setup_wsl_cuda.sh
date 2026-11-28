#!/usr/bin/env bash
# =============================================================================
#  Setup do ambiente CUDA no WSL2 para o TP "IP Lookup via 3D Bloom Filter"
#  Alvo: GTX 1050 Ti (Pascal, CC 6.1) -> CUDA Toolkit 12.9 (último com sm_61)
#
#  Uso (dentro do WSL, na pasta do projeto):
#       chmod +x setup_wsl_cuda.sh && ./setup_wsl_cuda.sh
# =============================================================================
set -euo pipefail

CUDA_VER="12-9"          # NÃO usar 13.x: CUDA 13 removeu suporte a Pascal
CUDA_DIR="/usr/local/cuda-12.9"
KEYRING_URL="https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.1-1_all.deb"

ok()   { printf "\033[1;32m[OK]\033[0m %s\n" "$*"; }
info() { printf "\033[1;34m[..]\033[0m %s\n" "$*"; }
warn() { printf "\033[1;33m[!!]\033[0m %s\n" "$*"; }
die()  { printf "\033[1;31m[ERRO]\033[0m %s\n" "$*"; exit 1; }

# -----------------------------------------------------------------------------
# 0. Sanidade: estamos no WSL2 e a GPU está visível?
# -----------------------------------------------------------------------------
info "Verificando WSL2 e GPU..."
grep -qi microsoft /proc/version || warn "Não parece ser WSL. Continuando mesmo assim."

if ! command -v nvidia-smi >/dev/null 2>&1 && [ -x /usr/lib/wsl/lib/nvidia-smi ]; then
    export PATH="/usr/lib/wsl/lib:$PATH"
fi
command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi não encontrado. Instale o driver NVIDIA no WINDOWS (série R580) e reinicie o WSL (wsl --shutdown)."

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || die "nvidia-smi falhou: a GPU não está passando para o WSL."
DRV_MAJOR=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
if [ "$DRV_MAJOR" -ge 590 ]; then
    die "Driver $DRV_MAJOR.x detectado. A série 590+ NÃO suporta Pascal. Instale um driver da série R580 (ex.: 581.xx) no Windows."
fi
if [ "$DRV_MAJOR" -lt 576 ]; then
    die "Driver $DRV_MAJOR.x é antigo demais para o CUDA 12.9 (mínimo 576). Instale um driver da série R580 (581.xx) no Windows, rode 'wsl --shutdown' no PowerShell e tente de novo."
fi
ok "GPU visível no WSL (driver ${DRV_MAJOR}.x)."

# Nunca instalar driver Linux dentro do WSL
if dpkg -l 2>/dev/null | grep -qE '^ii\s+nvidia-driver-'; then
    warn "Há um pacote nvidia-driver-* instalado no WSL. Isso quebra o passthrough; remova com: sudo apt purge 'nvidia-driver-*'"
fi

# -----------------------------------------------------------------------------
# 1. Pacotes base de desenvolvimento
# -----------------------------------------------------------------------------
info "Instalando pacotes base (compiladores, build, utilitários)..."
sudo apt-get update
sudo apt-get install -y \
    build-essential gcc-14 g++-14 cmake ninja-build pkg-config git wget curl ca-certificates \
    gdb valgrind time htop unzip bzip2 xz-utils \
    libpcap-dev tcpdump \
    bgpdump \
    python3 python3-pip python3-venv
ok "Pacotes base instalados."

# -----------------------------------------------------------------------------
# 2. CUDA Toolkit 12.9 (repositório oficial NVIDIA para WSL-Ubuntu)
# -----------------------------------------------------------------------------
if [ -x "$CUDA_DIR/bin/nvcc" ]; then
    ok "CUDA já instalado em $CUDA_DIR."
else
    info "Adicionando repositório CUDA para WSL..."
    tmp=$(mktemp -d)
    wget -q -O "$tmp/cuda-keyring.deb" "$KEYRING_URL"
    sudo dpkg -i "$tmp/cuda-keyring.deb"
    rm -rf "$tmp"
    sudo apt-get update

    info "Instalando cuda-toolkit-${CUDA_VER} (apenas o toolkit, SEM driver)..."
    # Importante: instalar o pacote versionado. "cuda" ou "cuda-toolkit" puxariam a 13.x.
    sudo apt-get install -y "cuda-toolkit-${CUDA_VER}"
    ok "CUDA Toolkit instalado."
fi

# glibc >= 2.41 (Ubuntu 25.04+) conflita com os headers do CUDA 12.x
GLIBC_MINOR=$(ldd --version | head -1 | grep -oE '[0-9]+\.[0-9]+$' | cut -d. -f2)
if [ "${GLIBC_MINOR:-0}" -ge 41 ]; then
    info "glibc 2.${GLIBC_MINOR} detectada: corrigindo headers do CUDA (sinpi/cospi/rsqrt)..."
    CUDA_HOME=$CUDA_DIR bash "$(dirname "${BASH_SOURCE[0]}")/scripts/patch_cuda_glibc.sh"
fi

# Impede que um 'apt upgrade' futuro instale CUDA 13 por engano
sudo apt-mark hold "cuda-toolkit-${CUDA_VER}" >/dev/null 2>&1 || true

# -----------------------------------------------------------------------------
# 3. Variáveis de ambiente
# -----------------------------------------------------------------------------
MARK="# >>> CUDA 12.9 (TP APCP) >>>"
if ! grep -qF "$MARK" ~/.bashrc; then
    info "Configurando PATH/LD_LIBRARY_PATH no ~/.bashrc..."
    cat >> ~/.bashrc <<EOF

$MARK
export CUDA_HOME=$CUDA_DIR
export PATH=\$CUDA_HOME/bin:/usr/lib/wsl/lib:\$PATH
export LD_LIBRARY_PATH=\$CUDA_HOME/lib64:/usr/lib/wsl/lib:\${LD_LIBRARY_PATH:-}
# <<< CUDA 12.9 (TP APCP) <<<
EOF
fi
export CUDA_HOME=$CUDA_DIR
export PATH=$CUDA_HOME/bin:/usr/lib/wsl/lib:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}
nvcc --version | tail -2

# -----------------------------------------------------------------------------
# 4. Ambiente Python (pré-processamento de dados e gráficos)
# -----------------------------------------------------------------------------
info "Criando ambiente Python em .venv ..."
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python3 -m venv "$SCRIPT_DIR/.venv"
"$SCRIPT_DIR/.venv/bin/pip" install --upgrade pip -q
"$SCRIPT_DIR/.venv/bin/pip" install -q -r "$SCRIPT_DIR/requirements.txt"
ok "Python pronto (ative com: source .venv/bin/activate)."

# -----------------------------------------------------------------------------
# 5. Teste de fumaça: compila e roda um kernel para sm_61
# -----------------------------------------------------------------------------
info "Compilando e executando teste de verificação (src/check_gpu.cu)..."
cd "$SCRIPT_DIR"
make check
ok "Ambiente pronto. Abra um novo terminal (ou 'source ~/.bashrc') para carregar o PATH."
