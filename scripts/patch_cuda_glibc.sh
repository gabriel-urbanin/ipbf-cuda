#!/usr/bin/env bash
# Corrige os headers do CUDA 12.x para glibc >= 2.41 (Ubuntu 25.04+ / 26.04).
# O glibc declara sinpi/cospi/rsqrt(+f) com noexcept; o CUDA 12.9 não, e o nvcc
# acusa "exception specification is incompatible". Aqui acrescentamos noexcept
# nas mesmas declarações do CUDA. Cria backup *.orig e pode ser rodado de novo.
set -euo pipefail

CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.9}
DIR="$CUDA_HOME/targets/x86_64-linux/include/crt"

for f in "$DIR/math_functions.h" "$DIR/math_functions.hpp"; do
    [ -f "$f" ] || { echo "não encontrado: $f"; continue; }
    [ -f "$f.orig" ] || sudo cp "$f" "$f.orig"
    sudo sed -i -E \
        -e '/^extern .*__device_builtin__/ s/\b((sinpi|cospi|rsqrt)f?)\(((float|double) x)\);/\1(\3) noexcept (true);/' \
        -e 's/__func__\(((float|double) +(sinpi|cospi|rsqrt)f?)\(((const +)?(float|double) +a)\)\)/__func__(\1(\4) throw())/' \
        "$f"
    echo "corrigido: $f  ($(grep -cE '(sinpi|cospi|rsqrt)f?\(.*\) (noexcept \(true\)|throw\(\))' "$f") declarações)"
done
echo "Backups em *.orig. Para desfazer: sudo cp \"$DIR/math_functions.h.orig\" \"$DIR/math_functions.h\" (idem .hpp)"
