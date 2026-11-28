#!/usr/bin/env bash
# Patches the CUDA 12.x headers for glibc >= 2.41 (Ubuntu 25.04+ / 26.04).
# glibc declares sinpi/cospi/rsqrt(+f) as noexcept; CUDA 12.9 does not, so nvcc
# fails with "exception specification is incompatible". This adds noexcept to
# the matching CUDA declarations. Creates *.orig backups and is safe to re-run.
set -euo pipefail

CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.9}
DIR="$CUDA_HOME/targets/x86_64-linux/include/crt"

for f in "$DIR/math_functions.h" "$DIR/math_functions.hpp"; do
    [ -f "$f" ] || { echo "not found: $f"; continue; }
    [ -f "$f.orig" ] || sudo cp "$f" "$f.orig"
    sudo sed -i -E \
        -e '/^extern .*__device_builtin__/ s/\b((sinpi|cospi|rsqrt)f?)\(((float|double) x)\);/\1(\3) noexcept (true);/' \
        -e 's/__func__\(((float|double) +(sinpi|cospi|rsqrt)f?)\(((const +)?(float|double) +a)\)\)/__func__(\1(\4) throw())/' \
        "$f"
    echo "patched: $f  ($(grep -cE '(sinpi|cospi|rsqrt)f?\(.*\) (noexcept \(true\)|throw\(\))' "$f") declarations)"
done
echo "Backups in *.orig. To undo: sudo cp \"$DIR/math_functions.h.orig\" \"$DIR/math_functions.h\" (same for .hpp)"
