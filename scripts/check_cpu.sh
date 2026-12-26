#!/bin/sh
# check_cpu.sh RADIANCE_SRC [--full] -- the add-on's kernels against libr3d's, on the CPU.
# Needs clang++ (CXX, or the one ROCm ships). No card, no ROCm runtime.
set -eu
[ $# -ge 1 ] || { echo "usage: $0 RADIANCE_SRC [--full]" >&2; exit 2; }
here=$(cd "$(dirname "$0")/.." && pwd)
src=$(cd "$1" && pwd); shift
cxx=${CXX:-}
if [ -z "$cxx" ]; then
    for c in clang++ "${ROCM_PATH:-/opt/rocm}/llvm/bin/clang++"; do
        command -v "$c" >/dev/null 2>&1 && { cxx=$c; break; }
    done
fi
[ -n "$cxx" ] || { echo "no clang++ found; set CXX" >&2; exit 2; }
cmake -S "$here" -B "$here/build/cpu" -DRX_CPU_CHECK=ON -DRADIANCE_SRC="$src" -DCMAKE_CXX_COMPILER="$cxx" >/dev/null
cmake --build "$here/build/cpu" -j "$(nproc)"
"$here/build/cpu/check_cpu" "$@"
