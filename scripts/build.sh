#!/bin/sh
# build.sh RADIANCE_SRC [RADIANCE_BUILD] -- builds the plugin against a Radiance you have built.
#
# RADIANCE_BUILD defaults to RADIANCE_SRC/build, where Radiance's own build.sh puts it. Nothing is
# written to either: Radiance's plugin headers and CMake package go to build/radiance here, and the
# plugin to build/gpu/radiance_home.
set -eu
[ $# -ge 1 ] || { echo "usage: $0 RADIANCE_SRC [RADIANCE_BUILD]" >&2; exit 2; }
here=$(cd "$(dirname "$0")/.." && pwd)
src=$(cd "$1" && pwd)
rb=$(cd "${2:-$src/build}" && pwd)
cache="$rb/CMakeCache.txt"
[ -f "$cache" ] || { echo "$rb is not a CMake build directory; run Radiance's ./build.sh first" >&2; exit 2; }
get() { sed -n "s/^$1:[^=]*=//p" "$cache" | head -1; }

hip=$(get CMAKE_HIP_COMPILER)
[ -n "$hip" ] || hip=${ROCM_PATH:-/opt/rocm}/llvm/bin/clang++
[ -x "$hip" ] || { echo "no HIP compiler at $hip; was Radiance built with ROCm?" >&2; exit 2; }
cxx=$(get CMAKE_CXX_COMPILER)
vopd=$(get RAD_HIP_VOPD_REPEATABLE)

# LOCAL_ONLY: the top directory's install rules, which are the headers and the package files
cmake -DCMAKE_INSTALL_PREFIX="$here/build/radiance" -DCMAKE_INSTALL_LOCAL_ONLY=ON \
    -P "$rb/cmake_install.cmake" >/dev/null
cmake -S "$here" -B "$here/build/gpu" \
    -DCMAKE_PREFIX_PATH="$here/build/radiance;${ROCM_PATH:-/opt/rocm}" \
    -DRADIANCE_SRC="$src" -DCMAKE_HIP_COMPILER="$hip" ${cxx:+-DCMAKE_CXX_COMPILER="$cxx"} \
    -DRAD_HIP_VOPD_REPEATABLE="${vopd:-OFF}" -DRAD_GPU_TARGETS="${RX_GPU_TARGETS:-gfx1100}"
cmake --build "$here/build/gpu" -j "$(nproc)"

echo
echo "Built $here/build/gpu/radiance_home/kernels/rdna3_int4.so"
echo "Use it for this shell with:"
echo "  export RADIANCE_HOME=$here/build/gpu/radiance_home:$rb/radiance_home"
