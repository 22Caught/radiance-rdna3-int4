#!/bin/sh
# test_card.sh RADIANCE_SRC MODEL.rad [--tune] -- is the add-on correct on this card, and is it faster?
#
# Run scripts/build.sh first. Correctness comes first and stops the script if it fails. Then the
# same kernels are timed with and without the add-on, into results/addon.md and results/stock.md.
# --tune also measures the kernel's two settings on this card and keeps the best.
set -eu
[ $# -ge 2 ] || { sed -n '2,6s/^# //p' "$0" >&2; exit 2; }
here=$(cd "$(dirname "$0")/.." && pwd)
src=$(cd "$1" && pwd)
model=$(cd "$(dirname "$2")" && pwd)/$(basename "$2")
tune=${3:-}
stock=${STOCK_KERNELS:-libr3d,libgeneric,libref}
with="rdna3_int4,$stock"
bin="$src/build/bin"
addon="$here/build/gpu/radiance_home"
[ -f "$addon/kernels/rdna3_int4.so" ] || { echo "Not built yet: run scripts/build.sh $src" >&2; exit 2; }
[ -f "$model" ] || { echo "No such model: $model" >&2; exit 2; }
export RADIANCE_HOME="$addon:$src/build/radiance_home"
export RX_ACT_BITS="${RX_ACT_BITS:-8}"      # 4 is an approximation: its rows would report FAIL
mkdir -p "$here/results"
cd "$src"

stop() { echo; echo "STOP: $1" >&2; exit 1; }
# A run that skipped everything passes too, so ask that something was checked.
checked() { grep -qE "(^|[^0-9])[1-9][0-9]* passed" "$1" || stop "nothing was checked (too little free memory?); see $1."; }

echo "1. Does Radiance load the add-on?"
"$bin/rad-info" --plugins 2>&1 | grep rdna3_int4 || stop "rdna3_int4 is not listed."

echo "2. Are the answers right?"
"$bin/rad-kbench" --kernels "$with" --op gemm_nt_q --fixture data/kernels.rkb \
    >"$here/results/check.log" 2>&1 || stop "wrong results on test data. Do not use it; see results/check.log."
"$bin/rad-kbench" -m "$model" --kernels "$with" --op gemm_nt_q --max-tok 2048 --bench \
    --report "$here/results/addon.md" >"$here/results/addon.log" 2>&1 ||
    stop "wrong results on this model. Do not use it; see results/addon.log."
checked "$here/results/check.log"
checked "$here/results/addon.log"
grep -q gemm_nt_q_iqr_rx "$here/results/addon.md" || stop "the add-on was never chosen for this model."
echo "   yes"

if [ "$tune" = --tune ]; then
    echo "3. Tuning"
    "$bin/rad-tune" -m "$model" --kernels "$with" --op gemm_nt_q --max-tok 2048 >"$here/results/tune.log" 2>&1 ||
        stop "tuning failed; see results/tune.log."
    "$bin/rad-kbench" -m "$model" --kernels "$with" --op gemm_nt_q --max-tok 2048 --bench \
        --report "$here/results/addon.md" >"$here/results/addon.log" 2>&1 || stop "wrong results after tuning."
fi

echo "Timing Radiance's own kernels"
"$bin/rad-kbench" -m "$model" --kernels "$stock" --op gemm_nt_q --max-tok 2048 --bench \
    --report "$here/results/stock.md" >"$here/results/stock.log" 2>&1 || stop "the stock run failed; see results/stock.log."
echo "Compare results/addon.md with results/stock.md: the rows with M above 64 are prompt reading."
