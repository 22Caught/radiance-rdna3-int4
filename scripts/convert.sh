#!/bin/sh
# convert.sh RADIANCE_SRC MODEL_FOLDER OUT.rad [rad-convert options] -- makes the plain 4-bit model.
#
# MODEL_FOLDER is the original Qwen3.8-27B download (quick, for a speed test) or the folder
# quantize/gptq_radiance.py wrote (accurate). For the drafter add: --draft-model DFLASH2_FOLDER
set -eu
[ $# -ge 3 ] || { sed -n '2,5s/^# //p' "$0" >&2; exit 2; }
here=$(cd "$(dirname "$0")/.." && pwd)
src=$(cd "$1" && pwd)
model=$(cd "$2" && pwd)
out=$(cd "$(dirname "$3")" && pwd)/$(basename "$3")
shift 3
log="$out.log"
export RADIANCE_HOME="${RADIANCE_HOME:-$src/build/radiance_home}"
cd "$src"                                   # the recipe reads data/codebooks/ from here
echo "Converting; the log is $log"
if ! build/bin/rad-convert "$model" --recipe "$here/recipes/q38-27b-plain4.recipe" \
        --set quantization_config.quant_method=w8a8 --set quantization_config.fmt=fwht128 \
        --report 1000 -o "$out" "$@" >"$log" 2>&1; then
    tail -20 "$log" >&2
    exit 1
fi
echo "Wrote $out"

# The report lists each weight's relative error. On weights gptq_radiance.py prepared it is about
# 0.002: the converter found the same grid. blk.64 is the model's draft layer, which it leaves alone.
[ -f "$model/w4r_settings.json" ] || exit 0
awk '{ for (i = 2; i <= NF; i++) if ($i ~ /^blk\.[0-9]+\./ && $(i-1) ~ /^[0-9.]+e[-+][0-9]+$/) {
           split($i, p, "."); if (p[2] == 64 || seen[$i]++) next
           n++; if ($(i-1) + 0 > 0.01) { bad++; if (bad <= 5) print "  " $i "  error " $(i-1) } } }
     END { if (!n) { print "No errors were reported, so the grid could not be checked."; exit 1 }
           if (bad) { print bad " of " n " weights did not keep their prepared 4-bit values. Do not use this file."; exit 1 }
           print "All " n " weights kept their prepared 4-bit values." }' "$log"
