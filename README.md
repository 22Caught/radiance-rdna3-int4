# Radiance on RDNA3: faster prompt reading, with a native 4-bit mode

An experimental add-on for the [Radiance](https://codeberg.org/StillDeadcode/radiance) inference server on RX 7900-class cards, plus everything needed to make a model for it and measure the result.

> ### ⚠️ Not tested on a GPU yet
> The math has been checked on a CPU emulator and the code compiles for `gfx1100`. **There are no speed results, and it could turn out slower than Radiance's own kernels.** If you have an RX 7900 card, [your numbers would help](#results).

## What's inside

| Part | What it does | Where |
|---|---|---|
| **8-bit prefill kernel** | Meant to read prompts faster on published rotated models such as `qwen3.8-27b-iq4r-v4`, with the same answers | `src/` |
| **Native 4-bit mode** | Reads prompts with RDNA3's 4-bit matrix instruction. Less accurate, needs its own model file, off by default | `src/` |
| **Quantizer** | Makes that model file on a single 20 GB card, one layer at a time | `quantize/` |
| **Test tools** | Check correctness, time the kernels, compare speed and answers | `scripts/`, `tools/` |

It loads as a separate plugin, so no Radiance file is changed. Only prompt reading is affected; writing speed stays the same.

## What to expect

These are estimates, not measurements.

- **8-bit kernel:** unknown. It loads prompt data half as often and unpacks weights half as often. That only helps if those steps are what limits your card.
- **4-bit mode:** perhaps up to 1.7x. That is what the [llama.cpp fork](https://github.com/SILVERTHRONE32/llama.cpp-rdna3-int4) this idea comes from measured on an RX 7900 XT with Qwen3.8-27B: 1,118 tok/s with 8-bit activations and 1,930 with 4-bit. Its perplexity rose 1.27% and 4.55%.

The two do not add up: each prompt is read with one or the other.

## Quick start

You need Linux, ROCm, an RDNA3 card and [Radiance 2.13.0](https://codeberg.org/StillDeadcode/radiance) built from source with its own `build.sh`.

### 1. Build it and test your card

```sh
git clone https://github.com/22Caught/radiance-rdna3-int4 && cd radiance-rdna3-int4
scripts/build.sh /path/to/radiance
scripts/test_card.sh /path/to/radiance /models/qwen3.8-27b-iq4r-v4.rad
```

The test checks correctness first and stops if anything is wrong. It then times the kernels with and without the add-on. Add `--tune` to let it pick the best settings for your card.

**If the add-on isn't faster here, the 8-bit kernel isn't worth using on your card.**

To use it in the server, run the `export RADIANCE_HOME=...` line that `build.sh` printed, then start Radiance with [`configs/8bit.yaml`](configs/8bit.yaml) after changing the model path.

### 2. Try the 4-bit mode

Make a quick model from the original bf16 Qwen3.8-27B download:

```sh
scripts/convert.sh /path/to/radiance /models/Qwen3.8-27B /models/q38-27b-plain4.rad
```

This one uses simple rounding, so expect clearly worse answers. It is only for measuring speed. Start Radiance with [`configs/4bit.yaml`](configs/4bit.yaml), then compare `act-bits: "4"` with `"8"` using the [comparison script](#comparing-speed-and-answers).

**If 4-bit isn't clearly faster, stop here.** The next step takes a night.

### 3. Make the accurate 4-bit model

This needs PyTorch for ROCm, `transformers` with Qwen3.5 support, `safetensors`, about 32 GB of RAM and roughly 120 GB of disk including the original download.

```sh
# Check the setup. Expect a perplexity of roughly 4 to 15 on English text.
python quantize/gptq_radiance.py --hf /models/Qwen3.8-27B --calib-text test.txt --validate 8

# Quantize overnight. If it stops, the same command carries on.
python quantize/gptq_radiance.py --hf /models/Qwen3.8-27B --calib-text calib.txt --out /models/q38-w4r

# Same check on the result. The rise is the accuracy cost of the 4-bit weights.
python quantize/gptq_radiance.py --hf /models/q38-w4r --calib-text test.txt --validate 8

scripts/convert.sh /path/to/radiance /models/q38-w4r /models/q38-27b-plain4.rad
```

Add `--layers 2` to the second command first for a short trial; the full run continues from it. Use different text for `test.txt` and `calib.txt`.

## Comparing speed and answers

`tools/compare_prompts.py` sends the same prompts to a running server, records the prefill speed and grades 30 answers. It needs only Python.

```sh
python tools/compare_prompts.py run stock        # restart the server with the other setup in between
python tools/compare_prompts.py run addon8
python tools/compare_prompts.py compare stock addon8
```

Only compare runs of the **same model file**. For a precise accuracy figure, use Radiance's `kld-record` and `kld-ref` with the same file at `act-bits: "8"` and `"4"`. The script's `corpus` command makes the text file they need.

## Results

| Card | Model | Radiance alone | 8-bit kernel | 4-bit mode | Tester |
|---|---|---|---|---|---|
| *none yet* | | | | | |

To add yours, open an issue with your card, ROCm version, `results/addon.md`, `results/stock.md`, and the output of `compare_prompts.py compare`. "It's slower" and "it fails" are useful results too.

## Turning it off

Remove `rdna3_int4` from `kernels` and `plugin-options` in your config, or unset `RADIANCE_HOME`.

## How it works

<details>
<summary><b>The kernels</b></summary>

- **Repacked prompt data.** For every matrix instruction, Radiance's RDNA3 kernel reads from 16 separate rows. Here a short first pass lays that data out back to back, and each load then feeds two instructions.
- **Shared weights.** Each block of weights is decoded once for 256 tokens instead of 128.
- **4-bit activations.** The first pass also rounds each group of 128 values to -7..7, trying four step sizes and keeping the one with the least error. The weights must already be plain integers from -8 to 7. The published IQR models unpack to 8-bit values, so they cannot use this mode.
- **Fallbacks.** Radiance's own kernels still handle runs of 64 tokens or fewer, and every weight format this one does not read.
- **Cost.** Up to 37 MB of extra VRAM on Qwen3.8-27B.

</details>

<details>
<summary><b>The quantizer</b></summary>

It runs sample text through one layer, records which inputs matter most, rotates the weights with a 128-wide Hadamard, then rounds them one column at a time. After each column it adjusts the ones not yet rounded to cancel the error (GPTQ). The next layer is calibrated on the rounded layer's output.

The result is saved as ordinary un-rotated bf16 weights. When Radiance's converter rotates them again, it finds the same 4-bit values, and `convert.sh` checks that it did.

</details>

## What was checked

| Check | Result |
|---|---|
| All 15 weight formats against Radiance's own kernel, on a CPU emulator | 1,024 runs pass |
| 4-bit results against a separate plain C++ version | pass |
| Four planted bugs | all caught |
| A tiny Qwen3.8-style model in the real Radiance server, emulated | same text as Radiance's kernels at 8 bits |
| Quantizer on that tiny model, with a small stand-in for PyTorch | the converter keeps the 4-bit values; a resumed run gives identical files |
| Compiling for `gfx1100` | builds with clang 18 and stand-in HIP headers |
| **Real ROCm, real PyTorch, a real card, the real 27B, speed, answer quality** | **not tested** |

The emulator test needs no GPU, only `clang++`, which ROCm includes:

```sh
scripts/check_cpu.sh /path/to/radiance --full
```

## Known limits

- Built for Radiance 2.13.0 (plugin interface 53). Radiance refuses plugins built for another interface, so an update may need a rebuild or changes here.
- Only Qwen3.8-27B has a recipe. The quantizer accepts other dense Qwen3.5 and Qwen3.8 models, but none has been tried.
- `rad-kbench` reports 4-bit rows as FAIL with an error of about 0.11 to 0.12. That is the accuracy cost of 4-bit activations, not a fault.

## License and credits

- Everything except the quantizer is under the [BSD Zero Clause License](LICENSE): use it for anything, no notice needed.
- `quantize/gptq_radiance.py` is under the **MIT License**, because it is based on code from the llama.cpp fork. Keep the notice at the top of that file.
- **[Sachin Mahesh](https://github.com/SILVERTHRONE32/llama.cpp-rdna3-int4)** showed that 4-bit activations pay off on RDNA3 and wrote the quantizer this one is based on.
- **Radiance** is Apache-2.0. Its weight decoder is compiled in from your own copy and is not included here. If you share a built `.so`, include Radiance's `LICENSE` and `NOTICE`.
- The code and tests were written with Claude. This project is not affiliated with Radiance, AMD or Anthropic.
