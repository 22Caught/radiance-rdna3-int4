#!/usr/bin/env python3
"""gptq_radiance.py -- calibrated 4-bit rotated weights for Radiance, one layer at a time on one GPU.

Reads the original Hugging Face download of a Qwen3.5 / Qwen3.8 dense model and writes a second
checkpoint folder in which every main-layer weight already sits on the 4-bit grid that Radiance's
plain 4-bit form stores: rotated by a 128-wide Hadamard, integers -8 .. 7, one scale per 128
columns. The weights are saved un-rotated, as ordinary bf16 numbers, so any program can read the
folder and Radiance's rad-convert finds the same grid again when it rotates them back.

  1. Check that the forward pass is right (on English text expect a perplexity of
     roughly 4 to 15; hundreds means something does not match, so stop):
       python gptq_radiance.py --hf qwen38-27b --calib-text test.txt --validate 8
  2. Quantize. It can be stopped; the same command carries on after the last finished layer:
       python gptq_radiance.py --hf qwen38-27b --calib-text calib.txt --out qwen38-27b-w4r
  3. Check the result the same way, on the same text as step 1:
       python gptq_radiance.py --hf qwen38-27b-w4r --calib-text test.txt --validate 8
  4. Convert:
       scripts/convert.sh /path/to/radiance qwen38-27b-w4r q38-27b-plain4-gptq.rad
     The errors it prints for blk.0 to blk.63 should be near 0.002; about 0.09 there means the grid
     was not recognised. blk.64, if listed, is the model's own draft layer. This script leaves it
     alone, so about 0.09 is normal for it, and it cannot change what the model answers.

Needs PyTorch, transformers (with qwen3_5) and safetensors, the environment that gptq_layerwise.py
uses.
"""
# Based on gptq_layerwise.py from the llama.cpp rotated-INT4 fork by Sachin Mahesh and its Qwen3.8
# port by 22Caught.
#
# MIT License. Copyright (c) 2023-2026 The ggml authors; modifications by the authors above.
# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
# associated documentation files (the "Software"), to deal in the Software without restriction,
# including without limitation the rights to use, copy, modify, merge, publish, distribute,
# sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
# The above copyright notice and this permission notice shall be included in all copies or
# substantial portions of the Software.
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT
# NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
# NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
# DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT
# OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
import argparse
import json
import math
import os
import re
import shutil
import sys
import time

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoConfig, AutoTokenizer
from transformers.masking_utils import create_causal_mask
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5TextRotaryEmbedding

GROUP = 128          # columns a rotation covers, and columns a scale covers: both fixed by Radiance
UN = GROUP ** -0.5   # Radiance's Hadamard is not normalised, so the scale it stores is ours * UN
INDEX = "model.safetensors.index.json"

# The linears of a layer: (module, module whose input it shares, or None when it has its own).
TARGETS = {
    "linear_attention": [("linear_attn.in_proj_qkv", None), ("linear_attn.in_proj_z", "linear_attn.in_proj_qkv"),
                         ("linear_attn.out_proj", None)],
    "full_attention": [("self_attn.q_proj", None), ("self_attn.k_proj", "self_attn.q_proj"),
                       ("self_attn.v_proj", "self_attn.q_proj"), ("self_attn.o_proj", None)],
}
MLP = [("mlp.gate_proj", None), ("mlp.up_proj", "mlp.gate_proj"), ("mlp.down_proj", None)]


# ---------------------------------------------------------------------------------------- the grid

def hadamard(n):
    h = torch.ones(1, 1)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h * n ** -0.5


def rotate(x, r):
    """Each run of 128 columns through the Hadamard. It is its own inverse, so this also un-rotates."""
    return (x.reshape(-1, GROUP) @ r).reshape(x.shape)


def to_stored(s):
    """A scale as Radiance will hold it: bf16, in un-normalised units, and never zero."""
    s = (s * UN).to(torch.bfloat16).float() / UN
    return torch.where(s == 0, torch.full_like(s, 1e-12), s)


def pick_scale(w):
    """[rows, 128] -> [rows, 1]: the scale of least squared error, searched the way rad-convert does.

    The largest value is put at -8, the long end of the range, so the scale is negative when that
    value is positive. 21 sizes around that, and for each the best scale for the codes it gave."""
    peak = w.gather(1, w.abs().argmax(1, keepdim=True))
    s0 = torch.where(peak == 0, torch.full_like(peak, 1e-12), peak / -8)
    best = to_stored(s0)
    err = ((w - (w / best).round().clamp(-8, 7) * best) ** 2).sum(1, keepdim=True)
    for k in range(-15, 6):
        s = to_stored(s0 * (1 + 0.02 * k))
        for refit in (False, True):
            if refit:
                q = (w / s).round().clamp(-8, 7)
                qq = (q * q).sum(1, keepdim=True)
                s = torch.where(qq > 0, to_stored((w * q).sum(1, keepdim=True) / qq.clamp_min(1)), s)
            e = ((w - (w / s).round().clamp(-8, 7) * s) ** 2).sum(1, keepdim=True)
            better = e < err
            err = torch.where(better, e, err)
            best = torch.where(better, s, best)
    return best


# -------------------------------------------------------------------------------------------- GPTQ

def gptq(w, h, damp, act_order, block=128):
    """w [M, K] rotated weights, h [K, K] the layer's input statistics (both overwritten).
    -> the quantized weights, still rotated.

    Columns are rounded one at a time. After each, its rounding error is spread over the columns
    not yet rounded, in the proportions `h` says will cancel it best on real inputs. With act_order
    the most active columns go first, while there are the most others left to absorb their error."""
    m, k = w.shape
    dead = torch.diag(h) == 0                      # inputs that never fired
    h[dead, dead] = 1
    w[:, dead] = 0
    h += damp * torch.diag(h).mean() * torch.eye(k, device=w.device)
    scales = None
    order = list(range(k))
    if act_order:
        scales = torch.cat([pick_scale(w[:, g:g + GROUP]) for g in range(0, k, GROUP)], 1)
        perm = torch.argsort(torch.diag(h), descending=True)
        order = perm.tolist()
        w = w[:, perm]
        h = h[perm][:, perm]
    hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(h)), upper=True)
    del h
    out = torch.zeros(m, k, device=w.device)
    scale = None
    for a in range(0, k, block):
        b = min(a + block, k)
        w1 = w[:, a:b].clone()
        e1 = torch.zeros(m, b - a, device=w.device)
        u = hinv[a:b, a:b]
        for i in range(b - a):
            col = order[a + i]
            if act_order:
                scale = scales[:, col // GROUP:col // GROUP + 1]
            elif col % GROUP == 0:
                scale = pick_scale(w1[:, i:i + GROUP])
            x = w1[:, i:i + 1]
            q = (x / scale).round().clamp(-8, 7) * scale
            out[:, col:col + 1] = q
            e = (x - q) / u[i, i]
            w1[:, i:] -= e @ u[i:i + 1, i:]
            e1[:, i:i + 1] = e
        w[:, b:] -= e1 @ hinv[a:b, b:]
    return out


# ------------------------------------------------------------------------------------- checkpoints

class Checkpoint:
    def __init__(self, folder):
        self.folder = folder
        path = os.path.join(folder, INDEX)
        if os.path.exists(path):
            self.where = json.load(open(path))["weight_map"]
        elif os.path.exists(os.path.join(folder, "model.safetensors")):
            with safe_open(os.path.join(folder, "model.safetensors"), "pt") as f:
                self.where = {k: "model.safetensors" for k in f.keys()}
        else:
            sys.exit(f"{folder} has no {INDEX} and no model.safetensors: give the Hugging Face download, not a GGUF.")
        emb = [k for k in self.where if k.endswith("embed_tokens.weight") and not k.startswith("mtp")]
        if len(emb) != 1:
            sys.exit(f"{folder}: cannot tell where the language model starts ({len(emb)} embedding tables).")
        self.base = emb[0][:-len("embed_tokens.weight")]        # e.g. "model.language_model."

    def load(self, name, device="cpu"):
        with safe_open(os.path.join(self.folder, self.where[name]), "pt") as f:
            return f.get_tensor(name).to(device)

    def layer(self, i, device):
        head = f"{self.base}layers.{i}."
        return {k[len(head):]: self.load(k, device) for k in self.where if k.startswith(head)}


def shard_name(i):
    return f"w4r-layer-{i:03d}.safetensors"


def start_output(src, out, settings, need):
    """The output folder: links to the original shards beside small copies of everything else."""
    os.makedirs(out, exist_ok=True)
    note = os.path.join(out, "w4r_settings.json")
    if os.path.exists(note):
        old = json.load(open(note))
        if old != settings:
            changed = ", ".join(k for k in settings if old.get(k) != settings[k])
            sys.exit(f"{out} was started with different settings ({changed}). Use the same ones, or another --out.")
    elif os.path.exists(os.path.join(out, INDEX)) or os.path.exists(os.path.join(out, "model.safetensors")):
        sys.exit(f"{out} already holds a model that this script did not make. Choose another --out.")
    free = shutil.disk_usage(out).free
    if free < need:
        sys.exit(f"{out} needs about {need / 1e9:.0f} GB of free space and has {free / 1e9:.0f} GB.")
    for f in sorted(set(src.where.values())):
        real, to = os.path.realpath(os.path.join(src.folder, f)), os.path.join(out, f)
        if not os.path.lexists(to):
            os.makedirs(os.path.dirname(to), exist_ok=True)
            try:
                os.link(real, to)                  # the same file under a second name: no extra space
            except OSError:
                os.symlink(real, to)               # another drive: a pointer, so keep the original
    for f in os.listdir(src.folder):
        p = os.path.join(src.folder, f)
        if os.path.isfile(p) and not f.endswith((".safetensors", ".bin", ".gguf", ".pth")) and f != INDEX:
            shutil.copyfile(p, os.path.join(out, f))
    with open(note, "w") as f:
        json.dump(settings, f, indent=1)


def write_index(src, out, changed):
    where = dict(src.where)
    where.update(changed)
    tmp = os.path.join(out, INDEX + ".tmp")
    with open(tmp, "w") as f:
        json.dump({"metadata": {}, "weight_map": where}, f, indent=1)
    os.replace(tmp, os.path.join(out, INDEX))


# --------------------------------------------------------------------------------------------- run

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf", required=True, help="folder of the original Hugging Face model")
    ap.add_argument("--calib-text", required=True, help="plain UTF-8 text the model is calibrated (or validated) on")
    ap.add_argument("--out", help="folder to write; continues if it holds an unfinished run")
    ap.add_argument("--calib", type=int, default=512, help="text samples (default 512)")
    ap.add_argument("--ctx", type=int, default=2048, help="tokens a sample (default 2048)")
    ap.add_argument("--bs", type=int, default=4, help="samples run at once; lower it if VRAM runs out")
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--act-order", action=argparse.BooleanOptionalAction, default=True,
                    help="round the most active columns first")
    ap.add_argument("--sequential", action=argparse.BooleanOptionalAction, default=True,
                    help="calibrate each layer on the output of the quantized layers before it")
    ap.add_argument("--hidden-on", choices=["auto", "gpu", "cpu"], default="auto",
                    help="where the samples live between layers; auto uses system RAM above 6 GiB")
    ap.add_argument("--layers", type=int, default=0, help="only the first N layers, for a trial; the full run then continues it")
    ap.add_argument("--validate", type=int, default=0, metavar="N",
                    help="print the perplexity over N samples and stop; nothing is written")
    a = ap.parse_args()
    if not a.validate and not a.out:
        ap.error("give --out, or --validate N")
    if a.out and os.path.realpath(a.out) == os.path.realpath(a.hf):
        ap.error("--out must not be the original model's folder")
    dev = "cuda"                                   # what PyTorch calls an AMD card too

    src = Checkpoint(a.hf)
    cfg_json = json.load(open(os.path.join(a.hf, "config.json")))
    cfg_json = cfg_json.get("text_config", cfg_json)
    cfg_json.pop("architectures", None)
    cfg = AutoConfig.for_model(**cfg_json)
    cfg._attn_implementation = "sdpa"
    kinds = cfg.layer_types
    n_layers = a.layers or len(kinds)
    targets = [TARGETS[k] + MLP for k in kinds[:n_layers]]
    names = [[f"{src.base}layers.{i}.{t}.weight" for t, _ in ts] for i, ts in enumerate(targets)]
    lost = [n for ns in names for n in ns if n not in src.where]
    if lost:
        sys.exit(f"{a.hf} has no {lost[0]} ({len(lost)} weights missing): this is not a dense Qwen3.5/3.8 model.")

    # ---- the calibration samples, spread evenly over the text
    tok = AutoTokenizer.from_pretrained(a.hf)
    ids = tok(open(a.calib_text, encoding="utf-8").read(), return_tensors="pt").input_ids[0]
    n = a.validate or a.calib
    if ids.numel() < n * a.ctx:
        sys.exit(f"{a.calib_text} has {ids.numel()} tokens; {n} samples of {a.ctx} need {n * a.ctx}. "
                 f"Add text, or lower --calib or --ctx.")
    step = (ids.numel() - a.ctx) // max(n - 1, 1)
    seqs = torch.stack([ids[i * step:i * step + a.ctx] for i in range(n)])

    if not a.validate:
        settings = {k: getattr(a, k) for k in ("calib", "ctx", "damp", "act_order", "sequential")}
        settings.update(hf=os.path.realpath(a.hf), calib_text=os.path.realpath(a.calib_text), tokens=int(ids.numel()))
        todo = [i for i in range(n_layers) if not os.path.exists(os.path.join(a.out, shard_name(i)))]
        need = 0
        for i in todo:
            with torch.device("meta"):
                shapes = dict(Qwen3_5DecoderLayer(cfg, i).named_modules())
            need += sum(2 * shapes[t].in_features * shapes[t].out_features for t, _ in targets[i])
        start_output(src, a.out, settings, need)
        if not todo:
            write_index(src, a.out, {f: shard_name(i) for i, ns in enumerate(names) for f in ns})
            print(f"{a.out} is already finished.")
            return
        if len(todo) < n_layers:
            print(f"continuing: {n_layers - len(todo)} of {n_layers} layers are done", flush=True)

    hid = src.load(src.base + "embed_tokens.weight").to(torch.bfloat16)[seqs]       # [n, ctx, hidden]
    size = hid.numel() * 2
    if a.hidden_on == "gpu" or (a.hidden_on == "auto" and size <= 6 * 2 ** 30):
        hid = hid.to(dev)
    print(f"{n} samples of {a.ctx} tokens, {size / 2 ** 30:.1f} GiB between layers", flush=True)

    rot = Qwen3_5TextRotaryEmbedding(config=cfg).to(dev)
    pos = torch.arange(a.ctx, device=dev).view(1, 1, -1).expand(4, a.bs, -1)
    r = hadamard(GROUP).to(dev)

    def run_layer(layer, kind, write):
        """Every sample through one layer. write=False leaves the samples as they were."""
        for c in range(0, n, a.bs):
            x = hid[c:c + a.bs].to(dev)
            b = x.shape[0]
            tp = pos[0][:b]
            pe = rot(x, pos[1:][:, :b])
            mask = create_causal_mask(config=cfg, inputs_embeds=x, attention_mask=None, past_key_values=None,
                                      position_ids=tp)
            y = layer(x, position_embeddings=pe, attention_mask=None if kind == "linear_attention" else mask,
                      position_ids=tp)
            if write:
                hid[c:c + b] = y.to(hid.device)

    t0 = time.time()
    changed = {}
    with torch.no_grad():
        for i in range(n_layers):
            with torch.device("meta"):
                layer = Qwen3_5DecoderLayer(cfg, i)
            layer = layer.to_empty(device=dev).to(torch.bfloat16)
            missing, extra = layer.load_state_dict(src.layer(i, dev), strict=False)
            missing = [m for m in missing if "rotary" not in m]
            if missing or extra:
                sys.exit(f"layer {i} does not match this transformers version: missing {missing}, unexpected {extra}")
            mods = dict(layer.named_modules())
            if a.validate:
                run_layer(layer, kinds[i], True)
                continue

            path = os.path.join(a.out, shard_name(i))
            done = os.path.exists(path)
            stats, hooks = {}, []

            def watch(name):
                def hook(_, inp):                  # adds this batch's rotated inputs to X' X
                    x = rotate(inp[0].reshape(-1, inp[0].shape[-1]).float(), r)
                    stats[name] = stats[name] + x.T @ x if name in stats else x.T @ x
                return hook

            if done:                               # an earlier run finished it: only pass the samples on
                if a.sequential:
                    with safe_open(path, "pt") as f:
                        for (t, _), full in zip(targets[i], names[i]):
                            mods[t].weight.copy_(f.get_tensor(full).to(dev))
                run_layer(layer, kinds[i], True)
            else:
                for t, shared in targets[i]:
                    if shared is None:
                        hooks.append(mods[t].register_forward_pre_hook(watch(t)))
                run_layer(layer, kinds[i], not a.sequential)
                for h in hooks:
                    h.remove()
                new, gain = {}, []
                for (t, shared), full in zip(targets[i], names[i]):
                    w = rotate(src.load(full, dev).float(), r)
                    h = stats[shared or t]
                    q = gptq(w.clone(), h.clone(), a.damp, a.act_order)
                    # the share of the layer's output on the calibration text that is now error
                    d = q - w
                    gain.append(math.sqrt(max(((d @ h) * d).sum().item(), 0.0) / max(((w @ h) * w).sum().item(), 1e-30)))
                    q = rotate(q, r).to(torch.bfloat16)
                    new[full] = q.cpu().contiguous()
                    if a.sequential:
                        mods[t].weight.copy_(q)
                    del w, h, q, d
                save_file(new, path + ".tmp", metadata={"format": "pt"})
                os.replace(path + ".tmp", path)     # a file with the final name is always complete
                if a.sequential:
                    run_layer(layer, kinds[i], True)
                print(f"layer {i + 1}/{n_layers}  output error {100 * sum(gain) / len(gain):.1f}% on average, "
                      f"{100 * max(gain):.1f}% at worst  {(time.time() - t0) / 60:.0f} min  "
                      f"VRAM {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB", flush=True)
            for full in names[i]:
                changed[full] = shard_name(i)
            del layer, mods, stats
            torch.cuda.empty_cache()

        if a.validate:
            norm = src.load(src.base + "norm.weight", dev).float()
            head = "lm_head.weight" if "lm_head.weight" in src.where else src.base + "embed_tokens.weight"
            head = src.load(head, dev).to(torch.bfloat16)
            nll, count, half = 0.0, 0, a.ctx // 2
            for c in range(0, n, a.bs):
                x = hid[c:c + a.bs].to(dev).float()
                x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + cfg.rms_norm_eps) * (1.0 + norm)
                x = x[:, half - 1:-1]
                logp = torch.log_softmax((x.to(torch.bfloat16) @ head.T).float(), -1)
                want = seqs[c:c + a.bs, half:].to(dev)
                nll -= logp.gather(-1, want.unsqueeze(-1)).sum().item()
                count += want.numel()
            print(f"perplexity {math.exp(nll / count):.4f} over {count} tokens")
            return

    write_index(src, a.out, changed)
    print(f"done: {a.out}. Next: --validate on it, then scripts/convert.sh (steps 3 and 4 of --help).")


if __name__ == "__main__":
    main()
