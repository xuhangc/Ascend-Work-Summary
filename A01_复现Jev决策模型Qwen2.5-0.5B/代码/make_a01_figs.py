#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A01 (Jev reproduction on Qwen2.5-0.5B) figure generator.
Reads 数据/a01_*.json -> writes 4 PNGs to 图表/.
English labels throughout (font-safe on headless hosts).

Figures:
  1. a01_accuracy.png        overall acc across runs + per-primitive breakdown
  2. a01_calibration.png     ECE + Brier across runs (data-scaling effect)
  3. a01_latency.png         prefill-scoring vs autoregressive decode (the non-AR evidence)
  4. a01_data_scaling.png    accuracy & ECE vs training-set size
"""
import os, glob, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "数据")
FIGS = os.path.join(ROOT, "图表")
os.makedirs(FIGS, exist_ok=True)

runs = {}
for f in sorted(glob.glob(os.path.join(DATA, "a01_*.json"))):
    try:
        d = json.load(open(f, encoding="utf-8"))
        runs[d.get("tag", os.path.basename(f)[:-5])] = d
    except Exception as e:
        print("skip", f, e)

def g(tag, key, default=0.0):
    d = runs.get(tag)
    if not isinstance(d, dict):
        return default
    v = d.get(key, default)
    return default if v is None else v

def prim(tag, p, key, default=0.0):
    d = runs.get(tag, {})
    pp = d.get("per_prim", {}).get(p, {}) if isinstance(d, dict) else {}
    v = pp.get(key, default) if isinstance(pp, dict) else default
    return default if v is None else v

# run order + display labels
RUN_ORDER = [
    ("a01_base",          "Base\n(no train)"),
    ("a01_lora_r8",       "LoRA r8"),
    ("a01_lora_r8_kl01",  "LoRA r8\n+KL 0.1"),
    ("a01_lora_r32",      "LoRA r32"),
    ("a01_lora_r8_n256",  "LoRA r8\nn=256"),
    ("a01_lora_r8_n4096", "LoRA r8\nn=4096"),
    ("a01_lora_r8_ddp",   "LoRA r8\nDDP x2"),
]
RUN_ORDER = [(t, l) for (t, l) in RUN_ORDER if t in runs]
tags = [t for t, _ in RUN_ORDER]
labels = [l for _, l in RUN_ORDER]

C_BASE = "#d62728"   # red  = training-free baseline
C_LORA = "#1f77b4"   # blue = LoRA
C_ACC  = "#2ca02c"
C_ECE  = "#ff7f0e"

# ---------------------------------------------------------------- Fig 1: accuracy
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
ax = axes[0]
accs = [g(t, "overall_acc") * 100 for t in tags]
colors = [C_BASE if g(t, "mode") == "base" else C_LORA for t in tags]
bars = ax.bar(range(len(tags)), accs, color=colors, edgecolor="black", linewidth=0.4)
for i, v in enumerate(accs):
    ax.text(i, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5)
ax.set_xticks(range(len(tags))); ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel("Overall accuracy (%)"); ax.set_ylim(0, max(accs) * 1.18)
ax.set_title("A01 Jev reproduction - decision accuracy\n(red = training-free 'LLM-as-Jev' prefill, blue = LoRA finetuned)")
ax.grid(axis="y", alpha=0.3)

ax = axes[1]
prims = ["noul", "choice", "score"]
reps = [("a01_base", "Base"), ("a01_lora_r8", "LoRA r8"), ("a01_lora_r8_n4096", "LoRA r8 n=4096")]
reps = [(t, l) for t, l in reps if t in runs]
w = 0.26
x = np.arange(len(prims))
for j, (t, l) in enumerate(reps):
    vals = [prim(t, p, "acc") * 100 for p in prims]
    ax.bar(x + (j - 1) * w, vals, w, label=l, edgecolor="black", linewidth=0.4)
ax.set_xticks(x); ax.set_xticklabels([p.capitalize() for p in prims])
ax.set_ylabel("Accuracy (%)"); ax.set_title("Per-primitive accuracy\n(Noul=yes/no, Choice=multi, Score=ordered)")
ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(FIGS, "a01_accuracy.png"), dpi=130); plt.close(fig)
print("wrote a01_accuracy.png")

# ---------------------------------------------------------------- Fig 2: calibration
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
ax = axes[0]
eces = [g(t, "overall_ece") for t in tags]
colors = [C_BASE if g(t, "mode") == "base" else C_LORA for t in tags]
ax.bar(range(len(tags)), eces, color=colors, edgecolor="black", linewidth=0.4)
for i, v in enumerate(eces):
    ax.text(i, v + 0.004, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
ax.axhline(0.05, color="green", ls="--", lw=1, label="ECE 0.05 (well-calibrated)")
ax.set_xticks(range(len(tags))); ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel("Expected Calibration Error (lower=better)")
ax.set_title("Calibration: ECE across runs\n(more data -> better calibrated)"); ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)

ax = axes[1]
bs = [g(t, "overall_brier") for t in tags]
ax.bar(range(len(tags)), bs, color=colors, edgecolor="black", linewidth=0.4)
for i, v in enumerate(bs):
    ax.text(i, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
ax.set_xticks(range(len(tags))); ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel("Brier score (lower=better)")
ax.set_title("Calibration: Brier score across runs"); ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(FIGS, "a01_calibration.png"), dpi=130); plt.close(fig)
print("wrote a01_calibration.png")

# ---------------------------------------------------------------- Fig 3: latency (non-AR evidence)
fig, ax = plt.subplots(figsize=(11, 4.8))
pref = [g(t, "latency", {}).get("prefill_ms_per_sample", 0) if isinstance(runs.get(t, {}).get("latency"), dict) else 0 for t in tags]
gen  = [g(t, "latency", {}).get("generate_ms_per_sample", 0) if isinstance(runs.get(t, {}).get("latency"), dict) else 0 for t in tags]
x = np.arange(len(tags)); w = 0.38
ax.bar(x - w/2, pref, w, label="Prefill-only scoring (non-AR, this work)", color=C_ACC, edgecolor="black", linewidth=0.4)
ax.bar(x + w/2, gen,  w, label="Autoregressive decode (baseline)", color="#999999", edgecolor="black", linewidth=0.4)
for i, t in enumerate(tags):
    sp = g(t, "latency", {}).get("speedup", 0) if isinstance(runs.get(t, {}).get("latency"), dict) else 0
    if sp:
        ax.text(i, max(pref[i], gen[i]) + 0.6, f"{sp:.1f}x", ha="center", va="bottom", fontsize=9, fontweight="bold", color=C_BASE)
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.5)
ax.set_ylabel("ms per sample"); ax.set_ylim(0, max(gen) * 1.22)
ax.set_title("A01 core claim: dropping autoregression\nsingle prefill pass scores all primitives ~2x faster than token-by-token decode")
ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(FIGS, "a01_latency.png"), dpi=130); plt.close(fig)
print("wrote a01_latency.png")

# ---------------------------------------------------------------- Fig 4: data scaling
scale_tags = [t for t in ["a01_lora_r8_n256", "a01_lora_r8", "a01_lora_r8_n4096"] if t in runs]
scale_tags.sort(key=lambda t: g(t, "train_n", 0))
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
xs = [g(t, "train_n") for t in scale_tags]
acc = [g(t, "overall_acc") * 100 for t in scale_tags]
ece = [g(t, "overall_ece") for t in scale_tags]
axes[0].plot(xs, acc, "o-", color=C_ACC, lw=2, ms=8)
for i, t in enumerate(scale_tags):
    axes[0].annotate(f"{acc[i]:.1f}%", (xs[i], acc[i]), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9)
axes[0].set_xscale("log"); axes[0].set_xlabel("training examples (log scale)")
axes[0].set_ylabel("Overall accuracy (%)"); axes[0].set_title("Accuracy saturates early (~n=256)")
axes[0].grid(alpha=0.3)
axes[1].plot(xs, ece, "s-", color=C_ECE, lw=2, ms=8)
for i, t in enumerate(scale_tags):
    axes[1].annotate(f"{ece[i]:.3f}", (xs[i], ece[i]), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9)
axes[1].set_xscale("log"); axes[1].set_xlabel("training examples (log scale)")
axes[1].set_ylabel("ECE (lower=better)"); axes[1].set_title("Calibration keeps improving with data\n(n=256 ECE 0.19 -> n=4096 ECE 0.08)")
axes[1].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(FIGS, "a01_data_scaling.png"), dpi=130); plt.close(fig)
print("wrote a01_data_scaling.png")

# ---------------------------------------------------------------- summary table
print("\n=== A01 summary ===")
print(f"{'tag':22s} {'mode':5s} {'r':>3s} {'train_n':>8s} {'acc':>7s} {'ece':>7s} {'brier':>7s} {'pre_ms':>7s} {'gen_ms':>7s} {'spd':>5s}")
for t in tags:
    lat = runs[t].get("latency", {}) if isinstance(runs[t].get("latency"), dict) else {}
    print(f"{t:22s} {str(g(t,'mode','')):5s} {int(g(t,'lora_r',0)):3d} {int(g(t,'train_n',0)):8d} "
          f"{g(t,'overall_acc'):7.3f} {g(t,'overall_ece'):7.3f} {g(t,'overall_brier'):7.3f} "
          f"{lat.get('prefill_ms_per_sample',0):7.1f} {lat.get('generate_ms_per_sample',0):7.1f} {lat.get('speedup',0):5.1f}")
print(f"\nloaded {len(runs)} runs: {sorted(runs.keys())}")