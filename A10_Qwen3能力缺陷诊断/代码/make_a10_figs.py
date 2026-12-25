#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A10 figures: reasoning accuracy, failure-mode breakdown, thinking-mode effect.
Reads 数据/a10_*_summary.json + 数据/a10_*.jsonl -> writes 图表/a10_*.png.
English labels only (font-safe). Style matches make_a03_figs.py (Agg, dpi=130)."""
import json, os, glob
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "数据")
FIGS = os.path.join(ROOT, "图表")
os.makedirs(FIGS, exist_ok=True)

# filename suffix -> display label
FMAP = {"Qwen3_06B": "Qwen3-0.6B", "Qwen3_4B": "Qwen3-4B"}
CATS = ["Equation", "Roman", "Gravity"]
CONFIGS = [("Qwen3-0.6B", "off"), ("Qwen3-0.6B", "on"), ("Qwen3-4B", "off"), ("Qwen3-4B", "on")]

summ = {}
for suf, m in FMAP.items():
    summ[m] = json.load(open(os.path.join(DATA, f"a10_{suf}_summary.json")))

# verdict counts per (model, thinking) from summary (sum over cats)
verdicts = ["correct", "format_violation", "wrong_answer", "loop", "truncated"]
vcount = {c: {v: 0 for v in verdicts} for c in CONFIGS}
acc = {c: {} for c in CONFIGS}
for (m, th) in CONFIGS:
    for cat in CATS:
        d = summ[m][f"{m}|{th}|{cat}"]
        acc[(m, th)][cat] = d["acc"]
        for v in verdicts:
            vcount[(m, th)][v] += d[v]

# output length from JSONL
toklen = {}
for suf, m in FMAP.items():
    for th_key, th_val in [("off", False), ("on", True)]:
        toks = []
        for line in open(os.path.join(DATA, f"a10_{suf}.jsonl")):
            r = json.loads(line)
            if r["model"] == m and r["thinking"] == th_val:
                toks.append(r["n_out_tokens"])
        toklen[(m, th_key)] = sum(toks) / len(toks) if toks else 0

cfg_labels = [f"{m}\n(thinking {th})" for (m, th) in CONFIGS]
cfg_colors = ["#d62728", "#2ca02c", "#1f77b4", "#9467bd"]

# ---------- Figure 1: accuracy grouped bar ----------
fig, ax = plt.subplots(figsize=(8, 5))
x = np.arange(len(CATS))
w = 0.2
for i, c in enumerate(CONFIGS):
    vals = [acc[c][cat] for cat in CATS]
    bars = ax.bar(x + (i - 1.5) * w, vals, w, label=cfg_labels[i].replace("\n", " "), color=cfg_colors[i])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(CATS)
ax.set_ylim(0, 1.15); ax.set_ylabel("Accuracy")
ax.set_title("A10: Reasoning accuracy by task, model and thinking mode")
ax.legend(fontsize=8, loc="upper left"); ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(FIGS, "a10_accuracy.png"), dpi=130); plt.close(fig)

# ---------- Figure 2: failure-mode stacked bar ----------
fig, ax = plt.subplots(figsize=(8.5, 5))
y = np.arange(len(CONFIGS))
left = np.zeros(len(CONFIGS))
seg_colors = {"correct": "#2ca02c", "format_violation": "#d62728", "wrong_answer": "#ff7f0e",
              "loop": "#9467bd", "truncated": "#7f7f7f"}
for v in verdicts:
    vals = np.array([vcount[c][v] for c in CONFIGS], dtype=float)
    ax.barh(y, vals, 0.6, left=left, label=v, color=seg_colors[v])
    for yi, (val, lf) in enumerate(zip(vals, left)):
        if val >= 3:
            ax.text(lf + val / 2, yi, f"{int(val)}", ha="center", va="center", fontsize=8,
                    color="white" if v in ("correct", "format_violation") else "black")
    left += vals
ax.set_yticks(y); ax.set_yticklabels(cfg_labels, fontsize=9)
ax.set_xlabel("Count (n=60 probes per config)")
ax.set_title("A10: Failure-mode breakdown — format_violation dominates Qwen3-0.6B without thinking")
ax.legend(fontsize=8, loc="lower right"); ax.grid(axis="x", alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(FIGS, "a10_failure_modes.png"), dpi=130); plt.close(fig)

# ---------- Figure 3: thinking effect (length cost vs accuracy gain) ----------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
# Panel A: mean output tokens off vs on
x = np.arange(len(FMAP))
off = [toklen[(m, "off")] for m in FMAP.values()]
on = [toklen[(m, "on")] for m in FMAP.values()]
ax1.bar(x - 0.18, off, 0.36, label="thinking off", color="#1f77b4")
ax1.bar(x + 0.18, on, 0.36, label="thinking on", color="#d62728")
for xi, (o, n) in enumerate(zip(off, on)):
    ax1.text(xi - 0.18, o + 10, f"{o:.0f}", ha="center", fontsize=8)
    ax1.text(xi + 0.18, n + 10, f"{n:.0f}", ha="center", fontsize=8)
ax1.set_xticks(x); ax1.set_xticklabels(list(FMAP.values()))
ax1.set_ylabel("Mean output tokens"); ax1.set_ylim(0, 700)
ax1.set_title("Thinking mode ~5x longer outputs")
ax1.legend(fontsize=8); ax1.grid(axis="y", alpha=0.3)
# Panel B: accuracy delta (on - off) per cat per model
x = np.arange(len(CATS))
w = 0.36
for i, m in enumerate(FMAP.values()):
    delta = [acc[(m, "on")][cat] - acc[(m, "off")][cat] for cat in CATS]
    bars = ax2.bar(x + (i - 0.5) * w, delta, w, label=m, color=["#2ca02c", "#9467bd"][i])
    for b, v in zip(bars, delta):
        ax2.text(b.get_x() + b.get_width() / 2, v + (0.02 if v >= 0 else -0.05), f"{v:+.2f}",
                 ha="center", fontsize=8)
ax2.axhline(0, color="black", lw=0.8)
ax2.set_xticks(x); ax2.set_xticklabels(CATS)
ax2.set_ylabel("Accuracy change (on − off)"); ax2.set_ylim(-0.2, 1.0)
ax2.set_title("Thinking fixes instruction-following (Eq/Grav) but not Roman")
ax2.legend(fontsize=8); ax2.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(FIGS, "a10_thinking_effect.png"), dpi=130); plt.close(fig)

# ---------- summary table ----------
print("=== A10 summary (acc | correct/60 | format_violation) ===")
for c in CONFIGS:
    m, th = c
    tot = sum(vcount[c].values())
    print(f"{m} thinking={th:3}: acc " + " ".join(f"{cat}={acc[c][cat]:.2f}" for cat in CATS)
          + f" | correct={vcount[c]['correct']}/{tot} fmtviol={vcount[c]['format_violation']} "
          + f"loop={vcount[c]['loop']} trunc={vcount[c]['truncated']} wrong={vcount[c]['wrong_answer']}")
print("figs written:", sorted(os.listdir(FIGS)))