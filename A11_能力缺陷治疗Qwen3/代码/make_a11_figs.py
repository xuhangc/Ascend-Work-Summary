# -*- coding: utf-8 -*-
"""A11 出图: 治疗前后对照(基线 / +SFT / +GRPO), 读 数据/a11_*_summary.json。
三张图: ①三类正确率 ②失败模式分布 ③输出长度(缩短目标)。English labels 防字体问题。"""
import json, glob, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "数据")
FIGS = os.path.join(ROOT, "图表")
os.makedirs(FIGS, exist_ok=True)

CATS = ["Equation", "Roman", "Gravity"]
TAGS = ["a11_base", "a11_sft", "a11_grpo"]
LABELS = {"a11_base": "Base (A10)", "a11_sft": "+ SFT", "a11_grpo": "+ GRPO"}
COLORS = {"a11_base": "#888888", "a11_sft": "#4C72B0", "a11_grpo": "#DD8452"}

summ = {}
for f in sorted(glob.glob(os.path.join(DATA, "a11_*_summary.json"))):
    tag = os.path.basename(f)[len("a11_"):-len("_summary.json")]
    try:
        summ[tag] = json.load(open(f, encoding="utf-8"))
    except Exception as e:
        print("skip %s: %s" % (f, e))
tags = [t for t in TAGS if t in summ]
if not tags:
    raise SystemExit("no a11_*_summary.json found in %s" % DATA)

def get(tag, mode, cat, field):
    return summ[tag].get("%s|%s|%s" % (tag, mode, cat), {}).get(field, 0)

# ---------- 图1: 三类正确率(thinking-off) ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axes[0]
w = 0.26
x = np.arange(len(CATS))
for i, tag in enumerate(tags):
    accs = [get(tag, "off", c, "acc") for c in CATS]
    b = ax.bar(x + (i - (len(tags) - 1) / 2) * w, accs, w, label=LABELS.get(tag, tag), color=COLORS.get(tag))
    ax.bar_label(b, fmt="%.2f", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(CATS)
ax.set_ylabel("accuracy (thinking-off)"); ax.set_ylim(0, 1.05)
ax.set_title("Per-task accuracy after treatment"); ax.legend(fontsize=8)
# 右: 总正确/60
ax = axes[1]
tot = [sum(get(tag, "off", c, "correct") for c in CATS) for tag in tags]
b = ax.bar([LABELS.get(t, t) for t in tags], tot, color=[COLORS.get(t) for t in tags])
ax.bar_label(b, fmt="%d/60", fontsize=9)
ax.set_ylabel("total correct / 60 (thinking-off)"); ax.set_ylim(0, 66)
ax.set_title("Overall correct count (n=60 probes)")
fig.suptitle("A11 defect treatment — accuracy (Qwen3-0.6B, thinking-off)", fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(os.path.join(FIGS, "a11_treatment_effect.png"), dpi=130)
plt.close(fig)

# ---------- 图2: 失败模式分布(thinking-off, 总 60) ----------
MODES = ["correct", "format_violation", "wrong_answer", "loop", "truncated"]
MCOLOR = {"correct": "#55A868", "format_violation": "#C44E52", "wrong_answer": "#DD8452",
          "loop": "#8172B2", "truncated": "#937860"}
fig, ax = plt.subplots(figsize=(8.5, 4.4))
bottom = np.zeros(len(tags))
for m in MODES:
    vals = np.array([sum(get(tag, "off", c, m) for c in CATS) for tag in tags], dtype=float)
    ax.bar([LABELS.get(t, t) for t in tags], vals, 0.55, bottom=bottom, label=m, color=MCOLOR[m])
    for i, v in enumerate(vals):
        if v >= 3:
            ax.text(i, bottom[i] + v / 2, "%d" % int(v), ha="center", va="center", fontsize=8, color="white")
    bottom += vals
ax.set_ylabel("count (n=60, thinking-off)"); ax.set_title("A11 failure-mode distribution before/after treatment")
ax.legend(fontsize=8, ncol=3); ax.set_ylim(0, 64)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "a11_failure_modes.png"), dpi=130)
plt.close(fig)

# ---------- 图3: 输出长度(缩短目标) ----------
fig, ax = plt.subplots(figsize=(8.5, 4.4))
w = 0.36
x = np.arange(len(tags))
off_len = [np.mean([get(tag, "off", c, "mean_out_tokens") for c in CATS]) for tag in tags]
on_len = [np.mean([get(tag, "on", c, "mean_out_tokens") for c in CATS]) for tag in tags]
b1 = ax.bar(x - w / 2, off_len, w, label="thinking-off", color="#4C72B0")
b2 = ax.bar(x + w / 2, on_len, w, label="thinking-on", color="#C44E52")
ax.bar_label(b1, fmt="%.0f", fontsize=8); ax.bar_label(b2, fmt="%.0f", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels([LABELS.get(t, t) for t in tags])
ax.set_ylabel("mean output tokens (avg over 3 tasks)")
ax.set_title("A11 output length — shorter without losing accuracy")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "a11_output_length.png"), dpi=130)
plt.close(fig)

# ---------- 控制台 summary ----------
print("%-12s %-8s %8s %8s %8s %8s %10s" % ("tag", "mode", "Equation", "Roman", "Gravity", "tot/60", "mean_out"))
for tag in tags:
    for mode in ("off", "on"):
        accs = [get(tag, mode, c, "acc") for c in CATS]
        tot = sum(get(tag, mode, c, "correct") for c in CATS)
        ml = np.mean([get(tag, mode, c, "mean_out_tokens") for c in CATS])
        print("%-12s %-8s %8.2f %8.2f %8.2f %8d %10.0f" % (tag, mode, accs[0], accs[1], accs[2], tot, ml))
print("FIGS ->", FIGS)