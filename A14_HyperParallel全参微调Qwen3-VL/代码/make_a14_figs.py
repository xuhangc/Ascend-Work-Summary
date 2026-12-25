#!/usr/bin/env python3
"""A14 figures: loss curves, peak HBM, step time/throughput, HCCL comm — 4 backends."""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "数据")
FIGS = os.path.join(ROOT, "图表")
os.makedirs(FIGS, exist_ok=True)

TAGS = [("single_1card", "single (none)", "#2ca02c"),
        ("ddp_2card", "DDP x2", "#1f77b4"),
        ("fsdp1_2card", "torch FSDP1 x2", "#ff7f0e"),
        ("hp_2card", "HyperParallel x2", "#d62728")]
runs = {}
for tag, _, _ in TAGS:
    p = os.path.join(DATA, f"a14_{tag}.json")
    if os.path.exists(p):
        runs[tag] = json.load(open(p))

def g(tag, key, default=None):
    r = runs.get(tag)
    return r.get(key, default) if r else default

# ---------- 1. loss curves ----------
fig, ax = plt.subplots(figsize=(7.5, 4.2))
for tag, label, c in TAGS:
    r = runs.get(tag)
    if not r:
        continue
    ps = r.get("per_step", [])
    ax.plot([p["step"] for p in ps], [p["loss"] for p in ps], "-", ms=2.5, color=c, label=label)
eb = g("single_1card", "eval_loss_before"); ea = g("single_1card", "eval_loss_after")
if eb is not None:
    ax.axhline(eb, color="gray", ls=":", lw=1)
    ax.text(1, eb * 1.05, f"eval(before)={eb:.2f}", fontsize=8, color="gray")
if ea is not None:
    ax.axhline(ea, color="black", ls=":", lw=1)
    ax.text(1, ea * 1.6 + 0.05, f"eval(after)={ea:.4f}", fontsize=8)
ax.set_yscale("log")
ax.set_xlabel("step (bs=1, 80 steps, lr=2e-5)"); ax.set_ylabel("train loss (log)")
ax.set_title("Qwen3-VL-4B full-param SFT on 910B2 — loss curves by backend")
ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both")
fig.tight_layout(); fig.savefig(os.path.join(FIGS, "a14_loss_curves.png"), dpi=130); plt.close(fig)

# ---------- 2. peak memory ----------
fig, ax = plt.subplots(figsize=(7.5, 4.2))
labels, vals, cols = [], [], []
for tag, label, c in TAGS:
    if tag not in runs:
        continue
    labels.append(label); vals.append(g(tag, "peak_alloc_GB")); cols.append(c)
bars = ax.bar(labels, vals, color=cols)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}", ha="center", fontsize=9)
load = g("single_1card", "peak_after_load_GB")
if load:
    ax.axhline(load, color="k", ls="--", lw=1)
    ax.text(3.4, load + 0.8, f"weights only after load = {load:.1f}GB", fontsize=8, ha="right")
ax.axhline(64, color="red", ls="--", lw=1.2)
ax.text(3.4, 61.5, "64 GB HBM", fontsize=8, color="red", ha="right")
ax.set_ylabel("peak HBM allocated (GB)"); ax.set_ylim(0, 70)
ax.set_title("Peak HBM — 4.44B full-param training (bf16 weights+grads+AdamW)")
fig.tight_layout(); fig.savefig(os.path.join(FIGS, "a14_peak_memory.png"), dpi=130); plt.close(fig)

# ---------- 3. step time & throughput ----------
fig, axes = plt.subplots(1, 2, figsize=(9.5, 4))
tags3 = [t for t, _, _ in TAGS if t in runs]
labels3 = [l for t, l, _ in TAGS if t in runs]
cols3 = [c for t, _, c in TAGS if t in runs]
st = [g(t, "avg_step_s") for t in tags3]
axes[0].bar(labels3, st, color=cols3)
for i, v in enumerate(st):
    axes[0].text(i, v + 0.012, f"{v:.3f}s", ha="center", fontsize=8)
base = st[0] if st else 1
axes[0].set_ylabel("avg step time (s)"); axes[0].set_ylim(0, max(st) * 1.25)
axes[0].set_title("Step time (lower=better)")
tf = [g(t, "achieved_TFLOPS") for t in tags3]
axes[1].bar(labels3, tf, color=cols3)
for i, v in enumerate(tf):
    axes[1].text(i, v + 0.08, f"{v:.1f}", ha="center", fontsize=8)
axes[1].set_ylabel("achieved TFLOPS")
axes[1].set_title("Achieved TFLOPS (bs=1, short seq)")
for ax_ in axes:
    ax_.tick_params(axis="x", labelsize=8)
fig.tight_layout(); fig.savefig(os.path.join(FIGS, "a14_speed.png"), dpi=130); plt.close(fig)

# ---------- 4. HCCL comm ----------
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
cb = {}
for t in tags3:
    b = g(t, "comm_bench") or {}
    if b:
        cb[t] = b
if cb:
    tl = [l for t, l, _ in TAGS if t in cb]
    cl = [c for t, _, c in TAGS if t in cb]
    ag = [cb[t].get("all_gather_GBps", 0) for t in cb]
    ar = [cb[t].get("all_reduce_GBps", 0) for t in cb]
    x = range(len(tl)); w = 0.38
    axes[0].bar([i - w/2 for i in x], ag, w, label="all_gather", color="#1f77b4")
    axes[0].bar([i + w/2 for i in x], ar, w, label="all_reduce", color="#d62728")
    axes[0].set_xticks(list(x)); axes[0].set_xticklabels(tl, fontsize=8)
    axes[0].set_ylabel("bandwidth (GB/s)"); axes[0].legend(fontsize=8)
    axes[0].set_title("HCCL benchmark (2x910B2, 100MB msg)")
ce = g("ddp_2card", "comm_estimate") or {}
if ce:
    keys = ["recv_per_step_GB", "est_comm_s_per_step", "step_s", "comm_share_est"]
    vals4 = [ce.get(k, 0) for k in keys]
    axes[1].barh(keys, vals4, color="#9467bd")
    for i, v in enumerate(vals4):
        axes[1].text(v + max(vals4)*0.02, i, f"{v:.3g}", va="center", fontsize=8)
    axes[1].set_title("DDP comm cost estimate (naive, no overlap)")
    axes[1].tick_params(labelsize=8)
fig.tight_layout(); fig.savefig(os.path.join(FIGS, "a14_comm.png"), dpi=130); plt.close(fig)

print("A14 figs done:", sorted(os.listdir(FIGS)))
for t in runs:
    print(f"  {t}: step={g(t,'avg_step_s')}s peak={g(t,'peak_alloc_GB')}GB eval {g(t,'eval_loss_before')}->{g(t,'eval_loss_after')} oom={g(t,'oom')}")