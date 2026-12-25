"""A03 figures: LoRA rank sweep, target-set ablation, DDP scaling, loss curves.
Reads results JSON from A03/数据, writes PNG to A03/图表. English labels (font-safe)."""
import os, json, glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # 代码/ 位于 A03_LoRA微调Qwen3-8B/ 内
DATA = os.path.join(ROOT, "数据")
FIGS = os.path.join(ROOT, "图表")
os.makedirs(FIGS, exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "font.size": 9})

# ---- load all runs ----
runs = {}
for p in sorted(glob.glob(os.path.join(DATA, "a03_*.json"))):
    with open(p) as f:
        d = json.load(f)
    runs[d["tag"]] = d

def get(tag, key, default=None):
    return runs.get(tag, {}).get(key, default)

print("loaded runs:", sorted(runs.keys()))

# ---- 1. rank sweep (targets=q,k,v,o) ----
ranks = [4, 8, 16, 32]
fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4))
rv = [(r, get(f"a03_r{r}_qkvo", "eval_loss"), get(f"a03_r{r}_qkvo", "trainable"),
       get(f"a03_r{r}_qkvo", "peak_alloc_GB")) for r in ranks]
rs = [x[0] for x in rv if x[1] is not None]
els = [x[1] for x in rv if x[1] is not None]
tps = [x[2] / 1e6 for x in rv if x[1] is not None]
mems = [x[3] for x in rv if x[1] is not None]
axes[0].plot(rs, els, "o-", color="#4C72B0", label="eval loss")
axes[0].set_xlabel("LoRA rank r"); axes[0].set_ylabel("held-out eval loss")
axes[0].set_title("A03: rank vs quality (targets=q,k,v,o)")
axes[0].set_xticks(ranks); axes[0].grid(alpha=0.3)
ax2 = axes[0].twinx()
ax2.plot(rs, tps, "s--", color="#DD8452", label="trainable (M)")
ax2.set_ylabel("trainable params (M)", color="#DD8452")
ax2.tick_params(axis="y", labelcolor="#DD8452")
for r, e in zip(rs, els):
    axes[0].text(r, e, f"{e:.3f}", ha="center", va="bottom", fontsize=8)
axes[1].bar([str(r) for r in rs], mems, color="#55A868")
axes[1].set_xlabel("LoRA rank r"); axes[1].set_ylabel("peak HBM alloc (GB)")
axes[1].set_title("A03: rank vs memory")
axes[1].axhline(64, color="gray", ls="--", lw=0.8)
axes[1].text(0.0, 64.6, "64GB", fontsize=7, color="gray")
for i, m in enumerate(mems):
    axes[1].text(i, m + 0.3, f"{m:.1f}", ha="center", fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "a03_rank_sweep.png"))
plt.close(fig)

# ---- 2. target-set ablation (r=8) ----
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3))
sets = [("q,v", "a03_r8_qv"), ("q,k,v,o", "a03_r8_qkvo"), ("all linear", "a03_r8_all")]
names = [s[0] for s in sets if get(s[1], "eval_loss") is not None]
tags = [s[1] for s in sets if get(s[1], "eval_loss") is not None]
els = [get(t, "eval_loss") for t in tags]
tps = [get(t, "trainable") / 1e6 for t in tags]
mems = [get(t, "peak_alloc_GB") for t in tags]
axes[0].bar(names, els, color="#4C72B0")
axes[0].set_ylabel("held-out eval loss"); axes[0].set_title("quality vs target set")
for i, e in enumerate(els): axes[0].text(i, e, f"{e:.3f}", ha="center", va="bottom", fontsize=8)
axes[1].bar(names, tps, color="#DD8452")
axes[1].set_ylabel("trainable params (M)"); axes[1].set_title("trainable vs target set")
for i, e in enumerate(tps): axes[1].text(i, e, f"{e:.1f}", ha="center", va="bottom", fontsize=8)
axes[2].bar(names, mems, color="#55A868")
axes[2].set_ylabel("peak HBM alloc (GB)"); axes[2].set_title("memory vs target set")
axes[2].axhline(64, color="gray", ls="--", lw=0.8)
for i, e in enumerate(mems): axes[2].text(i, e + 0.3, f"{e:.1f}", ha="center", fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "a03_targets_ablation.png"))
plt.close(fig)

# ---- 3. DDP scaling ----
fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.3))
single_tps = get("a03_r8_qkvo", "tok_per_s") * get("a03_r8_qkvo", "world", 1)
ddp_tps = get("a03_r8_qkvo_ddp", "tok_per_s") * get("a03_r8_qkvo_ddp", "world", 1)
single_s = get("a03_r8_qkvo", "train_s")
ddp_s = get("a03_r8_qkvo_ddp", "train_s")
if single_tps and ddp_tps:
    axes[0].bar(["single\nNPU", "DDP\n2-NPU"], [single_tps, ddp_tps], color=["#4C72B0", "#55A868"])
    axes[0].set_ylabel("global tok/s"); axes[0].set_title(f"throughput (speedup {ddp_tps/single_tps:.2f}x)")
    for i, v in enumerate([single_tps, ddp_tps]): axes[0].text(i, v, f"{v:.0f}", ha="center", va="bottom", fontsize=8)
if single_s and ddp_s:
    axes[1].bar(["single\nNPU", "DDP\n2-NPU"], [single_s, ddp_s], color=["#4C72B0", "#55A868"])
    axes[1].set_ylabel("wall time (s)"); axes[1].set_title("train wall time")
    for i, v in enumerate([single_s, ddp_s]): axes[1].text(i, v, f"{v:.0f}", ha="center", va="bottom", fontsize=8)
se = get("a03_r8_qkvo", "eval_loss"); de = get("a03_r8_qkvo_ddp", "eval_loss")
if se and de:
    axes[2].bar(["single", "DDP"], [se, de], color=["#4C72B0", "#55A868"])
    axes[2].set_ylabel("held-out eval loss"); axes[2].set_title("quality (DDP global batch=8 vs 4)")
    for i, v in enumerate([se, de]): axes[2].text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "a03_ddp_scaling.png"))
plt.close(fig)

# ---- 4. loss curves (single-card runs) ----
fig, ax = plt.subplots(figsize=(7.2, 3.6))
curve_tags = [("r=4", "a03_r4_qkvo", "#C44E52"), ("r=8", "a03_r8_qkvo", "#4C72B0"),
              ("r=16", "a03_r16_qkvo", "#55A868"), ("r=32", "a03_r32_qkvo", "#DD8452"),
              ("q,v", "a03_r8_qv", "#8172B3"), ("all", "a03_r8_all", "#937860")]
for label, tag, c in curve_tags:
    ls = get(tag, "losses")
    if not ls: continue
    # simple moving average (window 5) for readability
    w = 5; sm = [sum(ls[max(0, i-w+1):i+1]) / len(ls[max(0, i-w+1):i+1]) for i in range(len(ls))]
    ax.plot(sm, label=label, color=c, lw=1.6)
ax.set_xlabel("optimizer step"); ax.set_ylabel("train loss (MA-5)")
ax.set_title("A03: training loss curves")
ax.legend(fontsize=8); ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "a03_loss_curves.png"))
plt.close(fig)

# ---- summary table ----
print("\n=== A03 summary ===")
hdr = f"{'tag':22s} {'r':>3s} {'targets':10s} {'ddp':>3s} {'trainable':>10s} {'eval_loss':>9s} {'peakGB':>7s} {'tok/s':>6s} {'train_s':>7s}"
print(hdr)
for tag, d in sorted(runs.items()):
    print(f"{tag:22s} {d.get('r','-'):>3} {','.join(d.get('targets',[]))[:10]:10s} "
          f"{str(d.get('ddp',False)):>3} {d.get('trainable',0):>10} {d.get('eval_loss',0):>9} "
          f"{d.get('peak_alloc_GB',0):>7} {d.get('tok_per_s',0):>6} {d.get('train_s',0):>7}")
print("\nA03 figures written to", FIGS)
