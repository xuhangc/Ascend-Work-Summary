# -*- coding: utf-8 -*-
# A05 GRPO figures. Reads 数据/a05_*.json -> 图表/*.png. English labels (font-safe).
import json, glob, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "数据")
FIGS = os.path.join(ROOT, "图表")
os.makedirs(FIGS, exist_ok=True)

runs = {}
for f in glob.glob(os.path.join(DATA, "a05_*.json")):
    runs[os.path.basename(f)[:-5]] = json.load(open(f))

def g(t):
    return runs[t]

# ---- Fig 1: group-size ablation (G2 / G4=base / G8) ----
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
tags = ["a05_G2", "a05_base", "a05_G8"]
labels = ["G=2", "G=4 (base)", "G=8"]
cols = ["#9ecae1", "#4292c6", "#08519c"]
accs = [g(t)["eval_greedy_acc"] for t in tags]
ax = axes[0]
bars = ax.bar(labels, accs, color=cols)
ax.set_ylabel("held-out greedy acc"); ax.set_title("GRPO group size -> accuracy")
ax.set_ylim(0, 0.78)
for b, a in zip(bars, accs):
    ax.text(b.get_x() + b.get_width() / 2, a + 0.015, f"{a:.3f}", ha="center")
ax = axes[1]
for t, c in zip(tags, cols):
    ax.plot(g(t)["reward_curve"], label=f"G={g(t)['G']}", color=c, marker="o")
ax.set_xlabel("iteration"); ax.set_ylabel("mean reward"); ax.set_title("training reward by group size")
ax.legend(); ax.set_ylim(0, 0.7)
plt.tight_layout(); plt.savefig(os.path.join(FIGS, "a05_group_size.png"), dpi=130); plt.close()

# ---- Fig 2: KL-penalty ablation (0 / 0.04=base / 0.1) ----
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
tags = ["a05_kl000", "a05_base", "a05_kl010"]
labels = ["0", "0.04 (base)", "0.1"]
cols = ["#08519c", "#4292c6", "#9ecae1"]
accs = [g(t)["eval_greedy_acc"] for t in tags]
ax = axes[0]
bars = ax.bar(labels, accs, color=cols)
ax.set_ylabel("held-out greedy acc"); ax.set_title("KL penalty -> accuracy"); ax.set_xlabel("beta_kl")
ax.set_ylim(0, 0.78)
for b, a in zip(bars, accs):
    ax.text(b.get_x() + b.get_width() / 2, a + 0.015, f"{a:.3f}", ha="center")
ax = axes[1]
for t, c in zip(tags, cols):
    ax.plot(g(t)["kl_curve"], label=f"beta_kl={g(t)['kl_coef']}", color=c, marker="o")
ax.set_xlabel("iteration"); ax.set_ylabel("KL(k3)"); ax.set_title("KL divergence by penalty coef")
ax.legend()
plt.tight_layout(); plt.savefig(os.path.join(FIGS, "a05_kl_ablation.png"), dpi=130); plt.close()

# ---- Fig 3: DDP scaling (single vs 2-card) ----
fig, axes = plt.subplots(1, 3, figsize=(13, 4.0))
s, d = g("a05_base"), g("a05_ddp")
names = ["single (1 NPU)", "DDP (2 NPU)"]
bc = ["#4292c6", "#08519c"]
for ax, key, ttl, fmt in [
    (axes[0], "train_s", "wall time: no DDP speedup", "{:.0f}s"),
    (axes[1], "eval_greedy_acc", "accuracy unchanged", "{:.3f}"),
    (axes[2], "peak_alloc_GB", "HBM per rank (GB)", "{:.1f}"),
]:
    vals = [s[key], d[key]]
    bars = ax.bar(names, vals, color=bc)
    ax.set_title(ttl)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + max(vals) * 0.02, fmt.format(v), ha="center")
axes[0].set_ylabel("train time (s)"); axes[1].set_ylabel("held-out greedy acc"); axes[2].set_ylabel("peak alloc (GB)")
plt.suptitle("GRPO DDP: rollout-generation-bound, 2 cards give ~1x", y=1.03)
plt.tight_layout(); plt.savefig(os.path.join(FIGS, "a05_ddp.png"), dpi=130, bbox_inches="tight"); plt.close()

# ---- Fig 4: all reward curves overlaid ----
fig, ax = plt.subplots(figsize=(8, 4.6))
order = ["a05_G2", "a05_base", "a05_G8", "a05_kl000", "a05_kl010", "a05_ddp"]
lbl = {"a05_G2": "G2", "a05_base": "base(G4,kl.04)", "a05_G8": "G8",
       "a05_kl000": "kl=0", "a05_kl010": "kl=0.1", "a05_ddp": "DDP"}
cols = plt.cm.viridis([i / (len(order) - 1) for i in range(len(order))])
for t, c in zip(order, cols):
    if t in runs:
        ax.plot(runs[t]["reward_curve"], label=lbl[t], color=c, marker="o", ms=4)
ax.set_xlabel("iteration"); ax.set_ylabel("mean reward"); ax.set_title("GRPO training reward across configs")
ax.legend(fontsize=9); ax.set_ylim(0, 0.7)
plt.tight_layout(); plt.savefig(os.path.join(FIGS, "a05_reward_curves.png"), dpi=130); plt.close()

# ---- summary table ----
print("=== A05 summary ===")
print(f"{'tag':12} {'G':>2} {'kl':>5} {'ddp':>5} {'acc':>6} {'train_s':>8} {'peakGB':>7}")
for t in order + ["a05_smoke"]:
    if t in runs:
        r = runs[t]
        print(f"{t:12} {r['G']:>2} {r['kl_coef']:>5} {str(r['ddp']):>5} "
              f"{r['eval_greedy_acc']:>6.3f} {r['train_s']:>8.1f} {r['peak_alloc_GB']:>7.2f}")
print("figures written to", FIGS)