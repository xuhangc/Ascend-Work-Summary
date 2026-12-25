# -*- coding: utf-8 -*-
# A04 DPO 图表: 读 数据/a04_*.json → 图表/*.png (English labels, font-safe)
import os, json, glob
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "数据")
FIGS = os.path.join(ROOT, "图表")
os.makedirs(FIGS, exist_ok=True)

runs = {}
for f in sorted(glob.glob(os.path.join(DATA, "a04_*.json"))):
    try:
        d = json.load(open(f))
        runs[d.get("tag", os.path.basename(f)[:-5])] = d
    except Exception as e:
        print("skip", f, e)
print("loaded runs:", sorted(runs.keys()))
if not runs:
    raise SystemExit("no a04_*.json in 数据/")

def g(tag, key, default=0.0):
    return runs.get(tag, {}).get(key, default)

# ---- 1. β sweep: eval_reward_acc + margin ----
betas = [("0.01", "a04_beta001"), ("0.05", "a04_beta005"), ("0.1", "a04_base_v1"), ("0.3", "a04_beta03")]
bt = [(b, t) for b, t in betas if t in runs]
if bt:
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    xs = [b for b, _ in bt]
    acc = [g(t, "eval_reward_acc") for _, t in bt]
    mar = [g(t, "eval_reward_margin") for _, t in bt]
    ax[0].plot(xs, acc, "o-", color="#1f77b4")
    ax[0].set_title("DPO eval reward_acc vs beta"); ax[0].set_xlabel("beta"); ax[0].set_ylabel("eval reward_acc")
    ax[0].set_ylim(0, 1); ax[0].grid(alpha=0.3)
    ax[1].plot(xs, mar, "s-", color="#d62728")
    ax[1].set_title("DPO eval reward margin vs beta"); ax[1].set_xlabel("beta"); ax[1].set_ylabel("eval reward margin")
    ax[1].axhline(0, color="gray", lw=0.8); ax[1].grid(alpha=0.3)
    fig.suptitle("A04 beta ablation (Qwen3-8B DPO, v1, LoRA, 1 NPU)")
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "a04_beta_sweep.png"), dpi=130); plt.close(fig)

# ---- 2. dataset v1 vs v2 ----
dv = [(lab, t) for lab, t in [("v1", "a04_base_v1"), ("v2", "a04_v2")] if t in runs]
if len(dv) == 2:
    fig, ax = plt.subplots(1, 2, figsize=(9, 4))
    labs = [l for l, _ in dv]
    acc = [g(t, "eval_reward_acc") for _, t in dv]
    ntr = [g(t, "n_train") for _, t in dv]
    ax[0].bar(labs, acc, color=["#2ca02c", "#ff7f0e"])
    ax[0].set_title("eval reward_acc: dataset v1 vs v2"); ax[0].set_ylabel("eval reward_acc"); ax[0].set_ylim(0, 1)
    for i, v in enumerate(acc): ax[0].text(i, v + 0.02, f"{v:.3f}", ha="center")
    ax[1].bar(labs, ntr, color=["#2ca02c", "#ff7f0e"])
    ax[1].set_title("training pairs: v1 vs v2"); ax[1].set_ylabel("# pairs")
    for i, v in enumerate(ntr): ax[1].text(i, v + 5, str(int(v)), ha="center")
    fig.suptitle("A04 dataset update effect")
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "a04_dataset.png"), dpi=130); plt.close(fig)

# ---- 3. LoRA vs Full ----
lv = [(lab, t) for lab, t in [("LoRA", "a04_base_v1"), ("Full", "a04_full_ddp")] if t in runs]
if lv:
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    labs = [l for l, _ in lv]
    cols = ["#1f77b4", "#d62728"][:len(lv)]
    for i, (key, title, yl) in enumerate([("eval_reward_acc", "eval reward_acc", "acc"),
                                          ("peak_alloc_GB", "peak HBM (GB)", "GB"),
                                          ("train_s", "train wall-time (s)", "s")]):
        vals = [g(t, key) for _, t in lv]
        ax[i].bar(labs, vals, color=cols)
        ax[i].set_title(title); ax[i].set_ylabel(yl)
        for j, v in enumerate(vals): ax[i].text(j, v, f"{v:.2f}" if v < 100 else f"{v:.0f}", ha="center", va="bottom")
    fig.suptitle("A04 LoRA vs Full (DeepSpeed ZeRO-2, 2 NPU)  [note: Full is DDP 2-NPU]")
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "a04_lora_vs_full.png"), dpi=130); plt.close(fig)

# ---- 4. DDP scaling (single vs dual, LoRA) ----
sv = [(lab, t) for lab, t in [("1 NPU", "a04_base_v1"), ("2 NPU DDP", "a04_lora_ddp")] if t in runs]
if len(sv) == 2:
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    labs = [l for l, _ in sv]
    cols = ["#1f77b4", "#d62728"]
    for i, (key, title, yl) in enumerate([("eval_reward_acc", "eval reward_acc", "acc"),
                                          ("train_s", "train wall-time (s)", "s"),
                                          ("peak_alloc_GB", "peak HBM per NPU (GB)", "GB")]):
        vals = [g(t, key) for _, t in sv]
        ax[i].bar(labs, vals, color=cols)
        ax[i].set_title(title); ax[i].set_ylabel(yl)
        for j, v in enumerate(vals): ax[i].text(j, v, f"{v:.2f}" if v < 100 else f"{v:.0f}", ha="center", va="bottom")
    fig.suptitle("A04 DDP scaling (LoRA r8; note: DDP global batch=gradaccum×2 vs 1)")
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "a04_ddp_scaling.png"), dpi=130); plt.close(fig)

# ---- 5. reward_acc training curves ----
fig, ax = plt.subplots(figsize=(9, 5))
any_curve = False
for tag, d in sorted(runs.items()):
    rc = d.get("reward_acc_curve", [])
    if rc and len(rc) > 1:
        ax.plot(rc, label=tag, lw=1.6); any_curve = True
if any_curve:
    ax.set_title("A04 DPO reward_acc training curves (margin>0 fraction)")
    ax.set_xlabel("optimizer step"); ax.set_ylabel("reward_acc (train batch)")
    ax.set_ylim(0, 1); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "a04_reward_curves.png"), dpi=130)
plt.close(fig)

print("--- A04 summary ---")
print(f"{'tag':<16}{'mode':<6}{'ds':<4}{'beta':<6}{'ddp':<5}{'eval_acc':<9}{'margin':<9}{'peakGB':<8}{'train_s'}")
for tag, d in sorted(runs.items()):
    print(f"{tag:<16}{d.get('mode',''):<6}{d.get('dataset',''):<4}{str(d.get('beta','')):<6}"
          f"{str(d.get('ddp','')):<5}{d.get('eval_reward_acc',0):<9}{d.get('eval_reward_margin',0):<9}"
          f"{d.get('peak_alloc_GB',0):<8}{d.get('train_s',0)}")
print("figures written to", FIGS)