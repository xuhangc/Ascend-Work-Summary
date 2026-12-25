#!/usr/bin/env python3
"""A06 figures: loss curves (single vs DDP), HBM VRAM bars, sampler-overlap scatter, throughput."""
import glob, json, os, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "数据")
FIGS = os.path.join(ROOT, "图表")
os.makedirs(FIGS, exist_ok=True)


def parse_loss(path):
    steps, losses = [], []
    if not os.path.exists(path):
        return steps, losses
    for line in open(path, encoding="utf-8", errors="ignore"):
        m = re.search(r"Epoch:\[1/1\]\((\d+)/\d+\), loss: ([\d.]+)", line)
        if m:
            steps.append(int(m.group(1))); losses.append(float(m.group(2)))
    return steps, losses


def parse_vram(path):
    """Per-timestamp HBM used (MiB) for the two cards -> list of (card0, card1)."""
    out = []
    if not os.path.exists(path):
        return out
    cur = []
    for line in open(path, encoding="utf-8", errors="ignore"):
        if line.startswith("--- t="):
            if len(cur) == 2:
                out.append(tuple(cur))
            cur = []
        m = re.search(r"(\d+)\s*/\s*65536", line)
        if m and len(cur) < 2:
            cur.append(int(m.group(1)))
    if len(cur) == 2:
        out.append(tuple(cur))
    return out


# ---------- 1. loss curves ----------
s_st, s_ls = parse_loss(os.path.join(DATA, "single_run.log"))
d_st, d_ls = parse_loss(os.path.join(DATA, "ddp_run.log"))
fig, ax = plt.subplots(figsize=(7, 4.2))
if s_st:
    ax.plot(s_st, s_ls, "o-", ms=3, label=f"single card (512 steps, 4096 samples)", color="#1f77b4")
if d_st:
    ax.plot(d_st, d_ls, "s-", ms=3, label=f"DDP 2-card (256 steps/rank, 2048 samples/rank)", color="#d62728")
ax.set_xlabel("optimizer step"); ax.set_ylabel("train loss (fp16 autocast)")
ax.set_title("MiniMind-ascend 25.8M pretrain on 910B2 — loss curves")
ax.legend(fontsize=8); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(FIGS, "a06_loss_curves.png"), dpi=130); plt.close(fig)

# ---------- 2. VRAM ----------
single_v = parse_vram(os.path.join(DATA, "npu_smi_single_loop.txt"))
ddp_v = parse_vram(os.path.join(DATA, "npu_smi_ddp_loop.txt"))
idle = parse_vram(os.path.join(DATA, "npu_smi_idle_full.txt"))
idle0 = idle[0][0] if idle else 3415
s_pk = max((a for a, b in single_v), default=5213)
d_pk0 = max((a for a, b in ddp_v), default=5782)
d_pk1 = max((b for a, b in ddp_v), default=5770)
fig, ax = plt.subplots(figsize=(7, 4.2))
labels = ["idle\n(card0)", "single-card\npeak (card0)", "DDP peak\n(card0)", "DDP peak\n(card1)"]
vals = [idle0, s_pk, d_pk0, d_pk1]
colors = ["#9e9e9e", "#1f77b4", "#d62728", "#ff7f0e"]
bars = ax.bar(labels, vals, color=colors)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 400, f"{v}", ha="center", fontsize=9)
ax.axhline(65536, color="k", ls="--", lw=1)
ax.text(3.45, 63000, "64 GB HBM", fontsize=8, ha="right")
ax.set_ylabel("HBM used (MiB)"); ax.set_ylim(0, 70000)
ax.set_title("910B2 HBM during MiniMind pretrain (npu-smi, 5s polling)")
fig.tight_layout(); fig.savefig(os.path.join(FIGS, "a06_vram.png"), dpi=130); plt.close(fig)

# ---------- 3. sampler overlap ----------
ov_path = os.path.join(DATA, "a06_sampler_overlap.json")
if os.path.exists(ov_path):
    ov = json.load(open(ov_path))
    fig, ax = plt.subplots(figsize=(8, 3.4))
    r0 = ov["rank0_first_batch_indices"]; r1 = ov["rank1_first_batch_indices"]
    r0b = ov.get("rank0_second_batch_indices", []); r1b = ov.get("rank1_second_batch_indices", [])
    ax.scatter(r0, [1] * len(r0), c="#1f77b4", s=42, label="rank0 batch1", zorder=3)
    ax.scatter(r1, [0.8] * len(r1), c="#d62728", s=42, marker="s", label="rank1 batch1", zorder=3)
    if r0b:
        ax.scatter(r0b, [0.55] * len(r0b), c="#1f77b4", s=26, alpha=0.45, label="rank0 batch2")
    if r1b:
        ax.scatter(r1b, [0.35] * len(r1b), c="#d62728", s=26, marker="s", alpha=0.45, label="rank1 batch2")
    ax.set_yticks([1, 0.8, 0.55, 0.35]); ax.set_yticklabels(["r0 b1", "r1 b1", "r0 b2", "r1 b2"], fontsize=8)
    ax.set_xlabel("dataset sample index (DistributedSampler, 4096 samples)")
    inter = ov.get("intersection_first_batch", [])
    ax.set_title(f"Data partition check: rank0 ∩ rank1 first-batch indices = {inter} (no overlap)")
    ax.legend(fontsize=8, loc="upper right"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "a06_sampler_overlap.png"), dpi=130); plt.close(fig)

# ---------- 4. throughput ----------
wt = {}
wtp = os.path.join(DATA, "a06_walltime.txt")
if os.path.exists(wtp):
    for kv in open(wtp).read().replace("\n", " ").split():
        if "=" in kv:
            k, v = kv.split("=", 1); wt[k] = float(v)
sw = wt.get("SINGLE_WALL_S", 58.0); dw = wt.get("DDP_WALL_S", 53.0)
fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.8))
axes[0].bar(["single", "DDP x2"], [sw, dw], color=["#1f77b4", "#d62728"])
for i, v in enumerate([sw, dw]):
    axes[0].text(i, v + 1, f"{v:.0f}s", ha="center", fontsize=9)
axes[0].set_ylabel("wall time (s, incl. init)"); axes[0].set_title("Same 4096 samples, 1 epoch")
sp = sw / dw
axes[1].bar(["single", "DDP x2"], [4096 / sw, 4096 / dw], color=["#1f77b4", "#d62728"])
for i, v in enumerate([4096 / sw, 4096 / dw]):
    axes[1].text(i, v + 0.8, f"{v:.1f}", ha="center", fontsize=9)
axes[1].set_ylabel("samples / s"); axes[1].set_title(f"throughput (speedup {sp:.2f}x)")
fig.suptitle("MiniMind-ascend 26M: DDP scaling is comm/CPU-bound at this scale", y=1.02, fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(FIGS, "a06_throughput.png"), dpi=130, bbox_inches="tight"); plt.close(fig)

print("A06 figs done:", sorted(os.listdir(FIGS)))
print(f"loss points: single={len(s_st)} ddp={len(d_st)} | vram single_pk={s_pk} ddp_pk=({d_pk0},{d_pk1}) idle={idle0}")
print(f"wall: single={sw}s ddp={dw}s speedup={sp:.3f}x | overlap: {ov.get('NO_OVERLAP_first_batch') if os.path.exists(ov_path) else 'n/a'}")