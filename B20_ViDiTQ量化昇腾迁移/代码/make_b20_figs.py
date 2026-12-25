#!/usr/bin/env python3
"""make_b20_figs.py — B20 (ViDiT-Q W8A8 Ascend migration) figures from b20_metrics.json.

Reads 数据/b20_metrics.json -> writes 图表/b20_*.png (4 figures, English labels, Agg backend).
Run locally:  python3 代码/make_b20_figs.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "数据")
FIGS = os.path.join(ROOT, "图表")
os.makedirs(FIGS, exist_ok=True)

with open(os.path.join(DATA, "b20_metrics.json"), encoding="utf-8") as f:
    R = json.load(f)
M = R["modes"]
ROT = R["ablation"]["rotation_off"]
RA = R["rotation_analysis"]
cfg = R["config"]

C_BF16, C_FAKE, C_REAL, C_ROTOFF = "#7f8c8d", "#e67e22", "#27ae60", "#2980b9"
C_ROTBUF, C_OTHER, C_FHT = "#c0392b", "#95a5a6", "#8e44ad"


def short(name):
    return name.replace("blocks.", "b").replace("outp", "out")


labels = ["bf16", "fake", "real", "real\nno-rot"]
colors = [C_BF16, C_FAKE, C_REAL, C_ROTOFF]
runs = [M["bf16"], M["fake"], M["real"], ROT]

# ---------------- Fig 1: mode comparison (2x2) ----------------
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
fig.suptitle("B20 ViDiT-Q W8A8 on Ascend 910B2 — mode comparison\n"
             f"synthetic DiT stack (C={cfg['C']}, {cfg['blocks']} blocks, seq={cfg['seq']}, "
             f"{R['model']['params_M']}M params, alpha={cfg['alpha']})", fontsize=12)

ax = axes[0][0]
rel = [r["e2e_rel_l2"] for r in runs]
bars = ax.bar(labels, rel, color=colors)
ax.set_title("End-to-end relative-L2 error (vs bf16, held-out input)")
ax.set_ylabel("rel-L2")
for b, v in zip(bars, rel):
    ax.text(b.get_x() + b.get_width() / 2, v + 1e-4, f"{v:.2e}" if v > 0 else "baseline",
            ha="center", fontsize=8)

ax = axes[0][1]
lat = [r["latency_ms"] for r in runs]
bars = ax.bar(labels, lat, color=colors)
ax.set_title("Forward latency (ms/iter, NPU, batch=2)")
ax.set_ylabel("ms")
for b, v in zip(bars, lat):
    ax.text(b.get_x() + b.get_width() / 2, v * 1.01, f"{v:.2f}", ha="center", fontsize=8)

ax = axes[1][0]
wb = [r["weight_MB"] for r in runs]
bars = ax.bar(labels, wb, color=colors)
ax.set_title("NPU-resident weight bytes (fp weights offloaded for fake/real)")
ax.set_ylabel("MB")
for b, v in zip(bars, wb):
    ax.text(b.get_x() + b.get_width() / 2, v * 1.01, f"{v:.1f}", ha="center", fontsize=8)

ax = axes[1][1]
pk = [r["peak_hbm_GB"] for r in runs]
bars = ax.bar(labels, pk, color=colors)
ax.set_title("Peak HBM during forward (GB)")
ax.set_ylabel("GB")
for b, v in zip(bars, pk):
    ax.text(b.get_x() + b.get_width() / 2, v * 1.01, f"{v:.3f}", ha="center", fontsize=8)

fig.tight_layout(rect=[0, 0, 1, 0.92])
fig.savefig(os.path.join(FIGS, "b20_mode_comparison.png"), dpi=130)
plt.close(fig)

# ---------------- Fig 2: per-layer error ----------------
layers = list(M["real"]["per_layer"].keys())
fake_rel = [M["fake"]["per_layer"][l]["rel_l2"] for l in layers]
real_rel = [M["real"]["per_layer"][l]["rel_l2"] for l in layers]
x = list(range(len(layers)))
w = 0.38
fig, ax = plt.subplots(figsize=(11, 5))
ax.bar([i - w / 2 for i in x], fake_rel, w, label="fake (software quant sim)", color=C_FAKE)
ax.bar([i + w / 2 for i in x], real_rel, w, label="real (Ascend int8 kernels)", color=C_REAL)
ax.set_yscale("log")
ax.set_xticks(x)
ax.set_xticklabels([short(l) for l in layers], rotation=30, ha="right")
ax.set_ylabel("rel-L2 vs bf16 layer output (log)")
ax.set_title("Per-layer isolated W8A8 error — fake ≈ real (migration numerically validated);\n"
             "fc2 (GELU input, in=2048) is the worst layer (~0.036 vs ~0.0085)")
ax.legend()
for i, (vf, vr) in enumerate(zip(fake_rel, real_rel)):
    ax.text(i - w / 2, vf * 1.15, f"{vf:.4f}", ha="center", fontsize=7)
    ax.text(i + w / 2, vr * 1.15, f"{vr:.4f}", ha="center", fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "b20_per_layer_error.png"), dpi=130)
plt.close(fig)

# ---------------- Fig 3: rotation distribution ----------------
ll = list(RA.keys())
b_mm = [RA[l]["before"]["chan_max_over_median"] for l in ll]
a_mm = [RA[l]["after"]["chan_max_over_median"] for l in ll]
b_km = [RA[l]["before"]["kurtosis_excess"] for l in ll]
a_km = [RA[l]["after"]["kurtosis_excess"] for l in ll]
x = list(range(len(ll)))
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
axes[0].bar([i - w / 2 for i in x], b_mm, w, label="before (layer input)", color=C_ROTBUF)
axes[0].bar([i + w / 2 for i in x], a_mm, w, label="after (x*S)@H", color=C_REAL)
axes[0].set_xticks(x)
axes[0].set_xticklabels([short(l) for l in ll])
axes[0].set_title("Channel-max spread (max/median)")
axes[0].set_ylabel("ratio")
axes[0].legend(fontsize=8)
axes[1].bar([i - w / 2 for i in x], b_km, w, label="before", color=C_ROTBUF)
axes[1].bar([i + w / 2 for i in x], a_km, w, label="after (x*S)@H", color=C_REAL)
axes[1].axhline(0, color="k", lw=0.8)
axes[1].set_xticks(x)
axes[1].set_xticklabels([short(l) for l in ll])
axes[1].set_title("Excess kurtosis (0 = Gaussian)")
axes[1].legend(fontsize=8)
fig.suptitle("ViDiT-Q channel-balance + Hadamard rotation on captured layer inputs:\n"
             "qkv/fc1 outliers suppressed (chan spread 6.0→1.4, kurtosis 7.6→≈0); "
             "fc2 (GELU, already balanced) degrades → mask needs regularization", fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.88])
fig.savefig(os.path.join(FIGS, "b20_rotation_distribution.png"), dpi=130)
plt.close(fig)

# ---------------- Fig 4: memory breakdown ----------------
real = M["real"]
int8_mb = real.get("int8_weight_MB", 0.0)
rot_mb = real.get("rotation_MB", 0.0)
other_mb = max(0.0, real["weight_MB"] - int8_mb - rot_mb)
bf16_mb = M["bf16"]["weight_MB"]
fht_mb = int8_mb + other_mb
fig, ax = plt.subplots(figsize=(8.5, 5.5))
ax.bar(0, bf16_mb, color=C_BF16, label="fp bf16 weights")
ax.bar(1, int8_mb, color=C_REAL, label="int8 weights (0.5× fp)")
ax.bar(1, rot_mb, bottom=int8_mb, color=C_ROTBUF, label="dense rotation H [C_in,C_in] fp32")
ax.bar(1, other_mb, bottom=int8_mb + rot_mb, color=C_OTHER, label="scales / masks / bias")
ax.bar(2, int8_mb, color=C_REAL)
ax.bar(2, other_mb, bottom=int8_mb, color=C_OTHER)
ax.bar(2, 0.03, bottom=fht_mb, color=C_FHT, label="sign-only storage (fast Hadamard, O(C))")
ax.set_xticks([0, 1, 2])
ax.set_xticklabels(["bf16 (serving)", "real W8A8\n(dense H storage)", "real W8A8\n(+ fast Hadamard / FHT)"])
ax.set_ylabel("NPU-resident MB")
ax.set_title("W8A8 memory anatomy — int8 weights halve fp bytes, but the dense rotation\n"
             f"matrix ({rot_mb:.1f} MB) dominates; FHT (sign-only) is the production fix → ~{fht_mb:.1f} MB")
ax.legend(fontsize=8, loc="upper left")
for xi, tot in [(0, bf16_mb), (1, real["weight_MB"]), (2, fht_mb)]:
    ax.text(xi, tot * 1.02, f"{tot:.1f} MB", ha="center", fontsize=9, fontweight="bold")
ax.set_ylim(0, max(bf16_mb, real["weight_MB"], fht_mb) * 1.15)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "b20_memory_breakdown.png"), dpi=130)
plt.close(fig)

# ---------------- summary ----------------
print(f"{'mode':<12}{'e2e_cos':>10}{'e2e_relL2':>11}{'weight_MB':>11}{'peak_GB':>9}{'lat_ms':>8}")
for name, r in list(M.items()) + [("no-rot", ROT)]:
    print(f"{name:<12}{r['e2e_cos']:>10.6f}{r['e2e_rel_l2']:>11.6f}"
          f"{r['weight_MB']:>11.2f}{r['peak_hbm_GB']:>9.3f}{r['latency_ms']:>8.2f}")
print(f"\nreal breakdown: int8={int8_mb:.2f}MB rotation={rot_mb:.2f}MB other={other_mb:.2f}MB "
      f"| bf16={bf16_mb:.2f}MB | FHT-est={fht_mb:.2f}MB")
print("figures written to", FIGS)