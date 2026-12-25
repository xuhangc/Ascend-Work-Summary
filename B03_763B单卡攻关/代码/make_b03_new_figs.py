"""B03 revised-task figures: operator gap analysis + performance roofline."""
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
S = json.load(open(os.path.join(DATA, "b03_key_ops_summary.json")))
plt.rcParams.update({"figure.dpi": 130, "font.size": 9})

# --- 1. Operator gap analysis + key operator results ---
fig = plt.figure(figsize=(11.0, 4.6))
gs = fig.add_gridspec(1, 3, width_ratios=[2.2, 1.0, 1.0], wspace=0.42)
ax = fig.add_subplot(gs[0, 0])
gaps = S["operator_gaps"]
names = [f"#{g['id']} {g['name']}" for g in gaps]
short = [
    "TileLang -> grouped_matmul chain (KEY #1)",
    "none -> StreamingLinear + mmap (KEY #2)",
    "TileLang -> sparse_attn (err 0.0)",
    "TileLang -> hc_split_sinkhorn (1e-6)",
    "TileLang -> YaRN rotary (1e-6)",
    "TileLang -> FP8/FP4/E8M0/int8 (err 0)",
]
y = list(range(len(gaps)))[::-1]
colors = ["#C44E52" if g["key"] else "#4C72B0" for g in gaps]
ax.barh(y, [1] * len(gaps), color=colors, height=0.62)
ax.set_yticks(y)
ax.set_yticklabels(names, fontsize=8)
ax.set_xticks([])
ax.set_xlim(0, 1)
ax.set_title("Operator gap analysis: 6 TileLang kernels replaced", fontsize=10)
for yi, txt in zip(y, short):
    ax.text(0.02, yi, txt, va="center", fontsize=7.2,
            color="white" if gaps[len(gaps) - 1 - yi]["key"] else "#111111")
ax.text(0.5, -0.9, "red = 2 key operators implemented in depth (§4)",
        ha="center", fontsize=7.5, color="#C44E52")

ax2 = fig.add_subplot(gs[0, 1])
k1 = S["key_op_1_moe_grouped_matmul"]
ax2.bar(["naive\nloop", "grouped\nchain"], [k1["naive_ms"], k1["fused_ms"]],
        color=["#C44E52", "#55A868"])
ax2.set_yscale("log")
ax2.set_ylabel("latency (ms, T=256,K=2,E=8)")
ax2.set_title("Key op #1: 454x", fontsize=10)
for i, v in enumerate([k1["naive_ms"], k1["fused_ms"]]):
    ax2.text(i, v * 1.35, f"{v:.2f}", ha="center", fontsize=8)
ax2.text(0.5, 0.72, f"763B shape:\n{k1['effective_tflops']} TFLOP/s",
         transform=ax2.transAxes, ha="center", fontsize=7.5,
         bbox=dict(boxstyle="round,pad=0.3", fc="#EAF4EA", ec="none"))

ax3 = fig.add_subplot(gs[0, 2])
k2 = S["key_op_2_streaming_linear"]
ax3.bar(["base\nresidency", "streaming\nsteady"], [16.4, k2["proxy_8b_steady_hbm_gb"]],
        color=["#4C72B0", "#55A868"])
ax3.set_ylabel("steady HBM (GB, 8B proxy)")
ax3.set_title("Key op #2: 2.43 GB", fontsize=10)
for i, v in enumerate([16.4, k2["proxy_8b_steady_hbm_gb"]]):
    ax3.text(i, v + 0.4, f"{v:.2f}", ha="center", fontsize=8)
ax3.text(0.5, 0.72, "mmap 200 tensors:\n0 MB anon delta",
         transform=ax3.transAxes, ha="center", fontsize=7.5,
         bbox=dict(boxstyle="round,pad=0.3", fc="#EAF4EA", ec="none"))
fig.suptitle("B03 (revised task): quantization/offload design, operator gaps, key operators",
             fontsize=11, y=1.01)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "b03_operator_gap.png"), bbox_inches="tight")
plt.close(fig)

# --- 2. Performance roofline / bandwidth decomposition ---
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
p = S["performance"]
axes[0].bar(["RoCE sequential\nlower bound", "real decode\nTPOT"],
            [p["bandwidth_lower_bound_s_per_token"], p["tpot_ms"] / 1000],
            color=["#4C72B0", "#C44E52"], width=0.55)
axes[0].set_ylabel("seconds per decode token")
axes[0].set_title("Decode bandwidth roofline (8.5 GB experts/token)", fontsize=10)
for i, v in enumerate([p["bandwidth_lower_bound_s_per_token"], p["tpot_ms"] / 1000]):
    axes[0].text(i, v + 0.2, f"{v:.1f}s", ha="center", fontsize=9)
axes[0].text(0.5, 0.78,
             f"effective read {p['effective_read_bandwidth_gbps']} GB/s\n"
             f"vs 1.8 GB/s sequential (52%)\n"
             "gap: random gather / page faults / H2D",
             transform=axes[0].transAxes, ha="center", fontsize=7.5,
             bbox=dict(boxstyle="round,pad=0.3", fc="#FFF4E6", ec="none"))

layers = ["910B2 HBM\n(64GB cap)", "container RAM\n(320GB cap)", "disk mmap\n(50TB)"]
used = [22, 35, 740]   # HBM working set / resident RAM / sparse mmap
axes[1].bar(layers, used, color=["#55A868", "#4C72B0", "#DD8452"], width=0.55)
axes[1].set_yscale("log")
axes[1].set_ylabel("weight / working-set volume (GB, log)")
axes[1].set_title("Three-tier offload ledger", fontsize=10)
for i, v in enumerate(used):
    lbl = "<22 GB" if i == 0 else f"~{v} GB"
    axes[1].text(i, v * 1.25, lbl, ha="center", fontsize=8)
axes[1].axhline(320, color="#C44E52", ls="--", lw=1)
axes[1].text(2.42, 340, "cgroup 320GB", ha="right", fontsize=7.5, color="#C44E52")
axes[1].text(0.5, 0.42, "v1 full RAM resident -> OOM @26/48\n"
             "v2 mmap sparse (page cache reclaimable) -> OK",
             transform=axes[1].transAxes, ha="center", fontsize=7.5,
             bbox=dict(boxstyle="round,pad=0.3", fc="#EAF4EA", ec="none"))
fig.suptitle("B03 (revised task): capacity -> bandwidth trade-off and measured roofline",
             fontsize=11, y=1.02)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "b03_perf_roofline.png"), bbox_inches="tight")
plt.close(fig)
print("FIGURES-OK", sorted(os.listdir(FIGS)))
