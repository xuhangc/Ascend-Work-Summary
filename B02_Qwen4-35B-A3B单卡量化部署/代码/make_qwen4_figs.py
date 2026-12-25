"""Qwen4-35B-A3B W4A8 TP=1 figures: B02 deployment, B08 MTP baseline, B09 attribution."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
NOMTP = json.load(open(os.path.join(HERE, "b02_nomtp.json")))
MTP = json.load(open(os.path.join(HERE, "b08_mtp3.json")))

def prof(d, inp):
    for p in d["profiles"]:
        if p["input_tokens"] == inp:
            return p
    raise KeyError(inp)

INPS = [128, 512, 1024]
plt.rcParams.update({"figure.dpi": 130, "font.size": 9})

# --- B02: TTFT / TPOT no-MTP vs MTP-3 ---
fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6))
x = range(len(INPS))
w = 0.38
axes[0].bar([i - w / 2 for i in x], [prof(NOMTP, i)["ttft_s"]["mean"] for i in INPS],
            width=w, label="no MTP (baseline)", color="#4C72B0")
axes[0].bar([i + w / 2 for i in x], [prof(MTP, i)["ttft_s"]["mean"] for i in INPS],
            width=w, label="MTP-3", color="#55A868")
axes[0].set_xticks(list(x)); axes[0].set_xticklabels([f"{i} tok" for i in INPS])
axes[0].set_ylabel("TTFT (s, mean of 12)")
axes[0].set_title("B02/B08: TTFT — prefill unaffected by MTP")
axes[0].legend(fontsize=8)
for i, inp in enumerate(INPS):
    axes[0].text(i - w / 2, prof(NOMTP, inp)["ttft_s"]["mean"] + 0.01,
                 f"{prof(NOMTP, inp)['ttft_s']['mean']:.3f}", ha="center", fontsize=8)
    axes[0].text(i + w / 2, prof(MTP, inp)["ttft_s"]["mean"] + 0.01,
                 f"{prof(MTP, inp)['ttft_s']['mean']:.3f}", ha="center", fontsize=8)
axes[1].bar([i - w / 2 for i in x], [prof(NOMTP, i)["tpot_ms"]["mean"] for i in INPS],
            width=w, label="no MTP", color="#C44E52")
axes[1].bar([i + w / 2 for i in x], [prof(MTP, i)["tpot_ms"]["mean"] for i in INPS],
            width=w, label="MTP-3", color="#55A868")
axes[1].set_xticks(list(x)); axes[1].set_xticklabels([f"{i} tok" for i in INPS])
axes[1].set_ylabel("TPOT (ms, mean)")
axes[1].set_title("B08: TPOT halves with MTP-3 (acceptance len 3.09)")
axes[1].legend(fontsize=8)
for i, inp in enumerate(INPS):
    axes[1].text(i - w / 2, prof(NOMTP, inp)["tpot_ms"]["mean"] + 0.4,
                 f"{prof(NOMTP, inp)['tpot_ms']['mean']:.1f}", ha="center", fontsize=8)
    axes[1].text(i + w / 2, prof(MTP, inp)["tpot_ms"]["mean"] + 0.4,
                 f"{prof(MTP, inp)['tpot_ms']['mean']:.1f}", ha="center", fontsize=8)
fig.suptitle("Qwen4-35B-A3B W4A8, single 910B2 (TP=1), conc=1, 64 out tokens",
             fontsize=11, y=1.02)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "B02_Qwen4-35B-A3B单卡量化部署/图表/b02_ttft_tpot.png"),
            bbox_inches="tight")
plt.close(fig)

# --- B08: throughput gain + acceptance ---
fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6))
axes[0].bar([i - w / 2 for i in x], [prof(NOMTP, i)["throughput_out_toks"] for i in INPS],
            width=w, label="no MTP", color="#C44E52")
axes[0].bar([i + w / 2 for i in x], [prof(MTP, i)["throughput_out_toks"] for i in INPS],
            width=w, label="MTP-3", color="#55A868")
axes[0].set_xticks(list(x)); axes[0].set_xticklabels([f"{i} tok" for i in INPS])
axes[0].set_ylabel("output throughput (tok/s)")
axes[0].set_title("B08: decode throughput +72% to +76%")
axes[0].legend(fontsize=8)
for i, inp in enumerate(INPS):
    axes[0].text(i - w / 2, prof(NOMTP, inp)["throughput_out_toks"] + 1.5,
                 f"{prof(NOMTP, inp)['throughput_out_toks']:.1f}", ha="center", fontsize=8)
    axes[0].text(i + w / 2, prof(MTP, inp)["throughput_out_toks"] + 1.5,
                 f"{prof(MTP, inp)['throughput_out_toks']:.1f}", ha="center", fontsize=8)
axes[1].bar(["draft tokens\n(3 per draft)"], [2298], color="#4C72B0", width=0.5)
axes[1].bar(["accepted\ntokens"], [1602], color="#55A868", width=0.5)
axes[1].set_ylabel("tokens (cumulative, /metrics)")
axes[1].set_title("B08: MTP-3 acceptance 69.7%, len 3.09")
axes[1].text(0, 2298 + 60, "2298", ha="center", fontsize=9)
axes[1].text(1, 1602 + 60, "1602", ha="center", fontsize=9)
axes[1].text(0.5, 0.72, "766 drafts\nrate = 1602/2298 = 69.7%\nper-verify = (1602+766)/766 = 3.09",
             transform=axes[1].transAxes, ha="center", fontsize=8,
             bbox=dict(boxstyle="round,pad=0.3", fc="#EAF4EA", ec="none"))
fig.suptitle("B08: MTP-3 on single 910B2 — measured gain and acceptance", fontsize=11, y=1.02)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "B08_Qwen4-35B-A3B_MTP投机解码基线/图表/b08_mtp_gain.png"),
            bbox_inches="tight")
plt.close(fig)

# --- B09: measured MTP vs task-book reference proposers ---
fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6))
labels = ["MTP-3\n(this work, TP=1)", "MTP-3\n(task-book ref)", "DFlash2\n(task-book ref)"]
acc = [3.09, 2.85, 3.73]
axes[0].bar(labels, acc, color=["#55A868", "#4C72B0", "#DD8452"])
axes[0].set_ylabel("acceptance length (tokens / verify step)")
axes[0].set_title("Acceptance length: DFlash2 highest")
for i, v in enumerate(acc):
    axes[0].text(i, v + 0.06, f"{v:.2f}", ha="center", fontsize=9)
axes[1].bar(["MTP-3\n(this work)", "MTP-3\n(task-book ref)"], [71.93 / 40.71, 367.6 / 246.5],
            color=["#55A868", "#4C72B0"], width=0.55)
axes[1].axhline(1.0, color="gray", ls="--", lw=1)
axes[1].set_ylabel("throughput speedup vs no-MTP baseline")
axes[1].set_title("Net speedup: measured 1.77x (1024 tok) vs ref 1.49x")
for i, v in enumerate([71.93 / 40.71, 367.6 / 246.5]):
    axes[1].text(i, v + 0.05, f"{v:.2f}x", ha="center", fontsize=9)
axes[1].text(0.5, 0.15, "DFlash2: higher acceptance but net throughput\n"
             "slightly lower in task-book 1M-context runs\n"
             "(draft cost + DP communication dominate)",
             transform=axes[1].transAxes, ha="center", fontsize=7.5,
             bbox=dict(boxstyle="round,pad=0.3", fc="#FFF4E6", ec="none"))
fig.suptitle("B09: proposer attribution — measured MTP-3 vs task-book reference values",
             fontsize=11, y=1.02)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "B09_MTP_Proposer对比归因/图表/b09_proposer_attribution.png"),
            bbox_inches="tight")
plt.close(fig)
print("FIGURES-OK")
for d in ["B02_Qwen4-35B-A3B单卡量化部署", "B08_Qwen4-35B-A3B_MTP投机解码基线",
          "B09_MTP_Proposer对比归因"]:
    print(d, sorted(os.listdir(os.path.join(HERE, d, "图表"))))
