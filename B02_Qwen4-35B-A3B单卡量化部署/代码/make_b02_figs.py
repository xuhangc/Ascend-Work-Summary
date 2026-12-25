#!/usr/bin/env python3
"""make_b02_figs.py — B02 阻断分层证据图。

B02(Qwen4-35B-A3B 单卡量化部署)是阻断任务,交付物是证据报告。本图把
数据/blocker_probe.json 的分层结论一图化:阻断不是"依赖不存在",而是
"transformers 版本层可解除(镜像),但 serving 层 + 单卡显存层 + TP1 配方仍阻断"。

证据来源(均 2026-12-24 实测,留档于 数据/blocker_probe.json):
  L1 transformers 版本 : 镜像有 5.27.1(含 modeling_qwen4_moe.py),AutoConfig 实测通过 -> 可解除
  L2 serving 栈 Qwen4  : vllm 0.9.1 全包 grep qwen4 零命中;镜像最新 0.35.0/0.30.0.post2 未验证 -> 阻断
  L3 单卡显存          : bf16 全量 106-113GB > 64GB,无 quantization_config,官方配方仅 TP2 W4A8 -> 阻断
  L4 TP1 单卡配方      : 官方无 TP1 配方,需占 NPU 验证 -> 未验证
English labels(防字体问题), Agg + dpi130, 仿 make_b01_figs.py 风格。
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIGS = os.path.join(ROOT, "图表")
os.makedirs(FIGS, exist_ok=True)

# (layer, status, color, evidence)
layers = [
    ("L1  transformers version", "RESOLVABLE", "#27ae60",
     "aliyun mirror has 5.27.1 (contains modeling_qwen4_moe.py);\nAutoConfig verified OK on unpacked wheel"),
    ("L2  serving stack (Qwen4)", "BLOCKED", "#c0392b",
     "vllm 0.9.1: grep qwen4 = 0 hits (models stop at qwen3_moe);\nmirror latest 0.35.0 / vllm-ascend 0.30.0.post2 unverified"),
    ("L3  single-card memory", "BLOCKED", "#c0392b",
     "bf16 full = 106-113 GB > 64 GB; no quantization_config;\nofficial recipe is TP2 W4A8 only"),
    ("L4  TP1 single-card recipe", "UNVERIFIED", "#e67e22",
     "no official TP1 recipe; requires NPU occupancy to validate"),
]


def main():
    fig, ax = plt.subplots(figsize=(9.6, 5.2))
    y = range(len(layers))[::-1]
    status_color = {"RESOLVABLE": "#27ae60", "BLOCKED": "#c0392b", "UNVERIFIED": "#e67e22"}
    for yy, (name, status, color, ev) in zip(y, layers):
        ax.barh(yy, 1.0, color=color, height=0.62, alpha=0.85)
        ax.text(0.5, yy, status, ha="center", va="center", color="white",
                fontsize=11, fontweight="bold")
        ax.text(1.04, yy, ev, ha="left", va="center", fontsize=8.2, color="#2c3e50")
    ax.set_yticks(list(y))
    ax.set_yticklabels([l[0] for l in layers], fontsize=9.5, fontfamily="monospace")
    ax.set_xlim(0, 3.4)
    ax.set_xticks([])
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)
    ax.set_title("B02 Qwen4-35B-A3B — blocker decomposition (probed 2026-12-24)\n"
                 "Not 'dependency missing': L1 version is resolvable via mirror; "
                 "L2/L3 + TP1 recipe remain blocked",
                 fontsize=11)
    fig.tight_layout()
    out = os.path.join(FIGS, "b02_blocker_decomposition.png")
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"[make_b02_figs] -> {out}")


if __name__ == "__main__":
    main()