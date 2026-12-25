#!/usr/bin/env python3
"""make_b09_figs.py — B09 连带阻断依赖链图。

B09(MTP proposer 对比归因)是阻断任务,且为**连带阻断**:它无独立探测价值,
三个归因问题(MTP-3 接受长度净开销、DFlash2 高接受低吞吐、TP=2 通信占比)全部
依赖 B08 的"不开投机基线 + MTP 开启"两个可复现 serve 配置。本图把这条依赖链
画出来,并标出断点:链条第一环(可 serve 的 Qwen4)即断,故 B09 无数据可答。

证据来源(2026-12-24 实测,留档于 数据/blocker_probe.json):
  vllm-ascend 0.9.1 grep qwen4 = 0 hits;transformers 5.27.1(镜像)AutoConfig 通过但
  非 serving 栈、无 MTP 投机调度;双卡 TP2 放弃后官方 TP2 配方亦失硬件前提。
English labels(防字体问题), Agg + dpi130。
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIGS = os.path.join(ROOT, "图表")
os.makedirs(FIGS, exist_ok=True)

# (text, x, y, color, broken?)
boxes = [
    ("B09 attribution targets\n(MTP-3 acceptance net cost |\nDFlash2 high-accept low-thpt |\nTP=2 comm share)",
     0.5, 0.88, "#2c3e50", False),
    ("requires B08 baseline\n(2 reproducible serves:\nspec OFF + MTP ON)",
     0.5, 0.66, "#34495e", False),
    ("requires a SERVABLE Qwen4\n(serving stack with Qwen4 + MTP)",
     0.5, 0.44, "#c0392b", True),
    ("vllm-ascend 0.9.1:\nqwen4 backend ✗ (grep 0 hits)",
     0.26, 0.18, "#7f8c8d", False),
    ("transformers 5.27.1 (mirror):\nconfig ✓ but no serving / MTP ✗",
     0.74, 0.18, "#7f8c8d", False),
]


def main():
    fig, ax = plt.subplots(figsize=(9.0, 6.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    w, h = 0.42, 0.15
    for text, x, y, color, broken in boxes:
        ec = "#c0392b" if broken else color
        lw = 2.5 if broken else 1.4
        face = "#fdecea" if broken else "#eef2f5"
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                     boxstyle="round,pad=0.012,rounding_size=0.02",
                     linewidth=lw, edgecolor=ec, facecolor=face))
        ax.text(x, y, text, ha="center", va="center", fontsize=8.3,
                color="#1a252f", fontweight="bold" if broken else "normal")
    # arrows down the chain
    arrows = [((0.5, 0.80), (0.5, 0.745)), ((0.5, 0.58), (0.5, 0.525)),
              ((0.42, 0.365), (0.30, 0.255)), ((0.58, 0.365), (0.70, 0.255))]
    for (x0, y0), (x1, y1) in arrows:
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1),
                     arrowstyle="-|>", mutation_scale=14, color="#2c3e50", lw=1.4))
    # BROKEN marker on the servable-Qwen4 box
    ax.text(0.5, 0.44, "", ha="center")
    ax.annotate("BROKEN LINK\n(first link of the chain)",
                xy=(0.71, 0.44), xytext=(0.86, 0.50),
                fontsize=9.5, color="#c0392b", fontweight="bold", ha="center",
                arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.6))
    ax.set_title("B09 MTP proposer attribution — dependency chain is broken at link 1\n"
                 "B09 has no independent probe value: all 3 targets need B08's running serves, "
                 "which need a servable Qwen4 (probed 2026-12-24)",
                 fontsize=10.5)
    fig.tight_layout()
    out = os.path.join(FIGS, "b09_dependency_chain.png")
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"[make_b09_figs] -> {out}")


if __name__ == "__main__":
    main()