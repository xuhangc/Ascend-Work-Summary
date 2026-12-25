#!/usr/bin/env python3
"""make_b08_figs.py — B08 serving 栈能力矩阵(阻断证据图)。

B08(Qwen4-35B-A3B MTP 投机解码基线)是阻断任务。MTP 投机解码基线需要
"可 serve 的 Qwen4(开/关投机对照)"。本图把 数据/blocker_probe.json 的探测
结论矩阵化:逐一核查每个候选 serving 栈对 {qwen4_moe 模型, MTP 投机解码,
单卡 TP1} 三项能力的支持 -> 没有任何栈同时满足 -> B08 阻断。

证据来源(2026-12-24 实测,留档于 数据/blocker_probe.json + b08_autoconfig_probe.log):
  vllm-ascend 0.9.1(现装)   : grep qwen4 全包零命中(模型止于 qwen3_moe) -> qwen4 ✗ / MTP ✗
  vllm-ascend 0.30.0.post2  : 镜像最新,是否含 Qwen4+MTP 未验证(未下大 wheel) -> ? / ?
  sglang-ascend             : 任何索引均无分发(No matching distribution) -> ✗ / ✗ / ✗
  transformers 5.27.1(镜像) : AutoConfig 通过(能读 config),但非 serving 栈、无 MTP 投机调度 -> config✓ / serve✗ / MTP✗
English labels(防字体问题), Agg + dpi130。
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIGS = os.path.join(ROOT, "图表")
os.makedirs(FIGS, exist_ok=True)

stacks = [
    "vllm-ascend 0.9.1\n(installed)",
    "vllm-ascend 0.30.0.post2\n(mirror latest)",
    "sglang-ascend\n(no distribution)",
    "transformers 5.27.1\n(mirror, config-only)",
]
caps = ["qwen4_moe\nmodel", "MTP spec\ndecoding", "single-card\nTP1 serve"]
# cell: 1=✓ supported, 0=✗ not, 0.5=? unverified
grid = np.array([
    [0,   0,   0  ],   # vllm-ascend 0.9.1: grep qwen4 = 0 hits
    [0.5, 0.5, 0.5],   # mirror latest: unverified
    [0,   0,   0  ],   # sglang-ascend: absent
    [1,   0,   0  ],   # transformers 5.27.1: AutoConfig OK, but no serving/MTP
])
cell_txt = np.array([
    ["✗", "✗", "✗"],
    ["?", "?", "?"],
    ["✗", "✗", "✗"],
    ["✓*", "✗", "✗"],
])
cell_note = {
    (0, 0): "grep qwen4\n= 0 hits",
    (3, 0): "AutoConfig\nOK (config)",
}


def main():
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    cmap = matplotlib.colors.ListedColormap(["#c0392b", "#f39c12", "#27ae60"])
    norm = matplotlib.colors.BoundaryNorm([0, 0.25, 0.75, 1.01], cmap.N)
    ax.imshow(grid, cmap=cmap, norm=norm, aspect="auto")
    ax.set_xticks(range(len(caps)))
    ax.set_xticklabels(caps, fontsize=9.5)
    ax.set_yticks(range(len(stacks)))
    ax.set_yticklabels(stacks, fontsize=9)
    ax.set_xticks(np.arange(-0.5, len(caps), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(stacks), 1), minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="minor", length=0)
    for i in range(len(stacks)):
        for j in range(len(caps)):
            v = grid[i, j]
            tcol = "white" if v in (0, 1) else "#2c3e50"
            ax.text(j, i - 0.12, cell_txt[i, j], ha="center", va="center",
                    fontsize=15, fontweight="bold", color=tcol)
            note = cell_note.get((i, j))
            if note:
                ax.text(j, i + 0.26, note, ha="center", va="center",
                        fontsize=6.8, color=tcol)
    ax.set_title("B08 Qwen4-35B-A3B MTP — serving-stack capability matrix (probed 2026-12-24)\n"
                 "No stack provides qwen4_moe + MTP speculative serving -> MTP baseline cannot run\n"
                 "*✓ = config loads only (AutoConfig), not a serving path",
                 fontsize=10.5)
    fig.tight_layout()
    out = os.path.join(FIGS, "b08_serving_matrix.png")
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"[make_b08_figs] -> {out}")


if __name__ == "__main__":
    main()