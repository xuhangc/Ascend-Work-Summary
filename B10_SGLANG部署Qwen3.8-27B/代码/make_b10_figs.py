#!/usr/bin/env python3
"""make_b10_figs.py — B10 Qwen3.8-27B 单卡部署(经 transformers)图表。

读 数据/b10_full_qwen35_9b.json(64 层全量) + b10_struct_qwen35_9b.json(4 层结构自检),
出图到 图表/。English labels(防字体问题), Agg + dpi130, 仿 make_b01_figs.py 风格。

B10 核心: Qwen3.8-27B(qwen3_5 混合线性注意力)在单卡 910B2 上经 transformers
可加载并生成(peak 56.54GB < 64GB), 但混合线性注意力缺昇腾内核 -> torch 回退
-> decode 极慢(TPOT 300ms), 远超任务书 TPOT<=50ms 目标(见报告§三)。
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


def load(name):
    p = os.path.join(DATA, name)
    if not os.path.exists(p):
        raise SystemExit(f"[make_b10_figs] missing {p}")
    with open(p) as f:
        d = json.load(f)
    r = d["results"][0]
    return {
        "layers": 4 if d.get("keep_layers") else 64,
        "params_B": d["params"] / 1e9,
        "load_s": d.get("load_s"),
        "ttft_s": r["ttft_s"],
        "tpot_ms": r["tpot_ms"],
        "peak_GB": r["peak_alloc_GB"],
        "decode_tps": r.get("decode_tok_per_s"),
        "prefill_tps": r.get("prefill_tok_per_s"),
    }


def main():
    full = load("b10_full_qwen35_9b.json")
    struct = load("b10_struct_qwen35_9b.json")
    labels = ["STRUCT\n(4 layers)", "FULL\n(64 layers)"]
    vals = [struct, full]
    colors = ["#7f8c8d", "#c0392b"]

    # 图1: STRUCT vs FULL 四维对比 (2x2)
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 7.0))
    panels = [
        ("peak_GPU_memory (GB)", "peak_GB", 64.0, "910B2 capacity 64GB"),
        ("params (billion)", "params_B", None, None),
        ("TTFT (s, 64-tok prefill)", "ttft_s", None, None),
        ("TPOT (ms)", "tpot_ms", None, None),
    ]
    for ax, (title, key, capline, caplabel) in zip(axes.flat, panels):
        ys = [v[key] for v in vals]
        bars = ax.bar(labels, ys, color=colors, width=0.55)
        for b, y in zip(bars, ys):
            ax.annotate(f"{y:.2f}", (b.get_x() + b.get_width() / 2, y),
                        textcoords="offset points", xytext=(0, 4),
                        ha="center", fontsize=9)
        if capline is not None:
            ax.axhline(capline, color="#e67e22", ls="--", lw=1.5)
            ax.annotate(caplabel, (0.02, capline), textcoords="offset points",
                        xytext=(4, 4), fontsize=8, color="#e67e22")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3, axis="y")
        ax.set_ylim(0, max(ys) * 1.25)
    fig.suptitle("B10 Qwen3.8-27B single 910B2 (via transformers) — STRUCT vs FULL",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(os.path.join(FIGS, "b10_struct_vs_full.png"), dpi=130)
    plt.close(fig)

    # 图2: TPOT vs 任务书目标 (<=50ms)
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    tpots = [struct["tpot_ms"], full["tpot_ms"]]
    bars = ax.bar(labels, tpots, color=colors, width=0.5)
    for b, y in zip(bars, tpots):
        ax.annotate(f"{y:.0f} ms", (b.get_x() + b.get_width() / 2, y),
                    textcoords="offset points", xytext=(0, 4),
                    ha="center", fontsize=10)
    ax.axhline(50, color="#27ae60", ls="--", lw=2)
    ax.annotate("task target TPOT <= 50 ms", (0.02, 50),
                textcoords="offset points", xytext=(4, 5),
                fontsize=9, color="#27ae60")
    ax.set_ylabel("TPOT (ms)")
    ax.set_title("B10 Qwen3.8-27B — TPOT vs task target\n"
                 "(linear-attention torch fallback -> decode 3-6x slower than target)",
                 fontsize=10)
    ax.set_ylim(0, max(tpots) * 1.2)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "b10_tpot_target.png"), dpi=130)
    plt.close(fig)

    print(f"[make_b10_figs] FULL peak={full['peak_GB']}GB TPOT={full['tpot_ms']}ms "
          f"params={full['params_B']:.1f}B | STRUCT peak={struct['peak_GB']}GB "
          f"TPOT={struct['tpot_ms']}ms -> 图表/b10_struct_vs_full.png, b10_tpot_target.png")


if __name__ == "__main__":
    main()