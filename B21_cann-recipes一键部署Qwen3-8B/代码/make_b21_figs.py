#!/usr/bin/env python3
"""make_b21_figs.py — B21 一键部署 recipe 教程:W8A8 vs BF16 权衡图。

B21 是"自设计 vLLM-Ascend recipe 教程",复用 B06 的实测数据(本目录 数据/ 为占位,
见 数据/README.md)。本图把报告 §4.3/§5.4 的核心结论一图化:
**W8A8 在本栈上是"显存/并发收益",不是"速度收益"**。

数值来源(均实测,留档于 B06):
  权重加载显存  BF16 15.27GB -> W8A8 10.50GB   (serve 日志 + 模型目录 du)
  最大并发      32.64x      -> 36.83x          (8192 tok/req, KV 池换算)
  输出吞吐      120.38      -> 108.37 tok/s    (代表档 4000tok/c8, b06_*.json)
  TPOT          54.471      -> 63.044 ms       (同上)
  TTFT          1.5858      -> 1.4410 s        (同上, 持平)
以 BF16=1.0 为基线画比值条:绿色=W8A8 更优,红色=W8A8 更劣。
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

# (label, W8A8/BF16 ratio, higher_is_better)
metrics = [
    ("weight memory\n(GB)",        10.50 / 15.27, True),   # 0.688  lower=better
    ("max concurrency\n(x)",       36.83 / 32.64, True),   # 1.128  higher=better
    ("output throughput\n(tok/s)", 108.37 / 120.38, False),# 0.900  higher=better
    ("TPOT\n(ms)",                 63.044 / 54.471, False),# 1.157  lower=better
    ("TTFT\n(s)",                  1.4410 / 1.5858, False),# 0.909  lower=better (持平)
]


def main():
    labels = [m[0] for m in metrics]
    ratios = [m[1] for m in metrics]
    # 颜色:相对 BF16 基线(1.0)的变化是否"有利"
    colors = []
    for _, ratio, higher_better in metrics:
        favorable = (ratio > 1.0) if higher_better else (ratio < 1.0)
        # TTFT 持平(0.909, 差<10%)视为中性
        if abs(ratio - 1.0) < 0.05:
            colors.append("#7f8c8d")
        else:
            colors.append("#27ae60" if favorable else "#c0392b")

    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    y = range(len(labels))[::-1]
    bars = ax.barh(list(y), ratios, color=colors, height=0.6)
    ax.axvline(1.0, color="#2c3e50", ls="--", lw=1.5)
    ax.annotate("BF16 baseline = 1.0", (1.0, len(labels) - 0.4),
                textcoords="offset points", xytext=(6, 0), fontsize=9,
                color="#2c3e50", va="center")
    for yy, r in zip(y, ratios):
        ax.annotate(f"{r:.2f}x", (r, yy), textcoords="offset points",
                    xytext=(6, 0), va="center", fontsize=10)
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("W8A8 / BF16 ratio  (per metric, from measured data)")
    ax.set_xlim(0, max(ratios) * 1.25)
    ax.set_title("B21 Qwen3-8B one-click recipe — W8A8 tradeoff vs BF16\n"
                 "green = W8A8 better | red = W8A8 worse | grey = ~parity",
                 fontsize=11)
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    out = os.path.join(FIGS, "b21_w8a8_tradeoff.png")
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"[make_b21_figs] ratios=" + ", ".join(f"{l.splitlines()[0]}={r:.3f}x"
          for l, r, _ in metrics) + f" -> {out}")


if __name__ == "__main__":
    main()