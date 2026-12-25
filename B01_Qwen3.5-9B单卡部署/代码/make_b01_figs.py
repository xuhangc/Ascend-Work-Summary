#!/usr/bin/env python3
"""make_b01_figs.py — B01 Qwen3.5-9B 单卡部署 TTFT/TPOT 图表。

读 数据/b01_qwen35_9b.json (NPU 实测; 若无则回退 b01_cpu_smoke.json 验证用),
出图到 图表/。English labels(防字体问题), Agg + dpi130, 仿其余 make_*_figs.py 风格。

B01 核心是 TTFT(纯国产栈: 鲲鹏 CPU + 昇腾 NPU)。Qwen3.5 混合线性注意力
缺昇腾内核 -> torch 回退 -> TTFT/TPOT 极慢(见报告§三)。
"""
import json
import os
import glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "数据")
FIGS = os.path.join(ROOT, "图表")
os.makedirs(FIGS, exist_ok=True)


def load():
    """优先 NPU 结果 b01_qwen35_9b.json; 回退 CPU 冒烟; 再 glob 兜底。"""
    for name in ["b01_qwen35_9b.json", "b01_cpu_smoke.json"]:
        p = os.path.join(DATA, name)
        if os.path.exists(p):
            with open(p) as f:
                return json.load(f), name
    cands = sorted(glob.glob(os.path.join(DATA, "b01_*.json")))
    if cands:
        with open(cands[-1]) as f:
            return json.load(f), os.path.basename(cands[-1])
    raise SystemExit("[make_b01_figs] no b01 result json found in 数据/")


def main():
    d, src = load()
    res = sorted(d.get("results", []), key=lambda r: r.get("prefill_tokens", 0))
    if not res:
        raise SystemExit("[make_b01_figs] empty results")
    pt = [r["prefill_tokens"] for r in res]
    ttft = [r["ttft_s"] for r in res]
    tpot = [r["tpot_ms"] for r in res]
    ptps = [r.get("prefill_tok_per_s") for r in res]
    dtps = [r.get("decode_tok_per_s") for r in res]

    dev = d.get("device", "?")
    model = os.path.basename(str(d.get("model", "?")))
    marker = "o" if len(pt) == 1 else "o-"

    # 图1: TTFT vs 输入长度 (headline 指标)
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.plot(pt, ttft, marker, color="#c0392b", lw=2, ms=7)
    for x, y in zip(pt, ttft):
        ax.annotate(f"{y:.1f}s", (x, y), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=9)
    ax.set_xlabel("prefill tokens")
    ax.set_ylabel("TTFT (s)")
    ax.set_title(f"B01 {model} — TTFT vs input length ({dev})")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "b01_ttft.png"), dpi=130)
    plt.close(fig)

    # 图2: TPOT vs 输入长度
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.plot(pt, tpot, "s" if len(pt) == 1 else "s-", color="#2980b9", lw=2, ms=7)
    ax.set_xlabel("prefill tokens")
    ax.set_ylabel("TPOT (ms)")
    ax.set_title(f"B01 {model} — TPOT vs input length ({dev})")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "b01_tpot.png"), dpi=130)
    plt.close(fig)

    # 图3: 吞吐 (prefill + decode tok/s)
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    if any(v is not None for v in ptps):
        ax.plot(pt, ptps, "o-", label="prefill tok/s", color="#27ae60", lw=2)
    if any(v is not None for v in dtps):
        ax.plot(pt, dtps, "s--", label="decode tok/s", color="#8e44ad", lw=2)
    ax.set_xlabel("prefill tokens")
    ax.set_ylabel("tokens / s")
    ax.set_title(f"B01 {model} — throughput ({dev})")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "b01_throughput.png"), dpi=130)
    plt.close(fig)

    print(f"[make_b01_figs] source={src} device={dev} points={len(pt)} "
          f"-> 图表/b01_ttft.png, b01_tpot.png, b01_throughput.png")


if __name__ == "__main__":
    main()