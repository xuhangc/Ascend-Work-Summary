#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""make_b07_tp1_figs.py — B07 Qwen2.5-VL-7B TP=1 baseline figures.

CONTEXT: B07 is a TP=1 vs TP=2 comparison. TP=2 needs two 910B2 cards, but the
container was recovered with a SINGLE card (/dev/davinci4 only), so the TP=2 leg
cannot be measured (b07_tp2_serve.log shows the TP=2 engine aborting on one
device). The task's HARD requirement is the TP=1 baseline, which is complete.
This script draws that baseline honestly (no fake TP=2 bars):

  (a) b07_tp1_latency.png    TTFT + TPOT mean by input profile x concurrency
  (b) b07_tp1_throughput.png output + input throughput by profile x concurrency
  (c) b07_tp1_vision.png     vision-token attribution: image vs text prefill
  (d) b07_tp2_status.png     TP=2 blocked status panel (what is needed to finish)

Reads ../数据/b07_tp1_{text2000,img512,img1024}.json. English labels (font-safe),
Agg backend. Paths resolve relative to this file, so it runs from any cwd.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "数据")
FIGS = os.path.join(BASE, "图表")
DPI = 150

# (key, label, color)
PROFILES = [
    ("text2000", "text ~2000 tok", "tab:gray"),
    ("img512", "512x512 img", "tab:orange"),
    ("img1024", "1024x1024 img", "tab:red"),
]
CONCS = [1, 4, 8]


def load(kind):
    p = os.path.join(DATA, f"b07_tp1_{kind}.json")
    if not os.path.exists(p):
        print(f"[skip] b07_tp1_{kind}.json not present")
        return None
    with open(p) as f:
        return json.load(f)


def prof_at(rec, conc):
    """Return the profile dict for a given concurrency, or None."""
    if rec is None:
        return None
    for p in rec.get("profiles", []):
        if p.get("concurrency") == conc:
            return p
    return None


def gv(p, *keys, default=0.0):
    """Nested get with default."""
    cur = p
    for k in keys:
        if not isinstance(cur, dict) or k not in cur or cur[k] is None:
            return default
        cur = cur[k]
    return cur


def main():
    os.makedirs(FIGS, exist_ok=True)
    data = {k: load(k) for k, _, _ in PROFILES}
    if all(v is None for v in data.values()):
        print("no b07_tp1_*.json — nothing to draw")
        return

    # ---- (a) latency: TTFT + TPOT by profile x concurrency ----
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    width = 0.26
    xs = range(len(PROFILES))
    for i, c in enumerate(CONCS):
        ttft = [gv(prof_at(data[k], c), "ttft_s", "mean") for k, _, _ in PROFILES]
        tpot = [gv(prof_at(data[k], c), "tpot_ms", "mean") for k, _, _ in PROFILES]
        off = (i - 1) * width
        b1 = axes[0].bar([x + off for x in xs], ttft, width, label=f"conc={c}",
                         color=plt.cm.viridis(i / (len(CONCS) - 1)))
        b2 = axes[1].bar([x + off for x in xs], tpot, width,
                         color=plt.cm.viridis(i / (len(CONCS) - 1)))
        for b, v in zip(b1, ttft):
            if v:
                axes[0].text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}",
                             ha="center", va="bottom", fontsize=6)
        for b, v in zip(b2, tpot):
            if v:
                axes[1].text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}",
                             ha="center", va="bottom", fontsize=6)
    for ax, ylab, title in [
        (axes[0], "TTFT mean (s)", "B07 TP=1 — TTFT by input x concurrency"),
        (axes[1], "TPOT mean (ms)", "B07 TP=1 — TPOT by input x concurrency"),
    ]:
        ax.set_xticks(list(xs))
        ax.set_xticklabels([lab for _, lab, _ in PROFILES], fontsize=8)
        ax.set_ylabel(ylab)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3, axis="y")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "b07_tp1_latency.png"), dpi=DPI)
    plt.close(fig)

    # ---- (b) throughput: output + input tok/s by profile x concurrency ----
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for i, c in enumerate(CONCS):
        out = [gv(prof_at(data[k], c), "throughput_out_toks") for k, _, _ in PROFILES]
        inp = [gv(prof_at(data[k], c), "throughput_in_toks") for k, _, _ in PROFILES]
        off = (i - 1) * width
        axes[0].bar([x + off for x in xs], out, width, label=f"conc={c}",
                    color=plt.cm.plasma(i / (len(CONCS) - 1)))
        axes[1].bar([x + off for x in xs], inp, width,
                    color=plt.cm.plasma(i / (len(CONCS) - 1)))
    for ax, ylab, title in [
        (axes[0], "output tok/s (aggregate)", "B07 TP=1 — output throughput"),
        (axes[1], "input tok/s (aggregate)", "B07 TP=1 — input (prefill) throughput"),
    ]:
        ax.set_xticks(list(xs))
        ax.set_xticklabels([lab for _, lab, _ in PROFILES], fontsize=8)
        ax.set_ylabel(ylab)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3, axis="y")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "b07_tp1_throughput.png"), dpi=DPI)
    plt.close(fig)

    # ---- (c) vision-token attribution: TTFT vs total prompt tokens (conc=1) ----
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    pts = []
    for k, lab, col in PROFILES:
        p = prof_at(data[k], 1)
        if p is None:
            continue
        prompt = gv(p, "prompt_tokens_mean", default=None)
        vis = gv(p, "vision_tokens", "mean", default=None)
        ttft = gv(p, "ttft_s", "mean")
        if prompt:
            pts.append((prompt, ttft, lab, col, vis))
    if pts:
        for prompt, ttft, lab, col, vis in pts:
            ax.scatter(prompt, ttft, s=140, color=col, zorder=3)
            sub = f" (vision {vis:.0f})" if vis else " (text only)"
            ax.annotate(f"{lab}{sub}", (prompt, ttft), textcoords="offset points",
                        xytext=(8, 6), fontsize=8)
        ax.set_xlabel("prompt tokens (conc=1)")
        ax.set_ylabel("TTFT mean (s)")
        ax.set_title("B07 TP=1 — TTFT vs prompt size (image = text + vision tokens)\n"
                     "vision-tower encode is folded into TTFT; API gives no separate segment",
                     fontsize=10)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "b07_tp1_vision.png"), dpi=DPI)
    plt.close(fig)

    # ---- (d) TP=2 blocked status panel ----
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.axis("off")
    lines = [
        "B07 — TP=2 leg: BLOCKED BY HARDWARE (single-card container)",
        "",
        "• TP=2 needs TWO 910B2 cards (tensor-parallel + HCCL all-reduce).",
        "  After the container recycle only /dev/davinci4 (one card) came back;",
        "  b07_tp2_serve.log shows the TP=2 engine aborting on one device.",
        "",
        "• The task's CORE metric — peak-HBM saving % vs throughput loss % —",
        "  therefore cannot be measured until a second card is available.",
        "",
        "• DONE (hard requirement): full TP=1 baseline — 3 inputs x conc {1,4,8},",
        "  n=24 each, 0 errors: TTFT / TPOT / latency / throughput (this folder).",
        "  Weights 15.88 GB (bf16), max-model-len 8192, util 0.85,",
        "  'Maximum concurrency for 8192 tokens: 52.16x'.",
        "",
        "• Peak-HBM sampler was unreliable (reported 1000 MB for a 15.88 GB model),",
        "  so even the TP=1 memory figure is estimated from weights, not sampled.",
        "",
        "→ Finish TP=2 by re-running run_b07.sh on a two-card container:",
        "  it already contains the b07_tp2 leg (--tensor-parallel-size 2).",
    ]
    ax.text(0.02, 0.98, "\n".join(lines), va="top", ha="left", fontsize=9.5,
            family="monospace", transform=ax.transAxes)
    ax.set_title("B07 — status", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "b07_tp2_status.png"), dpi=DPI)
    plt.close(fig)

    print("b07 TP1 figs done:", sorted(os.listdir(FIGS)))


if __name__ == "__main__":
    main()