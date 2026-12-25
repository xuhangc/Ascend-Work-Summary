#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""make_b04_figs.py — B04 Qwen2.5-VL-32B TP=2 multimodal bottleneck figures.

Reads serve_bench_vl.py outputs from ../数据/ (b04_tp2_text2000.json,
b04_tp2_img512.json, b04_tp2_img1024.json — any subset that exists is used)
and writes English-labelled PNGs to ../图表/:

  (a) b04_conc_ttft.png        concurrency vs TTFT mean/p95, one line per input kind
  (b) b04_conc_tpot.png        concurrency vs TPOT mean/p95, one line per input kind
  (c) b04_conc_throughput.png  concurrency vs output throughput, per input kind
  (d) b04_phase_split.png      TTFT phase-decomposition proxy: grouped bars per
                               concurrency + delta-vs-text2000 annotation (vision
                               encoding + image-token prefill cost share)
  (e) b04_tp1_oom.png          ALWAYS drawn (independent of TP=2 bench data):
                               bar chart of Qwen2.5-VL-32B memory need (bf16
                               weights ~64.5 GB, before KV cache / activations /
                               vision-tower runtime) vs single 910B2 HBM capacity
                               (64 GB nominal) -> requirement exceeds capacity,
                               i.e. the TP=1 OOM. Figures (a)-(d) need TP=2 data
                               and are skipped until b04_tp2_*.json exists.

The TP=1 attempt OOM'd during weight allocation; evidence lives in
../数据/b04_tp1_oom_evidence.txt (quoted in the report; its measured abort
numbers are annotated on figure (e)).
Paths are resolved relative to this file, so it can be run from any cwd.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE, "数据")
FIG_DIR = os.path.join(BASE, "图表")
DPI = 150
DPI_OOM = 130  # b04_tp1_oom.png per deliverable spec

# ---- figure (e) numbers (all traceable; see make_oom_fig docstring) ----
OOM_WEIGHTS_GB = 64.5   # bf16 weights only: 32B x 2B + ViT tower + embeddings
OOM_CAPACITY_GB = 64.0  # single 910B2 nominal HBM
OOM_USABLE_GB = 60.8    # usable budget at --gpu-memory-utilization 0.95

KINDS = [
    ("text2000", "text ~2000 tok", "o", "tab:blue"),
    ("img512", "512x512 img + text", "s", "tab:orange"),
    ("img1024", "1024x1024 img + text", "^", "tab:red"),
]


def load(profile):
    path = os.path.join(DATA_DIR, f"b04_tp2_{profile}.json")
    if not os.path.exists(path):
        print(f"[skip] b04_tp2_{profile}.json not present yet")
        return None
    with open(path) as f:
        return json.load(f)


def g(d, *keys, default=None):
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def cell(profiles, conc):
    for p in profiles:
        if g(p, "concurrency") == conc:
            return p
    return None


def make_oom_fig():
    """Figure (e): TP=1 OOM proof — memory need vs single-card capacity.

    Bar 1 "memory need": bf16 weights only ~64.5 GB (32B params x 2 bytes +
    ViT vision tower + embeddings; report §4.1 computation — the evidence txt
    itself carries no weight-size number). KV cache / activations /
    vision-tower runtime would stack on top, but the engine aborted before
    any of that was allocated, so no stacked height is invented.
    Bar 2 "capacity": single Ascend 910B2 = 64 GB nominal HBM.
    Dashed line: usable budget at --gpu-memory-utilization 0.95 ~= 60.8 GB.
    Outcome box numbers are verbatim from 数据/b04_tp1_oom_evidence.txt
    (line 44): tried 272.00 MiB; 59.81 GiB already allocated; 11.84 MiB free;
    60.96 GiB total capacity; rc=2 from the evidence header line.
    English labels only (avoids CJK font issues).
    """
    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    labels = [
        "Qwen2.5-VL-32B memory need\n(bf16 weights only:\nLLM + ViT + embeddings)",
        "Single Ascend 910B2\nHBM capacity",
    ]
    vals = [OOM_WEIGHTS_GB, OOM_CAPACITY_GB]
    colors = ["#c0392b", "#2471a3"]
    ax.bar([0, 1], vals, width=0.5, color=colors, zorder=3)

    # usable budget under --gpu-memory-utilization 0.95 (label below the
    # dashed line, in the empty gap between the two bars — avoids the arrow)
    ax.axhline(OOM_USABLE_GB, color="#7f8c8d", ls="--", lw=1.2, zorder=2)
    ax.text(0.5, OOM_USABLE_GB - 0.3, f"usable @ util 0.95\n≈ {OOM_USABLE_GB} GB",
            ha="center", va="top", fontsize=7.5, color="#5d6d7e")

    # value annotations above the bars
    ax.text(0, OOM_WEIGHTS_GB + 0.4, f"≈{OOM_WEIGHTS_GB} GB\n(bf16, weights only)",
            ha="center", va="bottom", fontsize=9, fontweight="bold", color="#c0392b")
    ax.text(1, OOM_CAPACITY_GB + 0.4, f"{OOM_CAPACITY_GB:.0f} GB (nominal)",
            ha="center", va="bottom", fontsize=9, fontweight="bold", color="#2471a3")

    # shortfall callout: weights alone exceed capacity, before anything else
    ax.annotate("", xy=(0.26, OOM_WEIGHTS_GB), xytext=(0.74, OOM_CAPACITY_GB),
                arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.4))
    ax.text(0.5, 71.0,
            "weights alone already exceed capacity —\n"
            "before KV cache, activations and\n"
            "vision-tower runtime (never allocated)",
            ha="center", va="bottom", fontsize=8, color="#c0392b")

    # measured OOM outcome box (top-right empty corner), numbers verbatim
    ax.text(0.995, 0.985,
            "TP=1 result: OOM during weight allocation (rc=2)\n"
            "tried to allocate 272.00 MiB;\n"
            "59.81 GiB already allocated (98.1%);\n"
            "11.84 MiB free; 60.96 GiB total capacity",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.45", fc="#fdecea", ec="#c0392b", lw=0.8))

    ax.set_xlim(-0.6, 2.05)
    ax.set_ylim(0, 80)
    ax.set_ylabel("HBM (GB)")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_title("Qwen2.5-VL-32B on a single 910B2: memory need vs capacity\n"
                 "(TP=1 → OOM at weight load; KV/activations never allocated)",
                 fontsize=10)
    ax.grid(axis="y", alpha=0.3, zorder=0)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "b04_tp1_oom.png")
    fig.savefig(out, dpi=DPI_OOM)
    plt.close(fig)
    print("wrote", out)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    make_oom_fig()  # always drawn — the TP=1 OOM proof does not need TP=2 data
    runs = {}
    for key, label, marker, color in KINDS:
        r = load(key)
        if r is not None:
            runs[key] = (label, marker, color, r.get("profiles", []))
    if not runs:
        print("no b04_tp2_*.json yet — skipping TP=2 figures (a)-(d); only (e) b04_tp1_oom.png drawn")
        return
    all_concs = sorted({g(p, "concurrency") for _, _, _, prof in runs.values() for p in prof})

    def line_panel(yget, ylabel, title, fname):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for key, (label, marker, color, prof) in runs.items():
            xs, ys, yp = [], [], []
            for k in all_concs:
                p = cell(prof, k)
                if p is None:
                    continue
                xs.append(k)
                ys.append(yget(p, "mean"))
                yp.append(yget(p, "p95"))
            if xs:
                ax.plot(xs, ys, marker + "-", color=color, label=f"{label} (mean)")
                ax.plot(xs, yp, marker + "--", color=color, alpha=0.45,
                        label=f"{label} (p95)")
        ax.set_xlabel("concurrency"); ax.set_ylabel(ylabel); ax.set_title(title)
        ax.set_xticks(all_concs); ax.grid(alpha=0.3); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, fname), dpi=DPI)
        plt.close(fig)

    line_panel(lambda p, q: g(p, "ttft_s", q, default=0), "TTFT (s)",
               "B04 — TP=2 TTFT vs concurrency (Qwen2.5-VL-32B, 2x910B2)",
               "b04_conc_ttft.png")
    line_panel(lambda p, q: g(p, "tpot_ms", q, default=0), "TPOT (ms)",
               "B04 — TP=2 TPOT vs concurrency", "b04_conc_tpot.png")

    # (c) throughput
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for key, (label, marker, color, prof) in runs.items():
        xs, ys = [], []
        for k in all_concs:
            p = cell(prof, k)
            if p is None:
                continue
            xs.append(k); ys.append(g(p, "throughput_out_toks", default=0))
        if xs:
            ax.plot(xs, ys, marker + "-", color=color, label=label)
    ax.set_xlabel("concurrency"); ax.set_ylabel("output throughput (tok/s)")
    ax.set_title("B04 — TP=2 output throughput vs concurrency")
    ax.set_xticks(all_concs); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "b04_conc_throughput.png"), dpi=DPI)
    plt.close(fig)

    # (d) phase-split proxy: TTFT bars per conc/kind + delta vs text2000
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    width = 0.25
    x = range(len(all_concs))
    for i, (key, (label, marker, color, prof)) in enumerate(runs.items()):
        ys = []
        for k in all_concs:
            p = cell(prof, k)
            ys.append(g(p, "ttft_s", "mean", default=0) if p else 0)
        bars = ax.bar([xi + (i - 1) * width for xi in x], ys, width,
                      label=label, color=color)
        for b, y in zip(bars, ys):
            if y:
                ax.text(b.get_x() + b.get_width() / 2, y, f"{y:.2f}",
                        ha="center", va="bottom", fontsize=7)
    if "text2000" in runs:
        base = {g(p, "concurrency"): g(p, "ttft_s", "mean", default=0)
                for p in runs["text2000"][3]}
        for key, (label, marker, color, prof) in runs.items():
            if key == "text2000":
                continue
            for k in all_concs:
                p = cell(prof, k)
                if p and base.get(k):
                    d = g(p, "ttft_s", "mean", default=0) - base[k]
                    ax.annotate(f"+{d:.2f}s", (k, g(p, "ttft_s", "mean", default=0)),
                                textcoords="offset points", xytext=(0, 14),
                                fontsize=7, color=color, ha="center")
    ax.set_xticks(list(x)); ax.set_xticklabels([f"conc {c}" for c in all_concs])
    ax.set_ylabel("TTFT mean (s)")
    ax.set_title("B04 — TTFT phase-split proxy: vision+image-prefill delta vs text2000\n"
                 "(delta conflates prompt-length difference; see attribution note in report)")
    ax.grid(alpha=0.3, axis="y"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "b04_phase_split.png"), dpi=DPI)
    plt.close(fig)

    print("b04 figs done:", sorted(os.listdir(FIG_DIR)))


if __name__ == "__main__":
    main()