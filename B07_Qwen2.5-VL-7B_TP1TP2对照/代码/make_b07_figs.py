#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""make_b07_figs.py — B07 Qwen2.5-VL-7B TP=1 vs TP=2 comparison figures.

Reads serve_bench_vl.py outputs from ../数据/:
  b07_tp1_{text2000,img512,img1024}.json / b07_tp2_{...}.json
  b07_tp1_hbm_peak.txt / b07_tp2_hbm_peak.txt (peak HBM per phase)
and writes English-labelled PNGs to ../图表/:

  (a) b07_ttft_tp1_tp2.png       grouped bars TTFT mean, TP=1 vs TP=2 per (kind, conc)
  (b) b07_tpot_tp1_tp2.png       grouped bars TPOT mean
  (c) b07_throughput_tp1_tp2.png grouped bars output throughput
  (d) b07_tradeoff.png           the trade-off: peak-HBM saving % (TP2 per card vs
                                 TP1) alongside throughput change % per input kind

Paths are resolved relative to this file, so it can be run from any cwd.
"""
import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE, "数据")
FIG_DIR = os.path.join(BASE, "图表")
DPI = 150

KINDS = [("text2000", "text ~2000 tok"), ("img512", "512x512 img"), ("img1024", "1024x1024 img")]


def load(fname):
    path = os.path.join(DATA_DIR, fname)
    if not os.path.exists(path):
        print(f"[skip] {fname} not present yet")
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


def peak_hbm_gb(tp):
    """Parse ../数据/b07_tp{N}_hbm_peak.txt for the largest GB/MB value."""
    path = os.path.join(DATA_DIR, f"b07_tp{tp}_hbm_peak.txt")
    if not os.path.exists(path):
        return None
    txt = open(path, encoding="utf-8", errors="replace").read()
    best = None
    for num, unit in re.findall(r"([0-9]+(?:\.[0-9]+)?)\s*(GB|MB|GiB|MiB)", txt, re.I):
        v = float(num)
        if unit.upper().startswith("G"):
            v_gb = v
        else:
            v_gb = v / 1024.0
        if best is None or v_gb > best:
            best = v_gb
    return best


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    data = {}  # (tp, kind) -> profiles list
    for tp in (1, 2):
        for kind, _ in KINDS:
            r = load(f"b07_tp{tp}_{kind}.json")
            if r is not None:
                data[(tp, kind)] = r.get("profiles", [])
    if not data:
        print("no b07_tp*_*.json yet — nothing to draw")
        return
    kinds = [k for k, _ in KINDS if any((tp, k) in data for tp in (1, 2))]
    all_concs = sorted({g(p, "concurrency") for profs in data.values() for p in profs})

    def bar_panel(getter, ylabel, title, fname):
        groups = [(kind, c) for kind in kinds for c in all_concs]
        fig, ax = plt.subplots(figsize=(max(8, 1.1 * len(groups)), 4.6))
        width = 0.38
        x = range(len(groups))
        for i, (tp, color, label) in enumerate([(1, "tab:blue", "TP=1"), (2, "tab:green", "TP=2")]):
            ys = []
            for kind, c in groups:
                p = cell(data.get((tp, kind), []), c)
                ys.append(getter(p) if p else 0)
            bars = ax.bar([xi + (i - 0.5) * width for xi in x], ys, width,
                          label=label, color=color)
            for b, y in zip(bars, ys):
                if y:
                    ax.text(b.get_x() + b.get_width() / 2, y, f"{y:.2f}" if y < 100 else f"{y:.0f}",
                            ha="center", va="bottom", fontsize=6, rotation=90)
        ax.set_xticks(list(x))
        ax.set_xticklabels([f"{k}\nc{c}" for k, c in groups], fontsize=7)
        ax.set_ylabel(ylabel); ax.set_title(title)
        ax.grid(alpha=0.3, axis="y"); ax.legend()
        fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, fname), dpi=DPI)
        plt.close(fig)

    bar_panel(lambda p: g(p, "ttft_s", "mean", default=0), "TTFT mean (s)",
              "B07 — TTFT: TP=1 vs TP=2 (Qwen2.5-VL-7B, 910B2)", "b07_ttft_tp1_tp2.png")
    bar_panel(lambda p: g(p, "tpot_ms", "mean", default=0), "TPOT mean (ms)",
              "B07 — TPOT: TP=1 vs TP=2", "b07_tpot_tp1_tp2.png")
    bar_panel(lambda p: g(p, "throughput_out_toks", default=0), "output tok/s",
              "B07 — output throughput: TP=1 (single card) vs TP=2 (global)",
              "b07_throughput_tp1_tp2.png")

    # (d) trade-off panel: HBM saving % + throughput change %
    p1, p2 = peak_hbm_gb(1), peak_hbm_gb(2)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    ax = axes[0]
    if p1 and p2:
        saving = (p1 - p2 / 2.0) / p1 * 100.0  # TP2 peak per card vs TP1 single card
        ax.bar(["TP=1 peak", "TP=2 peak / card"], [p1, p2 / 2.0],
               color=["tab:blue", "tab:green"])
        ax.set_ylabel("peak HBM (GB)")
        ax.set_title(f"B07 — peak HBM: TP2 per-card saves {saving:.1f}%\n"
                     f"(TP1 {p1:.1f} GB vs TP2 {p2:.1f} GB aggregate / 2 cards)")
        for i, v in enumerate([p1, p2 / 2.0]):
            ax.text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
    else:
        ax.text(0.5, 0.5, "hbm_peak.txt not available yet", ha="center", va="center",
                transform=ax.transAxes)
        ax.set_title("B07 — peak HBM (pending)")
    ax.grid(alpha=0.3, axis="y")

    ax = axes[1]
    # throughput change per kind at each conc (TP2 global vs TP1)
    changed = []
    labels = []
    for kind, klabel in KINDS:
        if kind not in kinds:
            continue
        for c in all_concs:
            a = cell(data.get((1, kind), []), c)
            b = cell(data.get((2, kind), []), c)
            if a and b:
                ta = g(a, "throughput_out_toks", default=0)
                tb = g(b, "throughput_out_toks", default=0)
                if ta > 0:
                    changed.append((tb - ta) / ta * 100.0)
                    labels.append(f"{kind}\nc{c}")
    if changed:
        cols = ["tab:red" if v < 0 else "tab:green" for v in changed]
        ax.bar(range(len(changed)), changed, color=cols)
        ax.set_xticks(range(len(changed)))
        ax.set_xticklabels(labels, fontsize=6, rotation=90)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_ylabel("TP2 vs TP1 throughput change (%)")
        ax.set_title("B07 — throughput trade-off (negative = loss)")
        ax.grid(alpha=0.3, axis="y")
    else:
        ax.text(0.5, 0.5, "no paired TP1/TP2 throughput yet", ha="center", va="center",
                transform=ax.transAxes)
        ax.set_title("B07 — throughput trade-off (pending)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "b07_tradeoff.png"), dpi=DPI)
    plt.close(fig)

    print("b07 figs done:", sorted(os.listdir(FIG_DIR)))


if __name__ == "__main__":
    main()