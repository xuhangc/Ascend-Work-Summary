#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""make_b05_figs.py — B05 Qwen3-8B W8A8 single-card serving capacity figures.

Reads serve_bench.py outputs from ../数据/ (b05_w8a8.json, and optionally
b05_w8a8_maxnumseqs32.json) and writes English-labelled PNGs to ../图表/:

  (a) b05_conc_ttft.png        concurrency vs TTFT mean/p95, one line per input length
  (b) b05_conc_tpot.png        concurrency vs TPOT mean/p95, one line per input length
  (c) b05_conc_throughput.png  concurrency vs output throughput, per input length
  (d) b05_knee_maxnumseqs.png  default vs --max-num-seqs 32 comparison (only when
                               the second file exists): TTFT & throughput at each conc

Each run JSON has profiles = list of {concurrency, input_tokens, ttft_s{...},
tpot_ms{...}, throughput_out_toks, ...} — one entry per (input length, conc) cell.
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


def cell(profiles, input_tok, conc):
    for p in profiles:
        if g(p, "input_tokens", default=0) == input_tok and g(p, "concurrency") == conc:
            return p
    return None


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    main_run = load("b05_w8a8.json")
    if main_run is None:
        print("no b05_w8a8.json yet — nothing to draw")
        return
    prof = main_run.get("profiles", [])
    concs = sorted({g(p, "concurrency") for p in prof})
    inputs = sorted({g(p, "input_tokens", default=0) for p in prof})
    colors = plt.cm.viridis([i / max(1, len(inputs) - 1) for i in range(len(inputs))])

    def line_panel(yget, ylabel, title, fname, marker="o"):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for c, col in zip(inputs, colors):
            xs, ys, yp = [], [], []
            for k in concs:
                p = cell(prof, c, k)
                if p is None:
                    continue
                xs.append(k)
                ys.append(yget(p, "mean"))
                yp.append(yget(p, "p95"))
            if not xs:
                continue
            ax.plot(xs, ys, marker + "-", color=col, label=f"input {c} tok (mean)")
            ax.plot(xs, yp, marker + "--", color=col, alpha=0.45,
                    label=f"input {c} tok (p95)")
        ax.set_xlabel("concurrency"); ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xticks(concs); ax.grid(alpha=0.3); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, fname), dpi=DPI)
        plt.close(fig)

    line_panel(lambda p, q: g(p, "ttft_s", q, default=0), "TTFT (s)",
               "B05 W8A8 — TTFT vs concurrency (Qwen3-8B, single 910B2)",
               "b05_conc_ttft.png")
    line_panel(lambda p, q: g(p, "tpot_ms", q, default=0), "TPOT (ms)",
               "B05 W8A8 — TPOT vs concurrency", "b05_conc_tpot.png")

    # (c) throughput (no p95 variant — single aggregate value)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for c, col in zip(inputs, colors):
        xs, ys = [], []
        for k in concs:
            p = cell(prof, c, k)
            if p is None:
                continue
            xs.append(k); ys.append(g(p, "throughput_out_toks", default=0))
        if xs:
            ax.plot(xs, ys, "s-", color=col, label=f"input {c} tok")
    ax.set_xlabel("concurrency"); ax.set_ylabel("output throughput (tok/s)")
    ax.set_title("B05 W8A8 — output throughput vs concurrency")
    ax.set_xticks(concs); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "b05_conc_throughput.png"), dpi=DPI)
    plt.close(fig)

    # (d) knee attribution: default vs --max-num-seqs 32
    alt = load("b05_w8a8_maxnumseqs32.json")
    if alt is not None:
        prof2 = alt.get("profiles", [])
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        for ax, key, ylabel, title in (
                (axes[0], "ttft_s", "TTFT mean (s)", "TTFT: default vs max-num-seqs 32"),
                (axes[1], "throughput_out_toks", "output tok/s",
                 "throughput: default vs max-num-seqs 32")):
            for c, col in zip(inputs, colors):
                xs, y1, y2 = [], [], []
                for k in concs:
                    p1, p2 = cell(prof, c, k), cell(prof2, c, k)
                    if p1 is None or p2 is None:
                        continue
                    xs.append(k)
                    if key == "ttft_s":
                        y1.append(g(p1, "ttft_s", "mean", default=0))
                        y2.append(g(p2, "ttft_s", "mean", default=0))
                    else:
                        y1.append(g(p1, "throughput_out_toks", default=0))
                        y2.append(g(p2, "throughput_out_toks", default=0))
                if xs:
                    ax.plot(xs, y1, "o-", color=col, label=f"in {c} default")
                    ax.plot(xs, y2, "o--", color=col, alpha=0.6, label=f"in {c} mns32")
            ax.set_xlabel("concurrency"); ax.set_ylabel(ylabel); ax.set_title(title)
            ax.set_xticks(concs); ax.grid(alpha=0.3); ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, "b05_knee_maxnumseqs.png"), dpi=DPI)
        plt.close(fig)
    else:
        print("[skip] b05_w8a8_maxnumseqs32.json not present — knee panel skipped")

    print("b05 figs done:", sorted(os.listdir(FIG_DIR)))


if __name__ == "__main__":
    main()