#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""make_b06_figs.py — B06 Qwen3-8B three-tier quantization comparison figures.

Reads serve_bench.py outputs from ../数据/ (b06_bf16.json, and when present
b06_w8a8.json / b06_awq.json — any tier that exists is included automatically)
and writes English-labelled PNGs to ../图表/:

  (a) b06_conc_ttft.png        concurrency vs TTFT mean, one line per input length
  (b) b06_conc_tpot.png        concurrency vs TPOT mean, one line per input length
  (c) b06_conc_throughput.png  concurrency vs output throughput, per input length
  (d) b06_tier_throughput.png  bf16 vs w8a8 vs awq output-throughput grouped bars
                               (skipped, without error, when fewer than 2 tiers exist)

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

# (key, filename, display label, marker) — tiers present on disk are used.
TIERS = [
    ("bf16", "b06_bf16.json", "BF16", "o"),
    ("w8a8", "b06_w8a8.json", "W8A8", "s"),
    ("awq", "b06_awq.json", "AWQ", "^"),
]

DPI = 150


def load_tiers():
    """Return {tier_key: (display_label, marker, profiles)} for existing files."""
    loaded = {}
    for key, fname, label, marker in TIERS:
        path = os.path.join(DATA_DIR, fname)
        if not os.path.exists(path):
            print(f"[skip] {fname} not present yet")
            continue
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        loaded[key] = (label, marker, data["profiles"])
        print(f"[load] {fname}: {len(data['profiles'])} profiles (tag={data.get('tag')})")
    return loaded


def series_by_input(profiles):
    """Group profiles by input_tokens; each list sorted by concurrency."""
    by_in = {}
    for p in profiles:
        by_in.setdefault(p["input_tokens"], []).append(p)
    for v in by_in.values():
        v.sort(key=lambda p: p["concurrency"])
    return by_in


def plot_concurrency_metric(loaded, value_fn, ylabel, title, out_name):
    fig, ax = plt.subplots(figsize=(8, 5))
    any_series = False
    for _key, (label, marker, profiles) in loaded.items():
        for n, ps in sorted(series_by_input(profiles).items()):
            xs = [p["concurrency"] for p in ps]
            ys = [value_fn(p) for p in ps]
            if any(v is None for v in ys):
                continue
            ax.plot(xs, ys, marker=marker, linewidth=2,
                    label=f"{label} input={n} tok")
            any_series = True
    if not any_series:
        print(f"[skip] {out_name}: no usable series")
        plt.close(fig)
        return
    concs = sorted({p["concurrency"] for _, _, ps in loaded.values() for p in ps})
    ax.set_xticks(concs)
    ax.set_xlabel("Concurrency")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(title="Tier / input length", fontsize=9)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, out_name)
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    print(f"[wrote] {out}")


def plot_tier_throughput(loaded):
    """Grouped bars: output throughput per (input, concurrency), one bar per tier."""
    if len(loaded) < 2:
        print(f"[skip] b06_tier_throughput.png: need >=2 tiers, have {len(loaded)} "
              f"({', '.join(loaded) or 'none'}); bf16-only run produces (a)/(b)/(c) only")
        return
    # x categories: (input_tokens, concurrency) common to all loaded tiers
    lookup = {}
    for key, (_, _, profiles) in loaded.items():
        for p in profiles:
            lookup.setdefault((p["input_tokens"], p["concurrency"]), {})[key] = \
                p["throughput_out_toks"]
    cats = sorted(k for k, v in lookup.items() if len(v) == len(loaded)
                  and all(x is not None for x in v.values()))
    if not cats:
        print("[skip] b06_tier_throughput.png: no (input, concurrency) shared by all tiers")
        return
    fig, ax = plt.subplots(figsize=(11, 5.5))
    width = 0.8 / len(loaded)
    for i, (key, (label, _m, _p)) in enumerate(loaded.items()):
        xs = [j + (i - (len(loaded) - 1) / 2) * width for j in range(len(cats))]
        ys = [lookup[c][key] for c in cats]
        ax.bar(xs, ys, width=width, label=label)
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels([f"in={n} c={c}" for n, c in cats], rotation=45, ha="right")
    ax.set_xlabel("Input tokens / concurrency")
    ax.set_ylabel("Output throughput (tok/s)")
    ax.set_title("Output throughput by quantization tier")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(title="Tier")
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "b06_tier_throughput.png")
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    print(f"[wrote] {out}")


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    loaded = load_tiers()
    if not loaded:
        raise SystemExit(f"No tier JSON found in {DATA_DIR}")
    plot_concurrency_metric(
        loaded, lambda p: p["ttft_s"]["mean"], "TTFT mean (s)",
        "Concurrency vs TTFT (Qwen3-8B, Ascend 910B2)", "b06_conc_ttft.png")
    plot_concurrency_metric(
        loaded, lambda p: p["tpot_ms"]["mean"], "TPOT mean (ms)",
        "Concurrency vs TPOT (Qwen3-8B, Ascend 910B2)", "b06_conc_tpot.png")
    plot_concurrency_metric(
        loaded, lambda p: p["throughput_out_toks"], "Output throughput (tok/s)",
        "Concurrency vs output throughput (Qwen3-8B, Ascend 910B2)",
        "b06_conc_throughput.png")
    plot_tier_throughput(loaded)


if __name__ == "__main__":
    main()
