#!/usr/bin/env python3
"""make_b11_figs.py — B11 (Qwen3-14B chunked prefill + continuous batching) 出图。

读 数据/b11_{default,nochunk,fixedbatch}.json (serve_bench schema, 9 profiles each)
+ 数据/b11_*_blocking.json (队头阻塞探针: solo/long/inflight TTFT)。
出 4 图到 图表/: phase_ttft / phase_tpot / phase_throughput / blocking。
缺文件自动跳过, 不报错。英文标签防字体问题。
"""
import json, glob, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "数据")
FIGS = os.path.join(ROOT, "图表")
os.makedirs(FIGS, exist_ok=True)

PHASES = [("default", "default (ascend stack)", "#1f77b4"),
          ("nochunk", "no-chunked-prefill", "#ff7f0e"),
          ("fixedbatch", "fixed-batch (max-num-seqs 4)", "#2ca02c")]
INPUTS = [200, 1000, 4000]
CONCS = [1, 4, 8]

runs = {}
for ph, _, _ in PHASES:
    p = os.path.join(DATA, f"b11_{ph}.json")
    if os.path.exists(p):
        runs[ph] = json.load(open(p))
blocking = {}
for f in glob.glob(os.path.join(DATA, "b11_*_blocking.json")):
    ph = os.path.basename(f)[len("b11_"):-len("_blocking.json")]
    blocking[ph] = json.load(open(f))

print("loaded bench runs:", sorted(runs.keys()))
print("loaded blocking probes:", sorted(blocking.keys()))


def cell(run, input_tok, conc):
    for p in run.get("profiles", []):
        if p.get("input_tokens") == input_tok and p.get("concurrency") == conc:
            return p
    return None


def grouped(field, ylabel, fname, title, log=False):
    """grouped bars: x = 9 (input,conc) cells, one bar per phase."""
    cells = [(i, c) for i in INPUTS for c in CONCS]
    x = range(len(cells))
    w = 0.8 / max(1, len([p for p in PHASES if p[0] in runs]))
    fig, ax = plt.subplots(figsize=(11, 5))
    for k, (ph, label, color) in enumerate([p for p in PHASES if p[0] in runs]):
        vals, ok = [], []
        for i, c in cells:
            p = cell(runs[ph], i, c)
            if p and field[0] in p and p[field[0]]:
                v = p[field[0]][field[1]] if isinstance(p[field[0]], dict) else p[field[0]]
                vals.append(v); ok.append(True)
            else:
                vals.append(0); ok.append(False)
        pos = [xi + (k - len([q for q in PHASES if q[0] in runs]) / 2 - 0.5) * w + w / 2 for xi in x]
        ax.bar(pos, vals, width=w * 0.9, label=label, color=color)
        for xi, v, o in zip(pos, vals, ok):
            if o:
                ax.text(xi, v, f"{v:.3g}", ha="center", va="bottom", fontsize=6, rotation=90)
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"in{i}\nc{c}" for i, c in cells])
    ax.set_xlabel("prompt tokens / concurrency")
    ax.set_ylabel(ylabel)
    if log:
        ax.set_yscale("log")
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, fname), dpi=150)
    plt.close(fig)
    print("wrote", fname)


if runs:
    grouped(("ttft_s", "mean"), "TTFT mean (s)", "b11_phase_ttft.png",
            "B11 TTFT mean by phase (Qwen3-14B, thinking off)")
    grouped(("tpot_ms", "mean"), "TPOT mean (ms)", "b11_phase_tpot.png",
            "B11 TPOT mean by phase (Qwen3-14B, thinking off)")
    grouped(("throughput_out_toks", None), "output throughput (tok/s)", "b11_phase_throughput.png",
            "B11 output throughput by phase (Qwen3-14B, thinking off)")

# ---- blocking probe figure
if blocking:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    phs = [p for p in PHASES if p[0] in blocking]
    k = 0
    for ph, label, color in phs:
        b = blocking[ph]
        solo = b.get("solo_ttft_s", [])
        warm = solo[1:] if len(solo) > 1 else solo  # 去掉首条冷启动
        warm_mean = sum(warm) / len(warm) if warm else 0
        infl = b.get("short_ttft_inflight_s", [])
        infl_mean = sum(infl) / len(infl) if infl else 0
        long_t = b.get("long_ttft_s", 0)
        xs = [k, k + 0.25, k + 0.5]
        ax1.bar(xs, [warm_mean, infl_mean, long_t], width=0.22, color=color, label=label)
        ax1.set_xticks(range(len(phs)))
        delta = infl_mean - warm_mean
        ax2.bar(k, delta * 1000, width=0.5, color=color)
        ax2.text(k, delta * 1000, f"{delta*1000:+.0f}ms", ha="center",
                 va="bottom" if delta >= 0 else "top", fontsize=9)
        k += 1
    ax1.set_xticklabels([blocking[p[0]].get("tag", p[0]) for p in phs], fontsize=8)
    ax1.set_ylabel("TTFT (s)")
    ax1.set_title("Blocking probe: solo-warm vs short-inflight vs long\n(warm solo = mean of solo_ttft_s[1:], cold first excluded)")
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", alpha=0.3)
    ax2.axhline(0, color="k", lw=0.8)
    ax2.set_xticks(range(len(phs)))
    ax2.set_xticklabels([blocking[p[0]].get("tag", p[0]) for p in phs], fontsize=8)
    ax2.set_ylabel("short-request TTFT delta (ms)")
    ax2.set_title("Head-of-line blocking: short TTFT inflation vs warm solo")
    ax2.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "b11_blocking.png"), dpi=150)
    plt.close(fig)
    print("wrote b11_blocking.png")

# ---- summary table
print("\n%-22s %8s %8s %10s %10s" % ("tag", "in/conc", "TTFT", "TPOT", "out t/s"))
for ph, _, _ in PHASES:
    if ph not in runs:
        continue
    for i in INPUTS:
        for c in CONCS:
            p = cell(runs[ph], i, c)
            if p:
                print("%-22s %8s %8.3f %10.1f %10.1f" % (
                    runs[ph].get("tag", ph), f"in{i}_c{c}",
                    p["ttft_s"]["mean"], p["tpot_ms"]["mean"], p["throughput_out_toks"]))
for ph in blocking:
    b = blocking[ph]
    solo = b.get("solo_ttft_s", [])
    warm = solo[1:] if len(solo) > 1 else solo
    wm = sum(warm) / len(warm) if warm else 0
    infl = b.get("short_ttft_inflight_s", [])
    im = sum(infl) / len(infl) if infl else 0
    print("%-22s warm_solo=%.3fs inflight=%.3fs delta=%+.3fs long_ttft=%.3fs" % (
        ph, wm, im, im - wm, b.get("long_ttft_s", 0)))
print("DONE make_b11_figs")