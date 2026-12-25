"""A09 figures: instruction-following compliance (Qwen3.5-4B SFT/DPO).
Reads a09_metrics.json (default: ../数据/a09_metrics.json), writes 4 PNGs
to ../图表 (default). English labels (font-safe). Usage:
    python3 make_a09_figs.py [metrics_path] [figs_dir]
"""
import os, sys, json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # 代码/ 位于 A09_指令遵循Qwen3.5-4B/ 内

METRICS_PATH = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "数据", "a09_metrics.json")
FIGS = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "图表")
os.makedirs(FIGS, exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "font.size": 9})

CONFIGS = ["base", "sft", "full"]
COLORS = {"base": "#8172B3", "sft": "#4C72B0", "full": "#55A868"}
VISIBLE_TYPES = ["max_chars", "json_format", "include_kw", "exclude_kw", "lang_zh", "numbered_list"]
HELDOUT_TYPES = ["min_chars", "n_paragraphs", "startswith", "no_punct"]
FAMILY_ORDER = ["qa", "write", "rewrite", "translate", "summary"]

# ---- load metrics (defensive) ----
if not os.path.exists(METRICS_PATH):
    print(f"[warn] metrics file not found: {METRICS_PATH} (writing empty figures)")
    d = {}
else:
    with open(METRICS_PATH) as f:
        d = json.load(f)
    print(f"loaded metrics: {METRICS_PATH}")

bench = d.get("bench") or {}
present = [c for c in CONFIGS if isinstance(bench.get(c), dict)]
gap_tbl = d.get("generalization_gap") or {}
print("bench configs present:", present or "(none)")


def rate_of(entry):
    """rate from a {compliant, n, rate} entry; falls back to compliant/n."""
    if not isinstance(entry, dict):
        return None
    if entry.get("rate") is not None:
        try:
            return float(entry["rate"])
        except (TypeError, ValueError):
            pass
    try:
        n = entry.get("n", 0)
        return entry.get("compliant", 0) / n if n else None
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def ordered_types():
    """Visible types first, then held-out, then any extras (sorted)."""
    seen = set()
    for c in present:
        seen.update((bench[c].get("by_type") or {}).keys())
    ordered = [t for t in VISIBLE_TYPES + HELDOUT_TYPES if t in seen]
    ordered += sorted(t for t in seen if t not in VISIBLE_TYPES + HELDOUT_TYPES)
    return ordered


def gap_for(cfg):
    """Generalization gap (visible_gain - heldout_gain, as written by a09_train_npu.py).
    Prefer the stored gap field; fall back to gains, then to raw bench rates."""
    g = gap_tbl.get(cfg) if isinstance(gap_tbl, dict) else None
    if isinstance(g, dict):
        if g.get("gap") is not None:
            return g["gap"]
        if g.get("visible_gain") is not None and g.get("heldout_gain") is not None:
            return g["visible_gain"] - g["heldout_gain"]
    if cfg != "base" and "base" in bench and cfg in bench:
        bv, bh = rate_of(bench["base"].get("visible")), rate_of(bench["base"].get("heldout"))
        cv, ch = rate_of(bench[cfg].get("visible")), rate_of(bench[cfg].get("heldout"))
        if None not in (bv, bh, cv, ch):
            return (cv - bv) - (ch - bh)
    return None


def grouped_bars(ax, categories, series, ylabel, title):
    """series: list of (label, color, [values or None per category]). Returns bar rects."""
    n, k = len(categories), len(series)
    w = 0.8 / max(k, 1)
    x = list(range(n))
    for j, (label, color, vals) in enumerate(series):
        offset = (j - (k - 1) / 2) * w
        bars = ax.bar([xi + offset for xi in x],
                      [v if v is not None else 0.0 for v in vals],
                      width=w, color=color, label=label, edgecolor="white", linewidth=0.5)
        for xi, v in zip(x, vals):
            if v is not None:
                ax.text(xi + offset, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, rotation=25, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1.12)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    if series:
        ax.legend(fontsize=8)
    return x


written = []

# ---- 1. compliance by constraint type ----
types = ordered_types()
fig, ax = plt.subplots(figsize=(11.0, 3.8))
if types and present:
    series = []
    for c in present:
        bt = bench[c].get("by_type") or {}
        series.append((c, COLORS[c], [rate_of(bt.get(t)) for t in types]))
    xs = grouped_bars(ax, types, series, "compliance rate", "A09: compliance by constraint type")
    n_vis = sum(1 for t in types if t in VISIBLE_TYPES)
    if n_vis and n_vis < len(types):
        ax.axvline(n_vis - 0.5, color="#C44E52", ls="--", lw=1.2)
        ax.text(n_vis - 0.5, 1.06, "held-out", color="#C44E52", ha="center", va="bottom", fontsize=9)
else:
    ax.text(0.5, 0.5, "no bench data", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("A09: compliance by constraint type")
fig.tight_layout()
p1 = os.path.join(FIGS, "a09_compliance_by_type.png")
fig.savefig(p1); plt.close(fig); written.append(p1)

# ---- 2. visible vs held-out ----
fig, ax = plt.subplots(figsize=(6.4, 3.8))
if present:
    series = []
    for c in present:
        series.append((c, COLORS[c], [rate_of(bench[c].get("visible")),
                                       rate_of(bench[c].get("heldout"))]))
    xs = grouped_bars(ax, ["visible", "held-out"], series, "compliance rate",
                      "A09: visible vs held-out compliance")
    # annotate generalization gap above each non-base config's group
    k = len(series)
    w = 0.8 / max(k, 1)
    for j, c in enumerate(present):
        if c == "base":
            continue
        g = gap_for(c)
        if g is not None:
            offset = (j - (k - 1) / 2) * w
            ax.text(1 + offset, 1.12, f"{c} gap={g:+.3f}", ha="center", va="bottom",
                    fontsize=9, color=COLORS[c], fontweight="bold")
    ax.set_ylim(0, 1.28)
else:
    ax.text(0.5, 0.5, "no bench data", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("A09: visible vs held-out compliance")
fig.tight_layout()
p2 = os.path.join(FIGS, "a09_visible_vs_heldout.png")
fig.savefig(p2); plt.close(fig); written.append(p2)

# ---- 3. training curves (SFT | DPO) ----
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
sft_hist = d.get("sft_history") or []
if sft_hist:
    ep = [r.get("epoch", i + 1) for i, r in enumerate(sft_hist)]
    axes[0].plot(ep, [r.get("train_loss") for r in sft_hist], "o-", color="#4C72B0", label="train loss")
    axes[0].plot(ep, [r.get("val_loss") for r in sft_hist], "s--", color="#DD8452", label="val loss")
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("loss")
    axes[0].set_title("SFT loss")
    axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)
else:
    axes[0].text(0.5, 0.5, "not run", ha="center", va="center", transform=axes[0].transAxes)
    axes[0].set_title("SFT loss")
dpo_hist = d.get("dpo_history") or []
if dpo_hist:
    ep = [r.get("epoch", i + 1) for i, r in enumerate(dpo_hist)]
    axes[1].plot(ep, [r.get("train_loss") for r in dpo_hist], "o-", color="#4C72B0", label="train loss")
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("DPO train loss")
    axr = axes[1].twinx()
    axr.plot(ep, [r.get("reward_acc") for r in dpo_hist], "s-", color="#55A868", label="reward acc")
    axr.plot(ep, [r.get("reward_margin") for r in dpo_hist], "^--", color="#C44E52", label="reward margin")
    axr.set_ylabel("reward acc / margin")
    axes[1].set_title("DPO loss and reward")
    h1, l1 = axes[1].get_legend_handles_labels()
    h2, l2 = axr.get_legend_handles_labels()
    axes[1].legend(h1 + h2, l1 + l2, fontsize=8, loc="best")
    axes[1].grid(alpha=0.3)
else:
    axes[1].text(0.5, 0.5, "not run", ha="center", va="center", transform=axes[1].transAxes)
    axes[1].set_title("DPO loss and reward")
fig.tight_layout()
p3 = os.path.join(FIGS, "a09_training_curves.png")
fig.savefig(p3); plt.close(fig); written.append(p3)

# ---- 4. compliance by family ----
fams = set()
for c in present:
    fams.update((bench[c].get("by_family") or {}).keys())
families = [f for f in FAMILY_ORDER if f in fams] + sorted(f for f in fams if f not in FAMILY_ORDER)
fig, ax = plt.subplots(figsize=(8.4, 3.8))
if families and present:
    series = []
    for c in present:
        bf = bench[c].get("by_family") or {}
        series.append((c, COLORS[c], [rate_of(bf.get(f)) for f in families]))
    grouped_bars(ax, families, series, "compliance rate", "A09: compliance by task family")
else:
    ax.text(0.5, 0.5, "no bench data", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("A09: compliance by task family")
fig.tight_layout()
p4 = os.path.join(FIGS, "a09_family_compliance.png")
fig.savefig(p4); plt.close(fig); written.append(p4)

# ---- summary ----
print("\n=== A09 summary ===")
print(f"tag={d.get('tag')} model={d.get('model')} stage={d.get('stage')} "
      f"lora_r={d.get('lora_r')} seed={d.get('seed')} seqlen={d.get('seqlen')} "
      f"n_sft={d.get('n_sft')} n_dpo={d.get('n_dpo')} n_bench={d.get('n_bench')} "
      f"train_s={d.get('train_s')} peak_alloc_GB={d.get('peak_alloc_GB')} device={d.get('device')}")
for c in present:
    b = bench[c]
    print(f"  {c:5s} overall={b.get('overall')} n={b.get('n')} "
          f"visible={rate_of(b.get('visible'))} heldout={rate_of(b.get('heldout'))} "
          f"gap={gap_for(c)} mean_out_tokens={b.get('mean_out_tokens')} bench_s={b.get('bench_s')}")
print("sft epochs:", len(sft_hist), " dpo epochs:", len(dpo_hist))
print("\nA09 figures written:")
for p in written:
    print(" ", p)
