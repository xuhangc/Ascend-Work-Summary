# -*- coding: utf-8 -*-
# A02 图表生成: 读 数据/*.json → 图表/*.png (English labels, 防中文字体问题)
# 输入: {tag}.json(训练) / {tag}_eval.json(评估) / {tag}_delta.json(权重漂移)
import os, json, glob, math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "数据")
FIGS = os.path.join(ROOT, "图表")
os.makedirs(FIGS, exist_ok=True)

TRAIN_TAGS = ["v1_lr1e5", "v1_lr5e-6", "v1_lr3e-5", "v1_lr1e-4",
              "v1_ep1", "v1_ep3", "v1_single", "v1_nomask", "v2_main"]
EVAL_TAGS = ["base"] + TRAIN_TAGS
COLORS = {"v1_lr1e5": "#1f77b4", "v1_lr5e-6": "#9ecae1", "v1_lr3e-5": "#ff7f0e",
          "v1_lr1e-4": "#d62728", "v1_ep1": "#2ca02c", "v1_ep3": "#98df8a",
          "v1_single": "#9467bd", "v1_nomask": "#8c564b", "v2_main": "#e377c2",
          "base": "#7f7f7f"}

def load():
    train, ev, delta = {}, {}, {}
    for t in TRAIN_TAGS:
        p = os.path.join(DATA, f"{t}.json")
        if os.path.exists(p):
            train[t] = json.load(open(p, encoding="utf-8"))
    for t in EVAL_TAGS:
        p = os.path.join(DATA, f"{t}_eval.json")
        if os.path.exists(p):
            ev[t] = json.load(open(p, encoding="utf-8"))
    for t in ["v1_lr1e5", "v2_main"]:
        p = os.path.join(DATA, f"{t}_delta.json")
        if os.path.exists(p):
            delta[t] = json.load(open(p, encoding="utf-8"))
    return train, ev, delta

def fig_loss_curves(train):
    tags = [t for t in TRAIN_TAGS if t in train and train[t].get("loss_curve")]
    if not tags:
        return None
    fig, ax = plt.subplots(figsize=(8, 5))
    for t in tags:
        d = train[t]
        x = d.get("step_ts") or list(range(1, len(d["loss_curve"]) + 1))
        if d.get("step_ts"):
            x = [v / 60.0 for v in x]  # minutes
        ax.plot(x, d["loss_curve"], label=t, color=COLORS.get(t), lw=1.6)
    ax.set_xlabel("training time (min)")
    ax.set_ylabel("train loss (per optimizer step)")
    ax.set_title("A02 full-parameter SFT loss curves (Qwen3-8B, Ascend 910B2)")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p = os.path.join(FIGS, "a02_loss_curves.png")
    fig.savefig(p, dpi=130); plt.close(fig)
    return p

def fig_eval_comparison(ev):
    tags = [t for t in EVAL_TAGS if t in ev]
    if not tags:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    # (a) eval_loss
    ax = axes[0]
    vals = [ev[t]["eval_loss"] for t in tags]
    bars = ax.bar(range(len(tags)), vals, color=[COLORS.get(t, "#1f77b4") for t in tags])
    ax.set_xticks(range(len(tags)))
    ax.set_xticklabels(tags, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("eval loss (master_eval_120, prompt-masked)")
    ax.set_title("(a) Held-out eval loss (lower = better)")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
    # (b) probes grouped
    ax = axes[1]
    metrics = [("math_em", "math EM"), ("sentiment_acc", "sentiment acc"), ("trans_hit80", "trans hit@0.8")]
    width = 0.8 / len(metrics)
    for j, (mk, ml) in enumerate(metrics):
        xs = [i + j * width for i in range(len(tags))]
        ys = [ev[t].get("probes", {}).get(mk, 0) for t in tags]
        ax.bar(xs, ys, width=width, label=ml)
    ax.set_xticks([i + 0.3 for i in range(len(tags))])
    ax.set_xticklabels(tags, rotation=30, ha="right", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("probe score")
    ax.set_title("(b) Auto-scored probes (80 generations/run)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    p = os.path.join(FIGS, "a02_eval_comparison.png")
    fig.savefig(p, dpi=130); plt.close(fig)
    return p

def fig_system_scaling(train):
    s, d = train.get("v1_single"), train.get("v1_lr1e5")
    if not s or not d:
        return None
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    labels = ["1 card", "2 cards (DDP)"]
    gs = [s["tok_per_s"] * s.get("world", 1), d["tok_per_s"] * d.get("world", 1)]
    axes[0].bar(labels, gs, color=["#9467bd", "#1f77b4"])
    axes[0].set_ylabel("global tok/s"); axes[0].set_title("(a) Throughput")
    for i, v in enumerate(gs):
        axes[0].text(i, v, f"{v:.0f}", ha="center", va="bottom", fontsize=8)
    axes[1].bar(labels, [s["train_s"], d["train_s"]], color=["#9467bd", "#1f77b4"])
    axes[1].set_ylabel("train wall-time (s)"); axes[1].set_title("(b) Wall time")
    for i, v in enumerate([s["train_s"], d["train_s"]]):
        axes[1].text(i, v, f"{v:.0f}", ha="center", va="bottom", fontsize=8)
    axes[2].bar(labels, [s["peak_alloc_GB"], d["peak_alloc_GB"]], color=["#9467bd", "#1f77b4"])
    axes[2].axhline(64, color="r", ls="--", lw=1); axes[2].text(1.3, 64.5, "64GB HBM", color="r", fontsize=8)
    axes[2].set_ylabel("peak NPU alloc (GB/card)"); axes[2].set_title("(c) Memory per card")
    for i, v in enumerate([s["peak_alloc_GB"], d["peak_alloc_GB"]]):
        axes[2].text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    fig.suptitle("A02 system scaling: same config, 1 vs 2 cards (v1 dataset)", y=1.02)
    fig.tight_layout()
    p = os.path.join(FIGS, "a02_system_scaling.png")
    fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig)
    return p

def fig_weight_delta(delta):
    if not delta:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    # (a) top modules by rel drift (v2_main)
    t = "v2_main" if "v2_main" in delta else list(delta.keys())[0]
    bm = delta[t].get("by_module", {})
    items = sorted(bm.items(), key=lambda kv: -kv[1]["rel"])[:12]
    ax = axes[0]
    ax.barh([k for k, _ in items][::-1], [v["rel"] * 100 for _, v in items][::-1], color="#e377c2")
    ax.set_xlabel("relative weight drift ||dW||/||W|| (%)")
    ax.set_title(f"(a) Top modules by drift ({t})")
    ax.tick_params(labelsize=7)
    # (b) per-layer rel drift (both runs)
    ax = axes[1]
    for tag, d in delta.items():
        bl = d.get("by_layer", {})
        layers = sorted([k for k in bl if k.startswith("layer")], key=lambda x: int(x[5:]))
        if not layers:
            continue
        ax.plot([int(k[5:]) for k in layers], [bl[k]["rel"] * 100 for k in layers],
                label=tag, color=COLORS.get(tag), lw=1.6)
    ax.set_xlabel("layer index"); ax.set_ylabel("rel drift (%)")
    ax.set_title("(b) Per-layer weight drift")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout()
    p = os.path.join(FIGS, "a02_weight_delta.png")
    fig.savefig(p, dpi=130); plt.close(fig)
    return p

def main():
    train, ev, delta = load()
    print(f"loaded: train={list(train.keys())} eval={list(ev.keys())} delta={list(delta.keys())}")
    outs = []
    for fn in (fig_loss_curves, fig_eval_comparison, fig_system_scaling, fig_weight_delta):
        try:
            p = fn(train) if fn is fig_loss_curves else fn(ev) if fn is fig_eval_comparison else \
                fn(train) if fn is fig_system_scaling else fn(delta)
            if p:
                outs.append(p)
                print("WROTE", p)
        except Exception as e:
            print("FIG-FAIL", fn.__name__, repr(e))
    # summary table
    print("\n=== SUMMARY ===")
    print(f"{'tag':14s} {'lr':>7s} {'ep':>3s} {'world':>5s} {'steps':>6s} {'loss10':>8s} {'eval':>7s} "
          f"{'math':>6s} {'sent':>6s} {'trans':>6s} {'peakGB':>7s} {'tok/s':>6s} {'train_s':>8s}")
    for t in ["base"] + TRAIN_TAGS:
        tr, e = train.get(t), ev.get(t)
        if not tr and not e:
            continue
        pr = (e or {}).get("probes", {})
        print(f"{t:14s} {str((tr or {}).get('lr','')):>7s} {str((tr or {}).get('epochs','')):>3s} "
              f"{str((tr or {}).get('world','')):>5s} {str((tr or {}).get('total_steps','')):>6s} "
              f"{str((tr or {}).get('mean_loss_last10','')):>8s} {str((e or {}).get('eval_loss','')):>7s} "
              f"{str(pr.get('math_em','')):>6s} {str(pr.get('sentiment_acc','')):>6s} "
              f"{str(pr.get('trans_hit80','')):>6s} {str((tr or {}).get('peak_alloc_GB','')):>7s} "
              f"{str((tr or {}).get('tok_per_s','')):>6s} {str((tr or {}).get('train_s','')):>8s}")

if __name__ == "__main__":
    main()