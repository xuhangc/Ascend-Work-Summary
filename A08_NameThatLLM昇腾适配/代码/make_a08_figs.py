#!/usr/bin/env python3
"""A08 Name-That-LLM 昇腾适配 — 图表生成（训练完成后运行）。

读取 数据/*metrics*.json（a08_train_npu.py 产出的 metrics.json 副本），输出 4 张图到 图表/：
  a08_loss_curve.png    每 epoch 训练损失 + 验证 CE（双轴）
  a08_val_metrics.png   验证 balanced-acc / macro-F1 曲线（含随机基线 1/K 参考线）
  a08_confusion.png     最佳 epoch 的 18×18 混淆矩阵热图（行=真值，列=预测）
  a08_throughput.png    每 epoch 墙钟秒（柱）+ tok/s（线，双轴）

用法: python3 make_a08_figs.py   （在任意目录运行均可，路径相对本文件解析）
English labels only（防容器/服务器字体问题）。
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "数据")
FIGS = os.path.join(ROOT, "图表")
os.makedirs(FIGS, exist_ok=True)


def load_runs():
    runs = {}
    for p in sorted(glob.glob(os.path.join(DATA, "*metrics*.json"))):
        try:
            with open(p) as f:
                m = json.load(f)
            tag = m.get("tag") or os.path.splitext(os.path.basename(p))[0]
            runs[tag] = m
        except Exception as e:
            print(f"[skip] {p}: {e}")
    return runs


def main():
    runs = load_runs()
    if not runs:
        print(f"[warn] no *metrics*.json found under {DATA}; nothing to plot.")
        return
    print(f"[info] loaded {len(runs)} run(s): {sorted(runs)}")
    colors = plt.cm.tab10.colors

    for ci, (tag, m) in enumerate(sorted(runs.items())):
        c = colors[ci % 10]
        hist = m.get("history") or []
        if not hist:
            print(f"[warn] {tag}: empty history (dry run?), skip curves")
            continue
        eps = [h["epoch"] for h in hist]

        # ---- 1. loss curve (train loss + val CE, twin axis)
        fig, ax1 = plt.subplots(figsize=(6.4, 4.2))
        ax1.plot(eps, [h["train_loss"] for h in hist], "o-", color=c,
                 label="train loss")
        ax1.set_xlabel("epoch"); ax1.set_ylabel("train loss", color=c)
        ax1.tick_params(axis="y", labelcolor=c)
        ax2 = ax1.twinx()
        ax2.plot(eps, [h["val_ce"] for h in hist], "s--", color="gray",
                 alpha=0.8, label="val CE")
        ax2.set_ylabel("val cross-entropy", color="gray")
        ax2.tick_params(axis="y", labelcolor="gray")
        ax1.set_title(f"A08 loss curves — {tag} ({m.get('model','?').split('/')[-1]})")
        fig.tight_layout()
        fig.savefig(os.path.join(FIGS, "a08_loss_curve.png"), dpi=130)
        plt.close(fig)

        # ---- 2. val metrics vs chance level
        K = m.get("n_classes") or 18
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        ax.plot(eps, [h["val_balanced_acc"] for h in hist], "o-", color=c,
                label="balanced acc")
        ax.plot(eps, [h["val_macro_f1"] for h in hist], "s--", color=c,
                alpha=0.65, label="macro F1")
        ax.axhline(1.0 / K, color="red", ls=":", lw=1.2,
                   label=f"chance (1/{K})")
        best = m.get("best") or {}
        if best:
            ax.axhline(best.get("balanced_acc", -1), color="green", ls="-.",
                       lw=1.0, alpha=0.7)
        ax.set_xlabel("epoch"); ax.set_ylabel("metric")
        ax.set_ylim(0, 1.02)
        ax.set_title(f"A08 validation — {tag} (best BA={best.get('balanced_acc', float('nan')):.4f})")
        ax.legend(loc="lower right", fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(FIGS, "a08_val_metrics.png"), dpi=130)
        plt.close(fig)

        # ---- 3. confusion matrix (best epoch)
        cm = best.get("confusion")
        labels = m.get("labels") or [str(i) for i in range(K)]
        if cm is not None and len(cm) == K:
            cm = np.array(cm)
            fig, ax = plt.subplots(figsize=(7.6, 6.4))
            im = ax.imshow(cm, cmap="Blues")
            ax.set_xticks(range(K)); ax.set_yticks(range(K))
            ax.set_xticklabels(labels, rotation=90, fontsize=7)
            ax.set_yticklabels(labels, fontsize=7)
            ax.set_xlabel("predicted"); ax.set_ylabel("true")
            ax.set_title(f"A08 confusion — {tag} (best epoch {best.get('epoch','?')}, "
                         f"correct {best.get('correct','?')}/{best.get('total','?')})")
            vmax = max(1, int(cm.max()))
            for i in range(K):
                for j in range(K):
                    v = int(cm[i][j])
                    if v > 0:
                        ax.text(j, i, str(v), ha="center", va="center",
                                fontsize=6,
                                color="white" if v > vmax * 0.55 else "black")
            fig.colorbar(im, ax=ax, shrink=0.8)
            fig.tight_layout()
            fig.savefig(os.path.join(FIGS, "a08_confusion.png"), dpi=130)
            plt.close(fig)
        else:
            print(f"[warn] {tag}: no confusion matrix in best; skip heatmap")

        # ---- 4. per-epoch wall time + throughput
        fig, ax1 = plt.subplots(figsize=(6.4, 4.2))
        ax1.bar([str(e) for e in eps], [h["epoch_s"] for h in hist],
                color=c, alpha=0.75, label="epoch wall time (s)")
        ax1.set_xlabel("epoch"); ax1.set_ylabel("seconds per epoch", color=c)
        ax1.tick_params(axis="y", labelcolor=c)
        ax2 = ax1.twinx()
        ax2.plot([str(e) for e in eps], [h["tok_s"] for h in hist], "ko-",
                 label="tok/s")
        ax2.set_ylabel("tokens / second")
        ax1.set_title(f"A08 throughput — {tag} "
                      f"(peak {m.get('peak_alloc_GB','?')} GB, total {m.get('train_s','?')} s)")
        fig.tight_layout()
        fig.savefig(os.path.join(FIGS, "a08_throughput.png"), dpi=130)
        plt.close(fig)

    print("[done] figures written to", FIGS)


if __name__ == "__main__":
    main()