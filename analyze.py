"""Aggregate all experiment results and produce summary tables + figures.

Run on the Mac after pulling results/:  python3 analyze.py
Reads:  results/b14/*.json, results/b15/*.json, results/b16/*.json,
        results/b17/*.json, results/b18/*.json
Writes: reports/summary.md, figs/*.png
"""
import glob
import json
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(BASE, "results")
FIGS = os.path.join(BASE, "figs")
REPORTS = os.path.join(BASE, "reports")
os.makedirs(FIGS, exist_ok=True)
os.makedirs(REPORTS, exist_ok=True)

plt.rcParams.update({"figure.dpi": 130, "font.size": 9})


def load(pattern):
    out = {}
    for f in sorted(glob.glob(os.path.join(RES, pattern))):
        out[os.path.basename(f)] = json.load(open(f))
    return out


def median(xs):
    return st.median(xs) if xs else 0.0


# --------------------------------------------------------------------------- #
# B14
# --------------------------------------------------------------------------- #
def b14():
    data = load("b14/*_q.json")
    rows = []
    for name, d in data.items():
        reps = d["results"][1:] or d["results"]  # drop warmup
        rows.append(dict(
            topo=d["topology"], plen=d["prompt_len"],
            ttft_ms=median([r["ttft_s"] for r in reps]) * 1000,
            tpot_ms=median([r["tpot_s"] for r in reps]) * 1000,
            kv_ms=median([r.get("kv_transfer_s", 0) for r in reps]) * 1000,
            total_s=median([r["total_s"] if d["topology"] != "C"
                            else r["ttft_s"] + r.get("kv_transfer_s", 0)
                            + (d["out_tokens"] - 1) * r["tpot_s"] for r in reps]),
            mem=d.get("mem", {}),
        ))
    lines = ["| 拓扑 | prompt | TTFT(ms) | TPOT(ms) | KV传输(ms) | 总时长(s) | 峰值显存(GB) |",
             "|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda x: (x["topo"], x["plen"])):
        peak = r["mem"].get("peak_alloc_gb", r["mem"].get("max_allocated_gb", "-")) if r["mem"] else "-"
        lines.append(f"| {r['topo']} | {r['plen']} | {r['ttft_ms']:.1f} | "
                     f"{r['tpot_ms']:.1f} | {r['kv_ms']:.1f} | {r['total_s']:.2f} | {peak} |")
    # figure
    topos = ["A", "B", "C"]
    plens = [32, 2048]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    w = 0.36
    for j, plen in enumerate(plens):
        tt = [next((r["ttft_ms"] for r in rows if r["topo"] == t and r["plen"] == plen), 0)
              for t in topos]
        tp = [next((r["tpot_ms"] for r in rows if r["topo"] == t and r["plen"] == plen), 0)
              for t in topos]
        x = range(len(topos))
        axes[0].bar([i - w / 2 + j * 0.0 for i in x], tt, w, label=f"prompt={plen}")
    axes[0].set_xticks(range(len(topos)))
    axes[0].set_xticklabels(topos)
    axes[0].set_ylabel("TTFT (ms)")
    axes[0].set_title("B14: TTFT by topology")
    axes[0].legend()
    for i, t in enumerate(topos):
        vals = [next((r["tpot_ms"] for r in rows if r["topo"] == t and r["plen"] == p), 0)
                for p in plens]
        axes[1].bar([i - w / 2 + j * w for j in range(len(plens))], vals, w,
                    label=f"prompt={plens[j]}")
    axes[1].set_xticks(range(len(topos)))
    axes[1].set_xticklabels(topos)
    axes[1].set_ylabel("TPOT (ms)")
    axes[1].set_title("B14: TPOT by topology")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "b14_pd_topology.png"))
    plt.close(fig)
    return "\n".join(lines), rows


# --------------------------------------------------------------------------- #
# B15
# --------------------------------------------------------------------------- #
def b15():
    data = {k: v for k, v in load("b15/*.json").items() if not k.startswith("trace_")}
    agg = {}
    for name, d in data.items():
        key = (d["mode"], d["seq"])
        agg.setdefault(key, []).append(d)
    rows = []
    for (mode, seq), ds in sorted(agg.items()):
        rows.append(dict(mode=mode, seq=seq,
                         ttft_ms=median([d["ttft_ms"] for d in ds]),
                         tpot_ms=median([d["tpot_ms"] for d in ds]),
                         device_ms=median([d["trace"]["total_device_ms"] for d in ds]),
                         by_cat={c: median([d["trace"]["by_cat_ms"].get(c, 0) for d in ds])
                                 for c in ["fa", "matmul", "comm", "norm", "elem", "other"]},
                         comm=ds[0].get("comm", {})))
    lines = ["| mode | seq | TTFT(ms) | TPOT(ms) | FA(ms) | matmul(ms) | comm(ms) | 设备总时(ms) |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        bc = r["by_cat"]
        lines.append(f"| {r['mode']} | {r['seq']} | {r['ttft_ms']:.1f} | {r['tpot_ms']:.2f} | "
                     f"{bc['fa']:.1f} | {bc['matmul']:.1f} | {bc['comm']:.1f} | "
                     f"{r['device_ms']:.1f} |")
    # figure: FA share & speedup
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for seq in sorted({r["seq"] for r in rows}):
        t1 = next((r for r in rows if r["mode"] == "tp1" and r["seq"] == seq), None)
        t2 = next((r for r in rows if r["mode"] == "tp2" and r["seq"] == seq), None)
        if not t1 or not t2:
            continue
        cats = ["fa", "matmul", "comm", "norm", "elem", "other"]
        v1 = [t1["by_cat"].get(c, 0) for c in cats]
        v2 = [t2["by_cat"].get(c, 0) for c in cats]
        x = range(len(cats))
        w = 0.38
        axes[0].bar([i - w / 2 for i in x], v1, w, label=f"TP1 s={seq}")
        axes[0].bar([i + w / 2 for i in x], v2, w, label=f"TP2 s={seq}")
    axes[0].set_xticks(range(6))
    axes[0].set_xticklabels(["FA", "matmul", "comm", "norm", "elem", "other"], rotation=20)
    axes[0].set_ylabel("device time (ms, prefill+32 decode)")
    axes[0].set_title("B15: kernel time split")
    axes[0].legend()
    # speedup chart
    labels, fa_sp, e2e_sp = [], [], []
    for seq in sorted({r["seq"] for r in rows}):
        t1 = next((r for r in rows if r["mode"] == "tp1" and r["seq"] == seq), None)
        t2 = next((r for r in rows if r["mode"] == "tp2" and r["seq"] == seq), None)
        if not t1 or not t2:
            continue
        labels.append(f"s={seq}")
        fa1, fa2 = t1["by_cat"].get("fa", 0), t2["by_cat"].get("fa", 0)
        fa_sp.append(fa1 / fa2 if fa2 else 0)
        e2e_sp.append(t1["tpot_ms"] / t2["tpot_ms"] if t2["tpot_ms"] else 0)
    x = range(len(labels))
    axes[1].bar([i - 0.18 for i in x], fa_sp, 0.36, label="FA kernel speedup")
    axes[1].bar([i + 0.18 for i in x], e2e_sp, 0.36, label="end-to-end TPOT speedup")
    axes[1].axhline(1.0, color="gray", lw=0.8, ls="--")
    axes[1].set_xticks(list(x))
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("speedup (x)")
    axes[1].set_title("B15: FA speedup vs end-to-end speedup")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "b15_fa_scaling.png"))
    plt.close(fig)
    return "\n".join(lines), rows


# --------------------------------------------------------------------------- #
# B16
# --------------------------------------------------------------------------- #
def b16():
    data = load("b16/*.json")
    rows = []
    for name, d in data.items():
        rows.append(dict(config=d["config"], seq=d["seq"], wall_s=d["wall_s"],
                         peak_gb=d.get("mem", {}).get("peak_alloc_gb", 0),
                         fa_ms=d.get("phases_ms", {}).get("fa", 0),
                         comm_ms=d.get("phases_ms", {}).get("cp_allgather", 0)))
    lines = ["| config | seq | prefill wall(s) | 峰值显存(GB) | FA(ms) | CP通信(ms) |",
             "|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda x: (x["config"], x["seq"])):
        lines.append(f"| {r['config']} | {r['seq']} | {r['wall_s']:.2f} | "
                     f"{r['peak_gb']:.1f} | {r['fa_ms']:.0f} | {r['comm_ms']:.0f} |")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for cfg, style in [("single", "o-"), ("cp2", "s-"), ("single_recompute", "^--")]:
        rs = sorted([r for r in rows if r["config"] == cfg], key=lambda x: x["seq"])
        if rs:
            axes[0].plot([r["seq"] / 1024 for r in rs], [r["wall_s"] for r in rs],
                         style, label=cfg)
            axes[1].plot([r["seq"] / 1024 for r in rs], [r["peak_gb"] for r in rs],
                         style, label=cfg)
    axes[0].set_xlabel("sequence length (K)")
    axes[0].set_ylabel("prefill wall (s)")
    axes[0].set_title("B16: prefill latency")
    axes[0].legend()
    axes[1].set_xlabel("sequence length (K)")
    axes[1].set_ylabel("peak torch alloc (GB)")
    axes[1].set_title("B16: peak memory")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "b16_cp_boundary.png"))
    plt.close(fig)
    return "\n".join(lines), rows


# --------------------------------------------------------------------------- #
# B17
# --------------------------------------------------------------------------- #
def b17():
    comp = os.path.join(RES, "b17", "comparison.json")
    rows = []
    if os.path.exists(comp):
        d = json.load(open(comp))
        for name, v in sorted(d.items()):
            rows.append((name, v))
    lines = ["| variant | token一致率 | 平均首次分歧位置 | TPOT中位(ms) | TTFT中位(ms) |",
             "|---|---|---|---|---|"]
    for name, v in rows:
        lines.append(f"| {name} | {v['mean_token_agreement']:.3f} | "
                     f"{v['mean_first_divergence']:.1f} | {v['median_tpot_ms']:.1f} | "
                     f"{v['median_ttft_ms']:.1f} |")
    # scale shift analysis
    scale_file = os.path.join(RES, "b17", "scale_shift.json")
    scale_lines = []
    if os.path.exists(scale_file):
        sc = json.load(open(scale_file))
        scale_lines = ["| layer | o/down | scale ratio min | mean | 收缩行数 |",
                       "|---|---|---|---|---|"]
        for r in sc:
            short = r["name"].replace("model.layers.", "L").replace(".weight", "")
            scale_lines.append(f"| {short} | {r['shape']} | {r['scale_ratio_min']:.3f} | "
                               f"{r['scale_ratio_mean']:.3f} | {r['n_rows_shrunk']}/{r['n_rows']} |")
    # figure
    if rows:
        fig, ax = plt.subplots(figsize=(5.2, 3.6))
        names = [n for n, _ in rows]
        agree = [v["mean_token_agreement"] for _, v in rows]
        tpot = [v["median_tpot_ms"] for _, v in rows]
        ax.scatter(tpot, agree, s=60)
        for n, a, t in zip(names, agree, tpot):
            ax.annotate(n, (t, a), textcoords="offset points", xytext=(5, 4), fontsize=8)
        ax.set_xlabel("median TPOT (ms)")
        ax.set_ylabel("token agreement vs bf16-TP1")
        ax.set_title("B17: quantization accuracy-performance trade-off")
        fig.tight_layout()
        fig.savefig(os.path.join(FIGS, "b17_quant_tradeoff.png"))
        plt.close(fig)
    return "\n".join(lines) + ("\n\n" + "\n".join(scale_lines) if scale_lines else ""), rows


# --------------------------------------------------------------------------- #
# B18
# --------------------------------------------------------------------------- #
def b18():
    data = load("b18/tp*_fuse*.json")
    rows = {}
    for name, d in data.items():
        tag = name.replace(".json", "")
        rows[tag] = d
    lines = ["| 配置 | TTFT中位(ms) | TPOT中位(ms) |", "|---|---|---|"]
    for tag in sorted(rows):
        d = rows[tag]
        lines.append(f"| {tag} | {d['ttft_ms']:.1f} | {d['tpot_ms']:.2f} |")
    # gain decay
    def gain(tp):
        base = rows.get(f"tp{tp}_fuse0")
        fused = rows.get(f"tp{tp}_fuse1")
        if not base or not fused:
            return None
        return (base["tpot_ms"] - fused["tpot_ms"]) / base["tpot_ms"] * 100
    g1, g2 = gain(1), gain(2)
    if g1 is not None and g2 is not None:
        lines.append(f"\n融合算子 TPOT 收益：单卡 {g1:.1f}% → 双卡TP=2 {g2:.1f}% "
                     f"(衰减 {g1 - g2:.1f} pp)")
        fig, ax = plt.subplots(figsize=(4.6, 3.2))
        ax.bar(["TP=1 (single)", "TP=2 (dual)"], [g1, g2], color=["#4C72B0", "#DD8452"])
        ax.set_ylabel("fused Add+RMSNorm TPOT gain (%)")
        ax.set_title("B18: fusion benefit decay under TP")
        for i, g in enumerate([g1, g2]):
            ax.text(i, g + 0.2, f"{g:.1f}%", ha="center")
        fig.tight_layout()
        fig.savefig(os.path.join(FIGS, "b18_fusion_decay.png"))
        plt.close(fig)
    return "\n".join(lines), rows


def main():
    sections = []
    for fn, title in [(b14, "B14 PD 分离"), (b15, "B15 FA TP 扩展"),
                      (b16, "B16 CP 长序列"), (b17, "B17 量化 FA"),
                      (b18, "B18 融合算子")]:
        try:
            out = fn()
            table = out[0] if isinstance(out, tuple) else out
            sections.append(f"## {title}\n\n{table}\n")
        except Exception as e:
            sections.append(f"## {title}\n\n(无数据: {e!r})\n")
    md = "# 昇腾 910B2 实验结果汇总\n\n" + "\n".join(sections)
    with open(os.path.join(REPORTS, "summary.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
