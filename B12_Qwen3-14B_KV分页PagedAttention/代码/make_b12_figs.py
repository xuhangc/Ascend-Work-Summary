#!/usr/bin/env python3
"""make_b12_figs.py — B12 (Qwen3-14B KV 分页 / block size / 并发拐点) 出图.

读 数据/:
  b12_bs_{default,64,32,16}.json      Phase A block-size 探测 (in1000, conc 8, max_tokens 64)
  b12_bs_*_serve.log                  "# npu blocks" / "Maximum concurrency" (KV 池大小)
  b12_kvpressure.json                 Phase B 并发爬坡 (in1000/4000 x conc 16/32/64, max_tokens 128)
  b12_kvpressure_serve.log            5s 周期 metrics 行: Running/Pending/GPU KV cache usage%
出 3 图: b12_blocksize.png / b12_kvpressure.png / b12_concurrency_latency.png
英文标签 (font-safe), dpi=130 (同 A03 风格).

注意 (数据实况, 2026-12-24):
  - JSON 的 metrics_before/metrics_after 恒为 0: harness 在 profile 排空后才抓 /metrics,
    故峰值 KV 使用率只能从 serve 日志周期行提取, 不能用 JSON metrics 字段。
  - b12_tp2.json 不存在: TP=2 按 2026-12-24 指示放弃 (单卡容器约束), 不出 TP2 图。
  - default 档未传 --block-size: 由块数 x 块长 = 池 token 数恒定反推默认 block_size=128
    (1241x128=158848 ≈ 2483x64 ≈ 4967x32 ≈ 9923x16)。
"""
import json, os, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "数据")
FIGS = os.path.join(ROOT, "图表")
os.makedirs(FIGS, exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "font.size": 9})

KV_BYTES_PER_TOKEN = 2 * 40 * 8 * 128 * 2  # 2(K+V) x 40 layers x 8 KV heads x 128 dim x bf16


def jload(name):
    p = os.path.join(DATA, name)
    return json.load(open(p)) if os.path.exists(p) else None


def profile(run, input_tok, conc):
    if not run:
        return None
    for p in run.get("profiles", []):
        if p.get("input_tokens") == input_tok and p.get("concurrency") == conc:
            return p
    return None


def parse_serve_log(tag):
    """从 *_serve.log 提取 # npu blocks / Maximum concurrency / 周期 metrics 行."""
    p = os.path.join(DATA, f"{tag}_serve.log")
    info = {"npu_blocks": None, "max_conc_8192": None, "metrics": []}
    if not os.path.exists(p):
        return info
    for ln in open(p, errors="ignore"):
        m = re.search(r"# npu blocks:\s*(\d+)", ln)
        if m:
            info["npu_blocks"] = int(m.group(1))
        m = re.search(r"Maximum concurrency for 8192 tokens per request:\s*([\d.]+)x", ln)
        if m:
            info["max_conc_8192"] = float(m.group(1))
        m = re.search(r"(\d\d:\d\d:\d\d).*Running: (\d+) reqs, Swapped: (\d+) reqs, "
                      r"Pending: (\d+) reqs, GPU KV cache usage: ([\d.]+)%", ln)
        if m:
            info["metrics"].append((m.group(1), int(m.group(2)), int(m.group(3)),
                                    int(m.group(4)), float(m.group(5))))
    return info


# ---------------- Phase A: block size ----------------
BS_ORDER = ["default", "64", "32", "16"]
bs_runs, bs_info, bs_size = {}, {}, {}
for b in BS_ORDER:
    r = jload(f"b12_bs_{b}.json")
    if r:
        bs_runs[b] = r
        info = parse_serve_log(f"b12_bs_{b}")
        bs_info[b] = info
        # block_size: 显式档取档位名; default 由池 token 数恒定反推为 128
        bs_size[b] = 128 if b == "default" else int(b)
print("Phase A runs:", sorted(bs_runs), "blocks:", {k: v.get("npu_blocks") for k, v in bs_info.items()})

if bs_runs:
    labels, ttft, tpot, tps, blk_lbl = [], [], [], [], []
    for b in BS_ORDER:
        if b not in bs_runs:
            continue
        p = profile(bs_runs[b], 1000, 8)
        if not p:
            continue
        labels.append(b)
        ttft.append(p["ttft_s"]["mean"]); tpot.append(p["tpot_ms"]["mean"])
        tps.append(p["throughput_out_toks"])
        nb = bs_info.get(b, {}).get("npu_blocks")
        blk_lbl.append(f"{b}\nbs={bs_size[b]}" + (f"\n{nb} blk\n{nb*bs_size[b]} tok" if nb else ""))
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, vals, ylab, title, fmt in [
            (axes[0], ttft, "TTFT mean (s)", "TTFT mean (in1000, conc 8)", "{:.3f}"),
            (axes[1], tpot, "TPOT mean (ms)", "TPOT mean (in1000, conc 8)", "{:.1f}"),
            (axes[2], tps, "output throughput (tok/s)", "Output throughput (in1000, conc 8)", "{:.1f}")]:
        ax.bar(labels, vals, color=["#4C72B0", "#55A868", "#DD8452", "#C44E52"][:len(labels)])
        ax.set_ylabel(ylab); ax.set_title(title); ax.grid(axis="y", alpha=0.3)
        for i, v in enumerate(vals):
            ax.text(i, v, fmt.format(v), ha="center", va="bottom", fontsize=8)
    axes[0].set_xticklabels(blk_lbl, fontsize=7)
    axes[1].set_xticklabels(blk_lbl, fontsize=7)
    axes[2].set_xticklabels(blk_lbl, fontsize=7)
    fig.suptitle("B12 Phase A: block size (util 0.90, max-model-len 8192, n=24, max_tokens 64) "
                 "- KV pool tokens ~158.8k for all stages", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(os.path.join(FIGS, "b12_blocksize.png"))
    plt.close(fig)
    print("wrote b12_blocksize.png")

# ---------------- Phase B: KV pressure ----------------
kv = jload("b12_kvpressure.json")
kv_info = parse_serve_log("b12_kvpressure")
# 峰值 KV 使用率: 按 serve 日志时间窗切分 6 个 profile (窗口由日志实测核对, 见报告 §4.2)
WINDOWS = [("in1000_c16", "07:19:40", "07:20:19"), ("in1000_c32", "07:20:19", "07:20:50"),
           ("in1000_c64", "07:20:50", "07:21:32"), ("in4000_c16", "07:21:32", "07:22:25"),
           ("in4000_c32", "07:22:25", "07:23:44"), ("in4000_c64", "07:23:44", "07:26:10")]
peak_usage = {}
for name, a, bnd in WINDOWS:
    seg = [m for m in kv_info["metrics"] if a <= m[0] < bnd]
    if seg:
        peak_usage[name] = (max(m[4] for m in seg), max(m[1] for m in seg), max(m[3] for m in seg))
print("Phase B peak KV usage (from serve log):", peak_usage)

if kv:
    concs = [16, 32, 64]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for i_tok, color, mk in [(1000, "#4C72B0", "o"), (4000, "#C44E52", "s")]:
        axes[0, 0].plot(concs, [profile(kv, i_tok, c)["throughput_out_toks"] for c in concs],
                        marker=mk, color=color, label=f"in{i_tok}")
        axes[0, 1].plot(concs, [profile(kv, i_tok, c)["ttft_s"]["mean"] for c in concs],
                        marker=mk, color=color, label=f"in{i_tok}")
        axes[1, 0].plot(concs, [profile(kv, i_tok, c)["tpot_ms"]["mean"] for c in concs],
                        marker=mk, color=color, label=f"in{i_tok}")
    axes[0, 0].set_title("Output throughput vs concurrency")
    axes[0, 0].annotate("in4000 knee: 32->64 only +2.2%", xy=(64, 160.02), xytext=(38, 120),
                        arrowprops=dict(arrowstyle="->", color="#C44E52"), fontsize=8, color="#C44E52")
    axes[0, 1].set_title("TTFT mean vs concurrency")
    axes[1, 0].set_title("TPOT mean vs concurrency")
    for ax in (axes[0, 0], axes[0, 1], axes[1, 0]):
        ax.set_xlabel("concurrency"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    axes[0, 0].set_ylabel("output throughput (tok/s)"); axes[0, 1].set_ylabel("TTFT mean (s)")
    axes[1, 0].set_ylabel("TPOT mean (ms)")
    # peak KV usage bars (from serve log, not JSON metrics_after which is always 0)
    profs = [(i, c) for i in (1000, 4000) for c in concs]
    vals = [peak_usage.get(f"in{i}_c{c}", (0, 0, 0))[0] for i, c in profs]
    axes[1, 1].bar([f"in{i}\nc{c}" for i, c in profs], vals,
                   color=["#4C72B0"] * 3 + ["#C44E52"] * 3)
    axes[1, 1].set_ylabel("peak GPU KV cache usage (%)"); axes[1, 1].set_ylim(0, 110)
    axes[1, 1].set_title("Peak KV usage (serve-log 5s samples)\nJSON metrics_after is 0 after drain")
    axes[1, 1].grid(axis="y", alpha=0.3)
    for i, v in enumerate(vals):
        axes[1, 1].text(i, v + 2, f"{v:.1f}%", ha="center", fontsize=8)
    fig.suptitle("B12 Phase B: KV pressure (default bs=128, util 0.92, max-num-seqs 128, max_tokens 128)", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIGS, "b12_kvpressure.png"))
    plt.close(fig)
    print("wrote b12_kvpressure.png")

    # ---------------- concurrency-latency curves ----------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for i_tok, color, mk in [(1000, "#4C72B0", "o"), (4000, "#C44E52", "s")]:
        axes[0].plot(concs, [profile(kv, i_tok, c)["ttft_s"]["mean"] for c in concs],
                     marker=mk, color=color, label=f"in{i_tok} mean")
        axes[0].plot(concs, [profile(kv, i_tok, c)["ttft_s"]["p99"] for c in concs],
                     marker=mk, ls="--", color=color, label=f"in{i_tok} p99")
        axes[1].plot(concs, [profile(kv, i_tok, c)["latency_s"]["mean"] for c in concs],
                     marker=mk, color=color, label=f"in{i_tok}")
    axes[0].set_yscale("log"); axes[0].set_ylabel("TTFT (s, log scale)")
    axes[0].set_title("TTFT mean / p99 vs concurrency")
    axes[0].annotate("in4000 c64: TTFT p99=45.38s", xy=(64, 45.378), xytext=(36, 30),
                     arrowprops=dict(arrowstyle="->", color="#C44E52"), fontsize=8, color="#C44E52")
    axes[1].set_ylabel("latency mean (s)"); axes[1].set_title("End-to-end latency mean vs concurrency")
    for ax in axes:
        ax.set_xlabel("concurrency"); ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "b12_concurrency_latency.png"))
    plt.close(fig)
    print("wrote b12_concurrency_latency.png")

print("\n== summary ==")
for b in BS_ORDER:
    if b in bs_runs:
        p = profile(bs_runs[b], 1000, 8)
        if p:
            nb = bs_info.get(b, {}).get("npu_blocks")
            print(f"bs_{b:8s} bs={bs_size[b]} blocks={nb} pool_tok={nb*bs_size[b] if nb else '?'} "
                  f"maxconc8192={bs_info.get(b, {}).get('max_conc_8192')} "
                  f"ttft_mean={p['ttft_s']['mean']} ttft_p99={p['ttft_s']['p99']} "
                  f"tpot_mean={p['tpot_ms']['mean']} out={p['throughput_out_toks']} err={p['n_err']}")
if kv:
    for p in kv.get("profiles", []):
        key = f"in{p['input_tokens']}_c{p['concurrency']}"
        print(f"kvpressure {key}: ttft_mean={p['ttft_s']['mean']} ttft_p99={p['ttft_s']['p99']} "
              f"tpot_mean={p['tpot_ms']['mean']} out={p['throughput_out_toks']} err={p['n_err']} "
              f"peakKV%={peak_usage.get(key, ('?',))[0]}")
print("DONE make_b12_figs")
