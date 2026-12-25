# -*- coding: utf-8 -*-
# A02 权重漂移分析: 逐层/逐模块 ||ΔW||₂ 与相对漂移 ||ΔW||/||W|| (SFT 前后对比)
# 用法: python delta_analysis.py --base /root/work/models/Qwen3-8B \
#         --sft /root/work/results_a02/v2_main_ckpt --tag v2_main
import os, json, math, argparse
import torch
from safetensors import safe_open

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--sft", required=True)
    p.add_argument("--tag", default="run")
    p.add_argument("--out", default="/root/work/results_a02")
    return p.parse_args()

def key_map(path):
    """tensor 名 → 所在 shard 文件(base 5 分片 / ckpt 4 分片, 文件名不同, 必须按 key 映射)"""
    with open(os.path.join(path, "model.safetensors.index.json"), encoding="utf-8") as f:
        idx = json.load(f)
    return idx["weight_map"]

def main():
    args = parse_args()
    bmap, smap = key_map(args.base), key_map(args.sft)
    from collections import defaultdict
    per_tensor, per_layer, per_module = {}, {}, {}
    # 所有 shard 各开一个句柄(safe_open 为懒加载 mmap, 多开几个无妨)
    bfiles = {f: safe_open(os.path.join(args.base, f), framework="pt") for f in set(bmap.values())}
    sfiles = {f: safe_open(os.path.join(args.sft, f), framework="pt") for f in set(smap.values())}

    for k, bf in bmap.items():
        if k not in smap:
            continue
        wb = bfiles[bf].get_tensor(k)
        ws = sfiles[smap[k]].get_tensor(k)
        if wb.shape != ws.shape:
            continue
        wb32, ws32 = wb.to(torch.float32), ws.to(torch.float32)
        d = ws32 - wb32
        dn, wn = float(d.norm()), float(wb32.norm())
        per_tensor[k] = {"dw": round(dn, 4), "w": round(wn, 2),
                         "rel": round(dn / (wn + 1e-12), 6), "dtype": str(wb.dtype)}
        # 归组: model.layers.3.self_attn.q_proj.weight → layer3 / self_attn.q_proj
        parts = k.split(".")
        if "layers" in parts:
            i = parts.index("layers")
            layer = f"layer{parts[i+1]}"
            module = ".".join(parts[i + 2:-1])
        else:
            layer, module = "non_layer", ".".join(parts[:-1]) or "root"
        per_layer.setdefault(layer, []).append((dn, wn))
        per_module.setdefault(module, []).append((dn, wn))

    def agg(pairs):
        dw = math.sqrt(sum(a * a for a, _ in pairs))
        w = math.sqrt(sum(b * b for _, b in pairs))
        return {"dw_norm": round(dw, 3), "w_norm": round(w, 2),
                "rel": round(dw / (w + 1e-12), 6), "n_tensors": len(pairs)}

    by_layer = {k: agg(v) for k, v in sorted(per_layer.items(),
                key=lambda x: (x[0] != "non_layer", int(x[0][5:]) if x[0][5:].isdigit() else -1))}
    by_module = {k: agg(v) for k, v in sorted(per_module.items(), key=lambda x: -agg(x[1])["rel"])}
    all_pairs = [(v["dw"], v["w"]) for v in per_tensor.values()]
    total = agg(all_pairs)

    res = {"tag": args.tag, "base": args.base, "sft": args.sft,
           "total": total, "by_module": by_module, "by_layer": by_layer,
           "n_tensors": len(per_tensor), "hostname": os.uname().nodename,
           "ts": __import__("time").strftime("%Y-%m-%d %H:%M:%S")}
    os.makedirs(args.out, exist_ok=True)
    with open(f"{args.out}/{args.tag}_delta.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(f"[{args.tag}] DELTA-DONE total_rel={total['rel']:.4%} dw={total['dw_norm']:.1f}")
    for m, v in list(by_module.items())[:12]:
        print(f"  {m:38s} rel={v['rel']:.4%} dw={v['dw_norm']:.2f}")

if __name__ == "__main__":
    main()