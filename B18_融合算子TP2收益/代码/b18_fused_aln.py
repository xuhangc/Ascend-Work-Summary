"""B18: fused Attention-residual+RMSNorm (npu_add_rms_norm) vs separate ops,
end-to-end benefit under TP=1 vs TP=2 (Qwen3-8B, 910B2).

The fusion merges {residual add + RMSNorm} into one kernel. We compare
fuse_add_ln=False (separate add + rms_norm) vs True (fused) for prefill and
decode, at TP=1 and TP=2, to quantify how much of the single-card kernel
benefit survives the TP communication overhead.

Usage:
  python scripts/b18_fused_aln.py --tp 1 --fuse 0
  torchrun --nproc_per_node=2 scripts/b18_fused_aln.py --tp 2 --fuse 1
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch_npu

from lab.bench import save_json, torch_mem
from lab.model import Qwen3Model, PhaseProfiler

MODEL = "/root/work/models/Qwen3-8B"
OUT_DIR = "/root/work/ascend-lab/results/b18"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--fuse", type=int, default=1, choices=[0, 1])
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--decode-steps", type=int, default=32)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    tp = args.tp
    if tp > 1:
        import torch.distributed as dist
        rank = int(os.environ["RANK"])
        world = int(os.environ["WORLD_SIZE"])
        torch.npu.set_device(rank)
        dist.init_process_group("hccl", rank=rank, world_size=world)
    else:
        rank = 0
    device = f"npu:{rank}"
    m = Qwen3Model(MODEL, device, tp_size=tp, tp_rank=rank,
                   fuse_add_ln=bool(args.fuse), verbose=(rank == 0))
    m.alloc_kv_cache(args.seq + args.decode_steps + 16, batch=1)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    text = "昇腾910B2 融合算子收益验证实验文本。" * 300
    ids = tok(text, add_special_tokens=False)["input_ids"][:args.seq]
    x = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)

    # warmup
    m.reset_cache()
    m.prefill(x)
    t = x[:, -1:].reshape(-1)
    for _ in range(4):
        t = m.decode(t).argmax(-1).reshape(-1)
    torch.npu.synchronize()
    if tp > 1:
        import torch.distributed as dist
        dist.barrier()

    runs = []
    for rep in range(args.repeats):
        m.reset_cache()
        if tp > 1:
            import torch.distributed as dist
            dist.barrier()
        prof = PhaseProfiler()
        t0 = time.perf_counter()
        logits = m.prefill(x, prof=prof)
        torch.npu.synchronize()
        ttft = time.perf_counter() - t0
        t = logits.argmax(-1).reshape(-1)
        step_times = []
        for _ in range(args.decode_steps):
            td = time.perf_counter()
            t = m.decode(t, prof=prof).argmax(-1).reshape(-1)
            torch.npu.synchronize()
            step_times.append(time.perf_counter() - td)
        ps = prof.summary()
        runs.append(dict(ttft_s=ttft, tpot_s=sum(step_times) / len(step_times),
                         phases_ms={k: round(v, 2) for k, v in ps.items()}))
        print(f"[tp{tp} fuse{args.fuse}] rep{rep} ttft={ttft*1000:.1f}ms "
              f"tpot={runs[-1]['tpot_s']*1000:.2f}ms", flush=True)

    if rank == 0:
        tag = f"tp{tp}_fuse{args.fuse}"
        agg = dict(ttft_ms=sorted(r["ttft_s"] for r in runs)[len(runs) // 2] * 1000,
                   tpot_ms=sorted(r["tpot_s"] for r in runs)[len(runs) // 2] * 1000,
                   runs=runs, mem=torch_mem())
        save_json(os.path.join(OUT_DIR, f"{tag}.json"), agg)
        # phase summary for the fused-vs-separate delta
        ph = runs[-1]["phases_ms"]
        print(json.dumps({k: v for k, v in ph.items()
                          if "ln" in k or "residual" in k}, ensure_ascii=False), flush=True)
    if tp > 1:
        import torch.distributed as dist
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
