"""B15: FA scaling efficiency & communication hiding under TP=2 (Qwen3-8B, 910B2).

Measures, for TP=1 vs TP=2:
  * end-to-end wall time (prefill + N decode steps)
  * per-kernel device time from torch_npu profiler traces, split into
    FA / matmul / allreduce-comm / norm / elementwise / other
  * isolated all-reduce microbenchmark (prefill-shaped and decode-shaped)

Usage:
  python scripts/b15_fa_tp.py --mode tp1 --seq 2048 --decode-steps 32
  torchrun --nproc_per_node=2 scripts/b15_fa_tp.py --mode tp2 --seq 2048 --decode-steps 32
"""
import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch_npu
from torch_npu.profiler import profile, ProfilerActivity

from lab.bench import save_json, torch_mem
from lab.model import Qwen3Model

MODEL = "/root/work/models/Qwen3-8B"
OUT_DIR = "/root/work/ascend-lab/results/b15"

COMM_PAT = re.compile(r"(AllReduce|ReduceScatter|AllGather|Broadcast|Hccl|HCCL|hccl)", re.I)
FA_PAT = re.compile(r"(FlashAttention|AttentionScore|IncreFlash|PromptFlash)", re.I)
MATMUL_PAT = re.compile(r"(Matmul|BatchMatMul)", re.I)
NORM_PAT = re.compile(r"(RmsNorm|LayerNorm)", re.I)
ELEM_PAT = re.compile(r"(SwiGlu|Rotary|Add|Copy|Transpose|Cast|Fill|Dropout)", re.I)


def classify(name: str) -> str:
    if COMM_PAT.search(name):
        return "comm"
    if FA_PAT.search(name):
        return "fa"
    if MATMUL_PAT.search(name):
        return "matmul"
    if NORM_PAT.search(name):
        return "norm"
    if ELEM_PAT.search(name):
        return "elem"
    return "other"


def analyze_trace(path: str):
    d = json.load(open(path))
    if isinstance(d, dict):
        d = d.get("traceEvents", [])
    agg = defaultdict(lambda: [0.0, 0])
    for e in d:
        if e.get("ph") != "X" or "dur" not in e:
            continue
        name = e.get("name", "")
        if not name or name in ("Computing", "EVENT_WAIT", "Enqueue", "Dequeue"):
            continue
        # device-side kernel spans carry aclnn*/op names; cpu_op spans duplicate host time
        if e.get("cat") == "cpu_op":
            continue
        cat = classify(name)
        agg[(cat, name)][0] += float(e["dur"])
        agg[(cat, name)][1] += 1
    by_cat = defaultdict(float)
    for (cat, _), (dur, _) in agg.items():
        by_cat[cat] += dur / 1000.0  # us -> ms
    top = sorted(agg.items(), key=lambda kv: -kv[1][0])[:25]
    return dict(by_cat_ms={k: round(v, 2) for k, v in by_cat.items()},
                total_device_ms=round(sum(by_cat.values()), 2),
                top_kernels=[[c, n, round(d / 1000.0, 2), cnt] for (c, n), (d, cnt) in top])


def run(mode: str, seq: int, decode_steps: int, repeat: int):
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    tp = 2 if mode == "tp2" else 1
    if tp > 1:
        import torch.distributed as dist
        torch.npu.set_device(rank)
        if not dist.is_initialized():
            dist.init_process_group("hccl", rank=rank, world_size=world)
    device = f"npu:{rank}" if tp > 1 else "npu:0"
    m = Qwen3Model(MODEL, device, tp_size=tp, tp_rank=rank, verbose=(rank == 0))
    m.alloc_kv_cache(seq + decode_steps + 16, batch=1)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    text = "昇腾910B2 推理性能分析。" * 300
    ids = tok(text, add_special_tokens=False)["input_ids"][:seq]
    x = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)

    # warmup (also compiles fused ops)
    m.reset_cache()
    m.prefill(x)
    t = x[:, -1:]
    for _ in range(4):
        t = m.decode(t.reshape(-1)).argmax(-1).reshape(1)
    torch.npu.synchronize()

    # isolated all-reduce microbenchmark
    comm_ms = None
    if tp > 1:
        import torch.distributed as dist
        for shape in [(seq, 4096), (1, 4096), (seq, 2048)]:
            buf = torch.randn(*shape, dtype=torch.bfloat16, device=device)
            for _ in range(5):
                dist.all_reduce(buf)
            torch.npu.synchronize()
            t0 = time.perf_counter()
            for _ in range(20):
                dist.all_reduce(buf)
            torch.npu.synchronize()
            dt = (time.perf_counter() - t0) / 20 * 1000
            print(f"[{mode} r{rank}] all_reduce {shape} = {dt:.3f} ms", flush=True)
            if rank == 0 and shape == (seq, 4096):
                comm_ms = {"prefill_allreduce_ms": dt}
            if rank == 0 and shape == (1, 4096):
                comm_ms = {**(comm_ms or {}), "decode_allreduce_ms": dt}
    else:
        comm_ms = {"prefill_allreduce_ms": 0.0, "decode_allreduce_ms": 0.0}

    # profiled run
    m.reset_cache()
    torch.npu.synchronize()
    wall0 = time.perf_counter()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.NPU],
                 record_shapes=False, profile_memory=False) as p:
        logits = m.prefill(x)
        torch.npu.synchronize()
        ttft = time.perf_counter() - wall0
        wall1 = time.perf_counter()
        t = logits.argmax(-1).reshape(-1)
        step_times = []
        for _ in range(decode_steps):
            td = time.perf_counter()
            t = m.decode(t).argmax(-1).reshape(-1)
            torch.npu.synchronize()
            step_times.append(time.perf_counter() - td)
    wall2 = time.perf_counter()
    trace_path = os.path.join(OUT_DIR, f"trace_{mode}_s{seq}_r{rank}.json")
    p.export_chrome_trace(trace_path)
    tpot = sum(step_times) / len(step_times) * 1000
    print(f"[{mode} r{rank}] ttft={ttft*1000:.1f}ms tpot={tpot:.2f}ms "
          f"decode_total={sum(step_times)*1000:.1f}ms", flush=True)

    if rank == 0:
        analysis = analyze_trace(trace_path)
        save_json(os.path.join(OUT_DIR, f"{mode}_s{seq}_r{repeat}.json"),
                  dict(mode=mode, seq=seq, decode_steps=decode_steps, repeat=repeat,
                       ttft_ms=round(ttft * 1000, 2),
                       tpot_ms=round(tpot, 3),
                       decode_total_ms=round(sum(step_times) * 1000, 2),
                       wall_prefill_s=round(ttft, 4),
                       wall_total_s=round(wall2 - wall0, 4),
                       comm=comm_ms, mem=torch_mem(), trace=analysis))
        print(json.dumps(analysis["by_cat_ms"], ensure_ascii=False), flush=True)
    if tp > 1:
        import torch.distributed as dist
        dist.barrier()
        dist.destroy_process_group()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["tp1", "tp2"], required=True)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--decode-steps", type=int, default=32)
    ap.add_argument("--repeat", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    run(args.mode, args.seq, args.decode_steps, args.repeat)


if __name__ == "__main__":
    main()
