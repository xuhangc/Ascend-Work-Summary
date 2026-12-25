"""B14: PD (Prefill/Decode) disaggregation on 2x 910B2, Qwen3-8B W8A8.

Topologies:
  A  PD-colocated single card  (TP=1, one NPU does P and D)
  B  PD-colocated TP=2         (two NPUs serve one colocated instance)
  C  PD-disaggregated 1P1D     (NPU0 = prefill-only, NPU1 = decode-only,
                                KV cache moved over HCCL/RoCE P2P)

Metrics: TTFT, TPOT, KV-transfer overhead, throughput.
Usage:
  python scripts/b14_pd_disagg.py --topology A --prompt-len 32 --out-tokens 128
  torchrun --nproc_per_node=2 scripts/b14_pd_disagg.py --topology C --prompt-len 2048 ...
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
from lab.model import Qwen3Model

MODEL = "/root/work/models/Qwen3-8B"
OUT_DIR = "/root/work/ascend-lab/results/b14"


def make_prompt_ids(tok, prompt_len: int):
    text = ("请详细介绍一下昇腾910B2处理器的技术特点、架构设计以及在大规模语言模型推理中的优势，"
            "并对比其与上一代产品的差异。" * 4)
    ids = tok(text, add_special_tokens=False)["input_ids"]
    reps = (prompt_len + len(ids) - 1) // len(ids)
    ids = (ids * reps)[:prompt_len]
    return ids


def greedy_generate(model, ids, out_tokens: int):
    """Prefill + greedy decode; returns (tokens, stats)."""
    t0 = time.perf_counter()
    logits = model.prefill(ids)
    torch.npu.synchronize()
    t_first = time.perf_counter()
    next_tok = logits.argmax(-1).reshape(-1)
    toks = [int(next_tok[0])]
    step_times = []
    for _ in range(out_tokens - 1):
        td = time.perf_counter()
        logits = model.decode(next_tok)
        torch.npu.synchronize()
        step_times.append(time.perf_counter() - td)
        next_tok = logits.argmax(-1).reshape(-1)
        toks.append(int(next_tok[0]))
    return toks, dict(ttft_s=t_first - t0, step_times=step_times,
                      tpot_s=sum(step_times) / max(1, len(step_times)),
                      total_s=time.perf_counter() - t0)


def kv_bytes(model, seq_len: int) -> int:
    c = model.cfg
    return 2 * c.num_hidden_layers * model.nkv * seq_len * model.hd * model.dtype.itemsize


def run_A_or_B(args, rank=0, world=1):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    tp = 2 if args.topology == "B" else 1
    if tp > 1:
        import torch.distributed as dist
        if not dist.is_initialized():
            dist.init_process_group("hccl", rank=rank, world_size=world)
    device = f"npu:{rank if tp > 1 else 0}"
    model = Qwen3Model(MODEL, device, tp_size=tp, tp_rank=rank,
                       quant_linear=True, verbose=(rank == 0))
    ids = make_prompt_ids(tok, args.prompt_len)
    x = torch.tensor(ids, dtype=torch.long, device=device)
    model.alloc_kv_cache(args.prompt_len + args.out_tokens + 16, batch=1)

    results = []
    for rep in range(args.repeats):
        model.reset_cache()
        if tp > 1:
            import torch.distributed as dist
            dist.barrier()
        toks, st = greedy_generate(model, x, args.out_tokens)
        if rank == 0:
            st["rep"] = rep
            st["tokens"] = toks
            results.append(st)
            print(f"[{args.topology}] rep{rep} ttft={st['ttft_s']:.4f}s "
                  f"tpot={st['tpot_s']*1000:.2f}ms total={st['total_s']:.3f}s", flush=True)
    if rank == 0:
        save_json(os.path.join(OUT_DIR, f"{args.topology}_p{args.prompt_len}_q.json"),
                  dict(topology=args.topology, prompt_len=args.prompt_len,
                       out_tokens=args.out_tokens, quantized=True,
                       mem=torch_mem(), results=results))
    if tp > 1:
        import torch.distributed as dist
        dist.destroy_process_group()


def run_C(args):
    """1P1D disaggregated, single process, CPU-mediated KV transfer.

    P instance on npu:0, D instance on npu:1. After prefill the KV cache moves
    P -> CPU -> D (measured). Avoids HCCL P2P (unstable on this stack) while
    still measuring the end-to-end KV hand-off; the CPU hop bounds transfer by
    PCIe bandwidth. A separate microbenchmark reports raw NPU<->CPU copy speed.
    """
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)

    torch.npu.set_device(0)
    p_model = Qwen3Model(MODEL, "npu:0", quant_linear=True, verbose=True)   # P instance
    torch.npu.set_device(1)
    d_model = Qwen3Model(MODEL, "npu:1", quant_linear=True, verbose=False)  # D instance

    ids = make_prompt_ids(tok, args.prompt_len)
    cap = args.prompt_len + args.out_tokens + 16
    p_model.alloc_kv_cache(cap, batch=1)
    d_model.alloc_kv_cache(cap, batch=1)

    c = p_model.cfg
    S = args.prompt_len
    nbytes = 2 * c.num_hidden_layers * p_model.nkv * S * p_model.hd * 2

    # microbenchmark: raw NPU<->CPU bandwidth for the KV payload
    probe = torch.randn(2, c.num_hidden_layers, 1, p_model.nkv, S, p_model.hd,
                        dtype=torch.bfloat16, device="npu:0")
    torch.npu.synchronize()
    tb = time.perf_counter()
    cpu_probe = probe.to("cpu")
    _ = cpu_probe.to("npu:0")
    torch.npu.synchronize()
    bw_probe = nbytes / (time.perf_counter() - tb) / 1e9
    del probe, cpu_probe
    print(f"[C] npu<->cpu probe bw={bw_probe:.2f}GB/s (payload {nbytes/1e6:.1f}MB)",
          flush=True)

    results = []
    for rep in range(args.repeats):
        p_model.reset_cache()
        d_model.reset_cache()
        # ---- P instance: prefill on npu:0 ----
        torch.npu.set_device(0)
        x = torch.tensor(ids, dtype=torch.long, device="npu:0")
        t0 = time.perf_counter()
        logits = p_model.prefill(x)
        torch.npu.synchronize()
        t_prefill = time.perf_counter() - t0
        first_tok = int(logits.argmax(-1)[0])
        # ---- KV transfer P(npu:0) -> CPU -> D(npu:1), measured ----
        tt = time.perf_counter()
        for li in range(c.num_hidden_layers):
            k_cpu = p_model.k_cache[li][:, :, :S].to("cpu")
            v_cpu = p_model.v_cache[li][:, :, :S].to("cpu")
            d_model.k_cache[li][:, :, :S].copy_(k_cpu)
            d_model.v_cache[li][:, :, :S].copy_(v_cpu)
        d_model.seq_len = S
        torch.npu.synchronize()
        t_kv = time.perf_counter() - tt
        # ---- D instance: greedy decode on npu:1 from token 2 ----
        torch.npu.set_device(1)
        next_tok = torch.tensor([first_tok], dtype=torch.long, device="npu:1")
        toks = [first_tok]
        step_times = []
        for _ in range(args.out_tokens - 1):
            td = time.perf_counter()
            logits = d_model.decode(next_tok)
            torch.npu.synchronize()
            step_times.append(time.perf_counter() - td)
            next_tok = logits.argmax(-1).reshape(-1)
            toks.append(int(next_tok[0]))
        st = dict(rep=rep, ttft_s=t_prefill, kv_transfer_s=t_kv,
                  tpot_s=sum(step_times) / max(1, len(step_times)),
                  total_s=t_prefill + t_kv, tokens=toks)
        results.append(st)
        print(f"[C] rep{rep} ttft={t_prefill:.4f}s kv={t_kv*1000:.1f}ms "
              f"kv_bw={nbytes / t_kv / 1e9:.2f}GB/s tpot={st['tpot_s']*1000:.1f}ms",
              flush=True)
    save_json(os.path.join(OUT_DIR, f"C_p{args.prompt_len}_q.json"),
              dict(topology="C", prompt_len=args.prompt_len,
                   out_tokens=args.out_tokens, quantized=True,
                   kv_bytes=nbytes, npu_cpu_probe_bw_gbs=round(bw_probe, 2),
                   results=results))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topology", choices=["A", "B", "C"], required=True)
    ap.add_argument("--prompt-len", type=int, default=32)
    ap.add_argument("--out-tokens", type=int, default=128)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    if args.topology == "C":
        run_C(args)
    else:
        rank = int(os.environ.get("RANK", "0"))
        world = int(os.environ.get("WORLD_SIZE", "1"))
        run_A_or_B(args, rank=rank, world=world)


if __name__ == "__main__":
    main()
