"""B16: FA x Context Parallel interaction on long sequences (8K..64K) on 910B2.

Configs (prefill-focused, since that is where CP matters):
  single            one card, FA + KV cache, single-pass prefill (no recompute)
  single_recompute  one card, chunked prefill (chunk=4096): prefix K/V are
                    recomputed from the frozen layer-input hidden states instead
                    of being kept in a persistent KV cache (activation-memory
                    trade: ~2x[S,H] buffers instead of the 2x[L,nkv,S,hd] cache)
  cp2               two cards, sequence split in half, per-layer K/V all-gather

Records: prefill wall time, peak torch/NPU memory, FA phase share, CP comm share.
Usage:
  python scripts/b16_cp_fa.py --config single --seq 32768
  python scripts/b16_cp_fa.py --config single_recompute --seq 16384
  torchrun --nproc_per_node=2 scripts/b16_cp_fa.py --config cp2 --seq 65536
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
import torch_npu

from lab.bench import hbm_usage_mb, save_json, torch_mem
from lab.model import Qwen3Model, PhaseProfiler

MODEL = "/root/work/models/Qwen3-8B"
OUT_DIR = "/root/work/ascend-lab/results/b16"


def make_ids(seq: int):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    text = "昇腾910B2 长序列上下文并行实验。" * 4000
    ids = tok(text, add_special_tokens=False)["input_ids"]
    reps = (seq + len(ids) - 1) // len(ids)
    return (ids * reps)[:seq]


def run_single(args):
    device = "npu:0"
    m = Qwen3Model(MODEL, device, verbose=True)
    ids = make_ids(args.seq)
    x = torch.tensor(ids, dtype=torch.long, device=device)
    m.alloc_kv_cache(args.seq + 16, batch=1)
    # warmup on a short sequence (compiles fused ops)
    warm = torch.tensor(ids[:2048], dtype=torch.long, device=device)
    m.reset_cache()
    m.prefill(warm)
    torch.npu.synchronize()

    m.reset_cache()
    h0 = hbm_usage_mb()
    prof = PhaseProfiler()
    t0 = time.perf_counter()
    m.prefill(x, prof=prof)
    torch.npu.synchronize()
    wall = time.perf_counter() - t0
    h1 = hbm_usage_mb()
    ps = prof.summary()
    res = dict(config="single", seq=args.seq, wall_s=round(wall, 3),
               mem=torch_mem(), hbm_before=h0, hbm_after=h1,
               phases_ms={k: round(v, 1) for k, v in ps.items()})
    print(f"[single S={args.seq}] wall={wall:.2f}s peak={res['mem']['peak_alloc_gb']}GB "
          f"fa={ps.get('fa', 0):.0f}ms", flush=True)
    return res


def run_single_recompute(args):
    """Chunked prefill, no KV cache: prefix K/V recomputed from frozen layer inputs."""
    device = "npu:0"
    m = Qwen3Model(MODEL, device, verbose=True)
    ids = make_ids(args.seq)
    x = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
    S, chunk = args.seq, args.chunk
    assert S % chunk == 0
    eps = m.cfg.rms_norm_eps
    m.ensure_rope(S)
    cos, sin = m.cos4, m.sin4
    nq, nkv, hd = m.nq, m.nkv, m.hd

    # warmup (short, with cache) to compile fused ops
    m.alloc_kv_cache(2064)
    m.reset_cache()
    warm = torch.tensor(ids[:2048], dtype=torch.long, device=device)
    m.prefill(warm)
    torch.npu.synchronize()
    m.free_kv_cache()
    torch.npu.reset_peak_memory_stats()

    def layer_chunk_qkv(xn, lw, c0, c1):
        """q/k/v [1, c1-c0, n(q/k/v), hd] from input-LN-normalised hidden states,
        with q/k norms + rope applied for positions c0:c1."""
        qkv = lw.qkv(xn)
        q, k, v = qkv.split([nq * hd, nkv * hd, nkv * hd], dim=-1)
        q = q.view(1, c1 - c0, nq, hd)
        k = k.view(1, c1 - c0, nkv, hd)
        v = v.view(1, c1 - c0, nkv, hd)
        q = torch_npu.npu_rms_norm(q, lw.q_norm, eps)[0]
        k = torch_npu.npu_rms_norm(k, lw.k_norm, eps)[0]
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        q = torch_npu.npu_rotary_mul(q, cos[:, :, c0:c1], sin[:, :, c0:c1])
        k = torch_npu.npu_rotary_mul(k, cos[:, :, c0:c1], sin[:, :, c0:c1])
        return q, k, v

    h0 = hbm_usage_mb()
    prof = PhaseProfiler()
    t0 = time.perf_counter()
    with torch.no_grad():
        h_in = F.embedding(x, m.embed)                      # [1,S,H] frozen layer input
        h_out = h_in.clone()                                # residual stream being updated
        for li in range(m.cfg.num_hidden_layers):
            lw = m.layers[li]
            x_all = torch_npu.npu_rms_norm(h_in, lw.in_ln, eps)[0]  # [1,S,H]
            for c0 in range(0, S, chunk):
                c1 = min(c0 + chunk, S)
                q, k, v = layer_chunk_qkv(x_all[:, c0:c1], lw, c0, c1)
                if c0 > 0:
                    # RECOMPUTE prefix K/V from the frozen layer-input hidden states
                    _, k_pre, v_pre = layer_chunk_qkv(x_all[:, :c1], lw, 0, c1)
                    k_full = torch.cat([k_pre, k], dim=2)
                    v_full = torch.cat([v_pre, v], dim=2)
                else:
                    k_full, v_full = k, v
                with prof.phase("fa"):
                    out = torch_npu.npu_fusion_attention(
                        q, k_full, v_full, nq, "BNSD", atten_mask=m.causal_mask,
                        scale=m.scale, keep_prob=1.0, sparse_mode=3)[0]
                with prof.phase("o_proj"):
                    o = lw.o(out.transpose(1, 2).reshape(1, c1 - c0, nq * hd))
                with prof.phase("post_ln_mlp"):
                    x_chunk, _, h_res = torch_npu.npu_add_rms_norm(o, h_out[:, c0:c1],
                                                                   lw.post_ln, eps)
                    gu = lw.gate_up(x_chunk)
                    act = torch_npu.npu_swiglu(gu, dim=-1)
                    d = lw.down(act)
                    h_out[:, c0:c1] = h_res + d
            # swap buffers for the next layer
            h_in, h_out = h_out, h_in.clone()
    torch.npu.synchronize()
    wall = time.perf_counter() - t0
    h1 = hbm_usage_mb()
    ps = prof.summary()
    res = dict(config="single_recompute", seq=args.seq, chunk=chunk, wall_s=round(wall, 3),
               mem=torch_mem(), hbm_before=h0, hbm_after=h1,
               phases_ms={k: round(v, 1) for k, v in ps.items()})
    print(f"[single_recompute S={args.seq}] wall={wall:.2f}s "
          f"peak={res['mem']['peak_alloc_gb']}GB fa={ps.get('fa', 0):.0f}ms", flush=True)
    return res


def run_cp2(args):
    import torch.distributed as dist
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.npu.set_device(rank)
    dist.init_process_group("hccl", rank=rank, world_size=world)
    device = f"npu:{rank}"
    m = Qwen3Model(MODEL, device, cp_size=2, cp_rank=rank, verbose=(rank == 0))
    ids = make_ids(args.seq)
    assert args.seq % 2 == 0
    x = torch.tensor(ids, dtype=torch.long, device=device)
    # warmup
    warm = torch.tensor(ids[:2048], dtype=torch.long, device=device)
    m.prefill(warm, cp=True)
    torch.npu.synchronize()
    dist.barrier()

    h0 = hbm_usage_mb()
    prof = PhaseProfiler()
    t0 = time.perf_counter()
    logits = m.prefill(x, prof=prof, cp=True)
    torch.npu.synchronize()
    wall = time.perf_counter() - t0
    h1 = hbm_usage_mb()
    ps = prof.summary()
    res = dict(config="cp2", seq=args.seq, rank=rank, wall_s=round(wall, 3),
               mem=torch_mem(), hbm_before=h0, hbm_after=h1,
               phases_ms={k: round(v, 1) for k, v in ps.items()})
    print(f"[cp2 S={args.seq} r{rank}] wall={wall:.2f}s "
          f"fa={ps.get('fa', 0):.0f}ms comm={ps.get('cp_allgather', 0):.0f}ms", flush=True)
    dist.barrier()
    if rank == 0:
        res["logits_present"] = logits is not None
        save_json(os.path.join(OUT_DIR, f"cp2_s{args.seq}.json"), res)
    dist.destroy_process_group()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=["single", "cp2", "single_recompute"], required=True)
    ap.add_argument("--seq", type=int, required=True)
    ap.add_argument("--chunk", type=int, default=4096)
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    if args.config == "single":
        save_json(os.path.join(OUT_DIR, f"single_s{args.seq}.json"), run_single(args))
    elif args.config == "cp2":
        run_cp2(args)
    else:
        save_json(os.path.join(OUT_DIR, f"single_recompute_s{args.seq}.json"),
                  run_single_recompute(args))


if __name__ == "__main__":
    main()
