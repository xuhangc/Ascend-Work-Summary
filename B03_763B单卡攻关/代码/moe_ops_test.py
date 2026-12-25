"""B03 prototype part 1: fused MoE operator chain on 910B2 (torch_npu 2.4).

Validates the grouped-expert matmul path used to serve 763B-class MoE models
(DeepSeek-V4.1 style: top-k routing + grouped expert matmul):
  gating (npu_moe_gating_top_k_softmax) -> torch routing (sort by expert) ->
  npu_grouped_matmul (gate/up) -> SwiGLU -> npu_grouped_matmul (down) ->
  scatter+weighted-sum finalize
against a naive per-expert loop, plus timing of both paths.

Note: npu_moe_init_routing / npu_moe_finalize_routing exist in this torch_npu
build but require the ATB-specific row/expert index contract (probing showed
non-obvious semantics); routing here is done with torch ops, which is the
portable fallback. The grouped matmul — the performance-critical kernel — is
the native NPU operator under test.
"""
import sys
import time

import torch
import torch_npu


def naive_expert_ffn(x_rows, w_gate, w_up, w_down):
    g = torch.nn.functional.silu(x_rows @ w_gate.t()) * (x_rows @ w_up.t())
    return g @ w_down.t()


def main():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    T, H, E, I, K = 256, 512, 8, 256, 2
    x = torch.randn(T, H, device="npu", dtype=torch.bfloat16)
    router_w = (torch.randn(H, E, device="npu", dtype=torch.float32) * 0.05)
    # stacked expert weights [E, I, H] (gate/up) and [E, H, I] (down)
    w_gate = torch.randn(E, I, H, device="npu", dtype=torch.bfloat16) * 0.02
    w_up = torch.randn(E, I, H, device="npu", dtype=torch.bfloat16) * 0.02
    w_down = torch.randn(E, H, I, device="npu", dtype=torch.bfloat16) * 0.02

    # ---- 1. gating (native op) ----
    logits = (x.float() @ router_w)
    out = torch_npu.npu_moe_gating_top_k_softmax(logits, k=K)
    topv, topi = out[0].float(), out[1].to(torch.int64)
    ref_g = torch.softmax(logits, dim=-1)
    rv, ri = torch.topk(ref_g, K, dim=-1)
    rv = rv / rv.sum(-1, keepdim=True)
    print("gating: idx match=%.3f (vals semantics differ from plain softmax+topk, "
          "max|d|=%.3f)" % ((topi == ri).float().mean().item(),
                            (topv - rv).abs().max().item()), flush=True)

    # ---- 2. routing (torch-based) ----
    expert_idx = topi.reshape(-1)                        # [T*K]
    tok_of_row = torch.arange(T * K, device="npu") // K  # token id per row
    order = torch.argsort(expert_idx, stable=True)
    x_sorted = x[tok_of_row[order]]                      # [T*K, H]
    counts = torch.bincount(expert_idx[order], minlength=E)
    gl = counts.cumsum(0).tolist()  # cumulative end-offsets, size == E, incremental
    print("routing: x_sorted", tuple(x_sorted.shape), "counts[:4]",
          counts[:4].tolist(), flush=True)

    # ---- 3. grouped matmul (gate & up); weight layout [K, N] = [H, I] ----
    w_list_g = [w_gate[e].t().contiguous() for e in range(E)]
    w_list_u = [w_up[e].t().contiguous() for e in range(E)]
    w_list_d = [w_down[e].t().contiguous() for e in range(E)]
    try:
        y_g = torch_npu.npu_grouped_matmul([x_sorted], w_list_g, group_list=gl,
                                           split_item=3)[0]
        y_u = torch_npu.npu_grouped_matmul([x_sorted], w_list_u, group_list=gl,
                                           split_item=3)[0]
        print("grouped_matmul ok:", tuple(y_g.shape), flush=True)
    except Exception as e:
        print("grouped_matmul FAILED:", repr(e)[:250], flush=True)
        return

    # ---- 4. swiglu + down ----
    act = torch.nn.functional.silu(y_g) * y_u
    y_d = torch_npu.npu_grouped_matmul([act], w_list_d, group_list=gl,
                                       split_item=3)[0]

    # ---- 5. scatter back + weighted sum ----
    sorted_w = topv.reshape(-1)[order].to(y_d.dtype)
    acc = torch.zeros(T, H, dtype=torch.float32, device="npu")
    acc.index_add_(0, tok_of_row[order], y_d.float() * sorted_w.unsqueeze(1))
    y_out = acc.to(x.dtype)

    # ---- reference (naive per-token, per-expert loop) ----
    ref = torch.zeros(T, H, dtype=torch.float32, device="npu")
    for t in range(T):
        for k in range(K):
            e = int(topi[t, k])
            r = naive_expert_ffn(x[t].unsqueeze(0).float(),
                                 w_gate[e].float(), w_up[e].float(),
                                 w_down[e].float())[0]
            ref[t] += topv[t, k] * r
    err = (y_out.float() - ref).abs()
    print(f"CHAIN vs naive: max={err.max().item():.4f} mean={err.mean().item():.6f} "
          f"rel={err.max().item() / ref.abs().max().item():.2e}", flush=True)

    # ---- timing ----
    def timeit(fn, n=5):
        fn()
        torch.npu.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        torch.npu.synchronize()
        return (time.perf_counter() - t0) / n * 1000

    def fused_path():
        yg = torch_npu.npu_grouped_matmul([x_sorted], w_list_g, group_list=gl,
                                          split_item=3)[0]
        yu = torch_npu.npu_grouped_matmul([x_sorted], w_list_u, group_list=gl,
                                          split_item=3)[0]
        a = torch.nn.functional.silu(yg) * yu
        yd = torch_npu.npu_grouped_matmul([a], w_list_d, group_list=gl,
                                          split_item=3)[0]
        acc2 = torch.zeros(T, H, dtype=torch.float32, device="npu")
        acc2.index_add_(0, tok_of_row[order], yd.float() * sorted_w.unsqueeze(1))
        return acc2

    def naive_path():
        acc = torch.zeros(T, H, dtype=torch.float32, device="npu")
        for t in range(T):
            for k in range(K):
                e = int(topi[t, k])
                acc[t] += topv[t, k] * naive_expert_ffn(
                    x[t].unsqueeze(0), w_gate[e], w_up[e], w_down[e])[0]
        return acc

    t_fused = timeit(fused_path)
    t_naive = timeit(naive_path, n=2)
    print(f"timing (T={T},K={K},E={E}): grouped-chain {t_fused:.2f} ms vs "
          f"naive-loop {t_naive:.2f} ms (speedup {t_naive / t_fused:.1f}x)", flush=True)

    # ---- larger shape probe (closer to 763B per-layer work) ----
    T2, H2, E2, I2, K2 = 1024, 5120, 64, 2304, 6
    x2 = torch.randn(T2, H2, device="npu", dtype=torch.bfloat16)
    rw2 = torch.randn(H2, E2, device="npu", dtype=torch.float32) * 0.01
    logits2 = x2.float() @ rw2
    o2 = torch_npu.npu_moe_gating_top_k_softmax(logits2, k=K2)
    topv2, topi2 = o2[0].float(), o2[1].to(torch.int64)
    ei2 = topi2.reshape(-1)
    tor2 = torch.arange(T2 * K2, device="npu") // K2
    order2 = torch.argsort(ei2, stable=True)
    xs2 = x2[tor2[order2]]
    c2 = torch.bincount(ei2[order2], minlength=E2)
    gl2 = c2.cumsum(0).tolist()
    wg2 = [torch.randn(H2, I2, device="npu", dtype=torch.bfloat16) * 0.02 for _ in range(E2)]
    wu2 = [torch.randn(H2, I2, device="npu", dtype=torch.bfloat16) * 0.02 for _ in range(E2)]
    wd2 = [torch.randn(I2, H2, device="npu", dtype=torch.bfloat16) * 0.02 for _ in range(E2)]
    sw2 = topv2.reshape(-1)[order2].to(torch.bfloat16)

    def big_path():
        yg = torch_npu.npu_grouped_matmul([xs2], wg2, group_list=gl2, split_item=3)[0]
        yu = torch_npu.npu_grouped_matmul([xs2], wu2, group_list=gl2, split_item=3)[0]
        a = torch.nn.functional.silu(yg) * yu
        yd = torch_npu.npu_grouped_matmul([a], wd2, group_list=gl2, split_item=3)[0]
        return yd

    t_big = timeit(big_path, n=3)
    flops = T2 * K2 * 3 * 2 * H2 * I2  # 3 matmuls (gate,up,down), 2 flops/MAC
    print(f"large probe (T={T2},K={K2},E={E2},H={H2},I={I2}): {t_big:.2f} ms "
          f"= {flops / t_big / 1e9:.0f} GFLOP/s effective", flush=True)


if __name__ == "__main__":
    main()
