"""B03 prototype part 2: W4A16 / W8A16 grouped-quant weight matmul on 910B2.

The 763B single-card plan relies on keeping quantised weights host-resident and
streaming them; the matmul kernel is npu_weight_quant_batchmatmul with
antiquant_group_size. This script validates numerics vs a dequant reference and
measures speed for per-channel (group=0) and per-group (group=128) layouts.
"""
import sys
import time

import torch
import torch_npu


def main():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    M, K, N = 64, 4096, 4096
    x = torch.randn(M, K, device="npu", dtype=torch.bfloat16)
    w = torch.randn(K, N, device="npu", dtype=torch.bfloat16) * 0.02  # [in, out]

    def quant_perchannel(w):
        scale = (w.float().abs().amax(dim=0) / 127.0).clamp(min=1e-8)  # [N]
        wq = torch.round(w.float() / scale).clamp(-127, 127).to(torch.int8)
        return wq, scale

    def quant_per_group(w, g):
        # groups along the input dim K: scale [K/g, N]
        K_, N_ = w.shape
        wf = w.float().view(K_ // g, g, N_)
        scale = (wf.abs().amax(dim=1) / 127.0).clamp(min=1e-8)  # [K/g, N]
        wq = torch.round(wf / scale.unsqueeze(1)).clamp(-127, 127).to(torch.int8)
        return wq.view(K_, N_), scale

    ref = (x.float() @ w.float()).to(torch.bfloat16)

    # ---- per-channel (group=0) ----
    wq, scale = quant_perchannel(w)
    try:
        out = torch_npu.npu_weight_quant_batchmatmul(x, wq, scale.to(torch.bfloat16),
                                                     antiquant_group_size=0)
        err = (out.float() - ref.float()).abs()
        rel = err.max().item() / ref.float().abs().max().item()
        print(f"per-channel W8A16: ok max={err.max().item():.4f} rel={rel:.2e} "
              f"shape={tuple(out.shape)}", flush=True)
        perchannel_ok = True
    except Exception as e:
        print("per-channel W8A16 FAILED:", repr(e)[:250], flush=True)
        perchannel_ok = False

    # ---- per-group (group=128) ----
    for g in (128,):
        wqg, scaleg = quant_per_group(w, g)
        for layout, sc in [("[K/g,N]", scaleg), ("[N,K/g]", scaleg.t().contiguous())]:
            try:
                out = torch_npu.npu_weight_quant_batchmatmul(x, wqg, sc.to(torch.bfloat16),
                                                             antiquant_group_size=g)
                err = (out.float() - ref.float()).abs()
                rel = err.max().item() / ref.float().abs().max().item()
                print(f"per-group g={g} scale {layout}: max={err.max().item():.4f} "
                      f"rel={rel:.2e}", flush=True)
            except Exception as e:
                print(f"per-group g={g} scale {layout} FAILED:", repr(e)[:200], flush=True)

    # ---- timing ----
    if perchannel_ok:
        def t_op():
            return torch_npu.npu_weight_quant_batchmatmul(x, wq, scale.to(torch.bfloat16),
                                                          antiquant_group_size=0)
        t_op()
        torch.npu.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            t_op()
        torch.npu.synchronize()
        t_q = (time.perf_counter() - t0) / 20 * 1000

        def t_bf16():
            return x @ w
        t_bf16()
        torch.npu.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            t_bf16()
        torch.npu.synchronize()
        t_b = (time.perf_counter() - t0) / 20 * 1000
        print(f"timing M={M}: quant_matmul {t_q:.3f} ms vs bf16 matmul {t_b:.3f} ms "
              f"({t_b / t_q:.2f}x)", flush=True)

        # larger M (prefill-like)
        M2 = 2048
        x2 = torch.randn(M2, K, device="npu", dtype=torch.bfloat16)
        t0 = time.perf_counter()
        for _ in range(5):
            torch_npu.npu_weight_quant_batchmatmul(x2, wq, scale.to(torch.bfloat16), antiquant_group_size=0)
        torch.npu.synchronize()
        t_q2 = (time.perf_counter() - t0) / 5 * 1000
        t0 = time.perf_counter()
        for _ in range(5):
            x2 @ w
        torch.npu.synchronize()
        t_b2 = (time.perf_counter() - t0) / 5 * 1000
        print(f"timing M={M2}: quant_matmul {t_q2:.3f} ms vs bf16 {t_b2:.3f} ms "
              f"({t_b2 / t_q2:.2f}x)", flush=True)


if __name__ == "__main__":
    main()
