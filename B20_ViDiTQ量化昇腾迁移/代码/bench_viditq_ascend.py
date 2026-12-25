#!/usr/bin/env python3
"""
bench_viditq_ascend.py — B20: ViDiT-Q W8A8 low-bit quantization migrated to Ascend 910B2.

Synthetic diffusion-transformer (DiT) block stack on Ascend 910B2 (CANN 8.0.RC3,
torch_npu 2.4.0). Every linear layer (qkv / out_proj / fc1 / fc2) is wrapped by
AscendQuantLinear (ascend_quant_layer.py — ViDiT-Q channel-balanced + Hadamard-
rotated W8A8, CUDA paths replaced by npu_dynamic_quant + npu_quant_matmul), and
three modes are compared:

  bf16 : original BF16 linear (baseline)
  fake : software W8A8 quant->dequant simulation (device-independent error reference)
  real : true int8 W8A8 via Ascend kernels (npu_dynamic_quant + npu_quant_matmul)

Metrics per mode:
  - end-to-end error on a held-out test input (cosine / rel-L2 vs bf16)
  - per-layer isolated error on captured calibration activations
  - NPU-resident weight bytes (fp weights offloaded for fake/real) + peak HBM
  - forward latency (ms/iter, warmup + npu.synchronize)
Ablations / analyses:
  - rotation ON/OFF (real mode) — isolates the Hadamard-rotation cost (compute+memory)
  - activation distribution before vs after (x*S)@H — channel-max spread & kurtosis
    (validates that channel balancing + rotation suppress outlier channels)

Writes results JSON (consumed by make_b20_figs.py) + prints a summary table.

Usage (server):
  source /root/work/env.sh
  python bench_viditq_ascend.py --out /root/work/results_b20
"""
import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ascend_quant_layer import AscendQuantLinear  # noqa: E402

try:
    import torch_npu  # noqa: F401
    HAS_NPU = True
except Exception:
    HAS_NPU = False


# ------------------------------- model ------------------------------------ #
class DiTBlock(nn.Module):
    """Pre-norm DiT block: LN1->qkv->MHA->out_proj->+res;  LN2->fc1->GELU->fc2->+res."""

    def __init__(self, cfg, mode, alpha, use_rotation, device):
        super().__init__()
        C, heads, fm = cfg["C"], cfg["heads"], cfg["ffn_mult"]
        dt = torch.bfloat16
        self.C, self.heads, self.hd = C, heads, C // heads
        self.ln1 = nn.LayerNorm(C, dtype=dt, device=device)
        self.ln2 = nn.LayerNorm(C, dtype=dt, device=device)
        self.qkv = AscendQuantLinear(nn.Linear(C, 3 * C, dtype=dt, device=device),
                                     mode, alpha, use_rotation, device=device)
        self.outp = AscendQuantLinear(nn.Linear(C, C, dtype=dt, device=device),
                                      mode, alpha, use_rotation, device=device)
        self.fc1 = AscendQuantLinear(nn.Linear(C, fm * C, dtype=dt, device=device),
                                     mode, alpha, use_rotation, device=device)
        self.fc2 = AscendQuantLinear(nn.Linear(fm * C, C, dtype=dt, device=device),
                                     mode, alpha, use_rotation, device=device)

    def forward(self, x):
        B, S, C = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, S, self.heads, self.hd).transpose(1, 2)
        k = k.view(B, S, self.heads, self.hd).transpose(1, 2)
        v = v.view(B, S, self.heads, self.hd).transpose(1, 2)
        att = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(self.hd), dim=-1) @ v
        att = att.transpose(1, 2).reshape(B, S, C)
        x = x + self.outp(att)
        h2 = self.ln2(x)
        x = x + self.fc2(F.gelu(self.fc1(h2)))
        return x


class DiTStack(nn.Module):
    def __init__(self, cfg, mode, alpha, use_rotation, device):
        super().__init__()
        self.blocks = nn.ModuleList(
            DiTBlock(cfg, mode, alpha, use_rotation, device)
            for _ in range(cfg["num_blocks"]))

    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        return x


# ------------------------------- helpers ---------------------------------- #
def make_inputs(cfg, device, seed, batch):
    """Gaussian input with per-channel log-uniform imbalance (0.2x..8x) — a proxy
    for transformer outlier channels, so channel balancing has structure to fix."""
    g = torch.Generator().manual_seed(seed)
    C, S = cfg["C"], cfg["seq"]
    x = torch.randn(batch, S, C, generator=g)
    u = torch.rand(1, 1, C, generator=g)
    lo, hi = math.log(0.2), math.log(8.0)
    cs = torch.exp(torch.tensor(lo) + u * (hi - lo))  # log-uniform 0.2x..8x
    return (x * cs).to(device=device, dtype=torch.bfloat16)


def capture_acts(model, x):
    """Run x through model, capture each AscendQuantLinear's input activation."""
    acts, hooks = {}, []

    def mk(name):
        def fn(mod, inp, out):
            acts[name] = inp[0].detach()
        return fn

    for name, mod in model.named_modules():
        if isinstance(mod, AscendQuantLinear):
            hooks.append(mod.register_forward_hook(mk(name)))
    with torch.no_grad():
        model(x)
    for h in hooks:
        h.remove()
    return acts


def calibrate_all(model, acts):
    for name, mod in model.named_modules():
        if isinstance(mod, AscendQuantLinear) and mod.mode != "bf16":
            a = acts[name]
            mod.calibrate(a.reshape(-1, a.shape[-1]))


def offload_all(model):
    for m in model.modules():
        if isinstance(m, AscendQuantLinear):
            m.offload_fp()


def sync():
    if HAS_NPU:
        torch_npu.npu.synchronize()


def reset_peak():
    if HAS_NPU:
        torch_npu.npu.reset_peak_memory_stats()


def peak_gb():
    return torch_npu.npu.max_memory_allocated() / 1e9 if HAS_NPU else 0.0


def bench_forward(model, x, iters, warmup=3):
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
    sync()
    reset_peak()
    t0 = time.time()
    with torch.no_grad():
        for _ in range(iters):
            out = model(x)
    sync()
    ms = (time.time() - t0) / iters * 1000.0
    return out, ms, peak_gb()


def weight_bytes(model):
    tot = 0
    for t in list(model.parameters()) + list(model.buffers()):
        if str(t.device).startswith("npu") and t.numel() > 0:
            tot += t.numel() * t.element_size()
    return tot


def cos_rel(a, b):
    a = a.float().reshape(-1)
    b = b.float().reshape(-1)
    cos = F.cosine_similarity(a, b, dim=0).item()
    rel = ((a - b).norm() / b.norm().clamp(min=1e-12)).item()
    return cos, rel


def per_layer_error(ref, qmod, acts):
    """Isolated per-layer quant error: same captured activation -> bf16 layer vs quant layer."""
    ref_modules = dict(ref.named_modules())
    res = {}
    with torch.no_grad():
        for name, mod in qmod.named_modules():
            if not isinstance(mod, AscendQuantLinear) or mod.mode == "bf16":
                continue
            x = acts[name]
            y_ref = ref_modules[name](x)
            y_q = mod(x)
            cos, rel = cos_rel(y_q, y_ref)
            res[name] = {"cos": round(cos, 6), "rel_l2": round(rel, 6)}
    return res


def chan_stats(t):
    """Per-channel max spread + kurtosis of a [..., C] fp32 tensor."""
    cm = t.abs().amax(dim=tuple(range(t.dim() - 1)))          # [C]
    flat = t.reshape(-1).float()
    mu, sd = flat.mean(), flat.std().clamp(min=1e-12)
    kurt = (((flat - mu) / sd) ** 4).mean().item() - 3.0      # excess kurtosis
    return {
        "chan_max_over_median": round((cm.max() / cm.median().clamp(min=1e-12)).item(), 3),
        "chan_max_p99_over_p50": round((cm.quantile(0.99) / cm.quantile(0.50).clamp(min=1e-12)).item(), 3),
        "kurtosis_excess": round(kurt, 3),
        "global_max_abs": round(flat.abs().max().item(), 3),
    }


def rotation_analysis(model, acts, name):
    mod = dict(model.named_modules())[name]
    x = acts[name].float()                          # [B,S,C] fp32
    with torch.no_grad():
        xr = mod._apply_scale_rotate(x)             # (x*S)@H, fp32
    return {"before": chan_stats(x.cpu()), "after": chan_stats(xr.cpu())}


# -------------------------------- main ------------------------------------ #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/root/work/results_b20")
    ap.add_argument("--C", type=int, default=512)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--ffn", type=int, default=4)
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--seq", type=int, default=192)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg = {"C": args.C, "heads": args.heads, "ffn_mult": args.ffn,
           "num_blocks": args.blocks, "seq": args.seq}
    device = "npu:0" if (HAS_NPU and torch.npu.is_available()) else "cpu"
    os.makedirs(args.out, exist_ok=True)

    calib_x = make_inputs(cfg, device, seed=1234, batch=args.batch)
    test_x = make_inputs(cfg, device, seed=999, batch=args.batch)

    results = {"config": vars(args), "device": device,
               "model": {"params_M": None}, "modes": {},
               "ablation": {}, "rotation_analysis": {}, "notes": []}

    # --- bf16 reference: calibration activations + e2e baseline -------------
    torch.manual_seed(args.seed)
    ref = DiTStack(cfg, "bf16", args.alpha, True, device).to(device).eval()
    results["model"]["params_M"] = round(sum(p.numel() for p in ref.parameters()) / 1e6, 3)
    acts = capture_acts(ref, calib_x)
    with torch.no_grad():
        ref_out = ref(test_x)

    # --- three modes --------------------------------------------------------
    for mode in ("bf16", "fake", "real"):
        torch.manual_seed(args.seed)          # identical fp weights across modes
        model = DiTStack(cfg, mode, args.alpha, True, device).to(device).eval()
        if mode != "bf16":
            calibrate_all(model, acts)
        offload_all(model)                    # fp -> CPU for fake/real (fair HBM)
        out, ms, pk = bench_forward(model, test_x, args.iters)
        cos, rel = cos_rel(out, ref_out)
        entry = {
            "e2e_cos": round(cos, 6), "e2e_rel_l2": round(rel, 6),
            "weight_MB": round(weight_bytes(model) / 1e6, 2),
            "peak_hbm_GB": round(pk, 3), "latency_ms": round(ms, 2),
            "per_layer": per_layer_error(ref, model, acts) if mode != "bf16" else {},
        }
        if mode == "real":
            wq_b = sum(t.numel() * t.element_size() for t in model.buffers()
                       if t.dtype == torch.int8 and t.numel() > 0)
            entry["int8_weight_MB"] = round(wq_b / 1e6, 2)
            rot_b = sum(t.numel() * t.element_size() for n, t in model.named_buffers()
                        if n.endswith("rotation") and t.numel() > 0)
            entry["rotation_MB"] = round(rot_b / 1e6, 2)
        results["modes"][mode] = entry
        del model
        if HAS_NPU:
            torch_npu.npu.empty_cache()

    # --- rotation ablation (real, rotation OFF) ------------------------------
    torch.manual_seed(args.seed)
    model_nr = DiTStack(cfg, "real", args.alpha, False, device).to(device).eval()
    calibrate_all(model_nr, acts)
    offload_all(model_nr)
    out_nr, ms_nr, pk_nr = bench_forward(model_nr, test_x, args.iters)
    cos_nr, rel_nr = cos_rel(out_nr, ref_out)
    results["ablation"]["rotation_off"] = {
        "e2e_cos": round(cos_nr, 6), "e2e_rel_l2": round(rel_nr, 6),
        "weight_MB": round(weight_bytes(model_nr) / 1e6, 2),
        "peak_hbm_GB": round(pk_nr, 3), "latency_ms": round(ms_nr, 2)}
    del model_nr
    if HAS_NPU:
        torch_npu.npu.empty_cache()

    # --- rotation distribution analysis (fresh calibrated real model) --------
    torch.manual_seed(args.seed)
    model_ra = DiTStack(cfg, "real", args.alpha, True, device).to(device).eval()
    calibrate_all(model_ra, acts)
    for lname in ("blocks.0.qkv", "blocks.0.fc1", "blocks.1.fc2"):
        if lname in acts:
            results["rotation_analysis"][lname] = rotation_analysis(model_ra, acts, lname)
    del model_ra

    results["notes"] = [
        "Synthetic DiT stack (no external repo/weights): ViDiT-Q channel-balance + Hadamard-rotation W8A8 migrated to Ascend via npu_dynamic_quant + npu_quant_matmul (signatures verified on-device, pattern matches lab/model.py validated in B14-B18).",
        "fake = software quant simulation (error reference, FP matmul); real = true int8 Ascend kernels. fp weights offloaded to CPU for fake/real so HBM comparison is fair.",
        "Dense rotation buffer [C_in,C_in] fp32 dominates NPU-resident bytes at this scale; production ViDiT-Q uses a fast Hadamard transform (O(C log C), sign-only storage) — dense-H storage is the memory bottleneck to fix (see B19 FHT).",
        "Calibration activations captured from the bf16 reference forward (calib input has per-channel log-uniform imbalance 0.2x-8x); e2e error measured on a disjoint test input (seed 999).",
    ]

    path = os.path.join(args.out, "b20_metrics.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\n=== B20 ViDiT-Q W8A8 Ascend migration — summary ===")
    hdr = f"{'mode':<10}{'e2e_cos':>10}{'e2e_relL2':>11}{'weight_MB':>11}{'peak_HBM_GB':>13}{'lat_ms':>9}"
    print(hdr)
    for mode, r in results["modes"].items():
        print(f"{mode:<10}{r['e2e_cos']:>10.6f}{r['e2e_rel_l2']:>11.6f}"
              f"{r['weight_MB']:>11.2f}{r['peak_hbm_GB']:>13.3f}{r['latency_ms']:>9.2f}")
    ro = results["ablation"]["rotation_off"]
    print(f"{'real-noRot':<10}{ro['e2e_cos']:>10.6f}{ro['e2e_rel_l2']:>11.6f}"
          f"{ro['weight_MB']:>11.2f}{ro['peak_hbm_GB']:>13.3f}{ro['latency_ms']:>9.2f}")
    print(f"\nparams={results['model']['params_M']}M  device={device}  JSON -> {path}")


if __name__ == "__main__":
    main()