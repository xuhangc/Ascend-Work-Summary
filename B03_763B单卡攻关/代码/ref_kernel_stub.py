"""Torch stubs for the reference TileLang kernels (b03/ref/kernel.py).

Lets the official reference model.py run on CPU/NPU-torch for verification:
every stub mirrors the reference kernel's mathematical contract.

  act_quant(x, bs, scale_fmt, scale_dtype, inplace):
      block-wise FP8 quant (pow2 ue8m0 scales when scale_fmt set); inplace=True
      returns the quant->dequant round-trip (fp8 rounding applied to x).
  fp8_gemm / fp4_gemm:
      dequantise weights (block scales) and matmul in fp32/bf16 — the
      "dequantised evaluation" path (no activation quant inside the gemm).
  hc_split_sinkhorn / sparse_attn:
      direct ports (see dsv41_ops.py, self-tested against naive references).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from dsv41_ops import hc_split_sinkhorn as _hc_split_sinkhorn
from dsv41_ops import sparse_attn as _sparse_attn

FP8_MAX = 448.0
FP4_MAX = 6.0
FP4_TABLE = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                          0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


def _block_amax_scale(x: torch.Tensor, block: int, vmax: float, round_scale: bool):
    """s = amax/block-wise / vmax (pow2-rounded when round_scale), min clamp."""
    shp = x.shape
    xf = x.float().reshape(-1, block)
    amax = xf.abs().amax(dim=1).clamp(min=1e-12)
    if round_scale:
        s = torch.pow(2.0, torch.ceil(torch.log2(amax / vmax)))
    else:
        s = amax / vmax
    return s.reshape(*shp[:-1], shp[-1] // block), xf, amax


def act_quant(x: torch.Tensor, block_size: int = 128, scale_fmt=None,
              scale_dtype=torch.float32, inplace: bool = False):
    """Block-wise FP8 quantisation. inplace=True: quant->dequant round-trip on x."""
    round_scale = scale_fmt is not None
    s, xf, _ = _block_amax_scale(x, block_size, FP8_MAX, round_scale)
    s_exp = s.repeat_interleave(block_size, dim=-1)
    q = (xf / s_exp).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    deq = (q.float() * s_exp).to(x.dtype).reshape(x.shape)
    if inplace:
        x.copy_(deq)
        return x
    return q.reshape(*x.shape[:-1], x.shape[-1] // block_size, block_size) \
              .reshape(*x.shape).to(torch.float8_e4m3fn), s


def fp4_act_quant(x: torch.Tensor, block_size: int = 32, inplace: bool = False,
                  scale_dtype=None):
    """Block-wise FP4 (E2M1) quantisation; inplace=True round-trips x.
    scale_dtype=None (or e8m0-as-uint8) -> pow2 scales; e4m3fn -> linear scales."""
    round_scale = scale_dtype not in (torch.float8_e4m3fn,)
    s, xf, _ = _block_amax_scale(x, block_size, FP4_MAX, round_scale)
    s_exp = s.repeat_interleave(block_size, dim=-1)
    q = (xf / s_exp).clamp(-FP4_MAX, FP4_MAX)
    # nearest E2M1 value
    tab = FP4_TABLE.to(q.device)
    idx = (tab.unsqueeze(0) - q.unsqueeze(-1)).abs().argmin(-1)
    deq = tab[idx].float() * s_exp
    deq = deq.to(x.dtype).reshape(x.shape)
    if inplace:
        x.copy_(deq)
        return x
    packed = (idx[..., 0::2].to(torch.uint8) | (idx[..., 1::2].to(torch.uint8) << 4))
    return packed.view(torch.int8).reshape(*x.shape[:-1], x.shape[-1] // 2), s


def _dequant_fp8_weight(weight: torch.Tensor, scale: torch.Tensor, block: int):
    """weight [out,in] fp8e4m3 (or packed), scale [out/bs, in/bs] or [out, in/bs]
    stored possibly as e8m0 bytes -> float weight."""
    w = weight
    if w.dtype == torch.float8_e4m3fn:
        s = scale
        if s.dtype in (torch.int8, torch.uint8) or s.element_size() == 1:
            s = torch.pow(2.0, s.view(torch.uint8).float() - 127.0)
        ob, ib = s.shape
        w = w.float().view(ob, block, ib, block) * s.unsqueeze(1).unsqueeze(3)
        return w.reshape(-1, ib * block)[:, : w.shape[-1]] if False else \
            w.reshape(ob * block, ib * block)
    raise ValueError(f"unexpected weight dtype {w.dtype}")


def fp8_gemm(x: torch.Tensor, s_x: torch.Tensor, weight: torch.Tensor,
             w_scale: torch.Tensor, scale_dtype=torch.float32,
             block_size: int = 32, out_dtype=torch.bfloat16):
    """x fp8 [M,K] + scales, weight fp8 [N,K] + block scales -> [M,N]."""
    w_deq = _dequant_fp8_weight(weight, w_scale, block_size)   # [N, K]
    # dequantise activations if fp8
    xf = x
    if x.dtype == torch.float8_e4m3fn:
        s = s_x
        if s.dtype in (torch.int8, torch.uint8):
            s = torch.pow(2.0, s.view(torch.uint8).float() - 127.0)
        xf = (x.float().reshape(*x.shape[:-1], -1, block_size)
              * s.unsqueeze(-1)).reshape(*x.shape[:-1], -1)
    y = xf.float() @ w_deq.t().float()
    return y.to(out_dtype)


def fp4_gemm(x: torch.Tensor, s_x: torch.Tensor, weight: torch.Tensor,
             w_scale: torch.Tensor, scale_dtype=torch.float32,
             act_block_size: int = 32, out_dtype=torch.bfloat16):
    """x fp8/fp4 [M,K], packed fp4 weight [N, K//2] + e8m0 scales [N, K//32]."""
    w = weight
    if w.dtype in (torch.int8, torch.uint8):
        xu = w.view(torch.uint8) if w.dtype == torch.int8 else w
        low = xu & 0x0F
        high = (xu >> 4) & 0x0F
        tab = FP4_TABLE.to(w.device)
        vals = torch.stack([tab[low.long()], tab[high.long()]], dim=-1) \
                  .flatten(-2).float()                        # [N, K]
        s = w_scale
        if s.dtype in (torch.int8, torch.uint8):
            s = torch.pow(2.0, s.view(torch.uint8).float() - 127.0)
        n, k_half = vals.shape
        k = k_half * 2
        vals = vals.reshape(n, k // 32, 32) * s.unsqueeze(-1)
        w_deq = vals.reshape(n, k)
    else:
        w_deq = _dequant_fp8_weight(weight, w_scale, 32)
    xf = x
    if x.dtype == torch.float8_e4m3fn:
        s = s_x
        if s.dtype in (torch.int8, torch.uint8):
            s = torch.pow(2.0, s.view(torch.uint8).float() - 127.0)
        xf = (x.float().reshape(*x.shape[:-1], -1, act_block_size)
              * s.unsqueeze(-1)).reshape(*x.shape[:-1], -1)
    y = xf.float() @ w_deq.t().float()
    return y.to(out_dtype)


def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4,
                      sinkhorn_iters=20, eps=1e-6):
    b, s, _ = mixes.size()
    pre, post, comb = _hc_split_sinkhorn(
        mixes.reshape(-1, mixes.shape[-1]), hc_scale, hc_base,
        hc_mult, sinkhorn_iters, eps)
    return (pre.view(b, s, hc_mult), post.view(b, s, hc_mult),
            comb.view(b, s, hc_mult, hc_mult))


def sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
    return _sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale)
