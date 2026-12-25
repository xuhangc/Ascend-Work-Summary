"""DeepSeek-V4.1 checkpoint quantisation codec: FP8/FP4 -> BF16 -> int8(group).

Format facts (from the official reference inference/convert.py + model.py):
  * FP8 weights: torch.float8_e4m3fn [out, in], scale [out/32, in/32] stored as
    E8M0 bytes (value = 2^(byte-127)); dequant = fp8 * 2^(s-127) per 32x32 block.
  * FP4 (expert) weights: packed 2-per-byte (low nibble = element 2i, high = 2i+1),
    E2M1FN table [0,.5,1,1.5,2,3,4,6,0,-.5,...]; scale [out, in/32] E8M0.
  * E8M0/F32 scales are raw bytes in the checkpoint (torch 2.4 has no e8m0 dtype).

Runtime target layout for npu_weight_quant_batchmatmul (validated in B03 w4a16_test):
  weight int8 [K, N] (= [in, out], transposed), scale bf16 [K/g, N], g=128.
"""
from __future__ import annotations

import torch

FP4_TABLE = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=torch.float32)

FP8_MAX = 448.0


def e8m0_to_float(scale_bytes: torch.Tensor) -> torch.Tensor:
    """E8M0 byte(s) -> float powers of two: 2^(x-127).

    E8M0 is UNSIGNED (byte 128 = 2^1); checkpoints may store it as int8 with
    wraparound, so reinterpret the bits as uint8 first."""
    x = scale_bytes.view(torch.uint8)
    return torch.pow(2.0, x.float() - 127.0)


def dequant_fp8_weight(w_fp8: torch.Tensor, scale: torch.Tensor,
                       block: int = 32) -> torch.Tensor:
    """[out,in] fp8e4m3 + [out/block, in/block] e8m0 bytes -> [out,in] float32."""
    w = w_fp8.float()
    s = e8m0_to_float(scale)
    out, in_ = w.shape
    ob, ib = s.shape
    assert ob * block >= out and ib * block >= in_
    w = w.view(ob, block, ib, block) * s.unsqueeze(1).unsqueeze(3)
    return w.view(out, in_) if (ob * block == out and ib * block == in_) \
        else w.reshape(ob * block, ib * block)[:out, :in_]


def unpack_fp4(packed: torch.Tensor) -> torch.Tensor:
    """[out, in//2] packed bytes -> [out, in] float values from the E2M1FN table
    (low nibble first), matching reference convert.py."""
    x = packed.view(torch.uint8) if packed.dtype in (torch.int8, torch.uint8) else packed
    low = x & 0x0F
    high = (x >> 4) & 0x0F
    table = FP4_TABLE.to(x.device)
    return torch.stack([table[low.long()], table[high.long()]], dim=-1).flatten(-2)


def dequant_fp4_weight(packed: torch.Tensor, scale: torch.Tensor,
                       block: int = 32) -> torch.Tensor:
    """[out,in//2] packed + [out, in//block] e8m0 -> [out,in] float32."""
    vals = unpack_fp4(packed)
    s = e8m0_to_float(scale)
    out, in_ = vals.shape
    vals = vals.view(out, in_ // block, block) * s.unsqueeze(-1)
    return vals.view(out, in_)


def requant_int8(w: torch.Tensor, group: int = 128):
    """[out, in] float -> (wq int8 [in, out], scale bf16 [in//group, out]).

    Per (input-group, output-channel) symmetric int8, the layout accepted by
    torch_npu.npu_weight_quant_batchmatmul(antiquant_group_size=group)."""
    wf = w.float()
    out, in_ = wf.shape
    assert in_ % group == 0
    g = in_ // group
    wg = wf.view(out, g, group)
    scale = (wg.abs().amax(dim=2) / 127.0).clamp(min=1e-12)   # [out, g]
    wq = torch.round(wg / scale.unsqueeze(2)).clamp(-127, 127).to(torch.int8)
    wq_t = wq.view(out, in_).t().contiguous()                  # [in, out]
    scale_t = scale.t().contiguous().to(torch.bfloat16)        # [g, out]
    return wq_t, scale_t


def dequant_any(weight: torch.Tensor, scale: torch.Tensor | None,
                expert: bool = False) -> torch.Tensor:
    """Dispatch on the stored dtype: fp8e4m3 / packed-fp4 / plain."""
    if weight.dtype == torch.float8_e4m3fn:
        return dequant_fp8_weight(weight, scale)
    if weight.dtype in (torch.int8, torch.uint8) and expert and weight.dim() == 2 \
            and weight.shape[1] % 2 == 0 and scale is not None:
        # packed fp4 heuristic is decided by the converter from the header, not here
        raise ValueError("use dequant_fp4_weight explicitly for packed fp4")
    return weight.float()


# --------------------------------------------------------------------------- #
# self-tests (run: python dsv41_quant.py)
# --------------------------------------------------------------------------- #
def _selftest():
    torch.manual_seed(0)
    out, in_ = 64, 128
    # --- fp8 round trip (scale = pow2 ceil of amax/448, like ue8m0 weight scales) ---
    w = torch.randn(out, in_) * 0.5
    wb = w.view(out // 32, 32, in_ // 32, 32)
    amax = wb.abs().amax(dim=(1, 3))  # [ob, ib]
    s_float = torch.pow(2.0, torch.ceil(torch.log2(amax / FP8_MAX)))
    wq8 = (w.view(out // 32, 32, in_ // 32, 32) / s_float.unsqueeze(1).unsqueeze(3)
           ).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).view(out, in_)
    scale_bytes = (torch.log2(s_float) + 127).to(torch.uint8)
    w_deq = dequant_fp8_weight(wq8, scale_bytes)
    # exact contract: dequant == stored fp8 values * block scale
    s_exp = s_float.repeat_interleave(32, 0).repeat_interleave(32, 1)
    recon_err = (w_deq - wq8.float() * s_exp).abs().max().item()
    # vs original: e4m3 has a 3-bit mantissa, so allow ~12% of max|w|
    err = (w_deq - w).abs().max().item() / w.abs().max().item()
    print(f"fp8 dequant: recon_err={recon_err:.2e} rel-vs-source={err:.4f}", flush=True)
    assert recon_err < 1e-5
    assert err < 0.12

    # --- fp4 unpack order + dequant ---
    vals = torch.randn(out, in_) * 2.0
    q4 = torch.round(vals / 2.0 * 2).clamp(-6, 6)  # coarse; just for order check
    # emulate packing: low nibble = element 2i
    low = torch.zeros(out, in_ // 2, dtype=torch.uint8)
    high = torch.zeros(out, in_ // 2, dtype=torch.uint8)
    idx = torch.arange(in_ // 2)
    # find table indices for vals (nearest)
    tab = FP4_TABLE
    def nearest(v):
        d = (tab.unsqueeze(0) - v.unsqueeze(-1)).abs()
        return d.argmin(-1)
    li = nearest(vals[:, 0::2].float())
    hi = nearest(vals[:, 1::2].float())
    packed = (li.to(torch.uint8) | (hi.to(torch.uint8) << 4)).view(torch.int8)
    unpacked = unpack_fp4(packed)
    order_ok = torch.equal(unpacked[:, 0::2], tab[li].float()) and \
        torch.equal(unpacked[:, 1::2], tab[hi].float())
    print("fp4 nibble order (low=elem2i):", order_ok, flush=True)
    assert order_ok
    # fp4 dequant with e8m0 scale
    s4 = torch.pow(2.0, torch.randint(-2, 2, (out, in_ // 32)).float())
    sb = (torch.log2(s4) + 127).to(torch.uint8)
    vq = torch.round(vals / s4.repeat_interleave(32, 1)).clamp(-6, 6)
    li = nearest(vq[:, 0::2]); hi = nearest(vq[:, 1::2])
    packed = (li.to(torch.uint8) | (hi.to(torch.uint8) << 4)).view(torch.int8)
    w_deq4 = dequant_fp4_weight(packed, sb)
    # reference: table values * scale
    ref4 = tab[torch.stack([li, hi], -1).flatten(-2).long()].float() * \
        s4.repeat_interleave(32, 1)
    err4 = (w_deq4 - ref4).abs().max().item()
    print("fp4 dequant exact vs table ref:", err4, flush=True)
    assert err4 == 0.0

    # --- int8 requant layout + round trip ---
    w2 = torch.randn(256, 512) * 0.1
    wq_t, scale_t = requant_int8(w2, group=128)
    assert wq_t.shape == (512, 256) and scale_t.shape == (4, 256)
    # dequant back and compare
    wg = wq_t.t().float().view(256, 4, 128) * scale_t.t().float().unsqueeze(-1)
    w_back = wg.view(256, 512)
    rel = (w_back - w2).abs().max().item() / w2.abs().max().item()
    print(f"int8 g=128 requant rel err: {rel:.4f}", flush=True)
    assert rel < 0.02
    print("ALL QUANT SELFTESTS PASSED", flush=True)


if __name__ == "__main__":
    _selftest()
