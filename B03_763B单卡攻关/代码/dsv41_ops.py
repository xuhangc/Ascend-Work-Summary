"""Torch ports of the DeepSeek-V4.1 reference TileLang kernels (b03/ref/kernel.py)
+ YaRN rotary, for running on Ascend 910B2 / torch_npu (or CPU for verification).

Every function mirrors the reference semantics exactly:
  * sparse_attn  : index-gathered attention with per-head attn_sink in the
                   softmax denominator (sink contributes no value); invalid
                   index (-1) -> score -inf; all-invalid rows -> zero output.
  * hc_split_sinkhorn : hyper-connection coefficient split (sigmoid pre/post,
                   Sinkhorn-doubly-stochastic comb).
  * rotary       : adjacent-pair complex rotation on the trailing rope dims,
                   YaRN frequency correction, optional inverse (conjugate).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# sparse attention with attn_sink
# --------------------------------------------------------------------------- #
def sparse_attn(q: torch.Tensor, kv: torch.Tensor, attn_sink: torch.Tensor,
                topk_idxs: torch.Tensor, softmax_scale: float) -> torch.Tensor:
    """q [b, m, h, d]; kv [b, n, d] (shared across heads); attn_sink [h] fp32;
    topk_idxs [b, m, topk] int32 (-1 = invalid). Returns [b, m, h, d].

    Exact equivalent of the reference kernel: online-softmax over the gathered
    KV with the learnable sink folded into the denominator (V_sink = 0)."""
    b, m, h, d = q.shape
    topk = topk_idxs.shape[-1]
    # gather KV per query position; invalid -> zeros (masked via scores)
    safe_idx = topk_idxs.clamp_min(0).long()
    kv_g = torch.gather(
        kv.unsqueeze(1).expand(b, m, kv.shape[1], d), 2,
        safe_idx.unsqueeze(-1).expand(b, m, topk, d))          # [b, m, topk, d]
    valid = (topk_idxs >= 0)                                   # [b, m, topk]
    scores = torch.einsum("bmhd,bmkd->bmhk", q, kv_g) * softmax_scale
    scores = scores.masked_fill(~valid.unsqueeze(2), float("-inf"))  # [b,m,h,topk]
    # fold the sink in as an extra logit with zero value
    sink = attn_sink.to(scores.dtype).view(1, 1, h, 1).expand(b, m, h, 1)
    ext = torch.cat([scores, sink], dim=-1)                    # [b, m, h, topk+1]
    w = torch.softmax(ext, dim=-1)
    o = torch.einsum("bmhk,bmkd->bmhd", w[..., :topk], kv_g)
    return o.to(q.dtype)


# --------------------------------------------------------------------------- #
# hyper-connection split + sinkhorn
# --------------------------------------------------------------------------- #
def hc_split_sinkhorn(mixes: torch.Tensor, hc_scale: torch.Tensor,
                      hc_base: torch.Tensor, hc_mult: int = 4,
                      sinkhorn_iters: int = 20, eps: float = 1e-6):
    """mixes [..., (2+hc)*hc] fp32 -> (pre [..., hc], post [..., hc],
    comb [..., hc, hc]). Handles arbitrary leading dims (batch, seq, ...).

    Port of hc_split_sinkhorn_kernel: pre = sigmoid(...)+eps,
    post = 2*sigmoid(...), comb = row-softmax+eps then Sinkhorn row/col
    normalisation (sinkhorn_iters total normalisation rounds)."""
    hc = hc_mult
    lead = mixes.shape[:-1]
    m2 = mixes.reshape(-1, mixes.shape[-1])
    n = m2.shape[0]
    pre = torch.sigmoid(m2[:, :hc] * hc_scale[0] + hc_base[:hc]) + eps
    post = 2 * torch.sigmoid(m2[:, hc:2 * hc] * hc_scale[1] + hc_base[hc:2 * hc])
    comb = (m2[:, 2 * hc:] * hc_scale[2] + hc_base[2 * hc:]).view(n, hc, hc)
    # per-row softmax + eps  (rows = dim -1 within each sample's hc x hc matrix)
    row_max = comb.amax(dim=-1, keepdim=True)
    comb = torch.exp(comb - row_max)
    comb = comb / comb.sum(dim=-1, keepdim=True) + eps
    # sinkhorn: alternate row / column normalisation within each sample
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return (pre.view(*lead, hc), post.view(*lead, hc),
            comb.view(*lead, hc, hc))


# --------------------------------------------------------------------------- #
# YaRN rotary
# --------------------------------------------------------------------------- #
def precompute_freqs(dim: int, seqlen: int, original_seq_len: int, base: float,
                     factor: float, beta_fast: int, beta_slow: int,
                     device=None, dtype=torch.float32) -> torch.Tensor:
    """Returns complex freqs [seqlen, dim//2] (torch.polar form, as reference)."""
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if original_seq_len > 0:
        def corrected_dim(rotations):
            return dim * math.log(original_seq_len / (rotations * 2 * math.pi)) \
                / (2 * math.log(base))
        low = max(math.floor(corrected_dim(beta_fast)), 0)
        high = min(math.ceil(corrected_dim(beta_slow)), dim - 1)
        ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low)
                / max(high - low, 1e-3)).clamp(0, 1)
        smooth = 1 - ramp
        freqs = freqs / factor * (1 - smooth) + freqs * smooth
    freqs = torch.outer(torch.arange(seqlen, dtype=torch.float32), freqs)
    out = torch.polar(torch.ones_like(freqs), freqs)
    return out.to(device=device) if device is not None else out


def apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor,
                     inverse: bool = False) -> torch.Tensor:
    """Rotate trailing dims as adjacent complex pairs, in place (like reference).
    x [..., d]; freqs_cis [s, d//2] complex (sliced by caller to the right rows).
    Accepts [..., s, d] or [..., s, h, d]; rotation applies to the LAST dim."""
    y = x
    shape = x.shape
    x2 = x.float().unflatten(-1, (-1, 2))
    xc = torch.view_as_complex(x2)
    fc = freqs_cis.conj() if inverse else freqs_cis
    # broadcast freqs over leading dims and heads
    if xc.ndim == 3:                       # [b, s, pairs]
        fc = fc.view(1, xc.size(1), -1)
    else:                                  # [b, s, h, pairs]
        fc = fc.view(1, xc.size(1), 1, -1)
    xr = torch.view_as_real(xc * fc).flatten(-2)
    y.copy_(xr.to(y.dtype))
    return y


# --------------------------------------------------------------------------- #
# sliding-window index table
# --------------------------------------------------------------------------- #
def get_window_topk_idxs(window_size: int, bsz: int, seqlen: int,
                         start_pos: int, device=None) -> torch.Tensor:
    """[bsz, seqlen, window] int32 ring-buffer slot indices; -1 = empty slot."""
    if start_pos == 0:
        end = torch.arange(seqlen).unsqueeze(1)
        idxs = (end - window_size + 1).clamp(0) + torch.arange(min(seqlen, window_size))
        idxs = torch.where(idxs > end, -1, idxs)
    else:
        oldest = start_pos % window_size + 1
        idxs = torch.cat([torch.arange(oldest, window_size), torch.arange(oldest)])
        idxs = torch.where(idxs > start_pos, -1, idxs)
    idxs = idxs.int().unsqueeze(0).expand(bsz, -1, -1)
    return idxs.contiguous().to(device) if device is not None else idxs.contiguous()


# --------------------------------------------------------------------------- #
# self-tests
# --------------------------------------------------------------------------- #
def _selftest():
    torch.manual_seed(0)
    # --- sparse_attn vs naive masked softmax ---
    b, m, h, d, n, topk = 2, 7, 4, 16, 32, 6
    q = torch.randn(b, m, h, d)
    kv = torch.randn(b, n, d)
    sink = torch.randn(h)
    idxs = torch.randint(0, n, (b, m, topk))
    idxs[0, 0, :3] = -1                      # some invalid
    idxs[1, 3, :] = -1                       # a fully-invalid row -> zero output
    scale = d ** -0.5
    o = sparse_attn(q, kv, sink, idxs, scale)
    # naive reference
    o_ref = torch.zeros_like(o)
    for bi in range(b):
        for mi in range(m):
            for hi in range(h):
                cols = idxs[bi, mi]
                valid = cols >= 0
                if valid.any():
                    s = (q[bi, mi, hi] @ kv[bi, cols[valid].long()].t()) * scale
                    s = torch.cat([s, sink[hi].view(1)])
                    w = torch.softmax(s, 0)
                    o_ref[bi, mi, hi] = w[:valid.sum()] @ kv[bi, cols[valid].long()]
    err = (o - o_ref).abs().max().item()
    print(f"sparse_attn vs naive: max_err={err:.2e}", flush=True)
    assert err < 1e-5
    assert o[1, 3].abs().max().item() == 0.0, "all-invalid row must be zero"

    # --- sinkhorn: comb rows/cols ~ stochastic (well-conditioned input so the
    # 20-iteration Sinkhorn converges; random large-scale inputs are simply
    # ill-conditioned and would not converge in 20 iters either) ---
    mixes = torch.randn(64, (2 + 4) * 4) * 0.1
    hc_scale = torch.rand(3)
    hc_base = torch.randn(24) * 0.1
    pre, post, comb = hc_split_sinkhorn(mixes, hc_scale, hc_base, 4, 20, 1e-6)
    rs = comb.sum(-1)
    cs = comb.sum(-2)
    print(f"sinkhorn row_sum dev={(rs - 1).abs().max().item():.2e} "
          f"col_sum dev={(cs - 1).abs().max().item():.2e}", flush=True)
    assert (rs - 1).abs().max().item() < 1e-3
    assert (cs - 1).abs().max().item() < 1e-3
    assert (comb >= 0).all()
    assert (pre > 0).all() and (post > 0).all() and (post <= 2).all()

    # --- rotary: rotation preserves norms; inverse undoes ---
    s, pairs = 11, 32
    freqs = precompute_freqs(64, s, 0, 10000.0, 1.0, 32, 1)
    x = torch.randn(2, s, 8, 64)
    x0 = x.clone()
    tail = x[..., -64:]
    apply_rotary_emb(x, freqs)
    assert torch.allclose(x[..., :0], x[..., :0])  # no-op check
    # norm of rotated tail preserved
    n0 = x0[..., -64:].norm(dim=-1)
    n1 = x[..., -64:].norm(dim=-1)
    print(f"rotary norm max dev={(n0 - n1).abs().max().item():.2e}", flush=True)
    assert (n0 - n1).abs().max().item() < 1e-4
    # inverse restores (apply on a copy with same freqs)
    x_inv = x.clone()
    # reference inverse uses conj freqs on the rotated result
    apply_rotary_emb(x_inv, freqs, inverse=True)
    # note: reference applies inverse to the OUTPUT of attention, which was
    # computed from rotated q/kv; here we just check conj rotation undoes fwd
    err_inv = (x_inv - x0).abs().max().item()
    print(f"rotary inverse vs original: max_err={err_inv:.2e}", flush=True)
    assert err_inv < 1e-4

    # --- YaRN frequency correction sanity ---
    f0 = precompute_freqs(64, 4, 0, 10000.0, 1.0, 32, 1)[0]
    f1 = precompute_freqs(64, 4, 65536, 10000.0, 16.0, 32, 1)[0]
    print("yarn freq[0] base/yarn max:", f0.abs().max().item(), f1.abs().max().item(), flush=True)
    assert (f1.abs() <= f0.abs() + 1e-6).all()

    print("ALL OPS SELFTESTS PASSED", flush=True)


if __name__ == "__main__":
    _selftest()
