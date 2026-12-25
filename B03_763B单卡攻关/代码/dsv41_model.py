"""DeepSeek-V4.1 (763B MoE) forward implementation for Ascend 910B2.

Faithful adaptation of the official reference inference stack
(b03/ref/model.py, DeepSeek-V4.1-Flash-1214):
  * TileLang kernels -> self-tested torch ports (dsv41_ops.py)
  * FP8/FP4 checkpoint weights dequantised offline (convert_dsv41.py)
  * single-NPU execution, prefill + decode with the reference's three KV
    structures (sliding-window ring, compressed-KV cache, index-key cache)
  * MTP/DSpark drafting and the vision tower are disabled (text-only base gen)

Weight modes:
  "bf16"  : weights dict {name: cpu tensor} loaded as resident bf16/fp32
            (verification mode; differential-tested vs the patched reference)
  "stream": large projections streamed from host-int8 via
            npu_weight_quant_batchmatmul (runtime mode; see StreamingLinear)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

try:
    from dsv41_ops import (apply_rotary_emb, get_window_topk_idxs,
                           hc_split_sinkhorn, precompute_freqs, sparse_attn)
except ImportError:
    from .dsv41_ops import (apply_rotary_emb, get_window_topk_idxs,
                            hc_split_sinkhorn, precompute_freqs, sparse_attn)


# --------------------------------------------------------------------------- #
# config
# --------------------------------------------------------------------------- #
@dataclass
class DSV41Args:
    vocab_size: int = 129280
    dim: int = 5120
    moe_inter_dim: int = 2304
    n_layers: int = 40
    n_heads: int = 64
    n_routed_experts: int = 384
    n_shared_experts: int = 1
    n_activated_experts: int = 6
    score_func: str = "sqrtsoftplus"
    gate_temp: float = 1.0
    norm_topk_prob: bool = True
    route_scale: float = 1.5
    swiglu_limit: float = 10.0
    q_lora_rank: int = 1280
    head_dim: int = 512
    rope_head_dim: int = 64
    norm_eps: float = 1e-20
    o_groups: int = 8
    o_lora_rank: int = 1024
    window_size: int = 128
    compress_ratios: Tuple[int, ...] = tuple([0, 0] + [2] * 18 + [1] * 17 + [0, 0, 0])
    kv_source_layers: Tuple[int, ...] = (2, 8, 14, 20)
    index_source_layers: Tuple[int, ...] = (2, 8, 14, 20, 24, 28, 32, 36)
    compress_rope_theta: float = 160000.0
    original_seq_len: int = 65536
    rope_theta: float = 10000.0
    rope_factor: float = 16
    beta_fast: int = 32
    beta_slow: int = 1
    index_n_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 512
    candidate_source_layer: int = 20
    candidate_topk_blocks: int = 2048
    candidate_block_size: int = 8
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    engram_layer_ids: Tuple[int, ...] = (1, 14)
    engram_num_embeddings: Tuple[int, ...] = (384006168, 384016682)
    engram_max_ngram_size: int = 4
    engram_vocab_size: int = 16000000
    engram_n_heads: int = 8
    engram_head_dim: int = 256
    engram_pad_id: int = 2
    engram_compressed_vocab_size: int = 99092
    max_batch_size: int = 1
    max_seq_len: int = 4096
    mode: str = "bf16"
    emu_act_quant: bool = False
    dtype: torch.dtype = torch.bfloat16

    @classmethod
    def from_checkpoint_config(cls, cfg: dict, **over) -> "DSV41Args":
        tc = cfg.get("text_config", cfg)
        fields = set(cls.__dataclass_fields__)
        kwargs = {}
        for k, v in tc.items():
            if k in fields:
                if isinstance(v, list):
                    v = tuple(v)
                kwargs[k] = v
        kwargs.update(over)
        return cls(**kwargs)

    def get_moe_config(self, layer_id: int):
        return self.n_routed_experts, self.n_activated_experts


class SharedAttnRuntime:
    """Reference SharedAttentionRuntime: compress_kv / index_k / topk_idxs /
    candidates handed down the stack (sources write before consumers read)."""

    def __init__(self):
        self.compress_kv: Optional[torch.Tensor] = None
        self.index_k: Optional[torch.Tensor] = None
        self.topk_idxs: Optional[torch.Tensor] = None
        self.candidates: Optional[torch.Tensor] = None


# --------------------------------------------------------------------------- #
# activation-quant emulation (verification only; matches ref stub semantics)
# --------------------------------------------------------------------------- #
def emu_act_quant(x: torch.Tensor, args: DSV41Args, kind: str = "fp8",
                  enabled: bool = False) -> torch.Tensor:
    if not (args.emu_act_quant and enabled):
        return x
    bs = 32
    shp = x.shape
    xf = x.float().reshape(-1, bs)
    amax = xf.abs().amax(dim=1).clamp(min=1e-12)
    vmax = 448.0 if kind == "fp8" else 6.0
    s = torch.pow(2.0, torch.ceil(torch.log2(amax / vmax)))
    s_exp = s.repeat_interleave(bs, dim=-1)
    q = (xf / s_exp).clamp(-vmax, vmax)
    if kind == "fp8":
        deq = q.to(torch.float8_e4m3fn).float() * s_exp
    else:
        from dsv41_quant import FP4_TABLE
        tab = FP4_TABLE.to(q.device)
        idx = (tab.unsqueeze(0) - q.unsqueeze(-1)).abs().argmin(-1)
        deq = tab[idx].float() * s_exp
    return deq.to(x.dtype).reshape(shp)


# --------------------------------------------------------------------------- #
# linear modules
# --------------------------------------------------------------------------- #
class ResidentLinear(torch.nn.Module):
    def __init__(self, weight: torch.Tensor):
        super().__init__()
        self.weight = weight  # [out, in] bf16/fp32

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight)


class StreamingLinear(torch.nn.Module):
    """Host-int8 weight [in, out] + bf16 scale [in//g, out]; copies into a
    SHARED device buffer per call and runs npu_weight_quant_batchmatmul.

    All StreamingLinear instances share one max-sized device buffer (stream
    ordering makes reuse safe: each copy immediately precedes its matmul on
    the same stream). This keeps the device weight footprint at ~1 tensor
    instead of one buffer per linear (which would be hundreds of GB)."""

    def __init__(self, w_host: torch.Tensor, scale_dev: torch.Tensor,
                 group: int = 128, device: str = "npu:0",
                 shared_buf: Optional[torch.Tensor] = None):
        super().__init__()
        self.w_host = w_host
        self.scale_dev = scale_dev
        self.group = group
        self.device = device
        self._shared = shared_buf
        self._buf: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        import torch_npu
        if self._shared is not None:
            buf = self._shared[: self.w_host.numel()].view(self.w_host.shape)
        else:
            if self._buf is None:
                self._buf = torch.empty(self.w_host.shape, dtype=torch.int8,
                                        device=self.device)
            buf = self._buf
        buf.copy_(self.w_host, non_blocking=True)
        orig = x.shape
        x2 = x.reshape(-1, orig[-1])
        y = torch_npu.npu_weight_quant_batchmatmul(
            x2, buf, self.scale_dev, antiquant_group_size=self.group)
        return y.view(*orig[:-1], -1)


class RMSNorm(torch.nn.Module):
    def __init__(self, dim: int, weight: Optional[torch.Tensor] = None,
                 eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        if weight is None:
            self.register_parameter("weight", torch.nn.Parameter(torch.ones(dim)))
        else:
            self.weight = weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        try:
            import torch_npu
            if x.is_npu:
                y, _ = torch_npu.npu_rms_norm(x.float(),
                                              self.weight.float(), self.eps)
                return y.to(dtype)
        except Exception:
            pass
        xf = x.float()
        var = xf.square().mean(-1, keepdim=True)
        return (self.weight.float() * xf * torch.rsqrt(var + self.eps)).to(dtype)


# --------------------------------------------------------------------------- #
# attention pieces
# --------------------------------------------------------------------------- #
class Compressor(torch.nn.Module):
    def __init__(self, args: DSV41Args, layer_id: int, lin):
        super().__init__()
        self.compress_ratio = args.compress_ratios[layer_id]
        self.head_dim = args.head_dim
        self.norm = RMSNorm(self.head_dim, eps=args.norm_eps,
                            weight=lin.norm_weight(
                                f"layers.{layer_id}.attn.compressor.norm.weight"))
        self.wkv = lin(f"layers.{layer_id}.attn.compressor.wkv")
        self.wgate = (lin(f"layers.{layer_id}.attn.compressor.wgate")
                      if self.compress_ratio > 1 else None)
        if self.compress_ratio > 1:
            self.register_buffer("kv_state", torch.zeros(
                args.max_batch_size, self.compress_ratio, self.head_dim))
            self.register_buffer("score_state", torch.full(
                (args.max_batch_size, self.compress_ratio, self.head_dim),
                -torch.inf))

    def forward(self, x: torch.Tensor, start_pos: int):
        bsz, seqlen, _ = x.size()
        ratio, dtype = self.compress_ratio, x.dtype
        if ratio == 1:
            return self.norm(self.wkv(x))
        x = x.float()
        kv, score = self.wkv(x), self.wgate(x)
        if start_pos == 0:
            should_compress = seqlen >= ratio
            remainder = seqlen % ratio
            cutoff = seqlen - remainder
            if remainder:
                kv, self.kv_state[:bsz, :remainder] = kv.split([cutoff, remainder], dim=1)
                score, self.score_state[:bsz, :remainder] = score.split(
                    [cutoff, remainder], dim=1)
            kv = kv.unflatten(1, (-1, ratio))
            score = score.unflatten(1, (-1, ratio))
            kv = (kv * score.softmax(dim=2)).sum(dim=2)
        else:
            should_compress = (start_pos + 1) % ratio == 0
            slot = start_pos % ratio
            self.kv_state[:bsz, slot] = kv.squeeze(1)
            self.score_state[:bsz, slot] = score.squeeze(1)
            if should_compress:
                kv = (self.kv_state[:bsz] * self.score_state[:bsz].softmax(dim=1)
                      ).sum(dim=1, keepdim=True)
        if not should_compress:
            return None
        return self.norm(kv.to(dtype))


def _select_candidate_blocks(logits, compress_lens, topk_blocks, block_size):
    width = logits.size(-1)
    scores = F.pad(logits, (0, -width % block_size), value=-torch.inf)
    scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)
    num_blocks = scores.size(-1)
    last = (compress_lens - 1) // block_size
    scores = scores.masked_fill(
        torch.arange(num_blocks, device=logits.device) == last, torch.inf)
    top = scores.topk(min(topk_blocks, num_blocks), dim=-1)
    keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(
        -1, top.indices, top.values > -torch.inf)
    return keep.repeat_interleave(block_size, dim=-1)[..., :width]


class Indexer(torch.nn.Module):
    def __init__(self, args: DSV41Args, layer_id: int, lin, shared: SharedAttnRuntime):
        super().__init__()
        self.args = args
        self.owns_k = layer_id in args.kv_source_layers
        self.compress_ratio = args.compress_ratios[layer_id]
        self.is_candidate_source = layer_id == args.candidate_source_layer
        self.uses_candidates = 0 <= args.candidate_source_layer < layer_id
        self.candidate_topk_blocks = args.candidate_topk_blocks
        self.candidate_block_size = args.candidate_block_size
        self.dim = args.dim
        self.n_heads = args.index_n_heads
        self.index_head_dim = args.index_head_dim
        self.rope_head_dim = args.rope_head_dim
        self.index_topk = args.index_topk
        self.q_lora_rank = args.q_lora_rank
        self.softmax_scale = self.index_head_dim ** -0.5
        self.wq_b = lin(f"layers.{layer_id}.attn.indexer.wq_b")
        self.weights_proj = lin(f"layers.{layer_id}.attn.indexer.weights_proj")
        # registered buffer so module.to(device) moves it when Attention
        # assigns the real tables later
        self.register_buffer("freqs_cis", None, persistent=False)
        if self.owns_k:
            self.wk = lin(f"layers.{layer_id}.attn.indexer.wk")
            self.k_norm = RMSNorm(self.index_head_dim, eps=args.norm_eps,
                                  weight=lin.norm_weight(
                                      f"layers.{layer_id}.attn.indexer.k_norm.weight"))
            self.register_buffer("k_cache", torch.zeros(
                args.max_batch_size, args.max_seq_len // self.compress_ratio,
                self.index_head_dim))
        self.shared = shared

    def forward(self, x, qr, latent, start_pos, offset):
        assert self.freqs_cis is not None
        bsz, seqlen, _ = x.size()
        ratio, rd, end_pos = self.compress_ratio, self.rope_head_dim, start_pos + seqlen
        if self.owns_k and latent is not None:
            freqs = (self.freqs_cis[: seqlen - seqlen % ratio: ratio]
                     if start_pos == 0
                     else self.freqs_cis[start_pos + 1 - ratio].unsqueeze(0))
            k = self.k_norm(self.wk(latent))
            apply_rotary_emb(k[..., -rd:], freqs)
            k = emu_act_quant(k, self.args, "fp4", enabled=True)
            self.k_cache[:bsz, start_pos // ratio:
                         start_pos // ratio + k.size(1)] = k
        if self.owns_k:
            self.shared.index_k = self.k_cache
        q = self.wq_b(qr).unflatten(-1, (self.n_heads, self.index_head_dim))
        apply_rotary_emb(q[..., -rd:], self.freqs_cis[start_pos:end_pos])
        q = emu_act_quant(q, self.args, "fp4", enabled=True)
        index_k = self.shared.index_k[:bsz, : end_pos // ratio]
        weights = self.weights_proj(x) * (self.softmax_scale * self.n_heads ** -0.5)
        index_score = torch.einsum("bshd,btd->bsht", q, index_k)
        index_score = (index_score.relu_() * weights.unsqueeze(-1)).sum(dim=2)
        if start_pos == 0:
            compress_lens = (torch.arange(1, seqlen + 1, device=x.device)
                             // ratio).unsqueeze(-1)
            index_score = index_score.masked_fill(
                torch.arange(seqlen // ratio, device=x.device) >= compress_lens,
                -torch.inf)
        else:
            compress_lens = end_pos // ratio
        if self.is_candidate_source:
            self.shared.candidates = _select_candidate_blocks(
                index_score, compress_lens, self.candidate_topk_blocks,
                self.candidate_block_size)
        elif self.uses_candidates:
            index_score = index_score.masked_fill(~self.shared.candidates, -torch.inf)
        topk = min(self.index_topk, end_pos // ratio)
        idxs = index_score.topk(topk, dim=-1, sorted=False).indices.sort(dim=-1).values
        return torch.where(idxs < compress_lens, idxs + offset, -1).int()


class Attention(torch.nn.Module):
    def __init__(self, args: DSV41Args, layer_id: int, lin, shared: SharedAttnRuntime):
        super().__init__()
        self.args = args
        self.layer_id = layer_id
        self.dim = args.dim
        self.n_heads = args.n_heads
        self.q_lora_rank = args.q_lora_rank
        self.o_lora_rank = args.o_lora_rank
        self.head_dim = args.head_dim
        self.rope_head_dim = args.rope_head_dim
        self.n_groups = args.o_groups
        self.window_size = args.window_size
        self.compress_ratio = args.compress_ratios[layer_id]
        self.eps = args.norm_eps
        self.shared = shared

        self.attn_sink = lin.norm_weight(f"layers.{layer_id}.attn.attn_sink",
                                         dtype=torch.float32)
        p = f"layers.{layer_id}.attn."
        self.wq_a = lin(p + "wq_a")
        self.q_norm = RMSNorm(self.q_lora_rank, eps=self.eps,
                              weight=lin.norm_weight(p + "q_norm.weight"))
        self.wq_b = lin(p + "wq_b")
        self.wkv = lin(p + "wkv")
        self.kv_norm = RMSNorm(self.head_dim, eps=self.eps,
                               weight=lin.norm_weight(p + "kv_norm.weight"))
        self.wo_a = lin(p + "wo_a")   # block-diagonal einsum weight [G*R, H/G]
        self.wo_b = lin(p + "wo_b")
        self.softmax_scale = self.head_dim ** -0.5

        is_backbone = layer_id < args.n_layers
        self.is_kv_source = is_backbone and layer_id in args.kv_source_layers
        self.is_index_source = is_backbone and layer_id in args.index_source_layers
        self.compressor = Compressor(args, layer_id, lin) if self.is_kv_source else None
        self.indexer = (Indexer(args, layer_id, lin, shared)
                        if self.is_index_source else None)

        self.register_buffer("window_kv_cache", torch.zeros(
            args.max_batch_size, self.window_size, self.head_dim))
        if self.is_kv_source:
            self.register_buffer("compress_kv_cache", torch.zeros(
                args.max_batch_size,
                args.max_seq_len // max(self.compress_ratio, 1), self.head_dim))
        if self.compress_ratio:
            original_seq_len, rope_theta = args.original_seq_len, args.compress_rope_theta
        else:
            original_seq_len, rope_theta = 0, args.rope_theta
        freqs = precompute_freqs(self.rope_head_dim, args.max_seq_len,
                                 original_seq_len, rope_theta, args.rope_factor,
                                 args.beta_fast, args.beta_slow)
        self.register_buffer("freqs_cis", freqs, persistent=False)
        if self.indexer is not None:
            self.indexer.freqs_cis = freqs

    def _window_kv(self, x, freqs_cis, start_pos):
        bsz, seqlen, _ = x.size()
        win = self.window_size
        kv = self.kv_norm(self.wkv(x))
        apply_rotary_emb(kv[..., -self.rope_head_dim:], freqs_cis)
        kv = emu_act_quant(kv, self.args, "fp8", enabled=True)
        if start_pos == 0:
            if seqlen <= win:
                self.window_kv_cache[:bsz, :seqlen] = kv
            else:
                cutoff = seqlen % win
                (self.window_kv_cache[:bsz, cutoff:win],
                 self.window_kv_cache[:bsz, :cutoff]) = kv[:, -win:].split(
                     [win - cutoff, cutoff], dim=1)
            window_kv = kv
        else:
            self.window_kv_cache[:bsz, start_pos % win] = kv.squeeze(1)
            window_kv = self.window_kv_cache[:bsz]
        return window_kv, get_window_topk_idxs(win, bsz, seqlen, start_pos,
                                               device=x.device)

    def _compress_topk_idxs(self, x, qr, latent, start_pos, offset, compress_len):
        if not self.is_index_source:
            return self.shared.topk_idxs
        bsz, seqlen, _ = x.size()
        if compress_len == 0:
            idxs = torch.empty(bsz, seqlen, 0, dtype=torch.int32, device=x.device)
        else:
            assert self.indexer is not None
            if self.indexer.freqs_cis is None:
                self.indexer.freqs_cis = self.freqs_cis
            idxs = self.indexer(x, qr, latent, start_pos, offset)
        self.shared.topk_idxs = idxs
        return idxs

    def _compress_kv(self, x, qr, start_pos, offset):
        bsz, seqlen, _ = x.size()
        ratio = self.compress_ratio
        compress_len = (start_pos + seqlen) // ratio
        latent = None
        if self.is_kv_source:
            latent = self.compressor(x, start_pos)
            self.shared.compress_kv = self.compress_kv_cache
        idxs = self._compress_topk_idxs(x, qr, latent, start_pos, offset, compress_len)
        if latent is not None:
            freqs = (self.freqs_cis[: seqlen - seqlen % ratio: ratio]
                     if start_pos == 0
                     else self.freqs_cis[start_pos + 1 - ratio].unsqueeze(0))
            apply_rotary_emb(latent[..., -self.rope_head_dim:], freqs)
            latent = emu_act_quant(latent, self.args, "fp4", enabled=True)
            self.compress_kv_cache[:bsz, start_pos // ratio:
                                   start_pos // ratio + latent.size(1)] = latent
        return self.shared.compress_kv[:bsz, :compress_len], idxs

    def forward(self, x: torch.Tensor, start_pos: int):
        bsz, seqlen, _ = x.size()
        freqs_cis = self.freqs_cis[start_pos: start_pos + seqlen]
        rd = self.rope_head_dim
        qr = self.q_norm(self.wq_a(x))
        q = self.wq_b(qr).unflatten(-1, (self.n_heads, self.head_dim))
        apply_rotary_emb(q[..., -rd:], freqs_cis)

        kv, topk_idxs = self._window_kv(x, freqs_cis, start_pos)
        if self.compress_ratio:
            compress_kv, compress_idxs = self._compress_kv(
                x, qr, start_pos, kv.size(1))
            kv = torch.cat([kv, compress_kv], dim=1)
            topk_idxs = torch.cat([topk_idxs, compress_idxs], dim=-1)

        o = sparse_attn(q, kv, self.attn_sink, topk_idxs, self.softmax_scale)
        apply_rotary_emb(o[..., -rd:], freqs_cis, True)

        o = o.view(bsz, seqlen, self.n_groups, -1)
        o = emu_act_quant(o, self.args, "fp8", enabled=True)
        wo_a_w = self.wo_a.weight if isinstance(self.wo_a, ResidentLinear) else None
        if wo_a_w is None:
            wo_a_w = self.wo_a._buf.view(self.n_groups, self.o_lora_rank, -1)
        o = torch.einsum("bsgd,grd->bsgr", o,
                         wo_a_w.view(self.n_groups, self.o_lora_rank, -1))
        return self.wo_b(o.flatten(2))


# --------------------------------------------------------------------------- #
# MoE
# --------------------------------------------------------------------------- #
class Gate(torch.nn.Module):
    def __init__(self, args: DSV41Args, layer_id: int, lin):
        super().__init__()
        n_routed, n_activated = args.get_moe_config(layer_id)
        self.dim = args.dim
        self.topk = n_activated
        self.score_func = args.score_func
        self.gate_temp = args.gate_temp
        self.norm_topk_prob = args.norm_topk_prob
        self.route_scale = args.route_scale
        self.weight = lin.norm_weight(f"layers.{layer_id}.ffn.gate.weight",
                                      dtype=torch.float32)
        self.bias = lin.norm_weight(f"layers.{layer_id}.ffn.gate.bias",
                                    dtype=torch.float32)

    def forward(self, x: torch.Tensor):
        scores = F.linear(x.float(), self.weight.float()) / self.gate_temp
        if self.score_func == "softmax":
            scores = scores.softmax(dim=-1)
        elif self.score_func == "sigmoid":
            scores = scores.sigmoid()
        else:
            scores = F.softplus(scores).sqrt()
        indices = (scores + self.bias).topk(self.topk, dim=-1)[1]
        weights = scores.gather(1, indices)
        if self.norm_topk_prob and self.topk > 1:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        weights = weights * self.route_scale
        return weights, indices


class Expert(torch.nn.Module):
    def __init__(self, args: DSV41Args, lin, prefix: str):
        super().__init__()
        self.w1 = lin(prefix + ".w1")
        self.w2 = lin(prefix + ".w2")
        self.w3 = lin(prefix + ".w3")
        self.swiglu_limit = args.swiglu_limit

    def forward(self, x: torch.Tensor, weights: Optional[torch.Tensor] = None):
        dtype = x.dtype
        gate = self.w1(x).float()
        up = self.w3(x).float()
        if self.swiglu_limit > 0:
            up = torch.clamp(up, min=-self.swiglu_limit, max=self.swiglu_limit)
            gate = torch.clamp(gate, max=self.swiglu_limit)
        x = F.silu(gate) * up
        if weights is not None:
            x = weights * x
        return self.w2(x.to(dtype))


class MoE(torch.nn.Module):
    def __init__(self, args: DSV41Args, layer_id: int, lin):
        super().__init__()
        n_routed, n_activated = args.get_moe_config(layer_id)
        self.layer_id = layer_id
        self.dim = args.dim
        self.n_routed = n_routed
        self.n_activated = n_activated
        self.gate = Gate(args, layer_id, lin)
        self.experts = torch.nn.ModuleList([
            Expert(args, lin, f"layers.{layer_id}.ffn.experts.{i}")
            for i in range(n_routed)])
        self.shared_experts = Expert(
            args, lin, f"layers.{layer_id}.ffn.shared_experts")

    def forward(self, x: torch.Tensor):
        shape = x.size()
        x = x.view(-1, self.dim)
        weights, indices = self.gate(x)
        y = torch.zeros_like(x, dtype=torch.float32)
        counts = torch.bincount(indices.flatten(), minlength=self.n_routed)
        for i in range(self.n_routed):
            if counts[i] == 0:
                continue
            idx, top = torch.where(indices == i)
            y[idx] += self.experts[i](x[idx], weights[idx, top, None])
        y += self.shared_experts(x)
        return y.type_as(x).view(shape)


# --------------------------------------------------------------------------- #
# Engram (n-gram hash memory)
# --------------------------------------------------------------------------- #
class EngramEmbedding(torch.nn.Module):
    """fp8 table on host; gather + dequantise rows on lookup (sparse access)."""

    def __init__(self, table: torch.Tensor, scale: torch.Tensor,
                 block: int = 32, device: str = "cpu"):
        super().__init__()
        # the table stays on HOST (up to ~98GB/layer); only the gathered rows
        # (a few KB per token) move to the compute device
        self.table = table                # [rows, dim] fp8-as-uint8 or float8
        self.scale = scale                # [rows, dim//block] e8m0 bytes
        self.compute_device = device
        self.block = block

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        indices = indices.clamp(0, self.table.shape[0] - 1).to("cpu")
        vals = self.table[indices]
        scales = self.scale[indices]
        if vals.dtype == torch.uint8:
            vals = vals.view(torch.float8_e4m3fn)
        if scales.dtype in (torch.int8, torch.uint8):
            s = torch.pow(2.0, scales.view(torch.uint8).float() - 127.0)
        else:
            s = scales.float()
        out = (vals.float().unflatten(-1, (-1, self.block))
               * s.unsqueeze(-1)).flatten(-2)
        return out.to(torch.bfloat16).to(self.compute_device)


class Engram(torch.nn.Module):
    def __init__(self, args: DSV41Args, layer_id: int, layer_hash_index: int,
                 lin, table: torch.Tensor, table_scale: torch.Tensor):
        super().__init__()
        self.layer_id = layer_id
        self.layer_hash_index = layer_hash_index
        self.dim = args.dim
        self.hc_mult = args.hc_mult
        self.clamp_value = 1e-6
        n_heads = args.engram_n_heads
        head_dim = args.engram_head_dim
        self.embed = EngramEmbedding(table, table_scale, device=lin.device)
        n_hash_cols = (args.engram_max_ngram_size - 1) * n_heads
        self.wkv = lin(f"layers.{layer_id}.engram.wkv")
        self.eps = args.norm_eps
        self.q_weight = lin.norm_weight(f"layers.{layer_id}.engram.q_weight",
                                        dtype=torch.float32)
        self.k_weight = lin.norm_weight(f"layers.{layer_id}.engram.k_weight",
                                        dtype=torch.float32)

    def forward(self, x: torch.Tensor, hash_ids: torch.Tensor):
        """x [B,L,hc,dim]; hash_ids [B,L,n_hash_cols]"""
        kv = self.wkv(self.embed(hash_ids).flatten(-2))
        key, value = kv.split([self.hc_mult * self.dim, self.dim], dim=-1)
        key = key.float().unflatten(-1, (self.hc_mult, self.dim))
        weight = self.q_weight.float() * self.k_weight.float()
        h, eps = x.float(), self.eps
        rstd = (torch.rsqrt(h.square().mean(-1) + eps)
                * torch.rsqrt(key.square().mean(-1) + eps))
        dot = (h * weight * key).sum(-1) * rstd * self.dim ** -0.5
        gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(self.clamp_value).sqrt(),
                                            dot))
        return (h + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(x.dtype)


# --------------------------------------------------------------------------- #
# Block (hyper-connections)
# --------------------------------------------------------------------------- #
class Block(torch.nn.Module):
    def __init__(self, args: DSV41Args, layer_id: int, lin,
                 shared: SharedAttnRuntime,
                 engram: Optional[Engram] = None):
        super().__init__()
        self.layer_id = layer_id
        self.norm_eps = args.norm_eps
        self.attn = Attention(args, layer_id, lin, shared)
        self.ffn = MoE(args, layer_id, lin)
        self.engram = engram
        self.attn_norm = RMSNorm(args.dim, eps=self.norm_eps,
                                 weight=lin.norm_weight(f"layers.{layer_id}.attn_norm.weight"))
        self.ffn_norm = RMSNorm(args.dim, eps=self.norm_eps,
                                weight=lin.norm_weight(f"layers.{layer_id}.ffn_norm.weight"))
        self.hc_mult = args.hc_mult
        self.hc_sinkhorn_iters = args.hc_sinkhorn_iters
        self.hc_eps = args.hc_eps
        mix_hc = (2 + args.hc_mult) * args.hc_mult
        hc_dim = args.hc_mult * args.dim
        self.hc_attn_fn = lin.norm_weight(f"layers.{layer_id}.hc_attn_fn",
                                          shape=(mix_hc, hc_dim), dtype=torch.float32)
        self.hc_ffn_fn = lin.norm_weight(f"layers.{layer_id}.hc_ffn_fn",
                                         shape=(mix_hc, hc_dim), dtype=torch.float32)
        self.hc_attn_base = lin.norm_weight(f"layers.{layer_id}.hc_attn_base",
                                            shape=(mix_hc,), dtype=torch.float32)
        self.hc_ffn_base = lin.norm_weight(f"layers.{layer_id}.hc_ffn_base",
                                           shape=(mix_hc,), dtype=torch.float32)
        self.hc_attn_scale = lin.norm_weight(f"layers.{layer_id}.hc_attn_scale",
                                             shape=(3,), dtype=torch.float32)
        self.hc_ffn_scale = lin.norm_weight(f"layers.{layer_id}.hc_ffn_scale",
                                            shape=(3,), dtype=torch.float32)

    def hc_mixes(self, x, hc_fn, hc_scale, hc_base):
        x = x.flatten(2).float()
        rsqrt = torch.rsqrt(x.square().mean(-1, keepdim=True) + self.norm_eps)
        mixes = F.linear(x, hc_fn) * rsqrt
        return hc_split_sinkhorn(mixes, hc_scale, hc_base, self.hc_mult,
                                 self.hc_sinkhorn_iters, self.hc_eps)

    def hc_pre(self, x, pre_mix):
        y = torch.sum(pre_mix.unsqueeze(-1) * x.float(), dim=2)
        return y.to(x.dtype)

    def hc_post(self, x, residual, post, comb):
        y = (post.unsqueeze(-1) * x.unsqueeze(-2)
             + torch.sum(comb.unsqueeze(-1) * residual.unsqueeze(-2), dim=2))
        return y.type_as(x)

    def forward(self, x, start_pos, pre_mix):
        residual = x
        attn_pre, attn_post, attn_comb = self.hc_mixes(
            x, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base)
        x = self.hc_pre(x, pre_mix)
        x = self.attn_norm(x)
        x = self.attn(x, start_pos)
        x = self.hc_post(x, residual, attn_post, attn_comb)

        residual = x
        ffn_pre, ffn_post, ffn_comb = self.hc_mixes(
            x, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base)
        x = self.hc_pre(x, attn_pre)
        x = self.ffn_norm(x)
        x = self.ffn(x)
        x = self.hc_post(x, residual, ffn_post, ffn_comb)
        return x, ffn_pre


# --------------------------------------------------------------------------- #
# weight loading helper
# --------------------------------------------------------------------------- #
class WeightLoader:
    """Builds linear modules from a weights dict (bf16 mode) or a host-int8
    store (stream mode). `norm_weight` fetches plain tensors."""

    def __init__(self, args: DSV41Args, weights: Dict[str, torch.Tensor],
                 device: str = "cpu", int8_store: Optional[Dict] = None,
                 shared_buf: Optional[torch.Tensor] = None):
        self.args = args
        self.weights = weights
        self.device = device
        self.int8_store = int8_store or {}
        self.shared_buf = shared_buf

    def _to_device(self, t: torch.Tensor) -> torch.Tensor:
        return t.to(self.device)

    def norm_weight(self, name: str, shape=None, dtype=None) -> torch.Tensor:
        t = self.weights[name]
        if dtype is not None:
            t = t.to(dtype)
        t = self._to_device(t)
        if isinstance(t, torch.nn.Parameter):
            t = t.detach()
        return t.requires_grad_(False)

    def __call__(self, name: str):
        """Return a linear module for checkpoint linear `name` (base name,
        without .weight). Streamed weights come from int8_store[name]."""
        if name in self.int8_store:
            entry = self.int8_store[name]
            wq, scale = entry[0], entry[1]
            group = entry[2] if len(entry) > 2 else 128
            return StreamingLinear(wq, scale.to(self.device), group=group,
                                   device=self.device, shared_buf=self.shared_buf)
        w = self.weights[name + ".weight"]
        if w.dtype in (torch.int8, torch.uint8) and w.dim() == 2:
            raise ValueError(f"{name}.weight is packed/quantised but not in int8_store")
        return ResidentLinear(self._to_device(w))


# --------------------------------------------------------------------------- #
# transformer
# --------------------------------------------------------------------------- #
class DSV41Model(torch.nn.Module):
    def __init__(self, args: DSV41Args, weights: Dict[str, torch.Tensor],
                 device: str = "cpu", int8_store: Optional[Dict] = None,
                 engram_tables: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None):
        super().__init__()
        self.args = args
        self.device = device
        # single shared device buffer for streamed int8 weights (max tensor size)
        shared_buf = None
        if int8_store:
            max_numel = max(e[0].numel() for e in int8_store.values())
            shared_buf = torch.empty(max_numel, dtype=torch.int8, device=device)
        lin = WeightLoader(args, weights, device, int8_store, shared_buf)
        self.shared = SharedAttnRuntime()

        self.embed = lin.norm_weight("embed.weight")          # [vocab, dim]
        self.head = lin.norm_weight("head.weight")            # [vocab, dim]
        self.norm = RMSNorm(args.dim, eps=args.norm_eps,
                            weight=lin.norm_weight("norm.weight"))

        self.layers = torch.nn.ModuleList()
        for layer_id in range(args.n_layers):
            engram = None
            if (layer_id in args.engram_layer_ids and engram_tables is not None
                    and args.engram_layer_ids):
                hidx = args.engram_layer_ids.index(layer_id)
                table, tscale = engram_tables[hidx]
                engram = Engram(args, layer_id, hidx, lin, table, tscale)
            self.layers.append(Block(args, layer_id, lin, self.shared, engram))
        self.hc_mult = args.hc_mult
        self.to(device)

    # -- KV cache management --------------------------------------------- #
    def reset_cache(self):
        for layer in self.layers:
            layer.attn.window_kv_cache.zero_()
            if layer.attn.is_kv_source:
                layer.attn.compress_kv_cache.zero_()
            if layer.attn.indexer is not None and layer.attn.indexer.owns_k:
                layer.attn.indexer.k_cache.zero_()
            if layer.attn.compressor is not None and layer.attn.compressor.compress_ratio > 1:
                layer.attn.compressor.kv_state.zero_()
                layer.attn.compressor.score_state.fill_(-torch.inf)
        self.shared.compress_kv = None
        self.shared.index_k = None
        self.shared.topk_idxs = None
        self.shared.candidates = None

    @torch.inference_mode()
    def forward(self, input_ids: torch.Tensor, start_pos: int = 0,
                engram_hashes: Optional[torch.Tensor] = None):
        """input_ids [b, s]; returns logits [b, vocab] for the last position."""
        args = self.args
        h = F.embedding(input_ids, self.embed)
        h = h.unsqueeze(2).repeat(1, 1, self.hc_mult, 1)   # [b, s, hc, dim]
        pre_mix = h.new_zeros(h.shape[0], h.shape[1], self.hc_mult)
        pre_mix[:, :, 0] = 1.0
        for i, layer in enumerate(self.layers):
            if layer.engram is not None and engram_hashes is not None:
                h = layer.engram(h, engram_hashes[:, :, layer.engram.layer_hash_index, :])
            h, pre_mix = layer(h, start_pos, pre_mix)
        h = layer.hc_pre(h, pre_mix)
        h = self.norm(h)
        logits = F.linear(h[:, -1].float(), self.head.float())
        return logits

    @torch.inference_mode()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int,
                 eos_token_ids=(1,), temperature: float = 0.0,
                 engram_hasher=None):
        """Greedy (temperature=0) or sampled generation. input_ids [1, s]."""
        ids = input_ids.clone()
        self.reset_cache()
        hashes = None
        if engram_hasher is not None and self.args.engram_layer_ids:
            hashes = engram_hasher(ids, 0)
        logits = self.forward(ids, 0, engram_hashes=hashes)
        generated = []
        for step in range(max_new_tokens):
            if temperature == 0:
                nxt = logits.argmax(dim=-1)
            else:
                probs = torch.softmax(logits.float() / temperature, dim=-1)
                nxt = probs.div_(torch.empty_like(probs).exponential_(1)).argmax(-1)
            tok = nxt.unsqueeze(1)
            generated.append(tok)
            if int(tok[0]) in eos_token_ids:
                break
            if engram_hasher is not None and hashes is not None:
                hashes = engram_hasher(tok, ids.shape[1] + step)
            logits = self.forward(tok, ids.shape[1] + step, engram_hashes=hashes)
        return torch.cat(generated, dim=1)
