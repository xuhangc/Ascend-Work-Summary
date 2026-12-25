"""Minimal Qwen3-8B inference stack for Ascend 910B2 (torch_npu 2.4 / CANN 8.0.RC3).

Features used by the B14-B18 experiments:
  * BF16 weights (optionally W8A8 via npu_quant_matmul for B14)
  * FlashAttention through npu_fusion_attention / npu_incre_flash_attention
  * fused QKV projection, fused SwiGLU, fused rotary
  * optional Add+RMSNorm fusion after attention (B18)
  * KV cache (prefill + decode)
  * Tensor parallelism (TP=2) with HCCL all-reduce
  * Context parallelism (CP=2) with per-layer K/V all-gather
  * phase-level event profiling and memory accounting
"""
from __future__ import annotations

import json
import math
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
import torch_npu


# --------------------------------------------------------------------------- #
# config / RoPE
# --------------------------------------------------------------------------- #
@dataclass
class Qwen3Config:
    hidden_size: int = 4096
    intermediate_size: int = 12288
    num_hidden_layers: int = 36
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    vocab_size: int = 151936
    max_position_embeddings: int = 40960
    tie_word_embeddings: bool = False

    @classmethod
    def from_dir(cls, model_dir: str) -> "Qwen3Config":
        with open(os.path.join(model_dir, "config.json")) as f:
            c = json.load(f)
        return cls(
            hidden_size=c["hidden_size"],
            intermediate_size=c["intermediate_size"],
            num_hidden_layers=c["num_hidden_layers"],
            num_attention_heads=c["num_attention_heads"],
            num_key_value_heads=c["num_key_value_heads"],
            head_dim=c["head_dim"],
            rms_norm_eps=c["rms_norm_eps"],
            rope_theta=c.get("rope_theta", 1000000.0),
            vocab_size=c["vocab_size"],
            max_position_embeddings=c.get("max_position_embeddings", 40960),
            tie_word_embeddings=c.get("tie_word_embeddings", False),
        )


def precompute_rope(max_seq: int, head_dim: int, theta: float, device, dtype=torch.bfloat16):
    """Standard RoPE tables (Qwen3: rotate_half split-half convention, theta=1e6)."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(max_seq, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos().to(dtype).to(device)
    sin = emb.sin().to(dtype).to(device)
    return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Reference python RoPE. x: [B,H,S,D]; cos/sin: [S,D] or [1,1,S,D]."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    rot = torch.cat((-x2, x1), dim=-1)
    c = cos if cos.dim() == 4 else cos.unsqueeze(0).unsqueeze(0)
    s = sin if sin.dim() == 4 else sin.unsqueeze(0).unsqueeze(0)
    return x * c + rot * s


# --------------------------------------------------------------------------- #
# profiling helpers
# --------------------------------------------------------------------------- #
class PhaseProfiler:
    """Collects npu.Event pairs grouped by phase name (sum across layers/tokens)."""

    def __init__(self):
        self.spans: List[tuple] = []

    @contextmanager
    def phase(self, name: str):
        s = torch.npu.Event(enable_timing=True)
        s.record()
        try:
            yield
        finally:
            e = torch.npu.Event(enable_timing=True)
            e.record()
            self.spans.append((name, s, e))

    def summary(self) -> Dict[str, float]:
        torch.npu.synchronize()
        out: Dict[str, float] = {}
        for name, s, e in self.spans:
            out[name] = out.get(name, 0.0) + s.elapsed_time(e)
        return out

    def reset(self):
        self.spans.clear()


# --------------------------------------------------------------------------- #
# linear layers (BF16 or W8A8)
# --------------------------------------------------------------------------- #
class Linear:
    """y = x @ W^T. W stored as [out, in] (bf16) or int8 [in, out] + scale [out]."""

    def __init__(self, w: Optional[torch.Tensor] = None, quant: bool = False):
        self.quant = quant
        self.w = None
        self.wq = None
        self.scale = None
        if w is not None:
            self.set_weight(w)

    def set_weight(self, w: torch.Tensor):
        if not self.quant:
            self.w = w.contiguous()
            return
        # per-output-channel symmetric weight quantisation, keep [in, out] layout
        wf = w.float()
        scale = (wf.abs().amax(dim=1) / 127.0).clamp(min=1e-8)  # [out]
        wq = torch.round(wf / scale.unsqueeze(1)).clamp(-127, 127).to(torch.int8)
        self.wq = wq.t().contiguous()                 # [in, out]
        self.scale = scale.to(w.dtype).contiguous()   # [out]
        self.w = None

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if not self.quant:
            return F.linear(x, self.w)
        orig = x.shape
        x2 = x.reshape(-1, orig[-1])
        q, s = torch_npu.npu_dynamic_quant(x2)
        y = torch_npu.npu_quant_matmul(q, self.wq, self.scale, pertoken_scale=s,
                                      output_dtype=x.dtype)
        return y.view(*orig[:-1], -1)


# --------------------------------------------------------------------------- #
# weight loading
# --------------------------------------------------------------------------- #
def _shard_weight(name: str, w: torch.Tensor, tp_size: int, tp_rank: int) -> torch.Tensor:
    if tp_size == 1:
        return w
    if name.endswith(("q_proj.weight", "k_proj.weight", "v_proj.weight",
                      "gate_proj.weight", "up_proj.weight")):
        n = w.shape[0]
        local = n // tp_size
        return w[tp_rank * local:(tp_rank + 1) * local].contiguous()
    if name.endswith(("o_proj.weight", "down_proj.weight")):
        k = w.shape[1]
        local = k // tp_size
        return w[:, tp_rank * local:(tp_rank + 1) * local].contiguous()
    return w


@dataclass
class LayerWeights:
    in_ln: torch.Tensor
    post_ln: torch.Tensor
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    qkv: Linear
    o: Linear
    gate_up: Linear
    down: Linear


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #
class Qwen3Model:
    def __init__(self, model_dir: str, device: str = "npu:0", *,
                 tp_size: int = 1, tp_rank: int = 0,
                 cp_size: int = 1, cp_rank: int = 0,
                 max_seq: int = 4096, quant_linear: bool = False,
                 fuse_add_ln: bool = True,
                 dtype=torch.bfloat16, verbose: bool = True,
                 load_weights: bool = True):
        self.model_dir = model_dir
        self.cfg = Qwen3Config.from_dir(model_dir)
        self.device = torch.device(device)
        torch.npu.set_device(self.device)
        self.tp_size, self.tp_rank = tp_size, tp_rank
        self.cp_size, self.cp_rank = cp_size, cp_rank
        self.dtype = dtype
        self.quant_linear = quant_linear
        self.fuse_add_ln = fuse_add_ln
        self.max_seq = max_seq
        self.verbose = verbose

        c = self.cfg
        self.nq = c.num_attention_heads // tp_size
        self.nkv = c.num_key_value_heads // tp_size
        self.hidden = c.hidden_size
        self.hd = c.head_dim
        self.scale = 1.0 / math.sqrt(self.hd)

        # fixed 2048x2048 causal mask used by sparse_mode 2/3
        self.causal_mask = torch.triu(
            torch.ones(2048, 2048, dtype=torch.bool, device=self.device), diagonal=1)

        if load_weights:
            self._load()
        self.cos = None
        self.sin = None
        self.cos4 = None
        self.sin4 = None
        self.rope_len = 0
        self.k_cache = None
        self.v_cache = None
        self.seq_len = 0

    # -- loading ---------------------------------------------------------- #
    def _load(self):
        t0 = time.time()
        idx_path = os.path.join(self.model_dir, "model.safetensors.index.json")
        with open(idx_path) as f:
            weight_map = json.load(f)["weight_map"]
        from safetensors import safe_open

        files: Dict[str, List[str]] = {}
        for name, fn in weight_map.items():
            files.setdefault(fn, []).append(name)

        raw: Dict[str, torch.Tensor] = {}
        for fi, (fn, names) in enumerate(files.items()):
            with safe_open(os.path.join(self.model_dir, fn), framework="pt", device="cpu") as sf:
                for name in names:
                    w = sf.get_tensor(name)
                    w = _shard_weight(name, w, self.tp_size, self.tp_rank)
                    raw[name] = w.to(self.device).contiguous()
            if self.verbose:
                print(f"[load] file {fi + 1}/{len(files)} {fn} -> npu ({time.time() - t0:.1f}s)",
                      flush=True)

        self.embed = raw.pop("model.embed_tokens.weight")
        self.lm_head = raw.pop("lm_head.weight")
        self.final_norm = raw.pop("model.norm.weight")

        self.layers: List[LayerWeights] = []
        for i in range(self.cfg.num_hidden_layers):
            p = f"model.layers.{i}."
            qkv_w = torch.cat([raw.pop(p + "self_attn.q_proj.weight"),
                               raw.pop(p + "self_attn.k_proj.weight"),
                               raw.pop(p + "self_attn.v_proj.weight")], dim=0)
            gate_up_w = torch.cat([raw.pop(p + "mlp.gate_proj.weight"),
                                   raw.pop(p + "mlp.up_proj.weight")], dim=0)
            lw = LayerWeights(
                in_ln=raw.pop(p + "input_layernorm.weight"),
                post_ln=raw.pop(p + "post_attention_layernorm.weight"),
                q_norm=raw.pop(p + "self_attn.q_norm.weight"),
                k_norm=raw.pop(p + "self_attn.k_norm.weight"),
                qkv=Linear(qkv_w, quant=self.quant_linear),
                o=Linear(raw.pop(p + "self_attn.o_proj.weight"), quant=self.quant_linear),
                gate_up=Linear(gate_up_w, quant=self.quant_linear),
                down=Linear(raw.pop(p + "mlp.down_proj.weight"), quant=self.quant_linear),
            )
            self.layers.append(lw)
        assert not raw, f"unused weights: {list(raw)[:5]}"
        if self.verbose:
            print(f"[load] done in {time.time() - t0:.1f}s, quant_linear={self.quant_linear}",
                  flush=True)

    # -- rope tables ------------------------------------------------------ #
    def ensure_rope(self, n: int):
        if n > self.rope_len:
            self.rope_len = max(n, 1024)
            c, s = precompute_rope(self.rope_len, self.hd,
                                   self.cfg.rope_theta, self.device, self.dtype)
            self.cos, self.sin = c, s
            self.cos4 = c[None, None]
            self.sin4 = s[None, None]

    # -- KV cache --------------------------------------------------------- #
    def alloc_kv_cache(self, capacity: int, batch: int = 1):
        c = self.cfg
        self.k_cache = [torch.empty(batch, self.nkv, capacity, self.hd,
                                    dtype=self.dtype, device=self.device)
                        for _ in range(c.num_hidden_layers)]
        self.v_cache = [torch.empty(batch, self.nkv, capacity, self.hd,
                                    dtype=self.dtype, device=self.device)
                        for _ in range(c.num_hidden_layers)]
        self.cache_capacity = capacity
        self.seq_len = 0

    def free_kv_cache(self):
        self.k_cache = None
        self.v_cache = None
        self.seq_len = 0
        torch.npu.empty_cache()

    def reset_cache(self):
        self.seq_len = 0

    # -- KV transfer helpers --------------------------------------------- #
    def get_kv_flat(self) -> torch.Tensor:
        """Return [2, L, B, nkv, seq_len, hd] view of the populated cache (NPU)."""
        S = self.seq_len
        ks = torch.stack([k[:, :, :S] for k in self.k_cache])
        vs = torch.stack([v[:, :, :S] for v in self.v_cache])
        return torch.stack([ks, vs])

    # -- core layer ------------------------------------------------------- #
    def _allreduce(self, x: torch.Tensor) -> torch.Tensor:
        if self.tp_size > 1:
            import torch.distributed as dist
            dist.all_reduce(x)
        return x

    def _attn_prefill(self, q, k, v, prof, cp: bool):
        ctx = prof.phase if prof is not None else _nullctx
        if cp:
            import torch.distributed as dist
            with ctx("cp_allgather"):
                kv_list = [torch.empty_like(k) for _ in range(self.cp_size)]
                dist.all_gather(kv_list, k.contiguous())
                k_full = torch.cat(kv_list, dim=2)
                dist.all_gather(kv_list, v.contiguous())
                v_full = torch.cat(kv_list, dim=2)
            with ctx("fa"):
                sm = 2 if self.cp_rank == 0 else 3
                return torch_npu.npu_fusion_attention(
                    q, k_full, v_full, self.nq, "BNSD", atten_mask=self.causal_mask,
                    scale=self.scale, keep_prob=1.0, sparse_mode=sm)[0]
        with ctx("fa"):
            return torch_npu.npu_fusion_attention(
                q, k, v, self.nq, "BNSD", atten_mask=self.causal_mask,
                scale=self.scale, keep_prob=1.0, sparse_mode=3)[0]

    def _layer_prefill(self, i: int, h: torch.Tensor, x: torch.Tensor,
                       cos: torch.Tensor, sin: torch.Tensor,
                       prof: Optional[PhaseProfiler] = None, write_cache: bool = True,
                       cp: bool = False):
        lw = self.layers[i]
        B, S, _ = h.shape
        eps = self.cfg.rms_norm_eps
        ctx = prof.phase if prof is not None else _nullctx

        with ctx("qkv_proj"):
            qkv = lw.qkv(x)
            q, k, v = qkv.split([self.nq * self.hd, self.nkv * self.hd, self.nkv * self.hd],
                                dim=-1)
        with ctx("qk_norm_rope"):
            q = q.view(B, S, self.nq, self.hd)
            k = k.view(B, S, self.nkv, self.hd)
            q = torch_npu.npu_rms_norm(q, lw.q_norm, eps)[0]
            k = torch_npu.npu_rms_norm(k, lw.k_norm, eps)[0]
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.view(B, S, self.nkv, self.hd).transpose(1, 2)
            q = torch_npu.npu_rotary_mul(q, cos, sin)
            k = torch_npu.npu_rotary_mul(k, cos, sin)

        out = self._attn_prefill(q, k, v, prof, cp)

        if (not cp) and write_cache and self.k_cache is not None:
            with ctx("kv_write"):
                pos = self.seq_len
                self.k_cache[i][:, :, pos:pos + S].copy_(k)
                self.v_cache[i][:, :, pos:pos + S].copy_(v)

        with ctx("o_proj"):
            out = out.transpose(1, 2).reshape(B, S, self.nq * self.hd)
            o = lw.o(out)
        with ctx("tp_allreduce_attn"):
            o = self._allreduce(o)

        if self.fuse_add_ln:
            with ctx("post_attn_add_ln"):
                x, _, h = torch_npu.npu_add_rms_norm(o, h, lw.post_ln, eps)
        else:
            with ctx("residual_attn"):
                h = h + o
            with ctx("post_ln"):
                x = torch_npu.npu_rms_norm(h, lw.post_ln, eps)[0]

        with ctx("mlp_gate_up"):
            gu = lw.gate_up(x)
        with ctx("mlp_act"):
            act = torch_npu.npu_swiglu(gu, dim=-1)
        with ctx("mlp_down"):
            d = lw.down(act)
        with ctx("tp_allreduce_mlp"):
            d = self._allreduce(d)

        if i < self.cfg.num_hidden_layers - 1:
            nxt = self.layers[i + 1]
            if self.fuse_add_ln:
                with ctx("next_in_add_ln"):
                    x, _, h = torch_npu.npu_add_rms_norm(d, h, nxt.in_ln, eps)
            else:
                with ctx("residual_mlp"):
                    h = h + d
                with ctx("next_in_ln"):
                    x = torch_npu.npu_rms_norm(h, nxt.in_ln, eps)[0]
        else:
            with ctx("residual_mlp"):
                h = h + d
            x = None
        return h, x

    def prefill(self, input_ids: torch.Tensor, *, prof: Optional[PhaseProfiler] = None,
                write_cache: bool = True, cp: bool = False):
        """Run prefill on input_ids [B,S] (or 1-D). Returns logits [B,vocab] of last token."""
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
        B, S = input_ids.shape
        if cp:
            assert self.cp_size > 1 and B == 1 and S % self.cp_size == 0
            chunk = S // self.cp_size
            start = self.cp_rank * chunk
            ids = input_ids[:, start:start + chunk]
            pos0 = start
        else:
            ids = input_ids
            pos0 = self.seq_len
        self.ensure_rope(pos0 + ids.shape[1])
        cos = self.cos4[:, :, pos0:pos0 + ids.shape[1]]
        sin = self.sin4[:, :, pos0:pos0 + ids.shape[1]]
        eps = self.cfg.rms_norm_eps
        with (prof.phase("embed") if prof is not None else _nullctx()):
            h = F.embedding(ids, self.embed)
        with (prof.phase("in_ln_first") if prof is not None else _nullctx()):
            x = torch_npu.npu_rms_norm(h, self.layers[0].in_ln, eps)[0]
        for i in range(self.cfg.num_hidden_layers):
            h, x = self._layer_prefill(i, h, x, cos, sin, prof=prof,
                                       write_cache=write_cache, cp=cp)
        with (prof.phase("final_norm_lm_head") if prof is not None else _nullctx()):
            if cp:
                if self.cp_rank == self.cp_size - 1:
                    h_last = torch_npu.npu_rms_norm(h[:, -1:], self.final_norm, eps)[0]
                    logits = F.linear(h_last, self.lm_head)[:, 0]
                else:
                    logits = None
            else:
                h_last = torch_npu.npu_rms_norm(h[:, -1:], self.final_norm, eps)[0]
                logits = F.linear(h_last, self.lm_head)[:, 0]
        if not cp:
            self.seq_len += S
        return logits

    # -- decode ----------------------------------------------------------- #
    def _layer_decode(self, i, h, x, cos, sin, pos, prof=None):
        lw = self.layers[i]
        B, S, _ = h.shape  # S == 1
        eps = self.cfg.rms_norm_eps
        ctx = prof.phase if prof is not None else _nullctx
        with ctx("qkv_proj"):
            qkv = lw.qkv(x)
            q, k, v = qkv.split([self.nq * self.hd, self.nkv * self.hd, self.nkv * self.hd],
                                dim=-1)
        with ctx("qk_norm_rope"):
            q = q.view(B, S, self.nq, self.hd)
            k = k.view(B, S, self.nkv, self.hd)
            q = torch_npu.npu_rms_norm(q, lw.q_norm, eps)[0]
            k = torch_npu.npu_rms_norm(k, lw.k_norm, eps)[0]
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.view(B, S, self.nkv, self.hd).transpose(1, 2)
            q = torch_npu.npu_rotary_mul(q, cos, sin)
            k = torch_npu.npu_rotary_mul(k, cos, sin)
        with ctx("fa"):
            self.k_cache[i][:, :, pos:pos + 1].copy_(k)
            self.v_cache[i][:, :, pos:pos + 1].copy_(v)
            kk = self.k_cache[i][:, :, :pos + 1]
            vv = self.v_cache[i][:, :, :pos + 1]
            out = torch_npu.npu_incre_flash_attention(
                q, kk, vv, num_heads=self.nq, num_key_value_heads=self.nkv,
                input_layout="BNSD", scale_value=self.scale)
        with ctx("o_proj"):
            out = out.transpose(1, 2).reshape(B, S, self.nq * self.hd)
            o = lw.o(out)
        with ctx("tp_allreduce_attn"):
            o = self._allreduce(o)

        if self.fuse_add_ln:
            with ctx("post_attn_add_ln"):
                x, _, h = torch_npu.npu_add_rms_norm(o, h, lw.post_ln, eps)
        else:
            with ctx("residual_attn"):
                h = h + o
            with ctx("post_ln"):
                x = torch_npu.npu_rms_norm(h, lw.post_ln, eps)[0]

        with ctx("mlp_gate_up"):
            gu = lw.gate_up(x)
        with ctx("mlp_act"):
            act = torch_npu.npu_swiglu(gu, dim=-1)
        with ctx("mlp_down"):
            d = lw.down(act)
        with ctx("tp_allreduce_mlp"):
            d = self._allreduce(d)

        if i < self.cfg.num_hidden_layers - 1:
            nxt = self.layers[i + 1]
            if self.fuse_add_ln:
                with ctx("next_in_add_ln"):
                    x, _, h = torch_npu.npu_add_rms_norm(d, h, nxt.in_ln, eps)
            else:
                with ctx("residual_mlp"):
                    h = h + d
                with ctx("next_in_ln"):
                    x = torch_npu.npu_rms_norm(h, nxt.in_ln, eps)[0]
        else:
            with ctx("residual_mlp"):
                h = h + d
            x = None
        return h, x

    def decode(self, token_ids: torch.Tensor, *, prof: Optional[PhaseProfiler] = None):
        """One decode step for B sequences at current self.seq_len. Returns logits [B,vocab]."""
        if token_ids.dim() == 1:
            token_ids = token_ids.unsqueeze(0)
        B = token_ids.shape[0]
        pos = self.seq_len
        self.ensure_rope(pos + 1)
        cos = self.cos4[:, :, pos:pos + 1]
        sin = self.sin4[:, :, pos:pos + 1]
        eps = self.cfg.rms_norm_eps
        with (prof.phase("embed") if prof is not None else _nullctx()):
            h = F.embedding(token_ids, self.embed)  # [B,1,H]
        with (prof.phase("in_ln_first") if prof is not None else _nullctx()):
            x = torch_npu.npu_rms_norm(h, self.layers[0].in_ln, eps)[0]
        for i in range(self.cfg.num_hidden_layers):
            h, x = self._layer_decode(i, h, x, cos, sin, pos, prof=prof)
        with (prof.phase("final_norm_lm_head") if prof is not None else _nullctx()):
            h_last = torch_npu.npu_rms_norm(h, self.final_norm, eps)[0]
            logits = F.linear(h_last[:, 0], self.lm_head)
        self.seq_len += 1
        return logits

    # -- greedy generation ------------------------------------------------- #
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 32,
                 record: bool = False, eos_token_ids=(151645, 151643)):
        """Greedy generate after prefill. Returns (new_ids, stats)."""
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
        B, S = input_ids.shape
        if self.k_cache is None:
            self.alloc_kv_cache(S + max_new_tokens + 16, batch=B)
        prof = PhaseProfiler() if record else None
        t0 = time.perf_counter()
        logits = self.prefill(input_ids, prof=prof)
        torch.npu.synchronize()
        t_first = time.perf_counter()
        next_token = logits.argmax(dim=-1)
        new_ids = [next_token]
        decode_times = []
        for _ in range(max_new_tokens - 1):
            td0 = time.perf_counter()
            logits = self.decode(next_token, prof=prof)
            torch.npu.synchronize()
            decode_times.append(time.perf_counter() - td0)
            next_token = logits.argmax(dim=-1)
            new_ids.append(next_token)
        t_end = time.perf_counter()
        if B > 1:
            out = torch.stack(new_ids, dim=1)
        else:
            out = torch.stack(new_ids).reshape(1, -1)
        stats = dict(prefill_s=t_first - t0, total_s=t_end - t0,
                     decode_step_s=decode_times,
                     mean_tpot_s=(sum(decode_times) / len(decode_times)) if decode_times else 0.0,
                     prof=prof.summary() if prof is not None else None)
        return out, stats


@contextmanager
def _nullctx(*_args, **_kwargs):
    yield
