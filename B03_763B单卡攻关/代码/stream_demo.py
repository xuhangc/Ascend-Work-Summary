"""B03 prototype part 3: host-resident streaming-weight decode demo ("开口说话").

Qwen3-8B proxy for the 763B single-card plan:
  * ALL linear-layer weights live in HOST pinned memory as int8 (W8A16,
    per-output-channel scales kept on device)
  * each forward streams one layer's weights H2D right before use and frees
    them after (device holds ~1 layer of weights at a time)
  * decode runs npu_weight_quant_batchmatmul (fused weight-dequant matmul)

Reports: generated text, per-token latency, peak HBM (vs the 16.4GB resident
baseline), so the 763B MoE extrapolation in the report is measured, not guessed.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
import torch_npu

from lab.model import Qwen3Model, Linear

MODEL = "/root/work/models/Qwen3-8B"
OUT = "/root/work/ascend-lab/results/b03"


class StreamingLinear:
    """int8 weight [in, out] in host pinned memory; scale [out] on device."""

    def __init__(self, w_host: torch.Tensor, scale_dev: torch.Tensor,
                 shared_buf: torch.Tensor = None):
        self.w_host = w_host            # pinned CPU int8 [in, out]
        self.scale_dev = scale_dev      # device bf16 [out]
        self.dev_buf = None
        self.shared_buf = shared_buf    # optional single shared device buffer

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        buf = self.shared_buf
        if buf is None:
            if self.dev_buf is None:
                self.dev_buf = torch.empty(self.w_host.shape, dtype=torch.int8,
                                           device=x.device)
            buf = self.dev_buf
        else:
            buf = buf[: self.w_host.numel()].view(self.w_host.shape)
        buf.copy_(self.w_host)  # synchronous H2D from pinned memory
        orig = x.shape
        x2 = x.reshape(-1, orig[-1])     # kernel wants 2-D [M, K] on 910B
        out = torch_npu.npu_weight_quant_batchmatmul(
            x2, buf, self.scale_dev, antiquant_group_size=0)
        return out.view(*orig[:-1], -1)


def quantize_layer_weights(m: Qwen3Model):
    """Move every linear weight to host pinned int8; keep scales on device."""
    n_params = 0
    # single shared device buffer sized to the largest linear tensor ->
    # true single-buffer streaming (device holds ~1 tensor of weights at a time)
    max_elems = 0
    for lw in m.layers:
        for name in ("qkv", "o", "gate_up", "down"):
            max_elems = max(max_elems, getattr(lw, name).w.numel())
    shared_buf = torch.empty(max_elems, dtype=torch.int8, device="npu:0")
    for lw in m.layers:
        for name in ("qkv", "o", "gate_up", "down"):
            lin: Linear = getattr(lw, name)
            w = lin.w  # [out, in] bf16 on device
            wf = w.float()
            scale = (wf.abs().amax(dim=1) / 127.0).clamp(min=1e-8)  # [out]
            wq = torch.round(wf / scale.unsqueeze(1)).clamp(-127, 127).to(torch.int8)
            w_host = wq.t().contiguous().to("cpu").pin_memory()  # [in, out] pinned
            scale_dev = scale.to(w.dtype).to(w.device)
            setattr(lw, name, StreamingLinear(w_host, scale_dev, shared_buf))
            n_params += w.numel()
            del w, wf, scale, wq, w_host
    torch.npu.empty_cache()
    return n_params


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    os.makedirs(OUT, exist_ok=True)

    m = Qwen3Model(MODEL, "npu:0", verbose=True)
    # quantise + offload linear weights
    n = quantize_layer_weights(m)
    print(f"offloaded {n / 1e9:.2f}B linear params to host as int8 "
          f"(~{n / 1e9:.1f}GB pinned)", flush=True)
    print("device mem after offload:",
          round(torch.npu.memory_allocated() / 2**30, 2), "GB", flush=True)

    msgs = [{"role": "user", "content": "请用三句话介绍一下你自己，并说明你运行在什么硬件上。"}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
    x = torch.tensor(ids, dtype=torch.long, device="npu")
    m.alloc_kv_cache(len(ids) + 48)

    # warmup compile of the quant matmul path (1 short generation)
    t0 = time.perf_counter()
    logits = m.prefill(x)
    torch.npu.synchronize()
    ttft = time.perf_counter() - t0
    print(f"streaming prefill TTFT={ttft:.2f}s", flush=True)

    next_tok = logits.argmax(-1).reshape(-1)
    toks = [int(next_tok[0])]
    step_times = []
    steady_mem = None
    for _ in range(47):
        td = time.perf_counter()
        logits = m.decode(next_tok)
        torch.npu.synchronize()
        step_times.append(time.perf_counter() - td)
        next_tok = logits.argmax(-1).reshape(-1)
        toks.append(int(next_tok[0]))
        if steady_mem is None and len(step_times) == 8:
            steady_mem = torch.npu.memory_allocated() / 2**30
    text = tok.decode(toks, skip_special_tokens=True)
    tpot = sum(step_times) / len(step_times)
    peak = torch.npu.max_memory_allocated() / 2**30
    print("TEXT:\n" + text, flush=True)
    print(f"tpot={tpot * 1000:.0f}ms tokens={len(toks)} peak_hbm={peak:.2f}GB",
          flush=True)
    print(f"steady-state allocated after 8 steps: {steady_mem:.2f}GB", flush=True)

    import json
    with open(os.path.join(OUT, "stream_demo.json"), "w", encoding="utf-8") as f:
        json.dump(dict(text=text, ttft_s=round(ttft, 3),
                       tpot_ms=round(tpot * 1000, 1), n_tokens=len(toks),
                       peak_hbm_gb=round(peak, 2),
                       steady_gb=round(steady_mem, 2) if steady_mem else None,
                       offloaded_params_b=round(n / 1e9, 2)),
                  f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
