"""Differential verification: patched official reference vs dsv41_model port.

Small random-weight config; the reference runs on CPU (oracle) and my port on
the target device. The reference kernel stubs' act_quant/fp4_act_quant are
patched to identity so both sides run a pure bf16 forward — this isolates
FORWARD WIRING (the bug-prone part). Quantised-kernel numerics are verified
separately at component level (dsv41_ops / dsv41_quant selftests).

Checks: prefill logits, decode step 1, decode step 2 (ring buffer + compressed
KV cache + indexer state all exercised).

Usage:
  python verify_small.py                          # both cpu
  python verify_small.py --device npu:0           # mine on NPU, ref on CPU
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "ref_patched"))

import torch  # noqa: E402
try:
    import torch_npu  # noqa: F401  (registers the "npu" device type)
except Exception:
    pass

# --- identity-patch the reference activation-quant stubs BEFORE ref imports --
import ref_kernel_stub as stub  # noqa: E402


def _act_quant_identity(x, block_size=128, scale_fmt=None, scale_dtype=None,
                        inplace=False):
    return x if inplace else (x, None)


def _fp4_act_quant_identity(x, block_size=32, inplace=False, scale_dtype=None):
    return x if inplace else (x, None)


stub.act_quant = _act_quant_identity
stub.fp4_act_quant = _fp4_act_quant_identity

import model as ref_model  # noqa: E402  (patched official reference)
from dsv41_model import DSV41Args, DSV41Model  # noqa: E402

SMALL = dict(
    vocab_size=997, dim=256, moe_inter_dim=128, n_layers=5, n_heads=8,
    n_routed_experts=8, n_shared_experts=1, n_activated_experts=2,
    score_func="sqrtsoftplus", gate_temp=1.0, norm_topk_prob=True,
    route_scale=1.5, swiglu_limit=10.0,
    q_lora_rank=128, head_dim=64, rope_head_dim=32, norm_eps=1e-20,
    o_groups=4, o_lora_rank=32,
    window_size=16,
    compress_ratios=(0, 2, 2, 1, 1),
    kv_source_layers=(1, 3), index_source_layers=(1, 3),
    compress_rope_theta=160000.0, original_seq_len=65536,
    rope_theta=10000.0, rope_factor=16, beta_fast=32, beta_slow=1,
    index_n_heads=4, index_head_dim=32, index_topk=8,
    candidate_source_layer=-1, candidate_topk_blocks=0, candidate_block_size=0,
    hc_mult=4, hc_sinkhorn_iters=20, hc_eps=1e-6,
    engram_layer_ids=(), engram_num_embeddings=(), engram_max_ngram_size=1,
    engram_vocab_size=0, engram_n_heads=0, engram_head_dim=0,
    engram_pad_id=2, engram_compressed_vocab_size=0,
    max_batch_size=1, max_seq_len=64,
)


def build_reference(device):
    torch.set_default_dtype(torch.bfloat16)
    fields = ref_model.ModelArgs.__dataclass_fields__
    kwargs = {k: v for k, v in SMALL.items() if k in fields}
    kwargs.update(dtype="bf16", expert_dtype=None, n_mtp_layers=0,
                  dspark_block_size=0, dspark_target_layer_ids=(),
                  vision_n_layers=0, temperature=0)
    args = ref_model.ModelArgs(**kwargs)
    m = ref_model.Transformer(args)
    g = torch.Generator().manual_seed(1234)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if p.dtype in (torch.float32, torch.bfloat16, torch.float16):
                p.copy_((torch.randn(p.shape, generator=g, dtype=torch.float32)
                         * 0.05).to(p.dtype))
    return m.to(device)


def build_mine(weights, device):
    fields = DSV41Args.__dataclass_fields__
    kwargs = {k: v for k, v in SMALL.items() if k in fields}
    kwargs.update(mode="bf16", emu_act_quant=False, dtype=torch.bfloat16)
    return DSV41Model(DSV41Args(**kwargs), weights, device=device)


def compare(device, ref_device="cpu"):
    print(f"=== differential test: mine={device} ref={ref_device} ===", flush=True)
    ref = build_reference(ref_device)
    weights = {k: v.detach().clone() for k, v in ref.state_dict().items()}
    mine = build_mine(weights, device)

    g = torch.Generator().manual_seed(7)
    ids = torch.randint(0, SMALL["vocab_size"], (1, 20), generator=g)

    torch.set_default_dtype(torch.bfloat16)
    with torch.no_grad():
        logits_ref = ref(ids.to(ref_device), 0)[1]
        logits_mine = mine(ids.to(device), 0)
        e_prefill = (logits_ref.float().cpu()
                     - logits_mine.float().cpu()).abs().max().item()

        nxt = logits_ref.argmax(-1).reshape(1, 1)
        logits_ref2 = ref(nxt.to(ref_device), 20)[1]
        logits_mine2 = mine(nxt.to(device), 20)
        e_decode = (logits_ref2.float().cpu()
                    - logits_mine2.float().cpu()).abs().max().item()

        nxt2 = logits_ref2.argmax(-1).reshape(1, 1)
        logits_ref3 = ref(nxt2.to(ref_device), 21)[1]
        logits_mine3 = mine(nxt2.to(device), 21)
        e_decode2 = (logits_ref3.float().cpu()
                     - logits_mine3.float().cpu()).abs().max().item()

    print(f"prefill logits max|diff| = {e_prefill:.4e}", flush=True)
    print(f"decode  step1  max|diff| = {e_decode:.4e}", flush=True)
    print(f"decode  step2  max|diff| = {e_decode2:.4e}", flush=True)
    ok = e_prefill < 5e-2 and e_decode < 5e-2 and e_decode2 < 5e-2
    print("RESULT:", "PASS" if ok else "FAIL", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--ref-device", default="cpu")
    args = ap.parse_args()
    torch.manual_seed(0)
    ok = compare(args.device, args.ref_device)
    print("\nOVERALL:", "PASS" if ok else "FAIL", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
