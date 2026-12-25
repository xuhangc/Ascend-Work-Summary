"""Stream-mode integration test: small config, int8-streamed weights on NPU.

Validates the full runtime path before the 763B weights are ready:
  random bf16 weights -> requantise streamed linears to int8 (g=128) ->
  DSV41Model(mode="stream") with host-int8 + shared device buffer ->
  forward on NPU -> compare against the bf16 CPU reference (loose tolerance,
  int8 quantisation error dominates).

Usage: python verify_stream_small.py [--device npu:0]
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "ref_patched"))

import torch  # noqa: E402
import torch_npu  # noqa: F401,E402

import ref_kernel_stub as stub  # noqa: E402


def _id(x, block_size=128, scale_fmt=None, scale_dtype=None, inplace=False):
    return x if inplace else (x, None)


stub.act_quant = _id
stub.fp4_act_quant = _id

import model as ref_model  # noqa: E402
from dsv41_model import DSV41Args, DSV41Model  # noqa: E402
from dsv41_quant import requant_int8  # noqa: E402
from verify_small import SMALL, build_reference  # noqa: E402

# suffixes the real converter streams as int8 (attention proj + experts)
STREAM_SUFFIXES = (".attn.wq_a.weight", ".attn.wq_b.weight", ".attn.wkv.weight",
                   ".attn.wo_b.weight", ".indexer.wq_b.weight")
STREAM_EXPERT = ".ffn.experts."


def main():
    device = sys.argv[sys.argv.index("--device") + 1] if "--device" in sys.argv else "npu:0"
    print(f"=== stream-mode integration test on {device} ===", flush=True)
    ref = build_reference("cpu")
    sd = {k: v.detach().clone() for k, v in ref.state_dict().items()}

    # split into streamed (int8) and resident (bf16)
    int8_store = {}
    resident = {}
    for name, t in sd.items():
        if not name.endswith(".weight"):
            resident[name] = t
            continue
        is_stream = name.endswith(STREAM_SUFFIXES) or STREAM_EXPERT in name
        if is_stream and t.dim() == 2 and t.dtype in (torch.bfloat16, torch.float32):
            base = name[: -len(".weight")]
            in_dim = t.shape[1]
            # antiquant_group_size: multiple of 32 in [32, k_dim-1]
            group = 128
            while group > 32 and (in_dim % group != 0 or group >= in_dim):
                group //= 2
            wq, ws = requant_int8(t.float(), group=group)   # wq [in,out], ws [in/g,out]
            int8_store[base] = (wq.contiguous(), ws.to(torch.bfloat16), group)
        else:
            resident[name] = t
    print(f"streamed int8: {len(int8_store)}, resident: {len(resident)}", flush=True)

    fields = DSV41Args.__dataclass_fields__
    kwargs = {k: v for k, v in SMALL.items() if k in fields}
    kwargs.update(mode="stream", emu_act_quant=False, dtype=torch.bfloat16)
    args = DSV41Args(**kwargs)
    mine = DSV41Model(args, resident, device=device, int8_store=int8_store)
    print("model built (stream mode)", flush=True)

    g = torch.Generator().manual_seed(7)
    ids = torch.randint(0, SMALL["vocab_size"], (1, 20), generator=g)

    torch.set_default_dtype(torch.bfloat16)
    with torch.no_grad():
        logits_ref = ref(ids, 0)[1].float().cpu()
        logits_mine = mine(ids.to(device), 0).float().cpu()
        e_prefill = (logits_ref - logits_mine).abs().max().item()
        rel = e_prefill / logits_ref.abs().max().item()

        nxt = logits_ref.argmax(-1).reshape(1, 1)
        l2r = ref(nxt, 20)[1].float().cpu()
        l2m = mine(nxt.to(device), 20).float().cpu()
        e_dec = (l2r - l2m).abs().max().item()

    print(f"prefill max|diff|={e_prefill:.4e} (rel={rel:.2e})", flush=True)
    print(f"decode  max|diff|={e_dec:.4e}", flush=True)
    # int8 g=128 introduces ~1e-2 relative error; allow generous tolerance
    ok = rel < 8e-2
    print("RESULT:", "PASS" if ok else "FAIL", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
