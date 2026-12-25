"""Pre-flight for the generation path: prompt encoding + StreamingLinear from
mmap, so a 14-min weight load isn't wasted on a trivial downstream bug."""
import os
import sys

sys.path.insert(0, "/root/work/ascend-lab/b03")
sys.path.insert(0, "/root/work/ascend-lab/b03/ref_patched")
import torch
import torch_npu

# 1) prompt encoding
from transformers import AutoTokenizer
from encoding import encode_messages, tokenize_prompt

tok = AutoTokenizer.from_pretrained("/root/work/models/DSv41/meta")
messages = [{"role": "user", "content": "你好，请介绍一下你自己。"}]
prompt_obj = encode_messages(messages, thinking_mode="chat")
ids = tokenize_prompt(prompt_obj, tok)
print(f"prompt encoding OK: {len(ids)} tokens, first5={ids[:5]}", flush=True)
print("decoded back:", repr(tok.decode(ids)[:60]), flush=True)

# 2) StreamingLinear from an mmap'd expert weight -> device matmul
torch.npu.set_device(0)
from run_dsv41 import (_open_mmap, group_by_file, load_manifest,
                       read_tensor_mm, _ST_DTYPE)
from convert_dsv41 import read_header
from dsv41_model import StreamingLinear

manifest = load_manifest()
by_file = group_by_file(manifest)
fn = sorted(by_file)[2]
path = os.path.join("/root/work/models/DSv41/converted", fn)
header, base = read_header(path)
names = by_file[fn]
wq_name = next(n for n in names if n.endswith(".wq") and ".ffn.experts." in n)
ws_name = wq_name[: -len(".wq")] + ".ws"
mm = _open_mmap(path)
wq = read_tensor_mm(mm, header, base, wq_name, header[wq_name]["dtype"],
                    header[wq_name]["shape"])          # [in, out] int8 mmap
ws = read_tensor_mm(mm, header, base, ws_name, header[ws_name]["dtype"],
                    header[ws_name]["shape"])          # [in/g, out] bf16 mmap
print(f"mmap wq {tuple(wq.shape)} {wq.dtype}, ws {tuple(ws.shape)} {ws.dtype}",
      flush=True)

sl = StreamingLinear(wq, ws.to("npu:0"), group=128, device="npu:0")
x = torch.randn(8, wq.shape[0], device="npu:0", dtype=torch.bfloat16)
y = sl(x)
torch.npu.synchronize()
print(f"StreamingLinear(mmap) forward OK: y {tuple(y.shape)} {y.dtype} "
      f"finite={torch.isfinite(y).all().item()}", flush=True)
print("PREFLIGHT-OK", flush=True)
