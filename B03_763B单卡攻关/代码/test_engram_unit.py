"""Unit-test the Engram module forward on NPU with small fake weights.
Catches device/shape bugs in ~30s instead of a 14-min full-model load."""
import sys

sys.path.insert(0, "/root/work/ascend-lab/b03")
import torch
import torch_npu

torch.npu.set_device(0)
from dsv41_model import Engram, ResidentLinear


class FakeLin:
    device = "npu:0"

    def norm_weight(self, name, dtype=None, shape=None):
        t = torch.ones(shape or (4, 5120), dtype=dtype or torch.float32)
        return t.to(self.device)

    def __call__(self, name):
        w = (torch.randn(25600, 6144, dtype=torch.bfloat16) * 0.01)
        return ResidentLinear(w.to(self.device))


class Args:
    dim = 5120
    hc_mult = 4
    engram_max_ngram_size = 4
    engram_n_heads = 8
    engram_head_dim = 256
    norm_eps = 1e-20


rows, dim = 1000, 256
# avoid fp8 NaN byte patterns (0x7F / 0xFF) so dequant stays finite
table = torch.randint(0, 120, (rows, dim), dtype=torch.uint8)
scale = torch.full((rows, dim // 32), 127, dtype=torch.uint8)  # e8m0 127 -> 2^0

eng = Engram(Args(), layer_id=1, layer_hash_index=0, lin=FakeLin(),
             table=table, table_scale=scale)
x = torch.randn(1, 8, 4, 5120, device="npu:0", dtype=torch.bfloat16)
hash_ids = torch.randint(0, rows, (1, 8, 24), device="npu:0", dtype=torch.int64)
out = eng(x, hash_ids)
torch.npu.synchronize()
print("engram out: shape", tuple(out.shape), "device", out.device,
      "dtype", out.dtype, "finite", bool(torch.isfinite(out).all()))
assert tuple(out.shape) == (1, 8, 4, 5120)
assert out.device.type == "npu"
assert bool(torch.isfinite(out).all())
print("ENGRAM-UNIT-OK")
