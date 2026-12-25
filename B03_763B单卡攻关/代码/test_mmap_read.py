"""Quick correctness test: mmap-backed tensor reads == RAM reads, no anon blowup."""
import os
import resource
import sys

sys.path.insert(0, "/root/work/ascend-lab/b03")
import torch

from run_dsv41 import (_ST_DTYPE, _needs_mmap, _open_mmap, group_by_file,
                       load_manifest, read_tensor_mm)
from convert_dsv41 import read_header, read_tensor

CONV = "/root/work/models/DSv41/converted"
manifest = load_manifest()
by_file = group_by_file(manifest)
fn = sorted(by_file)[2]
path = os.path.join(CONV, fn)
header, base = read_header(path)
names = by_file[fn]

wq_name = next(n for n in names if n.endswith(".wq") and ".ffn.experts." in n)
hmeta = header[wq_name]
print("test tensor:", wq_name, hmeta["dtype"], hmeta["shape"],
      "needs_mmap:", _needs_mmap(wq_name))

mm = _open_mmap(path)
t_mm = read_tensor_mm(mm, header, base, wq_name, hmeta["dtype"], hmeta["shape"])
t_ram = read_tensor(path, header, base, wq_name, hmeta["dtype"], hmeta["shape"])
print("mmap tensor: shape", tuple(t_mm.shape), "dtype", t_mm.dtype,
      "writeable", getattr(t_mm, "writeable", getattr(t_mm, "is_writeable",
      lambda: "?"))())
print("MATCH RAM:", torch.equal(t_mm, t_ram))

# engram table (uint8) check if present in this shard
eng = [n for n in names if ".engram.embed.weight" in n]
if eng:
    e = eng[0]
    em = header[e]
    te = read_tensor_mm(mm, header, base, e, em["dtype"], em["shape"])
    te_ram = read_tensor(path, header, base, e, em["dtype"], em["shape"])
    print("engram table:", tuple(te.shape), te.dtype, "MATCH:", torch.equal(te, te_ram))

# read 200 expert .wq via mmap, confirm RSS stays low (no anon copies)
rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
cnt = 0
for n in names:
    if n.endswith(".wq") and ".ffn.experts." in n and cnt < 200:
        read_tensor_mm(mm, header, base, n, header[n]["dtype"], header[n]["shape"])
        cnt += 1
rss1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
print(f"read {cnt} mmap expert tensors; maxrss {rss0//1024}MB -> {rss1//1024}MB "
      f"(delta { (rss1-rss0)//1024 }MB)")
print("MMAP-TEST-OK" if torch.equal(t_mm, t_ram) else "MMAP-TEST-FAIL")
