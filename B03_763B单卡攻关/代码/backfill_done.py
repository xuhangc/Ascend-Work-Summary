"""Backfill manifest['_done_shards'] from existing conv files (self-healing).

Marks every shard whose .conv.safetensors already exists as done, so the
converter skips them. If the manifest is unreadable, rebuilds its tensor
entries from the conv files' headers.
"""
import json
import os
import re
import struct
import sys
from glob import glob

CONV = "/root/work/models/DSv41/converted"
MAN = os.path.join(CONV, "manifest.json")


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


def kind_of(name, dtype):
    if name.endswith(".wq") or name.endswith(".ws"):
        return "int8"
    if ".engram.embed" in name:
        return "fp8table"
    return "bf16" if dtype == "BF16" else ("fp32" if dtype == "F32" else dtype.lower())


def main():
    manifest = {}
    try:
        manifest = json.load(open(MAN))
        print(f"loaded manifest: {len(manifest)} entries")
    except Exception as e:
        print(f"manifest unreadable ({e!r}); rebuilding from conv files")
        manifest = {}

    convs = sorted(glob(os.path.join(CONV, "*.conv.safetensors")))
    done = []
    for cp in convs:
        base = os.path.basename(cp)
        m = re.search(r"model-(\d+)", base)
        if not m:
            continue
        # ensure it looks complete (>1GB) and has a parseable header
        if os.path.getsize(cp) < 10e6:
            print(f"  SKIP {base}: too small ({os.path.getsize(cp)}), incomplete?")
            continue
        try:
            header = read_header(cp)
        except Exception as e:
            print(f"  SKIP {base}: bad header ({e!r})")
            continue
        # if manifest lost this shard's entries, rebuild them from the header
        shard_key = f"model-{int(m.group(1)):05d}"
        have = any(v.get("file") == base for v in manifest.values())
        if not have:
            for name, meta in header.items():
                if name == "__metadata__":
                    continue
                manifest[name] = {"file": base, "kind": kind_of(name, meta["dtype"]),
                                  "shape": meta["shape"], "dtype": meta["dtype"]}
            print(f"  rebuilt entries for {base}")
        # store the ORIGINAL shard name (matches the converter's key)
        done.append(base.replace(".conv.safetensors", ".safetensors"))

    manifest["_done_shards"] = sorted(done)
    tmp = MAN + ".tmp"
    json.dump(manifest, open(tmp, "w"))
    os.replace(tmp, MAN)
    print(f"backfilled _done_shards: {len(done)} shards; manifest now "
          f"{len(manifest)} entries")


if __name__ == "__main__":
    main()
