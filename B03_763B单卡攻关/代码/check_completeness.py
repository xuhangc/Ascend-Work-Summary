"""Check conv-file completeness: every manifest entry pointing at a conv file
must have its tensor present in that file's header. Shards failing this were
corrupted by the earlier partial-reconversion bug; their .done markers are
removed so the (fixed) converter rebuilds them completely.
"""
import json
import os
import struct
from collections import defaultdict
from glob import glob

CONV = "/root/work/models/DSv41/converted"


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


def main():
    manifest = json.load(open(os.path.join(CONV, "manifest.json")))
    manifest = {k: v for k, v in manifest.items() if not k.startswith("_")}
    by_file = defaultdict(set)
    for name, meta in manifest.items():
        by_file[meta["file"]].add(name)

    incomplete = []
    for cp in sorted(glob(os.path.join(CONV, "*.conv.safetensors"))):
        base = os.path.basename(cp)
        expected = by_file.get(base, set())
        try:
            header = read_header(cp)
        except Exception as e:
            print(f"{base}: UNREADABLE header ({e!r})")
            incomplete.append(base)
            continue
        have = set(k for k in header if k != "__metadata__")
        missing = expected - have
        if missing:
            print(f"{base}: INCOMPLETE — {len(missing)} manifest tensors missing "
                  f"(e.g. {sorted(missing)[:3]})")
            incomplete.append(base)
        else:
            print(f"{base}: complete ({len(expected)} tensors)")

    print(f"\nincomplete shards: {len(incomplete)}")
    if incomplete:
        # remove .done markers so the converter rebuilds them
        for base in incomplete:
            marker = os.path.join(CONV, base + ".done")
            if os.path.exists(marker):
                os.remove(marker)
                print(f"  removed marker: {base}.done")
        # also drop the stale manifest entries for incomplete shards so the
        # rebuild starts clean for them
        for base in incomplete:
            for name in list(by_file.get(base, [])):
                manifest.pop(name, None)
        json.dump(manifest, open(os.path.join(CONV, "manifest.json"), "w"))
        print(f"cleaned manifest: {len(manifest)} entries remain")


if __name__ == "__main__":
    main()
