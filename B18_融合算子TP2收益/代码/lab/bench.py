"""Shared helpers for benchmark scripts."""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
from typing import Any

import torch
import torch_npu


def snp():
    torch.npu.synchronize()


def now() -> float:
    return time.perf_counter()


def _convert(o: Any):
    if isinstance(o, dict):
        return {str(k): _convert(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_convert(v) for v in o]
    if isinstance(o, torch.Tensor):
        return o.detach().cpu().tolist()
    if isinstance(o, (int, float, str, bool)) or o is None:
        if isinstance(o, float) and (o != o or o in (float("inf"), float("-inf"))):
            return str(o)
        return o
    try:
        return float(o)
    except Exception:
        return str(o)


def save_json(path: str, obj: Any):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_convert(obj), f, ensure_ascii=False, indent=2)


def load_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def hbm_usage_mb() -> dict:
    """Parse npu-smi info -> hbm usage per NPU (physical ids)."""
    out = {}
    try:
        txt = subprocess.check_output(["npu-smi", "info"], timeout=20).decode(errors="ignore")
        # lines like: | 1     910B2 ... | 0  0 / 0  3400 / 65536 |
        cards = re.findall(r"\|\s*(\d+)\s+910B2.*?\|\s*\n\|\s*\d+\s+\S+\s*\|.*?(\d+)\s*/\s*(\d+)", txt)
        for cid, used, total in cards:
            out[cid] = {"used_mb": int(used), "total_mb": int(total)}
    except Exception as e:  # pragma: no cover
        out["error"] = repr(e)
    return out


def torch_mem() -> dict:
    return {
        "allocated_gb": round(torch.npu.memory_allocated() / 2**30, 3),
        "reserved_gb": round(torch.npu.memory_reserved() / 2**30, 3),
        "max_allocated_gb": round(torch.npu.max_memory_allocated() / 2**30, 3),
        "max_reserved_gb": round(torch.npu.max_memory_reserved() / 2**30, 3),
        # aliases used by report scripts
        "peak_alloc_gb": round(torch.npu.max_memory_allocated() / 2**30, 3),
        "peak_reserved_gb": round(torch.npu.max_memory_reserved() / 2**30, 3),
    }
