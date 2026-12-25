#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A10 analysis: breakdown + length stats + representative failure examples."""
import json, statistics
from collections import Counter

DATA = "/Users/xuhangc/Downloads/ascend-mac/ascend-lab/A10_Qwen3能力缺陷诊断/数据"
# filename suffix -> model field name as stored inside JSONL/summary
FMAP = {"Qwen3_06B": "Qwen3-0.6B", "Qwen3_4B": "Qwen3-4B"}
models = ["Qwen3-0.6B", "Qwen3-4B"]
summ = {}
for suf, m in FMAP.items():
    summ[m] = json.load(open(f"{DATA}/a10_{suf}_summary.json"))
recs = []
for suf, m in FMAP.items():
    for line in open(f"{DATA}/a10_{suf}.jsonl"):
        recs.append(json.loads(line))

print("=== OUTPUT LENGTH (mean) by model/thinking ===")
for m in models:
    for th in [False, True]:
        rs = [r for r in recs if r["model"] == m and r["thinking"] == th]
        lens = [r["out_len"] for r in rs]
        toks = [r["n_out_tokens"] for r in rs]
        print(f"{m} thinking={str(th):5}: mean_out_len={statistics.mean(lens):6.0f}  mean_tok={statistics.mean(toks):6.0f}  max_tok={max(toks)}")

print("\n=== VERDICT DISTRIBUTION by model/thinking (n=120 each) ===")
for m in models:
    for th in [False, True]:
        c = Counter(r["verdict"] for r in recs if r["model"] == m and r["thinking"] == th)
        print(f"{m} thinking={str(th):5}: " + "  ".join(f"{k}={c.get(k,0)}" for k in ["correct","format_violation","wrong_answer","loop","truncated"]))

print("\n=== ACCURACY by cat (from summary) ===")
for m in models:
    for th in ["off", "on"]:
        row = []
        for cat in ["Equation", "Roman", "Gravity"]:
            k = f"{m}|{th}|{cat}"
            row.append(f"{cat}={summ[m][k]['acc']:.2f}")
        print(f"{m} thinking={th:3}: " + "  ".join(row))

def pick(verdict, model=None, thinking=None, cat=None):
    for r in recs:
        if r["verdict"] == verdict \
           and (model is None or r["model"] == model) \
           and (thinking is None or r["thinking"] == thinking) \
           and (cat is None or r["cat"] == cat):
            return r
    return None

examples = {}
for v in ["format_violation", "loop", "truncated", "wrong_answer"]:
    r = pick(v) or pick(v, model="Qwen3-0.6B") or pick(v, model="Qwen3-4B")
    if r:
        examples[v] = r
json.dump(examples, open("/tmp/a10_examples.json", "w"), ensure_ascii=False, indent=1)

print("\n=== REPRESENTATIVE EXAMPLES (saved /tmp/a10_examples.json) ===")
for v, r in examples.items():
    print(f"\n----- {v} -----")
    print(f"model={r['model']} thinking={r['thinking']} cat={r['cat']}  expect={r['expect']!r} extracted={r['extracted']!r} format_ok={r['format_ok']}")
    print(f"Q: {r['question'][:140]}")
    print(f"OUTPUT ({len(r['output'])} chars, {r['n_out_tokens']} tok):")
    print(r["output"][:700])
    if len(r["output"]) > 700:
        print(f"...[+{len(r['output'])-700} chars]")