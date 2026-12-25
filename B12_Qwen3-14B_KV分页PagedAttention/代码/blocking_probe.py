#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""blocking_probe.py — B11 长短混合队头阻塞探针。

场景: ① 基线 — 3 条短请求(约200 tok)串行单独发, 记 TTFT;
      ② 混合 — 发 1 条长请求(约4000 tok, prefill 重)后 1s 内并发 3 条短请求,
         记长请求 TTFT 与每条短请求 TTFT;
      ③ 对比短请求 TTFT 增量(队头阻塞/被长 prefill 挤占程度)。
token 数用模型 tokenizer 精确构造(重复 boilerplate 截断到目标数再 decode 回文本)。
输出 JSON: {tag, solo_ttft_s[], long_ttft_s, short_ttft_inflight_s[], short_delta_s[], cfg}
依赖: aiohttp (venv 内已有)。
"""
import argparse
import asyncio
import json
import time

import aiohttp

BOILER = "昇腾910B是华为研发的人工智能处理器，广泛用于大模型训练与推理场景。" * 40


def build_prompt(tok, n_tokens):
    ids = tok.encode(BOILER, add_special_tokens=False)[: n_tokens - 1]
    text = tok.decode(ids, skip_special_tokens=True)
    return f"请用一句话总结：{text}"


async def one_request(session, base_url, model, prompt, max_tokens=16):
    """流式请求, 返回 (ttft_s, total_s, n_out_tokens)。"""
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0, "max_tokens": max_tokens, "stream": True,
            "chat_template_kwargs": {"enable_thinking": False}}
    t0 = time.time()
    ttft = None
    ntok = 0
    async with session.post(base_url.rstrip("/") + "/v1/chat/completions",
                            json=body,
                            timeout=aiohttp.ClientTimeout(total=1800)) as resp:
        async for raw in resp.content:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue
            for ch in chunk.get("choices", []):
                delta = (ch.get("delta") or {}).get("content")
                if delta:
                    ntok += 1
                    if ttft is None:
                        ttft = time.time() - t0
    return ttft, time.time() - t0, ntok


async def main_async(args):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    p_long = build_prompt(tok, args.long_tokens)
    p_short = build_prompt(tok, args.short_tokens)
    out = {"tag": args.tag, "model": args.model,
           "long_tokens": args.long_tokens, "short_tokens": args.short_tokens,
           "solo_ttft_s": [], "long_ttft_s": None,
           "short_ttft_inflight_s": [], "n_out": []}
    async with aiohttp.ClientSession() as session:
        # ① solo baseline (串行 3 条短)
        for i in range(args.n_solo):
            ttft, tot, n = await one_request(session, args.base_url, args.model, p_short)
            out["solo_ttft_s"].append(round(ttft, 3) if ttft else None)
            print(f"[solo {i+1}] ttft={ttft:.3f}s total={tot:.2f}s ntok={n}", flush=True)
            await asyncio.sleep(1)
        # ② 混合: 长请求先行, 1s 后并发短请求
        async def fire_long():
            ttft, tot, n = await one_request(session, args.base_url, args.model,
                                             p_long, max_tokens=args.long_max_tokens)
            out["long_ttft_s"] = round(ttft, 3) if ttft else None
            out["n_out"].append(("long", n, round(tot, 2)))
            print(f"[long] ttft={out['long_ttft_s']}s total={tot:.2f}s ntok={n}", flush=True)
        task = asyncio.create_task(fire_long())
        await asyncio.sleep(1.0)
        shorts = await asyncio.gather(*[
            one_request(session, args.base_url, args.model, p_short)
            for _ in range(args.n_short)])
        for j, (ttft, tot, n) in enumerate(shorts):
            out["short_ttft_inflight_s"].append(round(ttft, 3) if ttft else None)
            out["n_out"].append((f"short{j}", n, round(tot, 2)))
            print(f"[short-inflight {j+1}] ttft={ttft:.3f}s total={tot:.2f}s ntok={n}",
                  flush=True)
        await task
    # ③ 增量
    solo = [t for t in out["solo_ttft_s"] if t]
    inflight = [t for t in out["short_ttft_inflight_s"] if t]
    if solo and inflight:
        base = sum(solo) / len(solo)
        out["short_delta_s"] = [round(t - base, 3) for t in inflight]
        out["solo_mean_ttft_s"] = round(base, 3)
    with open(args.out, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"[probe] WROTE {args.out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--long-tokens", type=int, default=4000)
    ap.add_argument("--short-tokens", type=int, default=200)
    ap.add_argument("--long-max-tokens", type=int, default=32)
    ap.add_argument("--n-solo", type=int, default=3)
    ap.add_argument("--n-short", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()