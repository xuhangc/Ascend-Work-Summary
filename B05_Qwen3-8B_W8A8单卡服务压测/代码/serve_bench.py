#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""serve_bench.py — vllm-ascend 服务化压测 harness (B05/B06/B11/B12 共用).

向 OpenAI 兼容的 vllm server 发流式请求, 测量:
  - 每请求 TTFT (首 token 延迟) / TPOT (每输出 token 平均间隔, 用 usage.completion_tokens 精确计数)
  - 延迟分位数 (p50/p95/p99)
  - 系统吞吐 (output tok/s, prompt tok/s)
  - /metrics 抓取 KV cache 利用率 / running / waiting (B05 拐点定位, B12 分页行为)
输入长度用模型自带 tokenizer 精确构造 (decode 回文本再发送, 保证 token 数准确)。

Usage:
  python serve_bench.py --base-url http://127.0.0.1:8000 --model <served-model-name> \
      --tokenizer /root/work/models/Qwen3-8B --tag b05_w8a8_c1 \
      --concurrency 1,4,8 --input-tokens 200,1000,4000 --max-tokens 128 \
      --num-requests 24 --out /root/work/results_serving/b05_w8a8.json

依赖: aiohttp (venv 内已有, vllm 依赖), transformers (tokenizer, 仅构造 prompt 用)。
"""
import argparse
import asyncio
import json
import random
import sys
import time

try:
    import aiohttp
except ImportError:
    sys.exit("aiohttp is required: pip install aiohttp")


def build_prompt_pool(tokenizer_path, n_tokens, seed=42):
    """用模型 tokenizer 精确构造 n_tokens 长度的 prompt 文本池 (返回 list[str], 每条约 8 条变体)."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    random.seed(seed)
    base = ("昇腾910B是华为自研的AI处理器,广泛用于大模型的训练与推理任务。"
            "大模型服务化部署需要重点关注TTFT、TPOT、吞吐与KV缓存利用率等指标。"
            "Continuous batching与chunked prefill是提升服务性能的关键调度技术。"
            "请阅读以下技术材料并回答相关问题: ") * 30
    enc = tok(base, add_special_tokens=False)["input_ids"]
    if not enc:
        raise RuntimeError("tokenizer produced empty encoding")
    pool = []
    for v in range(8):
        off = (v * 37) % max(1, len(enc) - n_tokens) if len(enc) > n_tokens else 0
        ids = (enc * (n_tokens // len(enc) + 2))[off:off + n_tokens]
        if len(ids) < n_tokens:  # pad by repeating
            ids = (ids * (n_tokens // max(1, len(ids)) + 1))[:n_tokens]
        pool.append(tok.decode(ids))
    return pool


def parse_metrics(text):
    """从 Prometheus 文本里抽取关键 gauge (取最后一次出现的值)."""
    keys = ["vllm:gpu_cache_usage_perc", "vllm:kv_cache_usage_perc",
            "vllm:num_requests_running", "vllm:num_requests_waiting",
            "vllm:cache_config_info", "vllm:num_gpu_blocks"]
    out = {}
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        for k in keys:
            if line.startswith(k):
                try:
                    val = float(line.rsplit(" ", 1)[-1])
                    out[k] = val
                except ValueError:
                    pass
    return out


async def fetch_metrics(session, base_url):
    try:
        async with session.get(f"{base_url}/metrics", timeout=aiohttp.ClientTimeout(total=10)) as resp:
            if resp.status == 200:
                return parse_metrics(await resp.text())
    except Exception:
        pass
    return {}


async def one_request(session, base_url, model, prompt, max_tokens, req_id):
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "ignore_eos": True,
        "stream_options": {"include_usage": True},
    }
    rec = {"req": req_id, "error": None}
    t0 = time.perf_counter()
    ttft = None
    n_chunk = 0
    last_t = None
    completion_tokens = None
    prompt_tokens = None
    try:
        async with session.post(f"{base_url}/v1/completions", json=payload,
                                timeout=aiohttp.ClientTimeout(total=600)) as resp:
            if resp.status != 200:
                body = (await resp.text())[:300]
                rec["error"] = f"HTTP {resp.status}: {body}"
                return rec
            async for raw in resp.content:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except Exception:
                    continue
                usage = chunk.get("usage")
                if usage:
                    completion_tokens = usage.get("completion_tokens")
                    prompt_tokens = usage.get("prompt_tokens")
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                txt = choices[0].get("text")
                if txt:
                    now = time.perf_counter()
                    if ttft is None:
                        ttft = now - t0
                    n_chunk += 1
                    last_t = now
    except asyncio.CancelledError:
        rec["error"] = "cancelled"
        return rec
    except Exception as e:
        rec["error"] = repr(e)[:300]
        return rec

    rec.update({
        "ttft_s": round(ttft, 4) if ttft is not None else None,
        "n_chunks": n_chunk,
        "completion_tokens": completion_tokens,
        "prompt_tokens": prompt_tokens,
        "latency_s": round((last_t - t0), 4) if last_t else None,
    })
    if ttft is not None and last_t is not None and completion_tokens and completion_tokens > 1:
        rec["tpot_ms"] = round((last_t - (t0 + ttft)) / (completion_tokens - 1) * 1000, 3)
    elif ttft is not None:
        rec["tpot_ms"] = None
    return rec


def pct(vals, p):
    if not vals:
        return None
    s = sorted(vals)
    k = min(len(s) - 1, max(0, int(round(p / 100.0 * (len(s) - 1)))))
    return s[k]


async def run_profile(session, base_url, model, prompts, conc, max_tokens, num_requests):
    sem = asyncio.Semaphore(conc)
    results = []

    async def worker(i, prompt):
        async with sem:
            return await one_request(session, base_url, model, prompt, max_tokens, i)

    t_start = time.perf_counter()
    tasks = [asyncio.create_task(worker(i, prompts[i % len(prompts)])) for i in range(num_requests)]
    recs = await asyncio.gather(*tasks)
    wall = time.perf_counter() - t_start
    results = list(recs)

    ok = [r for r in results if not r.get("error")]
    errs = [r for r in results if r.get("error")]
    ttfts = [r["ttft_s"] for r in ok if r.get("ttft_s") is not None]
    tpots = [r["tpot_ms"] for r in ok if r.get("tpot_ms") is not None]
    lats = [r["latency_s"] for r in ok if r.get("latency_s") is not None]
    ctoks = sum(r.get("completion_tokens") or 0 for r in ok)
    ptoks = sum(r.get("prompt_tokens") or 0 for r in ok)
    summary = {
        "concurrency": conc,
        "n_requests": num_requests,
        "n_ok": len(ok),
        "n_err": len(errs),
        "wall_s": round(wall, 2),
        "ttft_s": {"mean": round(sum(ttfts) / len(ttfts), 4) if ttfts else None,
                   "p50": pct(ttfts, 50), "p95": pct(ttfts, 95), "p99": pct(ttfts, 99)},
        "tpot_ms": {"mean": round(sum(tpots) / len(tpots), 3) if tpots else None,
                    "p50": pct(tpots, 50), "p95": pct(tpots, 95), "p99": pct(tpots, 99)},
        "latency_s": {"mean": round(sum(lats) / len(lats), 3) if lats else None,
                      "p50": pct(lats, 50), "p99": pct(lats, 99)},
        "throughput_out_toks": round(ctoks / wall, 2) if wall > 0 else None,
        "throughput_in_toks": round(ptoks / wall, 2) if wall > 0 else None,
        "total_out_toks": ctoks,
        "errors": [e.get("error") for e in errs[:3]],
    }
    return summary, results


async def main_async(args):
    concs = [int(x) for x in args.concurrency.split(",")]
    tiers = [int(x) for x in args.input_tokens.split(",")]
    print(f"[bench] loading tokenizer {args.tokenizer_path} ...", flush=True)
    pools = {n: build_prompt_pool(args.tokenizer_path, n, seed=args.seed) for n in tiers}
    print(f"[bench] prompt pools built: { {n: len(p) for n, p in pools.items()} }", flush=True)

    connector = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(connector=connector) as session:
        # health + warmup
        for w in range(60):
            try:
                async with session.get(f"{args.base_url}/health", timeout=aiohttp.ClientTimeout(total=5)) as r:
                    if r.status == 200:
                        break
            except Exception:
                pass
            await asyncio.sleep(2)
        else:
            sys.exit(f"[bench] server not healthy at {args.base_url}")
        print("[bench] warming up ...", flush=True)
        warm_prompt = pools[tiers[0]][0]
        await one_request(session, args.base_url, args.model, warm_prompt, min(32, args.max_tokens), -1)

        m0 = await fetch_metrics(session, args.base_url)
        all_profiles = []
        per_req_all = {}
        for n in tiers:
            for c in concs:
                num_req = max(args.num_requests, c * 3)
                print(f"[bench] profile input={n}tok conc={c} n={num_req} ...", flush=True)
                summary, recs = await run_profile(session, args.base_url, args.model,
                                                  pools[n], c, args.max_tokens, num_req)
                m1 = await fetch_metrics(session, args.base_url)
                summary["input_tokens"] = n
                summary["metrics_before"] = m0
                summary["metrics_after"] = m1
                all_profiles.append(summary)
                per_req_all[f"in{n}_c{c}"] = recs
                print(f"[bench]   -> ttft_mean={summary['ttft_s']['mean']}s "
                      f"tpot_mean={summary['tpot_ms']['mean']}ms "
                      f"out_tps={summary['throughput_out_toks']} "
                      f"err={summary['n_err']}", flush=True)
                m0 = m1

    out = {
        "tag": args.tag,
        "base_url": args.base_url,
        "model": args.model,
        "tokenizer": args.tokenizer_path,
        "max_tokens": args.max_tokens,
        "seed": args.seed,
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "profiles": all_profiles,
        "per_request": per_req_all,
    }
    with open(args.out, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"[bench] WROTE {args.out}", flush=True)
    print("BENCH-DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", required=True, help="served model name (as in /v1/models)")
    ap.add_argument("--tokenizer", dest="tokenizer_path", required=True, help="local model dir for tokenizer")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--concurrency", default="1,4,8")
    ap.add_argument("--input-tokens", dest="input_tokens", default="200,1000,4000")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--num-requests", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    asyncio.run(main_async(args))