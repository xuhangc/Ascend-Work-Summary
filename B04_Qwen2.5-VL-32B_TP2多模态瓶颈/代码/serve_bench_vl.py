#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""serve_bench_vl.py — Qwen2.5-VL 多模态服务化压测 harness (B07/B04 共用).

与 serve_bench.py 同族 (profiles x 并发网格、TTFT/TPOT/分位/吞吐、per_request 明细、
--out JSON), 区别:
  - 走 /v1/chat/completions (多模态), 图像用 base64 data URL 内嵌 image_url。
  - profiles: text2000 (纯文本 ~2000 token, tokenizer 精确构造, 同 serve_bench.py)
              img512  (512x512 PIL 合成图 + 短文本提问)
              img1024 (1024x1024 PIL 合成图 + 短文本提问)
  - 合成图确定性 (seed 固定): 渐变背景 + 几何形状 + 大号文字标签, 便于模型产出非空回答。
  - HTTP 用纯 stdlib urllib + ThreadPoolExecutor (不依赖 aiohttp/requests);
    opener 用空 ProxyHandler, 强制绕过平台代理 (127.0.0.1 经代理会 403, 同 serve_lib 修复)。
  - usage.prompt_tokens 含视觉 token: 图像 profile 记录 vision_tokens
    = prompt_tokens - 文本提问 token 数 (tokenizer 实测); 缺 usage 时为 null。
    纯文本 profile vision_tokens 恒为 null。
  - TTFT 归因方法学 (B04): API 层无视觉编码分段计时。归因口径 = 同 prompt_tokens 量级
    下「图像请求 TTFT - 纯文本请求 TTFT」≈ 视觉塔编码 + 视觉 token 额外 prefill 开销。
    该差值是近似归因, 需结合 vision_tokens 实测值与引擎日志, 不得直接当作视觉编码耗时。
    (所有"预期/归因"表述均为待实测。)

Usage:
  python serve_bench_vl.py --base-url http://127.0.0.1:8000 --model qwen25vl-7b \
      --tokenizer /root/work/models/Qwen2.5-VL-7B --tag b07_tp1_img512 \
      --profiles img512 --concurrency 1,4,8 --max-tokens 128 \
      --num-requests 24 --out /root/work/results_serving/b07_tp1_img512.json

  # 本地图像单测 (不发任何网络请求, 只生成 PNG):
  python serve_bench_vl.py --selftest-images /tmp/vl_selftest --image-sizes 512,1024

依赖: PIL (合成图), transformers (tokenizer, 仅构造 prompt / 估算提问 token 数, 惰性加载)。
"""
import argparse
import base64
import io
import json
import random
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

# ---------------------------------------------------------------- 工具函数
def pct(vals, p):
    if not vals:
        return None
    s = sorted(vals)
    k = min(len(s) - 1, max(0, int(round(p / 100.0 * (len(s) - 1)))))
    return s[k]


def _stats(vals):
    if not vals:
        return None
    return {"mean": round(sum(vals) / len(vals), 4),
            "p50": pct(vals, 50), "p95": pct(vals, 95), "p99": pct(vals, 99)}


# ---------------------------------------------------------------- tokenizer / 文本 prompt 池
def load_tokenizer(tokenizer_path):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)


def build_prompt_pool(tok, n_tokens, seed=42):
    """用模型 tokenizer 精确构造 n_tokens 长度的 prompt 文本池 (同 serve_bench.py 口径)。"""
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


# ---------------------------------------------------------------- 合成图像 (确定性, 纯 PIL)
_PALETTES = [
    ((24, 48, 96), (200, 120, 32)),      # 深蓝 -> 琥珀
    ((16, 90, 70), (220, 210, 120)),     # 深绿 -> 浅黄
    ((96, 24, 64), (230, 120, 90)),      # 深紫 -> 珊瑚
    ((20, 60, 110), (140, 200, 230)),    # 深蓝 -> 天蓝
]


def _lerp_color(c1, c2, t):
    return tuple(int(round(a + (b - a) * t)) for a, b in zip(c1, c2))


def make_synthetic_image(size, seed=42):
    """生成一张确定性合成图: 渐变背景 + 几何形状 + 大号文字标签 (纯 PIL, 无网络)。

    同一 (size, seed) 恒定产出同一张图。返回 PIL Image (RGB)。
    """
    from PIL import Image, ImageDraw, ImageFont

    rng = random.Random(seed * 1000 + size)
    c_top, c_bot = _PALETTES[rng.randrange(len(_PALETTES))]
    img = Image.new("RGB", (size, size), c_top)
    draw = ImageDraw.Draw(img)
    # 纵向渐变背景 (逐行绘制, 1024 行足够快)
    for y in range(size):
        draw.line([(0, y), (size, y)], fill=_lerp_color(c_top, c_bot, y / max(1, size - 1)))
    # 几何形状: 圆 / 矩形 / 三角 / 粗线, 位置与颜色由 seed 决定
    shape_colors = [(255, 255, 255), (255, 220, 60), (80, 220, 160),
                    (255, 120, 120), (120, 180, 255)]
    for _ in range(4):
        r = rng.randint(size // 8, size // 3)
        cx, cy = rng.randint(r, size - r), rng.randint(r, size - r)
        draw.ellipse([cx - r, cy - r, cx + r, cy + r],
                     fill=rng.choice(shape_colors), outline=(0, 0, 0), width=max(2, size // 256))
    for _ in range(3):
        w, h = rng.randint(size // 6, size // 3), rng.randint(size // 6, size // 3)
        x, y = rng.randint(0, size - w), rng.randint(0, size - h)
        draw.rectangle([x, y, x + w, y + h], fill=rng.choice(shape_colors),
                       outline=(0, 0, 0), width=max(2, size // 256))
    pts = [(rng.randint(0, size), rng.randint(0, size)) for _ in range(3)]
    draw.polygon(pts, fill=rng.choice(shape_colors), outline=(0, 0, 0))
    for _ in range(3):
        draw.line([(rng.randint(0, size), rng.randint(0, size)),
                   (rng.randint(0, size), rng.randint(0, size))],
                  fill=(255, 255, 255), width=max(3, size // 128))
    # 大号文字标签 (居中, 带描边加粗): 让模型有明确可读内容, 产出非空回答
    label = f"VL-BENCH {size}"
    sub = "SYNTHETIC IMAGE"
    try:
        font_big = ImageFont.load_default(size=max(28, size // 7))
        font_small = ImageFont.load_default(size=max(16, size // 14))
    except TypeError:  # 老版本 Pillow: load_default 不接受 size
        font_big = ImageFont.load_default()
        font_small = ImageFont.load_default()
    for text, font, y_off in ((label, font_big, -size // 8), (sub, font_small, size // 6)):
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        x0, y0 = (size - tw) // 2 - bbox[0], (size - th) // 2 - bbox[1] + y_off
        draw.text((x0, y0), text, font=font, fill=(255, 255, 255),
                  stroke_width=max(2, size // 128), stroke_fill=(0, 0, 0))
    # 边框
    draw.rectangle([0, 0, size - 1, size - 1], outline=(255, 255, 255), width=max(3, size // 128))
    return img


def image_to_data_url(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


_IMAGE_QUESTIONS = [
    "请描述这张图片的内容，并指出图中大号文字写的是什么？",
    "这张合成图片里有哪些几何形状？图中醒目的文字是什么？",
    "请用一句话概括这张图片的主要视觉元素，并读出图中的大号文字。",
    "图片背景是什么渐变？请列出你看到的图形和文字。",
]


def make_image_messages_pool(size, seed=42):
    """同一尺寸生成一张确定性合成图, 配 4 个提问变体 (轮询使用)。"""
    data_url = image_to_data_url(make_synthetic_image(size, seed=seed))
    pool = []
    for q in _IMAGE_QUESTIONS:
        pool.append([{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": data_url}},
            {"type": "text", "text": q}]}])
    return pool


# ---------------------------------------------------------------- HTTP (urllib, 绕过代理)
def make_opener():
    # 空 ProxyHandler: 强制不走 http_proxy/https_proxy (127.0.0.1 经代理会 403)
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def http_get(opener, url, timeout=10):
    with opener.open(url, timeout=timeout) as resp:
        return resp.status, resp.read().decode("utf-8", "replace")


def parse_metrics(text):
    """从 Prometheus 文本里抽取关键 gauge (同 serve_bench.py)。"""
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
                    out[k] = float(line.rsplit(" ", 1)[-1])
                except ValueError:
                    pass
    return out


def fetch_metrics(opener, base_url):
    try:
        status, text = http_get(opener, f"{base_url}/metrics", timeout=10)
        if status == 200:
            return parse_metrics(text)
    except Exception:
        pass
    return {}


def wait_healthy(opener, base_url, tries=60, interval=2):
    for _ in range(tries):
        try:
            status, _ = http_get(opener, f"{base_url}/health", timeout=5)
            if status == 200:
                return True
        except Exception:
            pass
        time.sleep(interval)
    return False


# ---------------------------------------------------------------- 单请求 (SSE 流式)
def one_request(opener, base_url, model, messages, max_tokens, req_id,
                is_image=False, text_token_estimate=None):
    """发一个 /v1/chat/completions 流式请求, 测 TTFT / TPOT / usage。

    text_token_estimate: 图像 profile 时为提问文本的 tokenizer token 数 (用于
    拆出 vision_tokens = prompt_tokens - text_token_estimate); 为 None 时
    图像 profile 的 vision_tokens 回退为 prompt_tokens 本身 (含文本, 需在报告中注明)。
    """
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    rec = {"req": req_id, "error": None, "vision_tokens": None}
    t0 = time.perf_counter()
    ttft = None
    n_chunk = 0
    last_t = None
    completion_tokens = None
    prompt_tokens = None
    try:
        req = urllib.request.Request(
            f"{base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST")
        with opener.open(req, timeout=600) as resp:
            if resp.status != 200:
                rec["error"] = f"HTTP {resp.status}: {resp.read()[:300].decode('utf-8', 'replace')}"
                return rec
            while True:
                raw = resp.readline()
                if not raw:
                    break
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
                delta = choices[0].get("delta") or {}
                txt = delta.get("content")
                if txt:
                    now = time.perf_counter()
                    if ttft is None:
                        ttft = now - t0
                    n_chunk += 1
                    last_t = now
    except urllib.error.HTTPError as e:
        try:
            body = e.read()[:300].decode("utf-8", "replace")
        except Exception:
            body = ""
        rec["error"] = f"HTTP {e.code}: {body}"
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
    if is_image and prompt_tokens is not None:
        if text_token_estimate is not None:
            rec["vision_tokens"] = max(0, prompt_tokens - text_token_estimate)
        else:
            rec["vision_tokens"] = prompt_tokens  # 回退: 含文本 token, 见 docstring
    if ttft is not None and last_t is not None and completion_tokens and completion_tokens > 1:
        rec["tpot_ms"] = round((last_t - (t0 + ttft)) / (completion_tokens - 1) * 1000, 3)
    elif ttft is not None and n_chunk > 1 and last_t is not None:
        rec["tpot_ms"] = round((last_t - (t0 + ttft)) / (n_chunk - 1) * 1000, 3)
    else:
        rec["tpot_ms"] = None
    return rec


# ---------------------------------------------------------------- profile 运行 (线程池并发)
def run_profile(opener, base_url, model, profile, messages_pool, conc,
                max_tokens, num_requests, is_image=False, text_token_estimate=None):
    def worker(i):
        return one_request(opener, base_url, model, messages_pool[i % len(messages_pool)],
                           max_tokens, i, is_image=is_image,
                           text_token_estimate=text_token_estimate)
    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=conc) as ex:
        results = list(ex.map(worker, range(num_requests)))
    wall = time.perf_counter() - t_start

    ok = [r for r in results if not r.get("error")]
    errs = [r for r in results if r.get("error")]
    ttfts = [r["ttft_s"] for r in ok if r.get("ttft_s") is not None]
    tpots = [r["tpot_ms"] for r in ok if r.get("tpot_ms") is not None]
    lats = [r["latency_s"] for r in ok if r.get("latency_s") is not None]
    ctoks = sum(r.get("completion_tokens") or 0 for r in ok)
    ptoks = sum(r.get("prompt_tokens") or 0 for r in ok)
    vision = [r.get("vision_tokens") for r in ok if r.get("vision_tokens") is not None]
    summary = {
        "profile": profile,
        "kind": "image" if is_image else "text",
        "concurrency": conc,
        "n_requests": num_requests,
        "n_ok": len(ok),
        "n_err": len(errs),
        "wall_s": round(wall, 2),
        "ttft_s": _stats(ttfts),
        "tpot_ms": _stats(tpots),
        "latency_s": _stats(lats),
        "throughput_out_toks": round(ctoks / wall, 2) if wall > 0 else None,
        "throughput_in_toks": round(ptoks / wall, 2) if wall > 0 else None,
        "total_out_toks": ctoks,
        "prompt_tokens_mean": round(sum(r.get("prompt_tokens") or 0 for r in ok) / len(ok), 1)
        if ok and any(r.get("prompt_tokens") is not None for r in ok) else None,
        # 图像 profile: 含视觉 token 的 prompt_tokens 拆分 (缺 usage 时为 null)
        "vision_tokens": _stats(vision) if vision else None,
        "errors": [e.get("error") for e in errs[:3]],
    }
    return summary, results


# ---------------------------------------------------------------- profile 解析
def parse_profiles(spec, default_text_tokens):
    """'text2000,img512,img1024' -> [(name, kind, size_or_n_tokens), ...]"""
    out = []
    for part in spec.split(","):
        p = part.strip()
        if not p:
            continue
        if p.startswith("text"):
            n = int(p[4:]) if len(p) > 4 and p[4:].isdigit() else default_text_tokens
            out.append((f"text{n}", "text", n))
        elif p.startswith("img"):
            if len(p) <= 3 or not p[3:].isdigit():
                raise ValueError(f"bad image profile: {p!r} (use img512 / img1024)")
            out.append((f"img{p[3:]}", "image", int(p[3:])))
        else:
            raise ValueError(f"unknown profile: {p!r} (use text<N> / img<N>)")
    if not out:
        raise ValueError("no profiles given")
    return out


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    # --model/--tokenizer/--tag/--out 仅压测模式必填; --selftest-images 模式不需要
    ap.add_argument("--model", help="served model name (as in /v1/models)")
    ap.add_argument("--tokenizer", dest="tokenizer_path",
                    help="local model dir for tokenizer")
    ap.add_argument("--tag")
    ap.add_argument("--profiles", default="text2000,img512,img1024",
                    help="comma list: text<N> / img<N>, e.g. text2000,img512,img1024")
    ap.add_argument("--text-tokens", type=int, default=2000, help="bare 'text' profile 的目标 token 数")
    ap.add_argument("--image-sizes", default="512,1024", help="合成图尺寸白名单 (仅校验/提示用)")
    ap.add_argument("--concurrency", default="1,4,8")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--num-requests", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out")
    ap.add_argument("--selftest-images", default=None, metavar="DIR",
                    help="只生成合成图存到 DIR 并退出 (本地单测, 不发任何网络请求)")
    args = ap.parse_args()

    # ---- 本地图像单测: 不加载 tokenizer, 不发网络请求
    if args.selftest_images:
        import os
        os.makedirs(args.selftest_images, exist_ok=True)
        for s in [int(x) for x in args.image_sizes.split(",") if x.strip()]:
            img = make_synthetic_image(s, seed=args.seed)
            path = f"{args.selftest_images}/synthetic_{s}.png"
            img.save(path)
            extrema = img.convert("L").getextrema()  # (min, max) 灰度极值: 非空白图 max>min
            print(f"[selftest] {path} size={img.size} mode={img.mode} "
                  f"gray_extrema={extrema} non_blank={extrema[1] > extrema[0]}")
        print("SELFTEST-DONE")
        return

    missing = [n for n, v in (("--model", args.model), ("--tokenizer", args.tokenizer_path),
                              ("--tag", args.tag), ("--out", args.out)) if not v]
    if missing:
        ap.error(f"required for bench mode (not --selftest-images): {', '.join(missing)}")

    concs = [int(x) for x in args.concurrency.split(",")]
    image_sizes = [int(x) for x in args.image_sizes.split(",") if x.strip()]
    profiles = parse_profiles(args.profiles, args.text_tokens)
    for name, kind, val in profiles:
        if kind == "image" and val not in image_sizes:
            print(f"[bench] WARN profile {name}: size {val} not in --image-sizes "
                  f"{image_sizes}, still generating", flush=True)

    need_tokenizer = any(k == "text" for _, k, _ in profiles) or True  # 图像提问 token 估算也要 tokenizer
    tok = None
    if need_tokenizer:
        print(f"[bench] loading tokenizer {args.tokenizer_path} ...", flush=True)
        try:
            tok = load_tokenizer(args.tokenizer_path)
        except Exception as e:
            print(f"[bench] WARN tokenizer load failed ({e!r}); "
                  f"image vision_tokens will fall back to prompt_tokens", flush=True)

    # 预构造各 profile 的 messages 池
    pools = {}   # name -> (messages_pool, is_image, text_token_estimate)
    for name, kind, val in profiles:
        if kind == "text":
            if tok is None:
                sys.exit(f"[bench] text profile {name} requires a working tokenizer")
            texts = build_prompt_pool(tok, val, seed=args.seed)
            pools[name] = ([[{"role": "user", "content": t}] for t in texts], False, None)
            print(f"[bench] pool {name}: {len(texts)} prompts x ~{val} tok", flush=True)
        else:
            msgs = make_image_messages_pool(val, seed=args.seed)
            est = None
            if tok is not None:
                # 用第一个提问估算文本 token 数 (4 个提问长度相近; 误差只影响 vision_tokens 拆分)
                est = len(tok(_IMAGE_QUESTIONS[0], add_special_tokens=False)["input_ids"])
            pools[name] = (msgs, True, est)
            print(f"[bench] pool {name}: {len(msgs)} question variants, "
                  f"question_text_tokens~{est}", flush=True)

    opener = make_opener()
    if not wait_healthy(opener, args.base_url):
        sys.exit(f"[bench] server not healthy at {args.base_url}")
    print("[bench] warming up ...", flush=True)
    first_name = profiles[0][0]
    first_pool, first_img, first_est = pools[first_name]
    one_request(opener, args.base_url, args.model, first_pool[0],
                min(16, args.max_tokens), -1, is_image=first_img, text_token_estimate=first_est)

    m0 = fetch_metrics(opener, args.base_url)
    all_profiles = []
    per_req_all = {}
    for name, _kind, val in profiles:
        messages_pool, is_image, est = pools[name]
        for c in concs:
            num_req = max(args.num_requests, c * 3)
            print(f"[bench] profile {name} conc={c} n={num_req} ...", flush=True)
            summary, recs = run_profile(opener, args.base_url, args.model, name,
                                        messages_pool, c, args.max_tokens, num_req,
                                        is_image=is_image, text_token_estimate=est)
            m1 = fetch_metrics(opener, args.base_url)
            summary["image_size"] = val if is_image else None
            summary["input_tokens"] = val if not is_image else None
            summary["metrics_before"] = m0
            summary["metrics_after"] = m1
            all_profiles.append(summary)
            per_req_all[f"{name}_c{c}"] = recs
            print(f"[bench]   -> ttft_mean={summary['ttft_s']['mean'] if summary['ttft_s'] else None}s "
                  f"tpot_mean={summary['tpot_ms']['mean'] if summary['tpot_ms'] else None}ms "
                  f"out_tps={summary['throughput_out_toks']} err={summary['n_err']}", flush=True)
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
        # 多模态附加字段 (与 serve_bench.py 同族, 额外注明)
        "vl_extras": {
            "profiles_requested": [p[0] for p in profiles],
            "image_sizes": image_sizes,
            "text_tokens_default": args.text_tokens,
            "vision_tokens_note": "图像 profile: vision_tokens = usage.prompt_tokens "
                                  "- 提问文本 token 数 (tokenizer 估算); usage 缺失时为 null。",
            "ttft_attribution_note": "API 无视觉编码分段计时; 图像 vs 纯文本 TTFT 差为"
                                     "视觉塔编码+额外 prefill 的近似归因, 待实测验证。",
        },
    }
    with open(args.out, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"[bench] WROTE {args.out}", flush=True)
    print("BENCH-DONE", flush=True)


if __name__ == "__main__":
    main()
