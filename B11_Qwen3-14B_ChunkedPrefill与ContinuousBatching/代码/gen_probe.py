#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gen_probe.py — B06 精度回归探针：固定 20 条中文 prompt × greedy(temp=0)，
输出存 JSON 供 BF16/W8A8/W4A16(AWQ) 三档逐条对照（失败样例 + 推荐档位依据）。

覆盖: 翻译/数学/代码/逻辑/摘要/常识/指令遵循/长文理解 8 类（与 A02/A03 合成集同源风格）。
依赖: 仅标准库 urllib（venv 内可直接跑）。
"""
import argparse
import json
import time
import urllib.request

PROMPTS = [
    "把下面的句子翻译成英文：我今天要去图书馆借几本书。",
    "把下面的句子翻译成英文：昇腾910B是华为研发的人工智能处理器。",
    "计算：39 + 29 = ? 只给答案。",
    "计算：17 × 8 = ? 只给答案。",
    "一个水池，单开进水管6小时注满，单开出水管8小时排空。两管齐开，几小时注满？给出算式和答案。",
    "用Python写一个函数，判断一个整数是否为质数。",
    "用Python写一个函数，返回列表中第二大的数（不允许用sort）。",
    "小明比小红大3岁，小红比小刚小2岁，小刚10岁，小明几岁？给出推理过程。",
    "所有猫都是动物，有些动物会游泳，所以有些猫会游泳。这个推理对吗？为什么？",
    "把这句话改写成更正式的书面语：这个东西不太好使，得换一个新的。",
    "用一句话总结下面这段话的主旨：大规模 MoE 模型通过稀疏激活在保持总参数量巨大的同时，让每个 token 只路由到少数专家，从而在推理时大幅降低计算量。",
    "太阳从哪边升起？只回答方向。",
    "写一封请假条，理由是感冒发烧，请假一天，语气诚恳。",
    "列出三个 improving 你的 Python 代码性能的方法，每个一句话。",
    "解释什么是 KV Cache，为什么它对 LLM 推理很重要，150字以内。",
    "将下列数字排序并只输出结果：34, 7, 19, 102, 58",
    "如果 3 台机器 3 分钟生产 3 个零件，那么 100 台机器 100 分钟生产多少个零件？给出答案和一句话理由。",
    "把『床前明月光，疑是地上霜』翻译成英文，保留诗意。",
    "用户问：如何缓解坐长途火车的疲劳？给出三条建议。",
    "判断正误并纠正：光在空气中的速度比在水中慢。",
]


def chat(base_url, model, prompt, max_tokens=128):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        resp = json.loads(r.read())
    return resp["choices"][0]["message"]["content"], time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = {"tag": args.tag, "model": args.model, "n_prompts": len(PROMPTS), "results": []}
    for i, p in enumerate(PROMPTS):
        try:
            text, lat = chat(args.base_url, args.model, p)
            out["results"].append({"i": i, "prompt": p, "output": text,
                                   "latency_s": round(lat, 2)})
            print(f"[gen {i+1}/{len(PROMPTS)}] {lat:.1f}s {text[:40]!r}", flush=True)
        except Exception as e:
            out["results"].append({"i": i, "prompt": p, "error": repr(e)})
            print(f"[gen {i+1}/{len(PROMPTS)}] ERROR {e!r}", flush=True)
    with open(args.out, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"[gen] WROTE {args.out}", flush=True)


if __name__ == "__main__":
    main()