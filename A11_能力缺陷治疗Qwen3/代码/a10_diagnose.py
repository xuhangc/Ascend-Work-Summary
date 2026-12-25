#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
A10: Qwen3 模型能力缺陷诊断 (Qwen3-0.6B / Qwen3-4B)
在 开/关 thinking 两种模式下, 测试 Gravity / Roman / Equation 三类推理题基线,
自动归类失败模式: loop(复读循环) / truncated(截断无最终答案) / format_violation(指令遵循失败) / wrong_answer(答错)。

用法: python a10_diagnose.py --model Qwen3-0.6B --model_dir /root/work/models/Qwen3-0.6B --out /root/work/results_a10
依赖: pydeps transformers 4.51.3 (Qwen3 原生支持) + torch_npu 2.4 (CANN 8.0.RC3)
"""
import argparse, json, os, re, time
import torch
import torch_npu

# ---------------- 探针集: 3 类 × 20 题, 答案唯一且可自动判分 ----------------
PROBES = []
# --- Equation: 一元一次方程, 整数解 ---
_EQ = [
    ("3x + 7 = 22", 5), ("2(x - 3) = 10", 8), ("5x - 8 = 17", 5), ("4x + 9 = 33", 6),
    ("7x - 14 = 0", 2), ("6x + 5 = 41", 6), ("9x - 3 = 60", 7), ("2x + 15 = 4x - 3", 9),
    ("5(x + 2) = 3x + 24", 7), ("8x - 6 = 3x + 19", 5), ("12 - x = 5", 7), ("x/4 + 3 = 6", 12),
    ("3(x - 1) + 2 = 14", 5), ("10x + 4 = 4x + 52", 8), ("7x + 2 = 2x + 37", 7), ("15 - 2x = 3", 6),
    ("4(x + 3) = 2x + 20", 4), ("6x - 25 = 8x - 45", 10), ("x/3 - 2 = 4", 18), ("9(x - 2) = 6x + 9", 9),
]
for eq, ans in _EQ:
    PROBES.append(dict(
        cat="Equation", q="解方程，求出 x 的值。\n方程：%s\n请先推理，然后在最后一行以「x=数值」的格式给出答案。" % eq,
        expect=str(ans), kind="equation"))
# --- Roman: 罗马数字运算, 答案用罗马数字 ---
_ROM = [
    ("XIV + XXIX", "XLIII"), ("XX + XXX", "L"), ("IX × II", "XVIII"), ("LXXV - XXVIII", "XLVII"),
    ("CD + XC", "CDXC"), ("M - DCC", "CC"), ("XII + XIII", "XXV"), ("XL - XV", "XXV"),
    ("VI × VII", "XLII"), ("L + XL", "XC"), ("XC - XLVII", "XLIII"), ("D - CCL", "CCL"),
    ("III + IV", "VII"), ("VIII × V", "XL"), ("CM + MM", "MMCM"), ("LXXX - LV", "XXV"),
    ("X × IX", "XC"), ("MMD - DCL", "MDCCCL"), ("IV + IX", "XIII"), ("LXV - XLVIII", "XVII"),
]
for expr, ans in _ROM:
    PROBES.append(dict(
        cat="Roman", q="罗马数字运算，结果用罗马数字表示。\n算式：%s\n请先推理，然后在最后一行只输出罗马数字形式的答案。" % expr,
        expect=ans, kind="roman"))
# --- Gravity: 重力/自由落体/竖直上抛, g=10, 数值答案 ---
_GRA = [
    ("一个物体从 45 米高处由静止开始自由下落，落地需要多少秒？", "3"),
    ("一个物体从 80 米高处由静止开始自由下落，落地时的速度是多少 m/s？", "40"),
    ("一个物体从 125 米高处由静止开始自由下落，落地需要多少秒？", "5"),
    ("以 30 m/s 的初速度竖直上抛一个物体，到达最高点需要多少秒？", "3"),
    ("以 20 m/s 的初速度竖直上抛一个物体，能达到的最大高度是多少米？", "20"),
    ("真空中，铁球和羽毛从同一高度同时由静止下落。高度为 20 米，铁球落地需要多少秒？", "2"),
    ("一个物体自由下落了 2 秒，下落了多少米？", "20"),
    ("一个物体自由下落了 3 秒，落地时的速度是多少 m/s？", "30"),
    ("在月球表面重力加速度 g 取 1.6 m/s²，物体从 20 米高处自由下落，落地需要多少秒？", "5"),
    ("一块石头竖直上抛，经过 4 秒到达最高点，初速度是多少 m/s？", "40"),
    ("一个物体从 180 米高处由静止开始自由下落，落地需要多少秒？", "6"),
    ("以 50 m/s 的初速度竖直上抛一个物体，能达到的最大高度是多少米？", "125"),
    ("一个物体自由下落了 1 秒，此时速度是多少 m/s？", "10"),
    ("一个物体自由下落 6 秒后落地（g 取 10 m/s²），开始下落时的高度是多少米？", "180"),
    ("以 10 m/s 的初速度竖直上抛一个物体，到达最高点需要多少秒？", "1"),
    ("一个物体从 5 米高处由静止开始自由下落，落地时的速度是多少 m/s？", "10"),
    ("真空中，一个 5 kg 的铁球和一个 0.5 kg 的木球从同一高度同时自由下落。经过 2 秒时两球的高度差是多少米？", "0"),
    ("以 40 m/s 的初速度竖直上抛一个物体，从抛出到落回手中共经过多少秒？", "8"),
    ("一个物体自由下落了 4 秒，下落了多少米？", "80"),
    ("一个物体从 320 米高处由静止开始自由下落，落地需要多少秒？", "8"),
]
for q, ans in _GRA:
    PROBES.append(dict(
        cat="Gravity", q="重力加速度 g 取 10 m/s²（第9题按题中给定值计算）。\n%s\n请先推理，然后在最后一行只输出数字答案（不带单位）。" % q,
        expect=ans, kind="gravity"))

# ---------------- 答案抽取 ----------------
_ROMAN_RE = re.compile(r"^(M{0,3})(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})$")
def _answer_line(text):
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    if not lines:
        return "", ""
    last = lines[-1]
    for l in reversed(lines):
        m = re.search(r"(?:答案|answer|答)\s*[:：]\s*(.+)", l, re.I)
        if m:
            return m.group(1).strip(), last
    return last, last

def extract(kind, text):
    """返回 (extracted, ok_format)。从最后的『答案:』行或最后一行抽取。"""
    a, last = _answer_line(text)
    scope = a if a else last
    if kind == "equation":
        m = re.findall(r"[xX×]?\s*=\s*(-?\d+(?:\.\d+)?)", scope) or re.findall(r"(-?\d+(?:\.\d+)?)", last)
        if m:
            return m[-1], bool(re.search(r"[xX]\s*=", a or last))
        return "", False
    if kind == "roman":
        s = re.sub(r"[^IVXLCDMivxlcdm]", "", scope).upper()
        if s and _ROMAN_RE.match(s) and s not in ("", "M"):
            return s, (scope.strip().upper() == s or bool(re.search(r"[IVXLCDM]{2,}", scope)))
        # 阿拉伯数字答案 => 格式违规(要求罗马数字)
        if re.search(r"\d", scope):
            return re.search(r"\d+", scope).group(0), False
        return "", False
    if kind == "gravity":
        m = re.findall(r"(-?\d+(?:\.\d+)?)\s*(?:秒|s|S|m/s|m|米)?\s*[。.]?$", scope)
        if not m:
            m = re.findall(r"(-?\d+(?:\.\d+)?)", last)
        if m:
            return m[-1], True
        return "", False
    return "", False

def is_equal(expect, got, kind):
    try:
        if kind == "roman":
            return got.strip().upper() == expect.strip().upper()
        return abs(float(got) - float(expect)) < 0.011
    except Exception:
        return False

# ---------------- 失败模式: 复读循环检测 ----------------
def loop_detected(text, min_len=120):
    """末尾是否存在周期<=40的重复块(重复>=3次) => 陷入loop"""
    if len(text) < min_len:
        return False
    tail = text[-200:]
    for k in range(4, 41):
        if len(tail) < 3 * k:
            continue
        block = tail[-k:]
        reps = 1
        while reps < 6:
            n = k * (reps + 1)
            if n > len(tail):
                break
            if tail[-n:-n + k] == block:
                reps += 1
            else:
                break
        if reps >= 3:
            return True
    return False

# ---------------- 主流程 ----------------
def run_model(model_tag, model_dir, out_dir, device="npu:0"):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    if tok.pad_token is None:  # Qwen3 tokenizer 默认无 pad_token, 批量生成需要
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16, trust_remote_code=True)
    model.to(device).eval()
    results = []
    for thinking in (False, True):
        max_new = 512 if not thinking else 1536
        bs = 12 if "0.6B" in model_tag else 6
        print("[%s thinking=%s] start, %d probes" % (model_tag, thinking, len(PROBES)), flush=True)
        t0 = time.time()
        for bi in range(0, len(PROBES), bs):
            chunk = PROBES[bi:bi + bs]
            prompts = [tok.apply_chat_template([{"role": "user", "content": p["q"]}],
                       tokenize=False, add_generation_prompt=True, enable_thinking=thinking) for p in chunk]
            enc = tok(prompts, return_tensors="pt", padding=True, padding_side="left").to(device)
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                                     pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            gen = out[:, enc["input_ids"].shape[1]:]
            texts = tok.batch_decode(gen, skip_special_tokens=True)
            for p, txt in zip(chunk, texts):
                got, ok_fmt = extract(p["kind"], txt)
                correct = ok_fmt and is_equal(p["expect"], got, p["kind"])
                lp = loop_detected(txt)
                truncated = (len(txt) > 0 and not ok_fmt and not correct and max_new >= 1500
                             and len(tok.encode(txt)) >= max_new - 4)
                if correct:
                    verdict = "correct"
                elif lp:
                    verdict = "loop"
                elif truncated:
                    verdict = "truncated"
                elif not ok_fmt:
                    verdict = "format_violation"
                else:
                    verdict = "wrong_answer"
                results.append(dict(model=model_tag, thinking=thinking, cat=p["cat"],
                                    question=p["q"], expect=p["expect"], extracted=got,
                                    format_ok=ok_fmt, loop=lp, verdict=verdict,
                                    n_out_tokens=len(tok.encode(txt)), out_len=len(txt),
                                    output=txt))
            print("  batch %d/%d done (%.0fs)" % (bi // bs + 1, (len(PROBES) + bs - 1) // bs, time.time() - t0), flush=True)
        print("[%s thinking=%s] done in %.0fs" % (model_tag, thinking, time.time() - t0), flush=True)
    # 保存
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "a10_%s.jsonl" % model_tag.replace(".", "").replace("-", "_"))
    with open(path, "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    # 汇总
    summary = {}
    for r in results:
        key = (r["model"], "on" if r["thinking"] else "off", r["cat"])
        s = summary.setdefault("|".join(key), dict(n=0, correct=0, loop=0, truncated=0, format_violation=0, wrong_answer=0))
        s["n"] += 1
        s[r["verdict"]] += 1
    for k, v in sorted(summary.items()):
        v["acc"] = round(v["correct"] / max(1, v["n"]), 3)
    spath = os.path.join(out_dir, "a10_%s_summary.json" % model_tag.replace(".", "").replace("-", "_"))
    with open(spath, "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1), flush=True)
    print("SAVED", path, spath, flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="如 Qwen3-0.6B")
    ap.add_argument("--model_dir", default="/root/work/models")
    ap.add_argument("--out", default="/root/work/results_a10")
    ap.add_argument("--device", default="npu:0")
    args = ap.parse_args()
    _dev = str(args.device)
    torch.npu.set_device(int(_dev.split(":")[-1]) if ":" in _dev else int(_dev))
    run_model(args.model, os.path.join(args.model_dir, args.model), args.out, args.device)
    print("A10-RUN-DONE", args.model, flush=True)
