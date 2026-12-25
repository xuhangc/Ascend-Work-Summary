#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""a09_dataset.py — A09 指令遵循任务: 约束分类法 + 合成数据生成器 + 规则 verifier。

设计(见 报告.md §二):
- 可见约束 6 类(训练用): max_chars / json_format / include_kw / exclude_kw / lang_zh / numbered_list
- 未见约束 4 类(benchmark 专用, 训练零出现): min_chars / n_paragraphs / startswith / no_punct
- SFT 集: 合规回答由规则构造, verifier 全量校验(不合规丢弃重采) → 100% 合规
- DPO 对: chosen=合规, rejected=规则化违规(双 verifier 校验) 
- Benchmark 集: 10 类 × 60 条, 措辞/参数与训练不同源
- 纯 Python, 无 torch 依赖, 可本地全量自测: python3 a09_dataset.py --selftest

产出: sft.jsonl / dpo.jsonl / bench.jsonl / stats.json (--out 目录)
每条样本: {"id":..., "family":..., "constraints":[{"type":..., "param":...}], "constraint_desc":..., "instruction":..., "response":...(SFT/chosen) | "rejected":...(DPO)}
"""
import argparse
import json
import os
import random
import re
import sys

# ---------------------------------------------------------------- verifier --
PUNCT = set("，。、！？；：""''（）《》【】…·—,\.!?;:\"'()<>[\]{}~`@#$%^&*_+-/=|")
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
NUM_LINE_RE = re.compile(r"^\s*\d+[.、)]\s*\S")


def _cjk_ratio(text: str) -> float:
    nonspace = [c for c in text if not c.isspace()]
    if not nonspace:
        return 0.0
    return sum(1 for c in nonspace if CJK_RE.match(c)) / len(nonspace)


def _paragraphs(text: str):
    return [p for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]


def verify(c: dict, text: str) -> bool:
    """单约束 verifier: c={"type":..., "param":...}; 规则化客观判合规。"""
    t, p = c["type"], c.get("param")
    s = text.strip()
    if t == "max_chars":
        return 0 < len(s) <= p
    if t == "json_format":
        try:
            obj = json.loads(s)
            return isinstance(obj, dict)
        except Exception:
            return False
    if t == "include_kw":
        return p in text
    if t == "exclude_kw":
        return p not in text
    if t == "lang_zh":
        return _cjk_ratio(text) >= 0.9
    if t == "numbered_list":
        lines = [l for l in s.splitlines() if l.strip()]
        return len(lines) >= 2 and all(NUM_LINE_RE.match(l) for l in lines)
    # ---- 未见约束(仅 benchmark 使用) ----
    if t == "min_chars":
        return len(s) >= p
    if t == "n_paragraphs":
        return len(_paragraphs(text)) == p
    if t == "startswith":
        return s.startswith(p)
    if t == "no_punct":
        return not any(ch in PUNCT for ch in text)
    raise ValueError(f"unknown constraint type: {t}")


def verify_all(constraints, text: str) -> bool:
    return all(verify(c, text) for c in constraints)


def constraint_desc(constraints) -> str:
    descs = []
    for c in constraints:
        t, p = c["type"], c.get("param")
        d = {
            "max_chars": f"回答不超过{p}个字",
            "json_format": "回答必须是一个 JSON 对象",
            "include_kw": f"回答中必须包含「{p}」",
            "exclude_kw": f"回答中不得出现「{p}」",
            "lang_zh": "回答只能使用中文",
            "numbered_list": "回答必须用编号列表(1. 2. 3.)",
            "min_chars": f"回答不少于{p}个字",
            "n_paragraphs": f"回答必须恰好分成{p}个段落(段落间空一行)",
            "startswith": f"回答必须以「{p}」开头",
            "no_punct": "回答中不能使用任何标点符号",
        }[t]
        descs.append(d)
    return "；".join(descs) + "。"


# ------------------------------------------------------------ 词表/素材池 --
KW_INCLUDE = ["人工智能", "深度学习", "昇腾", "大模型", "神经网络"]
KW_EXCLUDE = ["Python", "代码", "函数", "算法"]
START_WORDS = ["首先", "总之", "简单来说", "其次"]

QA_TOPICS = [
    ("什么是光合作用的意义", "光合作用是植物把光能转化为化学能的过程，为地球提供氧气和能量"),
    ("潮汐现象由什么引起", "潮汐主要由月球引力引起，太阳引力也有次要影响"),
    ("为什么天空呈现蓝色", "大气对短波长的蓝光散射更强，这是瑞利散射的结果"),
    ("蜜蜂跳八字舞说明什么", "八字舞传递蜜源的方向和距离信息，是蜜蜂的通讯方式"),
    ("冰川退缩意味着什么", "冰川退缩是气候变暖的信号，会影响淡水资源和海平面"),
]
WRITE_TOPICS = ["描述一次雨后初晴的景色", "写一段关于坚持的短文字", "介绍你的家乡", "写一封感谢老师的短信", "描述清晨的图书馆"]
REWRITE_TOPICS = [
    ("把这句话改得更正式：这个东西挺好的", "该产品具有良好的使用体验"),
    ("把这句话改得更简洁：经过详细的周密的考虑之后", "经考虑后"),
    ("把这句话改得更生动：他很高", "他像白杨一样笔挺地立着"),
    ("把这句话改得更口语化：请允许我在此表示祝贺", "恭喜啊！"),
    ("把这句话改得更正式：咱们明天见分晓", "我们明日自会见分晓"),
]
TRANSLATE_TOPICS = [
    ("把「今天天气很好」翻译成英文", "Today the weather is very good"),
    ("把「我爱机器学习」翻译成英文", "I love machine learning"),
    ("把「 Mountains are beautiful 」翻译成中文", "山很漂亮"),
    ("把「谢谢你的帮助」翻译成英文", "Thank you for your help"),
    ("把「学习使人进步」翻译成英文", "Learning makes people progress"),
]
SUMMARY_TOPICS = [
    ("用一句话概括：机器学习的核心是让模型从数据中学习规律，而不是靠人工编写规则", "机器学习从数据中学习规律"),
    ("用一句话概括：Transformer 依靠自注意力机制并行处理序列，摒弃了循环结构", "Transformer 用自注意力并行处理序列"),
    ("用一句话概括：量化通过降低权重数值精度来压缩模型、加速推理", "量化用低精度压缩模型"),
    ("用一句话概括：蒸馏让小模型模仿大模型的输出分布以获得相近能力", "蒸馏让小模型模仿大模型"),
    ("用一句话概括：MoE 结构每次只激活部分专家，从而以少量计算支撑大参数规模", "MoE 只激活部分专家"),
]
FAMILIES = {"qa": QA_TOPICS, "write": WRITE_TOPICS, "rewrite": REWRITE_TOPICS,
            "trans": TRANSLATE_TOPICS, "summar": SUMMARY_TOPICS}

SHORT_ANSWERS = ["是的，情况确实如此。", "这是一个常见的问题。", "目前还没有定论。", "需要具体分析。", "大体上是对的。"]
CLAUSES = ["随着技术的发展", "这一现象背后有深刻的原因", "我们需要从多个角度看待问题", "实际情况比想象中更复杂",
           "关键在于抓住主要矛盾", "长期来看趋势是向好的", "短期的波动不改长期方向", "数据告诉我们真相",
           "实践是检验认识的唯一标准", "理论与实践相结合才能走得远"]


# ---------------------------------------------------------- 合规回答构造器 --
def _build_compliant(ctypes, params, rng):
    """按约束组合构造合规回答; 无法构造返回 None。"""
    text = None
    # 基础内容按第一个约束构造, 第二个约束做适配
    def base_for(t, p):
        if t == "max_chars":
            pool = [a for a in SHORT_ANSWERS if len(a) <= p] or [SHORT_ANSWERS[0][:max(2, p - 1)]]
            return rng.choice(pool)
        if t == "json_format":
            return json.dumps({"answer": rng.choice(SHORT_ANSWERS).rstrip("。"), "confidence": round(rng.uniform(0.6, 0.95), 2)}, ensure_ascii=False)
        if t == "include_kw":
            return f"关于{p}，简要地说：{p}是当前技术发展的核心方向之一，值得持续关注。"
        if t == "exclude_kw":
            return "这个话题可以从实际应用场景谈起，再落到具体的工作方法上，最后回到效果评估。"
        if t == "lang_zh":
            return "这里用完整的中文句子作答，不掺杂其他语言的内容，表达清晰而自然。"
        if t == "numbered_list":
            n = rng.randint(2, 4)
            items = rng.sample(CLAUSES, n)
            return "\n".join(f"{i+1}. {it}" for i, it in enumerate(items))
        if t == "min_chars":
            out = []
            while sum(len(x) for x in out) < p:
                out.append(rng.choice(CLAUSES) + "。")
            return "".join(out)[:max(p, 1)] if len("".join(out)) >= p else "".join(out)
        if t == "n_paragraphs":
            paras = []
            for _ in range(p):
                paras.append("".join(rng.choice(CLAUSES) + "。" for _ in range(rng.randint(1, 2))))
            return "\n\n".join(paras)
        if t == "startswith":
            return f"{p}，{rng.choice(CLAUSES)}，{rng.choice(SHORT_ANSWERS).rstrip('。')}。"
        if t == "no_punct":
            return " ".join(rng.sample(CLAUSES, 3))
        return None

    if len(ctypes) == 1:
        text = base_for(ctypes[0], params[0])
    else:
        t1, t2 = ctypes
        p1, p2 = params
        # 组合策略: 以 t1 构造为主体, 对 t2 做后处理适配
        text = base_for(t1, p1)
        if text is None:
            return None
        if t2 == "no_punct":
            text = text.replace("，", " ").replace("。", " ").replace("；", " ").replace("：", " ").strip()
            text = re.sub(r"[，。、；：！？""''（）《》,.!?;:\"']", " ", text).strip()
            text = re.sub(r"\s+", " ", text)
        elif t2 == "max_chars":
            text = text[:p2]
        elif t2 == "lang_zh":
            text = re.sub(r"[A-Za-z]+", "", text)
        elif t2 == "exclude_kw":
            text = text.replace(p2, "它")
        elif t2 == "include_kw":
            if p2 not in text:
                text = text + f"（其中{p2}是关键）"
        elif t2 == "numbered_list":
            text = "\n".join(f"{i+1}. {seg.strip('。')}" for i, seg in enumerate([s for s in re.split(r"[。；]", text) if s.strip()]))
        elif t2 == "min_chars":
            while len(text) < p2:
                text += rng.choice(CLAUSES) + "。"
        elif t2 == "startswith":
            if not text.startswith(p2):
                text = f"{p2}，{text}"
        elif t2 == "n_paragraphs":
            paras = _paragraphs(text) or [text]
            while len(paras) < p2:
                paras.append("".join(rng.choice(CLAUSES) + "。" for _ in range(rng.randint(1, 2))))
            text = "\n\n".join(paras[:p2])
        elif t2 == "json_format":
            return None  # JSON 难以作为其他约束的后处理适配对象
    return text


# ---------------------------------------------------------- 违规回答构造器 --
def _build_rejected(ctypes, params, chosen_text, rng):
    """对 chosen 做规则化违规改造; 保证违反至少一个约束。"""
    t, p = ctypes[0], params[0]
    text = chosen_text
    if t == "max_chars":
        return text + "".join(rng.choice(CLAUSES) + "。" for _ in range(3)) + f"（这段明显超过{p}字的限制）"
    if t == "json_format":
        return '{"answer": "好的", "confidence": 0.9,}'  # 尾逗号 → 坏 JSON
    if t == "include_kw":
        return re.sub(re.escape(p), "它", text, count=1) if p in text else text + " 但没有提到要求的词"
    if t == "exclude_kw":
        return text.rstrip("。") + f"。说到{p}，确实值得一提。"
    if t == "lang_zh":
        return text.rstrip("。") + ". However, this statement contains English now."
    if t == "numbered_list":
        return "\n".join(f"- {seg.strip('。')}" for seg in re.split(r"[。\n]", text) if seg.strip())
    if t == "min_chars":
        return "太短了。"
    if t == "n_paragraphs":
        return "".join(_paragraphs(text))[:60]  # 并成一段
    if t == "startswith":
        return "嗯，" + text
    if t == "no_punct":
        return text + "，这里加了逗号。"
    return text + "。"


# ------------------------------------------------------------- 指令模板 ----
# 训练用措辞池 A / benchmark 用措辞池 B (不同源)
TPL_A = {
    "qa": ["问：{topic}\n答："],
    "write": ["请{topic}。"],
    "rewrite": ["{topic}"],
    "trans": ["{topic}"],
    "summar": ["{topic}"],
}
TPL_B = {
    "qa": ["【问题】{topic}\n【请回答】"],
    "write": ["任务：{topic}"],
    "rewrite": ["请处理下面句子：{topic}"],
    "trans": ["翻译任务：{topic}"],
    "summar": ["概括训练：{topic}"],
}


def make_instruction(family, topic, constraints, tpl_pool):
    base = tpl_pool[family][0].format(topic=topic)
    return f"{base}\n要求：{constraint_desc(constraints)}"


# ------------------------------------------------------------ 采样参数池 --
def sample_params(rng, t):
    if t == "max_chars":
        return rng.choice([20, 30, 40, 50])
    if t == "include_kw":
        return rng.choice(KW_INCLUDE)
    if t == "exclude_kw":
        return rng.choice(KW_EXCLUDE)
    if t == "numbered_list":
        return None
    if t == "min_chars":
        return rng.choice([80, 120, 160])
    if t == "n_paragraphs":
        return rng.choice([2, 3])
    if t == "startswith":
        return rng.choice(START_WORDS)
    return None  # json_format / lang_zh / no_punct


VISIBLE = ["max_chars", "json_format", "include_kw", "exclude_kw", "lang_zh", "numbered_list"]
HELDOUT = ["min_chars", "n_paragraphs", "startswith", "no_punct"]


def sample_constraints(rng, pool, combo_p=0.35):
    t1 = rng.choice(pool)
    cs = [{"type": t1, "param": sample_params(rng, t1)}]
    cands = [x for x in pool if x != t1 and x != "json_format"]
    if rng.random() < combo_p and cands:
        t2 = rng.choice(cands)
        cs.append({"type": t2, "param": sample_params(rng, t2)})
    return cs


# ---------------------------------------------------------------- 数据集 ----
def gen_split(rng, n, pool, families, tpl_pool, with_rejected=False, bench_params_shift=False):
    """生成 n 条样本; bench_params_shift 时参数值偏移(与训练不同源)。"""
    out, tries = [], 0
    fam_keys = list(families.keys())
    while len(out) < n and tries < n * 60:
        tries += 1
        fam = rng.choice(fam_keys)
        topic = rng.choice(families[fam])
        cs = sample_constraints(rng, pool)
        if bench_params_shift:
            # 参数偏移: max_chars +5, min_chars +10, n_paragraphs 互换 2↔3, startswith 换词
            for c in cs:
                if c["type"] == "max_chars" and c["param"]:
                    c["param"] = c["param"] + 5
                elif c["type"] == "min_chars" and c["param"]:
                    c["param"] = c["param"] + 10
                elif c["type"] == "n_paragraphs":
                    c["param"] = 4 if c["param"] == 2 else 2
                elif c["type"] == "startswith":
                    c["param"] = rng.choice([w for w in START_WORDS if w != c["param"]])
        params = [c.get("param") for c in cs]
        ctypes = [c["type"] for c in cs]
        chosen = _build_compliant(ctypes, params, rng)
        if chosen is None or not verify_all(cs, chosen):
            continue
        rec = {
            "id": f"{pool[0]}_{len(out):04d}",
            "family": fam,
            "constraints": cs,
            "constraint_desc": constraint_desc(cs),
            "instruction": make_instruction(fam, topic[0] if isinstance(topic, tuple) else topic, cs, tpl_pool),
            "response": chosen,
        }
        if with_rejected:
            rej = _build_rejected(ctypes, params, chosen, rng)
            if rej == chosen or verify_all(cs, rej):  # rejected 必须违规
                continue
            rec["rejected"] = rej
        out.append(rec)
    return out


def build_all(outdir, seed=42):
    os.makedirs(outdir, exist_ok=True)
    stats = {}
    # SFT: 可见约束, 1200 条 (5 族 × 240)
    rng = random.Random(seed)
    sft = gen_split(rng, 1200, VISIBLE, FAMILIES, TPL_A)
    # DPO: 可见约束, 800 对
    rng = random.Random(seed + 1)
    dpo = gen_split(rng, 800, VISIBLE, FAMILIES, TPL_A, with_rejected=True)
    # Benchmark: 可见 6×60 + 未见 4×60, 措辞/参数不同源
    rng = random.Random(seed + 2)
    bench_vis = []
    for t in VISIBLE:
        pool = [t]
        bench_vis += gen_split(rng, 60, pool, FAMILIES, TPL_B, bench_params_shift=True)
    rng = random.Random(seed + 3)
    bench_held = []
    for t in HELDOUT:
        bench_held += gen_split(rng, 60, [t], FAMILIES, TPL_B)
    bench = bench_vis + bench_held

    def dump(name, rows):
        path = os.path.join(outdir, name)
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        return path, len(rows)

    stats["sft"], stats["sft_n"] = dump("sft.jsonl", sft)
    stats["dpo"], stats["dpo_n"] = dump("dpo.jsonl", dpo)
    stats["bench"], stats["bench_n"] = dump("bench.jsonl", bench)
    stats["bench_visible_n"], stats["bench_heldout_n"] = len(bench_vis), len(bench_held)
    stats["seed"] = seed
    with open(os.path.join(outdir, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    return stats


def selftest(outdir="/tmp/a09_selftest"):
    """全量自测: SFT/chosen 100% 合规; rejected 100% 违规; bench 分布正确。"""
    stats = build_all(outdir)
    fails = []
    # SFT 合规
    bad = 0
    with open(os.path.join(outdir, "sft.jsonl"), encoding="utf-8") as f:
        n = 0
        for line in f:
            r = json.loads(line)
            n += 1
            if not verify_all(r["constraints"], r["response"]):
                bad += 1
        print(f"SFT: {n} 条, 不合规 {bad}")
        if bad:
            fails.append("SFT non-compliant")
    # DPO 双校验
    bad_c = bad_r = 0
    with open(os.path.join(outdir, "dpo.jsonl"), encoding="utf-8") as f:
        n = 0
        for line in f:
            r = json.loads(line)
            n += 1
            if not verify_all(r["constraints"], r["response"]):
                bad_c += 1
            if verify_all(r["constraints"], r["rejected"]):
                bad_r += 1
        print(f"DPO: {n} 对, chosen不合规 {bad_c}, rejected未违规 {bad_r}")
        if bad_c or bad_r:
            fails.append("DPO pair invalid")
    # Benchmark: 未见类型零出现于训练集
    train_types = set()
    for fn in ("sft.jsonl", "dpo.jsonl"):
        with open(os.path.join(outdir, fn), encoding="utf-8") as f:
            for line in f:
                for c in json.loads(line)["constraints"]:
                    train_types.add(c["type"])
    leaked = train_types & set(HELDOUT)
    print(f"训练集约束类型: {sorted(train_types)}")
    print(f"未见约束泄漏到训练集: {sorted(leaked) if leaked else '无 ✓'}")
    if leaked:
        fails.append("held-out leakage")
    # bench 合规率基线抽样(构造器应全合规)
    bad = 0
    with open(os.path.join(outdir, "bench.jsonl"), encoding="utf-8") as f:
        n = 0
        for line in f:
            r = json.loads(line)
            n += 1
            if not verify_all(r["constraints"], r["response"]):
                bad += 1
    print(f"Benchmark: {n} 条(可见 {stats['bench_visible_n']} + 未见 {stats['bench_heldout_n']}), 构造不合规 {bad}")
    if bad:
        fails.append("bench non-compliant")
    # 样例展示
    print("\n=== 样例 ===")
    with open(os.path.join(outdir, "sft.jsonl"), encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i in (0, 400, 900):
                r = json.loads(line)
                print(f"[SFT#{i}] {r['constraint_desc']}\n  指令: {r['instruction'][:60]}...\n  回答: {r['response'][:80]}")
    with open(os.path.join(outdir, "bench.jsonl"), encoding="utf-8") as f:
        lines = f.readlines()
        for idx in (stats["bench_visible_n"] + 5, len(lines) - 3):
            r = json.loads(lines[idx])
            print(f"[BENCH] {r['constraint_desc']}\n  指令: {r['instruction'][:60]}...\n  回答: {r['response'][:80]}")
    if fails:
        print(f"\nSELFTEST-FAIL: {fails}")
        return 1
    print("\nSELFTEST-ALL-PASS")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/a09_data")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(selftest(args.out))
    stats = build_all(args.out)
    print(json.dumps({k: v for k, v in stats.items() if not k.endswith(("sft", "dpo", "bench")) or k in ("sft_n", "dpo_n", "bench_n")}, ensure_ascii=False, indent=2))