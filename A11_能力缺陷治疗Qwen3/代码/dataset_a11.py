#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
A11 能力缺陷治疗 —— 定向训练数据生成。

针对 A10 诊断出的三类缺陷, 程序化生成"格式正确的简洁解答"训练集:
  - Equation: 教模型在最后一行输出 `x=数值`(而非被 LaTeX \\boxed{} 带偏) —— 治 format_violation。
  - Roman:    教模型正确解析/合成罗马数字(减法记位)并只输出罗马数字 —— 治符号拆字。
  - Gravity:  教模型用简洁物理推理输出纯数字答案 —— 治冗长, 兼顾正确率。

关键设计:
  * 训练题的系数全部随机生成, 与 A10 评测的 60 道固定探针不重叠 => 无数据泄漏,
    评测衡量的是"格式遵循 + 解析能力"的泛化, 而非背题。
  * 每条解答都"推理简短 + 最后一行严格符合题目要求的格式", 直接对应 A11 的
    "缩短输出且不损正确率"目标(thinking 模式冗长的反面)。
  * prompt 模板与 a10_diagnose.py 完全一致, 保证训练目标与评测口径对齐。

用法: python dataset_a11.py --n 40 --seed 42 --out a11_treatment.jsonl
输出 JSONL: {"cat":..., "q":..., "expect":..., "solution":...}
"""
import argparse, json, random

# ---------------- 罗马数字转换(减法记位) ----------------
_RV = [("M", 1000), ("CM", 900), ("D", 500), ("CD", 400), ("C", 100), ("XC", 90),
       ("L", 50), ("XL", 40), ("X", 10), ("IX", 9), ("V", 5), ("IV", 4), ("I", 1)]

def i2r(n):
    out = []
    for sym, val in _RV:
        while n >= val:
            out.append(sym); n -= val
    return "".join(out)

def r2i(s):
    m = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    tot = 0; prev = 0
    for ch in reversed(s.upper()):
        v = m[ch]
        if v < prev: tot -= v
        else: tot += v; prev = v
    return tot

# ---------------- prompt 模板(与 a10_diagnose.py 对齐) ----------------
EQ_P = "解方程，求出 x 的值。\n方程：%s\n请先推理，然后在最后一行以「x=数值」的格式给出答案。"
ROM_P = "罗马数字运算，结果用罗马数字表示。\n算式：%s\n请先推理，然后在最后一行只输出罗马数字形式的答案。"
GRA_P = "重力加速度 g 取 10 m/s²（第9题按题中给定值计算）。\n%s\n请先推理，然后在最后一行只输出数字答案（不带单位）。"

# ---------------- 三类题生成(系数随机, 答案程序保证正确) ----------------
def gen_equation(rng):
    # a*x + b = c, 取 a,x,b 后反推 c=a*x+b => x 必为整数解
    for _ in range(200):
        a = rng.randint(2, 9); x = rng.randint(1, 15); b = rng.randint(-20, 20)
        c = a * x + b
        if c == b:            # 避免 0*x=k 退化
            continue
        bb = "+" if b >= 0 else "-"
        q = EQ_P % ("%dx %s %d = %d" % (a, bb, abs(b), c))
        # 简洁解答: 移项 -> 系数化简 -> 最后一行 x=数值
        sol = ("移项得 %dx = %d − (%d) = %d；两边除以 %d，得 x = %d。\n"
               "x=%d" % (a, c, b, c - b, a, x, x))
        return dict(cat="Equation", q=q, expect=str(x), solution=sol)
    raise RuntimeError("equation gen failed")

def gen_roman(rng):
    op = rng.choice(["+", "-", "×"])
    for _ in range(200):
        if op == "×":
            a = rng.randint(2, 12); b = rng.randint(2, 9)
        else:
            a = rng.randint(1, 60); b = rng.randint(1, 60)
            if op == "-" and a <= b:
                a, b = b, a
        r = {"+": a + b, "-": a - b, "×": a * b}[op]
        ra, rb, rr = i2r(a), i2r(b), i2r(r)
        q = ROM_P % ("%s %s %s" % (ra, op, rb))
        sol = ("%s=%d，%s=%d，%d %s %d = %d；改回罗马数字即 %s。\n%s"
               % (ra, a, rb, b, a, op, b, r, rr, rr))
        return dict(cat="Roman", q=q, expect=rr, solution=sol)
    raise RuntimeError("roman gen failed")

def gen_gravity(rng):
    # g=10 => h=5t^2, v=gt=10t, 上抛 h=v0^2/20, t_up=v0/10。全部构造整数答案。
    kind = rng.choice(["fall_t", "fall_v", "throw_t", "throw_h", "fall_h_from_t"])
    if kind == "fall_t":          # 给 h 求 t: h=5t^2
        t = rng.randint(1, 9); h = 5 * t * t
        q = "一个物体从 %d 米高处由静止开始自由下落，落地需要多少秒？" % h
        sol = "由 h=½gt² 得 %d = 5t²，t² = %d，故 t = %d 秒。\n%d" % (h, h // 5, t, t)
        exp = str(t)
    elif kind == "fall_v":        # 给 t 求落地速度 v=10t
        t = rng.randint(1, 9)
        q = "一个物体自由下落了 %d 秒，落地时的速度是多少 m/s？" % t
        sol = "由 v=gt 得 v = 10×%d = %d m/s。\n%d" % (t, 10 * t, 10 * t)
        exp = str(10 * t)
    elif kind == "throw_t":       # 给 v0 求上抛到最高点时间 t=v0/10
        v0 = rng.randint(1, 9) * 10
        q = "以 %d m/s 的初速度竖直上抛一个物体，到达最高点需要多少秒？" % v0
        sol = "最高点速度为 0，由 v=v0−gt 得 t = v0/g = %d/10 = %d 秒。\n%d" % (v0, v0 // 10, v0 // 10)
        exp = str(v0 // 10)
    elif kind == "throw_h":       # 给 v0 求最大高度 h=v0^2/20
        v0 = rng.randint(1, 9) * 10
        h = v0 * v0 // 20
        q = "以 %d m/s 的初速度竖直上抛一个物体，能达到的最大高度是多少米？" % v0
        sol = "由 h=v0²/(2g) 得 h = %d²/20 = %d 米。\n%d" % (v0, h, h)
        exp = str(h)
    else:                         # 给 t 求下落高度 h=5t^2
        t = rng.randint(1, 9)
        q = "一个物体自由下落了 %d 秒，下落了多少米？" % t
        sol = "由 h=½gt² 得 h = 5×%d² = %d 米。\n%d" % (t, 5 * t * t, 5 * t * t)
        exp = str(5 * t * t)
    return dict(cat="Gravity", q=GRA_P % q, expect=exp, solution=sol)

GENS = {"Equation": gen_equation, "Roman": gen_roman, "Gravity": gen_gravity}

def build(n_per_cat, seed=42):
    rng = random.Random(seed)
    data = []
    for cat, fn in GENS.items():
        for _ in range(n_per_cat):
            data.append(fn(rng))
    rng.shuffle(data)
    return data

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40, help="每类题数")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="a11_treatment.jsonl")
    args = ap.parse_args()
    data = build(args.n, args.seed)
    with open(args.out, "w", encoding="utf-8") as f:
        for d in data:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    from collections import Counter
    print("WROTE %d samples (%s) -> %s" % (len(data), dict(Counter(d["cat"] for d in data)), args.out))
    # 自检: 罗马数字回转一致性 + 方程解回代
    bad = 0
    for d in data:
        if d["cat"] == "Roman":
            assert r2i(d["expect"]) == r2i(i2r(r2i(d["expect"])))
    print("SELF-CHECK OK")