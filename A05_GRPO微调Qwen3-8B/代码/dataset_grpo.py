# -*- coding: utf-8 -*-
# A05: GRPO 数据集 — 可验证奖励的数学题(整数答案) + 答案抽取/奖励函数
# GRPO 需要 verifiable reward: 答案唯一且可程序判定 → 合成算术/文字题, 答案均为正整数。
import random, re

PROMPT_T = "### 题目:\n{q}\n请直接给出最终算式和答案。"

def _make_problem(rng):
    """返回 (question, answer:int)。混合算术+文字题, 答案均为正整数。"""
    kind = rng.choice(["add", "sub", "mul", "apple", "speed", "age", "price"])
    if kind == "add":
        a, b = rng.randint(11, 99), rng.randint(11, 99)
        return f"计算：{a} + {b} = ?", a + b
    if kind == "sub":
        a, b = rng.randint(30, 99), rng.randint(1, 29)
        return f"计算：{a} - {b} = ?", a - b
    if kind == "mul":
        a, b = rng.randint(3, 19), rng.randint(3, 19)
        return f"计算：{a} × {b} = ?", a * b
    if kind == "apple":
        a, b, c = rng.randint(2, 9), rng.randint(2, 5), rng.randint(2, 6)
        return f"小明有{a}个苹果，又买了{b}盒，每盒{c}个，一共有多少个苹果？", a + b * c
    if kind == "speed":
        v, t = rng.randint(40, 90), rng.randint(2, 6)
        return f"一辆车以每小时{v}公里行驶{t}小时，一共行驶了多少公里？", v * t
    if kind == "age":
        a, d = rng.randint(20, 50), rng.randint(2, 9)
        return f"今年小明{a}岁，{d}年后小明多少岁？", a + d
    # price
    n, m = rng.randint(2, 6), rng.randint(3, 15)
    return f"买{n}支笔，每支{m}元，一共需要多少元？", n * m

def build_grpo_prompts(n=96, seed=42):
    """生成 n 道可验证答案的数学题。"""
    return _build(n, seed)

def _build(n, seed):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        q, a = _make_problem(rng)
        out.append({"question": q, "answer": a})
    return out

def build_grpo_eval(n=24, seed=7777):
    """held-out 评估题(独立种子, 防泄漏)。"""
    return _build(n, seed)

def extract_int(text):
    """抽取文本中最后一个整数(视为最终答案)。"""
    t = text.replace(",", "").replace("，", "").replace(" ", "")
    nums = re.findall(r"-?\d+", t)
    return int(nums[-1]) if nums else None

def reward_fn(generation, answer):
    """可验证奖励 1.0/0.0: 生成中最后一个整数 == 正确答案。"""
    last = extract_int(generation)
    return 1.0 if last == answer else 0.0

if __name__ == "__main__":
    ps = build_grpo_prompts(12)
    for p in ps:
        print(p["answer"], "|", p["question"])
    print("---reward self-test---")
    print(reward_fn("5 + 3 = 8。答案是8。", 8), "(expect 1.0)")
    print(reward_fn("5 + 3 = 9。", 8), "(expect 0.0)")
    print(reward_fn("一共有 23 个苹果。", 23), "(expect 1.0)")