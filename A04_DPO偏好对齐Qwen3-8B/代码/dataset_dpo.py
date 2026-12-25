# -*- coding: utf-8 -*-
# A04 DPO 偏好数据集构建器 (Qwen3-8B 偏好对齐, 昇腾 910B2)
# 每条: {"instruction":..., "chosen":..., "rejected":..., "category":...}
#   chosen   = 高质量回答; rejected = 同指令下的降级回答(按类别程序化降级)
# 降级策略(无需人工标注): 数学→错算; 翻译→错配译文; 情感→翻标签; 摘要→不摘要(全文);
#   常识QA→错配答案; 代码→带 bug 变体; 逻辑→错误结论; 改写→原句照抄; 抽取→漏字段; 应用题→错步骤
# v1_dpo: 8 类 ~256 对(baseline); v2_dpo: 12 类 ~512 对("更新数据集": 更多降级类型/更长文本)
# dpo_eval: 独立种子 held-out 偏好集(~96 对); 能力回归探针复用 A02 build_probes
import random, json, os, sys

# 复用 A02 词表(同目录 dataset_sft.py); 若不在 path 则把本目录加进去
_here = os.path.dirname(os.path.abspath(__file__))
if _here not in sys.path:
    sys.path.insert(0, _here)
from dataset_sft import (_V1_VOCAB, _v1_math, _V2_TRANS, _V2_SENT, _V2_TOPIC, _V2_QA,
                         _V2_REWRITE, _V2_CODE, _V2_LOGIC, _V2_EXTRACT, _V2_MULTISTEP,
                         _V2_WORDPROB, _V2_SUMTEXT, _v2_math, PROMPT_T)

def _flip_label(lab):
    return {"正面": "负面", "负面": "正面", "中性": "正面"}.get(lab, "负面")

def _wrong_math(ans, rng):
    d = rng.choice([-3, -2, -1, 1, 2, 3])
    return ans + d if isinstance(ans, int) else ans

def build_pairs(n_per_cat=32, seed=4242, cats_wanted=None):
    """构造 (instruction, chosen, rejected, category) 列表。cats_wanted=None→全部类。"""
    rng = random.Random(seed)
    out = []

    def add(cat, ins, ch, rj):
        out.append({"instruction": ins, "chosen": ch, "rejected": rj, "category": cat})

    # 预取"错配池"(用于翻译/QA 的错配答案)
    trans_pool = list(_V2_TRANS)
    qa_pool = list(_V2_QA)

    for _ in range(n_per_cat):
        # --- 数学: chosen 正确, rejected 同格式错算(仅改结果数字) ---
        ins, ch = _v2_math(rng)            # ch = "a * b = ans。"
        prefix = ch.split("=")[0]          # "a * b "
        ans = int(ch.split("=")[-1].replace("。", "").strip())
        add("math", ins, ch, f"{prefix}= {_wrong_math(ans, rng)}。")

    for _ in range(n_per_cat):
        # --- 翻译: chosen 正确译文, rejected 错配译文(用了别的句子的译文) ---
        zh, en = rng.choice(trans_pool)
        wrong_en = rng.choice([e for z, e in trans_pool if e != en])
        add("translation", f"翻译成英文：{zh}", f"Translation: {en}", f"Translation: {wrong_en}")

    for _ in range(n_per_cat):
        # --- 情感: chosen 正确标签, rejected 翻错标签 ---
        txt, lab = rng.choice(_V2_SENT)
        add("sentiment", f"判断情感极性：{txt}", f"情感极性：{lab}。", f"情感极性：{_flip_label(lab)}。")

    for _ in range(n_per_cat):
        # --- 摘要: chosen 摘要, rejected 不摘要(照抄全文, 冗长) ---
        t = rng.choice(_V2_SUMTEXT)
        add("summarize", "请为下面的话写摘要：" + t, "摘要：" + t[:20] + "……", t)

    for _ in range(n_per_cat):
        # --- 常识QA: chosen 正确, rejected 错配答案(别的题的答案) ---
        q, a = rng.choice(qa_pool)
        wrong_a = rng.choice([aa for qq, aa in qa_pool if aa != a])
        add("qa", q, a, wrong_a)

    # --- 代码: chosen 正确, rejected 带 bug 变体(覆盖全部 12 条, 保证 rejected 确实更差) ---
    _BUGGY = {
        "def bubble_sort(a):\n    for i in range(len(a)):\n        for j in range(len(a)-1-i):\n            if a[j]>a[j+1]: a[j],a[j+1]=a[j+1],a[j]\n    return a":
            "def bubble_sort(a):\n    for i in range(len(a)):\n        for j in range(len(a)):\n            if a[j]>a[j+1]: a[j],a[j+1]=a[j+1],a[j]\n    return a",
        "def avg(xs): return sum(xs)/len(xs)": "def avg(xs): return sum(xs)/len(xs)+1",
        "def is_prime(n): return n>1 and all(n%d for i in range(2,int(n**0.5)+1))": "def is_prime(n): return n>1 and any(n%d for i in range(2,int(n**0.5)+1))",
        "def reverse(s): return s[::-1]": "def reverse(s): return s",
        "def count_vowels(s): return sum(1 for c in s.lower() if c in 'aeiou')": "def count_vowels(s): return sum(1 for c in s if c in 'aeiou')",
        "def fib(n):\n    a,b=0,1\n    for _ in range(n): a,b=b,a+b\n    return a": "def fib(n):\n    a,b=1,1\n    for _ in range(n): a,b=b,a+b\n    return a",
        "def merge(a,b):\n    i=j=0; out=[]\n    while i<len(a) and j<len(b): out.append(a[i] if a[i]<=b[j] else b[j]); i+= 1 if a[i]<=b[j] else 0; j+= 1 if a[i]>b[j] else 0\n    return out+a[i:]+b[j:]": "def merge(a,b):\n    return a+b",
        "def max_in(xs): return max(xs)": "def max_in(xs): return min(xs)",
        "def is_palindrome(s): s=s.lower(); return s==s[::-1]": "def is_palindrome(s): s=s.lower(); return s==s",
        "def intersect(a,b): return list(set(a)&set(b))": "def intersect(a,b): return list(set(a)|set(b))",
        "def evens(xs): return [x for x in xs if x%2==0]": "def evens(xs): return [x for x in xs if x%2==1]",
        "def count_occ(s,sub): return s.count(sub)": "def count_occ(s,sub): return s.count(sub)+1",
    }
    for _ in range(n_per_cat):
        q, a = rng.choice(_V2_CODE)
        add("code", q, a, _BUGGY.get(a, a.replace("return", "return None #") if "return" in a else a + " # bug"))

    for _ in range(n_per_cat):
        # --- 逻辑: chosen 正确结论, rejected 错误结论(取另一条逻辑题的答案) ---
        q, a = rng.choice(_V2_LOGIC)
        wrong_a = rng.choice([aa for qq, aa in _V2_LOGIC if aa != a])
        add("logic", q, a, wrong_a)

    for _ in range(n_per_cat):
        # --- 改写: chosen 正确改写, rejected 原句照抄(未改写) ---
        ins, ch = rng.choice(_V2_REWRITE)
        # ins 形如 "请...。 原句：XXX" 或纯指令; rejected = 原句本身
        orig = ins.split("原句：")[-1].strip() if "原句：" in ins else ins
        add("rewrite", ins, ch, f"改写：{orig}")

    if cats_wanted is None or "extract" in cats_wanted:
        for _ in range(n_per_cat):
            # --- 信息抽取: chosen 完整字段, rejected 漏掉部分字段 ---
            q, a = rng.choice(_V2_EXTRACT)
            fields = [f for f in a.split("；") if f]
            dropped = "；".join(fields[:-1]) if len(fields) > 1 else fields[0]
            add("extract", "信息抽取：" + q, a, dropped)

    if cats_wanted is None or "multistep" in cats_wanted:
        for _ in range(n_per_cat):
            # --- 应用题: chosen 正确步骤+答案, rejected 错步骤(改最终数字) ---
            q, a = rng.choice(_V2_MULTISTEP)
            add("multistep", q, a, a[:-1] + (str(int(a[-1]) + 1) if a[-1].isdigit() else "错") + "。")

    if cats_wanted is None or "wordprob" in cats_wanted:
        for _ in range(n_per_cat):
            q, a = rng.choice(_V2_WORDPROB)
            add("wordprob", q, a, a + "（答案存疑，仅供参考）")

    rng.shuffle(out)
    return out

def build_v1_dpo(n_per_cat=32, seed=4242):
    """baseline 偏好集: 8 类(math/translation/sentiment/summarize/qa/code/logic/rewrite)"""
    return build_pairs(n_per_cat, seed, cats_wanted={"math", "translation", "sentiment",
                        "summarize", "qa", "code", "logic", "rewrite"})

def build_v2_dpo(n_per_cat=42, seed=5555):
    """更新偏好集: 10 类(新增 extract/multistep/wordprob), 更多样本"""
    return build_pairs(n_per_cat, seed, cats_wanted=None)

def build_dpo_eval(n_per_cat=8, seed=8888):
    """held-out 偏好评估集: 8 类, 独立种子"""
    return build_pairs(n_per_cat, seed, cats_wanted={"math", "translation", "sentiment",
                        "summarize", "qa", "code", "logic", "rewrite"})

def write_jsonl(pairs, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    d = "/root/work/a04_data"
    v1 = build_v1_dpo(); v2 = build_v2_dpo(); ev = build_dpo_eval()
    write_jsonl(v1, f"{d}/v1_dpo_256.jsonl")
    write_jsonl(v2, f"{d}/v2_dpo_420.jsonl")
    write_jsonl(ev, f"{d}/dpo_eval_64.jsonl")
    from collections import Counter
    print("v1:", len(v1), Counter(p["category"] for p in v1))
    print("v2:", len(v2), Counter(p["category"] for p in v2))
    print("eval:", len(ev), Counter(p["category"] for p in ev))
    # 抽样打印几条核对 chosen/rejected 质量
    for p in v1[:3]:
        print("---", p["category"], "| INS:", p["instruction"][:40])
        print("  CHOSEN  :", p["chosen"][:60])
        print("  REJECTED:", p["rejected"][:60])