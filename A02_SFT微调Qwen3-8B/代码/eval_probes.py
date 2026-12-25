# -*- coding: utf-8 -*-
# A02 统一评估协议: master_eval_120 eval_loss + 5条生成样例 + 3组探针判分(math/sentiment/translation)
# 对 base 模型和任意 SFT ckpt 用同一协议, 保证可比性
# 用法: python eval_probes.py --model /root/work/models/Qwen3-8B --tag base
#       python eval_probes.py --model /root/work/results_a02/v1_lr1e5_ckpt --tag v1_lr1e5
import os, sys, json, time, re, math, random, argparse, difflib
import torch
import torch_npu

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--out", default="/root/work/results_a02")
    p.add_argument("--data", default="/root/work/a02_data")
    p.add_argument("--seqlen", type=int, default=256)
    p.add_argument("--maxnew", type=int, default=64)
    return p.parse_args()

def load_jsonl(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out

# ---------- 判分函数 ----------
def score_math(gen, ref_out):
    """参考答案形如 '48 * 23 = 1104。' → 提取 '=' 后数字, 生成中任一数字命中即对"""
    m = re.search(r"=\s*([-+]?\d+(?:\.\d+)?)", ref_out)
    if not m:
        return None
    ref = m.group(1)
    nums = re.findall(r"[-+]?\d+(?:\.\d+)?", gen.replace(",", "").replace("，", ""))
    if not nums:
        return 0
    return 1 if ref in nums else 0

def score_sentiment(gen, ref_label):
    return 1 if ref_label in gen else 0

def score_translation(gen, ref_en):
    g = gen.strip()
    for pre in ("Translation:", "Translation：", "翻译：", "翻译:"):
        if g.lower().startswith(pre.lower()):
            g = g[len(pre):].strip()
            break
    return difflib.SequenceMatcher(None, g.lower(), ref_en.lower()).ratio()

# ---------- 主流程 ----------
def main():
    args = parse_args()
    torch_npu.npu.set_device(0)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from dataset_sft import PROMPT_T

    ev = load_jsonl(f"{args.data}/master_eval_120.jsonl")
    with open(f"{args.data}/probes.json", encoding="utf-8") as f:
        probes = json.load(f)

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").to("npu")
    model.eval()
    load_s = time.time() - t0
    print(f"[{args.tag}] model loaded in {load_s:.0f}s", flush=True)

    def enc_prompt(ins):
        return tok(PROMPT_T.format(ins=ins), add_special_tokens=False).input_ids

    # ---- 1) eval_loss (prompt 屏蔽, 与训练一致) ----
    t0 = time.time()
    tot, n = 0.0, 0
    with torch.no_grad():
        for s in ev:
            ids = tok(PROMPT_T.format(ins=s["instruction"]) + s["output"],
                      add_special_tokens=False).input_ids[:args.seqlen]
            n_prompt = min(len(enc_prompt(s["instruction"])), len(ids))
            labels = [-100] * n_prompt + ids[n_prompt:]
            iid = torch.tensor([ids], dtype=torch.long).to("npu")
            lab = torch.tensor([labels], dtype=torch.long).to("npu")
            o = model(input_ids=iid, attention_mask=torch.ones_like(iid), labels=lab)
            tot += float(o.loss.item()); n += 1
    eval_loss = tot / max(1, n)
    eval_s = time.time() - t0
    print(f"[{args.tag}] eval_loss={eval_loss:.4f} ({eval_s:.0f}s)", flush=True)

    # ---- 2) 生成样例 (5 条固定展示 prompt) ----
    demo = [
        ("翻译成英文：他每天早上跑步。", "Translation: He runs every morning."),
        ("计算：128 + 256 = ?", "128 + 256 = 384。"),
        ("判断情感极性：这个产品太好用了，非常喜欢！", "情感极性：正面。"),
        ("信息抽取：2023年10月，张三在北京参加了人工智能大会。",
         "姓名：张三；时间：2023年10月；地点：北京；事件：参加人工智能大会。"),
        ("小明有5个苹果，又买了3盒，每盒6个，一共有多少个苹果？", "5+3×6=23。一共有23个苹果。"),
    ]
    gens = []
    t0 = time.time()
    with torch.no_grad():
        model.config.use_cache = True
        for ins, ref in demo:
            ids = enc_prompt(ins)
            g = model.generate(input_ids=torch.tensor([ids]).to("npu"),
                               attention_mask=torch.ones([1, len(ids)]).to("npu"),
                               max_new_tokens=args.maxnew, do_sample=False,
                               pad_token_id=tok.eos_token_id)
            text = tok.decode(g[0, len(ids):], skip_special_tokens=True)
            gens.append({"instruction": ins, "ref": ref, "gen": text})
        model.config.use_cache = False
    gen_s = time.time() - t0
    for g in gens:
        print(f"[{args.tag}] GEN | {g['instruction'][:24]}... | ref={g['ref'][:30]} | gen={g['gen'][:60]}",
              flush=True)

    # ---- 3) 探针判分 ----
    t0 = time.time()
    probe_res = {}
    with torch.no_grad():
        model.config.use_cache = True
        # math (30)
        hits = totm = 0
        for ins, out in probes["math"]:
            ids = enc_prompt(ins)
            g = model.generate(input_ids=torch.tensor([ids]).to("npu"),
                               attention_mask=torch.ones([1, len(ids)]).to("npu"),
                               max_new_tokens=args.maxnew, do_sample=False,
                               pad_token_id=tok.eos_token_id)
            text = tok.decode(g[0, len(ids):], skip_special_tokens=True)
            sc = score_math(text, out)
            if sc is None:
                continue
            totm += 1; hits += sc
        probe_res["math_em"] = round(hits / max(1, totm), 4)
        probe_res["math_n"] = totm
        # sentiment (30)
        hits = 0
        for txt, lab in probes["sentiment"]:
            ids = enc_prompt(f"判断情感极性：{txt}")
            g = model.generate(input_ids=torch.tensor([ids]).to("npu"),
                               attention_mask=torch.ones([1, len(ids)]).to("npu"),
                               max_new_tokens=args.maxnew, do_sample=False,
                               pad_token_id=tok.eos_token_id)
            text = tok.decode(g[0, len(ids):], skip_special_tokens=True)
            hits += score_sentiment(text, lab)
        probe_res["sentiment_acc"] = round(hits / max(1, len(probes["sentiment"])), 4)
        # translation (20)
        ratios = []
        for zh, en in probes["translation"]:
            ids = enc_prompt(f"翻译成英文：{zh}")
            g = model.generate(input_ids=torch.tensor([ids]).to("npu"),
                               attention_mask=torch.ones([1, len(ids)]).to("npu"),
                               max_new_tokens=args.maxnew, do_sample=False,
                               pad_token_id=tok.eos_token_id)
            text = tok.decode(g[0, len(ids):], skip_special_tokens=True)
            ratios.append(score_translation(text, en))
        probe_res["trans_hit80"] = round(sum(1 for r in ratios if r >= 0.8) / len(ratios), 4)
        probe_res["trans_ratio"] = round(sum(ratios) / len(ratios), 4)
        model.config.use_cache = False
    probe_s = time.time() - t0
    print(f"[{args.tag}] probes={probe_res} ({probe_s:.0f}s)", flush=True)

    res = {"tag": args.tag, "model": args.model, "eval_loss": round(eval_loss, 4),
           "probes": probe_res, "gens": gens,
           "load_s": round(load_s, 1), "eval_s": round(eval_s, 1),
           "gen_s": round(gen_s, 1), "probe_s": round(probe_s, 1),
           "maxnew": args.maxnew, "hostname": os.uname().nodename,
           "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
    os.makedirs(args.out, exist_ok=True)
    with open(f"{args.out}/{args.tag}_eval.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(f"[{args.tag}] EVAL-DONE eval_loss={eval_loss:.4f} probes={probe_res}", flush=True)

if __name__ == "__main__":
    main()