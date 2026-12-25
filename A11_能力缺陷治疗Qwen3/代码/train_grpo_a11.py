# -*- coding: utf-8 -*-
# A11: GRPO 治疗 Qwen3-0.6B 能力缺陷(格式感知奖励)。
# 复用 A05 GRPO 算法(组内相对优势 A=(r-mean)/std + PPO 裁剪代理 + k3 KL + LoRA ref=base 免第二份模型),
# 但相对 A05 做三处 A10 适配:
#   1) 奖励改为 A10 类别感知正确率: a10_diagnose.extract(kind)+is_equal => 1.0/0.0(同时奖励"格式合规+答案对");
#   2) prompt 用 chat template(enable_thinking=False), 与 A10 评测/ A11 SFT 口径完全一致;
#   3) 题目来自 dataset_a11 的随机生成器(与 A10 评测 60 探针不重叠), held-out 用不同 seed。
# 可验证奖励下 KL 系数默认 0(A05 结论: 奖励越可验证越可放宽 KL)。
import os, sys, json, time, math, random, argparse
import torch

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="/root/work/models/Qwen3-0.6B")
    p.add_argument("--batch", type=int, default=8, help="每 iteration prompt 数")
    p.add_argument("--G", type=int, default=4, help="组大小")
    p.add_argument("--iters", type=int, default=8)
    p.add_argument("--maxnew", type=int, default=160, help="completion 上限(简短推理+答案)")
    p.add_argument("--temp", type=float, default=0.9)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--kl", type=float, default=0.0)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--r", "--lora_r", type=int, default=8, dest="r")
    p.add_argument("--alpha", type=float, default=32.0)
    p.add_argument("--targets", default="q_proj,k_proj,v_proj,o_proj")
    p.add_argument("--n_prompts", type=int, default=96, help="训练题总数(均分三类)")
    p.add_argument("--micro", type=int, default=8)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--tag", default="a11_grpo")
    p.add_argument("--out", default="/root/work/results_a11")
    p.add_argument("--attn", default="sdpa")
    return p.parse_args()

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
from a10_diagnose import extract, is_equal
import dataset_a11

def reward_fn(text, ans):
    """A10 类别感知正确率: 格式合规 且 答案对 => 1.0。ans={"kind","expect"}。"""
    got, ok_fmt = extract(ans["kind"], text)
    return 1.0 if (ok_fmt and is_equal(ans["expect"], got, ans["kind"])) else 0.0

def build_problems(n_per_cat, seed):
    rng = random.Random(seed)
    probs = []
    for cat, fn in dataset_a11.GENS.items():
        for _ in range(n_per_cat):
            d = fn(rng)
            # FIX(kind casing): extract()/is_equal() 按小写 kind 分派(a10_diagnose 约定:
            # cat="Equation" 为展示名, kind="equation" 为抽取名)。此前直接把 dataset_a11 的
            # d["cat"](大写)当 kind 传入 -> extract 落空 ("", False) -> reward 恒 0 ->
            # 组内 std=0 -> advantage=0 -> 无梯度, GRPO 实际未训练。改为 .lower()。
            kind = d["cat"].lower()
            probs.append({"question": d["q"], "kind": kind,
                          "answer": {"kind": kind, "expect": d["expect"]}})
    rng.shuffle(probs)
    return probs

def comp_logprobs(logits, input_ids, comp_start, comp_mask):
    lg = logits[:, comp_start - 1:-1, :].float()
    tgt = input_ids[:, comp_start:]
    logp = torch.log_softmax(lg, dim=-1)
    tk = logp.gather(2, tgt.unsqueeze(2)).squeeze(2)
    return tk * comp_mask

@torch.no_grad()
def rollout(model, tok, prompts, probs, args, device):
    B, G = args.batch, args.G
    model.eval()
    model.config.use_cache = True
    ptxt = [tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False) for q in prompts]
    flat_q = [ptxt[i // G] for i in range(B * G)]
    enc = tok(flat_q, add_special_tokens=False, padding=True, padding_side="left", return_tensors="pt").to(device)
    P = enc.input_ids.shape[1]
    gen = model.generate(input_ids=enc.input_ids, attention_mask=enc.attention_mask,
                         do_sample=True, temperature=args.temp, top_p=args.top_p,
                         max_new_tokens=args.maxnew, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    gen = gen[:, P:]
    comp_mask = (gen != tok.pad_token_id).float()
    full_ids = torch.cat([enc.input_ids, gen], dim=1)
    full_attn = torch.cat([enc.attention_mask, comp_mask.long()], dim=1)
    old_lp = comp_logprobs(model(input_ids=full_ids, attention_mask=full_attn).logits, full_ids, P, comp_mask)
    with model.disable_adapter():
        ref_lp = comp_logprobs(model(input_ids=full_ids, attention_mask=full_attn).logits, full_ids, P, comp_mask)
    old_lp = old_lp.detach(); ref_lp = ref_lp.detach()
    rewards = []
    for i in range(B * G):
        text = tok.decode(gen[i][comp_mask[i].bool()], skip_special_tokens=True)
        rewards.append(reward_fn(text, probs[i // G]["answer"]))
    rewards = torch.tensor(rewards, device=device)
    rg = rewards.view(B, G)
    mean = rg.mean(1, keepdim=True); std = rg.std(1, keepdim=True)
    A = ((rg - mean) / (std + 1e-4)).view(-1)
    A = torch.where(std.view(-1).repeat_interleave(G) < 1e-6, torch.zeros_like(A), A)
    return gen, full_ids, full_attn, comp_mask, old_lp, ref_lp, rewards, A, P

def main():
    args = parse_args()
    import torch_npu
    torch_npu.npu.set_device(0)
    device = "npu"
    random.seed(args.seed); torch.manual_seed(args.seed)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    problems = build_problems(max(1, args.n_prompts // 3), seed=args.seed)
    eval_probs = build_problems(8, seed=7777)   # held-out(不同 seed), 每类 8 题 = 24
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16,
                                                 attn_implementation=args.attn, trust_remote_code=True)
    model.config.use_cache = True
    model = model.to(device)
    load_s = time.time() - t0
    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    model = get_peft_model(model, LoraConfig(r=args.r, lora_alpha=args.alpha, lora_dropout=0.0,
                                             target_modules=targets, task_type="CAUSAL_LM"))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    opt = torch.optim.AdamW(trainable, lr=args.lr)
    _inner = model
    print("[%s] trainable=%.2fM load=%.0fs batch=%d G=%d iters=%d kl=%g" %
          (args.tag, n_trainable / 1e6, load_s, args.batch, args.G, args.iters, args.kl), flush=True)

    rng = random.Random(args.seed)
    reward_curve, kl_curve, clipfrac_curve, loss_curve, len_curve = [], [], [], [], []
    gen_samples = []
    t0 = time.time()
    for it in range(args.iters):
        idx = [rng.randrange(len(problems)) for _ in range(args.batch)]
        prompts = [problems[i]["question"] for i in idx]
        sub_probs = [problems[i] for i in idx]
        gen, full_ids, full_attn, comp_mask, old_lp, ref_lp, rewards, A, P = rollout(
            _inner, tok, prompts, sub_probs, args, device)
        model.train()
        _inner.config.use_cache = False
        tot_loss = tot_kl = tot_clip = 0.0; n_tok = 0
        opt.zero_grad()
        B_G = full_ids.shape[0]
        for s in range(0, B_G, args.micro):
            e = min(s + args.micro, B_G)
            out = model(input_ids=full_ids[s:e], attention_mask=full_attn[s:e])
            new_lp = comp_logprobs(out.logits, full_ids[s:e], P, comp_mask[s:e])
            m = comp_mask[s:e]; Ao = A[s:e].unsqueeze(1); oldo = old_lp[s:e]; refo = ref_lp[s:e]
            ratio = torch.exp(new_lp - oldo)
            surr = torch.min(ratio * Ao, torch.clamp(ratio, 1 - args.clip, 1 + args.clip) * Ao)
            diff = refo - new_lp
            kl = (torch.exp(diff) - diff - 1) * m
            clip_mask = ((ratio > 1 + args.clip) | (ratio < 1 - args.clip)).float() * m
            loss_tok = (-surr + args.kl * kl) * m
            loss = loss_tok.sum() / torch.clamp(m.sum(), min=1.0)
            loss.backward()
            tot_loss += float(loss.item()) * int(m.sum().item())
            tot_kl += float(kl.sum().item()); tot_clip += float(clip_mask.sum().item()); n_tok += int(m.sum().item())
        torch.nn.utils.clip_grad_norm_([p for p in _inner.parameters() if p.requires_grad], 1.0)
        opt.step()
        ml = tot_loss / max(1, n_tok); mkl = tot_kl / max(1, n_tok); mcf = tot_clip / max(1, n_tok)
        mean_len = float(comp_mask.sum(1).float().mean().item())
        reward_curve.append(round(float(rewards.mean().item()), 4))
        kl_curve.append(round(mkl, 5)); clipfrac_curve.append(round(mcf, 4))
        loss_curve.append(round(-ml, 5)); len_curve.append(round(mean_len, 1))
        print("[%s] it%d reward=%.3f kl=%.4f len=%.0f elapsed=%.0fs peak=%.1fGB" %
              (args.tag, it, reward_curve[-1], mkl, mean_len, time.time() - t0,
               torch_npu.npu.max_memory_allocated() / 1e9), flush=True)
        if it == 0 or it == args.iters - 1:
            for j in range(min(2, args.batch)):
                txt = tok.decode(gen[j * args.G][comp_mask[j * args.G].bool()], skip_special_tokens=True)
                gen_samples.append({"it": it, "question": prompts[j], "kind": sub_probs[j]["kind"],
                                    "answer": sub_probs[j]["answer"]["expect"], "gen": txt,
                                    "reward": reward_fn(txt, sub_probs[j]["answer"]),
                                    "n_tok": int(comp_mask[j * args.G].sum().item())})
    train_s = time.time() - t0
    peak = torch_npu.npu.max_memory_allocated() / 1e9

    # held-out 评测: greedy 正确率(与 A10 同口径, 但用生成式 greedy)
    eval_acc = 0.0
    _inner.eval(); _inner.config.use_cache = True
    correct = 0
    with torch.no_grad():
        for p in eval_probs:
            pt = tok.apply_chat_template([{"role": "user", "content": p["question"]}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
            enc = tok(pt, add_special_tokens=False, return_tensors="pt").to(device)
            gid = _inner.generate(input_ids=enc.input_ids, attention_mask=enc.attention_mask,
                                  do_sample=False, max_new_tokens=args.maxnew, pad_token_id=tok.pad_token_id)
            txt = tok.decode(gid[0, enc.input_ids.shape[1]:], skip_special_tokens=True)
            correct += int(reward_fn(txt, p["answer"]) == 1.0)
    eval_acc = correct / len(eval_probs)
    _inner.config.use_cache = False
    print("[%s] EVAL heldout greedy acc=%.3f (%d/%d)" % (args.tag, eval_acc, correct, len(eval_probs)), flush=True)

    os.makedirs(args.out, exist_ok=True)
    res = {"tag": args.tag, "model": args.model, "method": "grpo", "batch": args.batch, "G": args.G,
           "iters": args.iters, "maxnew": args.maxnew, "temp": args.temp, "clip": args.clip, "kl_coef": args.kl,
           "lr": args.lr, "r": args.r, "alpha": args.alpha, "n_prompts": len(problems),
           "n_trainable_M": round(n_trainable / 1e6, 3), "reward_curve": reward_curve, "kl_curve": kl_curve,
           "clipfrac_curve": clipfrac_curve, "loss_curve": loss_curve, "len_curve": len_curve,
           "eval_greedy_acc": round(eval_acc, 4), "gen_samples": gen_samples, "train_s": round(train_s, 1),
           "peak_alloc_GB": round(peak, 2), "load_s": round(load_s, 1), "torch": torch.__version__,
           "hostname": os.uname().nodename, "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open("%s/%s.json" % (args.out, args.tag), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    _inner.save_pretrained("%s/%s_adapter" % (args.out, args.tag))
    print("[%s] DONE eval_acc=%s reward0=%s rewardN=%s peak=%.2fGB train_s=%s" %
          (args.tag, res["eval_greedy_acc"], reward_curve[0], reward_curve[-1], peak, res["train_s"]), flush=True)
    print("A11-GRPO-DONE", args.tag, flush=True)

if __name__ == "__main__":
    main()