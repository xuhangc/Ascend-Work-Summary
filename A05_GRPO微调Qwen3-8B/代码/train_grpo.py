# -*- coding: utf-8 -*-
# A05: Qwen3-8B GRPO (Group Relative Policy Optimization) on Ascend 910B2 (单卡/双卡)
# 算法: 每 prompt 采样 G 个 completion → 可验证奖励(数学答案对错 0/1) → 组内相对优势
#       A=(r-mean)/std → PPO 裁剪代理目标 + KL(k3, 对 ref=base) 惩罚 → 策略梯度更新。
# 关键: LoRA 模式下 ref=base(adapters off), policy=base+adapters(on) → 无需第二份模型;
#       lora_dropout=0 保证 rollout(eval) 与 update(train) 的 policy 一致。
# DPO/GRPO 区别: GRPO 用组内相对优势免值网络(critic), 适合可验证奖励。
import os, sys, json, time, math, random, argparse
import torch
import torch.nn.functional as F

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="/root/work/models/Qwen3-8B")
    p.add_argument("--batch", type=int, default=8, help="每 iteration 的 prompt 数")
    p.add_argument("--G", type=int, default=4, help="每 prompt 采样的 completion 数(组大小)")
    p.add_argument("--iters", type=int, default=6, help="GRPO 迭代数")
    p.add_argument("--maxnew", type=int, default=48, help="每 completion 最多生成 token")
    p.add_argument("--temp", type=float, default=0.9)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2, help="PPO 裁剪 eps")
    p.add_argument("--kl", type=float, default=0.04, help="KL 惩罚系数 beta_kl")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--r", "--lora_r", type=int, default=8, dest="r")
    p.add_argument("--alpha", type=float, default=32.0)
    p.add_argument("--targets", default="q_proj,k_proj,v_proj,o_proj")
    p.add_argument("--n_prompts", type=int, default=96)
    p.add_argument("--micro", type=int, default=8, help="update 时 microbatch 大小(省显存)")
    p.add_argument("--ddp", type=int, default=0)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--tag", default="grpo")
    p.add_argument("--out", default="/root/work/results_a05")
    p.add_argument("--attn", default="sdpa", choices=["sdpa", "eager"])
    return p.parse_args()

def comp_logprobs(logits, input_ids, comp_start, comp_mask):
    """logits[B,L,V], input_ids[B,L] → completion 段[comp_start,L) 每 token log-prob [B,L-comp_start]。
    位置 t 的 logits 预测 token t+1, 用 logits[:,comp_start-1:-1] 对 input_ids[:,comp_start:]。pad 位置乘 comp_mask 置零。"""
    lg = logits[:, comp_start - 1:-1, :].float()
    tgt = input_ids[:, comp_start:]
    logp = torch.log_softmax(lg, dim=-1)
    tok = logp.gather(2, tgt.unsqueeze(2)).squeeze(2)
    return tok * comp_mask

@torch.no_grad()
def rollout(model, tok, prompts, answers, args, device):
    """采样 G 个/prompt。返回 gen[B*G,L], full_attn, comp_mask, old_lp, ref_lp, rewards[B*G], A[B*G]。"""
    from dataset_grpo import PROMPT_T, reward_fn
    B, G = args.batch, args.G
    model.eval()
    model.config.use_cache = True   # generate 需要 KV cache(rollout 内全为 no_grad, 与 checkpointing 无冲突)
    # 构造 prompt token(左 pad, 便于生成); 每 prompt 重复 G 次
    ptxt = [PROMPT_T.format(q=q) for q in prompts]
    flat_q = [ptxt[i // G] for i in range(B * G)]
    enc = tok(flat_q, add_special_tokens=False, padding=True, padding_side="left", return_tensors="pt").to(device)
    P = enc.input_ids.shape[1]
    gen = model.generate(input_ids=enc.input_ids, attention_mask=enc.attention_mask,
                         do_sample=True, temperature=args.temp, top_p=args.top_p,
                         max_new_tokens=args.maxnew, pad_token_id=tok.pad_token_id,
                         eos_token_id=tok.eos_token_id)
    gen = gen[:, P:]  # 只保留生成段 [B*G, new]
    new_len = gen.shape[1]
    comp_mask = (gen != tok.pad_token_id).float()
    # full 序列(prompt+gen)与其 attention mask, 用于 teacher-forcing 重算 logprob
    full_ids = torch.cat([enc.input_ids, gen], dim=1)
    full_attn = torch.cat([enc.attention_mask, comp_mask.long()], dim=1)
    # old logprobs(policy=adapters on)
    old_lp = comp_logprobs(model(input_ids=full_ids, attention_mask=full_attn).logits, full_ids, P, comp_mask)
    # ref logprobs(base=adapters off)
    # peft 0.4.0 lacks disable_adapters/enable_adapters (transformers gates those at peft>0.5.0);
    # use peft-native @contextmanager disable_adapter() which restores adapters on block exit.
    with model.disable_adapter():
        ref_lp = comp_logprobs(model(input_ids=full_ids, attention_mask=full_attn).logits, full_ids, P, comp_mask)
    old_lp = old_lp.detach(); ref_lp = ref_lp.detach()
    # 奖励 + 组内相对优势
    rewards = []
    for i in range(B * G):
        text = tok.decode(gen[i][comp_mask[i].bool()], skip_special_tokens=True)
        rewards.append(reward_fn(text, answers[i // G]))
    rewards = torch.tensor(rewards, device=device)              # [B*G]
    rg = rewards.view(B, G)
    mean = rg.mean(1, keepdim=True); std = rg.std(1, keepdim=True)
    A = ((rg - mean) / (std + 1e-4)).view(-1)                   # 组内标准化; std=0→A≈0
    A = torch.where(std.view(-1).repeat_interleave(G) < 1e-6, torch.zeros_like(A), A)
    return gen, full_ids, full_attn, comp_mask, old_lp, ref_lp, rewards, A, P

def main():
    args = parse_args()
    import torch_npu
    rank = int(os.environ.get("RANK", "0")); world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1"); os.environ.setdefault("MASTER_PORT", "29513")
    os.environ.setdefault("RANK", str(rank)); os.environ.setdefault("WORLD_SIZE", str(world))
    os.environ.setdefault("LOCAL_RANK", str(local_rank))
    torch_npu.npu.set_device(local_rank)
    device = f"npu:{local_rank}" if world > 1 else "npu"
    random.seed(args.seed + rank); torch.manual_seed(args.seed)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model
    from dataset_grpo import build_grpo_prompts, build_grpo_eval, reward_fn, PROMPT_T
    _here = os.path.dirname(os.path.abspath(__file__))
    if _here not in sys.path: sys.path.insert(0, _here)

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    problems = build_grpo_prompts(args.n_prompts, seed=args.seed)
    eval_probs = build_grpo_eval(24, seed=7777)

    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, attn_implementation=args.attn)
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
    if args.ddp and world > 1:
        import torch.distributed as dist
        if not dist.is_initialized():
            dist.init_process_group(backend="hccl", rank=rank, world_size=world)
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank], find_unused_parameters=True)
    if rank == 0:
        print(f"[{args.tag}] params trainable={n_trainable/1e6:.2f}M load={load_s:.0f}s "
              f"batch={args.batch} G={args.G} iters={args.iters} kl={args.kl} clip={args.clip}", flush=True)

    # ---------- GRPO 主循环 ----------
    rng = random.Random(args.seed + rank)
    reward_curve, kl_curve, clipfrac_curve, loss_curve = [], [], [], []
    gen_samples = []
    t0 = time.time()
    for it in range(args.iters):
        idx = [rng.randrange(len(problems)) for _ in range(args.batch)]
        prompts = [problems[i]["question"] for i in idx]
        answers = [problems[i]["answer"] for i in idx]
        gen, full_ids, full_attn, comp_mask, old_lp, ref_lp, rewards, A, P = rollout(
            _inner, tok, prompts, answers, args, device)
        # update: 重算 new logprobs(with grad), 裁剪代理 + KL(k3)
        model.train()
        _inner.config.use_cache = False   # 带梯度 forward + gradient checkpointing 需关 use_cache
        tot_loss = 0.0; tot_kl = 0.0; tot_clip = 0.0; n_tok = 0
        opt.zero_grad()
        B_G = full_ids.shape[0]
        for s in range(0, B_G, args.micro):
            e = min(s + args.micro, B_G)
            out = model(input_ids=full_ids[s:e], attention_mask=full_attn[s:e])
            new_lp = comp_logprobs(out.logits, full_ids[s:e], P, comp_mask[s:e])
            m = comp_mask[s:e]; Ao = A[s:e].unsqueeze(1); oldo = old_lp[s:e]; refo = ref_lp[s:e]
            ratio = torch.exp(new_lp - oldo)
            surr1 = ratio * Ao; surr2 = torch.clamp(ratio, 1 - args.clip, 1 + args.clip) * Ao
            surr = torch.min(surr1, surr2)
            diff = refo - new_lp
            kl = (torch.exp(diff) - diff - 1) * m            # k3 估计, >=0
            clip_mask = ((ratio > 1 + args.clip) | (ratio < 1 - args.clip)).float() * m
            loss_tok = (-surr + args.kl * kl) * m          # 每 token: -裁剪代理 + beta_kl*KL(k3)
            loss = loss_tok.sum() / torch.clamp(m.sum(), min=1.0)   # 对真实 token 求均值
            loss.backward()
            tot_loss += float(loss.item()) * int(m.sum().item())
            tot_kl += float((kl.sum()).item()); tot_clip += float(clip_mask.sum().item()); n_tok += int(m.sum().item())
        torch.nn.utils.clip_grad_norm_([p for p in _inner.parameters() if p.requires_grad], 1.0)
        opt.step()
        ml = tot_loss / max(1, n_tok); mkl = tot_kl / max(1, n_tok); mcf = tot_clip / max(1, n_tok)
        reward_curve.append(round(float(rewards.mean().item()), 4))
        kl_curve.append(round(mkl, 5)); clipfrac_curve.append(round(mcf, 4)); loss_curve.append(round(-ml, 5))
        if rank == 0:
            print(f"[{args.tag}] it{it} reward={reward_curve[-1]:.3f} kl={mkl:.4f} clipfrac={mcf:.3f} "
                  f"elapsed={time.time()-t0:.0f}s peak={torch_npu.npu.max_memory_allocated()/1e9:.1f}GB", flush=True)
            if it == 0 or it == args.iters - 1:  # 记录首尾生成样例
                for j in range(min(2, args.batch)):
                    txt = tok.decode(gen[j * args.G][comp_mask[j * args.G].bool()], skip_special_tokens=True)
                    gen_samples.append({"it": it, "question": prompts[j], "answer": answers[j],
                                        "gen": txt, "reward": reward_fn(txt, answers[j])})
    train_s = time.time() - t0
    peak = torch_npu.npu.max_memory_allocated() / 1e9

    # ---------- 评估: held-out 题上 greedy 正确率(it0 vs it末, 用生成样例对比) ----------
    eval_acc = 0.0
    if rank == 0:
        _inner.eval(); _inner.config.use_cache = True
        correct = 0
        with torch.no_grad():
            for p in eval_probs:
                enc = tok(PROMPT_T.format(q=p["question"]), add_special_tokens=False, return_tensors="pt").to(device)
                gid = _inner.generate(input_ids=enc.input_ids, attention_mask=enc.attention_mask,
                                      do_sample=False, max_new_tokens=48, pad_token_id=tok.pad_token_id)
                txt = tok.decode(gid[0, enc.input_ids.shape[1]:], skip_special_tokens=True)
                correct += int(reward_fn(txt, p["answer"]) == 1.0)
        eval_acc = correct / len(eval_probs)
        _inner.config.use_cache = False
        print(f"[{args.tag}] EVAL heldout greedy acc={eval_acc:.3f} ({correct}/{len(eval_probs)})", flush=True)

    # ---------- 保存 ----------
    os.makedirs(args.out, exist_ok=True)
    res = {"tag": args.tag, "model": args.model, "batch": args.batch, "G": args.G, "iters": args.iters,
           "maxnew": args.maxnew, "temp": args.temp, "top_p": args.top_p, "clip": args.clip, "kl_coef": args.kl,
           "lr": args.lr, "r": args.r, "alpha": args.alpha, "n_prompts": args.n_prompts,
           "ddp": bool(args.ddp and world > 1), "world": world, "n_trainable_M": round(n_trainable / 1e6, 3),
           "reward_curve": reward_curve, "kl_curve": kl_curve, "clipfrac_curve": clipfrac_curve,
           "loss_curve": loss_curve, "eval_greedy_acc": round(eval_acc, 4), "gen_samples": gen_samples,
           "train_s": round(train_s, 1), "peak_alloc_GB": round(peak, 2), "load_s": round(load_s, 1),
           "torch": torch.__version__, "hostname": os.uname().nodename, "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
    if rank == 0:
        with open(f"{args.out}/{args.tag}.json", "w") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
        _inner.save_pretrained(f"{args.out}/{args.tag}_adapter")
        print(f"[{args.tag}] DONE eval_acc={res['eval_greedy_acc']} reward0={reward_curve[0] if reward_curve else 0} "
              f"rewardN={reward_curve[-1] if reward_curve else 0} peak={peak:.2f}GB train_s={res['train_s']}", flush=True)
    import torch.distributed as dist
    if dist.is_initialized():
        dist.barrier(); dist.destroy_process_group()

if __name__ == "__main__":
    main()