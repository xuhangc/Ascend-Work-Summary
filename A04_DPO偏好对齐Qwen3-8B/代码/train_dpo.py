# -*- coding: utf-8 -*-
# A04: Qwen3-8B DPO 偏好对齐训练 harness (昇腾 910B2, 单卡/双卡)
# 核心优化: ref logps 预计算缓存——参考模型(base 权重)训练中不变, chosen/rejected 的 ref log-prob
#           是常量, 训练前一次性 no_grad 算好缓存到 CPU; 训练中只跑 policy forward → 减半计算+省显存。
# 两种模式:
#   --mode lora  : peft LoRA, 单卡(python)或双卡(torchrun --ddp, DDP)。优化器手动累积。
#   --mode full  : 全参, DeepSpeed ZeRO-2 + CPU offload, 双卡(torchrun)。engine 管理累积/step。
# DPO loss: -logsigmoid(beta * ((logp_c^pi - logp_r^pi) - (logp_c^ref - logp_r^ref)))
import os, sys, json, time, math, random, argparse
import torch
import torch.nn.functional as F

PROMPT_T = "### 指令:\n{ins}\n### 回答:\n"

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="/root/work/models/Qwen3-8B")
    p.add_argument("--dataset", default="v1", choices=["v1", "v2"])
    p.add_argument("--mode", default="lora", choices=["lora", "full"])
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--r", "--lora_r", type=int, default=8, dest="r")
    p.add_argument("--alpha", type=float, default=16.0)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--targets", default="q_proj,k_proj,v_proj,o_proj")
    p.add_argument("--maxsamples", type=int, default=0)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--gradaccum", type=int, default=8)
    p.add_argument("--seqlen", type=int, default=384)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--wd", type=float, default=0.0)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--ddp", type=int, default=0)
    p.add_argument("--tag", default="run")
    p.add_argument("--out", default="/root/work/results_a04")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--attn", default="sdpa", choices=["sdpa", "eager"])
    return p.parse_args()

def logps_from_logits(logits, input_ids, resp_mask):
    """logits [B,L,V] → 每条序列 response 段 token log-prob 之和 [B]。prompt/pad 段(resp_mask=0)不计。"""
    shift_logits = logits[:, :-1, :].float()
    shift_labels = input_ids[:, 1:]
    logp = torch.log_softmax(shift_logits, dim=-1)
    tok = logp.gather(2, shift_labels.unsqueeze(2)).squeeze(2)   # [B, L-1]
    m = resp_mask[:, 1:].float()
    return (tok * m).sum(1)                                       # [B]

def dpo_loss(pi, ref, beta):
    """pi [B,2]=(chosen,rejected) policy logps; ref [B,2] 缓存 ref logps。返回 (loss, margin[B])"""
    pi_lr = pi[:, 0] - pi[:, 1]
    ref_lr = ref[:, 0] - ref[:, 1]
    margin = beta * (pi_lr - ref_lr)
    loss = -F.logsigmoid(margin)
    return loss, margin

def encode_pair(tok, p, seqlen):
    """返回 dict: ids[2,L], mask[2,L], resp[2,L] (chosen 行0, rejected 行1), 均为 list(未转tensor)"""
    prompt_ids = tok(PROMPT_T.format(ins=p["instruction"]), add_special_tokens=False).input_ids
    ch = (prompt_ids + tok(p["chosen"], add_special_tokens=False).input_ids)[:seqlen]
    rj = (prompt_ids + tok(p["rejected"], add_special_tokens=False).input_ids)[:seqlen]
    n_prompt = min(len(prompt_ids), seqlen)
    L = max(len(ch), len(rj))
    def pad(seq, n_resp):
        ids = seq + [tok.pad_token_id or tok.eos_token_id] * (L - len(seq))
        resp = [0] * n_prompt + [1] * n_resp + [0] * (L - n_prompt - n_resp)
        att = [1] * len(seq) + [0] * (L - len(seq))
        return ids, resp, att
    ch_ids, ch_resp, ch_att = pad(ch, len(ch) - n_prompt)
    rj_ids, rj_resp, rj_att = pad(rj, len(rj) - n_prompt)
    return {"ids": [ch_ids, rj_ids], "resp": [ch_resp, rj_resp], "mask": [ch_att, rj_att]}

def to_tensors(b, device):
    return ({k: torch.tensor(v, dtype=torch.long, device=device) for k, v in b.items()})

def main():
    args = parse_args()
    import torch_npu
    rank = int(os.environ.get("RANK", "0")); world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1"); os.environ.setdefault("MASTER_PORT", "29512")
    os.environ.setdefault("RANK", str(rank)); os.environ.setdefault("WORLD_SIZE", str(world))
    os.environ.setdefault("LOCAL_RANK", str(local_rank))
    torch_npu.npu.set_device(local_rank)
    device = f"npu:{local_rank}" if world > 1 else "npu"
    random.seed(args.seed + rank); torch.manual_seed(args.seed)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    _here = os.path.dirname(os.path.abspath(__file__))
    if _here not in sys.path: sys.path.insert(0, _here)
    from dataset_dpo import build_v1_dpo, build_v2_dpo, build_dpo_eval

    # ---------- 数据 ----------
    pairs = build_v1_dpo() if args.dataset == "v1" else build_v2_dpo()
    if args.maxsamples > 0: pairs = pairs[:args.maxsamples]
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    # held-out 防泄漏切分(与 A02/A03 一致): 末尾 n_eval 做评估
    random.seed(args.seed); pairs_shuf = list(pairs); random.shuffle(pairs_shuf)
    n_eval = min(32, max(8, len(pairs_shuf) // 8))
    eval_pairs, train_pairs = pairs_shuf[-n_eval:], pairs_shuf[:-n_eval]
    train_pairs = train_pairs[rank::world]                      # 数据按 rank 切分
    t0 = time.time()
    batched = [encode_pair(tok, p, args.seqlen) for p in train_pairs]
    eval_batched = [encode_pair(tok, p, args.seqlen) for p in eval_pairs]
    enc_s = time.time() - t0
    n_train = len(batched)

    # ---------- base 模型 + ref logps 预计算 ----------
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16,
                                                 attn_implementation=args.attn)
    model.config.use_cache = False
    model = model.to(device)
    load_s = time.time() - t0
    n_params = sum(p.numel() for p in model.parameters())

    # 预计算 ref logps(base 权重, eval, no_grad) —— 训练中不变, 缓存到 CPU
    t0 = time.time()
    model.eval()
    ref_cache = []
    with torch.no_grad():
        for b in batched + eval_batched:
            bt = to_tensors(b, device)
            out = model(input_ids=bt["ids"], attention_mask=bt["mask"])
            lp = logps_from_logits(out.logits, bt["ids"], bt["resp"])
            ref_cache.append(lp.detach().cpu())
    ref_train = ref_cache[:n_train]; ref_eval = ref_cache[n_train:]
    ref_s = time.time() - t0
    if rank == 0:
        print(f"[{args.tag}] params={n_params/1e9:.2f}B n_train={n_train} n_eval={len(eval_batched)} "
              f"load={load_s:.0f}s ref_precompute={ref_s:.0f}s enc={enc_s:.0f}s", flush=True)

    # ---------- policy 设置 ----------
    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    if args.mode == "lora":
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(r=args.r, lora_alpha=args.alpha,
            lora_dropout=args.dropout, target_modules=targets, task_type="CAUSAL_LM"))
        model.print_trainable_parameters() if rank == 0 else None
        trainable = [p for p in model.parameters() if p.requires_grad]
        n_trainable = sum(p.numel() for p in trainable)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=args.wd)
        engine = None
    else:  # full + DeepSpeed ZeRO-2 + CPU offload
        import deepspeed
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        steps_per_epoch = max(1, n_train // args.gradaccum)
        epochs = int(math.ceil(args.epochs)); total_steps = steps_per_epoch * epochs
        warmup = min(args.warmup, max(1, total_steps // 10))
        ds_config = {"train_micro_batch_size_per_gpu": 1, "gradient_accumulation_steps": args.gradaccum,
            "train_batch_size": 1 * args.gradaccum * world, "gradient_clipping": args.clip,
            "bf16": {"enabled": True}, "steps_per_print": 20,
            "zero_optimization": {"stage": 2, "allgather_bucket_size": 2e8, "reduce_bucket_size": 2e8,
                "overlap_comm": True, "contiguous_gradients": True,
                "offload_optimizer": {"device": "cpu", "pin_memory": True}},
            "optimizer": {"type": "AdamW", "params": {"lr": args.lr, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": args.wd}},
            "scheduler": {"type": "WarmupDecayLR", "params": {"total_num_steps": total_steps,
                "warmup_min_lr": 0.0, "warmup_max_lr": args.lr, "warmup_num_steps": warmup}}}
        engine, opt, _, sch = deepspeed.initialize(model=model, config_params=ds_config,
            model_parameters=[p for p in model.parameters() if p.requires_grad])
        n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_steps = total_steps
    if args.ddp and args.mode == "lora" and world > 1:
        import torch.distributed as dist
        if not dist.is_initialized():
            dist.init_process_group(backend="hccl", rank=rank, world_size=world)
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank],
                                                          find_unused_parameters=True)
        _inner = model.module
    else:
        _inner = model

    # ---------- 训练 ----------
    epochs = int(math.ceil(args.epochs)) if args.mode != "full" else int(math.ceil(args.epochs))
    steps_per_epoch = max(1, n_train // args.gradaccum)
    loss_curve, step_ts, reward_acc_curve = [], [], []
    t0 = time.time(); micro = 0; gstep = 0; win_loss, win_acc = [], []
    for ep in range(epochs):
        rng = random.Random(args.seed + ep * 7919 + rank)
        order = list(range(n_train)); rng.shuffle(order)
        order = order[:steps_per_epoch * args.gradaccum]
        for i in order:
            bt = to_tensors(batched[i], device)
            ref = ref_train[i].to(device)
            if engine is not None:   # full + DeepSpeed
                out = engine(input_ids=bt["ids"], attention_mask=bt["mask"])
                pi = logps_from_logits(out.logits, bt["ids"], bt["resp"])
                loss, margin = dpo_loss(pi.unsqueeze(0), ref.unsqueeze(0), args.beta)
                loss = loss.squeeze()
                engine.backward(loss); engine.step()
            else:                    # lora (single / ddp)
                out = model(input_ids=bt["ids"], attention_mask=bt["mask"])
                pi = logps_from_logits(out.logits, bt["ids"], bt["resp"])
                loss, margin = dpo_loss(pi.unsqueeze(0), ref.unsqueeze(0), args.beta)
                loss = loss.squeeze() / args.gradaccum
                loss.backward()
            micro += 1
            win_loss.append(float(loss.item()) * (args.gradaccum if engine is None else 1))
            win_acc.append(float((margin > 0).float().mean().item()))
            if micro % args.gradaccum == 0 or i == order[-1]:
                if engine is None:
                    torch.nn.utils.clip_grad_norm_([p for p in _inner.parameters() if p.requires_grad], args.clip)
                    opt.step(); opt.zero_grad()
                gstep += 1
                loss_curve.append(sum(win_loss) / len(win_loss))
                reward_acc_curve.append(sum(win_acc) / len(win_acc))
                step_ts.append(round(time.time() - t0, 1)); win_loss, win_acc = [], []
                if rank == 0 and (gstep % 5 == 0 or gstep == steps_per_epoch * epochs):
                    print(f"[{args.tag}] step {gstep} loss={loss_curve[-1]:.4f} "
                          f"reward_acc={reward_acc_curve[-1]:.2f} elapsed={time.time()-t0:.0f}s "
                          f"peak={torch_npu.npu.max_memory_allocated()/1e9:.1f}GB", flush=True)
        if rank == 0:
            print(f"[{args.tag}] epoch {ep} done last_loss={loss_curve[-1] if loss_curve else 0:.4f} "
                  f"reward_acc={reward_acc_curve[-1] if reward_acc_curve else 0:.2f} elapsed={time.time()-t0:.0f}s", flush=True)
    train_s = time.time() - t0
    peak = torch_npu.npu.max_memory_allocated() / 1e9

    # ---------- 评估(held-out 偏好准确率 + 生成样例), 仅 rank0 ----------
    eval_acc, eval_margin, gen_samples = 0.0, 0.0, []
    if rank == 0:
        _eval_model = _inner
        _eval_model.eval()
        accs, margins = [], []
        with torch.no_grad():
            for j, b in enumerate(eval_batched):
                bt = to_tensors(b, device)
                out = _eval_model(input_ids=bt["ids"], attention_mask=bt["mask"])
                pi = logps_from_logits(out.logits, bt["ids"], bt["resp"])
                _, margin = dpo_loss(pi.unsqueeze(0), ref_eval[j].to(device).unsqueeze(0), args.beta)
                accs.append(float((margin > 0).float().mean().item())); margins.append(float(margin.item()))
        eval_acc = sum(accs) / max(1, len(accs)); eval_margin = sum(margins) / max(1, len(margins))
        # 生成样例: held-out prompt 上 greedy
        _inner.config.use_cache = True
        for p in eval_pairs[:3]:
            ids = tok(PROMPT_T.format(ins=p["instruction"]), add_special_tokens=False, return_tensors="pt").input_ids.to(device)
            with torch.no_grad():
                gid = _inner.generate(input_ids=ids, max_new_tokens=48, do_sample=False, pad_token_id=tok.pad_token_id)
            gen_samples.append({"instruction": p["instruction"], "chosen": p["chosen"],
                                "generated": tok.decode(gid[0, ids.shape[1]:], skip_special_tokens=True)})
        _inner.config.use_cache = False

    # ---------- 保存 ----------
    os.makedirs(args.out, exist_ok=True)
    res = {"tag": args.tag, "model": args.model, "dataset": args.dataset, "mode": args.mode,
           "beta": args.beta, "r": args.r if args.mode == "lora" else 0, "alpha": args.alpha,
           "lr": args.lr, "epochs": epochs, "gradaccum": args.gradaccum, "seqlen": args.seqlen,
           "ddp": bool(args.ddp and world > 1), "world": world, "n_params_B": round(n_params / 1e9, 3),
           "n_trainable_M": round(n_trainable / 1e6, 3), "n_train": n_train, "n_eval": len(eval_batched),
           "total_steps": gstep, "mean_loss_first5": round(sum(loss_curve[:5]) / max(1, len(loss_curve[:5])), 4),
           "mean_loss_last5": round(sum(loss_curve[-5:]) / max(1, len(loss_curve[-5:])), 4),
           "reward_acc_last5": round(sum(reward_acc_curve[-5:]) / max(1, len(reward_acc_curve[-5:])), 4),
           "loss_curve": [round(x, 4) for x in loss_curve], "reward_acc_curve": [round(x, 3) for x in reward_acc_curve],
           "step_ts": step_ts, "eval_reward_acc": round(eval_acc, 4), "eval_reward_margin": round(eval_margin, 4),
           "gen_samples": gen_samples, "train_s": round(train_s, 1), "peak_alloc_GB": round(peak, 2),
           "load_s": round(load_s, 1), "ref_precompute_s": round(ref_s, 1), "enc_s": round(enc_s, 1),
           "torch": torch.__version__, "hostname": os.uname().nodename, "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
    if rank == 0:
        with open(f"{args.out}/{args.tag}.json", "w") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
        if args.mode == "lora":
            _inner.save_pretrained(f"{args.out}/{args.tag}_adapter")
        print(f"[{args.tag}] DONE eval_reward_acc={res['eval_reward_acc']} margin={res['eval_reward_margin']} "
              f"peak={peak:.2f}GB steps={gstep} train_s={res['train_s']}", flush=True)
    import torch.distributed as dist
    if dist.is_initialized():
        dist.barrier(); dist.destroy_process_group()

if __name__ == "__main__":
    main()