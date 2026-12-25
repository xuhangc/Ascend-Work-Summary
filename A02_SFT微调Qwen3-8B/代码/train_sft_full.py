# -*- coding: utf-8 -*-
# A02: Qwen3-8B 全参数 SFT 训练 harness (昇腾 910B2, DeepSpeed ZeRO-2 + CPU offload)
# 显存策略: NPU 只放 bf16 参数+梯度(~33GB)+激活; fp32 master+Adam m/v (~98GB) offload 到 CPU (CPUAdam)
# 用法(单卡): python train_sft_full.py --tag v1_lr1e5 --dataset v1 --lr 1e-5
# 用法(双卡): torchrun --nproc_per_node=2 train_sft_full.py --tag v2_main --dataset v2 --lr 1e-5
import os, sys, json, time, math, random, argparse
import torch
import torch_npu

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="/root/work/models/Qwen3-8B")
    p.add_argument("--dataset", default="v1", choices=["v1", "v2"])
    p.add_argument("--maxsamples", type=int, default=0)  # 0=全量
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--gradaccum", type=int, default=16)   # 有效batch = gradaccum × world
    p.add_argument("--seqlen", type=int, default=256)
    p.add_argument("--warmup", type=int, default=10)      # optimizer-step 数
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--maskprompt", type=int, default=1)   # 1=labels 屏蔽 prompt 段(标准SFT), 0=全序列
    p.add_argument("--tag", default="run")
    p.add_argument("--out", default="/root/work/results_a02")
    p.add_argument("--saveckpt", type=int, default=1)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--attn", default="sdpa", choices=["sdpa", "eager"])
    return p.parse_args()

def main():
    args = parse_args()
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    # 单卡直跑(无 torchrun)时补齐分布式环境变量
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29511")
    os.environ.setdefault("RANK", str(rank))
    os.environ.setdefault("WORLD_SIZE", str(world))
    os.environ.setdefault("LOCAL_RANK", str(local_rank))

    torch_npu.npu.set_device(local_rank)
    random.seed(args.seed + rank)
    torch.manual_seed(args.seed)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from dataset_sft import build_v1, build_v2, render, PROMPT_T

    # ---------- 数据 ----------
    samples = build_v1(400) if args.dataset == "v1" else build_v2(130)
    if args.maxsamples > 0:
        samples = samples[:args.maxsamples]
    tok = AutoTokenizer.from_pretrained(args.model)

    def encode(s):
        # 整段编码(prompt模板+output), 与评估协议一致; prompt 段单独编码得 n_prompt 用于屏蔽
        ids = tok(PROMPT_T.format(ins=s["instruction"]) + s["output"], add_special_tokens=False).input_ids
        ids = ids[:args.seqlen]
        labels = list(ids)
        if args.maskprompt:
            n_prompt = len(tok(PROMPT_T.format(ins=s["instruction"]), add_special_tokens=False).input_ids)
            n_prompt = min(n_prompt, len(ids))
            labels = [-100] * n_prompt + labels[n_prompt:]
        return {"input_ids": torch.tensor([ids], dtype=torch.long),
                "attention_mask": torch.ones([1, len(ids)], dtype=torch.long),
                "labels": torch.tensor([labels], dtype=torch.long)}

    t0 = time.time()
    batched = [encode(s) for s in samples]
    batched = batched[rank::world]                      # 数据按 rank 切分
    enc_s = time.time() - t0
    n_train = len(batched)

    # ---------- 模型 ----------
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16,
                                                 attn_implementation=args.attn)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = model.to("npu")
    load_s = time.time() - t0
    n_params = sum(p.numel() for p in model.parameters())

    # ---------- DeepSpeed ZeRO-2 + CPU offload ----------
    import deepspeed
    steps_per_epoch = max(1, n_train // args.gradaccum)
    epochs = int(math.ceil(args.epochs))
    total_steps = steps_per_epoch * epochs
    warmup = min(args.warmup, max(1, total_steps // 10))
    ds_config = {
        "train_micro_batch_size_per_gpu": 1,
        "gradient_accumulation_steps": args.gradaccum,
        "train_batch_size": 1 * args.gradaccum * world,
        "gradient_clipping": args.clip,
        "steps_per_print": 20,
        "bf16": {"enabled": True},
        "zero_optimization": {
            "stage": 2,
            "allgather_bucket_size": 2e8,
            "reduce_bucket_size": 2e8,
            "overlap_comm": True,
            "contiguous_gradients": True,
            "offload_optimizer": {"device": "cpu", "pin_memory": True},
        },
        "optimizer": {"type": "AdamW", "params": {"lr": args.lr, "betas": [0.9, 0.999],
                                                   "eps": 1e-8, "weight_decay": args.wd}},
        "scheduler": {"type": "WarmupDecayLR", "params": {
            "total_num_steps": total_steps, "warmup_min_lr": 0.0,
            "warmup_max_lr": args.lr, "warmup_num_steps": warmup}},
    }
    t0 = time.time()
    engine, opt, _, sch = deepspeed.initialize(model=model, config_params=ds_config,
                                               model_parameters=[p for p in model.parameters()])
    ds_init_s = time.time() - t0
    if rank == 0:
        print(f"[{args.tag}] params={n_params/1e9:.2f}B steps={total_steps} warmup={warmup} "
              f"load={load_s:.0f}s ds_init={ds_init_s:.0f}s enc={enc_s:.0f}s", flush=True)

    # ---------- 训练 ----------
    loss_curve, step_ts = [], []
    t0 = time.time()
    ntok = 0
    gstep = 0
    win = []
    for ep in range(epochs):
        rng = random.Random(args.seed + ep * 7919 + rank)
        order = list(range(n_train))
        rng.shuffle(order)
        order = order[:steps_per_epoch * args.gradaccum]
        for i in order:
            b = {k: v.to("npu") for k, v in batched[i].items()}
            out = engine(**b)
            loss = out.loss
            ntok += int(b["attention_mask"].sum().item())
            win.append(float(loss.item()))
            engine.backward(loss)   # deepspeed 内部已按 gas 平均化(engine.py:2101 scale_wrt_gas), 勿再手动除
            engine.step()
            if len(win) == args.gradaccum or i == order[-1]:
                gstep += 1
                loss_curve.append(sum(win) / len(win))
                step_ts.append(round(time.time() - t0, 1))
                win = []
                if rank == 0 and (gstep % 10 == 0 or gstep == total_steps):
                    try:
                        lr_now = sch.get_last_lr()[0]
                    except Exception:
                        lr_now = -1.0
                    print(f"[{args.tag}] step {gstep}/{total_steps} loss={loss_curve[-1]:.4f} "
                          f"lr={lr_now:.2e} elapsed={time.time()-t0:.0f}s "
                          f"peak={torch_npu.npu.max_memory_allocated()/1e9:.1f}GB", flush=True)
        if rank == 0:
            print(f"[{args.tag}] epoch {ep} done last_loss={loss_curve[-1] if loss_curve else 0:.4f} "
                  f"elapsed={time.time()-t0:.0f}s", flush=True)
    train_s = time.time() - t0

    peak = torch_npu.npu.max_memory_allocated() / 1e9
    tok_s = ntok / train_s if train_s > 0 else 0

    # ---------- 保存 ----------
    os.makedirs(args.out, exist_ok=True)
    ckpt = f"{args.out}/{args.tag}_ckpt"
    if rank == 0 and args.saveckpt:
        t0 = time.time()
        engine.module.save_pretrained(ckpt)
        tok.save_pretrained(ckpt)
        print(f"[{args.tag}] ckpt saved in {time.time()-t0:.0f}s -> {ckpt}", flush=True)

    res = {"tag": args.tag, "model": args.model, "dataset": args.dataset,
           "maxsamples": args.maxsamples, "lr": args.lr, "epochs": epochs,
           "gradaccum": args.gradaccum, "seqlen": args.seqlen, "maskprompt": args.maskprompt,
           "wd": args.wd, "clip": args.clip, "warmup": warmup, "world": world,
           "effective_batch": args.gradaccum * world,
           "n_params_B": round(n_params / 1e9, 3), "total_steps": total_steps,
           "n_train_per_rank": n_train, "ntok": ntok,
           "mean_loss_first10": round(sum(loss_curve[:10]) / max(1, len(loss_curve[:10])), 4),
           "mean_loss_last10": round(sum(loss_curve[-10:]) / max(1, len(loss_curve[-10:])), 4),
           "loss_curve": [round(x, 4) for x in loss_curve],
           "step_ts": step_ts,
           "train_s": round(train_s, 1), "tok_per_s": round(tok_s, 1),
           "peak_alloc_GB": round(peak, 2), "load_s": round(load_s, 1),
           "ds_init_s": round(ds_init_s, 1), "ckpt": ckpt if args.saveckpt else "",
           "torch": torch.__version__, "ds": deepspeed.__version__,
           "hostname": os.uname().nodename, "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
    if rank == 0:
        with open(f"{args.out}/{args.tag}.json", "w") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
        print(f"[{args.tag}] DONE last10={res['mean_loss_last10']} peak={peak:.2f}GB "
              f"tok/s={tok_s:.0f} steps={total_steps} train_s={res['train_s']}", flush=True)

    import torch.distributed as dist
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()

if __name__ == "__main__":
    main()