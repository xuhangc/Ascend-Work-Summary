# -*- coding: utf-8 -*-
# A03 LoRA 微调训练 harness (Qwen3-8B, 昇腾910B2)
# 支持: LoRA r/alpha/target_modules 消融, 单卡/DDP双卡, 合成中文指令数据集(可换真实JSONL)
# 用法(单卡): python train_lora_ablation.py --r 8 --alpha 16 --tag base
# 用法(双卡): torchrun --nproc_per_node=2 train_lora_ablation.py --r 8 --alpha 16 --tag ddp --ddp
import os, sys, json, time, math, random, argparse
import torch
import torch_npu
torch_npu.npu.set_device(int(os.environ.get("LOCAL_RANK", 0)) if "--ddp" in sys.argv else 0)

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="/root/work/models/Qwen3-8B")
    p.add_argument("--r", "--lora_r", type=int, default=8, dest="r")  # --lora_r: 避开 torchrun 对 --r 的前缀歧义(DDP用)
    p.add_argument("--alpha", type=int, default=16)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--targets", default="q_proj,k_proj,v_proj,o_proj")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--bs", type=int, default=4)
    p.add_argument("--gradaccum", type=int, default=4)
    p.add_argument("--seqlen", type=int, default=256)
    p.add_argument("--maxsamples", type=int, default=400)
    p.add_argument("--data", default="")  # JSONL: {"instruction":..,"output":..}; 空=合成
    p.add_argument("--tag", default="run")
    p.add_argument("--ddp", action="store_true")
    p.add_argument("--out", default="/root/work/a03_runs")
    return p.parse_args()

# ---------- 合成中文指令数据集 (多样化, 可学习) ----------
CATS = ["翻译", "数学", "摘要", "分类", "常识问答", "改写", "代码", "逻辑推理"]
def _translatable():
    vocab = [("春天来了，花开了。", "Spring is here, and the flowers are blooming."),
             ("他每天早上跑步。", "He runs every morning."),
             ("这本书很有趣。", "This book is very interesting."),
             ("天气越来越冷了。", "The weather is getting colder."),
             ("我喜欢喝咖啡。", "I like drinking coffee."),
             ("请耐心等待。", "Please be patient."),
             ("会议推迟到明天。", "The meeting is postponed to tomorrow."),
             ("这个问题很难解决。", "This problem is hard to solve."),
             ("她是一名优秀的工程师。", "She is an excellent engineer."),
             ("城市的夜晚很漂亮。", "The city nights are beautiful.")]
    return random.choice(vocab)
def _math():
    a, b = random.randint(2, 50), random.randint(2, 50)
    op = random.choice(["+", "-", "*"])
    ans = a + b if op == "+" else (a - b if op == "-" else a * b)
    return (f"计算：{a} {op} {b} = ?", f"{a} {op} {b} = {ans}。")
def _summarize():
    text = random.choice([
        "昇腾910B是华为自研的AI芯片，采用达芬奇架构，主要用于大模型训练和推理，算力强劲。",
        "LoRA是一种参数高效微调方法，只训练注入的低秩矩阵，冻结原模型权重，显存占用小。",
        "上下文并行是把长序列切分到多张卡上计算，再通信聚合注意力结果的技术。"])
    return ("请为一句话写摘要：" + text, "摘要：" + text[:18] + "……")
def _classify():
    txt, lab = random.choice([("这个产品太好用了，非常喜欢！", "正面"), ("太差了，后悔购买。", "负面"),
                              ("还行吧，一般般。", "中性"), ("服务很棒，下次还来。", "正面"), ("质量糟糕，浪费钱。", "负面")])
    return (f"判断情感极性：{txt}", f"情感极性：{lab}。")
def _qa():
    q, a = random.choice([("中国的首都是哪里？", "中国的首都是北京。"), ("水在多少摄氏度沸腾？", "水在标准大气压下100摄氏度沸腾。"),
                          ("地球上最大的海洋是？", "地球上最大的海洋是太平洋。"), ("光合作用的产物主要是？", "光合作用的产物主要是氧气和葡萄糖。")])
    return (q, a)
def _rewrite():
    s = random.choice(["请帮我修改一下这段话，让它更正式。", "把下面的句子改写得更简洁。"])
    return (s + " 原句：这个东西真的特别好用。", "改写：该产品性能优异，值得推荐。")
def _code():
    q, a = random.choice([("用Python写一个冒泡排序。", "def bubble_sort(a):\n    for i in range(len(a)):\n        for j in range(len(a)-1-i):\n            if a[j]>a[j+1]: a[j],a[j+1]=a[j+1],a[j]\n    return a"),
                          ("用Python求列表平均值。", "def avg(xs): return sum(xs)/len(xs)"),
                          ("用Python判断素数。", "def is_prime(n): return n>1 and all(n%i for i in range(2,int(n**0.5)+1))")])
    return (q, a)
def _logic():
    q, a = random.choice([("小明比小红高，小红比小刚高，谁最高？", "小明最高。"),
                          ("所有猫都哺乳，加菲是猫，所以加菲哺乳？", "是的，加菲哺乳。"),
                          ("如果下雨就带伞，今天下雨了，要带伞吗？", "要带伞。")])
    return (q, a)
GEN = [_translatable, _math, _summarize, _classify, _qa, _rewrite, _code, _logic]
def build_synthetic(n):
    data = []
    for i in range(n):
        ins, out = random.choice(GEN)()
        data.append({"instruction": ins, "output": out, "cat": "syn"})
    return data
def load_data(args):
    random.seed(42)
    if args.data and os.path.exists(args.data):
        data = [json.loads(l) for l in open(args.data) if l.strip()]
    else:
        data = build_synthetic(args.maxsamples)
    return data

def main():
    args = parse_args()
    rank = int(os.environ.get("LOCAL_RANK", 0)) if args.ddp else 0
    world = int(os.environ.get("WORLD_SIZE", 1)) if args.ddp else 1
    torch_npu.npu.set_device(rank)
    if args.ddp:
        import torch.distributed as dist
        if not dist.is_initialized():
            dist.init_process_group(backend="hccl")
        rank = dist.get_rank(); world = dist.get_world_size()
        torch_npu.npu.set_device(rank)
        if rank == 0: print(f"[ddp] init world={world}", flush=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import get_peft_model, LoraConfig, TaskType
    tok = AutoTokenizer.from_pretrained(args.model)
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).to(f"npu:{rank}")
    # DDP 与 reentrant gradient checkpointing 冲突(RuntimeError: Expected to mark a variable ready only once;
    # reentrant backward 复用参数). DDP 用 use_reentrant=False 规避; 单卡保持默认(与已完成6个run一致)
    if args.ddp:
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:  # 旧版 transformers 无此 kwarg: DDP 下不开 checkpointing(显存充足)
            model.config.use_cache = False
    else:
        model.gradient_checkpointing_enable()
    targets = args.targets.split(",")
    cfg = LoraConfig(task_type=TaskType.CAUSAL_LM, r=args.r, lora_alpha=args.alpha,
                     lora_dropout=args.dropout, target_modules=targets)
    model = get_peft_model(model, cfg)
    if args.ddp:
        import torch.distributed as dist
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[rank], find_unused_parameters=True)
        _inner = model.module
    else:
        _inner = model
    model.train()
    nt = sum(p.numel() for p in _inner.parameters() if p.requires_grad)
    if rank == 0:
        print(f"[{args.tag}] loaded {time.time()-t0:.1f}s trainable={nt} r={args.r} alpha={args.alpha} targets={targets}", flush=True)
    data = load_data(args)
    # held-out split: 固定种子shuffle, 末尾n_eval仅作评估(不参与训练), 避免数据泄漏
    random.seed(1234); data = list(data); random.shuffle(data)
    n_eval = min(20, max(4, len(data) // 10))
    eval_data = data[-n_eval:]; train_data = data[:-n_eval]
    def prep(ex):
        prompt = f"### 指令:\n{ex['instruction']}\n### 回答:\n{ex['output']}"
        e = tok(prompt, return_tensors="pt", truncation=True, max_length=args.seqlen)
        return {"input_ids": e["input_ids"].to(f"npu:{rank}"), "attention_mask": e["attention_mask"].to(f"npu:{rank}"),
                "labels": e["input_ids"].clone().to(f"npu:{rank}")}
    batched = [prep(ex) for ex in train_data]
    if args.ddp:
        batched = batched[rank::world]
    opt = torch.optim.AdamW([p for p in _inner.parameters() if p.requires_grad], lr=args.lr)
    steps_per_epoch = max(1, len(batched) // args.gradaccum)  # microbatch=1, 有效batch=gradaccum
    total_steps = int(steps_per_epoch * args.epochs)
    torch_npu.npu.reset_peak_memory_stats()
    losses, t0, ntok = [], time.time(), 0
    step = 0
    micro = 0
    for ep in range(int(math.ceil(args.epochs))):
        order = list(range(len(batched))); random.shuffle(order)
        opt.zero_grad()
        for idx in order:
            b = batched[idx]
            o = model(**b)
            (o.loss / args.gradaccum).backward()
            ntok += int(b["attention_mask"].sum().item())
            micro += 1
            if micro % args.gradaccum == 0:
                torch.nn.utils.clip_grad_norm_([p for p in _inner.parameters() if p.requires_grad], 1.0)
                opt.step(); opt.zero_grad(); step += 1
                losses.append(round(o.loss.item(), 4))
                if step >= total_steps: break
        if step >= total_steps: break
    dt = time.time() - t0
    peak = torch_npu.npu.max_memory_allocated() / 1e9
    # 评估: held-out loss + 生成样例 (仅rank0, 用未包裹模型_inner)
    if args.ddp:
        import torch.distributed as dist
        dist.barrier()
    eval_loss = 0.0
    gen_samples = []
    if rank == 0:
        _inner.eval()
        eval_ex = eval_data
        with torch.no_grad():
            for ex in eval_ex:
                b = prep(ex); o = _inner(**b); eval_loss += o.loss.item()
        eval_loss /= len(eval_ex)
        for ex in eval_data[:3]:
            p = tok(f"### 指令:\n{ex['instruction']}\n### 回答:\n", return_tensors="pt").to(f"npu:{rank}")
            with torch.no_grad():
                g = _inner.generate(**p, max_new_tokens=48, do_sample=False, pad_token_id=tok.eos_token_id)
            gen_samples.append({"instruction": ex["instruction"], "gold": ex["output"],
                                "gen": tok.decode(g[0][p["input_ids"].shape[1]:], skip_special_tokens=True)})
    res = {"tag": args.tag, "model": args.model, "mode": "lora", "r": args.r, "alpha": args.alpha,
           "dropout": args.dropout, "targets": targets, "lr": args.lr, "epochs": args.epochs,
           "gradaccum": args.gradaccum, "seqlen": args.seqlen, "ddp": args.ddp, "world": world,
           "effective_batch": args.gradaccum, "trainable": nt, "total_steps": step,
           "final_loss": losses[-1] if losses else None,
           "mean_loss_first10": round(sum(losses[:10]) / max(1, len(losses[:10])), 4),
           "mean_loss_last10": round(sum(losses[-10:]) / max(1, len(losses[-10:])), 4),
           "eval_loss": round(eval_loss, 4), "losses": losses, "gen_samples": gen_samples,
           "train_s": round(dt, 1), "tok_per_s": round(ntok / dt, 1) if dt > 0 else 0,
           "peak_alloc_GB": round(peak, 2),
           "data": "synthetic" if not (args.data and os.path.exists(args.data)) else args.data}
    os.makedirs(args.out, exist_ok=True)
    if rank == 0:
        with open(f"{args.out}/{args.tag}.json", "w") as f: json.dump(res, f, ensure_ascii=False, indent=2)
        _inner.save_pretrained(f"{args.out}/{args.tag}_adapter")
        tok.save_pretrained(f"{args.out}/{args.tag}_adapter")
        print(f"[{args.tag}] DONE eval_loss={eval_loss:.4f} peak={peak:.2f}GB tok/s={ntok/dt:.0f} steps={step}", flush=True)
        print("GEN:", json.dumps(gen_samples, ensure_ascii=False)[:400], flush=True)
    if args.ddp:
        import torch.distributed as dist
        dist.barrier()
        dist.destroy_process_group()

if __name__ == "__main__":
    main()