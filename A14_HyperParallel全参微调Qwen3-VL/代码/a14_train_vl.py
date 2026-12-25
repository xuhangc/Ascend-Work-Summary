#!/usr/bin/env python3
"""A14: HyperParallel FSDP2 后端 Qwen3-VL-4B 全参微调 vs Torch FSDP1/DDP/单卡.

任务(whole.csv A14):
  - HyperParallel fully_shard(FSDP2式全切分) 作为 torch2.4 上唯一可用的 FSDP2 后端,
    对 Qwen3-VL-4B 做全参微调(语言塔36层+视觉塔24块全切分, 根单元收 embed/head/merger/norms)。
  - 理论+实测反推双卡全参显存(OOM 预判): 4 后端对照 hyperparallel/fsdp1/ddp/none(单卡)。
  - 收敛验证: 合成 颜色×形状 图文配对任务(训练24组合/持有12组合, 组合泛化), loss 曲线 + before/after 生成。
  - 对比采集: 步时 / 峰值 HBM / MFU 估计 / HCCL 通信带宽基准 + 通信占比估计。

用法:
  torchrun --nproc_per_node=2 a14_train_vl.py --backend hyperparallel --steps 80 --tag hp_2card
  python a14_train_vl.py --backend none --steps 80 --tag single_1card   (单卡, 不用 torchrun)
环境: source /root/work/env.sh; PYTHONPATH 需 prepend /root/work/tf4x (transformers 4.57.6)
"""
import argparse, json, math, os, random, sys, time

import torch
import torch_npu
import torch.distributed as dist

MP = "/root/work/models/Qwen3-VL-4B"
TMP = "/root/work/tmp/a14_data"
PEAK_TFLOPS_BF16 = 376e12  # 910B2 FP16/BF16 厂商标称 ~376 TFLOPS(假设值, 报告中注明)

COLORS = {"red": "红", "blue": "蓝", "green": "绿", "yellow": "黄", "purple": "紫", "orange": "橙"}
RGB = {"red": (220, 30, 30), "blue": (30, 60, 220), "green": (30, 170, 60),
       "yellow": (235, 200, 30), "purple": (150, 40, 190), "orange": (240, 130, 30)}
SHAPES = {"square": "方形", "circle": "圆形", "triangle": "三角形",
          "rectangle": "矩形", "diamond": "菱形", "star": "星形"}
Q_TEXT = "这张图片是什么颜色和形状？"


def make_image(color, shape, path):
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (336, 336), (250, 250, 250))
    d = ImageDraw.Draw(img)
    c = RGB[color]
    cx, cy, r = 168, 168, 110
    if shape == "square":
        d.rectangle([cx - r, cy - r, cx + r, cy + r], fill=c)
    elif shape == "circle":
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=c)
    elif shape == "triangle":
        d.polygon([(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)], fill=c)
    elif shape == "rectangle":
        d.rectangle([cx - r, cy - r // 2, cx + r, cy + r // 2], fill=c)
    elif shape == "diamond":
        d.polygon([(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)], fill=c)
    elif shape == "star":
        pts = []
        for k in range(10):
            ang = -math.pi / 2 + k * math.pi / 5
            rr = r if k % 2 == 0 else r * 0.45
            pts.append((cx + rr * math.cos(ang), cy + rr * math.sin(ang)))
        d.polygon(pts, fill=c)
    img.save(path)


def build_samples():
    combos = [(c, s) for c in COLORS for s in SHAPES]  # 36
    rng = random.Random(42)
    rng.shuffle(combos)
    train = combos[:24]
    heldout = combos[24:36]  # 12 组合泛化持有集
    os.makedirs(TMP, exist_ok=True)
    items = []
    for i, (color, shape) in enumerate(train + heldout):
        p = os.path.join(TMP, f"{i:02d}_{color}_{shape}.png")
        make_image(color, shape, p)
        ans = f"这是一张{COLORS[color]}的{SHAPES[shape]}图片。"
        items.append({"color": color, "shape": shape, "path": p, "answer": ans,
                      "heldout": i >= len(train)})
    return items[: len(train)], items[len(train):]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="hyperparallel", choices=["hyperparallel", "fsdp1", "ddp", "none"])
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="/root/work/results_a14")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    tag = args.tag or f"a14_{args.backend}"

    # ---------- dist init ----------
    distributed = "RANK" in os.environ
    rank = local_rank = world = 0
    if distributed:
        dist.init_process_group(backend="hccl")
        rank = dist.get_rank()
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        world = dist.get_world_size()
    torch.npu.set_device(local_rank)
    dev = f"npu:{local_rank}"
    is_main = rank == 0

    # ---------- model & processor ----------
    import transformers as tf_mod
    from transformers import AutoProcessor
    t_import = time.time()
    proc = AutoProcessor.from_pretrained(MP)
    cls = tf_mod.AutoModelForImageTextToText
    try:
        model = cls.from_pretrained(MP, dtype=torch.bfloat16)
    except TypeError:
        model = cls.from_pretrained(MP, torch_dtype=torch.bfloat16)
    model = model.to(dev)
    model.train()
    n_params = sum(p.numel() for p in model.parameters())
    peak_after_load = torch_npu.npu.max_memory_allocated() / 1e9
    if is_main:
        print(f"[{tag}] model loaded: {n_params/1e9:.3f}B params, peak_after_load={peak_after_load:.2f}GB, "
              f"load_s={time.time()-t_import:.1f}, tf={tf_mod.__version__}", flush=True)

    # ---------- backend wrap ----------
    shard_setup_s = 0.0
    mp_policy = None
    hp_sharded_ids = None
    fsdp1_ignored_ids = None
    if args.backend == "hyperparallel":
        from hyper_parallel import init_device_mesh, SkipDTensorDispatch
        from hyper_parallel.core.fully_shard.api import fully_shard
        mesh = init_device_mesh(device_type="npu", mesh_shape=(world,))
        t0 = time.time()
        inner = model.model
        # v2: 仅切分 36 个 text decoder 层。视觉塔(Conv3D patch_embed + pos_embed 插值)保持复制:
        # v1 实测 DTensor 包裹下 torch_npu 2.4 崩 CANN Conv3DBackpropFilter(E69999 Inner Error),
        # 且 pos_embed 插值 split 路径读出垃圾值(split_sizes=[-4.58e18])。
        # 复制参数(视觉塔+embed/lm_head/merger/norms)不走 HP reduce-scatter,
        # 由训练循环 backward 后的显式 all-reduce 保证跨 rank 同步(数据各 rank 相同)。
        for lyr in inner.language_model.layers:
            fully_shard(lyr, mesh=mesh)
        hp_sharded_ids = {id(p) for lyr in inner.language_model.layers for p in lyr.parameters()}
        shard_setup_s = time.time() - t0
        skip_ctx = SkipDTensorDispatch
        if is_main:
            n_sh = sum(p.numel() for lyr in inner.language_model.layers for p in lyr.parameters())
            print(f"[{tag}] fully_shard: 36 text layers only (vision+embed replicated, "
                  f"grad all-reduce per step), sharded={n_sh/1e9:.2f}B, setup_s={shard_setup_s:.1f}", flush=True)
    elif args.backend == "fsdp1":
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision, ShardingStrategy
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextDecoderLayer, Qwen3VLVisionBlock
        mp_policy = MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.float32, buffer_dtype=torch.bfloat16)
        def _vl_auto_wrap(module, recurse, nonwrapped_numel, **kw):
            # torch2.4 无 module_auto_wrap_policy(2.5+ 才加入), 等价自定义实现;
            # 注意 2.4 调用约定用关键字 nonwrapped_numel (后续版本改名 num_params)
            if recurse or nonwrapped_numel == 0:
                return False
            return isinstance(module, (Qwen3VLTextDecoderLayer, Qwen3VLVisionBlock))
        t0 = time.time()
        inner0 = model.model
        # v5: 视觉塔(Conv3D patch_embed/pos_embed)+embed+lm_head 排除出 FSDP 管理
        # (v3 flat-param / v4 use_orig_params 均崩 CANN Conv3DBackpropFilter "illegal format of x";
        #  排除后保持普通参数, backward 后显式 all-reduce 同步; 文本层仍由 FSDP1 切分)
        fsdp1_ignored = [inner0.visual, inner0.language_model.embed_tokens, model.lm_head]
        fsdp1_ignored_ids = {id(p) for m in fsdp1_ignored for p in m.parameters()}
        model = FSDP(model, auto_wrap_policy=_vl_auto_wrap, ignored_modules=fsdp1_ignored,
                     sharding_strategy=ShardingStrategy.FULL_SHARD, mixed_precision=mp_policy,
                     device_id=torch.device(dev), limit_all_gathers=True,
                     use_orig_params=True)
        shard_setup_s = time.time() - t0
        skip_ctx = None
        if is_main:
            print(f"[{tag}] FSDP1 wrap done, setup_s={shard_setup_s:.1f}", flush=True)
    elif args.backend == "ddp":
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank], broadcast_buffers=False)
        skip_ctx = None
    else:  # none
        skip_ctx = None

    # ---------- optimizer ----------
    opt = None
    if args.backend == "hyperparallel":
        try:
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
        except Exception as e:
            if is_main:
                print(f"[{tag}] AdamW failed ({e}), fallback Adam", flush=True)
            opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    # ---------- data ----------
    train_items, heldout_items = build_samples()
    def prepare(item):
        msgs_full = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": Q_TEXT}]},
                     {"role": "assistant", "content": [{"type": "text", "text": item["answer"]}]}]
        text_full = proc.apply_chat_template(msgs_full, tokenize=False)
        inputs = proc(text=[text_full], images=[item["path"]], return_tensors="pt")
        inputs = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in inputs.items()}
        inputs["labels"] = inputs["input_ids"].clone()  # 全 token loss(报告中注明未 mask prompt)
        return inputs

    def eval_loss(items):
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for it in items:
                o = model(**prepare(it))
                tot += o.loss.item(); n += 1
        model.train()
        return tot / max(1, n)

    # ---------- generation demo (仅 none 后端, 全参数可见) ----------
    gen_samples = []
    if args.backend == "none":
        def generate(item):
            model.eval()
            msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": Q_TEXT}]}]
            text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = proc(text=[text], images=[item["path"]], return_tensors="pt")
            inp = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in inp.items()}
            with torch.no_grad():
                oid = model.generate(**inp, max_new_tokens=48, do_sample=False)
            txt = proc.tokenizer.decode(oid[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)
            model.train()
            return txt.strip()
        for it in [train_items[0], train_items[7], heldout_items[0], heldout_items[6]]:
            gen_samples.append({"combo": f"{it['color']}_{it['shape']}", "heldout": it["heldout"],
                                "before": generate(it), "answer": it["answer"]})
        if is_main:
            print(f"[{tag}] gen-before done", flush=True)

    # ---------- HCCL comm benchmark ----------
    comm = {}
    if distributed:
        try:
            x = torch.randn(50 * 1024 * 1024, dtype=torch.bfloat16, device=dev)  # 100MB shard -> 200MB gathered
            out = [torch.empty_like(x) for _ in range(world)]
            for _ in range(3):
                dist.all_gather(out, x)
            torch.npu.synchronize(); t0 = time.time()
            for _ in range(5):
                dist.all_gather(out, x)
            torch.npu.synchronize(); ag_dt = (time.time() - t0) / 5
            comm["all_gather_GBps"] = round(x.numel() * 2 * world / 1e9 / ag_dt, 1)
            for _ in range(3):
                dist.all_reduce(x)
            torch.npu.synchronize(); t0 = time.time()
            for _ in range(5):
                dist.all_reduce(x)
            torch.npu.synchronize(); ar_dt = (time.time() - t0) / 5
            comm["all_reduce_GBps"] = round(x.numel() * 2 * (world - 1) / world / 1e9 / ar_dt, 1)
            del x, out
            torch_npu.npu.empty_cache()
        except Exception as e:
            comm["bench_error"] = str(e)[:200]

    # ---------- train loop ----------
    per_step = []
    oom = False; oom_msg = ""
    eval_before = eval_loss(heldout_items) if is_main or True else 0.0
    if is_main:
        print(f"[{tag}] eval_loss_before(heldout12)={eval_before:.4f}", flush=True)
    T0 = time.time()
    try:
        ctx = skip_ctx() if skip_ctx is not None else _nullcontext()
        with ctx:
            for step in range(args.steps):
                it = train_items[step % len(train_items)]
                inputs = prepare(it)
                torch.npu.synchronize(); t0 = time.time()
                opt.zero_grad(set_to_none=True)
                o = model(**inputs)
                o.loss.backward()
                if hp_sharded_ids is not None:
                    # HP: 复制参数(视觉塔+embed/lm_head/merger/norms)不走 FSDP reduce-scatter,
                    # backward 后显式 all-reduce(取平均)保证跨 rank 严格同步
                    for p in model.parameters():
                        if id(p) not in hp_sharded_ids and p.grad is not None:
                            dist.all_reduce(p.grad)
                            p.grad.div_(world)
                elif fsdp1_ignored_ids is not None:
                    # FSDP1 v5: ignored(复制)参数梯度显式 all-reduce 同步
                    for p in model.parameters():
                        if id(p) in fsdp1_ignored_ids and p.grad is not None:
                            dist.all_reduce(p.grad)
                            p.grad.div_(world)
                opt.step()
                torch.npu.synchronize(); dt = time.time() - t0
                rec = {"step": step, "loss": round(o.loss.item(), 4), "time_s": round(dt, 3),
                       "peak_GB": round(torch_npu.npu.max_memory_allocated() / 1e9, 2)}
                per_step.append(rec)
                if is_main and (step % 10 == 0 or step == args.steps - 1):
                    print(f"[{tag}] step {step} loss={rec['loss']} t={rec['time_s']}s peak={rec['peak_GB']}GB", flush=True)
    except Exception as e:
        if "memory" in str(e).lower() or "oom" in str(e).lower() or "Out of memory" in str(e):
            oom = True; oom_msg = str(e)[:300]
        else:
            raise
    wall = time.time() - T0
    eval_after = eval_loss(heldout_items)

    if args.backend == "none" and not oom:
        for g in gen_samples:
            for it in [train_items[0], train_items[7], heldout_items[0], heldout_items[6]]:
                if g["combo"] == f"{it['color']}_{it['shape']}":
                    g["after"] = generate(it)
        if is_main:
            print(f"[{tag}] gen-after done", flush=True)

    # ---------- metrics ----------
    peak_alloc = torch_npu.npu.max_memory_allocated() / 1e9
    peak_reserved = torch_npu.npu.max_memory_reserved() / 1e9
    toks = sum(len(train_items[s % len(train_items)]["answer"]) for s in range(0))  # placeholder
    seq_lens = []
    try:
        for it in train_items[:4]:
            seq_lens.append(prepare(it)["input_ids"].numel())
        avg_seq = sum(seq_lens) / len(seq_lens)
    except Exception:
        avg_seq = 64
    flops_step = 6 * n_params * avg_seq
    good = [r for r in per_step if not oom]
    achieved_tflops = (flops_step / (sum(r["time_s"] for r in good) / len(good)) / 1e12) if good and not oom else 0.0
    # 通信占比估计: 切分参数每步 all-gather(fwd)+reduce-scatter(bwd) 各一遍
    est = {}
    if distributed and comm and not oom:
        sharded_bytes = peak_after_load * 1e9 * 0.85  # ~85% 参数被切分(其余 embed/head/merger 复制)
        recv_per_step = 2 * sharded_bytes * (world - 1) / world
        t_comm = recv_per_step / (min(comm.get("all_gather_GBps", 30), comm.get("all_reduce_GBps", 15)) * 1e9)
        t_step = sum(r["time_s"] for r in good) / len(good) if good else 1
        est = {"recv_per_step_GB": round(recv_per_step / 1e9, 2), "est_comm_s_per_step": round(t_comm, 3),
               "step_s": round(t_step, 3), "comm_share_est": round(t_comm / t_step, 3),
               "note": "粗估: 按切分量/实测HCCL带宽; HP prefetch/overlap 使实际通信大部分被计算掩盖"}
    res = {
        "tag": tag, "backend": args.backend, "world": world if distributed else 1,
        "model": "Qwen3-VL-4B", "n_params_B": round(n_params / 1e9, 3),
        "steps": args.steps, "lr": args.lr, "bs": 1, "train_samples": len(train_items), "heldout_samples": len(heldout_items),
        "shard_setup_s": round(shard_setup_s, 1), "peak_after_load_GB": round(peak_after_load, 2),
        "peak_alloc_GB": round(peak_alloc, 2), "peak_reserved_GB": round(peak_reserved, 2),
        "oom": oom, "oom_msg": oom_msg, "wall_train_s": round(wall, 1),
        "eval_loss_before": round(eval_before, 4), "eval_loss_after": round(eval_after, 4),
        "loss_first10": round(sum(r["loss"] for r in per_step[:10]) / max(1, len(per_step[:10])), 4),
        "loss_last10": round(sum(r["loss"] for r in per_step[-10:]) / max(1, len(per_step[-10:])), 4),
        "avg_step_s": round(sum(r["time_s"] for r in good) / len(good), 3) if good else None,
        "achieved_TFLOPS": round(achieved_tflops, 1),
        "mfu_pct_assume_376TFLOPS": round(achieved_tflops / 376 * 100, 2) if achieved_tflops else 0,
        "comm_bench": comm, "comm_estimate": est, "gen_samples": gen_samples, "per_step": per_step,
        "versions": {"torch": torch.__version__, "torch_npu": torch_npu.__version__,
                     "transformers": tf_mod.__version__, "backend_repo": "hyper-parallel@main"},
    }
    if is_main:
        p = os.path.join(args.out, f"a14_{tag}.json")
        with open(p, "w") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
        print(f"[{tag}] DONE peak={peak_alloc:.2f}GB step={res['avg_step_s']}s "
              f"eval {eval_before:.4f}->{eval_after:.4f} oom={oom} -> {p}", flush=True)
    if distributed:
        dist.barrier()
        dist.destroy_process_group()


class _nullcontext:
    def __enter__(self): return self
    def __exit__(self, *a): return False


if __name__ == "__main__":
    main()