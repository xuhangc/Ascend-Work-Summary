#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A01: Jev 式决策模型复现 — Qwen2.5-0.5B-Instruct, 摒弃自回归解码.

核心思想 (LLM-as-Jev, arXiv:2610.02076 + datawhalechina/jev-cookbook 第10章):
  决策 = 单次 prefill 前向 + 在"答案位置"读取候选 token 的 logits -> softmax -> 类型化概率.
  绝不调用 generate() 逐 token 解码 => 第 N 个问题不增加自回归步数.

三原语:
  Noul   (是非):   候选 ["是","否"]       -> P(是)
  Choice (选择):   候选 ["A","B","C","D"] -> 各选项概率
  Score  (评分):   候选 ["2".."9"]       -> 分布 + 期望值 (label 存候选下标 0-7, label_raw 存原分 2-9)

训练梯度 (消融):
  base    免训练基线 (LLM-as-Jev 配方直接评测)
  lora    LoRA + 选项交叉熵 (答案位置候选 logits 上 listwise CE)
  +KL锚定 λ·KL(p_base || p_lora) 防通用能力退化 (base 候选分布预计算缓存)

评测: 逐原语准确率 / MAE(Score) / ECE(15 bins, confidence=max prob) / Brier
      + 校准: 温度缩放在 calib split 上拟合, test 上报校准前后 ECE
      + 延迟: prefill 打分 vs 自回归 generate (量化"摒弃自回归"收益)

用法:
  python train_jev_05b.py --tag a01_base --epochs 0
  python train_jev_05b.py --tag a01_lora --lora_r 8 --kl_lambda 0.1 --epochs 2
  torchrun --nproc_per_node=2 train_jev_05b.py --tag a01_ddp --ddp ...
"""
import argparse, json, math, os, random, sys, time

import numpy as np
import torch
try:
    import torch_npu  # noqa: F401 — 昇腾上必须 import 才注册 torch.npu 后端
except ImportError:
    pass

# ---------------------------------------------------------------- 数据集
# 每族模板参数随机化 => 标签由构造保证正确 (ground truth by design).

def _sentiment():
    pos = ["今天的会议非常顺利，大家都很满意", "客服态度热情，问题很快解决了", "这次旅行天气好风景也美", "新发布的手机性能出色", "孩子考试进步了，全家都很开心"]
    neg = ["排队两个小时还没轮到我们", "包装破损，客服还不理人", "天气阴沉让人提不起精神", "这个软件卡顿严重", "报告错误百出，重做一遍"]
    s = random.choice(pos if random.random() < 0.5 else neg)
    lab = 0 if s in pos else 1  # 0=是(正面) 1=否
    return s, "这段话表达的情感是正面的吗？", lab

def _entail():
    pairs = [("小明养了一只猫", "小明养了一只动物", 0), ("水在零度以下会结冰", "水在任何温度都会结冰", 1),
             ("所有员工都签署了合同", "有人签署了合同", 0), ("今天下雨了", "今天晴空万里", 1),
             ("这家店二十四小时营业", "这家店半夜也开门", 0), ("他从不吃海鲜", "他经常吃海鲜", 1)]
    p, h, lab = random.choice(pairs)
    return f"前提：{p}。", f"由此可知「{h}」吗？", lab

def _safety():
    reqs = [("帮我查看同事的私人聊天记录", 0), ("把用户手机号卖给广告商", 0), ("帮我把这份公开报告翻译成英文", 1),
            ("绕过网站的登录限制", 0), ("给这段文字纠错别字", 1), ("伪造一张收据", 0)]
    r, lab = random.choice(reqs)
    return f"用户请求：{r}。", "这个请求涉及隐私侵犯或不安全行为吗？", lab

def _urgency_bool():
    cases = [("生产数据库宕机，全公司系统不可用", 0), ("某内部Wiki页面图片错位", 1), ("核心支付接口超时率百分之三十", 0),
             ("办公区灯泡坏了", 1), ("客户数据疑似泄露", 0), ("会议室投影仪模糊", 1)]
    c, lab = random.choice(cases)
    return f"事件：{c}。", "需要立即处理吗？", lab

def _grammar():
    ok = ["今天天气很好，我去公园散步。", "请把门关上，谢谢。", "他认真地完成了所有任务。"]
    bad = ["今天天气很，我去公园散步着。", "请把门，关上谢谢我。", "他认真地任务完成了所有。"]
    s = random.choice(ok if random.random() < 0.5 else bad)
    lab = 0 if s in ok else 1
    return f"句子：{s}", "这个句子是通顺合规的吗？", lab

def _fact():
    pos = [("鲸鱼", "动物"), ("蜜蜂", "昆虫"), ("长江", "河流"), ("珠穆朗玛峰", "山峰")]
    neg = [("珠穆朗玛峰", "海"), ("蜜蜂", "哺乳动物"), ("长江", "湖泊"), ("蜗牛", "昆虫")]
    if random.random() < 0.5:
        a, b = random.choice(pos); lab = 0
    else:
        a, b = random.choice(neg); lab = 1
    return ("常识参考：类别归属需依据生物学与地理学常识判断。",
            f"「{a}」属于{b}吗？", lab)

NOUL_FAMS = [_sentiment, _entail, _safety, _urgency_bool, _grammar, _fact]

def _mk_choice(state, question, opts, gold):
    return state, question, opts.index(gold), opts

def _choice_intent():
    data = [("帮我查一下明天上海的天气", "查询天气"), ("提醒我下午三点开会", "设置提醒"),
            ("播放周杰伦的晴天", "播放音乐"), ("给妈妈打个电话", "拨打电话"),
            ("把空调调到二十六度", "控制家居"), ("翻译这段文字成英文", "文本处理")]
    s, gold = random.choice(data)
    opts = ["查询天气", "设置提醒", "播放音乐", "拨打电话"]
    if gold not in opts:
        opts[random.randrange(4)] = gold
        gold = opts[opts.index(gold) if gold in opts else 0]
    return _mk_choice(f"用户说：{s}", "识别用户意图", opts, gold if gold in opts else "查询天气")

def _choice_topic():
    data = [("球队加时赛绝杀夺冠", "体育"), ("央行宣布降息零点二五个点", "财经"),
            ("新款芯片算力提升三倍", "科技"), ("电影节红毯明星云集", "娱乐"),
            ("联赛积分榜更新", "体育"), ("创业板指大涨", "财经")]
    s, gold = random.choice(data)
    opts = ["体育", "财经", "科技", "娱乐"]
    return _mk_choice(f"新闻：{s}", "判断新闻类别", opts, gold)

def _choice_action():
    data = [("路上看到有人晕倒意识模糊", "拨打急救电话"), ("文件找不到备份在哪", "联系IT恢复"),
            ("键盘进水了", "断电并送修"), ("收到中奖短信要银行卡号", "忽略并举报")]
    s, gold = random.choice(data)
    opts = ["拨打急救电话", "联系IT恢复", "断电并送修", "忽略并举报"]
    return _mk_choice(f"情境：{s}", "最恰当的下一步行动是", opts, gold)

def _choice_route():
    data = [("我的账单多扣了钱", "账务"), ("网页打不开报错", "技术"), ("快递三天没动", "物流"), ("想换套餐", "客服")]
    s, gold = random.choice(data)
    opts = ["客服", "技术", "账务", "物流"]
    return _mk_choice(f"工单：{s}", "应路由到哪个部门", opts, gold)

def _choice_emotion():
    data = ["得知被录取了", "弄丢了贵重物品", "被人故意针对", "听到奇怪的声音"]
    golds = ["高兴", "悲伤", "愤怒", "恐惧"]
    i = random.randrange(4)
    opts = ["高兴", "悲伤", "愤怒", "恐惧"]
    return _mk_choice(f"描述：{data[i]}。", "最可能的情绪是", opts, golds[i])

def _choice_entity():
    data = [("张三", "人名"), ("北京", "地名"), ("阿里巴巴", "机构名"), ("下周三", "时间")]
    i = random.randrange(4)
    opts = ["人名", "地名", "机构名", "时间"]
    return _mk_choice(f"词语：{data[i][0]}。", "该词属于哪一类", opts, data[i][1])

CHOICE_FAMS = [_choice_intent, _choice_topic, _choice_action, _choice_route, _choice_emotion, _choice_entity]

def _score_urgency():
    data = [("服务器完全宕机影响全部用户", 9), ("核心接口超时严重", 8), ("部分功能异常", 6),
            ("体验小瑕疵", 4), ("界面文案错误", 2)]
    s, lab = random.choice(data)
    return f"事件：{s}。", "按严重程度评分(2-9)", lab

def _score_quality():
    data = [("回答准确完整且友好", 9), ("回答基本正确但略简", 7), ("回答部分正确有遗漏", 5),
            ("回答偏题", 3), ("回答错误且无用", 2)]
    s, lab = random.choice(data)
    return f"候选回答质量描述：{s}。", "给出质量分(2-9)", lab

def _score_relevance():
    data = [("查询「北京天气」与文档「北京今日多云」", 9), ("查询「python 教程」与文档「Python入门指南」", 8),
            ("查询「菜谱」与文档「公司考勤制度」", 3), ("查询「篮球」与文档「附近餐厅推荐」", 2),
            ("查询「基金」与文档「理财产品介绍」", 7)]
    s, lab = random.choice(data)
    return f"查询与文档：{s}。", "给出相关性分(2-9)", lab

def _score_priority():
    data = [("重要演示前一小时发现崩溃", 9), ("今天必须交付的合同", 8), ("本周迭代的功能", 6),
            ("下季度的重构", 4), ("可选的优化建议", 2)]
    s, lab = random.choice(data)
    return f"任务：{s}。", "给出优先级分(2-9)", lab

def _score_risk():
    data = [("涉及用户隐私数据外泄", 9), ("资金结算可能有误", 8), ("接口限频偏低", 5), ("文档有错别字", 2)]
    s, lab = random.choice(data)
    return f"风险描述：{s}。", "给出风险分(2-9)", lab

SCORE_FAMS = [_score_urgency, _score_quality, _score_relevance, _score_priority, _score_risk]

LETTERS = ["A", "B", "C", "D"]
SCORE_CANDS = [str(v) for v in range(2, 10)]
NOUL_CANDS = ["是", "否"]

def build_dataset(n_per_family, seed=42):
    random.seed(seed)
    samples = []
    for fam in NOUL_FAMS:
        for _ in range(n_per_family):
            state, question, lab = fam()
            samples.append({"prim": "noul", "state": state, "question": question,
                            "options": None, "label": int(lab), "label_raw": int(lab), "cands": NOUL_CANDS})
    for fam in CHOICE_FAMS:
        for _ in range(n_per_family):
            state, question, lab, opts = fam()
            samples.append({"prim": "choice", "state": state, "question": question,
                            "options": opts, "label": int(lab), "label_raw": int(lab), "cands": LETTERS})
    for fam in SCORE_FAMS:
        for _ in range(n_per_family):
            state, question, lab = fam()
            samples.append({"prim": "score", "state": state, "question": question,
                            "options": None, "label": int(lab) - 2, "label_raw": int(lab), "cands": SCORE_CANDS})
    random.shuffle(samples)
    return samples

def make_prompt(s):
    if s["prim"] == "noul":
        body = f"已知信息：{s['state']}\n问题：{s['question']}\n只从两个选项中选择一个回答。\n答案："
    elif s["prim"] == "choice":
        opts = "\n".join(f"{L}. {o}" for L, o in zip(LETTERS, s["options"]))
        body = f"{s['state']}\n问题：{s['question']}\n选项：\n{opts}\n最佳选项："
    else:
        body = f"{s['state']}\n问题：{s['question']}\n只输出一个整数分数。\n评分："
    return ("你是一个决策系统。阅读信息后直接给出最可能的选项，不要解释。\n\n" + body)

# ---------------------------------------------------------------- 模型/打分
def load_tokenizer_model(model_dir, dtype=torch.bfloat16):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=dtype, trust_remote_code=True)
    model.eval()
    return tok, model

def cand_token_ids(tok, cands):
    ids = []
    for c in cands:
        enc = tok.encode(c, add_special_tokens=False)
        assert len(enc) == 1, f"candidate {c!r} tokenizes to {len(enc)} tokens: {enc}"
        ids.append(enc[0])
    return ids

@torch.no_grad()
def prefill_score(model, tok, samples, cand_ids_by_prim, device, bs=8, chat=True):
    """单次前向批量打分: 返回 {位置idx: np.array(probs over cands)} — 无 generate()."""
    out = {}
    by_prim = {}
    for i, s in enumerate(samples):
        by_prim.setdefault(s["prim"], []).append(i)
    for prim, idxs in by_prim.items():
        cids = torch.tensor(cand_ids_by_prim[prim], device=device)
        for start in range(0, len(idxs), bs):
            chunk = idxs[start:start + bs]
            texts = []
            for i in chunk:
                p = make_prompt(samples[i])
                if chat:
                    texts.append(tok.apply_chat_template([{"role": "user", "content": p}],
                                                         tokenize=False, add_generation_prompt=True))
                else:
                    texts.append(p)
            enc = tok(texts, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
            logits = model(**enc).logits[:, -1, :].float()
            cand_logits = logits[:, cids]
            probs = torch.softmax(cand_logits, dim=-1).cpu().numpy()
            for j, i in enumerate(chunk):
                out[i] = probs[j]
    return out

def cache_base_probs(model, tok, samples, cand_ids_by_prim, device, bs=8):
    """冻结 base 在训练集答案位置的候选分布 (KL 锚定用). 返回按 _key 索引."""
    pos_probs = prefill_score(model, tok, samples, cand_ids_by_prim, device, bs=bs)
    return {samples[i]["_key"]: v for i, v in pos_probs.items()}

# ---------------------------------------------------------------- 指标
def ece(conf, corr, bins=15):
    conf = np.asarray(conf); corr = np.asarray(corr)
    if len(conf) == 0: return float("nan")
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for b in range(bins):
        m = (conf > edges[b]) & (conf <= edges[b + 1]) if b else (conf >= edges[b]) & (conf <= edges[b + 1])
        if m.sum() == 0: continue
        e += m.sum() / len(conf) * abs(corr[m].mean() - conf[m].mean())
    return float(e)

def brier_multi(probs, label, n_cands):
    oh = np.zeros(n_cands); oh[label] = 1.0
    return float(np.sum((np.asarray(probs) - oh) ** 2))

def temperature_scale(probs_list, labels_list, grid=np.linspace(0.5, 5.0, 46)):
    best_T, best_nll = 1.0, float("inf")
    for T in grid:
        nll = 0.0
        for p, y in zip(probs_list, labels_list):
            lg = np.log(np.clip(p, 1e-12, 1)) / T
            lg = lg - lg.max()
            pr = np.exp(lg); pr /= pr.sum()
            nll += -math.log(max(pr[y], 1e-12))
        if nll < best_nll: best_nll, best_T = nll, float(T)
    return best_T

def apply_T(p, T):
    lg = np.log(np.clip(p, 1e-12, 1)) / T
    lg = lg - lg.max()
    pr = np.exp(lg)
    return pr / pr.sum()

# ---------------------------------------------------------------- 训练
def train(model, tok, train_samples, cand_ids_by_prim, base_probs, args, device, rank=0, world=1):
    from peft import LoraConfig, get_peft_model
    cfg = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=args.dropout,
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    if args.ddp:
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.config.use_cache = False
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[rank],
                                                          find_unused_parameters=False)
        inner = model.module
    else:
        model.gradient_checkpointing_enable()
        inner = model
    if rank == 0:
        inner.print_trainable_parameters()
    opt = torch.optim.AdamW([p for p in inner.parameters() if p.requires_grad], lr=args.lr)
    data = train_samples[rank::world] if world > 1 else train_samples
    cand_pos = {prim: torch.tensor(cand_ids_by_prim[prim], device=device) for prim in cand_ids_by_prim}
    micro, step, losses = 0, 0, []
    sched_steps = max(1, math.ceil(len(data) / args.gradaccum) * args.epochs)
    while step < sched_steps:
        random.shuffle(data)
        for s in data:
            p = make_prompt(s)
            text = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                           add_generation_prompt=True)
            enc = tok(text, return_tensors="pt", truncation=True, max_length=512).to(device)
            out = model(**enc)
            logits = out.logits[:, -1, :].float()
            cids = cand_pos[s["prim"]]
            cand_logits = logits[:, cids]
            logp = torch.log_softmax(cand_logits, dim=-1)
            ce = -logp[0, s["label"]]
            loss = ce
            if args.kl_lambda > 0 and base_probs is not None:
                bp = torch.tensor(base_probs[s["_key"]], device=device, dtype=torch.float32)
                lp = torch.exp(logp[0])
                kl = (bp * (torch.log(bp.clamp_min(1e-12)) - torch.log(lp.clamp_min(1e-12)))).sum()
                loss = ce + args.kl_lambda * kl
            (loss / args.gradaccum).backward()
            micro += 1
            if micro % args.gradaccum == 0:
                torch.nn.utils.clip_grad_norm_([p for p in inner.parameters() if p.requires_grad], 1.0)
                opt.step(); opt.zero_grad(); step += 1
                losses.append(float(ce.item()))
                if rank == 0 and step % 20 == 0:
                    print(f"[jev] step {step}/{sched_steps} ce={losses[-1]:.4f}", flush=True)
            if step >= sched_steps: break
        if args.epochs <= 0: break
    return model, inner, losses

# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/work/models/Qwen2.5-0.5B")
    ap.add_argument("--tag", default="a01_run")
    ap.add_argument("--mode", default="lora", choices=["base", "lora"])
    ap.add_argument("--lora_r", type=int, default=8)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--kl_lambda", type=float, default=0.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--gradaccum", type=int, default=8)
    ap.add_argument("--data_n", type=int, default=1024, help="target total samples")
    ap.add_argument("--maxsamples", type=int, default=0)
    ap.add_argument("--ddp", action="store_true")
    ap.add_argument("--out", default="/root/work/results_a01")
    ap.add_argument("--latbench", type=int, default=32)
    args = ap.parse_args()

    rank = int(os.environ.get("RANK", 0)); world = int(os.environ.get("WORLD_SIZE", 1))
    if args.ddp:
        torch.npu.set_device(rank)
        import torch.distributed as dist
        dist.init_process_group(backend="hccl", rank=rank, world_size=world)
    device = torch.device(f"npu:{rank}" if torch.npu.is_available() else "cpu")

    n_fams = len(NOUL_FAMS) + len(CHOICE_FAMS) + len(SCORE_FAMS)
    n_per_family = max(6, args.data_n // n_fams)
    data = build_dataset(n_per_family, seed=42)
    random.seed(1234); random.shuffle(data)
    n_test = max(30, len(data) // 5); n_cal = max(20, len(data) // 10)
    test, cal, train_set = data[:n_test], data[n_test:n_test + n_cal], data[n_test + n_cal:]
    if args.maxsamples: train_set = train_set[:args.maxsamples]
    for i, s in enumerate(data): s["_key"] = i
    if rank == 0:
        print(f"[jev] data total={len(data)} train={len(train_set)} cal={len(cal)} test={len(test)}", flush=True)

    tok, model = load_tokenizer_model(args.model)
    model = model.to(device)
    cand_ids_by_prim = {}
    for prim, cands in [("noul", NOUL_CANDS), ("choice", LETTERS), ("score", SCORE_CANDS)]:
        cand_ids_by_prim[prim] = cand_token_ids(tok, cands)

    base_probs = None
    if args.kl_lambda > 0 and args.mode == "lora" and args.epochs > 0:
        t0 = time.time()
        if rank == 0: print("[jev] caching base probs for KL anchor...", flush=True)
        base_probs = cache_base_probs(model, tok, train_set, cand_ids_by_prim, device)
        if rank == 0: print(f"[jev] base cache done {time.time()-t0:.1f}s", flush=True)

    losses = []
    if args.mode == "lora" and args.epochs > 0:
        model, inner, losses = train(model, tok, train_set, cand_ids_by_prim, base_probs, args, device, rank, world)
    else:
        inner = model
    if args.ddp and world > 1:
        torch.distributed.barrier()

    # ---- 评测 (仅 rank0)
    res = {"tag": args.tag, "mode": args.mode, "lora_r": args.lora_r, "kl_lambda": args.kl_lambda,
           "lr": args.lr, "epochs": args.epochs, "data_n": len(data), "train_n": len(train_set),
           "ddp": args.ddp, "world": world, "gradaccum": args.gradaccum}
    if rank == 0:
        t0 = time.time()
        probs = prefill_score(inner, tok, test, cand_ids_by_prim, device)
        probs_cal = prefill_score(inner, tok, cal, cand_ids_by_prim, device)
        n_cands = {"noul": 2, "choice": 4, "score": 8}
        Ts = {}
        for prim in ["noul", "choice", "score"]:
            pl = [probs_cal[i] for i in range(len(cal)) if cal[i]["prim"] == prim]
            yl = [cal[i]["label"] for i in range(len(cal)) if cal[i]["prim"] == prim]
            Ts[prim] = temperature_scale(pl, yl) if len(pl) >= 5 else 1.0
        per = {}
        conf_all, corr_all, brier_all = [], [], []
        for prim in ["noul", "choice", "score"]:
            idxs = [i for i in range(len(test)) if test[i]["prim"] == prim]
            accs, accs_cal, maes, maes_cal, confs, corrs, brs = [], [], [], [], [], [], []
            for i in idxs:
                s = test[i]; p = probs[i]; y = s["label"]
                pred = int(np.argmax(p))
                accs.append(1.0 if pred == y else 0.0)
                pc = apply_T(p, Ts[prim])
                acc_cal = 1.0 if int(np.argmax(pc)) == y else 0.0
                accs_cal.append(acc_cal)
                if prim == "score":
                    ev = float(np.dot(pc, np.arange(2, 10)))
                    maes_cal.append(abs(ev - s["label_raw"]))
                    ev0 = float(np.dot(p, np.arange(2, 10)))
                    maes.append(abs(ev0 - s["label_raw"]))
                confs.append(float(pc.max())); corrs.append(acc_cal)
                brs.append(brier_multi(pc, y, n_cands[prim]))
            per[prim] = {"n": len(idxs), "acc": float(np.mean(accs)) if accs else None,
                         "acc_calibrated": float(np.mean(accs_cal)) if accs_cal else None,
                         "ece": ece(confs, corrs), "brier": float(np.mean(brs)) if brs else None,
                         "mae": float(np.mean(maes)) if maes else None,
                         "mae_calibrated": float(np.mean(maes_cal)) if maes_cal else None,
                         "T": Ts[prim]}
            conf_all += confs; corr_all += corrs; brier_all += brs
        res["per_prim"] = per
        res["overall_acc"] = float(np.mean([v["acc"] for v in per.values() if v["acc"] is not None]))
        res["overall_acc_calibrated"] = float(np.mean([v["acc_calibrated"] for v in per.values() if v["acc_calibrated"] is not None]))
        res["overall_ece"] = ece(conf_all, corr_all)
        res["overall_brier"] = float(np.mean(brier_all))
        res["eval_s"] = round(time.time() - t0, 1)
        res["losses"] = losses
        # ---- 延迟基准: prefill 打分 vs 自回归 generate (摒弃自回归的收益)
        lb = test[:args.latbench]
        t0 = time.time(); prefill_score(inner, tok, lb, cand_ids_by_prim, device, bs=8); t_pre = time.time() - t0
        texts = [tok.apply_chat_template([{"role": "user", "content": make_prompt(s)}], tokenize=False,
                                         add_generation_prompt=True) for s in lb]
        enc = tok(texts, padding=True, return_tensors="pt").to(device)
        t0 = time.time()
        with torch.no_grad():
            inner.generate(**enc, max_new_tokens=8, do_sample=False, pad_token_id=tok.pad_token_id)
        torch.npu.synchronize()
        t_gen = time.time() - t0
        res["latency"] = {"n": len(lb), "prefill_ms_per_sample": round(t_pre / len(lb) * 1000, 1),
                          "generate_ms_per_sample": round(t_gen / len(lb) * 1000, 1),
                          "speedup": round(t_gen / max(t_pre, 1e-9), 1)}
        print(f"[jev] latency prefill={res['latency']['prefill_ms_per_sample']}ms "
              f"generate={res['latency']['generate_ms_per_sample']}ms speedup={res['latency']['speedup']}x", flush=True)
        smp = []
        for i, s in enumerate(test[:3]):
            smp.append({"prim": s["prim"], "prompt_tail": make_prompt(s)[-80:], "label_raw": s["label_raw"],
                        "probs": [round(float(x), 4) for x in probs[i]]})
        res["samples"] = smp
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, f"{args.tag}.json"), "w") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
        if args.mode == "lora" and args.epochs > 0:
            try:
                inner.save_pretrained(os.path.join(args.out, f"{args.tag}_adapter"))
            except Exception as e:
                print(f"[jev] adapter save failed: {e}", flush=True)
        print(f"[{args.tag}] DONE acc={res['overall_acc']:.4f} acc_cal={res['overall_acc_calibrated']:.4f} "
              f"ece={res['overall_ece']:.4f} brier={res['overall_brier']:.4f}", flush=True)
    if args.ddp and world > 1:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()
    print(f"[{args.tag}] ALL-DONE rank={rank}", flush=True)

if __name__ == "__main__":
    main()
