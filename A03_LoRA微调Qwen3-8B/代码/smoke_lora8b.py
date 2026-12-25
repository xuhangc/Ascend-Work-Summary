# Qwen3-8B LoRA 单卡训练冒烟测试: 验证显存可行+速度, 用合成中文指令数据(不依赖下载)
import time, torch, torch_npu, json
torch_npu.npu.set_device(0)
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import get_peft_model, LoraConfig, TaskType

MP = "/root/work/models/Qwen3-8B"
print("=== load tokenizer+model (bf16) ===", flush=True)
tok = AutoTokenizer.from_pretrained(MP)
t0 = time.time()
model = AutoModelForCausalLM.from_pretrained(MP, torch_dtype=torch.bfloat16).to("npu:0")
print(f"loaded in {time.time()-t0:.1f}s", flush=True)

cfg = LoraConfig(task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=16, lora_dropout=0.05,
                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
model = get_peft_model(model, cfg)
model.train()
nt = sum(p.numel() for p in model.parameters() if p.requires_grad)
tot = sum(p.numel() for p in model.parameters())
print(f"trainable={nt} ({100*nt/tot:.3f}%) total={tot}", flush=True)

# 合成中文指令样本 (instruction -> output), 仅验证训练路径
data = [
    ("请把下面句子翻译成英文：今天天气很好。", "The weather is very nice today."),
    ("写一首关于春天的五言绝句。", "春风吹柳绿，细雨润花红。燕归寻旧巢，万物复苏中。"),
    ("解释什么是光年。", "光年是光在真空中一年内走过的距离，是长度单位而非时间单位。"),
    ("将下列数字排序：3, 1, 4, 1, 5。", "排序结果：1, 1, 3, 4, 5。"),
    ("用一句话概括昇腾910B的特点。", "昇腾910B是华为自研的高性能AI训练与推理芯片。"),
]
def prep(examples):
    out = []
    for ins, resp in examples:
        prompt = f"### 指令:\n{ins}\n### 回答:\n{resp}"
        enc = tok(prompt, return_tensors="pt", truncation=True, max_length=256)
        labels = enc["input_ids"].clone()
        out.append({"input_ids": enc["input_ids"].to("npu:0"),
                    "attention_mask": enc["attention_mask"].to("npu:0"),
                    "labels": labels.to("npu:0")})
    return out
batch = prep(data)

opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
torch_npu.npu.reset_peak_memory_stats()
print("=== 5-step LoRA train ===", flush=True)
losses = []
t0 = time.time()
ntok = 0
for step in range(5):
    b = batch[step % len(batch)]
    o = model(**b)
    o.loss.backward()
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
    opt.step(); opt.zero_grad()
    losses.append(round(o.loss.item(), 4))
    ntok += int(b["attention_mask"].sum().item())
dt = time.time() - t0
peak = torch_npu.npu.max_memory_allocated() / 1e9
peak_r = torch_npu.npu.max_memory_reserved() / 1e9
print(f"losses={losses} decreasing={losses[-1]<losses[0]}", flush=True)
print(f"time={dt:.2f}s ({dt/5*1000:.0f}ms/step) tok/s={ntok/dt:.0f}", flush=True)
print(f"peak_alloc={peak:.2f}GB peak_reserved={peak_r:.2f}GB", flush=True)
res = {"model": "Qwen3-8B", "mode": "lora", "r": 8, "trainable": nt, "total": tot,
       "losses": losses, "decreasing": bool(losses[-1] < losses[0]),
       "ms_per_step": round(dt/5*1000, 1), "tok_per_s": round(ntok/dt, 1),
       "peak_alloc_GB": round(peak, 2), "peak_reserved_GB": round(peak_r, 2)}
with open("/root/work/results_smoke_lora8b.json", "w") as f:
    json.dump(res, f, ensure_ascii=False, indent=2)
print("SMOKE-DONE", json.dumps(res, ensure_ascii=False), flush=True)