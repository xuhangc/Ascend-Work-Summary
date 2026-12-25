#!/bin/bash
# A11 能力缺陷治疗 sweep —— Qwen3-0.6B, 昇腾 910B2 单卡。
# 流程: 生成治疗数据 -> 基线评测 -> SFT 治疗 -> SFT 评测 -> GRPO 治疗 -> GRPO 评测。
# 评测统一用 A10 的 60 题探针(eval_a11.py 复用 a10_diagnose 的 PROBES/extract/verdict),
# 因此 a11_base 应复现 A10 的 0.6B 数字, a11_sft / a11_grpo 为治疗后对照。
#
# ⚠️ 教训(A04 踩坑): 必须先 `source env.sh` 再 `set -u`。env.sh 内部会 source CANN
#    set_env.sh, 该脚本在 set -u 已激活时会引用未定义变量并直接 exit(错误被 2>/dev/null
#    吞掉), 导致整个 sweep 静默早退。顺序不能反。
source /root/work/env.sh 2>/dev/null
set -u
set -e

HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
OUT=/root/work/results_a11
mkdir -p "$OUT"

echo "=== [1/6] 生成治疗数据(系数随机, 与 A10 评测 60 探针不重叠 => 无泄漏) ==="
python dataset_a11.py --n 40 --seed 42 --out a11_treatment.jsonl

echo "=== [2/6] 基线评测(未治疗; 应复现 A10 Qwen3-0.6B 数字) ==="
python eval_a11.py --adapter base --tag a11_base --out "$OUT"

echo "=== [3/6] SFT 治疗(格式正确的简洁解答, LoRA r8) ==="
python train_a11_sft.py --data a11_treatment.jsonl --tag a11_sft --out "$OUT" \
    --epochs 3 --lr 2e-4 --r 8 --alpha 16 --targets "q_proj,k_proj,v_proj,o_proj"

echo "=== [4/6] SFT 治疗后评测(A10 60 探针) ==="
python eval_a11.py --adapter "$OUT/a11_sft_adapter" --tag a11_sft --out "$OUT"

echo "=== [5/6] GRPO 治疗(格式感知奖励, G=4, KL=0) ==="
python train_grpo_a11.py --tag a11_grpo --out "$OUT" --G 4 --iters 8 --kl 0.0 --batch 8 --maxnew 160

echo "=== [6/6] GRPO 治疗后评测(A10 60 探针) ==="
python eval_a11.py --adapter "$OUT/a11_grpo_adapter" --tag a11_grpo --out "$OUT"

touch "$OUT/SWEEP-A11.done"
echo "A11-SWEEP-ALL-DONE"