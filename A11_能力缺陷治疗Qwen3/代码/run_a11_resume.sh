#!/bin/bash
# run_a11_resume.sh — 第 8 次容器回收后的 A11 断点续跑(步骤 4-6)。
# 幸存(今日 06:22-06:35): 步骤1 治疗数据(a11_treatment.jsonl 120条) / 步骤2 基线评测
# (a11_a11_base_summary.json 06:33) / 步骤3 SFT 治疗(a11_sft.json: steps=45 loss 2.8455→0.0020
# peak=3.90GB 97.3s; adapter=a11_sft_adapter/ 06:35 新鲜)。
# 缺: 步骤4 SFT 评测 / 步骤5 GRPO 治疗 / 步骤6 GRPO 评测。旧 12-21 文件将被同名覆盖。
# 教训(固化): 先 source env.sh 再 set -u(env.sh 内部 source CANN set_env.sh 引用未定义变量)。
source /root/work/env.sh 2>/dev/null
set -u
set -e

HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
OUT=/root/work/results_a11
mkdir -p "$OUT"

echo "=== [4/6] SFT 治疗后评测(A10 60 探针) ==="
python eval_a11.py --adapter "$OUT/a11_sft_adapter" --tag a11_sft --out "$OUT"

echo "=== [5/6] GRPO 治疗(格式感知奖励, G=4, KL=0) ==="
python train_grpo_a11.py --tag a11_grpo --out "$OUT" --G 4 --iters 8 --kl 0.0 --batch 8 --maxnew 160

echo "=== [6/6] GRPO 治疗后评测(A10 60 探针) ==="
python eval_a11.py --adapter "$OUT/a11_grpo_adapter" --tag a11_grpo --out "$OUT"

touch "$OUT/SWEEP-A11.done"
echo "A11-SWEEP-ALL-DONE"
