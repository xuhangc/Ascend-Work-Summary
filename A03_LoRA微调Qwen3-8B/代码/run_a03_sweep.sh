#!/bin/bash
# A03: Qwen3-8B LoRA 单卡/双卡微调消融扫描 (NPU 910B2)
# 维度: rank r∈{4,8,16,32} × 注入目标{q,v | q,k,v,o | 全linear} × {单卡, DDP双卡}
# 每个run写 results_a03/<tag>.json; 全部完成写 SWEEP.done
set -u
source /root/work/env.sh 2>/dev/null
cd /root/work
OUT=/root/work/results_a03
mkdir -p "$OUT"
rm -f "$OUT/SWEEP.done"
PY=python
# 统一训练超参 (合成中文指令数据, 聚焦方法论对比)
COMMON="--maxsamples 256 --epochs 2 --seqlen 256 --gradaccum 4 --lr 2e-4 --out $OUT"
QKVO="q_proj,k_proj,v_proj,o_proj"

echo "=== A03 sweep start $(date) ==="
run() { echo "--- [$1] $(date +%H:%M:%S) ---"; shift; $PY "$@" || echo "FAIL: $*"; }

# 1) rank 扫描 (targets=q,k,v,o 固定)
run r8  train_lora_ablation.py --tag a03_r8_qkvo  --lora_r 8  --alpha 16 --targets "$QKVO" $COMMON
run r4  train_lora_ablation.py --tag a03_r4_qkvo  --lora_r 4  --alpha 8  --targets "$QKVO" $COMMON
run r16 train_lora_ablation.py --tag a03_r16_qkvo --lora_r 16 --alpha 32 --targets "$QKVO" $COMMON
run r32 train_lora_ablation.py --tag a03_r32_qkvo --lora_r 32 --alpha 64 --targets "$QKVO" $COMMON

# 2) 注入目标消融 (r=8 固定)
run qv    train_lora_ablation.py --tag a03_r8_qv    --lora_r 8 --alpha 16 --targets q_proj,v_proj $COMMON
run all   train_lora_ablation.py --tag a03_r8_all   --lora_r 8 --alpha 16 --targets q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj $COMMON

# 3) DDP 双卡 (基线配置 r=8, q,k,v,o)
# 注: 全脚本统一用 --lora_r (train脚本中 "--r" 的别名, dest仍为r); 因 torchrun 会把 --r 当作自身选项(--rdzv-*/--role/--)的前缀而报歧义错, DDP 必须用 --lora_r
echo "--- [ddp] $(date +%H:%M:%S) ---"
torchrun --nproc_per_node=2 train_lora_ablation.py --tag a03_r8_qkvo_ddp --lora_r 8 --alpha 16 --targets "$QKVO" --ddp $COMMON || echo "FAIL: ddp"

echo "=== A03 sweep done $(date) ==="
touch "$OUT/SWEEP.done"