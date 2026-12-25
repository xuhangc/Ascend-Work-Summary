#!/bin/bash
# A04 DPO sweep driver — Qwen3-8B DPO 偏好对齐 on Ascend 910B2 (单卡/双卡)
# 维度: baseline(v1) + beta 消融{0.01,0.05,0.1,0.3} + 数据集 v2(更新) + LoRA-DDP双卡 + Full(DeepSpeed ZeRO-2)双卡
# 统一: maxsamples=256 epochs=2 seqlen=384 gradaccum=4 lr=1e-4 r=8 alpha=16 (LoRA); full 用相同 lr/数据
# ref logps 预计算缓存 → 每 run 仅 policy forward, 减半计算
set -u
source /root/work/env.sh 2>/dev/null
cd /root/work
OUT=/root/work/results_a04
LOG=$OUT/sweep_a04.log
mkdir -p "$OUT"
COMMON="--model /root/work/models/Qwen3-8B --maxsamples 256 --epochs 2 --seqlen 384 --gradaccum 4 --lr 1e-4 --lora_r 8 --alpha 16 --out $OUT"

run1() {  # 单卡 LoRA run; $1=tag, 其余透传
  local tag=$1; shift
  echo "=== RUN $tag $(date '+%H:%M:%S') ===" | tee -a "$LOG"
  python train_dpo.py --tag "$tag" --mode lora $COMMON "$@" >> "$LOG" 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then touch "$OUT/$tag.done"; else touch "$OUT/$tag.FAIL"; fi
  echo "=== DONE $tag rc=$rc $(date '+%H:%M:%S') ===" | tee -a "$LOG"
}

echo "SWEEP-A04-START $(date)" | tee -a "$LOG"

# 0. 冒烟(快速验证 loss下降+reward_acc上升, 失败即停暴露 bug)
echo "=== SMOKE a04_smoke $(date '+%H:%M:%S') ===" | tee -a "$LOG"
python train_dpo.py --tag a04_smoke --mode lora --dataset v1 --beta 0.1 \
  --model /root/work/models/Qwen3-8B --maxsamples 48 --epochs 1 --seqlen 384 \
  --gradaccum 4 --lr 1e-4 --lora_r 8 --alpha 16 --out "$OUT" >> "$LOG" 2>&1
echo "=== SMOKE rc=$? ===" | tee -a "$LOG"

# 1. baseline: v1, beta=0.1, 单卡 LoRA
run1 a04_base_v1   --dataset v1 --beta 0.1
# 2-4. beta 消融 (固定 v1/LoRA/单卡)
run1 a04_beta001   --dataset v1 --beta 0.01
run1 a04_beta005   --dataset v1 --beta 0.05
run1 a04_beta03    --dataset v1 --beta 0.3
# 5. 数据集更新: v2 (462 对, 11 类), beta=0.1
run1 a04_v2        --dataset v2 --beta 0.1

# 6. LoRA 双卡 DDP (vs 单卡 baseline)
echo "=== RUN a04_lora_ddp $(date '+%H:%M:%S') ===" | tee -a "$LOG"
torchrun --nproc_per_node=2 train_dpo.py --tag a04_lora_ddp --mode lora --ddp 1 \
  --dataset v1 --beta 0.1 $COMMON >> "$LOG" 2>&1
rc=$?; if [ $rc -eq 0 ]; then touch "$OUT/a04_lora_ddp.done"; else touch "$OUT/a04_lora_ddp.FAIL"; fi
echo "=== DONE a04_lora_ddp rc=$rc ===" | tee -a "$LOG"

# 7. 全参 DeepSpeed ZeRO-2 + CPU offload 双卡 (vs LoRA)
echo "=== RUN a04_full_ddp $(date '+%H:%M:%S') ===" | tee -a "$LOG"
torchrun --nproc_per_node=2 train_dpo.py --tag a04_full_ddp --mode full --ddp 1 \
  --dataset v1 --beta 0.1 $COMMON >> "$LOG" 2>&1
rc=$?; if [ $rc -eq 0 ]; then touch "$OUT/a04_full_ddp.done"; else touch "$OUT/a04_full_ddp.FAIL"; fi
echo "=== DONE a04_full_ddp rc=$rc ===" | tee -a "$LOG"

echo "SWEEP-A04-DONE $(date)" | tee -a "$LOG"
touch "$OUT/SWEEP-A04.done"