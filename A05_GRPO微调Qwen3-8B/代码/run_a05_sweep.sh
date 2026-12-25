#!/bin/bash
# A05 GRPO sweep driver — Qwen3-8B GRPO on Ascend 910B2 (单卡/双卡)
# 维度: baseline(G4,kl0.04) + 组大小消融{G2,G8} + KL消融{kl0,kl0.1} + 双卡DDP
# 可验证奖励: 数学题答案对错(0/1), 组内相对优势免值网络
set -u
source /root/work/env.sh 2>/dev/null
cd /root/work
OUT=/root/work/results_a05
LOG=$OUT/sweep_a05.log
mkdir -p "$OUT"
COMMON="--model /root/work/models/Qwen3-8B --batch 8 --iters 6 --maxnew 48 --temp 0.9 --top_p 0.95 --clip 0.2 --lr 1e-4 --lora_r 8 --alpha 32 --n_prompts 96 --micro 8 --out $OUT"

run1() {  # 单卡; $1=tag, 其余透传
  local tag=$1; shift
  echo "=== RUN $tag $(date '+%H:%M:%S') ===" | tee -a "$LOG"
  python train_grpo.py --tag "$tag" $COMMON "$@" >> "$LOG" 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then touch "$OUT/$tag.done"; else touch "$OUT/$tag.FAIL"; fi
  echo "=== DONE $tag rc=$rc $(date '+%H:%M:%S') ===" | tee -a "$LOG"
}

echo "SWEEP-A05-START $(date)" | tee -a "$LOG"

# 0. 冒烟(快速验证 rollout+update+reward 上升, 失败即暴露 bug)
echo "=== SMOKE a05_smoke $(date '+%H:%M:%S') ===" | tee -a "$LOG"
python train_grpo.py --tag a05_smoke --model /root/work/models/Qwen3-8B \
  --batch 4 --G 2 --iters 2 --maxnew 32 --temp 0.9 --top_p 0.95 --clip 0.2 --kl 0.04 \
  --lr 1e-4 --lora_r 8 --alpha 32 --n_prompts 32 --micro 4 --out "$OUT" >> "$LOG" 2>&1
echo "=== SMOKE rc=$? ===" | tee -a "$LOG"

# 1. baseline: G=4, kl=0.04, 单卡
run1 a05_base     --G 4 --kl 0.04
# 2-3. 组大小消融
run1 a05_G2       --G 2 --kl 0.04
run1 a05_G8       --G 8 --kl 0.04
# 4-5. KL 系数消融
run1 a05_kl000    --G 4 --kl 0.0
run1 a05_kl010    --G 4 --kl 0.1
# 6. 双卡 DDP (vs 单卡 baseline)
echo "=== RUN a05_ddp $(date '+%H:%M:%S') ===" | tee -a "$LOG"
torchrun --nproc_per_node=2 train_grpo.py --tag a05_ddp --ddp 1 --G 4 --kl 0.04 $COMMON >> "$LOG" 2>&1
rc=$?; if [ $rc -eq 0 ]; then touch "$OUT/a05_ddp.done"; else touch "$OUT/a05_ddp.FAIL"; fi
echo "=== DONE a05_ddp rc=$rc ===" | tee -a "$LOG"

echo "SWEEP-A05-DONE $(date)" | tee -a "$LOG"
touch "$OUT/SWEEP-A05.done"