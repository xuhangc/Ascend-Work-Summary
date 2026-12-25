#!/bin/bash
# A02 sweep driver: 顺序执行全部 run(可断点续跑: 有 .done 标记则跳过)
# 基线 = v1 + lr1e-5 + ep2 + 双卡 + mask-on; 其余均为单因子消融
# 注意: 不能开 set -u —— CANN set_env.sh 引用未设置的 $PYTHONPATH,
# set -u 下直接 "unbound variable" 中止(2026-12-21 实测 SWEEP-EXIT=1)
set +u
export PYTHONPATH="${PYTHONPATH:-}"
cd /root/work/ascend-lab/a02
source /root/work/env.sh
export OMP_NUM_THREADS=64          # CPUAdam 线程数(双卡 2×64=128 < 192 vCPU)
OUT=/root/work/results_a02
DATA=/root/work/a02_data
BASE=/root/work/models/Qwen3-8B
mkdir -p "$OUT"
LOG=$OUT/sweep.log
mark() { touch "$OUT/$1.done"; }
have() { [ -f "$OUT/$1.done" ]; }

# ---- 0) 数据准备(幂等) ----
python dataset_sft.py >> "$LOG" 2>&1 && mark data
echo "=== A02 SWEEP START $(date) ===" >> "$LOG"

# ---- 1) base 评估(不训练) ----
if ! have eval_base; then
  echo "=== START eval_base $(date) ===" >> "$LOG"
  python eval_probes.py --model "$BASE" --tag base --out "$OUT" --data "$DATA" >> "$LOG" 2>&1
  echo "=== EXIT=$? eval_base $(date) ===" >> "$LOG"
  mark eval_base
fi

# ---- 2) 训练 run: train(tag dataset lr epochs ga [extra args...]) ----
train_run() {
  local tag=$1 ds=$2 lr=$3 ep=$4 ga=$5; shift 5
  if have "$tag"; then echo "[skip-train] $tag" >> "$LOG"; return; fi
  echo "=== START $tag $(date) ===" >> "$LOG"
  torchrun --nproc_per_node=2 train_sft_full.py --tag "$tag" --dataset "$ds" --lr "$lr" \
    --epochs "$ep" --gradaccum "$ga" --out "$OUT" "$@" >> "$LOG" 2>&1
  local rc=$?
  echo "=== EXIT=$rc $tag $(date) ===" >> "$LOG"
  mark "$tag"
}
# ---- 3) 评估 run(训练后自动评) ----
eval_run() {
  local tag=$1
  if have "eval_$tag"; then echo "[skip-eval] $tag" >> "$LOG"; return; fi
  echo "=== START eval_$tag $(date) ===" >> "$LOG"
  python eval_probes.py --model "$OUT/${tag}_ckpt" --tag "$tag" --out "$OUT" --data "$DATA" >> "$LOG" 2>&1
  echo "=== EXIT=$? eval_$tag $(date) ===" >> "$LOG"
  mark "eval_$tag"
}

# 基线: v1, lr1e-5, ep2, 双卡, ga16
train_run v1_lr1e5   v1 1e-5 2 16
eval_run  v1_lr1e5
# lr 消融 (v1)
train_run v1_lr5e-6  v1 5e-6 2 16
eval_run  v1_lr5e-6
train_run v1_lr3e-5  v1 3e-5 2 16
eval_run  v1_lr3e-5
train_run v1_lr1e-4  v1 1e-4 2 16
eval_run  v1_lr1e-4
# epochs 消融 (v1)
train_run v1_ep1     v1 1e-5 1 16
eval_run  v1_ep1
train_run v1_ep3     v1 1e-5 3 16
eval_run  v1_ep3
# 单卡 (v1, 同基线超参)
if ! have v1_single; then
  echo "=== START v1_single $(date) ===" >> "$LOG"
  torchrun --nproc_per_node=1 train_sft_full.py --tag v1_single --dataset v1 --lr 1e-5 \
    --epochs 2 --gradaccum 16 --out "$OUT" >> "$LOG" 2>&1
  echo "=== EXIT=$? v1_single $(date) ===" >> "$LOG"
  mark v1_single
fi
eval_run v1_single
# maskprompt off (v1)
train_run v1_nomask  v1 1e-5 2 16 --maskprompt 0
eval_run  v1_nomask
# 主实验: v2 扩展数据集
train_run v2_main    v2 1e-5 2 16
eval_run  v2_main
# 权重漂移分析 (v2_main + v1 基线)
for t in v2_main v1_lr1e5; do
  if ! have "delta_$t"; then
    echo "=== START delta_$t $(date) ===" >> "$LOG"
    python delta_analysis.py --base "$BASE" --sft "$OUT/${t}_ckpt" --tag "$t" --out "$OUT" >> "$LOG" 2>&1
    echo "=== EXIT=$? delta_$t $(date) ===" >> "$LOG"
    mark "delta_$t"
  fi
done

echo "=== A02 SWEEP ALL-DONE $(date) ===" >> "$LOG"
mark SWEEP-A02
echo "SWEEP-A02-DONE"