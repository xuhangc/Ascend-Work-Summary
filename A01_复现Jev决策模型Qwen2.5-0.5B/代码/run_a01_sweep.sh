#!/usr/bin/env bash
# A01 sweep: Jev 复现 Qwen2.5-0.5B — 免训练基线 + LoRA/KL/秩/数据量消融 + DDP 双卡
set -u
cd /root/work
# CANN set_env.sh 引用裸 $PYTHONPATH/$LD_LIBRARY_PATH; 仅在 source env 期间放宽 nounset
set +u
source /root/work/env.sh
set -u
export PYTHONPATH=${PYTHONPATH:-}
OUT=/root/work/results_a01
mkdir -p "$OUT"
PY=python3
COMMON="--model /root/work/models/Qwen2.5-0.5B --out $OUT --latbench 32"

echo "=== A01 sweep start $(date) ==="
# 1) 免训练基线 (LLM-as-Jev 配方直接评测)
$PY train_jev_05b.py --tag a01_base --mode base --epochs 0 --data_n 1024 $COMMON 2>&1 | tail -5
# 2) 主 LoRA run (r=8, 无 KL)
$PY train_jev_05b.py --tag a01_lora_r8 --mode lora --lora_r 8 --kl_lambda 0 --epochs 2 --data_n 1024 $COMMON 2>&1 | tail -5
# 3) KL 锚定消融 (λ=0.1)
$PY train_jev_05b.py --tag a01_lora_r8_kl01 --mode lora --lora_r 8 --kl_lambda 0.1 --epochs 2 --data_n 1024 $COMMON 2>&1 | tail -5
# 4) 秩消融 (r=32)
$PY train_jev_05b.py --tag a01_lora_r32 --mode lora --lora_r 32 --kl_lambda 0 --epochs 2 --data_n 1024 $COMMON 2>&1 | tail -5
# 5) 数据量消融 (小: 256)
$PY train_jev_05b.py --tag a01_lora_r8_n256 --mode lora --lora_r 8 --kl_lambda 0 --epochs 2 --data_n 256 $COMMON 2>&1 | tail -5
# 6) 数据量消融 (大: 4096)
$PY train_jev_05b.py --tag a01_lora_r8_n4096 --mode lora --lora_r 8 --kl_lambda 0 --epochs 2 --data_n 4096 $COMMON 2>&1 | tail -5
# 7) DDP 双卡
torchrun --nproc_per_node=2 train_jev_05b.py --tag a01_lora_r8_ddp --mode lora --lora_r 8 --kl_lambda 0 --epochs 2 --data_n 1024 --ddp $COMMON 2>&1 | tail -8
echo "=== A01 sweep end $(date) ==="
touch /root/work/results_a01/SWEEP-A01.done