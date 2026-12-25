#!/bin/bash
source /root/work/env.sh 2>/dev/null
cd /root/work/minimind-ascend/trainer
DATA=/root/work/minimind_data
echo "=== make 64-sample subset ==="
head -n 64 $DATA/pretrain_t2t_mini_real.jsonl > $DATA/pretrain_smoke64.jsonl
wc -l $DATA/pretrain_smoke64.jsonl
echo "=== npu-smi idle ==="
npu-smi info 2>/dev/null | grep -E "910B|MiB / |^\| [0-9]+ " | head -6
echo "=== single-card pretrain smoke (64 samples, bs8, 1ep => 8 steps) ==="
START=$(date +%s)
python train_pretrain.py --epochs 1 --batch_size 8 --num_workers 2 --log_interval 1 --save_interval 100000 --data_path $DATA/pretrain_smoke64.jsonl --save_dir /root/work/results_a06/smoke 2>&1 | tail -25
echo "SMOKE-EXIT=$? ELAPSED=$(( $(date +%s) - START ))s"
echo "=== A06-SMOKE-DONE ==="
