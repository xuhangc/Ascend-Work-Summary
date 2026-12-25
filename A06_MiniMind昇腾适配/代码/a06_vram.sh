#!/bin/bash
source /root/work/env.sh 2>/dev/null
cd /root/work/minimind-ascend/trainer
DATA=/root/work/minimind_data; RES=/root/work/results_a06
npu-smi info > $RES/npu_smi_idle_full.txt 2>&1
cap(){ for i in $(seq 1 24); do echo "--- t=$((i*5))s"; npu-smi info 2>/dev/null | grep -E "910B2|/ 65536|Memory-Usage"; sleep 5; done; }
echo "### single vram run ###"
cap > $RES/npu_smi_single_loop.txt &
LP=$!
S=$(date +%s)
python train_pretrain.py --epochs 1 --batch_size 8 --num_workers 4 --log_interval 100000 --save_interval 100000 --data_path $DATA/pretrain_subset4k.jsonl --save_dir $RES/single2 > $RES/single2_run.log 2>&1
echo "SINGLE2-EXIT=$? WALL=$(( $(date +%s) - S ))s"
kill $LP 2>/dev/null; wait $LP 2>/dev/null
echo "### ddp vram run ###"
cap > $RES/npu_smi_ddp_loop.txt &
LP=$!
S=$(date +%s)
torchrun --nproc_per_node=2 train_pretrain.py --epochs 1 --batch_size 8 --num_workers 4 --log_interval 100000 --save_interval 100000 --data_path $DATA/pretrain_subset4k.jsonl --save_dir $RES/ddp2 > $RES/ddp2_run.log 2>&1
echo "DDP2-EXIT=$? WALL=$(( $(date +%s) - S ))s"
kill $LP 2>/dev/null; wait $LP 2>/dev/null
echo "=== A06-VRAM-DONE ==="; touch $RES/A06-VRAM.done
