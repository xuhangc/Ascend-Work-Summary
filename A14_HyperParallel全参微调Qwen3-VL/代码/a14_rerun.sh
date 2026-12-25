#!/bin/bash
source /root/work/env.sh 2>/dev/null
export PIP_USER=no
export PYTHONPATH=/root/work/tf4x:/root/work/hyper-parallel:$PYTHONPATH
RES=/root/work/results_a14
cd /root/work
mv $RES/hp_2card.log $RES/hp_2card_v1_fail.log 2>/dev/null
mv $RES/fsdp1_2card.log $RES/fsdp1_2card_v1_fail.log 2>/dev/null
echo "=== A14 RERUN v2 (HP text-only shard + FSDP1 custom wrap) $(date -u) ==="
S=$(date +%s)
torchrun --nproc_per_node=2 a14_train_vl.py --backend hyperparallel --steps 80 --lr 2e-5 --tag hp_2card > $RES/hp_2card.log 2>&1
echo "HP-EXIT=$? WALL=$(( $(date +%s) - S ))s"
S=$(date +%s)
torchrun --nproc_per_node=2 a14_train_vl.py --backend fsdp1 --steps 80 --lr 2e-5 --tag fsdp1_2card > $RES/fsdp1_2card.log 2>&1
echo "FSDP1-EXIT=$? WALL=$(( $(date +%s) - S ))s"
echo "=== A14-RERUN-DONE $(date -u) ==="
touch $RES/A14-RERUN.done
