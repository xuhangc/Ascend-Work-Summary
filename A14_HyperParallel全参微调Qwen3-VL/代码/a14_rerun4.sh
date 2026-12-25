#!/bin/bash
source /root/work/env.sh 2>/dev/null
export PIP_USER=no
export PYTHONPATH=/root/work/tf4x:/root/work/hyper-parallel:$PYTHONPATH
RES=/root/work/results_a14
cd /root/work
mv $RES/fsdp1_2card.log $RES/fsdp1_2card_v4_fail.log 2>/dev/null
echo "=== A14 FSDP1 rerun v5 (ignored_modules: vision+embed+lm_head excluded) $(date -u) ==="
S=$(date +%s)
torchrun --nproc_per_node=2 a14_train_vl.py --backend fsdp1 --steps 80 --lr 2e-5 --tag fsdp1_2card > $RES/fsdp1_2card.log 2>&1
echo "FSDP1-EXIT=$? WALL=$(( $(date +%s) - S ))s"
echo "=== A14-FSDP1-v5-DONE $(date -u) ==="
touch $RES/A14-FSDP1-v5.done
