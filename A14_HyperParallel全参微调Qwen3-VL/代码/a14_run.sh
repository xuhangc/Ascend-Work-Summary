#!/bin/bash
source /root/work/env.sh 2>/dev/null
export PIP_USER=no
export PYTHONPATH=/root/work/tf4x:/root/work/hyper-parallel:$PYTHONPATH
RES=/root/work/results_a14
mkdir -p $RES
cd /root/work
echo "=== A14 start $(date -u) ==="
python -c "import torch,torch_npu,transformers as t; print('torch',torch.__version__,'| tf',t.__version__,t.__file__); import hyper_parallel; print('hp OK', hyper_parallel.__file__)" 2>&1 | tail -3
echo "=== RUN 1: hyperparallel 2-card ==="
S=$(date +%s)
torchrun --nproc_per_node=2 a14_train_vl.py --backend hyperparallel --steps 80 --lr 2e-5 --tag hp_2card > $RES/hp_2card.log 2>&1
echo "HP-EXIT=$? WALL=$(( $(date +%s) - S ))s"
echo "=== RUN 2: torch FSDP1 2-card ==="
S=$(date +%s)
torchrun --nproc_per_node=2 a14_train_vl.py --backend fsdp1 --steps 80 --lr 2e-5 --tag fsdp1_2card > $RES/fsdp1_2card.log 2>&1
echo "FSDP1-EXIT=$? WALL=$(( $(date +%s) - S ))s"
echo "=== RUN 3: DDP replicated 2-card ==="
S=$(date +%s)
torchrun --nproc_per_node=2 a14_train_vl.py --backend ddp --steps 80 --lr 2e-5 --tag ddp_2card > $RES/ddp_2card.log 2>&1
echo "DDP-EXIT=$? WALL=$(( $(date +%s) - S ))s"
echo "=== RUN 4: single-card full-param (none) ==="
S=$(date +%s)
python a14_train_vl.py --backend none --steps 80 --lr 2e-5 --tag single_1card > $RES/single_1card.log 2>&1
echo "SINGLE-EXIT=$? WALL=$(( $(date +%s) - S ))s"
echo "=== A14-RUN-DONE $(date -u) ==="
touch $RES/A14-RUN.done
