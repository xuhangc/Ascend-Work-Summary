#!/bin/bash
source /root/work/env.sh 2>/dev/null
cd /root/work/minimind-ascend/trainer
DATA=/root/work/minimind_data
RES=/root/work/results_a06
mkdir -p $RES
echo "=== versions ==="
npu-smi info 2>/dev/null | head -3
python -c "import torch, torch_npu, transformers, datasets; print('torch', torch.__version__, '| torch_npu', torch_npu.__version__, '| transformers', transformers.__version__, '| datasets', datasets.__version__)" 2>/dev/null
echo "=== subset 4096 ==="
head -n 4096 $DATA/pretrain_t2t_mini_real.jsonl > $DATA/pretrain_subset4k.jsonl
wc -l $DATA/pretrain_subset4k.jsonl

echo "########## RUN 1: single-card ##########"
npu-smi info 2>/dev/null | grep -E "MiB|910B" | head -4 > $RES/npu_smi_idle.txt
( sleep 45; npu-smi info 2>/dev/null | grep -E "MiB|910B" | head -8 > $RES/npu_smi_single_mid.txt ) &
S1=$(date +%s)
python train_pretrain.py --epochs 1 --batch_size 8 --num_workers 4 --log_interval 50 --save_interval 100000 --data_path $DATA/pretrain_subset4k.jsonl --save_dir $RES/single > $RES/single_run.log 2>&1
E1=$?
wait
SINGLE_S=$(( $(date +%s) - S1 ))
echo "SINGLE-EXIT=$E1 WALL=${SINGLE_S}s"
grep -E "Epoch:|Trainable" $RES/single_run.log | tail -5

echo "########## RUN 2: DDP 2-card ##########"
( sleep 45; npu-smi info 2>/dev/null | grep -E "MiB|910B" | head -8 > $RES/npu_smi_ddp_mid.txt ) &
S2=$(date +%s)
torchrun --nproc_per_node=2 train_pretrain.py --epochs 1 --batch_size 8 --num_workers 4 --log_interval 50 --save_interval 100000 --data_path $DATA/pretrain_subset4k.jsonl --save_dir $RES/ddp > $RES/ddp_run.log 2>&1
E2=$?
wait
DDP_S=$(( $(date +%s) - S2 ))
echo "DDP-EXIT=$E2 WALL=${DDP_S}s"
grep -E "Epoch:|Trainable" $RES/ddp_run.log | tail -5

echo "########## RUN 3: sampler overlap verify ##########"
torchrun --nproc_per_node=2 /root/work/verify_sampler.py > $RES/verify_sampler.log 2>&1
echo "VERIFY-EXIT=$?"
cat $RES/a06_sampler_overlap.json 2>/dev/null | head -20

echo "SINGLE_WALL_S=$SINGLE_S DDP_WALL_S=$DDP_S" > $RES/a06_walltime.txt
echo "=== A06-FULL-DONE ==="
touch $RES/A06-FULL.done
