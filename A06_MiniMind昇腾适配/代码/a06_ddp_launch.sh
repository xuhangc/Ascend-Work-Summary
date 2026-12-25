#!/bin/bash
# ============================================================================
# A06 交付: MiniMind-ascend 双卡 DDP 启动脚本 (910B2 × 2)
#
# 任务要求解决的三个关键问题(本仓库 upstream 已内置, 此脚本负责正确启动+验证):
#
# ① local_rank → 设备映射:
#    torchrun 为每个进程注入 LOCAL_RANK 环境变量; train_pretrain.py 的
#    init_distributed_mode() (trainer_utils.py:52-64) 读取 LOCAL_RANK 并调用
#    torch.npu.set_device(local_rank), 避免两个 rank 都挤到 npu:0。
#    (upstream 另在 model_minimind.py:166-167 对 NPU 禁用 flash_attn 走 eager/sdpa)
#
# ② HCCL 进程组:
#    init_process_group(backend="hccl") 建立昇腾集合通信组; 梯度 all-reduce
#    走 HCCL。DDP 包装时 _ddp_params_and_buffers_to_ignore={"freqs_cos","freqs_sin"}
#    (RoPE 频率缓冲为确定性常量, 不参与广播, 避免无谓通信)。
#
# ③ DistributedSampler 不重叠:
#    torch DistributedSampler 按 indices[rank::world_size] 跨步切片, 各 rank
#    拿到互不相交的样本分片 (4096 样本 / 2 rank = 每 rank 2048, 整除无 padding);
#    配合 setup_seed(42+rank) 与 SkipBatchSampler。不重叠性由
#    verify_sampler.py 实证: 两 rank 首 batch 样本索引交集 = ∅ (见 数据/a06_sampler_overlap.json)。
#
# 用法: bash a06_ddp_launch.sh [数据jsonl路径] [save_dir]
# ============================================================================
set -e
source /root/work/env.sh 2>/dev/null          # CANN/torch_npu 环境 (裸 SSH 下 npu-smi 依赖)
DATA=${1:-/root/work/minimind_data/pretrain_subset4k.jsonl}
SAVE=${2:-/root/work/results_a06/ddp_deliver}
cd /root/work/minimind-ascend/trainer          # CWD 必须在 trainer/ (tokenizer_path='../model' 相对路径)

# 单节点双卡: torchrun 注入 RANK/LOCAL_RANK/WORLD_SIZE/MASTER_ADDR/MASTER_PORT
# 每 rank micro-batch=8, 有效全局 batch = 8×2 = 16
torchrun --nproc_per_node=2 \
    train_pretrain.py \
    --epochs 1 \
    --batch_size 8 \
    --num_workers 4 \
    --log_interval 50 \
    --save_interval 100000 \
    --data_path "$DATA" \
    --save_dir "$SAVE"

# 验证数据不重叠 (独立进程组, 复刻训练时的 DistributedSampler 配置):
# torchrun --nproc_per_node=2 /root/work/verify_sampler.py
echo "DDP 启动完成; 不重叠验证: torchrun --nproc_per_node=2 verify_sampler.py"