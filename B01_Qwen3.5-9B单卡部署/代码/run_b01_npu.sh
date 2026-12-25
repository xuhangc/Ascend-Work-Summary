#!/bin/bash
# run_b01_npu.sh — B01 Qwen3.5-9B 单卡昇腾部署 + TTFT/TPOT 实测 (NPU)。
# 复用 A09 已验证的 qwen3_5 加载法 (Qwen3_5TextModel + 外挂 lm_head)。
# 保守设置: 线性注意力 torch 回退极慢 (CPU 4层 32tok prefill≈38s), 故短长度+少decode。
# ⚠️ 须在主动链 (run_master_single.sh) 释放 NPU 后运行 (二者争同一张卡)。
# 启动: setsid nohup bash /root/work/run_b01_npu.sh >/dev/null 2>&1 &
source /root/work/env_vllm.sh >/dev/null 2>&1 || true
# PYTHONPATH 必须把 pydeps5 (transformers 5.x, qwen3_5 架构所需) 追加(APPEND)到 env_vllm.sh
# 设的 CANN site-packages 之后 (tbe/acl 绑定在那里)。若直接覆盖(=仅 pydeps5)会抹掉 CANN
# 路径 -> torch_npu 初始化报 "No module named 'tbe'" (B01 首次启动即因此 EXIT=1)。
# 与 run_a09_resume.sh 一致: export PYTHONPATH=/root/work/pydeps5:${PYTHONPATH:-}
export PYTHONPATH=/root/work/pydeps5:${PYTHONPATH:-}
export ASCEND_RT_VISIBLE_DEVICES=0
OUT=/root/work/results_b01
LOG="$OUT/b01_npu.log"
mkdir -p "$OUT"
rm -f "$OUT/B01-DONE" "$OUT/b01_qwen35_9b.json"
{
  echo "=== B01 NPU start $(date -u) ==="
  /root/work/venv_vllm/bin/python /root/work/b01_deploy_qwen35_9b.py \
    --model /root/work/models/Qwen3.5-9B \
    --prefill-lengths 64,256,512 --decode-tokens 8 --warmup 1 \
    --out "$OUT" 2>&1
  echo "B01-EXIT=$?"
  date -u
} >> "$LOG" 2>&1
if [ -f "$OUT/b01_qwen35_9b.json" ]; then
  touch "$OUT/B01-DONE"
  echo "B01-DONE $(date -u)" >> "$LOG"
fi