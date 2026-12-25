#!/bin/bash
# A09 driver: Qwen3.5-4B 指令遵循 SFT→DPO→benchmark 全链, 单卡 910B2.
# 用法: setsid nohup bash /root/work/run_a09.sh [OUT] [MODEL] </dev/null >OUT/driver.log 2>&1 &
# 完成标记: $OUT/A09-DONE; 日志: $OUT/train.log
# FIX 2026-12-24: set -u 必须在 source env 之后! env.sh 引用未设变量时, 非交互 shell
# 在 set -u 下直接退出(|| true 救不了, stderr 又被抑制→静默死亡, 05:41 首跑即此因)。
OUT="${1:-/root/work/results_a09}"
MODEL="${2:-/root/work/models/Qwen3.5-4B}"
mkdir -p "$OUT"
rm -f "$OUT/A09-DONE" "$OUT/a09_metrics.json" "$OUT/train.log"
LOG="$OUT/train.log"
# FIX(与 run_a08_train.sh 同款): 必须 env_vllm.sh (venv torch_npu 2.5.1.post1 需
# LD_PRELOAD libatb_stub + nnal --cxx_abi=0), 且 tf5.20.2 在 pydeps5 (PYTHONPATH 前置),
# venv 自带 transformers 无 qwen3_5。不要 source env.sh (CANN 变量会冲突)。
source /root/work/env_vllm.sh >/dev/null 2>&1 || true
export PYTHONPATH=/root/work/pydeps5:${PYTHONPATH:-}
set -u
{
  echo "=== A09 full-chain start $(date -u) ==="
  export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0}"
  echo "[env] python=$(/root/work/venv_vllm/bin/python -V 2>&1) ASCEND_RT_VISIBLE_DEVICES=$ASCEND_RT_VISIBLE_DEVICES"
  /root/work/venv_vllm/bin/python /root/work/a09_train_npu.py --stage full --model "$MODEL" --out "$OUT" 2>&1
  echo "A09-EXIT=$?"
  date -u
} >> "$LOG" 2>&1
touch "$OUT/A09-DONE"
echo "A09-DONE $(date -u)"
