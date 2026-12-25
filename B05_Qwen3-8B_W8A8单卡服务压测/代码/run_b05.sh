#!/bin/bash
# run_b05.sh — B05: Qwen3-8B W8A8 单卡服务化压测（容量边界 + 归因）。
# 模型: /root/work/models/Qwen3-8B-W8A8 (vllm-ascend 官方, AscendW8A8DynamicLinearMethod)
# 产出: results_serving/b05_w8a8.json (TTFT/TPOT/分位/吞吐 × 并发1,4,8 × 输入200,1000,4000)
#       results_serving/b05_w8a8_engine_args.txt (KV pool 块数/max-num-seqs/引擎配置证据)
source /root/work/env_vllm.sh
source /root/work/serving_batch/serve_lib.sh
# 与 A08 训练(卡0)并行: serving 固定用卡1
export ASCEND_RT_VISIBLE_DEVICES=0  # FIX 2026-12-24: single-card container (only davinci1=logical0)
TAG_PID=b05_w8a8
MODEL=/root/work/models/Qwen3-8B-W8A8
NAME=qwen3-8b-w8a8
LOG=/root/work/serving_logs/b05_run.log
exec >> "$LOG" 2>&1
echo "=== B05 start $(date -u) ==="
npu-smi info | head -25

if [ ! -f "$MODEL/config.json" ]; then echo "B05-FAIL: model missing $MODEL (run dl_serving_models.sh first)"; echo B05-DONE-FAIL; exit 1; fi

start_server "$TAG_PID" 8000 "$MODEL" "$NAME" --max-model-len 8192 --gpu-memory-utilization 0.90 --quantization ascend --dtype bfloat16
wait_ready 8000 1800; RC=$?
echo "wait_ready rc=$RC"
if [ "$RC" -ne 0 ]; then
  echo "B05-FAIL: server not ready (rc=$RC); last 40 log lines:"; tail -40 "$SERVING_LOGS/${TAG_PID}_serve.log"
  grab_engine_args "$TAG_PID"; stop_server; echo B05-DONE-FAIL; exit 1
fi
grab_engine_args "$TAG_PID"

python /root/work/serve_bench.py --base-url http://127.0.0.1:8000 --model "$NAME" \
    --tokenizer "$MODEL" --tag b05_w8a8 \
    --concurrency 1,4,8 --input-tokens 200,1000,4000 \
    --max-tokens 128 --num-requests 24 --seed 42 \
    --out "$RESULTS_SERVING/b05_w8a8.json"
echo "bench rc=$?"

# 第二轮: max-num-seqs 收紧(32)对照 — 拐点归因用(调度上限 vs KV 上限)
stop_server
start_server "${TAG_PID}_n32" 8000 "$MODEL" "$NAME" --max-model-len 8192 --gpu-memory-utilization 0.90 --quantization ascend --dtype bfloat16 --max-num-seqs 32
wait_ready 8000 1800; RC=$?
echo "wait_ready(n32) rc=$RC"
if [ "$RC" -eq 0 ]; then
  grab_engine_args "${TAG_PID}_n32"
  python /root/work/serve_bench.py --base-url http://127.0.0.1:8000 --model "$NAME" \
      --tokenizer "$MODEL" --tag b05_w8a8_maxnumseqs32 \
      --concurrency 1,4,8 --input-tokens 200,1000,4000 \
      --max-tokens 128 --num-requests 24 --seed 42 \
      --out "$RESULTS_SERVING/b05_w8a8_maxnumseqs32.json"
  echo "bench(n32) rc=$?"
fi
stop_server
echo "=== B05 end $(date -u) ==="
echo B05-DONE