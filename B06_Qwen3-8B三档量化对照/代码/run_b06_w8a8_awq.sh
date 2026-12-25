#!/bin/bash
# run_b06.sh — B06: Qwen3-8B BF16 / W8A8 / W4A16(AWQ) 三档对照 + 精度回归探针。
# 每档: serve → serve_bench 同网格 → gen_probe(20条固定prompt, greedy) → stop。
# AWQ 档若 vllm-ascend 0.9.1 不支持则记录失败原因继续（不阻塞另两档）。
# FIX 2026-12-24: W8A8 ckpt config.json 无 torch_dtype 且无 quantization_config 块:
#   缺 --quantization ascend -> 按未量化加载(int8权重对bf16模块)必坏;
#   缺 --dtype bfloat16 -> vllm 回落 float32 -> w8a8.get_perchannel_param 不注册
#   deq_scale(仅bf16/fp16建) -> KeyError gate_up_proj.deq_scale (12-23 实测)。
source /root/work/env_vllm.sh
source /root/work/serving_batch/serve_lib.sh
# 2026-12-24: 容器重建后仅剩单卡(物理1=逻辑0), serving 用逻辑0 (原双卡时期用卡1)
export ASCEND_RT_VISIBLE_DEVICES=0  # FIX 2026-12-24: single-card container (only davinci1=logical0)
LOG=/root/work/serving_logs/b06_run.log
exec >> "$LOG" 2>&1
echo "=== B06 w8a8+awq start $(date -u) ==="
npu-smi info | head -25

run_tier() {  # run_tier <tier> <model_dir> <served_name> [extra args...]
  local TIER=$1 MODEL=$2 NAME=$3; shift 3
  local TAG="b06_${TIER}"
  echo "--- tier $TIER model=$MODEL ---"
  if [ ! -f "$MODEL/config.json" ]; then
    echo "B06-${TIER}-SKIP: model missing $MODEL"; return 3
  fi
  start_server "$TAG" 8000 "$MODEL" "$NAME" --max-model-len 8192 --gpu-memory-utilization 0.90 "$@"
  wait_ready 8000 1800; local RC=$?
  echo "wait_ready($TIER) rc=$RC"
  if [ "$RC" -ne 0 ]; then
    echo "B06-${TIER}-FAIL: server not ready (rc=$RC); last 40 log lines:"
    tail -40 "$SERVING_LOGS/${TAG}_serve.log"
    stop_server; return 1
  fi
  grab_engine_args "$TAG"
  python /root/work/serve_bench.py --base-url http://127.0.0.1:8000 --model "$NAME" \
      --tokenizer "$MODEL" --tag "$TAG" \
      --concurrency 1,4,8 --input-tokens 200,1000,4000 \
      --max-tokens 128 --num-requests 24 --seed 42 \
      --out "$RESULTS_SERVING/${TAG}.json"
  echo "bench($TIER) rc=$?"
  python /root/work/serving_batch/gen_probe.py --base-url http://127.0.0.1:8000 \
      --model "$NAME" --tag "$TAG" --out "$RESULTS_SERVING/${TAG}_gen.json"
  echo "gen($TIER) rc=$?"
  stop_server
  return 0
}

# run_b06_w8a8_awq.sh — 只补跑 w8a8+awq 两档(bf16 档已有结果; 主 run_b06.sh 实例
# 因脚本文件热替换可能损坏, 用本脚本兜底重跑后两档)。标志与修复后的 run_b06.sh 一致。
R1=3  # bf16 skipped (already have results)
run_tier w8a8  /root/work/models/Qwen3-8B-W8A8  qwen3-8b-w8a8 --quantization ascend --dtype bfloat16
R2=$?
run_tier awq   /root/work/models/Qwen3-8B-AWQ   qwen3-8b-awq
R3=$?
echo "tier results: bf16=$R1 w8a8=$R2 awq=$R3"
echo "=== B06 w8a8+awq end $(date -u) ==="
if [ "$R2" -eq 0 ]; then echo B06-W8A8AWQ-DONE; else echo B06-W8A8AWQ-DONE-PARTIAL; fi