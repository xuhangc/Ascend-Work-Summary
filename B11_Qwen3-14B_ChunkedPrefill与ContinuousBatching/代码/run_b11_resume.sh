#!/bin/bash
# run_b11_resume.sh — B11: Qwen3-14B chunked prefill 开关 + 批处理行为（固定 vs 连续代理）+ 队头阻塞。
# 阶段: A 默认配置(记录 ascend 栈 chunked prefill 实际状态, E2b 冒烟曾显示非 MLA 被禁用)
#       B 显式 --no-enable-chunked-prefill(若引擎拒绝则记录)
#       C 固定批代理 --max-num-seqs 4(近串行排队) vs 默认(连续批处理)
# 每阶段: serve → engine args 证据 → bench 网格 → blocking_probe(长短混合) → stop。
source /root/work/env_vllm.sh
source /root/work/serving_batch/serve_lib.sh
# 与 A08 训练(卡0)并行: serving 固定用卡1
export ASCEND_RT_VISIBLE_DEVICES=1
LOG=/root/work/serving_logs/b11_run.log
exec >> "$LOG" 2>&1
echo "=== B11 start $(date -u) ==="
npu-smi info | head -25
MODEL=/root/work/models/Qwen3-14B
NAME=qwen3-14b

if [ ! -f "$MODEL/config.json" ]; then echo "B11-FAIL: model missing"; echo B11-DONE-FAIL; exit 1; fi

run_phase() {  # run_phase <phase_tag> [extra args...]
  local PH=$1; shift
  local TAG="b11_${PH}"
  echo "--- phase $PH extra: $* ---"
  start_server "$TAG" 8000 "$MODEL" "$NAME" --max-model-len 8192 --gpu-memory-utilization 0.90 "$@"
  wait_ready 8000 1800; local RC=$?
  echo "wait_ready($PH) rc=$RC"
  if [ "$RC" -ne 0 ]; then
    echo "B11-${PH}-FAIL rc=$RC; last 40 log lines:"; tail -40 "$SERVING_LOGS/${TAG}_serve.log"
    stop_server; return 1
  fi
  grab_engine_args "$TAG"
  python /root/work/serve_bench.py --base-url http://127.0.0.1:8000 --model "$NAME" \
      --tokenizer "$MODEL" --tag "$TAG" \
      --concurrency 1,4,8 --input-tokens 200,1000,4000 \
      --max-tokens 128 --num-requests 24 --seed 42 \
      --out "$RESULTS_SERVING/${TAG}.json"
  echo "bench($PH) rc=$?"
  python /root/work/serving_batch/blocking_probe.py --base-url http://127.0.0.1:8000 \
      --model "$NAME" --tokenizer "$MODEL" --tag "$TAG" \
      --long-tokens 4000 --short-tokens 200 \
      --out "$RESULTS_SERVING/${TAG}_blocking.json"
  echo "blocking($PH) rc=$?"
  stop_server
  return 0
}

# RESUME(第8次容器回收 06:36 UTC): default/nochunk 两相已完成
# (b11_default*.json 06:19-06:20, b11_nochunk*.json 06:33), 只重跑 fixedbatch 相。
run_phase fixedbatch --max-num-seqs 4
RC=$?
echo "phase results: fixedbatch=$RC (default/nochunk done pre-recycle)"
echo "thinking 口径: bench/probe 请求统一 enable_thinking=False(thinking off, 报告中注明); 如需 thinking-on 对照可复跑 blocking_probe 改 chat_template_kwargs"
echo "=== B11 end $(date -u) ==="
if [ "$RA" -eq 0 ]; then echo B11-DONE; else echo B11-DONE-PARTIAL; fi