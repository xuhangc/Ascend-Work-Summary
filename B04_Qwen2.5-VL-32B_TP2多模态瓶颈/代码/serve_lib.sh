#!/bin/bash
# serve_lib.sh — B05/B06/B11/B12 共用函数库（被 run_bXX.sh source）。
# 约定：调用方已 `source /root/work/env_vllm.sh`（venv python + LD_PRELOAD atb stub + atb env）。
# 所有函数只 echo + 返回 rc，不 exit（调用方决定）。

SERVING_LOGS=/root/work/serving_logs
RESULTS_SERVING=/root/work/results_serving
mkdir -p "$SERVING_LOGS" "$RESULTS_SERVING"

# start_server <tag> <port> <model_dir> <served_name> [extra vllm args...]
# 后台起 vllm openai api_server，日志 $SERVING_LOGS/<tag>_serve.log，PID 存 $SERVING_LOGS/<tag>.pid
start_server() {
  local TAG=$1 PORT=$2 MODEL=$3 NAME=$4; shift 4
  local LOG="$SERVING_LOGS/${TAG}_serve.log"
  echo "[serve] start $TAG port=$PORT model=$MODEL extra: $*"
  nohup python -m vllm.entrypoints.openai.api_server \
      --model "$MODEL" --served-model-name "$NAME" \
      --host 127.0.0.1 --port "$PORT" "$@" > "$LOG" 2>&1 &
  echo $! > "$SERVING_LOGS/${TAG}.pid"
}

# FIX 2026-12-24: env.sh exports http_proxy/https_proxy (platform proxy). curl and
# python-requests both honor it and route 127.0.0.1 through the proxy -> 403 ->
# wait_ready timed out 30min on READY servers (B11/B12 root cause). Bypass loopback.
export no_proxy="127.0.0.1,localhost,::1"
export NO_PROXY="$no_proxy"

# wait_ready <port> [timeout_s=1500] — 轮询 /v1/models 直到 200；rc=0 ready, 1 timeout
wait_ready() {
  local PORT=$1 TIMEOUT=${2:-1500} i=0
  while [ "$i" -lt "$((TIMEOUT / 5))" ]; do
    if curl -sf --noproxy "*" "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
      echo "[serve] READY after $((i * 5))s"; return 0
    fi
    # 服务器进程死了就提前退出
    local PIDF="$SERVING_LOGS/${TAG_PID:-_}.pid"
    if [ -n "${TAG_PID:-}" ] && [ -f "$SERVING_LOGS/${TAG_PID}.pid" ]; then
      local P; P=$(cat "$SERVING_LOGS/${TAG_PID}.pid")
      if ! kill -0 "$P" 2>/dev/null; then echo "[serve] SERVER PROCESS DIED (pid $P)"; return 2; fi
    fi
    sleep 5; i=$((i + 1))
  done
  echo "[serve] READY TIMEOUT after ${TIMEOUT}s"; return 1
}

# stop_server — 杀 vllm 主进程 + 所有 api_server 残留子进程，等端口释放
stop_server() {
  pkill -f "vllm.entrypoints.openai.api_server" 2>/dev/null
  sleep 8
  pkill -9 -f "vllm.entrypoints.openai.api_server" 2>/dev/null
  sleep 3
  echo "[serve] stopped"
}

# grab_engine_args <tag> — 从 serve 日志抓引擎配置证据（B11/B12 用：chunked prefill / block size / TP / max-num-seqs / KV pool）
grab_engine_args() {
  local TAG=$1 LOG="$SERVING_LOGS/${TAG}_serve.log"
  {
    echo "== engine/config lines from $LOG =="
    grep -iE "chunked|max_num_seqs|block_size|tensor_parallel|kv_cache|gpu_cache|num_gpu_blocks|model len|max_model_len|quant|Using|V1|V0 engine" "$LOG" 2>/dev/null | head -60
  } > "$RESULTS_SERVING/${TAG}_engine_args.txt"
  echo "[serve] engine args -> $RESULTS_SERVING/${TAG}_engine_args.txt"
}