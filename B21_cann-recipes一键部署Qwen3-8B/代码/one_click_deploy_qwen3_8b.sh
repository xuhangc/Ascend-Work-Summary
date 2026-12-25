#!/bin/bash
# one_click_deploy_qwen3_8b.sh — B21 自设计 vLLM-Ascend 一键部署 recipe：Qwen3-8B 单卡部署 + 健康探针 + 压测冒烟。
#
# 设计依据（均为已验证的一手脚本，命令/flag 与之逐字一致）：
#   serving_batch/run_b05.sh            Qwen3-8B W8A8：--max-model-len 8192 --gpu-memory-utilization 0.90
#                                       --quantization ascend --dtype bfloat16
#   serving_batch/run_b06.sh            BF16 档只带 --max-model-len/--gpu-memory-utilization；
#                                       W8A8 档同 run_b05；AWQ 档不带量化 flag（910B 上预计失败，见 §六）
#   serving_batch/serve_lib.sh          start_server / wait_ready / stop_server / grab_engine_args
#                                       （本脚本自包含同构实现：python -m vllm.entrypoints.openai.api_server
#                                       --model/--served-model-name/--host 127.0.0.1/--port + curl --noproxy "*" 轮询 /v1/models）
#   serve_bench.py                      压测口径：--concurrency 1,4,8 --input-tokens 200,1000,4000
#                                       --max-tokens 128 --num-requests 24 --seed 42
#
# 阶段：preflight（环境自检）→ model_ready（模型就绪检查）→ start_server → wait_ready
#       → smoke（健康探针）→ grab_engine_args → bench（可选）→ gen_probe（可选）→ stop（默认）
# 标记：成功 B21-DONE（并 touch /root/work/b21_<tag>.done）；失败 B21-DONE-FAIL。
# 本脚本在 Mac 上仅做 bash -n 语法检查，未在服务器执行；部署前请先读 报告.md §二 部署前检查清单。
#
# 用法（服务器 /root/work，venv_vllm 栈已就绪的前提下）：
#   bash 代码/one_click_deploy_qwen3_8b.sh [--quant bf16|w8a8] [--model DIR] [--name NAME]
#       [--port 8000] [--tp 1] [--dtype DTYPE] [--device 1] [--max-model-len 8192]
#       [--gpu-memory-utilization 0.90] [--max-num-seqs N] [--bench-conc 1,4,8]
#       [--input-tokens 200,1000,4000] [--max-tokens 128] [--num-requests 24]
#       [--skip-bench] [--gen-probe] [--leave-running] [--help]
#
# 默认值：--quant bf16（最简、最先验证通过的档位，B06 九档 24/24 成功）、--device 1
#         （与训练占卡 0 并行时钉卡 1，同 serving_batch 现有脚本）、--port 8000、--tp 1。
# W8A8 约束（强制，不接受覆盖）：--quantization ascend + --dtype bfloat16 缺一不可
#         （缺 flag → KeyError: layers.0.mlp.gate_up_proj.deq_scale，见 报告.md §六-1）。

set -u

# ---------------- 参数 ----------------
QUANT="bf16"
MODEL=""
NAME=""
PORT=8000
TP=1
DTYPE=""                      # 默认空=不传 --dtype（BF16 档与 run_b06.sh 一致；W8A8 档强制 bfloat16）
DEVICE="1"
MAX_MODEL_LEN=8192
GPU_MEM_UTIL=0.90
MAX_NUM_SEQS=""               # 默认空=不传（B05 第二轮 --max-num-seqs 32 仅作拐点归因对照）
BENCH_CONC="1,4,8"
INPUT_TOKENS="200,1000,4000"
MAX_TOKENS=128
NUM_REQUESTS=24
SKIP_BENCH=0
GEN_PROBE=0
LEAVE_RUNNING=0

usage() {
  sed -n '2,40p' "$0" | sed 's/^# \{0,1\}//'
  echo
  echo "参数：--quant bf16|w8a8|awq --model DIR --name NAME --port N --tp N --dtype DTYPE"
  echo "      --device N --max-model-len N --gpu-memory-utilization F --max-num-seqs N"
  echo "      --bench-conc LIST --input-tokens LIST --max-tokens N --num-requests N"
  echo "      --skip-bench --gen-probe --leave-running --help"
  echo "模型默认：bf16=/root/work/models/Qwen3-8B (qwen3-8b-bf16)；"
  echo "         w8a8=/root/work/models/Qwen3-8B-W8A8 (qwen3-8b-w8a8)；"
  echo "         awq=/root/work/models/Qwen3-8B-AWQ (qwen3-8b-awq，仅透传，910B 预计失败)"
}

while [ $# -gt 0 ]; do
  case "$1" in
    --quant) QUANT=$2; shift 2 ;;
    --model) MODEL=$2; shift 2 ;;
    --name) NAME=$2; shift 2 ;;
    --port) PORT=$2; shift 2 ;;
    --tp) TP=$2; shift 2 ;;
    --dtype) DTYPE=$2; shift 2 ;;
    --device) DEVICE=$2; shift 2 ;;
    --max-model-len) MAX_MODEL_LEN=$2; shift 2 ;;
    --gpu-memory-utilization) GPU_MEM_UTIL=$2; shift 2 ;;
    --max-num-seqs) MAX_NUM_SEQS=$2; shift 2 ;;
    --bench-conc) BENCH_CONC=$2; shift 2 ;;
    --input-tokens) INPUT_TOKENS=$2; shift 2 ;;
    --max-tokens) MAX_TOKENS=$2; shift 2 ;;
    --num-requests) NUM_REQUESTS=$2; shift 2 ;;
    --skip-bench) SKIP_BENCH=1; shift ;;
    --gen-probe) GEN_PROBE=1; shift ;;
    --leave-running) LEAVE_RUNNING=1; shift ;;
    --help|-h) usage; exit 0 ;;
    *) echo "B21-FAIL: unknown argument: $1 (use --help)"; exit 2 ;;
  esac
done

case "$QUANT" in
  bf16)  [ -z "$MODEL" ] && MODEL=/root/work/models/Qwen3-8B
         [ -z "$NAME" ] && NAME=qwen3-8b-bf16 ;;
  w8a8)  [ -z "$MODEL" ] && MODEL=/root/work/models/Qwen3-8B-W8A8
         [ -z "$NAME" ] && NAME=qwen3-8b-w8a8 ;;
  awq)   [ -z "$MODEL" ] && MODEL=/root/work/models/Qwen3-8B-AWQ
         [ -z "$NAME" ] && NAME=qwen3-8b-awq
         echo "[b21] WARNING: AWQ 档在本栈未验证：vllm-ascend 0.9.1 无 AWQ 原生支持，910B 上预计起服务失败（失败即如实记录，不阻塞其它档位）。" ;;
  *) echo "B21-FAIL: --quant must be bf16|w8a8|awq, got '$QUANT'"; exit 2 ;;
esac

# W8A8 强制 flag（NOTES §10.5 / run_b06.sh FIX 2026-12-24 实测根因）
if [ "$QUANT" = "w8a8" ]; then
  if [ -n "$DTYPE" ] && [ "$DTYPE" != "bfloat16" ]; then
    echo "[b21] WARNING: W8A8 档 --dtype $DTYPE 会导致 deq_scale 不注册，强制改用 bfloat16。"
  fi
  DTYPE=bfloat16
fi

TAG="b21_${QUANT}"
SERVING_LOGS=/root/work/serving_logs
RESULTS_SERVING=/root/work/results_serving
mkdir -p "$SERVING_LOGS" "$RESULTS_SERVING"

# 日志（同 serving_batch 风格：整进程重定向到 run 日志）
LOG="$SERVING_LOGS/b21_${QUANT}_run.log"
exec >> "$LOG" 2>&1
echo "=== B21 one-click deploy start $(date -u) ==="
echo "[b21] quant=$QUANT model=$MODEL name=$NAME port=$PORT tp=$TP dtype=${DTYPE:-<auto/omit>} device=$DEVICE max_model_len=$MAX_MODEL_LEN gpu_mem_util=$GPU_MEM_UTIL max_num_seqs=${MAX_NUM_SEQS:-<default>} bench_conc=$BENCH_CONC input_tokens=$INPUT_TOKENS skip_bench=$SKIP_BENCH gen_probe=$GEN_PROBE leave_running=$LEAVE_RUNNING"

# ---------------- serve_lib.sh 同构函数（自包含） ----------------
# start_server <tag> <port> <model_dir> <served_name> [extra vllm args...]
start_server() {
  local TAG_=$1 PORT_=$2 MODEL_=$3 NAME_=$4; shift 4
  local LOG_="$SERVING_LOGS/${TAG_}_serve.log"
  echo "[serve] start $TAG_ port=$PORT_ model=$MODEL_ extra: $*"
  nohup python -m vllm.entrypoints.openai.api_server \
      --model "$MODEL_" --served-model-name "$NAME_" \
      --host 127.0.0.1 --port "$PORT_" "$@" > "$LOG_" 2>&1 &
  echo $! > "$SERVING_LOGS/${TAG_}.pid"
}

# 代理绕过：env.sh 带出 http(s)_proxy=172.16.0.4:3928，127.0.0.1 经代理会被 403
# （B11/B12 READY TIMEOUT 根因，serve_lib.sh FIX 2026-12-24）。必须在任何 curl/python 请求前设置。
export no_proxy="127.0.0.1,localhost,::1"
export NO_PROXY="$no_proxy"

# wait_ready <port> [timeout_s=1800] — 轮询 /v1/models 直到 200；rc=0 ready, 1 timeout, 2 进程死亡
wait_ready() {
  local PORT_=$1 TIMEOUT=${2:-1800} i=0
  while [ "$i" -lt "$((TIMEOUT / 5))" ]; do
    if curl -sf --noproxy "*" "http://127.0.0.1:${PORT_}/v1/models" >/dev/null 2>&1; then
      echo "[serve] READY after $((i * 5))s"; return 0
    fi
    if [ -f "$SERVING_LOGS/${TAG}.pid" ]; then
      local P; P=$(cat "$SERVING_LOGS/${TAG}.pid")
      if ! kill -0 "$P" 2>/dev/null; then echo "[serve] SERVER PROCESS DIED (pid $P)"; return 2; fi
    fi
    sleep 5; i=$((i + 1))
  done
  echo "[serve] READY TIMEOUT after ${TIMEOUT}s"; return 1
}

# stop_server — 杀 api_server 主进程 + 残留子进程，等端口释放（同 serve_lib.sh）
stop_server() {
  pkill -f "vllm.entrypoints.openai.api_server" 2>/dev/null
  sleep 8
  pkill -9 -f "vllm.entrypoints.openai.api_server" 2>/dev/null
  sleep 3
  echo "[serve] stopped"
}

# grab_engine_args <tag> — 从 serve 日志抓引擎配置证据（同 serve_lib.sh 的 grep 口径）
grab_engine_args() {
  local TAG_=$1 LOG_="$SERVING_LOGS/${TAG_}_serve.log"
  {
    echo "== engine/config lines from $LOG_ =="
    grep -iE "chunked|max_num_seqs|block_size|tensor_parallel|kv_cache|gpu_cache|num_gpu_blocks|model len|max_model_len|quant|Using|V1|V0 engine" "$LOG_" 2>/dev/null | head -60
  } > "$RESULTS_SERVING/${TAG_}_engine_args.txt"
  echo "[serve] engine args -> $RESULTS_SERVING/${TAG_}_engine_args.txt"
}

fail() {  # fail <message> — 失败处理：停服务、留最后 40 行 serve 日志、打失败标记
  echo "B21-FAIL: $1"
  echo "last 40 serve log lines:"; tail -40 "$SERVING_LOGS/${TAG}_serve.log" 2>/dev/null || echo "(no serve log)"
  grab_engine_args "$TAG" 2>/dev/null || true
  stop_server
  echo B21-DONE-FAIL
  exit 1
}

# ---------------- 阶段 1：preflight 环境自检 ----------------
preflight() {
  echo "--- preflight ---"
  if [ ! -f /root/work/env_vllm.sh ]; then
    echo "B21-FAIL: /root/work/env_vllm.sh missing（部署前置，见 报告.md §二）"; echo B21-DONE-FAIL; exit 1
  fi
  # shellcheck disable=SC1091
  source /root/work/env_vllm.sh
  npu-smi info | head -25
  case "${LD_PRELOAD:-}" in
    *libatb_stub.so*) echo "[preflight] LD_PRELOAD contains libatb_stub.so: OK" ;;
    *) echo "[preflight] WARNING: LD_PRELOAD 不含 libatb_stub.so（dense 模型首个 NPU op 可能 dlopen 失败，见 §六-5）" ;;
  esac
  python -c "import torch, torch_npu, vllm, vllm_ascend; print('[preflight] torch', torch.__version__, '| torch_npu', torch_npu.__version__, '| vllm', vllm.__version__)" \
    || { echo "B21-FAIL: venv python 导入 torch/torch_npu/vllm/vllm_ascend 失败（先 source env_vllm.sh 再查 §六-5）"; echo B21-DONE-FAIL; exit 1; }
  if curl -sf --noproxy "*" "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
    echo "B21-FAIL: port $PORT 已有服务在响应，未盲目杀进程；请先停旧服务或换 --port"; echo B21-DONE-FAIL; exit 1
  fi
  echo "[preflight] OK"
}

# ---------------- 阶段 2：model_ready 模型就绪检查 ----------------
model_ready() {
  echo "--- model_ready: $MODEL ---"
  if [ ! -f "$MODEL/config.json" ]; then
    echo "B21-FAIL: model missing $MODEL/config.json（BF16 模型已在服务器；W8A8/AWQ 需先跑 serving_batch/dl_serving_models.sh，勿只等 config.json——权重 11.26GB 仍在传时 config.json 已出现）"
    echo B21-DONE-FAIL; exit 1
  fi
  if [ "$QUANT" = "w8a8" ]; then
    # NOTES §10.2 实测文件清单：config.json(786B, 无 torch_dtype/quantization_config) +
    # quant_model_description.json(98KB) + quant_model_weight_w8a8.safetensors(11.26GB)
    [ -f "$MODEL/quant_model_description.json" ] || { echo "B21-FAIL: W8A8 缺 quant_model_description.json（--quantization ascend 的逐层描述文件）"; echo B21-DONE-FAIL; exit 1; }
    [ -f "$MODEL/quant_model_weight_w8a8.safetensors" ] || { echo "B21-FAIL: W8A8 缺 quant_model_weight_w8a8.safetensors（下载未完成，见 dl_serving_models.sh 标记 DL-SERVING-ALL-DONE）"; echo B21-DONE-FAIL; exit 1; }
    echo "[model_ready] W8A8 文件齐：config.json + quant_model_description.json + quant_model_weight_w8a8.safetensors"
  fi
  echo "[model_ready] OK"
}

# ---------------- 阶段 3：组装 serve 额外 flag ----------------
build_extra_args() {
  EXTRA_ARGS=(--max-model-len "$MAX_MODEL_LEN" --gpu-memory-utilization "$GPU_MEM_UTIL")
  [ "$QUANT" = "w8a8" ] && EXTRA_ARGS+=(--quantization ascend)
  [ -n "$DTYPE" ] && EXTRA_ARGS+=(--dtype "$DTYPE")
  [ "$TP" != "1" ] && EXTRA_ARGS+=(--tensor-parallel-size "$TP")
  [ -n "$MAX_NUM_SEQS" ] && EXTRA_ARGS+=(--max-num-seqs "$MAX_NUM_SEQS")
  echo "[b21] serve extra args: ${EXTRA_ARGS[*]}"
}

# ---------------- 阶段 4：smoke 健康探针（/health + 一条最小 chat 请求） ----------------
smoke() {
  echo "--- smoke ---"
  # /health 探针（serve_bench.py 同口径：轮询 /health 直到 200）
  local i
  for i in $(seq 1 12); do
    if curl -sf --noproxy "*" "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
      echo "[smoke] /health OK after $((i * 5))s"; break
    fi
    [ "$i" = "12" ] && fail "/health 未就绪（wait_ready 已过但 /health 12 次重试仍失败）"
    sleep 5
  done
  # 最小生成探针：/v1/chat/completions，greedy，max_tokens=8（gen_probe.py 同接口，enable_thinking=False）
  python - "$PORT" "$NAME" <<'PY' || fail "smoke chat 请求失败（见上日志，常见：引擎已起但模型加载/量化路径报错）"
import json, sys, urllib.request
port, name = sys.argv[1], sys.argv[2]
body = {"model": name, "messages": [{"role": "user", "content": "计算：39 + 29 = ? 只给答案。"}],
        "temperature": 0.0, "max_tokens": 8, "chat_template_kwargs": {"enable_thinking": False}}
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                             data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=300) as r:
    resp = json.loads(r.read())
print("[smoke] chat OK:", repr(resp["choices"][0]["message"]["content"])[:120])
PY
  echo "[smoke] OK"
}

# ---------------- 执行 ----------------
preflight
model_ready

# 钉卡：单卡默认 ASCEND_RT_VISIBLE_DEVICES=$DEVICE（serving_batch 惯例：训练占卡 0 时服务钉卡 1）；
# TP>1 需全部可见卡（run_b12.sh 阶段 C 的做法：unset ASCEND_RT_VISIBLE_DEVICES）。
if [ "$TP" != "1" ]; then
  unset ASCEND_RT_VISIBLE_DEVICES
  echo "[b21] TP=$TP: unset ASCEND_RT_VISIBLE_DEVICES（需全部卡空闲）"
else
  export ASCEND_RT_VISIBLE_DEVICES="$DEVICE"
  echo "[b21] ASCEND_RT_VISIBLE_DEVICES=$DEVICE"
fi

build_extra_args
start_server "$TAG" "$PORT" "$MODEL" "$NAME" "${EXTRA_ARGS[@]}"
wait_ready "$PORT" 1800; RC=$?
echo "wait_ready rc=$RC"
[ "$RC" -ne 0 ] && fail "server not ready (rc=$RC)"
grab_engine_args "$TAG"
smoke

if [ "$SKIP_BENCH" -eq 0 ]; then
  echo "--- bench ---"
  # 口径与 run_b05.sh / run_b06.sh 逐字一致，仅 tag/输出名按 B21 命名
  python /root/work/serve_bench.py --base-url "http://127.0.0.1:${PORT}" --model "$NAME" \
      --tokenizer "$MODEL" --tag "$TAG" \
      --concurrency "$BENCH_CONC" --input-tokens "$INPUT_TOKENS" \
      --max-tokens "$MAX_TOKENS" --num-requests "$NUM_REQUESTS" --seed 42 \
      --out "$RESULTS_SERVING/${TAG}.json"
  echo "bench rc=$?"
  [ -f "$RESULTS_SERVING/${TAG}.json" ] || fail "bench 未产出 $RESULTS_SERVING/${TAG}.json"
fi

if [ "$GEN_PROBE" -eq 1 ]; then
  echo "--- gen_probe ---"
  if [ -f /root/work/serving_batch/gen_probe.py ]; then
    python /root/work/serving_batch/gen_probe.py --base-url "http://127.0.0.1:${PORT}" \
        --model "$NAME" --tag "$TAG" --out "$RESULTS_SERVING/${TAG}_gen.json"
    echo "gen rc=$?"
  else
    echo "[b21] WARNING: /root/work/serving_batch/gen_probe.py 不存在，跳过生成质量探针（不阻塞）"
  fi
fi

if [ "$LEAVE_RUNNING" -eq 1 ]; then
  echo "[b21] --leave-running: 服务保留在 :$PORT（PID $(cat "$SERVING_LOGS/${TAG}.pid" 2>/dev/null || echo '?')），手动停止：pkill -f 'vllm.entrypoints.openai.api_server'"
else
  stop_server
fi
echo "=== B21 one-click deploy end $(date -u) ==="
echo "B21-DONE"
touch "/root/work/b21_${QUANT}.done"
