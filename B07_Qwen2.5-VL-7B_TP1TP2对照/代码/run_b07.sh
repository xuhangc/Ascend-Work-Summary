#!/bin/bash
# run_b07.sh — B07: Qwen2.5-VL-7B 多模态服务压测, TP=1 基线 vs TP=2 对照。
# 阶段 1: TP=1 (单卡 0, --gpu-memory-utilization 0.85, --max-model-len 8192)
# 阶段 2: TP=2 (双卡 0,1, --tensor-parallel-size 2, gpu-memory-utilization 0.85)
# 阶段 3 (条件触发): 仅当阶段 1 意外 OOM/未就绪时, TP=1 以 0.95 再试一次;
#         失败则把 serve 日志 error 段存 evidence (阶段 1 成功则跳过, 不浪费时间)。
# 每阶段: serve -> wait_ready -> grab_engine_args -> npu_hbm_sampler 后台采样
#         -> bench 3 profiles (text2000 / img512 / img1024) x 并发 1,4,8
#            (每 profile 一个 JSON, tag b07_tp<N>_<profile>)
#         -> 采样停 + 峰值 HBM evidence + HCCL 日志取证 -> stop_server
# 核心指标 (待实测, 本脚本只产原始数据): 峰值显存节省% vs 吞吐损失%、TTFT/TPOT、
#         HCCL 通信占比 (引擎日志取证, 需结合引擎日志/ profiling 归因, 不编造)。
# 产出: results_serving/b07_tp{1,2}_<profile>.json / *_hbm.csv / *_hbm_peak.txt
#       results_serving/b07_tp{1,2}_engine_args.txt / *_hccl_evidence.txt
#       serving_logs/b07_*_serve.log, 结束 touch /root/work/b07.done (仅双阶段成功)
# 前置: 模型已就位 (dl_serving_models.sh), serve_bench_vl.py 同步到 /root/work/serving_batch/
source /root/work/env_vllm.sh
source /root/work/serving_batch/serve_lib.sh

MODEL=/root/work/models/Qwen2.5-VL-7B
NAME=qwen25vl-7b
BENCH=/root/work/serving_batch/serve_bench_vl.py
SAMPLER=/root/work/serving_batch/npu_hbm_sampler.sh
LOG=/root/work/serving_logs/b07_run.log
exec >> "$LOG" 2>&1
echo "=== B07 start $(date -u) ==="
npu-smi info | head -25

if [ ! -f "$MODEL/config.json" ]; then echo "B07-FAIL: model missing $MODEL"; echo B07-DONE-FAIL; exit 1; fi
if [ ! -f "$BENCH" ]; then echo "B07-FAIL: bench script missing $BENCH"; echo B07-DONE-FAIL; exit 1; fi

# bench_one <phase_tag> <profile> — 单 profile x 并发 1,4,8 (tag 带 profile 后缀)
bench_one() {
  local PHASE=$1 PROFILE=$2
  python "$BENCH" --base-url http://127.0.0.1:8000 --model "$NAME" \
      --tokenizer "$MODEL" --tag "${PHASE}_${PROFILE}" \
      --profiles "$PROFILE" --image-sizes 512,1024 \
      --concurrency 1,4,8 --max-tokens 128 --num-requests 24 --seed 42 \
      --out "$RESULTS_SERVING/${PHASE}_${PROFILE}.json"
  echo "bench(${PHASE} ${PROFILE}) rc=$?"
}

# run_phase <phase_tag> <devices> [extra vllm args...]
#   phase_tag 形如 b07_tp1 / b07_tp2 / b07_tp1_retry095
run_phase() {
  local PHASE=$1 DEVICES=$2; shift 2
  TAG_PID="$PHASE"
  export ASCEND_RT_VISIBLE_DEVICES="$DEVICES"
  echo "--- phase $PHASE devices=$DEVICES extra: $* ---"
  start_server "$PHASE" 8000 "$MODEL" "$NAME" \
      --max-model-len 8192 --gpu-memory-utilization 0.85 \
      --limit-mm-per-prompt '{"image": 1}' --dtype bfloat16 "$@"
  wait_ready 8000 1800; local RC=$?
  echo "wait_ready($PHASE) rc=$RC"
  if [ "$RC" -ne 0 ]; then
    echo "B07-${PHASE}-FAIL rc=$RC; last 40 log lines:"; tail -40 "$SERVING_LOGS/${PHASE}_serve.log"
    # OOM/启动失败证据: 抓 error / memory 相关段落存档 (供阶段 3 与报告引用)
    {
      echo "== $PHASE wait_ready rc=$RC at $(date -u) =="
      grep -iE "out of memory|oom|error|exception|traceback|failed|memory" \
          "$SERVING_LOGS/${PHASE}_serve.log" | tail -40
    } > "$RESULTS_SERVING/${PHASE}_oom_evidence.txt"
    stop_server
    return 1
  fi
  grab_engine_args "$PHASE"
  # HBM 采样 (2s 间隔) 覆盖整个 bench 网格
  bash "$SAMPLER" start "$PHASE" 2
  bench_one "$PHASE" text2000
  bench_one "$PHASE" img512
  bench_one "$PHASE" img1024
  bash "$SAMPLER" stop "$PHASE"
  # 峰值 HBM evidence: 从 CSV 取 used_mb 最大值 (采样脚本 stop 已打印, 这里落文件)
  {
    echo "== peak HBM for $PHASE (source: $RESULTS_SERVING/${PHASE}_hbm.csv) =="
    awk -F, '!/^#/ && $1 != "timestamp" && NF >= 4 && $3 ~ /^[0-9]+$/ {
               if ($3 > peak) { peak = $3; dev = $2; ts = $1 } }
             END { if (peak) printf "peak_used_mb=%s device=%s at=%s\n", peak, dev, ts
                   else print "no usable samples" }' "$RESULTS_SERVING/${PHASE}_hbm.csv"
  } > "$RESULTS_SERVING/${PHASE}_hbm_peak.txt"
  # HCCL 通信取证: 引擎日志里 HCCL / allreduce / collective 相关行 (占比待 profiling 实测)
  {
    echo "== HCCL-related lines from $SERVING_LOGS/${PHASE}_serve.log (evidence only) =="
    grep -iE "hccl|allreduce|all-gather|all_gather|collective|tensor_parallel|tp size|world_size" \
        "$SERVING_LOGS/${PHASE}_serve.log" | head -40
  } > "$RESULTS_SERVING/${PHASE}_hccl_evidence.txt"
  stop_server
  return 0
}

# ---- 阶段 1: TP=1 基线
run_phase b07_tp1 0
R1=$?
# ---- 阶段 3 (条件触发): 阶段 1 未就绪 (疑似 OOM) 时, 0.95 利用率再试一次
if [ "$R1" -ne 0 ]; then
  echo "--- phase 3: TP=1 retry with --gpu-memory-utilization 0.95 (phase 1 failed) ---"
  # run_phase 内置 0.85, 这里用独立起服路径覆盖利用率为 0.95
  TAG_PID=b07_tp1_retry095
  export ASCEND_RT_VISIBLE_DEVICES=0
  start_server b07_tp1_retry095 8000 "$MODEL" "$NAME" \
      --max-model-len 8192 --gpu-memory-utilization 0.95 \
      --limit-mm-per-prompt '{"image": 1}' --dtype bfloat16
  wait_ready 8000 1800; RC=$?
  echo "wait_ready(b07_tp1_retry095) rc=$RC"
  if [ "$RC" -eq 0 ]; then
    grab_engine_args b07_tp1_retry095
    bench_one b07_tp1_retry095 text2000
    bench_one b07_tp1_retry095 img512
    bench_one b07_tp1_retry095 img1024
    R1=0
  else
    {
      echo "== b07_tp1_retry095 (gpu-memory-utilization 0.95) failed rc=$RC at $(date -u) =="
      grep -iE "out of memory|oom|error|exception|traceback|failed|memory" \
          "$SERVING_LOGS/b07_tp1_retry095_serve.log" | tail -40
    } > "$RESULTS_SERVING/b07_tp1_retry095_oom_evidence.txt"
  fi
  stop_server
fi

# ---- 阶段 2: TP=2 对照 (只交 TP=2 不算完成, 必须有 TP=1 基线对照)
run_phase b07_tp2 0,1 --tensor-parallel-size 2
R2=$?

echo "phase results: tp1=$R1 tp2=$R2"
echo "=== B07 end $(date -u) ==="
if [ "$R1" -eq 0 ] && [ "$R2" -eq 0 ]; then
  touch /root/work/b07.done
  echo B07-DONE
else
  echo B07-DONE-FAIL
fi
