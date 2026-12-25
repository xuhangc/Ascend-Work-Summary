#!/bin/bash
# run_b12.sh — B12: Qwen3-14B KV 分页/block size 行为 + 并发上限拐点 + TP=2 KV 头切分。
# 阶段: A block-size 探测(默认→64→32→16, 拒绝则记录) 每档记录 num_gpu_blocks
#       B KV 压力爬坡(默认 block, --max-num-seqs 128 --gpu-memory-utilization 0.92,
#         并发 16/32/64 大网格 → 观察 kv_cache_usage 逼近 100% 的吞吐拐点)
#       C TP=2 (--tensor-parallel-size 2) KV 头切分后的分页行为 + 短网格对照
source /root/work/env_vllm.sh
source /root/work/serving_batch/serve_lib.sh
# 阶段 A/B 单卡: 与 A08 训练(卡0)并行, 固定用卡1
export ASCEND_RT_VISIBLE_DEVICES=1
LOG=/root/work/serving_logs/b12_run.log
exec >> "$LOG" 2>&1
echo "=== B12 start $(date -u) ==="
npu-smi info | head -25
MODEL=/root/work/models/Qwen3-14B
NAME=qwen3-14b

if [ ! -f "$MODEL/config.json" ]; then echo "B12-FAIL: model missing"; echo B12-DONE-FAIL; exit 1; fi

# ---- Phase A: block size probe
for BS in default 64 32 16; do
  TAG="b12_bs_${BS}"
  echo "--- phase A block-size=$BS ---"
  if [ "$BS" = "default" ]; then EXTRA=""; else EXTRA="--block-size $BS"; fi
  start_server "$TAG" 8000 "$MODEL" "$NAME" --max-model-len 8192 --gpu-memory-utilization 0.90 $EXTRA
  wait_ready 8000 900; RC=$?
  echo "wait_ready(bs=$BS) rc=$RC"
  if [ "$RC" -ne 0 ]; then
    echo "B12-bs${BS}-REJECTED: rc=$RC; error lines:"
    grep -iE "block.size|error|ValueError|not supported" "$SERVING_LOGS/${TAG}_serve.log" | tail -8
    stop_server; continue
  fi
  grab_engine_args "$TAG"
  python /root/work/serve_bench.py --base-url http://127.0.0.1:8000 --model "$NAME" \
      --tokenizer "$MODEL" --tag "$TAG" \
      --concurrency 8 --input-tokens 1000 --max-tokens 64 --num-requests 12 --seed 42 \
      --out "$RESULTS_SERVING/${TAG}.json"
  stop_server
done

# ---- Phase B: KV 压力爬坡 (单卡, 大并发)
TAG=b12_kvpressure
echo "--- phase B kv pressure: max-num-seqs 128, conc 16/32/64 ---"
start_server "$TAG" 8000 "$MODEL" "$NAME" --max-model-len 8192 --gpu-memory-utilization 0.92 --max-num-seqs 128
wait_ready 8000 1800; RC=$?
echo "wait_ready(kvpressure) rc=$RC"
if [ "$RC" -eq 0 ]; then
  grab_engine_args "$TAG"
  python /root/work/serve_bench.py --base-url http://127.0.0.1:8000 --model "$NAME" \
      --tokenizer "$MODEL" --tag "$TAG" \
      --concurrency 16,32,64 --input-tokens 1000,4000 \
      --max-tokens 128 --num-requests 32 --seed 42 \
      --out "$RESULTS_SERVING/${TAG}.json"
  echo "bench(kvpressure) rc=$?"
else
  echo "B12-kvpressure-FAIL"; tail -30 "$SERVING_LOGS/${TAG}_serve.log"
fi
stop_server

# ---- Phase C: TP=2 KV 头切分 (需双卡: 等卡0上的训练任务释放, 最多等 6h)
# FIX 2026-12-24: 原条件只等 a08_train.done(早已存在→立即通过), 但卡0此时被 A09 训练占用
# (A09 06:07 UTC 重启, 预计 ~08:00 结束) → TP=2 引擎若抢卡0会把 A09 OOM kill。
# 现条件: a08_train.done 存在 且 无 a09_train_npu.py 进程在跑 才放行。
TAG=b12_tp2
echo "--- phase C TP=2: waiting for card0 free (a08_train.done + no a09 process) ---"
for i in $(seq 1 360); do
  A08OK=0; A09OK=0
  [ -f /root/work/a08_train.done ] && A08OK=1
  if ! pgrep -f "a09_train_npu.py" >/dev/null 2>&1; then A09OK=1; fi
  if [ "$A08OK" = "1" ] && [ "$A09OK" = "1" ]; then echo "[wait] card0 free after $((i-1))min"; break; fi
  [ "$i" -eq 360 ] && echo "[wait] TIMEOUT 6h waiting; starting TP2 anyway (may OOM if train still running)"
  sleep 60
done
unset ASCEND_RT_VISIBLE_DEVICES
echo "--- phase C TP=2 ---"
start_server "$TAG" 8000 "$MODEL" "$NAME" --tensor-parallel-size 2 --max-model-len 8192 --gpu-memory-utilization 0.90
wait_ready 8000 2400; RC=$?
echo "wait_ready(tp2) rc=$RC"
if [ "$RC" -eq 0 ]; then
  grab_engine_args "$TAG"
  python /root/work/serve_bench.py --base-url http://127.0.0.1:8000 --model "$NAME" \
      --tokenizer "$MODEL" --tag "$TAG" \
      --concurrency 1,4,8 --input-tokens 200,1000,4000 \
      --max-tokens 128 --num-requests 24 --seed 42 \
      --out "$RESULTS_SERVING/${TAG}.json"
  echo "bench(tp2) rc=$?"
else
  echo "B12-tp2-FAIL"; tail -30 "$SERVING_LOGS/${TAG}_serve.log"
fi
stop_server
echo "=== B12 end $(date -u) ==="
echo B12-DONE