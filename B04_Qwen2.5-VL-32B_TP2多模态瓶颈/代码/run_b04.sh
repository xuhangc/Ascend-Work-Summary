#!/bin/bash
# run_b04.sh — B04: Qwen2.5-VL-32B 多模态服务压测 (先证 TP=1 不可行, 再 TP=2 基线)。
# 阶段 0: TP=1 单次起服证 OOM — 32B bf16 权重 ~64GB > 单卡 64GB HBM,
#         --gpu-memory-utilization 0.95 --max-model-len 4096, 期望 wait_ready 失败;
#         失败则抓 serve 日志 error/OOM 段存 results_serving/b04_tp1_oom_evidence.txt。
#         (若意外就绪: 记录事实并跑一个最小 cell 留档, 不视为正常路径, 待人工复核。)
# 阶段 1: TP=2 基线 — 双卡 0,1, --max-model-len 8192 --gpu-memory-utilization 0.85,
#         bench text2000/img512/img1024 x 并发 1,4,8 (tag b04_tp2_<profile>) + HBM 采样。
# TTFT 三段归因方法学 (待实测, 写入 results_serving/b04_ttft_attribution_note.txt):
#   API 层无视觉编码分段计时, 无法直接拆出「视觉编码 / 语言 prefill / 解码」。
#   口径: 同 prompt_tokens 量级下 图像 TTFT - 纯文本 TTFT ≈ 视觉塔编码 + 视觉 token
#         额外 prefill 开销; 解码段用 TPOT 刻画。vision_tokens 取自 bench JSON
#         (usage.prompt_tokens 拆分), 归因结论须结合引擎日志复核, 不得编造。
# 产出: results_serving/b04_tp1_oom_evidence.txt / b04_tp2_<profile>.json
#       b04_tp2_hbm.csv / b04_tp2_hbm_peak.txt / b04_ttft_attribution_note.txt
#       serving_logs/b04_*_serve.log, 结束 touch /root/work/b04.done (仅 TP=2 成功)
# 前置: 模型已就位, serve_bench_vl.py 同步到 /root/work/serving_batch/
source /root/work/env_vllm.sh
source /root/work/serving_batch/serve_lib.sh

MODEL=/root/work/models/Qwen2.5-VL-32B
NAME=qwen25vl-32b
BENCH=/root/work/serving_batch/serve_bench_vl.py
SAMPLER=/root/work/serving_batch/npu_hbm_sampler.sh
LOG=/root/work/serving_logs/b04_run.log
exec >> "$LOG" 2>&1
echo "=== B04 start $(date -u) ==="
npu-smi info | head -25

if [ ! -f "$MODEL/config.json" ]; then echo "B04-FAIL: model missing $MODEL"; echo B04-DONE-FAIL; exit 1; fi
if [ ! -f "$BENCH" ]; then echo "B04-FAIL: bench script missing $BENCH"; echo B04-DONE-FAIL; exit 1; fi

# ---- TTFT 归因方法学说明 (落文件, 报告引用; 全部为待实测口径, 非结论)
cat > "$RESULTS_SERVING/b04_ttft_attribution_note.txt" <<'EOF'
B04 TTFT 归因方法学 (待实测, 非结论)
====================================
API 层 (OpenAI 兼容 /v1/chat/completions) 不提供视觉编码分段计时,
无法直接拆出「视觉编码 / 语言 prefill / 解码」三段耗时。
本实验的归因口径:
  1) 视觉塔 + 额外 prefill 近似 = 图像请求 TTFT - 纯文本请求 TTFT
     (要求 prompt_tokens 量级可比: 图像侧取 bench JSON 的 vision_tokens +
      提问 token 数, 纯文本侧取 text2000 的 prompt_tokens, 报告中并列实测值)。
  2) 解码段 = TPOT (相邻输出 token 间隔均值, bench JSON 已分位统计)。
  3) 结论须结合 serve 日志 (视觉塔加载/引擎配置) 与 HBM 采样复核;
     任何"视觉编码占 X%"表述在实测前均为待验证假设, 不得编造。
EOF

# ---- 阶段 0: TP=1 证 OOM (单卡 0, 0.95 利用率, 期望起服失败)
TAG_PID=b04_tp1
export ASCEND_RT_VISIBLE_DEVICES=0
echo "--- phase 0: TP=1 OOM proof (single card, gpu-memory-utilization 0.95) ---"
start_server b04_tp1 8000 "$MODEL" "$NAME" \
    --max-model-len 4096 --gpu-memory-utilization 0.95 \
    --limit-mm-per-prompt '{"image": 1}'
wait_ready 8000 900; RC=$?
echo "wait_ready(b04_tp1) rc=$RC"
if [ "$RC" -ne 0 ]; then
  echo "B04-TP1-EXPECTED-FAIL: rc=$RC (32B 权重 ~64GB > 单卡 64GB, 预期 OOM/未就绪)"
  {
    echo "== b04_tp1 TP=1 serve attempt failed rc=$RC at $(date -u) =="
    echo "config: ASCEND_RT_VISIBLE_DEVICES=0, --max-model-len 4096, --gpu-memory-utilization 0.95"
    echo "-- error / memory lines from b04_tp1_serve.log --"
    grep -iE "out of memory|oom|error|exception|traceback|failed|memory|weight|load" \
        "$SERVING_LOGS/b04_tp1_serve.log" | tail -60
    echo "-- last 30 log lines --"
    tail -30 "$SERVING_LOGS/b04_tp1_serve.log"
  } > "$RESULTS_SERVING/b04_tp1_oom_evidence.txt"
  echo "[b04] OOM evidence -> $RESULTS_SERVING/b04_tp1_oom_evidence.txt"
else
  echo "B04-TP1-UNEXPECTED-READY: TP=1 unexpectedly came up; recording fact, run minimal cell"
  {
    echo "== b04_tp1 TP=1 unexpectedly READY at $(date -u) (contrary to OOM expectation) =="
    echo "config: ASCEND_RT_VISIBLE_DEVICES=0, --max-model-len 4096, --gpu-memory-utilization 0.95"
  } > "$RESULTS_SERVING/b04_tp1_oom_evidence.txt"
  grab_engine_args b04_tp1
  python "$BENCH" --base-url http://127.0.0.1:8000 --model "$NAME" \
      --tokenizer "$MODEL" --tag b04_tp1_text2000 \
      --profiles text2000 --concurrency 1 --max-tokens 64 --num-requests 3 --seed 42 \
      --out "$RESULTS_SERVING/b04_tp1_text2000.json"
  echo "bench(b04_tp1 minimal) rc=$?"
fi
stop_server

# ---- 阶段 1: TP=2 基线
TAG_PID=b04_tp2
export ASCEND_RT_VISIBLE_DEVICES=0,1
echo "--- phase 1: TP=2 baseline (devices 0,1) ---"
start_server b04_tp2 8000 "$MODEL" "$NAME" \
    --tensor-parallel-size 2 --max-model-len 8192 --gpu-memory-utilization 0.85 \
    --limit-mm-per-prompt '{"image": 1}'
wait_ready 8000 2400; RC=$?
echo "wait_ready(b04_tp2) rc=$RC"
if [ "$RC" -ne 0 ]; then
  echo "B04-TP2-FAIL rc=$RC; last 40 log lines:"; tail -40 "$SERVING_LOGS/b04_tp2_serve.log"
  stop_server
  echo "=== B04 end $(date -u) ==="
  echo B04-DONE-FAIL
  exit 1
fi
grab_engine_args b04_tp2
bash "$SAMPLER" start b04_tp2 2
for PROFILE in text2000 img512 img1024; do
  python "$BENCH" --base-url http://127.0.0.1:8000 --model "$NAME" \
      --tokenizer "$MODEL" --tag "b04_tp2_${PROFILE}" \
      --profiles "$PROFILE" --image-sizes 512,1024 \
      --concurrency 1,4,8 --max-tokens 128 --num-requests 24 --seed 42 \
      --out "$RESULTS_SERVING/b04_tp2_${PROFILE}.json"
  echo "bench(b04_tp2 ${PROFILE}) rc=$?"
done
bash "$SAMPLER" stop b04_tp2
{
  echo "== peak HBM for b04_tp2 (source: $RESULTS_SERVING/b04_tp2_hbm.csv) =="
  awk -F, '!/^#/ && $1 != "timestamp" && NF >= 4 && $3 ~ /^[0-9]+$/ {
             if ($3 > peak) { peak = $3; dev = $2; ts = $1 } }
           END { if (peak) printf "peak_used_mb=%s device=%s at=%s\n", peak, dev, ts
                 else print "no usable samples" }' "$RESULTS_SERVING/b04_tp2_hbm.csv"
} > "$RESULTS_SERVING/b04_tp2_hbm_peak.txt"
stop_server
echo "=== B04 end $(date -u) ==="
touch /root/work/b04.done
echo B04-DONE
