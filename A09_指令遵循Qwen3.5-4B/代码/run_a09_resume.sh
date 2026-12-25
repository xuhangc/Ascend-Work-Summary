#!/bin/bash
# run_a09_resume.sh — A09 断点续跑(容器 ~30min 回收周期适配版, 2026-12-24 rev2)。
# 幸存: SFT 2 epochs 完整(lora_sft.safetensors, val 0.2467/0.1823)。
# rev2 变更:
#   1) DPO 续跑自动选最新 lora_dpo_ckpt*.safetensors 作 --adapter-in
#      (a09_train_npu.py 内部恢复 opt/gstep 并跳过已训 pairs, 每 10 gstep 落盘);
#   2) lora_dpo.safetensors 已存在则整体跳过 DPO 段;
#   3) bench 段按 bench_records.json 逐配置续跑(已完成配置跳过);
#   4) A09-DONE 仅在 lora_dpo.safetensors 存在且 bench_records.json 含 "full" 时写
#      (防止 DPO 失败仍放行 B12 Phase C TP=2 抢卡)。
source /root/work/env_vllm.sh >/dev/null 2>&1 || true
export PYTHONPATH=/root/work/pydeps5:${PYTHONPATH:-}
set -u
OUT=/root/work/results_a09
LOG="$OUT/train_resume.log"
export ASCEND_RT_VISIBLE_DEVICES=0
rm -f "$OUT/A09-DONE"
{
  if [ -f "$OUT/lora_dpo.safetensors" ]; then
    echo "=== dpo already complete ($(date -u)), skip to bench ==="
  else
    CKPT=$(ls -1 "$OUT"/lora_dpo_ckpt*.safetensors 2>/dev/null | sed 's/.*lora_dpo_ckpt//; s/\.safetensors//' | sort -n | tail -1)
    if [ -n "${CKPT:-}" ]; then ADAPTER_IN="$OUT/lora_dpo_ckpt${CKPT}.safetensors"; else ADAPTER_IN="$OUT/lora_sft.safetensors"; fi
    echo "=== A09 resume dpo start $(date -u) adapter-in=$ADAPTER_IN ==="
    /root/work/venv_vllm/bin/python /root/work/a09_train_npu.py --stage dpo \
        --model /root/work/models/Qwen3.5-4B --out "$OUT" \
        --adapter-in "$ADAPTER_IN" 2>&1
    echo "A09-DPO-EXIT=$?"
    cp "$OUT/a09_metrics.json" "$OUT/a09_metrics_dpo.json" 2>/dev/null
  fi
  echo "=== A09 resume bench start $(date -u) ==="
  /root/work/venv_vllm/bin/python /root/work/a09_train_npu.py --stage bench \
      --model /root/work/models/Qwen3.5-4B --out "$OUT" 2>&1
  echo "A09-BENCH-EXIT=$?"
  date -u
} >> "$LOG" 2>&1
if [ -f "$OUT/lora_dpo.safetensors" ] && grep -q '"full"' "$OUT/bench_records.json" 2>/dev/null; then
  touch "$OUT/A09-DONE"
  echo "A09-DONE $(date -u)"
else
  echo "A09-PARTIAL $(date -u) dpo=$( [ -f "$OUT/lora_dpo.safetensors" ] && echo Y || echo N) full=$(grep -c '"full"' "$OUT/bench_records.json" 2>/dev/null || echo 0)"
fi