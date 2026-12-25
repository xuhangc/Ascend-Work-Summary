#!/bin/bash
# run_b10_test.sh — B10 feasibility: can Qwen3.8-27B (qwen3_5, 55.6GB bf16) load+run
# on a single 910B2 (64GB)? Reuses B01's proven qwen3_5 loading (Qwen3_5TextModel +
# external lm_head + key_mapping to strip language_model. prefix).
# STEP 1 structural (keep-layers 4) de-risks config; STEP 2 full load = decisive memory test.
source /root/work/env_vllm.sh >/dev/null 2>&1 || true
export PYTHONPATH=/root/work/pydeps5:${PYTHONPATH:-}
export ASCEND_RT_VISIBLE_DEVICES=0
PY=/root/work/venv_vllm/bin/python
SCRIPT=/root/work/b01_deploy_qwen35_9b.py
MODEL=/root/work/models/Qwen3.8-27B
STRUCT=/root/work/results_b10_struct
FULL=/root/work/results_b10_full
LOG=/root/work/b10_test.log
mkdir -p "$STRUCT" "$FULL"
rm -f "$STRUCT/STRUCT-DONE" "$FULL/FULL-DONE" "$LOG"
{
  echo "############ B10 FEASIBILITY TEST $(date -u) ############"
  echo "=== NPU before ==="; npu-smi info 2>/dev/null | grep -iE "910b|hbm" | head -2
  echo ""
  echo "=== STEP 1: STRUCTURAL (keep-layers 4, prefill 64, decode 2) ==="
  $PY $SCRIPT --model $MODEL --keep-layers 4 --prefill-lengths 64 --decode-tokens 2 --warmup 0 --out "$STRUCT" 2>&1
  SE=$?
  echo "STRUCT-EXIT=$SE"
  date -u
  if [ $SE -ne 0 ]; then
    echo "!!! STRUCTURAL FAILED — aborting full load !!!"
  else
    touch "$STRUCT/STRUCT-DONE"
    echo ""
    echo "=== STEP 2: FULL LOAD (all 64 layers, prefill 64, decode 2) — decisive memory test ==="
    $PY $SCRIPT --model $MODEL --keep-layers 0 --prefill-lengths 64 --decode-tokens 2 --warmup 0 --out "$FULL" 2>&1
    echo "FULL-EXIT=$?"
    touch "$FULL/FULL-DONE"
    date -u
  fi
  echo "=== NPU after ==="; npu-smi info 2>/dev/null | grep -iE "910b|hbm" | head -2
  echo "B10-TEST-ALL-DONE $(date -u)"
} >> "$LOG" 2>&1