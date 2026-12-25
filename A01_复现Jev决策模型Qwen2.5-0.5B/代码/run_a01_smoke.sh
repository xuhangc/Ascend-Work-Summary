#!/usr/bin/env bash
# A01 smoke: verify the 4 fixes (single-token candidates, score 2-9, no logits_to_keep,
# NOUL_FAMS typo) end-to-end on the server BEFORE the full sweep.
# base smoke exercises the eval/prefill path; lora smoke exercises train()+KL+peft.
set +u
cd /root/work
source /root/work/env.sh
set -u
export PYTHONPATH=${PYTHONPATH:-}
OUT=/root/work/results_a01_smoke
mkdir -p "$OUT"
rm -f "$OUT"/*.json "$OUT"/SMOKE-A01.done
PY=python3
COMMON="--model /root/work/models/Qwen2.5-0.5B --out $OUT --latbench 16"
echo "=== A01 smoke start $(date) ==="
echo "--- BASE smoke (eval/prefill path, data_n 128) ---"
$PY train_jev_05b.py --tag a01_smoke_base --mode base --epochs 0 --data_n 128 $COMMON 2>&1
echo "BASE-EXIT=$?"
echo "--- LORA smoke (train+KL path, r8 kl0.1 1ep data_n 128) ---"
$PY train_jev_05b.py --tag a01_smoke_lora --mode lora --lora_r 8 --kl_lambda 0.1 --epochs 1 --data_n 128 $COMMON 2>&1
echo "LORA-EXIT=$?"
echo "=== A01 smoke end $(date) ==="
touch /root/work/results_a01_smoke/SMOKE-A01.done