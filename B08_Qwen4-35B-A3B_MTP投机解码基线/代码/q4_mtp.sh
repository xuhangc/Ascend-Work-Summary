#!/bin/bash
# Qwen4 W4A8 TP=1 + MTP 投机解码 (num_speculative_tokens=3) 起服 + bench
set +u
source /root/work/env.sh
export PYTHONPATH=
source /root/work/env_q4.sh
mkdir -p /root/work/results_qwen4
echo "=== versions ==="
python3 - <<'PY'
import torch, torch_npu, vllm, transformers
print("torch", torch.__version__, "torch_npu", torch_npu.__version__)
print("vllm", vllm.__version__, "transformers", transformers.__version__, "npu_count", torch.npu.device_count())
PY
echo "=== stop old server ==="
pkill -f "vllm serve /root/work/models/Qwen4-35B-A3B-w4a8" 2>/dev/null
sleep 20
echo "=== mtp serve ==="
export ASCEND_RT_VISIBLE_DEVICES=0
vllm serve /root/work/models/Qwen4-35B-A3B-w4a8 \
  --host 127.0.0.1 --port 8088 \
  --served-model-name qwen4-35b-a3b-w4a8-mtp \
  --trust-remote-code \
  --quantization ascend \
  --tensor-parallel-size 1 \
  --data-parallel-size 1 \
  --max-model-len 4096 \
  --max-num-seqs 4 \
  --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.90 \
  --engram-config '{"cpu_offload":true,"dp_shared_memory":false}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":3,"enforce_eager":false}' \
  > /root/work/results_qwen4/q4_mtp_serve.log 2>&1 &
SPID=$!
echo "SERVER_PID=$SPID"
for i in $(seq 1 120); do
  CODE=$(curl -s -o /dev/null -w "%{http_code}" --max-time 3 http://127.0.0.1:8088/health 2>/dev/null)
  if [ "$CODE" = "200" ]; then echo "READY after ${i}x10s"; break; fi
  if ! kill -0 $SPID 2>/dev/null; then echo "SERVER_DIED"; break; fi
  sleep 10
done
CODE=$(curl -s -o /dev/null -w "%{http_code}" --max-time 3 http://127.0.0.1:8088/health 2>/dev/null)
if [ "$CODE" = "200" ]; then
  echo "=== mtp generate ==="
  curl -s --max-time 180 http://127.0.0.1:8088/v1/completions \
    -H "Content-Type: application/json" \
    -d '{"model":"qwen4-35b-a3b-w4a8-mtp","prompt":"你好，请介绍一下你自己。","max_tokens":32,"temperature":0}' \
    | tee /root/work/results_qwen4/q4_mtp_gen.json
  echo
  echo "=== bench (same as no-mtp) ==="
  python3 /root/work/serve_bench.py --base-url http://127.0.0.1:8088 \
    --model qwen4-35b-a3b-w4a8-mtp --tokenizer /root/work/models/Qwen4-35B-A3B-w4a8 \
    --tag b08_mtp3 --concurrency 1 --input-tokens 128,512,1024 --max-tokens 64 \
    --num-requests 12 --out /root/work/results_qwen4/b08_mtp3.json \
    > /root/work/results_qwen4/b08_mtp3.log 2>&1
  echo "BENCH-EXIT=$?"
  echo "=== spec decode metrics ==="
  curl -s --max-time 5 http://127.0.0.1:8088/metrics | grep -E "spec_decode|num_speculative|num_draft" | head -20
  echo "=== npu-smi ==="
  npu-smi info | grep -E "910B2|VLLM|EngineCor" | head -6
fi
echo "MTP-DONE"
