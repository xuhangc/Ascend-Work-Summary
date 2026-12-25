#!/bin/bash
# Qwen4 官方镜像环境 + W4A8 单卡 TP=1 起服冒烟
set +u
source /root/work/env.sh
export PYTHONPATH=
source /root/work/env_q4.sh
mkdir -p /root/work/results_qwen4
echo "=== versions ==="
python3 - <<'PY'
import torch, torch_npu, vllm, vllm_ascend, transformers
print("torch", torch.__version__, "torch_npu", torch_npu.__version__)
print("vllm", vllm.__version__, "vllm_ascend", getattr(vllm_ascend,"__version__","?"))
print("transformers", transformers.__version__, "npu_count", torch.npu.device_count())
PY
echo "=== npu-smi ==="
npu-smi info | head -20
echo "=== smoke serve ==="
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_ENGINE_READY_TIMEOUT_S=4800
export HCCL_OP_EXPANSION_MODE=AIV
export ASCEND_RT_VISIBLE_DEVICES=0
vllm serve /root/work/models/Qwen4-35B-A3B-w4a8 \
  --host 127.0.0.1 --port 8088 \
  --served-model-name qwen4-35b-a3b-w4a8 \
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
  > /root/work/results_qwen4/q4_smoke_serve.log 2>&1 &
SPID=$!
echo "SERVER_PID=$SPID"
for i in $(seq 1 120); do
  CODE=$(curl -s -o /dev/null -w "%{http_code}" --max-time 3 http://127.0.0.1:8088/health 2>/dev/null)
  if [ "$CODE" = "200" ]; then
     echo "READY after ${i}x10s"
     break
  fi
  if ! kill -0 $SPID 2>/dev/null; then
     echo "SERVER_DIED"
     break
  fi
  sleep 10
done
echo "=== tail serve log ==="
tail -40 /root/work/results_qwen4/q4_smoke_serve.log
CODE=$(curl -s -o /dev/null -w "%{http_code}" --max-time 3 http://127.0.0.1:8088/health 2>/dev/null)
if [ "$CODE" = "200" ]; then
  echo "=== smoke generate ==="
  curl -s --max-time 120 http://127.0.0.1:8088/v1/completions \
    -H "Content-Type: application/json" \
    -d '{"model":"qwen4-35b-a3b-w4a8","prompt":"你好，请介绍一下你自己。","max_tokens":32,"temperature":0}' \
    | tee /root/work/results_qwen4/q4_smoke_gen.json
  echo
  echo "=== npu-smi after ==="
  npu-smi info | head -20
  echo "=== metrics ==="
  curl -s --max-time 5 http://127.0.0.1:8088/metrics | grep -E "spec_decode|kv_cache_usage|num_requests" | head -30
fi
