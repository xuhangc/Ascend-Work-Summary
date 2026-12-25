#!/bin/bash
# vl_smoke.sh — B04/B07 可行性: Qwen2.5-VL-7B vllm-ascend 多模态冒烟
# 卡0, 端口8001 (避开链的8000)。v5: 修正 Content-Type 笔误(application-json→application/json),
# 捕获 HTTPError 响应体(拿到 vllm 精确拒绝原因), 加 text-only 对照请求隔离图像/格式问题。
# 前置补丁(已落地 venv_vllm): vllm_ascend/ops/rotary_embedding.py mrope_forward
#   try/except 回退 vllm 原生纯 torch mrope (CANN 8.0.RC3 缺 aclnnRopeWithSinCosCache)。
source /root/work/env_vllm.sh
export no_proxy="127.0.0.1,localhost,::1"; export NO_PROXY="$no_proxy"
export ASCEND_RT_VISIBLE_DEVICES=0
LOG=/root/work/serving_logs/vl_smoke_serve.log
MODEL=/root/work/models/Qwen2.5-VL-7B
rm -f /root/work/vl_smoke.done
nohup python -m vllm.entrypoints.openai.api_server --model "$MODEL" --served-model-name qwen25vl \
  --host 127.0.0.1 --port 8001 --max-model-len 8192 --gpu-memory-utilization 0.5 \
  --limit-mm-per-prompt '{"image": 1}' --dtype bfloat16 > "$LOG" 2>&1 &
SRV=$!
echo $SRV > /root/work/serving_logs/vl_smoke.pid
RC=99
for i in $(seq 1 150); do
  if curl -sf --noproxy "*" http://127.0.0.1:8001/v1/models >/dev/null 2>&1; then echo "READY after $((i*5))s"; RC=0; break; fi
  kill -0 $SRV 2>/dev/null || { echo "SERVER-DIED at $((i*5))s"; RC=2; break; }
  sleep 5
done
if [ "$RC" = "0" ]; then
python - <<'PY'
import base64, io, json, urllib.request, urllib.error
from PIL import Image

URL = "http://127.0.0.1:8001/v1/chat/completions"

def post(payload, timeout=300):
    req = urllib.request.Request(URL, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        r = urllib.request.urlopen(req, timeout=timeout)
        return json.load(r)
    except urllib.error.HTTPError as e:
        body = b""
        try:
            body = e.read()
        except Exception:
            pass
        print(f"HTTP-ERR {e.code}: {body.decode(errors='replace')[:800]}", flush=True)
        raise

# 1) text-only control — isolates request-format vs image/processor issues
t = post({"model": "qwen25vl", "max_tokens": 16,
          "messages": [{"role": "user", "content": "Say OK."}]})
print("TEXT-CTRL-OK:", (t["choices"][0]["message"]["content"] or "")[:80], flush=True)

# 2) image request — 64x64 solid red PNG
buf = io.BytesIO(); Image.new("RGB", (64, 64), (200, 30, 30)).save(buf, format="PNG")
b64 = base64.b64encode(buf.getvalue()).decode()
r = post({"model": "qwen25vl", "max_tokens": 32, "messages": [{"role": "user", "content": [
  {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
  {"type": "text", "text": "What is the dominant color of this image? Answer in one word."}]}]})
print("VL-RESP:", r["choices"][0]["message"]["content"][:200], flush=True)
print("VL-SMOKE-OK")
PY
RC=$?
fi
echo "VL-EXIT=$RC"
kill $SRV 2>/dev/null; sleep 3; kill -9 $SRV 2>/dev/null
pkill -9 -f "served-model-name qwen25vl" 2>/dev/null
touch /root/work/vl_smoke.done
