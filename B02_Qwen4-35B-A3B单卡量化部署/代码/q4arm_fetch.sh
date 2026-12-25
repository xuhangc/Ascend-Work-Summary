#!/bin/bash
# 下载 arm64 版官方 Qwen4 镜像 (quay.io/ascend/vllm-ascend:qwen4-35b-a3b) 并解压到 /root/work/q4arm/root
set +u
source /root/work/env.sh
mkdir -p /root/work/q4arm/layers /root/work/q4arm/root
cd /root/work/q4arm
TOK=$(curl -s --max-time 30 "https://quay.io/v2/auth?service=quay.io&scope=repository:ascend/vllm-ascend:pull" | python3 -c "import sys,json;print(json.load(sys.stdin).get('token',''))")
[ ${#TOK} -lt 100 ] && { echo "TOKEN-FAIL"; exit 1; }
cp /root/work/q4probe/arm64_manifest.json /root/work/q4arm/manifest.json
python3 - "$TOK" <<'PY'
import json, subprocess, sys, os, concurrent.futures, time
tok = sys.argv[1]
m = json.load(open("/root/work/q4arm/manifest.json"))
layers = m["layers"]
os.makedirs("layers", exist_ok=True)
def dl(i):
    fn = f"layers/{i:02d}.tar.gz"
    want = layers[i]["size"]
    if os.path.exists(fn) and os.path.getsize(fn) == want:
        return f"CACHED {i:02d} {want/1e6:.1f}MB"
    url = f"https://quay.io/v2/ascend/vllm-ascend/blobs/{layers[i]['digest']}"
    t0 = time.time()
    if os.path.exists(fn) and os.path.getsize(fn) != want:
        os.remove(fn)
    r = subprocess.run(["curl","-sSL","--retry","5","--retry-delay","3","--max-time","7200",
                        "-H",f"Authorization: Bearer {tok}","-o",fn,url], capture_output=True, text=True)
    got = os.path.getsize(fn) if os.path.exists(fn) else 0
    return f"LAYER {i:02d} rc={r.returncode} got={got/1e6:.1f}MB want={want/1e6:.1f}MB {time.time()-t0:.0f}s"
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    for s in ex.map(dl, range(len(layers))):
        print(s, flush=True)
PY
echo "=== EXTRACT IN ORDER ==="
for f in /root/work/q4arm/layers/*.tar.gz; do
  echo "EXTRACT $(basename $f) $(du -h $f | cut -f1)"
  tar -xzf "$f" -C /root/work/q4arm/root || { echo "EXTRACT-FAIL $f"; exit 1; }
done
echo "=== DONE ==="
touch /root/work/q4arm/ARM-FETCH-DONE
