#!/bin/bash
# Resumable downloader for deepseek-ai/DeepSeek-V4.1-Flash-1214 (510GB).
# Verifies each file against meta/files.json sizes; resumes partial files.
export https_proxy=http://172.16.0.4:3928 http_proxy=http://172.16.0.4:3928
BASE="https://www.modelscope.cn/api/v1/models/deepseek-ai/DeepSeek-V4.1-Flash-1214/repo?Revision=master&FilePath="
DEST=/root/work/models/DSv41
cd "$DEST" || exit 1

# emit "path size" lines for every non-tree file
python3 - <<'PY' > /tmp/dsv41_files.txt
import json
d = json.load(open("/root/work/models/DSv41/meta/files.json"))
files = (d.get("Data") or {}).get("Files") or []
for f in files:
    if f.get("Type") != "tree":
        print(f.get("Path"), f.get("Size", 0))
PY

fetch_one() {
  local path="$1" size="$2"
  local fn
  fn="$(basename "$path")"
  if [ -f "$fn" ]; then
    local actual
    actual=$(stat -c %s "$fn" 2>/dev/null || echo 0)
    if [ "$actual" = "$size" ]; then
      echo "SKIP $fn ($size)"
      return 0
    fi
  fi
  local attempt
  for attempt in 1 2 3 4 5 6; do
    # after repeated resume failures, drop the partial file and restart fresh
    if [ "$attempt" -ge 4 ] && [ -f "$fn" ]; then
      echo "FRESH-START $fn (removing partial)"
      rm -f "$fn"
    fi
    # resume partial download
    curl -sL -C - --connect-timeout 30 --max-time 3600 -o "$fn" "${BASE}${path}"
    local actual
    actual=$(stat -c %s "$fn" 2>/dev/null || echo 0)
    if [ "$actual" = "$size" ]; then
      echo "OK $fn ($size) [attempt $attempt]"
      return 0
    fi
    # if resume is not supported, restart from scratch once
    if [ "$actual" != "0" ] && [ "$actual" != "$size" ]; then
      echo "RESUME-INCOMPLETE $fn have=$actual want=$size attempt=$attempt"
      sleep 5
      continue
    fi
    echo "RETRY $fn attempt=$attempt have=$actual want=$size"
    sleep 15
  done
  echo "FAIL $fn"
  return 1
}
export -f fetch_one
export BASE

# small files first (serial), then shards with 2-way parallelism
grep -v "safetensors$" /tmp/dsv41_files.txt | while read -r p s; do
  [ -z "$p" ] && continue
  fetch_one "$p" "$s"
done >> "$DEST/download.log" 2>&1

grep "safetensors$" /tmp/dsv41_files.txt | xargs -P 2 -n 2 bash -c 'fetch_one "$0" "$1"' >> "$DEST/download.log" 2>&1

echo "ALL-DOWNLOADS-ATTEMPTED $(date)" >> "$DEST/download.log"
# final verification summary
python3 - <<'PY' >> "$DEST/download.log" 2>&1
import json, os
d = json.load(open("/root/work/models/DSv41/meta/files.json"))
files = (d.get("Data") or {}).get("Files") or []
ok = bad = 0
for f in files:
    if f.get("Type") == "tree":
        continue
    p = os.path.join("/root/work/models/DSv41", os.path.basename(f["Path"]))
    sz = f.get("Size", 0)
    if os.path.exists(p) and os.path.getsize(p) == sz:
        ok += 1
    else:
        bad += 1
        print("MISSING/INCOMPLETE:", f["Path"], os.path.getsize(p) if os.path.exists(p) else -1, "want", sz)
print(f"VERIFY ok={ok} bad={bad}")
PY
echo "DOWNLOAD-DONE $(date)" >> "$DEST/download.log"
