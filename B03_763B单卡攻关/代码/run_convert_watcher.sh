#!/bin/bash
# Conversion watcher: repeatedly convert newly-completed shards until all 48 done.
source /root/work/env.sh
cd /root/work/ascend-lab
export TOKENIZERS_PARALLELISM=false
set -x
while true; do
  python -u b03/convert_dsv41.py 2>&1 | tail -3
  n=$(ls /root/work/models/DSv41/converted/*.conv.safetensors 2>/dev/null | wc -l)
  echo "converted shards: $n/48"
  [ "$n" -ge 48 ] && break
  sleep 120
done
echo CONVERSION-ALL-DONE > /root/work/models/DSv41/converted/ALL.done
