#!/bin/bash
# 重跑 B11+B12 — B12 12-23 全 phase 因代理 proxy 误判 wait_ready REJECTED(serve_lib 12-24 已修 no_proxy)
cd /root/work
source /root/work/env_vllm.sh
echo "B11B12-RERUN-START $(date -u)"
bash /root/work/serving_batch/run_b11.sh
echo "B11-rc=$? $(date -u)"
bash /root/work/serving_batch/run_b12.sh
echo "B12-rc=$? $(date -u)"
echo "B11B12-ALL-DONE $(date -u)"
touch /root/work/b11b12.done
