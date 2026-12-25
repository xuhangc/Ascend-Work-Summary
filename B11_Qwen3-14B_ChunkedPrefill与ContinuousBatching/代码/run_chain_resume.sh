#!/bin/bash
# run_chain_resume.sh — 第 8 次容器回收后重拉 serving 链: B11 fixedbatch(仅缺相) → B12 全量 → 标记。
bash /root/work/serving_batch/run_b11_resume.sh
echo "B11-RESUME-EXIT=$?"
bash /root/work/serving_batch/run_b12.sh
echo "B12-EXIT=$?"
touch /root/work/b11b12.done
echo "CHAIN-RESUME-DONE $(date -u)"
