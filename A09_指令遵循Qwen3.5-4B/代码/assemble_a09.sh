#!/bin/bash
# ============================================================================
# assemble_a09.sh — A09 bench 完成后一键组装交付物。
#
# 流程: 从服务器取回 bench 产物 → 合并训练历史(sft/dpo) → 出 4 张图。
#   1) fetch : scp a09_metrics.json / bench_records.json / bench_partial_*.jsonl
#              (服务器 /root/work/results_a09/, 带 SSH 重试抗掉线) → 本地 数据/
#   2) merge : merge_a09_metrics.py 把 sft_history(2 epoch)+dpo_history(1 epoch)
#              注入 a09_metrics.json(bench 跑只写 bench+generalization_gap, 会覆盖
#              旧文件丢掉训练曲线数据源; 历史值逐字取自 train.log/train_resume.log/
#              a09_metrics_train_backup.json, 硬编码在 merge 脚本内)
#   3) figs  : make_a09_figs.py 读 数据/a09_metrics.json → 图表/ 4 PNG
#              (compliance_by_type / visible_vs_heldout / training_curves / family)
#
# 用法:  bash assemble_a09.sh        (在任意目录; 路径相对本脚本解析)
# 前置:  bench 已跑完(服务器有 a09_metrics.json + bench_partial_*.jsonl);
#        训练已完成(lora_sft.safetensors / lora_dpo.safetensors 在服务器, 不入交付)。
# 交付:  数据/(bench 产物+合并后 metrics) + 图表/(4 PNG)。报告 §四/§五 据 metrics 回填。
# ============================================================================
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"          # .../A09_指令遵循Qwen3.5-4B/代码
ROOT="$(dirname "$HERE")"                       # .../A09_指令遵循Qwen3.5-4B
DATA="$ROOT/数据"; FIGS="$ROOT/图表"
ALIAS="ascend-huanxin"                          # ~/.ssh/config 别名(经 127.0.0.1:2222 relay)
SRV="/root/work/results_a09"
mkdir -p "$DATA" "$FIGS"

# fetch <remote_filename> — scp 带 6 次重试(SSH/relay 不稳), 成功即返回
fetch() {
  local f="$1" out="$DATA/$1"
  for i in 1 2 3 4 5 6; do
    if scp -o ConnectTimeout=15 -o StrictHostKeyChecking=no -o BatchMode=yes \
         "$ALIAS:$SRV/$f" "$out" 2>/dev/null; then
      echo "[fetch] OK   $f  ($(wc -c < "$out" | tr -d ' ') bytes)"
      return 0
    fi
    echo "[fetch] retry $f  ($i/6)"; sleep 5
  done
  echo "[fetch] FAIL $f  (服务器可能尚未生成/掉线)"; return 1
}

echo "=== A09 assemble start $(date -u) ==="
echo "--- 1) fetch bench 产物 ($ALIAS:$SRV → 数据/) ---"
for f in a09_metrics.json bench_records.json \
         bench_partial_base.jsonl bench_partial_sft.jsonl bench_partial_full.jsonl; do
  fetch "$f" || echo "         (跳过缺失: $f)"
done

echo "--- 2) 合并训练历史 (merge_a09_metrics.py --force) ---"
if [ -f "$DATA/a09_metrics.json" ]; then
  python3 "$HERE/merge_a09_metrics.py" "$DATA/a09_metrics.json" --force || { echo "MERGE-FAIL"; exit 1; }
else
  echo "MERGE-SKIP: 数据/a09_metrics.json 不存在(bench 未完成?)"
fi

echo "--- 3) 出图 (make_a09_figs.py) ---"
python3 "$HERE/make_a09_figs.py" || { echo "FIGS-FAIL"; exit 1; }

echo "=== A09 assemble done $(date -u) ==="
echo "数据: $DATA"; ls -la "$DATA" 2>/dev/null | grep -vE '^total|^d'
echo "图表: $FIGS"; ls -la "$FIGS"/*.png 2>/dev/null