#!/bin/bash
# npu_hbm_sampler.sh — 压测期 HBM 显存循环采样 (B07/B04 用)。
#
# 用法:
#   bash npu_hbm_sampler.sh start <tag> [interval_s=2]   # 后台起采样, 写 CSV + pid 文件
#   bash npu_hbm_sampler.sh stop  <tag>                  # 停采样, 打印峰值 HBM
#   bash npu_hbm_sampler.sh peak  <tag>                  # 只打印 CSV 峰值 (不停止)
#
# 产出: /root/work/results_serving/<tag>_hbm.csv
#       表头: timestamp,device,hbm_used_mb,hbm_total_mb   (timestamp 为 UTC ISO8601)
#       pid 文件: /root/work/results_serving/<tag>_hbm.pid
#       采样日志: /root/work/serving_logs/<tag>_hbm_sampler.log
#
# 约定:
#   - 先 source /root/work/env.sh (裸 SSH 下 npu-smi 缺 libc_sec.so, 见历史事故)。
#   - 解析 `npu-smi info` 默认表: 设备行形如
#       | 0     910B2          ... | 3482 / 65536 | ...   (HBM-Usage(MB) 列)
#     取第 2 个 '|' 字段为 device index, 第 4 个 '|' 字段里 "used / total"。
#     解析失败时只记一条 # PARSE_FAIL 注释行, 不中断循环 (npu-smi 偶发输出抖动)。
#   - start 若同 tag 已有存活进程则拒绝重复启动; stop 幂等 (无 pid 文件也 rc=0)。
# 注意: 本脚本只读 npu-smi, 不启停任何服务/模型。

SERVING_LOGS=${SERVING_LOGS:-/root/work/serving_logs}
RESULTS_SERVING=${RESULTS_SERVING:-/root/work/results_serving}
mkdir -p "$SERVING_LOGS" "$RESULTS_SERVING"

# 裸 SSH 下 npu-smi 需要 env.sh 里的库路径; 已 source 过则重复 source 无害。
if [ -f /root/work/env.sh ]; then
  # shellcheck disable=SC1091
  source /root/work/env.sh 2>/dev/null || true
fi

csv_path() { echo "$RESULTS_SERVING/${1}_hbm.csv"; }
pid_path() { echo "$RESULTS_SERVING/${1}_hbm.pid"; }
log_path() { echo "$SERVING_LOGS/${1}_hbm_sampler.log"; }

# 从一段 npu-smi info 输出里抽取所有 "device,used_mb,total_mb" 行 (awk, 失败静默)
parse_npu_smi() {
  awk -F'|' '
    /^\|[[:space:]]*[0-9]+[[:space:]]/ {
      dev = $2; gsub(/^[ \t]+|[ \t]+$/, "", dev)
      if (dev !~ /^[0-9]+$/) next
      # 找包含 "数字 / 数字" 的字段 (HBM-Usage 列)
      for (i = 3; i <= NF; i++) {
        if ($i ~ /[0-9]+[[:space:]]*\/[[:space:]]*[0-9]+/) {
          split($i, parts, "/")
          used = parts[1]; total = parts[2]
          gsub(/[^0-9]/, "", used); gsub(/[^0-9]/, "", total)
          if (used != "" && total != "") {
            print dev "," used "," total
            break
          }
        }
      }
    }' "$@"
}

print_peak() {  # print_peak <tag> — 打印 CSV 里 used_mb 最大值 (无数据则提示)
  local TAG=$1 CSV; CSV=$(csv_path "$TAG")
  if [ ! -f "$CSV" ]; then echo "[hbm] no csv for $TAG ($CSV)"; return 1; fi
  awk -F, '!/^#/ && $1 != "timestamp" && NF >= 4 && $3 ~ /^[0-9]+$/ {
             if ($3 > peak) { peak = $3; dev = $2; ts = $1 }
           } END {
             if (peak) printf "[hbm] peak %s: device=%s used=%s MB at %s (csv=%s)\n", tag, dev, peak, ts, csv
             else printf "[hbm] %s: no usable samples in %s\n", tag, csv
           }' tag="$TAG" csv="$CSV" "$CSV"
}

do_start() {
  local TAG=${1:?usage: start <tag> [interval_s]} INTERVAL=${2:-2}
  local PIDF; PIDF=$(pid_path "$TAG")
  if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then
    echo "[hbm] already running for $TAG (pid $(cat "$PIDF"))"; return 1
  fi
  rm -f "$PIDF"
  local CSV; CSV=$(csv_path "$TAG")
  # 表头先行写入 (截断旧文件: 每次 start 视为新一轮采样)
  echo "timestamp,device,hbm_used_mb,hbm_total_mb" > "$CSV"
  nohup bash -c '
    TAG="$1"; INTERVAL="$2"; CSV="$3"; LOG="$4"
    echo "[hbm] sampler start tag=$TAG interval=${INTERVAL}s csv=$CSV $(date -u +%FT%TZ)" >> "$LOG"
    while true; do
      TS=$(date -u +%FT%TZ)
      OUT=$(npu-smi info 2>/dev/null)
      PARSED=$(printf "%s\n" "$OUT" | parse_fn)
      if [ -z "$PARSED" ]; then
        echo "# $TS PARSE_FAIL" >> "$CSV"
      else
        while IFS= read -r row; do
          [ -n "$row" ] && echo "$TS,$row" >> "$CSV"
        done <<< "$PARSED"
      fi
      sleep "$INTERVAL"
    done
  ' _ "$TAG" "$INTERVAL" "$CSV" "$(log_path "$TAG")" \
    > "$(log_path "$TAG")" 2>&1 &
  # parse_fn 需要在子 shell 里可用: 通过 export -f 传函数 (bash 子进程继承)
  echo $! > "$PIDF"
  echo "[hbm] started tag=$TAG pid=$(cat "$PIDF") interval=${INTERVAL}s csv=$CSV"
}

do_stop() {
  local TAG=${1:?usage: stop <tag>}
  local PIDF; PIDF=$(pid_path "$TAG")
  if [ -f "$PIDF" ]; then
    local P; P=$(cat "$PIDF")
    if kill -0 "$P" 2>/dev/null; then
      kill "$P" 2>/dev/null
      for _ in $(seq 1 10); do kill -0 "$P" 2>/dev/null || break; sleep 1; done
      kill -9 "$P" 2>/dev/null
      echo "[hbm] stopped tag=$TAG pid=$P"
    else
      echo "[hbm] pid $P already gone (tag=$TAG)"
    fi
    rm -f "$PIDF"
  else
    echo "[hbm] no pid file for $TAG (already stopped?)"
  fi
  print_peak "$TAG"
}

# 子 shell 需要的解析函数: 与 parse_npu_smi 同逻辑, 以字符串形式注入
parse_fn() { parse_npu_smi; }
export -f parse_npu_smi parse_fn

case "${1:-}" in
  start) do_start "$2" "${3:-2}" ;;
  stop)  do_stop "$2" ;;
  peak)  print_peak "$2" ;;
  *) echo "usage: $0 {start <tag> [interval_s] | stop <tag> | peak <tag>}"; exit 2 ;;
esac
