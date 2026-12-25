#!/bin/bash
# run_a05_chain.sh — chain the A05 GRPO sweep to run AFTER the A04 DPO sweep completes,
# so the two 8B sweeps never contend for the same 2×910B2 NPUs. Waits for the A04
# completion marker, clears stale FAIL marks/log, runs the (fixed) sweep, then marks done.
set -u
OUT=/root/work/results_a05
CHAINLOG=/root/work/a05_chain.log
echo "[a05-chain] waiting for /root/work/A04-RERUN.done ... $(date)" >> "$CHAINLOG"
while [ ! -f /root/work/A04-RERUN.done ]; do sleep 30; done
mkdir -p "$OUT"
rm -f "$OUT"/*.FAIL "$OUT"/SWEEP-A05.done
[ -f "$OUT/sweep_a05.log" ] && mv "$OUT/sweep_a05.log" "$OUT/sweep_a05_prev.log"
echo "[a05-chain] A04 done -> starting A05 sweep $(date)" >> "$CHAINLOG"
bash /root/work/run_a05_sweep.sh
touch /root/work/A05-RERUN.done
echo "[a05-chain] A05 sweep finished $(date)" >> "$CHAINLOG"