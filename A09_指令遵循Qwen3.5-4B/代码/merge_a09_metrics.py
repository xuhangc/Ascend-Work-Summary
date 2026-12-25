"""A09 metrics 合并工具 — 把训练历史(SFT/DPO)注入 bench 跑产出的 a09_metrics.json。

背景: a09_train_npu.py 的 --stage bench 分支只写 bench + generalization_gap, 不设
sft_history/dpo_history(那两键仅在 stage in {sft,full}/{dpo,full} 时写), 且会覆盖旧
a09_metrics.json。故单独跑 bench 后, 训练曲线(fig3)缺数据源。本工具把训练历史从日志
重建并注入, 使 make_a09_figs.py 的 fig3(训练曲线)有数据, 同时完整保留 bench 数据。

训练历史来源(逐字, 可复核):
  sft_history  ← 服务器 /root/work/results_a09/train.log  L41/L43:
      [sft epoch 1/2] {'epoch':1,'train_loss':0.9806,'val_loss':0.2467,'epoch_s':874.2,'tok_s':20.6,'gstep':67}
      [sft epoch 2/2] {'epoch':2,'train_loss':0.1471,'val_loss':0.1823,'epoch_s':837.8,'tok_s':21.5,'gstep':134}
  dpo_history  ← /root/work/results_a09/train_resume.log L227 + a09_metrics_train_backup.json:
      [dpo epoch 1/1] {'epoch':1,'train_loss':0.0,'reward_acc':1.0,'reward_margin':209.306,'epoch_s':1428.0,'gstep':100}
    (train_loss=0.0 / reward_acc=1.0 / reward_margin=209.3 = 合成偏好数据被立即学透 → DPO 饱和,
     与 A04 DPO 的 beta 扫描同一发现; 如实保留, 不修饰。)

用法: python3 merge_a09_metrics.py [metrics_path]   (默认 ../数据/a09_metrics.json)
幂等: 若 sft_history/dpo_history 已存在则默认跳过(--force 覆盖)。bench 数据永不改动。
"""
import os, sys, json

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
_pos = [a for a in sys.argv[1:] if not a.startswith("--")]
METRICS_PATH = _pos[0] if _pos else os.path.join(ROOT, "数据", "a09_metrics.json")
FORCE = "--force" in sys.argv

SFT_HISTORY = [
    {"epoch": 1, "train_loss": 0.9806, "val_loss": 0.2467, "epoch_s": 874.2, "tok_s": 20.6, "gstep": 67},
    {"epoch": 2, "train_loss": 0.1471, "val_loss": 0.1823, "epoch_s": 837.8, "tok_s": 21.5, "gstep": 134},
]
DPO_HISTORY = [
    {"epoch": 1, "train_loss": 0.0, "reward_acc": 1.0, "reward_margin": 209.306, "epoch_s": 1428.0, "gstep": 100},
]

def main():
    if not os.path.exists(METRICS_PATH):
        print(f"[merge] metrics not found: {METRICS_PATH}")
        print("[merge] 先 bench 完成后取回服务器 a09_metrics.json 到 数据/, 再跑本脚本。")
        sys.exit(1)
    with open(METRICS_PATH) as f:
        d = json.load(f)
    bench_keys = list((d.get("bench") or {}).keys())
    changed = []
    if FORCE or not d.get("sft_history"):
        d["sft_history"] = SFT_HISTORY
        changed.append("sft_history")
    if FORCE or not d.get("dpo_history"):
        d["dpo_history"] = DPO_HISTORY
        changed.append("dpo_history")
    # 原子写回(临时文件 + rename), bench 数据原样保留
    tmp = METRICS_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)
    os.replace(tmp, METRICS_PATH)
    print(f"[merge] wrote {METRICS_PATH}")
    print(f"[merge] injected: {changed or '(none — already present, use --force)'}")
    print(f"[merge] preserved bench configs: {bench_keys}")
    print(f"[merge] sft epochs={len(d.get('sft_history') or [])} dpo epochs={len(d.get('dpo_history') or [])}")
    print(f"[merge] stage={d.get('stage')} generalization_gap keys={list((d.get('generalization_gap') or {}).keys())}")

if __name__ == "__main__":
    main()