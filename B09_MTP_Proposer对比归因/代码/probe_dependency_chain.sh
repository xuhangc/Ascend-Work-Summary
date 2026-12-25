#!/bin/bash
# probe_dependency_chain.sh — B09 连带阻断探测脚本(只读,服务器可复现)。
#
# B09(MTP proposer 对比归因)是**连带阻断**:它无独立探测价值,三个归因问题
# (MTP-3 接受长度净开销、DFlash2 高接受低吞吐、TP=2 通信占比)全部依赖 B08 的
# "不开投机基线 + MTP 开启"两个可复现 serve 配置。本脚本复现 数据/blocker_probe.json
# 记载的三项前置探测,证明依赖链第一环(可 serve 的 Qwen4)即断。
#
# 与 B08 的 probe_serving_stack.sh 同源;B09 只跑前置三probe(不重复 P6/P7 全栈核查)。
# 运行(昇腾服务器): 先 `source /root/work/env.sh`,再 `bash probe_dependency_chain.sh`。
set -u
MODEL=/root/work/models/Qwen4-35B-A3B
VENV=/root/work/venv_vllm
PYDEPS5=/root/work/pydeps5
SP=$VENV/lib/python3.11/site-packages
export http_proxy=http://172.16.0.4:3928 https_proxy=http://172.16.0.4:3928

echo "=== P1: Qwen4 config 是否可解析(B09 归因依赖 B08 基线,基线依赖可 serve 的 Qwen4) ==="
python3 -c "import json; c=json.load(open('$MODEL/config.json')); t=c.get('text_config',{}); \
print('model_type =',c.get('model_type'),'| tf声明 =',c.get('transformers_version'), \
'| layers =',t.get('num_hidden_layers'),'| experts =',t.get('num_experts')); \
print('mtp字段 =',{k:v for k,v in t.items() if 'mtp' in k}); print('quant_config =',c.get('quantization_config'))"
echo "--- AutoConfig 现栈(pydeps5 5.20.2)— 期望 KeyError qwen4_moe(链第一环断) ---"
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=$PYDEPS5 python3 -c \
  "from transformers import AutoConfig; AutoConfig.from_pretrained('$MODEL')" 2>&1 | tail -2

echo ""; echo "=== P2: transformers 版本供给(带代理 pip index + 5.27.1 wheel 列目录) ==="
$VENV/bin/pip index versions transformers 2>&1 | head -3
$VENV/bin/pip download --no-deps -d /tmp/tf_probe5271 transformers==5.27.1 2>&1 | tail -1
python3 -c "import zipfile,glob; w=glob.glob('/tmp/tf_probe5271/transformers-5.27.1*.whl')[0]; \
z=zipfile.ZipFile(w); q=[n for n in z.namelist() if 'qwen4_moe' in n]; \
print('qwen4_moe 条目 =',len(q),q[:3])"
echo "结论: 版本层可解除(镜像 5.27.1),但只给'能读 config',不产生 proposer 能力;B09 仍需先打通 B08 serving 基线。"

echo ""; echo "=== P3: vllm 0.9.1 是否有 Qwen4 / proposer 集成基础(grep — 期望零命中) ==="
echo "模型目录(qwen*):"; ls $SP/vllm/model_executor/models/ 2>/dev/null | grep -i qwen
echo "全包 grep qwen4 命中数: $(grep -ril qwen4 $SP/vllm/ 2>/dev/null | wc -l)  (0 = 无 Qwen4 后端 -> 无 MTP/DFlash2 可对比)"

echo ""; echo "=== 结论(连带阻断) ==="
cat <<'EOF'
P1 KeyError 'qwen4_moe'(链第一环断)+ P3 grep qwen4 = 0(无 serving 后端)
=> B09 阻断坐实且为连带阻断: 三个归因目标全部依赖 B08 的"基线 serve + MTP 开启"
两个可复现配置,而 B08 已坐实不可 serve。须先按 B08 路径打通新版 serving 栈并复现
基线,B09 才有数据可答。本次未运行 msprof,未测任何接受长度/吞吐。
依赖链图见 图表/b09_dependency_chain.png;探测明细见 数据/blocker_probe.json。
EOF