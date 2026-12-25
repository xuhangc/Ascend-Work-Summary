#!/bin/bash
# probe_serving_stack.sh — B08 阻断探测脚本(只读,服务器可复现)。
#
# 复现 数据/blocker_probe.json(2026-12-24)记载的探测,证明 B08(Qwen4-35B-A3B
# MTP 投机解码基线)为何阻断:MTP 投机解码基线需要"可 serve 的 Qwen4(开/关投机
# 对照)",而没有任何现役 serving 栈支持 qwen4_moe + MTP,且现装 transformers 连
# config 都解析不了。本脚本只做只读探测(pip index / grep / AutoConfig / wheel 列目录),
# 不安装、不启动 serve、不改环境。
#
# 运行(昇腾服务器): 先 `source /root/work/env.sh`(CANN + 代理环境),再 `bash probe_serving_stack.sh`。
set -u
MODEL=/root/work/models/Qwen4-35B-A3B
VENV=/root/work/venv_vllm
PYDEPS5=/root/work/pydeps5
SP=$VENV/lib/python3.11/site-packages
# aliyun 镜像仅经代理可达(裸 DNS 失败);探测 pip index 需带代理
export http_proxy=http://172.16.0.4:3928 https_proxy=http://172.16.0.4:3928

echo "=== P1: Qwen4 config 架构 + MTP 字段 (config.json) ==="
python3 -c "import json; c=json.load(open('$MODEL/config.json')); t=c.get('text_config',{}); \
print('model_type      =',c.get('model_type')); \
print('architectures   =',c.get('architectures')); \
print('tf_version声明  =',c.get('transformers_version')); \
print('num_hidden_layers=',t.get('num_hidden_layers')); \
print('num_experts     =',t.get('num_experts'),'top-',t.get('num_experts_per_tok')); \
print('mtp字段         =',{k:v for k,v in t.items() if 'mtp' in k}); \
print('quant_config    =',c.get('quantization_config'))"

echo ""; echo "=== P2: 配置镜像(aliyun)上的 transformers 版本 ==="
echo "期望: 最新 5.27.1,列表含 5.26.0/5.27.0(纠正'5.26dev 不存在'假设)"
$VENV/bin/pip index versions transformers 2>&1 | head -4

echo ""; echo "=== P3: 现栈(pydeps5 5.20.2)AutoConfig 加载 Qwen4 — 期望 KeyError qwen4_moe ==="
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=$PYDEPS5 python3 -c \
  "from transformers import AutoConfig; AutoConfig.from_pretrained('$MODEL')" 2>&1 | tail -3

echo ""; echo "=== P4: 5.27.1 wheel 是否含 qwen4_moe(仅下载,不安装) ==="
$VENV/bin/pip download --no-deps -d /tmp/tf_probe5271 transformers==5.27.1 2>&1 | tail -1
python3 -c "import zipfile,glob; w=glob.glob('/tmp/tf_probe5271/transformers-5.27.1*.whl')[0]; \
z=zipfile.ZipFile(w); q=[n for n in z.namelist() if 'qwen4' in n]; \
print('qwen4 条目数 =',len(q)); print('关键文件 =',[n for n in q if 'modeling' in n or 'configuration' in n])"

echo ""; echo "=== P5: vllm 0.9.1 是否有 Qwen4 后端(grep — 期望零命中) ==="
echo "模型目录(qwen*):"; ls $SP/vllm/model_executor/models/ 2>/dev/null | grep -i qwen
echo "全包 grep qwen4 命中数: $(grep -ril qwen4 $SP/vllm/ 2>/dev/null | wc -l)  (0 = 无 Qwen4 后端)"

echo ""; echo "=== P6: sglang-ascend 可得性 — 期望 No matching distribution ==="
$VENV/bin/pip index versions sglang-ascend 2>&1 | head -3

echo ""; echo "=== P7: vllm / vllm-ascend 镜像最新(官方要求 vllm>=0.36 nightly) ==="
$VENV/bin/pip index versions vllm 2>&1 | head -2
$VENV/bin/pip index versions vllm-ascend 2>&1 | head -2

echo ""; echo "=== 结论 ==="
cat <<'EOF'
P3 (KeyError 'qwen4_moe') + P5 (grep qwen4 = 0) + P6 (sglang-ascend 无分发)
=> B08 阻断坐实: 现环境无任何 serving 栈支持 qwen4_moe + MTP 投机解码。
P2/P4 表明 transformers 版本层可解除(镜像 5.27.1 含 modeling_qwen4_moe.py),
但那需要新建隔离 venv(tf 5.27.1 要求 torch>=2.6,现 2.5.1)且只解决"能读 config",
不解决"能 serve + MTP 投机调度"。双卡 TP2 放弃后,官方仅 TP2 W4A8 配方亦失硬件前提。
详见 数据/blocker_probe.json 与 报告.md。
EOF