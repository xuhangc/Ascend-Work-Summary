#!/bin/bash
# 激活 arm64 官方 Qwen4 镜像 CANN 9.3 + Python 3.12 + vLLM 环境
# 与系统 CANN 8.0 (/usr/local/Ascend/ascend-toolkit) 并存；仅共用宿主驱动 /usr/local/Ascend/driver。
set +u
Q4=/root/work/q4arm/root
cd /root
# set_env.sh 硬编码 version_dirpath=/usr/local/Ascend/cann-9.3.0.P253，故建软链指向 arm64 解压根
ln -sfn "$Q4/usr/local/Ascend/cann-9.3.0.P253" /usr/local/Ascend/cann-9.3.0.P253
ln -sfn "$Q4/usr/local/python3.12.13" /usr/local/python3.12.13
ln -sfn "$Q4/vllm-workspace" /vllm-workspace
source /usr/local/Ascend/cann-9.3.0.P253/set_env.sh
[ -f "$Q4/usr/local/Ascend/nnal/atb/set_env.sh" ] && source "$Q4/usr/local/Ascend/nnal/atb/set_env.sh" --cxx_abi=1
export PATH="/usr/local/python3.12.13/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/python3.12.13/lib:$LD_LIBRARY_PATH"
export PYTHONPATH="/vllm-workspace/vllm:/vllm-workspace/vllm-ascend:$PYTHONPATH"
export no_proxy=127.0.0.1,localhost
export NO_PROXY=127.0.0.1,localhost
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_ENGINE_READY_TIMEOUT_S=4800
export HCCL_OP_EXPANSION_MODE=AIV
echo "[env_q4] python=$(python3 -V 2>&1) cann=$ASCEND_HOME_PATH"
