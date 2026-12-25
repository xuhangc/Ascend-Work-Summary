# vllm-ascend serving env. IMPORTANT: PYTHONPATH must NOT include /root/work/pydeps
# (cp310-built packages there - e.g. regex - shadow/break the venv's py3.11 imports;
#  PYTHONPATH precedes site-packages in sys.path). env.sh itself sets
#  PYTHONPATH=/root/work/pydeps, so we REPLACE it, keeping only the CANN python
#  bindings dir (acl / acl.rt needed by vllm_ascend/device_allocator/camem.py).
source /root/work/env.sh
export PYTHONPATH=/usr/local/Ascend/ascend-toolkit/latest/python/site-packages
# venv_vllm python/pip first on PATH so bare `python` = venv (py3.11 + vllm 0.9.1).
# (Round2 step [6/6] failed "No module named 'vllm'" because bare python resolved
#  to conda; round1 used the full venv path. Prepending makes both work.)
export PATH=/root/work/venv_vllm/bin:$PATH
# ATB stub: torch_npu 2.5.1.post1's libop_plugin_atb.so misses exactly ONE symbol vs
# system ATB 8.0.RC3 (atb::CreateOperation<atb::infer::GroupTopkParam> — MoE routing
# op, never called for dense models). Stub .so defines it (returns -1) so the LAZY
# dlopen on first NPU op succeeds (E2b round3 died exactly there without preload).
# Built by build_atb_stub.sh from /tmp/atb_missing.txt.
export LD_PRELOAD=/root/work/libatb_stub.so${LD_PRELOAD:+:$LD_PRELOAD}
# ATB/NNAL libraries: torch_npu 2.5.1's op_plugin/atb loads libop_plugin_atb.so,
# which dlopens libatb.so from the NNAL package (/usr/local/Ascend/nnal/atb).
# Without this, vllm_ascend's flash-attention path dies at first forward with
# "Please check that the nnal package is installed" (seen in smoke_e2b).
# Both conda torch 2.4.0 and venv torch 2.5.1 report compiled_with_cxx11_abi()=False
# -> cxx_abi_0 (verified on server 2026-12-23). set_env.sh also exports the ATB_*
# op-runner/tiling tuning vars, so sourcing it beats hand-rolling LD_LIBRARY_PATH.
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=0