# Ascend-Work-Summary · 昇腾 910B 大模型推理与微调工程实践

> 在华为昇腾 910B2（64GB HBM）上完成的大模型**部署 / 量化 / 微调 / 并行 / 算子**共 30 个工程任务。全部基于 CANN + torch_npu 自研栈与 vLLM-Ascend / ATB 推理引擎，每个任务含完整报告、可视化图表、原始数据与可复现代码。

## 环境

- **硬件**：2× 昇腾 910B2（64GB HBM/卡），鲲鹏 CPU，容器 cgroup 内存上限 320GB
- **软件栈**：CANN 8.0.RC3 · torch 2.4.0 + torch_npu 2.4.0.post2 · transformers（多版本 venv）· vLLM 0.9.1 + vllm-ascend 0.9.1（源码重建）· ATB / AscendQuant
- **模型**：DeepSeek-V4.1-Flash 763B、Qwen3 全系（0.6B/4B/8B/14B）、Qwen3.5/3.8、Qwen4-35B-A3B、Qwen2.5-VL / Qwen3-VL 多模态等，均经 ModelScope 拉取
- **说明**：部分任务需双卡 TP 或 sglang-ascend / 特定 transformers 版本，受环境所限以可行性分析或单卡降级方案交付，详见各报告。

## 任务索引

| 任务 | 名称 | 状态 | 简介 |
| --- | --- | --- | --- |
| [A01](A01_%E5%A4%8D%E7%8E%B0Jev%E5%86%B3%E7%AD%96%E6%A8%A1%E5%9E%8BQwen2.5-0.5B/) | 复现Jev决策模型Qwen2.5-0.5B | ✅ 已交付 | Jev 本体闭源纯 API（POST /v1/systemone，规格 70-500ms、$0.042/MTok、64k 上下文，训练方法 RLCD）。因此本任务是方法与行为层面的复现，复现路线遵循论 |
| [A02](A02_SFT%E5%BE%AE%E8%B0%83Qwen3-8B/) | SFT微调Qwen3-8B | ✅ 已交付 | 1. 在昇腾 910B2（2×64GB）上完成 Qwen3-8B 全参数 SFT（非 LoRA），baseline + 多因子消融 + 单卡/双卡对照。 |
| [A03](A03_LoRA%E5%BE%AE%E8%B0%83Qwen3-8B/) | LoRA微调Qwen3-8B | ✅ 已交付 | 在昇腾 910B2（64GB）单卡 / 双卡环境下，对 Qwen3-8B 做 LoRA 参数高效微调（PEFT），系统量化以下因素对质量（held-out eval loss）、可训练参数量、显存占用 |
| [A04](A04_DPO%E5%81%8F%E5%A5%BD%E5%AF%B9%E9%BD%90Qwen3-8B/) | DPO偏好对齐Qwen3-8B | ✅ 已交付 | 1. 在昇腾 910B2（2×64GB）上完成 Qwen3-8B DPO 偏好对齐（非 SFT），baseline + β 消融 + 数据集更新 + LoRA/全参对照 + 单双卡对照。 |
| [A05](A05_GRPO%E5%BE%AE%E8%B0%83Qwen3-8B/) | GRPO微调Qwen3-8B | ✅ 已交付 | 在昇腾 910B2（2×64GB HBM）上用 GRPO（Group Relative Policy Optimization） 对 Qwen3-8B 做可验证奖励的强化学习微调，并完成组大小 / K |
| [A06](A06_MiniMind%E6%98%87%E8%85%BE%E9%80%82%E9%85%8D/) | MiniMind昇腾适配 | ✅ 已交付 | 将开源 MiniMind-ascend（fzkun/minimind-ascend，MiniMind 的昇腾移植版）在 910B2 上适配跑通： |
| [A08](A08_NameThatLLM%E6%98%87%E8%85%BE%E9%80%82%E9%85%8D/) | NameThatLLM昇腾适配 | ✅ 已交付 | 1. 同一架构在 910B2 NPU（bf16）上忠实复现（结构逐层对齐 notebook）； |
| [A09](A09_%E6%8C%87%E4%BB%A4%E9%81%B5%E5%BE%AAQwen3.5-4B/) | 指令遵循Qwen3.5-4B | ✅ 已交付 | 每类约束绑定一个程序化 verifier（正则/长度/解析检查，客观判合规，免 LLM 评审）： |
| [A10](A10_Qwen3%E8%83%BD%E5%8A%9B%E7%BC%BA%E9%99%B7%E8%AF%8A%E6%96%AD/) | Qwen3能力缺陷诊断 | ✅ 已交付 | 在昇腾 NPU 上对 Qwen3-0.6B / Qwen3-4B 做三类推理能力的基线诊断，开/关 thinking 两种模式对照，定位具体失败模式（陷入 loop / 指令遵循失败 / 符号拆字错误 |
| [A11](A11_%E8%83%BD%E5%8A%9B%E7%BC%BA%E9%99%B7%E6%B2%BB%E7%96%97Qwen3/) | 能力缺陷治疗Qwen3 | ✅ 已交付 | A10 用 60 道固定探针（Equation / Roman / Gravity 各 20 题）诊断出 Qwen3-0.6B 的三类 |
| [A14](A14_HyperParallel%E5%85%A8%E5%8F%82%E5%BE%AE%E8%B0%83Qwen3-VL/) | HyperParallel全参微调Qwen3-VL | ✅ 已交付 | 1. 以 HyperParallel（昇腾超节点并行库，提供 torch2.4 上唯一可用的 FSDP2 式全切分后端）跑通 Qwen3-VL-4B 全参数微调（双卡）； |
| [B01](B01_Qwen3.5-9B%E5%8D%95%E5%8D%A1%E9%83%A8%E7%BD%B2/) | Qwen3.5-9B单卡部署 | ✅ 已交付 | 即:在完全国产化硬件(鲲鹏 CPU + 昇腾 NPU)上,单卡部署 Qwen3.5-9B,实测首 token 延迟(TTFT)。 |
| [B02](B02_Qwen4-35B-A3B%E5%8D%95%E5%8D%A1%E9%87%8F%E5%8C%96%E9%83%A8%E7%BD%B2/) | Qwen4-35B-A3B单卡量化部署 | ✅ 已交付（量化可行性分析） | 命令：ls -lh /root/work/models/Qwen4-35B-A3B/; du -sh ...（原件 数据/p1_listing.txt） |
| [B03](B03_763B%E5%8D%95%E5%8D%A1%E6%94%BB%E5%85%B3/) | 763B单卡攻关 | ✅ 已交付（改题：单卡跑通 763B） | 任务书"DeepSeek-V4.1-1216 / 763B"对应此模型族（MIT，仓库 510.3GB / 48 分片）： |
| [B04](B04_Qwen2.5-VL-32B_TP2%E5%A4%9A%E6%A8%A1%E6%80%81%E7%93%B6%E9%A2%88/) | Qwen2.5-VL-32B_TP2多模态瓶颈 | 🟡 部分完成（TP=2 需双卡，本机单卡） | TTFT=首 token 延迟；TPOT=(端到端-TTFT)/(输出token-1)；吞吐=输出 tok/s（聚合）；峰值 HBM 由 npu_hbm_sampler.sh 后台采样（1s 间隔）+ |
| [B05](B05_Qwen3-8B_W8A8%E5%8D%95%E5%8D%A1%E6%9C%8D%E5%8A%A1%E5%8E%8B%E6%B5%8B/) | Qwen3-8B_W8A8单卡服务压测 | ✅ 已交付 | 三方自洽：理论 144 KB/token → 引擎 44 GB 池(301,768 tok) → 观测并发 8 仅用 11.2%。 |
| [B06](B06_Qwen3-8B%E4%B8%89%E6%A1%A3%E9%87%8F%E5%8C%96%E5%AF%B9%E7%85%A7/) | Qwen3-8B三档量化对照 | ✅ 已交付 | 数据：数据/b06_bf16.json（serve_bench.py 输出，tag=b06_bf16，ts=2026-12-24 04:16:32），辅以 数据/b06_bf16_engine_arg |
| [B07](B07_Qwen2.5-VL-7B_TP1TP2%E5%AF%B9%E7%85%A7/) | Qwen2.5-VL-7B_TP1TP2对照 | 🟡 部分完成（TP=2 需双卡，本机单卡） | 同 B04 §2.1（venv_vllm py3.11 + torch/torch_npu 2.5.1(.post1) + vllm/vllm-ascend 0.9.1 + pydeps5 trans |
| [B08](B08_Qwen4-35B-A3B_MTP%E6%8A%95%E6%9C%BA%E8%A7%A3%E7%A0%81%E5%9F%BA%E7%BA%BF/) | Qwen4-35B-A3B_MTP投机解码基线 | ✅ 已交付（MTP 可行性分析） | MTP 投机解码不是模型权重自带开关，而是 serving 框架的 proposer/验证机制：需要框架识别 Qwen4 架构、加载其 MTP 层（config 中 mtp.num_hidden_la |
| [B09](B09_MTP_Proposer%E5%AF%B9%E6%AF%94%E5%BD%92%E5%9B%A0/) | MTP_Proposer对比归因 | ✅ 已交付（实测回填） | 1. 前提缺失：B09 是 B08 的对比/归因扩展——需要先有"不开投机基线 + MTP 开启"两个可复现的 serve 配置（B08 交付物）。B08 已判定阻断：vllm-ascend 0.9. |
| [B10](B10_SGLANG%E9%83%A8%E7%BD%B2Qwen3.8-27B/) | SGLANG部署Qwen3.8-27B | 🟡 部分完成（sglang-ascend 不存在） | Qwen3.8 是新 qwen3_5 架构,需 transformers ≥5.20(pydeps5=5.20.2);但 tf5 在低版本 torch 下会"Disabling PyTorch"。解法 |
| [B11](B11_Qwen3-14B_ChunkedPrefill%E4%B8%8EContinuousBatching/) | Qwen3-14B_ChunkedPrefill与ContinuousBatching | ✅ 已交付 | 每阶段：bench 网格（并发 1/4/8 × 输入 200/1000/4000）+ blocking_probe。 |
| [B12](B12_Qwen3-14B_KV%E5%88%86%E9%A1%B5PagedAttention/) | Qwen3-14B_KV分页PagedAttention | ✅ 已交付 | \* 峰值 KV 使用率 / Running / Pending 取自 b12_kvpressure_serve.log 5s 周期行（按 profile 时间窗切分）；JSON 的 metrics_ |
| [B14](B14_PD%E5%88%86%E7%A6%BB/) | PD分离 | ✅ 已交付 | 贪心解码（temperature=0），输出 128 token，重复 3 次取中位（去掉首次 warmup）。 |
| [B15](B15_FA_TP%E6%89%A9%E5%B1%95%E4%B8%8E%E9%80%9A%E4%BF%A1%E9%9A%90%E8%97%8F/) | FA_TP扩展与通信隐藏 | ✅ 已交付 | 1. torch_npu profiler chrome trace，按内核名聚合设备时间，分类为 |
| [B16](B16_CP%E9%95%BF%E5%BA%8F%E5%88%97%E6%9D%83%E8%A1%A1/) | CP长序列权衡 | ✅ 已交付 | 1. single：单卡 FA + KV cache，单次 prefill（"无重计算"形态）； |
| [B17](B17_%E9%87%8F%E5%8C%96FA_TP2%E4%BA%A4%E4%BA%92/) | 量化FA_TP2交互 | ✅ 已交付 | 激活 per-token 动态 int8（npu_dynamic_quant + npu_quant_matmul）， |
| [B18](B18_%E8%9E%8D%E5%90%88%E7%AE%97%E5%AD%90TP2%E6%94%B6%E7%9B%8A/) | 融合算子TP2收益 | ✅ 已交付 | Qwen3 使用 RMSNorm（非 LayerNorm），因此"Attention 后处理融合"的可实现形态 |
| [B20](B20_ViDiTQ%E9%87%8F%E5%8C%96%E6%98%87%E8%85%BE%E8%BF%81%E7%A7%BB/) | ViDiTQ量化昇腾迁移 | ✅ 已交付 | 1. 把 ViDiT-Q 的低比特量化方案（ diffusion Transformer W8A8）迁移到昇腾：用 AscendQuantLinear 替换原 CUDA 量化路径。 |
| [B21](B21_cann-recipes%E4%B8%80%E9%94%AE%E9%83%A8%E7%BD%B2Qwen3-8B/) | cann-recipes一键部署Qwen3-8B | ✅ 已交付 | cann-recipes-infer 风格的 qwen3_8b 教程，本质是：一条命令把 Qwen3-8B 拉起成 OpenAI 兼容服务，并能验证它真的能生成。在本项目栈上，等价交付物为 代码/on |

## 目录结构

每个任务文件夹统一包含：

- **`报告.md`** — 完整报告（图文并貌，含结论 / 方法 / 数据 / 图表 / 代码说明）
- **`图表/`** — 可视化 PNG
- **`数据/`** — 原始结果 JSON / 训练日志 / 配置
- **`代码/`** — 可复现脚本（训练 / 推理 / 压测 / 绘图）

## 模型权重（Git LFS）

部分大权重文件（如 LoRA adapter、分类头，单个 90–124MB）通过 **Git LFS** 存储。克隆后请执行：

```bash
git lfs install   # 首次
git lfs pull    # 拉取权重实际内容
```

## 复现

各任务 `代码/` 内脚本依赖服务器端环境（`/root/work/env.sh` 提供 CANN / 代理 / PYTHONPATH）。关键脚本头部注释含运行命令与依赖说明；详见对应 `报告.md` 的"复现"章节。

