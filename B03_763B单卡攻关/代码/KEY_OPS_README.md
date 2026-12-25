# B03 关键算子实现索引（改题：量化与 offload 方案 + 1-2 个关键算子）

重点实现的 2 个算子：

## ① MoE 分组路由 + `npu_grouped_matmul` 融合链
- 文件：`moe_ops_test.py`
- 关键行：`main()` L28-132；门控 L41 `torch_npu.npu_moe_gating_top_k_softmax`；排序路由 L51-56；三次分组 matmul L65-77 / L109-115（**`group_list = counts.cumsum(0).tolist()` 累积末偏移、长度=E、递增**）；加权归并 L80-83 `index_add_`；763B 级形状探针 L135-162。
- 验证：融合链 vs 逐专家朴素循环 max|Δ|=0.0009 / rel=6.8e-3，**0.43ms vs 193.7ms = 454×**，763B 级形状 **110 TFLOP/s**。

## ② `StreamingLinear` int8 流式量化 matmul + mmap 零拷贝 offload
- 文件：`stream_demo.py`（`StreamingLinear` L29-53，`quantize_layer_weights` L56-79）；`run_dsv41.py`（`_open_mmap` L65-69，`read_tensor_mm` L72-81，**`_needs_mmap` L84-90**，`load_weights` L93+）。
- 关键行：`stream_demo.py:47-52` 共享设备缓冲切片 + `buf.copy_(self.w_host)` + `torch_npu.npu_weight_quant_batchmatmul`；`run_dsv41.py:76-77` `np.frombuffer(mm,...)` + `torch.from_numpy` 零拷贝视图。
- 验证：小模型流式 rel=2.06e-2（PASS）；8B 代理稳态 HBM 2.43GB / TTFT 1.8s / TPOT 373ms；mmap 读 200 专家张量 maxrss 增量 0MB。

## 配套 4 类算子（缺口完整清单见 `../报告.md` §3.2）
- `dsv41_ops.py:24` `sparse_attn`、`:52` `hc_split_sinkhorn`、`:83,:103` YaRN RoPE、`:126` 滑窗环索引表
- `dsv41_quant.py:24-98` FP8 e4m3 / FP4 e2m1 / E8M0 解码与 int8 g=128 重量化
- `verify_small.py` / `verify_stream_small.py` / `w4a16_test.py` / `test_mmap_read.py` / `test_preflight.py` / `test_engram_unit.py` / `test_engram_hasher.py`
