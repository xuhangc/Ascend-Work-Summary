"""
AscendQuantLinear — ViDiT-Q W8A8 quantization (channel-balanced + Hadamard-rotated)
migrated to Ascend 910B2 (CANN 8.0.RC3, torch_npu 2.4.0).

ViDiT-Q reference (research/viditq/{viditq_quant_layer.py, base_quant_layer.py}):
    channel_mask  S[c] = |W|.max_dim0[c]^alpha / |act|max[c]^(1-alpha)     (channel balancing)
    rotation      H    = randomized Hadamard, orthogonal (H H^T = I)
    weight  W' = Quant((W / S) @ H)                                         (static, offline, per-out-channel int8)
    forward  x' = (x * S) @ H  ->  dynamic per-token int8  ->  y = x' @ W'^T + b
    Exact pre-quant reconstruction: ((x*S)@H) @ ((W/S)@H)^T = x @ W^T  (H orthogonal, S cancels)

Ascend operator mapping (signatures verified by on-device probe, CANN 8.0 / 910B2):
    npu_dynamic_quant(x_bf16, *, smooth_scales=None, group_index=None, dst_type=None)
        -> (int8 [M,K], fp32 per-token scale [M])      # input MUST be bf16 (fp32 -> EZ1001 DT_FLOAT)
    npu_quant_matmul(x1_int8[M,K], x2_int8[K,N], scale[N], *, offset, pertoken_scale[M], bias, output_dtype)
        -> out[M,N] = (x1 @ x2) * scale[N] * pertoken_scale[M]               # K-C W8A8
    Weight layout mirrors lab/model.py Linear (validated B14-B18): per-out-channel symmetric
    int8, scale=amax/127 [out], stored transposed [in, out].
    Hadamard rotation: pure torch.matmul with normalized randomized Hadamard (no CUDA hadU kernel);
    computed in fp32 for stability then cast to bf16 (reference impl uses fp64).

Modes:
    "bf16" : original FP linear (baseline)
    "fake" : software quantize->dequantize simulation of W8A8 (device-independent quant error, FP matmul)
    "real" : true int8 via npu_dynamic_quant + npu_quant_matmul (real Ascend kernels)
"""
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import torch_npu  # noqa: F401
    _HAS_TORCH_NPU = True
except Exception:  # pragma: no cover
    _HAS_TORCH_NPU = False


# --------------------------------------------------------------------------- #
# Randomized Hadamard rotation (pure torch, orthogonal)
# --------------------------------------------------------------------------- #
def _sylverster_hadamard(n: int) -> torch.Tensor:
    """Sylvester Hadamard matrix [n,n] (n a power of 2), float64. Satisfies H H^T = n I."""
    H = torch.tensor([[1.0]], dtype=torch.float64)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1),
                       torch.cat([H, -H], dim=1)], dim=0)
    return H[:n, :n]


def random_hadamard_matrix(n: int, device, dtype=torch.float32, seed: int = 0) -> torch.Tensor:
    """Normalized randomized Hadamard  R = H_n @ diag(signs) / sqrt(n);  R R^T = I (orthogonal).

    Falls back to a QR-orthogonalized Gaussian matrix when n is not a power of two.
    """
    p = 1
    while p < n:
        p <<= 1
    g = torch.Generator().manual_seed(seed)
    if p == n:
        H = _sylverster_hadamard(n)
        signs = torch.randint(0, 2, (n,), generator=g).to(H.dtype) * 2.0 - 1.0  # +/-1
        R = (H @ torch.diag(signs)) / math.sqrt(n)
    else:
        A = torch.randn(n, n, generator=g, dtype=torch.float64)
        Q, _ = torch.linalg.qr(A)
        R = Q
    return R.to(device=device, dtype=dtype)


# --------------------------------------------------------------------------- #
# Software (fake) quantization helpers — device-independent
# --------------------------------------------------------------------------- #
def fake_quant_per_token(x: torch.Tensor, nbits: int = 8) -> torch.Tensor:
    """Symmetric per-row (per-token) int8 quant->dequant. x: [..., K] -> same shape/dtype."""
    qmax = float(2 ** (nbits - 1) - 1)  # 127
    orig = x.shape
    x2 = x.reshape(-1, orig[-1]).float()
    scale = (x2.abs().amax(dim=1, keepdim=True) / qmax).clamp(min=1e-8)
    xq = torch.clamp(torch.round(x2 / scale), -qmax - 1, qmax)
    return (xq * scale).to(x.dtype).view(orig)


def fake_quant_per_out_channel_weight(w: torch.Tensor, nbits: int = 8) -> torch.Tensor:
    """Symmetric per-output-channel int8 quant->dequant. w: [N, K] -> [N, K] (dequantized)."""
    qmax = float(2 ** (nbits - 1) - 1)
    wf = w.float()
    scale = (wf.abs().amax(dim=1, keepdim=True) / qmax).clamp(min=1e-8)  # [N,1]
    wq = torch.clamp(torch.round(wf / scale), -qmax - 1, qmax)
    return (wq * scale).to(w.dtype)


# --------------------------------------------------------------------------- #
# AscendQuantLinear
# --------------------------------------------------------------------------- #
class AscendQuantLinear(nn.Module):
    """ViDiT-Q W8A8 linear for Ascend 910B2. Wraps an fp nn.Linear (kept as `fp_module`).

    Usage:
        qlin = AscendQuantLinear(fp_linear, mode="real", alpha=0.5, use_rotation=True)
        qlin.calibrate(act_sample)   # act_sample: [M, C_in] fp activation tensor (calibration set)
        y = qlin(x)                  # x: [..., C_in]
    """

    def __init__(self, fp_module: nn.Linear, mode: str = "real", alpha: float = 0.5,
                 use_rotation: bool = True, nbits: int = 8, device: str = "npu",
                 rot_seed: int = 0):
        super().__init__()
        assert mode in ("bf16", "fake", "real"), f"bad mode {mode}"
        self.fp_module = fp_module
        self.in_features = fp_module.in_features
        self.out_features = fp_module.out_features
        self.has_bias = fp_module.bias is not None
        self.mode = mode
        self.alpha = alpha
        self.use_rotation = use_rotation
        self.nbits = nbits
        self.device = device
        self.rot_seed = rot_seed
        self.calibrated = False

        if mode != "bf16":   # bf16 baseline carries NO quant buffers (fair memory comparison)
            self.register_buffer("channel_mask", torch.ones(self.in_features))   # [in]
            self.register_buffer("rotation", torch.eye(self.in_features))        # [in,in]
            if mode == "real":
                self.register_buffer("wq", torch.zeros(self.in_features, self.out_features,
                                                       dtype=torch.int8))        # [in,out]
                self.register_buffer("w_scale", torch.ones(self.out_features))   # [out] fp32
                self.register_buffer("w_deq", torch.zeros(0))                    # unused placeholder
            else:
                self.register_buffer("w_deq", torch.zeros(self.out_features, self.in_features,
                                                          dtype=fp_module.weight.dtype))  # [out,in]
                self.register_buffer("wq", torch.zeros(0, dtype=torch.int8))
                self.register_buffer("w_scale", torch.zeros(0))
            if self.has_bias:
                self.register_buffer("bias_buf", fp_module.bias.detach().clone())
            else:
                self.register_buffer("bias_buf", torch.zeros(0))

    # -- calibration (offline PTQ): channel mask + rotation + quantized weight --
    @torch.no_grad()
    def calibrate(self, act_sample: torch.Tensor):
        """act_sample: [M, C_in] fp activation tensor from the calibration set."""
        act = act_sample.detach().to(self.device).float()
        W = self.fp_module.weight.detach().to(self.device).float()      # [out, in]

        # --- channel-balancing mask S [in] ---
        act_mask = act.abs().amax(dim=0).clamp(min=1e-8)                # [in]
        weight_mask = W.abs().amax(dim=0).clamp(min=1e-8)               # [in]
        a = self.alpha
        S = (weight_mask ** a) / (act_mask ** (1.0 - a))                # [in]
        S = torch.clamp(S, min=1e-6)
        self.channel_mask.copy_(S.to(self.channel_mask.dtype))

        # --- rotation H [in, in] ---
        if self.use_rotation:
            H = random_hadamard_matrix(self.in_features, self.device,
                                       torch.float32, self.rot_seed)
            self.rotation.copy_(H)
        else:
            self.rotation.copy_(torch.eye(self.in_features, device=self.device,
                                          dtype=self.rotation.dtype))

        # --- weight: W' = (W / S) @ H, then quantize ---
        Ws = W / self.channel_mask.reshape(1, -1)                       # [out, in]
        Wrot = torch.matmul(Ws, self.rotation).to(W.dtype)              # [out, in] (fp32; avoid fp64 NPU kernels)

        if self.mode == "real":
            qmax = float(2 ** (self.nbits - 1) - 1)                     # 127
            scale = (Wrot.abs().amax(dim=1) / qmax).clamp(min=1e-8)     # [out] fp32
            wq = torch.clamp(torch.round(Wrot / scale.unsqueeze(1)),
                             -qmax - 1, qmax).to(torch.int8)            # [out, in]
            self.wq.copy_(wq.t().contiguous().to(torch.int8))           # [in, out]
            self.w_scale.copy_(scale.to(torch.float32))                 # [out]
        else:  # fake (and bf16 keeps a dequant copy for parity)
            Wdeq = fake_quant_per_out_channel_weight(Wrot, self.nbits)  # [out, in]
            self.w_deq.copy_(Wdeq.to(self.w_deq.dtype))

        self.calibrated = True

    # -- helpers --
    def _apply_scale_rotate(self, x: torch.Tensor) -> torch.Tensor:
        """(x * S) @ H computed in fp32 for stability. x: [..., C_in] -> fp32 [..., C_in]."""
        xf = x.float()
        xf = xf * self.channel_mask                       # broadcast [C_in]
        if self.use_rotation:
            xf = torch.matmul(xf, self.rotation)          # [.,C_in] @ [C_in,C_in]
        return xf

    def offload_fp(self):
        """Move the fp_module weights to CPU (frees HBM) — safe for real/fake inference,
        which use the quantized buffers. Used by the bench for fair memory comparison."""
        if self.mode != "bf16":
            self.fp_module.to("cpu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "bf16":
            return self.fp_module(x)
        assert self.calibrated, "call .calibrate(act_sample) before forward"

        if self.mode == "fake":
            xr = self._apply_scale_rotate(x)                       # fp32
            xr = fake_quant_per_token(xr, self.nbits).to(x.dtype)  # match input dtype (bf16)
            b = self.bias_buf.to(x.dtype) if self.has_bias else None
            return F.linear(xr, self.w_deq.to(x.dtype), b)

        # mode == "real"  (true int8 W8A8 on Ascend)
        assert _HAS_TORCH_NPU, "torch_npu required for real mode"
        orig = x.shape
        xr = self._apply_scale_rotate(x).to(torch.bfloat16)        # [., C_in] bf16
        x2 = xr.reshape(-1, orig[-1])                              # [M, C_in]
        q, s = torch_npu.npu_dynamic_quant(x2)                     # q int8 [M,in], s fp32 [M]
        y = torch_npu.npu_quant_matmul(q, self.wq,
                                       self.w_scale.to(x2.dtype),  # weight scale [out] (lab uses model dtype)
                                       pertoken_scale=s,
                                       output_dtype=torch.bfloat16)  # [M, out]
        if self.has_bias:
            y = y + self.bias_buf.to(torch.bfloat16)
        return y.view(*orig[:-1], self.out_features)
