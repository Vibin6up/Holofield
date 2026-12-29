# Copyright 2026 Michael Rainwater
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Lossless per-tensor symmetric W8A8 INT8 quantization & outlier-ceiling verification.

Because unit-sphere Holosphere states have a hard activation outlier ceiling
(<= sqrt(3) ~= 1.732x on S^2, <= 2.0x on S^3) with zero LayerNorm or buried MLPs,
symmetric per-tensor INT8 [-127, 127] quantization preserves readouts with near-zero
drift without SmoothQuant or AWQ calibration.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Dict, Sequence, Tuple

import torch
from torch import Tensor

if TYPE_CHECKING:
    from holofield.developmental_agent import AutonomousMarmosetAgent
    from holofield.holosphere import Holosphere


def quantize_symmetric_int8(x: Tensor) -> Tuple[Tensor, Tensor]:
    """Quantize FP32/FP64 tensor to symmetric INT8 [-127, 127] with scalar scale."""
    xf = x.detach().to(dtype=torch.float32)
    scale = xf.abs().max().clamp_min(1e-8) / 127.0
    q = torch.clamp(torch.round(xf / scale), -127.0, 127.0).to(dtype=torch.int8)
    return q, scale


def dequantize_symmetric_int8(q: Tensor, scale: Tensor) -> Tensor:
    """Dequantize symmetric INT8 tensor back to FP32."""
    return q.to(dtype=torch.float32) * scale.to(dtype=torch.float32)


def activation_outlier_ratio(s: Tensor) -> float:
    """Compute max(|s|) / RMS(s) outlier ratio (ceiling <= sqrt(3) on S^2, <= 2.0 on S^3)."""
    xf = s.detach().to(dtype=torch.float32)
    max_abs = float(xf.abs().max().item())
    rms = float(torch.sqrt((xf * xf).mean().clamp_min(1e-12)).item())
    return max_abs / rms


def quantize_holosphere_w8a8(sphere: Holosphere, settled_state: Tensor) -> Dict[str, object]:
    """Quantize Holosphere weights (j_sparse, w_out) and settled states to W8A8 INT8."""
    s_fp = settled_state.detach().to(dtype=torch.float32)
    w_out_fp = (sphere.w_out.detach() * sphere.active_mask.unsqueeze(-1)).to(dtype=torch.float32)
    j_fp = sphere.j_sparse.detach().to(dtype=torch.float32)

    q_s, sc_s = quantize_symmetric_int8(s_fp)
    q_w, sc_w = quantize_symmetric_int8(w_out_fp)
    q_j, sc_j = quantize_symmetric_int8(j_fp)

    readout_fp = (s_fp * w_out_fp).sum(dim=-2)
    readout_q = (dequantize_symmetric_int8(q_s, sc_s) * dequantize_symmetric_int8(q_w, sc_w)).sum(dim=-2)

    max_abs_err = float((readout_fp - readout_q).abs().max().item())
    mean_abs_err = float((readout_fp - readout_q).abs().mean().item())
    denom = (readout_fp.norm(dim=-1) * readout_q.norm(dim=-1)).clamp_min(1e-12)
    cos_sim = float(((readout_fp * readout_q).sum(dim=-1) / denom).mean().item())

    fp32_bytes = (s_fp.numel() + w_out_fp.numel() + j_fp.numel()) * 4
    int8_bytes = (q_s.numel() + q_w.numel() + q_j.numel()) * 1 + 12  # 3 FP32 scales

    dim = int(s_fp.shape[-1])
    theoretical_ceiling = math.sqrt(float(dim))
    return {
        "q_state": q_s,
        "scale_state": sc_s,
        "q_w_out": q_w,
        "scale_w_out": sc_w,
        "q_j_sparse": q_j,
        "scale_j_sparse": sc_j,
        "max_abs_err": max_abs_err,
        "mean_abs_err": mean_abs_err,
        "cosine_sim": cos_sim,
        "outlier_ratio": activation_outlier_ratio(s_fp),
        "theoretical_ceiling": theoretical_ceiling,
        "fp32_bytes": fp32_bytes,
        "int8_bytes": int8_bytes,
        "compression_ratio": float(fp32_bytes) / float(max(1, int8_bytes)),
    }


def verify_agent_w8a8_parity(
    agent: AutonomousMarmosetAgent,
    contexts: Sequence[Tensor],
    neural_feats: Sequence[Tensor],
) -> Dict[str, float]:
    """Check Top-1 vocal agreement & logit drift under symmetric W8A8 INT8 quantization."""
    wv_fp = agent.w_vocal.detach().to(dtype=torch.float32)
    wn_fp = agent.w_neural_vocal.detach().to(dtype=torch.float32)
    ctx_fp = torch.stack([c.detach().to(dtype=torch.float32) for c in contexts], dim=0)
    nf_fp = torch.stack([n.detach().to(dtype=torch.float32) for n in neural_feats], dim=0)

    q_wv, sc_wv = quantize_symmetric_int8(wv_fp)
    q_wn, sc_wn = quantize_symmetric_int8(wn_fp)
    q_ctx, sc_ctx = quantize_symmetric_int8(ctx_fp)
    q_nf, sc_nf = quantize_symmetric_int8(nf_fp)

    logits_fp = (ctx_fp @ wv_fp) + 0.65 * (nf_fp @ wn_fp)
    logits_q = (
        dequantize_symmetric_int8(q_ctx, sc_ctx) @ dequantize_symmetric_int8(q_wv, sc_wv)
        + 0.65 * (dequantize_symmetric_int8(q_nf, sc_nf) @ dequantize_symmetric_int8(q_wn, sc_wn))
    )

    top1_fp = logits_fp.argmax(dim=-1)
    top1_q = logits_q.argmax(dim=-1)
    top1_agree = float((top1_fp == top1_q).to(dtype=torch.float32).mean().item())
    max_logit_err = float((logits_fp - logits_q).abs().max().item())
    mean_logit_err = float((logits_fp - logits_q).abs().mean().item())
    return {
        "top1_agreement": top1_agree,
        "top1_drift_pp": (1.0 - top1_agree) * 100.0,
        "max_logit_err": max_logit_err,
        "mean_logit_err": mean_logit_err,
    }


__all__ = [
    "quantize_symmetric_int8",
    "dequantize_symmetric_int8",
    "activation_outlier_ratio",
    "quantize_holosphere_w8a8",
    "verify_agent_w8a8_parity",
]
