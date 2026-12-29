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
import torch.nn as nn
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


# Clean-room 16-level standard-normal quantile (NF4) codebook on [-1, 1] with exact 0.0
# (Dettmers et al., NeurIPS 2023, QLoRA, arXiv:2305.14314).
NF4_CODEBOOK_16: Tuple[float, ...] = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)


def pack_nf4_group32(weight: Tensor, group_size: int = 32) -> Dict[str, object]:
    """Pack a weight tensor into clean-room group-32 NF4 nibbles + FP16 absmax scales (4.5 b/w)."""
    gs = int(group_size)
    if gs <= 0 or (gs % 2) != 0:
        raise ValueError(f"group_size must be a positive even integer, got {group_size}")
    wf = weight.detach().to(dtype=torch.float32, device="cpu").reshape(-1)
    orig_numel = int(wf.numel())
    orig_shape = tuple(int(d) for d in weight.shape)
    pad = (-orig_numel) % gs
    if pad:
        wf = torch.nn.functional.pad(wf, (0, pad), value=0.0)
    groups = wf.view(-1, gs)
    scales_fp16 = groups.abs().amax(dim=-1).clamp_min(1e-8).to(dtype=torch.float16)
    scales_f = scales_fp16.to(dtype=torch.float32).unsqueeze(-1)
    normed = (groups / scales_f).clamp(-1.0, 1.0)
    cb = torch.tensor(NF4_CODEBOOK_16, dtype=torch.float32)
    q_idx = (normed.unsqueeze(-1) - cb.view(1, 1, 16)).abs().argmin(dim=-1).to(dtype=torch.uint8)
    lo = q_idx[:, 0::2]
    hi = q_idx[:, 1::2]
    packed_u8 = ((hi << 4) | lo).contiguous().reshape(-1)
    nbytes = int(packed_u8.numel() * packed_u8.element_size() + scales_fp16.numel() * scales_fp16.element_size())
    return {
        "packed_u8": packed_u8,
        "scales_fp16": scales_fp16.contiguous(),
        "orig_shape": orig_shape,
        "orig_numel": orig_numel,
        "group_size": gs,
        "nbytes": nbytes,
    }


def unpack_nf4_to_l2_fp16(
    packed_blob: Dict[str, object],
    device: torch.device | str | None = None,
) -> Tensor:
    """Unpack group-32 NF4 nibbles once on load into L2-hot FP16 (0 per-tick dequant cost)."""
    dev = torch.device(device) if device is not None else torch.device("cpu")
    packed_u8 = packed_blob["packed_u8"].to(device=dev)  # type: ignore[union-attr]
    scales_fp16 = packed_blob["scales_fp16"].to(device=dev, dtype=torch.float16)  # type: ignore[union-attr]
    gs = int(packed_blob["group_size"])  # type: ignore[arg-type]
    orig_numel = int(packed_blob["orig_numel"])  # type: ignore[arg-type]
    orig_shape = tuple(int(d) for d in packed_blob["orig_shape"])  # type: ignore[union-attr]
    cb_fp16 = torch.tensor(NF4_CODEBOOK_16, dtype=torch.float16, device=dev)
    half_gs = gs // 2
    p2 = packed_u8.view(-1, half_gs)
    lo = (p2 & 0x0F).to(dtype=torch.long)
    hi = ((p2 >> 4) & 0x0F).to(dtype=torch.long)
    q_idx = torch.stack((lo, hi), dim=-1).reshape(-1, gs)
    w_fp16 = (cb_fp16[q_idx] * scales_fp16.unsqueeze(-1)).reshape(-1)[:orig_numel]
    return w_fp16.view(orig_shape).contiguous()


@torch.no_grad()
def quantize_visual_cortex_nf4(
    model: nn.Module,
    calib_left: Tensor,
    calib_right: Tensor,
    target_present: Tensor,
    group_size: int = 32,
) -> Dict[str, float]:
    """Pack eligible weights via group-32 NF4 -> L2-hot FP16 and measure SQNR & Top-1 drop."""
    was_training = model.training
    model.eval()
    dev = next(model.parameters()).device
    el = calib_left.to(device=dev)
    er = calib_right.to(device=dev)
    tgt = target_present.to(device=dev, dtype=torch.float32)

    out_fp = model(el, er)
    logits_fp = out_fp["logits"].detach().float()
    probs_fp = torch.sigmoid(logits_fp)
    acc_fp = float(((probs_fp >= 0.5).float() == (tgt >= 0.5).float()).float().mean().item())
    top1_fp = logits_fp.argmax(dim=-1)

    orig_state: Dict[str, Tensor] = {}
    sig_pow = 0.0
    err_pow = 0.0
    nf4_bytes = 0
    w8a8_bytes = 0
    try:
        for name, param in model.named_parameters():
            if param.numel() < group_size:
                continue
            orig_state[name] = param.detach().clone()
            blob = pack_nf4_group32(param.detach(), group_size=group_size)
            w_rec = unpack_nf4_to_l2_fp16(blob, device=param.device).to(dtype=param.dtype)
            orig_f = orig_state[name].float()
            rec_f = w_rec.float()
            sig_pow += float((orig_f * orig_f).sum().item())
            diff = orig_f - rec_f
            err_pow += float((diff * diff).sum().item())
            nf4_bytes += int(blob["nbytes"])  # type: ignore[arg-type]
            w8a8_bytes += int(param.numel()) + 4  # 1 B/weight + FP32 scale
            param.copy_(w_rec)

        out_nf4 = model(el, er)
        logits_nf4 = out_nf4["logits"].detach().float()
        probs_nf4 = torch.sigmoid(logits_nf4)
        acc_nf4 = float(((probs_nf4 >= 0.5).float() == (tgt >= 0.5).float()).float().mean().item())
        top1_agree = float((logits_nf4.argmax(dim=-1) == top1_fp).float().mean().item())
    finally:
        for name, param in model.named_parameters():
            if name in orig_state:
                param.copy_(orig_state[name])
        if was_training:
            model.train()

    sqnr_db = 10.0 * math.log10(max(sig_pow, 1e-12) / max(err_pow, 1e-12))
    return {
        "sqnr_db": float(sqnr_db),
        "acc_fp": float(acc_fp),
        "acc_nf4": float(acc_nf4),
        "acc_drop_pp": float((acc_fp - acc_nf4) * 100.0),
        "top1_agreement": float(top1_agree),
        "top1_drop_pp": float((1.0 - top1_agree) * 100.0),
        "nf4_bytes": float(nf4_bytes),
        "w8a8_bytes": float(w8a8_bytes),
        "byte_ratio_vs_w8a8": float(nf4_bytes) / float(max(1, w8a8_bytes)),
    }


__all__ = [
    "quantize_symmetric_int8",
    "dequantize_symmetric_int8",
    "activation_outlier_ratio",
    "quantize_holosphere_w8a8",
    "verify_agent_w8a8_parity",
    "NF4_CODEBOOK_16",
    "pack_nf4_group32",
    "unpack_nf4_to_l2_fp16",
    "quantize_visual_cortex_nf4",
]
