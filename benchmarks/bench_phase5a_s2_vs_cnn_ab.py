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
"""Matched-parameter A/B benchmark: BinocularS2VisualCortex vs. BoringBinocularCNN.

Apples-to-apples comparison on identical occluded 24x24 stereo RGB 4-room scenes:
  - Parameter match: BinocularS2VisualCortex (5,877) vs BoringBinocularCNN (5,855).
  - Identical data stream, batch size, optimizer, cosine LR schedule, and loss.
  - Regime A: Matched data / steps (sample efficiency & inductive bias).
  - Regime B: Matched wall-clock time (throughput honesty: cuDNN Conv2d vs BAOAB loops).
  - Stress suite on Regime A models (fixed 512-room unseen OOD test set):
      1. Clean unseen OOD accuracy, F1, door-color accuracy, bearing MAE (tiles)
      2. Activation outlier ratio: max(|x|) / rms(x)
      3. Full end-to-end PTQ W8A8 INT8 (BN folded for CNN; quantized weights + activations)
      4. Zero-retrain perturbations (Gaussian noise & illumination scaling)
      5. Unsupervised OOD detection AUROC (S^2 Glial tension vs CNN feature-norm / margin)
      6. S^2 test-time depth extrapolation (K=2x, k_ticks: 2 -> 4)
"""

from __future__ import annotations

import argparse
import math
import time
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from holofield.spinor_math import glial_unit_ball_project
from holofield.vision import (
    VISION_CLASSES,
    _cayley_s2_rotate,
    _norm_s2,
    _parallel_transport_s2,
    _project_tangent_s2,
    generate_gpu_binocular_batch,
)


class LegacyKadanoffS2Stage(nn.Module):
    """Frozen Round 1 S^2-V1 stage kept verbatim so Round 1 A/B remains reproducible.

    Retains the original hardcoded damp=exp(-(2*0.25+0.5)*dt) and non-overlapping layout.
    """

    def __init__(
        self,
        d_in: int,
        n_channels: int,
        k_ticks: int = 2,
        dt: float = 0.1,
        mu: float = 6.0,
        alpha: float = 2.2,
        wk_kappa: float = 0.25,
        seed: int = 17,
    ) -> None:
        super().__init__()
        self.d_in = int(d_in)
        self.n_channels = int(n_channels)
        self.k_ticks = int(k_ticks)
        self.dt = float(dt)
        self.mu = float(mu)
        self.alpha = float(alpha)
        self.wk_kappa = float(wk_kappa)

        gen = torch.Generator(device="cpu").manual_seed(seed)
        self.proj = nn.Linear(self.d_in, self.n_channels * 3, bias=True)
        with torch.no_grad():
            self.proj.weight.copy_(torch.randn(self.proj.weight.shape, generator=gen) * (0.6 / math.sqrt(self.d_in)))
            self.proj.bias.zero_()
        self.w_ctr = nn.Parameter(torch.full((self.n_channels,), 0.45))
        self.w_ort = nn.Parameter(torch.full((self.n_channels,), 0.14))
        self.bias_s = nn.Parameter(torch.zeros((1, 1, 1, self.n_channels, 3)))

    def forward(self, x: Tensor) -> Tuple[Tensor, float]:
        B, H, W, _ = x.shape
        raw = self.proj(x).view(B, H, W, self.n_channels, 3)
        h_ext = _norm_s2(raw)
        s = h_ext.clone()
        v = torch.zeros_like(s)
        dt = self.dt
        damp = math.exp(-(2.0 * 0.25 + 0.5) * dt)
        last_tens = 0.0
        for _ in range(self.k_ticks):
            s_perm = s.permute(0, 3, 4, 1, 2).reshape(B, self.n_channels * 3, H, W)
            pad = F.pad(s_perm, (1, 1, 1, 1), mode="replicate")
            n_sum = (
                pad[:, :, :-2, 1:-1] + pad[:, :, 2:, 1:-1] + pad[:, :, 1:-1, :-2] + pad[:, :, 1:-1, 2:]
            )
            n_sum = n_sum.reshape(B, self.n_channels, 3, H, W).permute(0, 3, 4, 1, 2)
            e_def = ((s - 0.25 * n_sum) ** 2).sum(dim=-1).mean()
            g_wk = 1.0 + self.wk_kappa * e_def
            h_raw = (
                h_ext
                + self.bias_s
                + self.w_ctr.view(1, 1, 1, -1, 1) * s
                + g_wk * self.w_ort.view(1, 1, 1, -1, 1) * n_sum
            )
            h_eff, tens = glial_unit_ball_project(h_raw)
            last_tens = float(tens.detach().mean().item())
            v1 = _project_tangent_s2(s, v) + (0.5 * dt * self.mu) * torch.cross(s, h_eff, dim=-1)
            s_mid = _cayley_s2_rotate(s, (0.25 * dt) * v1)
            v1_t = _parallel_transport_s2(s, s_mid, v1)
            theta = dt * 0.25 * (s_mid * h_eff).sum(dim=-1, keepdim=True)
            v2 = damp * (torch.cos(theta) * v1_t + torch.sin(theta) * torch.cross(s_mid, v1_t, dim=-1))
            s = _cayley_s2_rotate(s_mid, (0.25 * dt) * v2)
            v2_t = _parallel_transport_s2(s_mid, s, v2)
            v = _project_tangent_s2(s, v2_t + (0.5 * dt * self.mu) * torch.cross(s, h_eff, dim=-1))
        return s, last_tens


class LegacyBinocularS2V1(nn.Module):
    """Frozen Round 1 S^2-V1 (5,877 params, unshared L/R V1, late fusion, 4x4 grid)."""

    def __init__(self, c0: int = 6, c1: int = 8, k_ticks: int = 2, seed: int = 37) -> None:
        super().__init__()
        self.c0 = int(c0)
        self.c1 = int(c1)
        self.l_stage0 = LegacyKadanoffS2Stage(d_in=27, n_channels=c0, k_ticks=k_ticks, seed=seed)
        self.r_stage0 = LegacyKadanoffS2Stage(d_in=27, n_channels=c0, k_ticks=k_ticks, seed=seed + 101)
        self.l_stage1 = LegacyKadanoffS2Stage(d_in=4 * c0 * 3, n_channels=c1, k_ticks=k_ticks, seed=seed + 17)
        self.r_stage1 = LegacyKadanoffS2Stage(d_in=4 * c0 * 3, n_channels=c1, k_ticks=k_ticks, seed=seed + 118)
        self.readout = nn.Linear(c1 * 6, len(VISION_CLASSES), bias=True)
        self.bearing_head = nn.Linear(c1 * 6, len(VISION_CLASSES) * 2, bias=True)
        self.door_color_head = nn.Linear(c1 * 6, 1, bias=True)
        g_lin = torch.linspace(-1.0, 1.0, 4, dtype=torch.float32)
        gy, gx = torch.meshgrid(g_lin, g_lin, indexing="ij")
        self.register_buffer("grid_x", gx.contiguous().view(1, 4, 4, 1))
        self.register_buffer("grid_y", gy.contiguous().view(1, 4, 4, 1))
        with torch.no_grad():
            self.readout.weight.zero_()
            self.readout.bias.fill_(-0.5)
            self.bearing_head.weight.zero_()
            self.bearing_head.bias.zero_()
            self.door_color_head.weight.zero_()
            self.door_color_head.bias.zero_()

    @staticmethod
    def _patch3x3(img: Tensor) -> Tensor:
        B, H, W, C = img.shape
        ph, pw = H // 3, W // 3
        p = img[:, : ph * 3, : pw * 3, :].reshape(B, ph, 3, pw, 3, C)
        return p.permute(0, 1, 3, 2, 4, 5).reshape(B, ph, pw, 27)

    @staticmethod
    def _kadanoff_2x2(s: Tensor) -> Tensor:
        B, H, W, C, _ = s.shape
        bh, bw = H // 2, W // 2
        b = s[:, : bh * 2, : bw * 2, :, :].reshape(B, bh, 2, bw, 2, C, 3)
        return b.permute(0, 1, 3, 2, 4, 5, 6).reshape(B, bh, bw, 4 * C * 3)

    def forward(self, eye_left: Tensor, eye_right: Tensor) -> Dict[str, object]:
        pl = self._patch3x3(eye_left)
        pr = self._patch3x3(eye_right)
        s0_l, tl0 = self.l_stage0(pl)
        s0_r, tr0 = self.r_stage0(pr)
        s1_l, tl1 = self.l_stage1(self._kadanoff_2x2(s0_l))
        s1_r, tr1 = self.r_stage1(self._kadanoff_2x2(s0_r))
        stereo_vec = torch.cross(s1_l, s1_r, dim=-1)
        ventral_feat = (0.5 * (s1_l + s1_r)).mean(dim=(1, 2)).reshape(eye_left.shape[0], -1)
        dorsal_feat = stereo_vec.mean(dim=(1, 2)).reshape(eye_left.shape[0], -1)
        feat = torch.cat([ventral_feat, dorsal_feat], dim=-1)
        logits = self.readout(feat)
        s_mean = (0.5 * (s1_l + s1_r)).reshape(eye_left.shape[0], 4, 4, -1)
        mx = (s_mean * self.grid_x).mean(dim=(1, 2))
        my = (s_mean * self.grid_y).mean(dim=(1, 2))
        dorsal_xy_feat = torch.cat([mx, my], dim=-1)
        bearing_xy = torch.tanh(self.bearing_head(dorsal_xy_feat)).view(eye_left.shape[0], len(VISION_CLASSES), 2)
        door_color_logit = self.door_color_head(feat).squeeze(-1)
        return {
            "s1_l": s1_l,
            "s1_r": s1_r,
            "feat": feat,
            "dorsal_xy_feat": dorsal_xy_feat,
            "logits": logits,
            "bearing_xy": bearing_xy,
            "door_color_logit": door_color_logit,
            "glial_l": 0.5 * (tl0 + tl1),
            "glial_r": 0.5 * (tr0 + tr1),
        }


def q_sym_int8_per_channel(w: Tensor) -> Tensor:
    """Fake-quantized symmetric per-output-channel INT8 ([-127, 127], dim=0)."""
    wf = w.to(dtype=torch.float32)
    reduce_dims = tuple(range(1, wf.dim()))
    max_abs = wf.abs().amax(dim=reduce_dims, keepdim=True).clamp_min(1e-12)
    scale = max_abs / 127.0
    return torch.clamp(torch.round(wf / scale), -127.0, 127.0) * scale


def q_sym_int8_static(x: Tensor, max_abs_scale: float) -> Tensor:
    """Fake-quantized symmetric INT8 using a pre-calibrated static activation range."""
    xf = x.to(dtype=torch.float32)
    if max_abs_scale < 1e-12:
        return torch.zeros_like(xf)
    scale = float(max_abs_scale) / 127.0
    return torch.clamp(torch.round(xf / scale), -127.0, 127.0) * scale


def q_sym_int8(x: Tensor) -> Tensor:
    """Fake-quantized symmetric per-tensor INT8 ([-127, 127], no QAT/SmoothQuant)."""
    xf = x.to(dtype=torch.float32)
    max_abs = float(xf.abs().max().item())
    if max_abs < 1e-12:
        return torch.zeros_like(xf)
    scale = max_abs / 127.0
    q = torch.clamp(torch.round(xf / scale), -127.0, 127.0)
    return q * scale


def auroc_mann_whitney(scores_neg: Tensor, scores_pos: Tensor) -> float:
    """Exact rank-based AUROC (ties get average rank; no sklearn dependency)."""
    neg = scores_neg.detach().to(dtype=torch.float64).reshape(-1).cpu()
    pos = scores_pos.detach().to(dtype=torch.float64).reshape(-1).cpu()
    n0 = int(neg.numel())
    n1 = int(pos.numel())
    if n0 == 0 or n1 == 0:
        return 0.5
    combined = torch.cat([neg, pos], dim=0)
    order = torch.argsort(combined)
    sorted_vals = combined[order]
    ranks = torch.empty_like(sorted_vals)
    i = 0
    total = n0 + n1
    while i < total:
        j = i
        while j + 1 < total and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[i : j + 1] = avg_rank
        i = j + 1
    inv_ranks = torch.empty_like(ranks)
    inv_ranks[order] = ranks
    rank_sum_pos = float(inv_ranks[n0:].sum().item())
    return (rank_sum_pos - 0.5 * n1 * (n1 + 1)) / float(n0 * n1)


def fold_bn_into_conv(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> Tuple[Tensor, Tensor]:
    """Fold eval-mode BatchNorm2d strictly into Conv2d weight & bias."""
    w = conv.weight.detach().to(dtype=torch.float32)
    b = (
        conv.bias.detach().to(dtype=torch.float32)
        if conv.bias is not None
        else torch.zeros(w.shape[0], device=w.device, dtype=torch.float32)
    )
    gamma = bn.weight.detach().to(dtype=torch.float32)
    beta = bn.bias.detach().to(dtype=torch.float32)
    mean = bn.running_mean.detach().to(dtype=torch.float32)
    var = bn.running_var.detach().to(dtype=torch.float32)
    inv_std = torch.rsqrt(var + bn.eps)
    scale = gamma * inv_std
    w_f = w * scale.view(-1, 1, 1, 1)
    b_f = (b - mean) * scale + beta
    return w_f, b_f


class BoringBinocularCNN(nn.Module):
    """Idiomatic standard Conv2d + BatchNorm2d + ReLU stereo baseline (~5,855 params)."""

    def __init__(self, seed: int = 202651) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.conv1 = nn.Conv2d(6, 14, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(14)
        self.conv2 = nn.Conv2d(14, 17, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(17)
        self.conv3 = nn.Conv2d(17, 14, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(14)

        self.readout = nn.Linear(28, len(VISION_CLASSES), bias=True)
        self.bearing_head = nn.Linear(28, len(VISION_CLASSES) * 2, bias=True)
        self.door_color_head = nn.Linear(28, 1, bias=True)

        g_lin = torch.linspace(-1.0, 1.0, 6, dtype=torch.float32)
        gy, gx = torch.meshgrid(g_lin, g_lin, indexing="ij")
        self.register_buffer("grid_x", gx.contiguous().view(1, 1, 6, 6))
        self.register_buffer("grid_y", gy.contiguous().view(1, 1, 6, 6))

    def forward(self, eye_left: Tensor, eye_right: Tensor) -> Dict[str, object]:
        x = torch.cat([eye_left, eye_right], dim=-1).permute(0, 3, 1, 2).contiguous()
        h1 = F.relu(self.bn1(self.conv1(x)))
        h2 = F.relu(self.bn2(self.conv2(h1)))
        h3 = F.relu(self.bn3(self.conv3(h2)))

        avg_p = h3.mean(dim=(2, 3))
        max_p = h3.amax(dim=(2, 3))
        feat = torch.cat([avg_p, max_p], dim=-1)

        mx = (h3 * self.grid_x).mean(dim=(2, 3))
        my = (h3 * self.grid_y).mean(dim=(2, 3))
        dorsal_xy_feat = torch.cat([mx, my], dim=-1)

        logits = self.readout(feat)
        bearing_xy = torch.tanh(self.bearing_head(dorsal_xy_feat)).view(eye_left.shape[0], len(VISION_CLASSES), 2)
        door_color_logit = self.door_color_head(feat).squeeze(-1)
        return {
            "logits": logits,
            "bearing_xy": bearing_xy,
            "door_color_logit": door_color_logit,
            "feat": feat,
            "dorsal_xy_feat": dorsal_xy_feat,
            "hiddens": [h1, h2, h3],
        }

    def forward_folded_ptq(self, eye_left: Tensor, eye_right: Tensor, quantize: bool = True) -> Dict[str, Tensor]:
        """Forward using BN-folded weights; optionally full W8A8 fake quantization."""
        w1, b1 = fold_bn_into_conv(self.conv1, self.bn1)
        w2, b2 = fold_bn_into_conv(self.conv2, self.bn2)
        w3, b3 = fold_bn_into_conv(self.conv3, self.bn3)
        rw, rb = self.readout.weight.detach(), self.readout.bias.detach()
        bw, bb = self.bearing_head.weight.detach(), self.bearing_head.bias.detach()
        dw, db = self.door_color_head.weight.detach(), self.door_color_head.bias.detach()

        qf = q_sym_int8 if quantize else (lambda t: t)
        x = torch.cat([eye_left, eye_right], dim=-1).permute(0, 3, 1, 2).contiguous()
        x = qf(x)
        h1 = qf(F.relu(F.conv2d(x, qf(w1), qf(b1), stride=2, padding=1)))
        h2 = qf(F.relu(F.conv2d(h1, qf(w2), qf(b2), stride=2, padding=1)))
        h3 = qf(F.relu(F.conv2d(h2, qf(w3), qf(b3), stride=1, padding=1)))

        feat = qf(torch.cat([h3.mean(dim=(2, 3)), h3.amax(dim=(2, 3))], dim=-1))
        dorsal_xy = qf(torch.cat([(h3 * self.grid_x).mean(dim=(2, 3)), (h3 * self.grid_y).mean(dim=(2, 3))], dim=-1))
        logits = F.linear(feat, qf(rw), qf(rb))
        bearing_xy = torch.tanh(F.linear(dorsal_xy, qf(bw), qf(bb))).view(eye_left.shape[0], len(VISION_CLASSES), 2)
        door_color_logit = F.linear(feat, qf(dw), qf(db)).squeeze(-1)
        return {"logits": logits, "bearing_xy": bearing_xy, "door_color_logit": door_color_logit}

    def calibrate_act_scales(self, eye_left: Tensor, eye_right: Tensor) -> Dict[str, float]:
        """Measure static activation ranges on a disjoint calibration batch (BN-folded)."""
        with torch.no_grad():
            w1, b1 = fold_bn_into_conv(self.conv1, self.bn1)
            w2, b2 = fold_bn_into_conv(self.conv2, self.bn2)
            w3, b3 = fold_bn_into_conv(self.conv3, self.bn3)
            x = torch.cat([eye_left, eye_right], dim=-1).permute(0, 3, 1, 2).contiguous()
            h1 = F.relu(F.conv2d(x, w1, b1, stride=2, padding=1))
            h2 = F.relu(F.conv2d(h1, w2, b2, stride=2, padding=1))
            h3 = F.relu(F.conv2d(h2, w3, b3, stride=1, padding=1))
            feat = torch.cat([h3.mean(dim=(2, 3)), h3.amax(dim=(2, 3))], dim=-1)
            dorsal_xy = torch.cat([(h3 * self.grid_x).mean(dim=(2, 3)), (h3 * self.grid_y).mean(dim=(2, 3))], dim=-1)
            return {
                "x": float(x.abs().max().item()),
                "h1": float(h1.abs().max().item()),
                "h2": float(h2.abs().max().item()),
                "h3": float(h3.abs().max().item()),
                "feat": float(feat.abs().max().item()),
                "dorsal_xy": float(dorsal_xy.abs().max().item()),
            }

    def forward_folded_ptq_per_channel(
        self,
        eye_left: Tensor,
        eye_right: Tensor,
        act_scales: Dict[str, float],
    ) -> Dict[str, Tensor]:
        """Fair standard TFLite/TensorRT PTQ: per-channel INT8 weights, FP32/INT32 biases, static scales."""
        w1, b1 = fold_bn_into_conv(self.conv1, self.bn1)
        w2, b2 = fold_bn_into_conv(self.conv2, self.bn2)
        w3, b3 = fold_bn_into_conv(self.conv3, self.bn3)
        rw, rb = self.readout.weight.detach(), self.readout.bias.detach()
        bw, bb = self.bearing_head.weight.detach(), self.bearing_head.bias.detach()
        dw, db = self.door_color_head.weight.detach(), self.door_color_head.bias.detach()

        x = q_sym_int8_static(
            torch.cat([eye_left, eye_right], dim=-1).permute(0, 3, 1, 2).contiguous(),
            act_scales["x"],
        )
        h1 = q_sym_int8_static(F.relu(F.conv2d(x, q_sym_int8_per_channel(w1), b1, stride=2, padding=1)), act_scales["h1"])
        h2 = q_sym_int8_static(F.relu(F.conv2d(h1, q_sym_int8_per_channel(w2), b2, stride=2, padding=1)), act_scales["h2"])
        h3 = q_sym_int8_static(F.relu(F.conv2d(h2, q_sym_int8_per_channel(w3), b3, stride=1, padding=1)), act_scales["h3"])
        feat = q_sym_int8_static(torch.cat([h3.mean(dim=(2, 3)), h3.amax(dim=(2, 3))], dim=-1), act_scales["feat"])
        dorsal_xy = q_sym_int8_static(
            torch.cat([(h3 * self.grid_x).mean(dim=(2, 3)), (h3 * self.grid_y).mean(dim=(2, 3))], dim=-1),
            act_scales["dorsal_xy"],
        )
        logits = F.linear(feat, q_sym_int8_per_channel(rw), rb)
        bearing_xy = torch.tanh(F.linear(dorsal_xy, q_sym_int8_per_channel(bw), bb)).view(eye_left.shape[0], len(VISION_CLASSES), 2)
        door_color_logit = F.linear(feat, q_sym_int8_per_channel(dw), db).squeeze(-1)
        return {"logits": logits, "bearing_xy": bearing_xy, "door_color_logit": door_color_logit}


def _s2_stage_forward_ext(
    stage: LegacyKadanoffS2Stage,
    x: Tensor,
    *,
    quantize: bool = False,
    k_override: int | None = None,
) -> Tuple[Tensor, Tensor]:
    """Run LegacyKadanoffS2Stage with optional full W8A8 PTQ and per-sample glial tension."""
    qf = q_sym_int8 if quantize else (lambda t: t)
    B, H, W, _ = x.shape
    pw = qf(stage.proj.weight.detach())
    pb = qf(stage.proj.bias.detach())
    w_ctr = qf(stage.w_ctr.detach())
    w_ort = qf(stage.w_ort.detach())
    bias_s = qf(stage.bias_s.detach())

    raw = F.linear(qf(x), pw, pb).view(B, H, W, stage.n_channels, 3)
    h_ext = qf(_norm_s2(raw))
    s = h_ext.clone()
    v = torch.zeros_like(s)
    dt = stage.dt
    damp = math.exp(-(2.0 * 0.25 + 0.5) * dt)
    k_ticks = stage.k_ticks if k_override is None else int(k_override)
    tens_ps = torch.zeros((B,), device=x.device, dtype=torch.float32)

    for _ in range(k_ticks):
        s_perm = s.permute(0, 3, 4, 1, 2).reshape(B, stage.n_channels * 3, H, W)
        pad = F.pad(s_perm, (1, 1, 1, 1), mode="replicate")
        n_sum = (
            pad[:, :, :-2, 1:-1]
            + pad[:, :, 2:, 1:-1]
            + pad[:, :, 1:-1, :-2]
            + pad[:, :, 1:-1, 2:]
        )
        n_sum = n_sum.reshape(B, stage.n_channels, 3, H, W).permute(0, 3, 4, 1, 2)
        e_def = ((s - 0.25 * n_sum) ** 2).sum(dim=-1).mean()
        g_wk = 1.0 + stage.wk_kappa * e_def
        h_raw = h_ext + bias_s + w_ctr.view(1, 1, 1, -1, 1) * s + g_wk * w_ort.view(1, 1, 1, -1, 1) * n_sum
        h_eff, tens = glial_unit_ball_project(h_raw)
        tens_ps = tens.mean(dim=(1, 2))

        v1 = _project_tangent_s2(s, v) + (0.5 * dt * stage.mu) * torch.cross(s, h_eff, dim=-1)
        s_mid = _cayley_s2_rotate(s, (0.25 * dt) * v1)
        v1_t = _parallel_transport_s2(s, s_mid, v1)
        theta = dt * 0.25 * (s_mid * h_eff).sum(dim=-1, keepdim=True)
        v2 = damp * (torch.cos(theta) * v1_t + torch.sin(theta) * torch.cross(s_mid, v1_t, dim=-1))
        s = _cayley_s2_rotate(s_mid, (0.25 * dt) * v2)
        v2_t = _parallel_transport_s2(s_mid, s, v2)
        v = _project_tangent_s2(s, v2_t + (0.5 * dt * stage.mu) * torch.cross(s, h_eff, dim=-1))
        if quantize:
            s = qf(s)

    return s, tens_ps


def s2_forward_ext(
    cortex: LegacyBinocularS2V1,
    eye_left: Tensor,
    eye_right: Tensor,
    *,
    quantize: bool = False,
    k_override: int | None = None,
) -> Dict[str, object]:
    """Run LegacyBinocularS2V1 with optional full W8A8 PTQ, K override, and per-sample glial tension."""
    qf = q_sym_int8 if quantize else (lambda t: t)
    pl = cortex._patch3x3(eye_left)
    pr = cortex._patch3x3(eye_right)
    s0_l, tl0 = _s2_stage_forward_ext(cortex.l_stage0, pl, quantize=quantize, k_override=k_override)
    s0_r, tr0 = _s2_stage_forward_ext(cortex.r_stage0, pr, quantize=quantize, k_override=k_override)
    s1_l, tl1 = _s2_stage_forward_ext(
        cortex.l_stage1, cortex._kadanoff_2x2(s0_l), quantize=quantize, k_override=k_override
    )
    s1_r, tr1 = _s2_stage_forward_ext(
        cortex.r_stage1, cortex._kadanoff_2x2(s0_r), quantize=quantize, k_override=k_override
    )
    stereo_vec = torch.cross(s1_l, s1_r, dim=-1)
    ventral_feat = (0.5 * (s1_l + s1_r)).mean(dim=(1, 2)).reshape(eye_left.shape[0], -1)
    dorsal_feat = stereo_vec.mean(dim=(1, 2)).reshape(eye_left.shape[0], -1)
    feat = qf(torch.cat([ventral_feat, dorsal_feat], dim=-1))

    s_mean = (0.5 * (s1_l + s1_r)).reshape(eye_left.shape[0], 4, 4, -1)
    mx = (s_mean * cortex.grid_x).mean(dim=(1, 2))
    my = (s_mean * cortex.grid_y).mean(dim=(1, 2))
    dorsal_xy_feat = qf(torch.cat([mx, my], dim=-1))

    logits = F.linear(feat, qf(cortex.readout.weight.detach()), qf(cortex.readout.bias.detach()))
    bearing_xy = torch.tanh(
        F.linear(dorsal_xy_feat, qf(cortex.bearing_head.weight.detach()), qf(cortex.bearing_head.bias.detach()))
    ).view(eye_left.shape[0], len(VISION_CLASSES), 2)
    door_color_logit = F.linear(
        feat, qf(cortex.door_color_head.weight.detach()), qf(cortex.door_color_head.bias.detach())
    ).squeeze(-1)
    glial_ps = 0.25 * (tl0 + tr0 + tl1 + tr1)
    return {
        "logits": logits,
        "bearing_xy": bearing_xy,
        "door_color_logit": door_color_logit,
        "hiddens": [s0_l, s0_r, s1_l, s1_r],
        "glial_ps": glial_ps,
    }


def compute_metrics(
    logits: Tensor,
    bxy: Tensor,
    dc_logit: Tensor,
    gt_p: Tensor,
    gt_off: Tensor,
    gt_db: Tensor,
    gt_dm: Tensor,
) -> Dict[str, float]:
    preds = (torch.sigmoid(logits) >= 0.5).float()
    det_acc = float((preds == gt_p).float().mean().item()) * 100.0
    tp = float(((preds == 1) & (gt_p == 1)).sum().item())
    fp = float(((preds == 1) & (gt_p == 0)).sum().item())
    fn = float(((preds == 0) & (gt_p == 1)).sum().item())
    f1 = (2.0 * tp) / max(1.0, 2.0 * tp + fp + fn) * 100.0
    mask_o = gt_p.unsqueeze(-1)
    mae_norm = float(((bxy - gt_off).abs() * mask_o).sum().item() / mask_o.sum().clamp_min(1.0).item())
    mae_tiles = mae_norm * 4.8
    dm = gt_dm > 0.5
    dc_acc = (
        float(((torch.sigmoid(dc_logit[dm]) >= 0.5).float() == gt_db[dm]).float().mean().item()) * 100.0
        if bool(dm.any().item())
        else 0.0
    )
    return {"det_acc": det_acc, "f1": f1, "mae_tiles": mae_tiles, "door_color_acc": dc_acc}


def outlier_ratio(tensors: List[Tensor]) -> float:
    worst = 0.0
    for t in tensors:
        tf = t.detach().to(dtype=torch.float32)
        rms = float(torch.sqrt((tf * tf).mean()).item())
        if rms > 1e-12:
            ratio = float(tf.abs().max().item()) / rms
            if ratio > worst:
                worst = ratio
    return worst


def compute_loss(out: Dict[str, object], gt_p: Tensor, gt_off: Tensor, gt_db: Tensor, gt_dm: Tensor) -> Tensor:
    logits = out["logits"]  # type: ignore[assignment]
    bxy = out["bearing_xy"]  # type: ignore[assignment]
    dc_logit = out["door_color_logit"]  # type: ignore[assignment]
    loss_det = F.binary_cross_entropy_with_logits(logits, gt_p)
    mask_o = gt_p.unsqueeze(-1)
    loss_bear = (F.smooth_l1_loss(bxy, gt_off, reduction="none") * mask_o).sum() / mask_o.sum().clamp_min(1.0)
    dm = gt_dm > 0.5
    loss_dc = F.binary_cross_entropy_with_logits(dc_logit[dm], gt_db[dm]) if bool(dm.any().item()) else logits.sum() * 0.0
    return loss_det + 1.2 * loss_bear + 0.5 * loss_dc


def train_model(
    model: nn.Module,
    dev: torch.device,
    *,
    batch_size: int,
    lr: float,
    seed: int,
    max_steps: int | None = None,
    max_seconds: float | None = None,
    label: str = "",
) -> Tuple[int, float, float]:
    """Train model on deterministic batch stream; return (steps, elapsed_s, pairs_per_s)."""
    assert (max_steps is not None) ^ (max_seconds is not None)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    min_lr = 0.05 * lr
    gen = torch.Generator(device=dev).manual_seed(seed + 11)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    step = 0
    last_loss = 0.0
    while True:
        elapsed = time.perf_counter() - t0
        if max_steps is not None and step >= max_steps:
            break
        if max_seconds is not None and elapsed >= max_seconds and step > 0:
            break
        step += 1
        prog = (step - 1) / float(max(1, max_steps)) if max_steps is not None else min(1.0, elapsed / max(1e-6, max_seconds or 1.0))
        lr_now = min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        model.train()
        el, er, gt_p, gt_off, gt_db, gt_dm = generate_gpu_binocular_batch(batch_size, dev, gen)
        out = model(el, er)
        loss = compute_loss(out, gt_p, gt_off, gt_db, gt_dm)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss in {label} at step {step}: {loss}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        last_loss = float(loss.item())
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    dt = time.perf_counter() - t0
    pps = (step * batch_size) / max(dt, 1e-6)
    print(f"  [{label}] steps={step:,d} pairs={step*batch_size:,d} time={dt:.2f}s ({pps:,.0f} pairs/s) final_loss={last_loss:.4f}", flush=True)
    return step, dt, pps


def main() -> None:
    parser = argparse.ArgumentParser(description="Matched-parameter S^2 vs Boring CNN A/B Benchmark")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--wall-seconds", type=float, default=45.0)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=4.0e-3)
    parser.add_argument("--seed", type=int, default=202651)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    steps = 150 if args.quick else int(args.steps)
    wall_s = 3.0 if args.quick else float(args.wall_seconds)
    B = 64 if args.quick else int(args.batch_size)
    eval_B = 128 if args.quick else 512
    eval_seed = int(args.seed) + 99991
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    s2_check = LegacyBinocularS2V1(c0=6, c1=8, k_ticks=2, seed=args.seed)
    cnn_check = BoringBinocularCNN(seed=args.seed)
    p_s2 = sum(p.numel() for p in s2_check.parameters())
    p_cnn = sum(p.numel() for p in cnn_check.parameters())
    assert abs(p_s2 - p_cnn) <= 50, f"Parameter mismatch too large: S2={p_s2} vs CNN={p_cnn}"

    print("=== Phase 5A Matched-Parameter A/B: Binocular S^2-V1 (Round 1) vs Boring Conv+BN+ReLU CNN ===")
    print(f"Device: {dev} | Params: S^2={p_s2:,d} vs CNN={p_cnn:,d} (delta={p_s2-p_cnn:+d}) | Batch: {B} | LR: {args.lr:.2e}-> {0.05*args.lr:.2e}")
    print(f"Regime A: {steps:,d} identical steps ({steps*B:,d} pairs) | Regime B: {wall_s:.1f}s wall-clock each")

    # Regime A: Matched data / steps
    print("\n--- Training Regime A (Matched Data / Steps) ---")
    torch.manual_seed(args.seed)
    s2_a = LegacyBinocularS2V1(c0=6, c1=8, k_ticks=2, seed=args.seed).to(dev)
    s2_a_steps, s2_a_t, s2_a_pps = train_model(s2_a, dev, batch_size=B, lr=args.lr, seed=args.seed, max_steps=steps, label="S2-Data")

    torch.manual_seed(args.seed)
    cnn_a = BoringBinocularCNN(seed=args.seed).to(dev)
    cnn_a_steps, cnn_a_t, cnn_a_pps = train_model(cnn_a, dev, batch_size=B, lr=args.lr, seed=args.seed, max_steps=steps, label="CNN-Data")

    # Regime B: Matched wall-clock
    print("\n--- Training Regime B (Matched Wall-Clock) ---")
    torch.manual_seed(args.seed)
    s2_b = LegacyBinocularS2V1(c0=6, c1=8, k_ticks=2, seed=args.seed).to(dev)
    s2_b_steps, s2_b_t, s2_b_pps = train_model(s2_b, dev, batch_size=B, lr=args.lr, seed=args.seed, max_seconds=wall_s, label="S2-Wall")

    torch.manual_seed(args.seed)
    cnn_b = BoringBinocularCNN(seed=args.seed).to(dev)
    cnn_b_steps, cnn_b_t, cnn_b_pps = train_model(cnn_b, dev, batch_size=B, lr=args.lr, seed=args.seed, max_seconds=wall_s, label="CNN-Wall")

    # Fixed unseen OOD eval batch
    eval_gen = torch.Generator(device=dev).manual_seed(eval_seed)
    el, er, gt_p, gt_off, gt_db, gt_dm = generate_gpu_binocular_batch(eval_B, dev, eval_gen)

    # Corrupted OOD batch for unsupervised OOD AUROC (channel-swapped + sigma=0.35 noise)
    ood_gen = torch.Generator(device=dev).manual_seed(eval_seed + 777)
    el_ood_base, er_ood_base, *_ = generate_gpu_binocular_batch(eval_B, dev, ood_gen)
    el_ood = (el_ood_base[..., [2, 0, 1]] + 0.35 * torch.randn(el_ood_base.shape, generator=ood_gen, device=dev)).clamp(0.0, 1.0)
    er_ood = (er_ood_base[..., [2, 0, 1]] + 0.35 * torch.randn(er_ood_base.shape, generator=ood_gen, device=dev)).clamp(0.0, 1.0)

    s2_a.eval()
    cnn_a.eval()
    s2_b.eval()
    cnn_b.eval()

    with torch.no_grad():
        # Regime A clean eval
        out_s2_a = s2_a(el, er)
        out_cnn_a = cnn_a(el, er)
        m_s2_a = compute_metrics(out_s2_a["logits"], out_s2_a["bearing_xy"], out_s2_a["door_color_logit"], gt_p, gt_off, gt_db, gt_dm)  # type: ignore[arg-type]
        m_cnn_a = compute_metrics(out_cnn_a["logits"], out_cnn_a["bearing_xy"], out_cnn_a["door_color_logit"], gt_p, gt_off, gt_db, gt_dm)  # type: ignore[arg-type]

        # Regime B clean eval
        out_s2_b = s2_b(el, er)
        out_cnn_b = cnn_b(el, er)
        m_s2_b = compute_metrics(out_s2_b["logits"], out_s2_b["bearing_xy"], out_s2_b["door_color_logit"], gt_p, gt_off, gt_db, gt_dm)  # type: ignore[arg-type]
        m_cnn_b = compute_metrics(out_cnn_b["logits"], out_cnn_b["bearing_xy"], out_cnn_b["door_color_logit"], gt_p, gt_off, gt_db, gt_dm)  # type: ignore[arg-type]

        # Outlier ratios
        s2_ext_clean = s2_forward_ext(s2_a, el, er, quantize=False)
        or_s2 = outlier_ratio(s2_ext_clean["hiddens"])  # type: ignore[arg-type]
        or_cnn = outlier_ratio(out_cnn_a["hiddens"])  # type: ignore[arg-type]

        # Verify BN-folding parity for CNN
        cnn_fold_fp = cnn_a.forward_folded_ptq(el, er, quantize=False)
        bn_fold_err = float((cnn_fold_fp["logits"] - out_cnn_a["logits"]).abs().max().item())  # type: ignore[operator]
        if not math.isfinite(bn_fold_err) or bn_fold_err > 1e-3:
            raise RuntimeError(f"BN fold parity failed: max_err={bn_fold_err}")

        # Full end-to-end PTQ W8A8 INT8 (weights + intermediate activations)
        s2_q = s2_forward_ext(s2_a, el, er, quantize=True)
        cnn_q = cnn_a.forward_folded_ptq(el, er, quantize=True)
        m_s2_q = compute_metrics(s2_q["logits"], s2_q["bearing_xy"], s2_q["door_color_logit"], gt_p, gt_off, gt_db, gt_dm)  # type: ignore[arg-type]
        m_cnn_q = compute_metrics(cnn_q["logits"], cnn_q["bearing_xy"], cnn_q["door_color_logit"], gt_p, gt_off, gt_db, gt_dm)

        def _cos(a: Tensor, b: Tensor) -> float:
            return float(((a * b).sum(dim=-1) / (a.norm(dim=-1) * b.norm(dim=-1)).clamp_min(1e-12)).mean().item())

        cos_s2_q = _cos(s2_ext_clean["logits"], s2_q["logits"])  # type: ignore[arg-type]
        cos_cnn_q = _cos(cnn_fold_fp["logits"], cnn_q["logits"])

        # Zero-retrain perturbations
        noise_gen = torch.Generator(device=dev).manual_seed(eval_seed + 1234)
        n1 = torch.randn(el.shape, generator=noise_gen, device=dev)
        n2 = torch.randn(er.shape, generator=noise_gen, device=dev)
        perts = {
            "noise_0.15": ((el + 0.15 * n1).clamp(0.0, 1.0), (er + 0.15 * n2).clamp(0.0, 1.0)),
            "noise_0.30": ((el + 0.30 * n1).clamp(0.0, 1.0), (er + 0.30 * n2).clamp(0.0, 1.0)),
            "dim_0.5x": ((el * 0.5).clamp(0.0, 1.0), (er * 0.5).clamp(0.0, 1.0)),
            "bright_1.6x": ((el * 1.6).clamp(0.0, 1.0), (er * 1.6).clamp(0.0, 1.0)),
        }
        pert_s2: Dict[str, Dict[str, float]] = {}
        pert_cnn: Dict[str, Dict[str, float]] = {}
        for pname, (pel, per) in perts.items():
            ps2 = s2_a(pel, per)
            pcnn = cnn_a(pel, per)
            pert_s2[pname] = compute_metrics(ps2["logits"], ps2["bearing_xy"], ps2["door_color_logit"], gt_p, gt_off, gt_db, gt_dm)  # type: ignore[arg-type]
            pert_cnn[pname] = compute_metrics(pcnn["logits"], pcnn["bearing_xy"], pcnn["door_color_logit"], gt_p, gt_off, gt_db, gt_dm)  # type: ignore[arg-type]

        # Unsupervised OOD detection AUROC
        s2_ext_ood = s2_forward_ext(s2_a, el_ood, er_ood, quantize=False)
        gt_clean = s2_ext_clean["glial_ps"]  # type: ignore[assignment]
        gt_ood = s2_ext_ood["glial_ps"]  # type: ignore[assignment]
        mu_glial = float(gt_clean.mean().item())
        auroc_s2_glial = auroc_mann_whitney((gt_clean - mu_glial).abs(), (gt_ood - mu_glial).abs())

        cnn_clean_ood_out = cnn_a(el_ood, er_ood)
        fn_clean = out_cnn_a["feat"].norm(dim=-1)  # type: ignore[union-attr]
        fn_ood = cnn_clean_ood_out["feat"].norm(dim=-1)  # type: ignore[union-attr]
        mu_fn = float(fn_clean.mean().item())
        auroc_cnn_fnorm = auroc_mann_whitney((fn_clean - mu_fn).abs(), (fn_ood - mu_fn).abs())
        mg_clean = -out_cnn_a["logits"].abs().mean(dim=-1)  # type: ignore[union-attr]
        mg_ood = -cnn_clean_ood_out["logits"].abs().mean(dim=-1)  # type: ignore[union-attr]
        auroc_cnn_margin = auroc_mann_whitney(mg_clean, mg_ood)

        # Test-time depth extrapolation K=2x (k_ticks: 2 -> 4) for S^2
        s2_k4 = s2_forward_ext(s2_a, el, er, quantize=False, k_override=4)
        m_s2_k4 = compute_metrics(s2_k4["logits"], s2_k4["bearing_xy"], s2_k4["door_color_logit"], gt_p, gt_off, gt_db, gt_dm)  # type: ignore[arg-type]

    # Print formatted side-by-side summary
    print("\n" + "=" * 86)
    print(f"RESULTS SUMMARY ({eval_B} fixed unseen OOD rooms, seed={eval_seed})")
    print("=" * 86)
    print(f"{'Metric':<34} {'S^2 (5,877p)':>22} {'Boring CNN (5,855p)':>24}")
    print("-" * 86)
    print(f"{'[A] Matched-Data Det Acc':<34} {m_s2_a['det_acc']:>21.2f}% {m_cnn_a['det_acc']:>23.2f}%")
    print(f"{'[A] Matched-Data F1':<34} {m_s2_a['f1']:>21.2f}% {m_cnn_a['f1']:>23.2f}%")
    print(f"{'[A] Matched-Data Door Color Acc':<34} {m_s2_a['door_color_acc']:>21.2f}% {m_cnn_a['door_color_acc']:>23.2f}%")
    print(f"{'[A] Matched-Data Bearing MAE (t)':<34} {m_s2_a['mae_tiles']:>22.3f} {m_cnn_a['mae_tiles']:>24.3f}")
    print(f"{'[A] Matched-Data Train Time':<34} {s2_a_t:>21.2f}s {cnn_a_t:>23.2f}s")
    print(f"{'[A] Throughput (pairs/s)':<34} {s2_a_pps:>22,.0f} {cnn_a_pps:>24,.0f}")
    print("-" * 86)
    print(f"{'[B] Wall-Clock Steps Completed':<34} {s2_b_steps:>22,d} {cnn_b_steps:>24,d}")
    print(f"{'[B] Wall-Clock Det Acc':<34} {m_s2_b['det_acc']:>21.2f}% {m_cnn_b['det_acc']:>23.2f}%")
    print(f"{'[B] Wall-Clock F1':<34} {m_s2_b['f1']:>21.2f}% {m_cnn_b['f1']:>23.2f}%")
    print(f"{'[B] Wall-Clock Door Color Acc':<34} {m_s2_b['door_color_acc']:>21.2f}% {m_cnn_b['door_color_acc']:>23.2f}%")
    print(f"{'[B] Wall-Clock Bearing MAE (t)':<34} {m_s2_b['mae_tiles']:>22.3f} {m_cnn_b['mae_tiles']:>24.3f}")
    print("-" * 86)
    print(f"{'Activation Outlier max/rms':<34} {or_s2:>21.3f}x {or_cnn:>23.3f}x")
    print(f"{'CNN BN-fold FP32 max err':<34} {'n/a':>22} {bn_fold_err:>24.2e}")
    print(f"{'Full W8A8 PTQ Det Acc (drop)':<34} {m_s2_q['det_acc']:>13.2f}% ({m_s2_q['det_acc']-m_s2_a['det_acc']:+5.2f}) {m_cnn_q['det_acc']:>14.2f}% ({m_cnn_q['det_acc']-m_cnn_a['det_acc']:+5.2f})")
    print(f"{'Full W8A8 PTQ DoorClr (drop)':<34} {m_s2_q['door_color_acc']:>13.2f}% ({m_s2_q['door_color_acc']-m_s2_a['door_color_acc']:+5.2f}) {m_cnn_q['door_color_acc']:>14.2f}% ({m_cnn_q['door_color_acc']-m_cnn_a['door_color_acc']:+5.2f})")
    print(f"{'Full W8A8 PTQ MAE (delta)':<34} {m_s2_q['mae_tiles']:>13.3f} ({m_s2_q['mae_tiles']-m_s2_a['mae_tiles']:+6.3f}) {m_cnn_q['mae_tiles']:>15.3f} ({m_cnn_q['mae_tiles']-m_cnn_a['mae_tiles']:+6.3f})")
    print(f"{'Full W8A8 PTQ Logit Cosine':<34} {cos_s2_q:>22.6f} {cos_cnn_q:>24.6f}")
    print("-" * 86)
    for pname in ("noise_0.15", "noise_0.30", "dim_0.5x", "bright_1.6x"):
        ps2 = pert_s2[pname]
        pc = pert_cnn[pname]
        print(f"{'Perturb ' + pname + ' Det / MAE':<34} {ps2['det_acc']:>12.2f}% / {ps2['mae_tiles']:.3f}t {pc['det_acc']:>14.2f}% / {pc['mae_tiles']:.3f}t")
    print("-" * 86)
    print(f"{'OOD AUROC (Glial vs FeatNorm)':<34} {auroc_s2_glial:>22.4f} {auroc_cnn_fnorm:>24.4f}")
    print(f"{'OOD AUROC (CNN -mean|logit|)':<34} {'n/a':>22} {auroc_cnn_margin:>24.4f}")
    print(f"{'S^2 K=2x (k_ticks 2->4) Det / MAE':<34} {m_s2_k4['det_acc']:>12.2f}% / {m_s2_k4['mae_tiles']:.3f}t {'n/a':>24}")
    print("=" * 86)


if __name__ == "__main__":
    main()
