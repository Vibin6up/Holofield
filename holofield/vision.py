# Copyright 2026 Vibin6up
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
"""Phase 5A Binocular S^2 Kadanoff Visual Cortex & Occluded 24x24 RGB Eye Renderer.

Pure-physics visual front-end (zero LayerNorm, zero BatchNorm, zero buried MLPs):
  - Renders slightly offset Left & Right 24x24 RGB egocentric views with true wall occlusion.
  - Lifts 3x3 patches to unit-sphere spins s in S^2 (||s||_2 == 1.0).
  - Runs critically damped BAOAB (mu=6.0) + 2D Woinowsky-Krieger stiffening (kappa=0.25)
    + Glial unit-ball projection (built-in uncertainty/OOD sensor).
  - Coarsens spatially via Kadanoff 2x2 block-spin pooling (24x24 -> 8x8 -> 4x4).
  - Extracts geometric stereo disparity via s_L x s_R across left/right V1 hemispheres.
"""

from __future__ import annotations

import base64
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from holofield.s2_cuda import fused_s2_baoab_tick, fused_s2_wk_edef, s2_cuda_available
from holofield.spinor_math import glial_unit_ball_project

VISION_CLASSES: Tuple[str, ...] = (
    "food",
    "drink",
    "red_key",
    "blue_key",
    "door",
    "switch",
    "danger",
    "partner",
)


def _cayley_s2_rotate(s: Tensor, v_rot: Tensor) -> Tensor:
    """Exact norm-preserving Cayley/Rodrigues rotation of unit S^2 spin s by tangent/axis v_rot."""
    # R(theta) s for small vector w = v_rot: theta = ||w||, k = w / theta
    ang = v_rot.norm(dim=-1, keepdim=True)
    # Use s x w as tangent step if v_rot is angular velocity; avoid 0/0 with Taylor fallback
    safe_ang = ang.clamp_min(1e-8)
    k = v_rot / safe_ang
    c = torch.cos(ang)
    sn = torch.sin(ang)
    # Rodrigues formula: exact SO(3) rotation preserving ||s||_2 = 1.0
    s_rot = s * c + torch.cross(k, s, dim=-1) * sn + k * (k * s).sum(dim=-1, keepdim=True) * (1.0 - c)
    # Second-order safeguard renormalization stays strictly on S^2 (< 1e-6 error)
    return s_rot / s_rot.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _project_tangent_s2(s: Tensor, v: Tensor) -> Tensor:
    return v - (s * v).sum(dim=-1, keepdim=True) * s


def _parallel_transport_s2(s_old: Tensor, s_new: Tensor, v: Tensor) -> Tensor:
    """Minimal Levi-Civita parallel transport approximation keeping v strictly in T_{s_new} S^2."""
    v_t = _project_tangent_s2(s_new, v)
    v_n = v.norm(dim=-1, keepdim=True)
    vt_n = v_t.norm(dim=-1, keepdim=True)
    scale = torch.where(vt_n > 1e-8, v_n / vt_n.clamp_min(1e-8), torch.ones_like(v_n))
    return v_t * scale


def _norm_s2(z: Tensor) -> Tensor:
    return z / torch.sqrt((z * z).sum(dim=-1, keepdim=True) + 1e-8)


def encode_rgb_b64(img_hw3: Tensor) -> str:
    """Encode (H, W, 3) float [0, 1] RGB tensor into compact raw uint8 base64 string."""
    arr = (img_hw3.detach().clamp(0.0, 1.0).cpu().numpy() * 255.0).round().astype(np.uint8)
    return base64.b64encode(arr.tobytes()).decode("ascii")


def _object_rgb(kind: str, color: str, locked: bool) -> Tuple[float, float, float]:
    if kind == "food":
        return (0.29, 0.87, 0.50)
    if kind == "drink":
        return (0.22, 0.74, 0.97)
    if kind == "key":
        return (0.97, 0.35, 0.35) if color == "red" else (0.38, 0.65, 0.98)
    if kind == "door":
        if not locked:
            return (0.29, 0.87, 0.50)
        return (0.97, 0.35, 0.35) if color == "red" else (0.38, 0.65, 0.98)
    if kind == "switch":
        return (0.98, 0.75, 0.14) if locked else (0.29, 0.87, 0.50)
    if kind == "gate":
        return (0.96, 0.62, 0.04) if locked else (0.29, 0.87, 0.50)
    if kind == "danger":
        return (0.99, 0.18, 0.18)
    return (0.92, 0.70, 0.08)


def _render_single_eye(
    eye_xy: Tuple[float, float],
    world: object,
    *,
    partner_pos: Optional[Sequence[float]] = None,
    partner_is_a: bool = False,
    size: int = 24,
    view_radius: float = 4.8,
) -> Tuple[Tensor, Dict[str, float], Dict[str, Tuple[float, float]]]:
    """Render one occluded egocentric (size, size, 3) RGB view centered on eye_xy."""
    ex, ey = float(eye_xy[0]), float(eye_xy[1])
    width = float(getattr(world, "width", 16.0))
    height = float(getattr(world, "height", 12.0))
    wall_y = float(getattr(world, "wall_y", 6.0))
    wall_x = getattr(world, "wall_x", None)
    wall_x_f = float(wall_x) if wall_x is not None else None
    h_gaps = tuple(getattr(world, "h_gaps", ()))
    v_gaps = tuple(getattr(world, "v_gaps", ()))
    objects = list(getattr(world, "objects", ()))
    door_locked = any(bool(getattr(o, "locked", False)) for o in objects if getattr(o, "kind", "") == "door")
    gates_locked = bool(getattr(world, "gates_locked", False))

    lin = torch.linspace(-view_radius, view_radius, size, dtype=torch.float32)
    gy, gx = torch.meshgrid(lin, lin, indexing="ij")
    wx = ex + gx
    wy = ey + gy

    # Floor & out-of-bounds exterior shading
    img = torch.zeros((size, size, 3), dtype=torch.float32)
    img[..., 0] = 0.05
    img[..., 1] = 0.08
    img[..., 2] = 0.14
    oob = (wx < 0.0) | (wx > width) | (wy < 0.0) | (wy > height)
    img[oob] = torch.tensor([0.02, 0.03, 0.05], dtype=torch.float32)

    # Occlusion mask: pixels on opposite side of a locked wall are hidden
    occluded = torch.zeros((size, size), dtype=torch.bool)
    wall_color = torch.tensor([0.42, 0.50, 0.62], dtype=torch.float32)

    h_band = (wy - wall_y).abs() < 0.28
    in_h_gap = torch.zeros((size, size), dtype=torch.bool)
    for g0, g1 in h_gaps:
        in_h_gap |= (wx >= float(g0)) & (wx <= float(g1))
    h_solid = h_band & (door_locked | (~in_h_gap))
    img[h_solid] = wall_color
    if door_locked:
        across_h = ((wy - wall_y) * (ey - wall_y)) < 0.0
        occluded |= across_h

    if wall_x_f is not None:
        v_band = (wx - wall_x_f).abs() < 0.28
        in_v_gap = torch.zeros((size, size), dtype=torch.bool)
        for g0, g1 in v_gaps:
            in_v_gap |= (wy >= float(g0)) & (wy <= float(g1))
        v_solid = v_band & (gates_locked | (~in_v_gap))
        img[v_solid] = wall_color
        if gates_locked:
            across_v = ((wx - wall_x_f) * (ex - wall_x_f)) < 0.0
            occluded |= across_v

    # Dim occluded regions cleanly so Eye View visually reflects line-of-sight blocking
    img[occluded] = torch.tensor([0.025, 0.035, 0.06], dtype=torch.float32)

    present: Dict[str, float] = {cls: 0.0 for cls in VISION_CLASSES}
    offsets: Dict[str, Tuple[float, float]] = {}

    def _is_point_occluded(ox: float, oy: float) -> bool:
        if door_locked and ((oy - wall_y) * (ey - wall_y) < 0.0):
            return True
        if wall_x_f is not None and gates_locked and ((ox - wall_x_f) * (ex - wall_x_f) < 0.0):
            return True
        return False

    def _set_off(cls_name: str, ox: float, oy: float) -> None:
        dx = max(-1.0, min(1.0, (ox - ex) / max(1e-6, view_radius)))
        dy = max(-1.0, min(1.0, (oy - ey) / max(1e-6, view_radius)))
        if cls_name not in offsets or (dx * dx + dy * dy) < (offsets[cls_name][0] ** 2 + offsets[cls_name][1] ** 2):
            offsets[cls_name] = (dx, dy)

    # Draw visible room objects
    for o in objects:
        kind = str(getattr(o, "kind", ""))
        color = str(getattr(o, "color", ""))
        locked = bool(getattr(o, "locked", False))
        ox = float(o.pos[0]) + 0.5
        oy = float(o.pos[1]) + 0.5
        if kind not in ("door", "gate") and _is_point_occluded(ox, oy):
            continue
        dist_sq = (wx - ox) ** 2 + (wy - oy) ** 2
        rad = 0.62 if kind in ("door", "switch") else (0.55 if kind == "danger" else 0.50)
        mask = (dist_sq <= rad * rad) & (~oob)
        if bool(mask.any().item()):
            rgb = torch.tensor(_object_rgb(kind, color, locked), dtype=torch.float32)
            img[mask] = rgb
            if kind == "food":
                present["food"] = 1.0
                _set_off("food", ox, oy)
            elif kind == "drink":
                present["drink"] = 1.0
                _set_off("drink", ox, oy)
            elif kind == "key":
                kc = "red_key" if color == "red" else "blue_key"
                present[kc] = 1.0
                _set_off(kc, ox, oy)
            elif kind == "door":
                present["door"] = 1.0
                _set_off("door", ox, oy)
            elif kind == "switch":
                present["switch"] = 1.0
                _set_off("switch", ox, oy)
            elif kind == "danger":
                present["danger"] = 1.0
                _set_off("danger", ox, oy)

    # Draw partner if visible & unoccluded
    if partner_pos is not None:
        px, py = float(partner_pos[0]), float(partner_pos[1])
        if not _is_point_occluded(px, py):
            pmask = ((wx - px) ** 2 + (wy - py) ** 2 <= 0.60 * 0.60) & (~oob)
            if bool(pmask.any().item()):
                p_rgb = [0.20, 0.83, 0.60] if partner_is_a else [0.91, 0.47, 0.98]
                img[pmask] = torch.tensor(p_rgb, dtype=torch.float32)
                present["partner"] = 1.0
                _set_off("partner", px, py)

    # Tiny center fovea crosshair pixel showing self center
    mid = size // 2
    img[mid, mid] = torch.tensor([0.92, 0.95, 0.98], dtype=torch.float32)
    return img, present, offsets


def render_binocular_eye_views(
    pos: Sequence[float],
    world: object,
    *,
    partner_pos: Optional[Sequence[float]] = None,
    partner_is_a: bool = False,
    size: int = 24,
    view_radius: float = 4.8,
    stereo_baseline: float = 0.25,
    return_offsets: bool = False,
):
    """Render binocular stereo Left & Right 24x24 RGB eyes with true wall occlusion."""
    half_b = 0.5 * float(stereo_baseline)
    eye_l, p_l, off_l = _render_single_eye(
        (float(pos[0]) - half_b, float(pos[1])),
        world,
        partner_pos=partner_pos,
        partner_is_a=partner_is_a,
        size=size,
        view_radius=view_radius,
    )
    eye_r, p_r, off_r = _render_single_eye(
        (float(pos[0]) + half_b, float(pos[1])),
        world,
        partner_pos=partner_pos,
        partner_is_a=partner_is_a,
        size=size,
        view_radius=view_radius,
    )
    present = {cls: (1.0 if (p_l[cls] > 0.5 or p_r[cls] > 0.5) else 0.0) for cls in VISION_CLASSES}
    if not return_offsets:
        return eye_l, eye_r, present
    offsets: Dict[str, Tuple[float, float]] = {}
    for cls in VISION_CLASSES:
        if cls in off_l and cls in off_r:
            offsets[cls] = (0.5 * (off_l[cls][0] + off_r[cls][0]), 0.5 * (off_l[cls][1] + off_r[cls][1]))
        elif cls in off_l:
            offsets[cls] = off_l[cls]
        elif cls in off_r:
            offsets[cls] = off_r[cls]
    return eye_l, eye_r, present, offsets


def _q_sym_int8(x: Tensor) -> Tensor:
    """Fake-quantized symmetric per-tensor INT8 ([-127, 127], no QAT/SmoothQuant)."""
    xf = x.to(dtype=torch.float32)
    max_abs = float(xf.abs().max().item())
    if max_abs < 1e-12:
        return torch.zeros_like(xf)
    scale = max_abs / 127.0
    return torch.clamp(torch.round(xf / scale), -127.0, 127.0) * scale


def _norm_s2_nchw(z: Tensor) -> Tensor:
    """Normalize (B, C*3, H, W) tensor per spin channel along the 3D vector axis."""
    B, D, H, W = z.shape
    s = z.view(B, D // 3, 3, H, W).permute(0, 3, 4, 1, 2).contiguous()
    return _norm_s2(s)


class S2ConvStage(nn.Module):
    """Pure-physics 2D S^2 stage: directional 3x3 spin exchange + WK + Glial + BAOAB (alpha=2.2).

    Zero LayerNorm, zero BatchNorm, zero GroupNorm, zero buried MLPs.
    """

    def __init__(
        self,
        n_channels: int,
        k_ticks: int = 2,
        dt: float = 0.1,
        mu: float = 6.0,
        alpha: float = 2.2,
        wk_kappa: float = 0.25,
        use_fused_cuda: bool = True,
        seed: int = 17,
    ) -> None:
        super().__init__()
        self.n_channels = int(n_channels)
        self.d_spin = self.n_channels * 3
        self.k_ticks = int(k_ticks)
        self.dt = float(dt)
        self.mu = float(mu)
        self.alpha = float(alpha)
        self.wk_kappa = float(wk_kappa)
        self.use_fused_cuda = bool(use_fused_cuda)

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.ex_dw = nn.Conv2d(
                self.d_spin, self.d_spin, kernel_size=3, padding=1, groups=self.d_spin, bias=False
            )
            self.ex_pw = nn.Conv2d(self.d_spin, self.d_spin, kernel_size=1, bias=False)
        self.aniso = nn.Parameter(torch.full((1, 1, 1, self.n_channels, 3), 0.35))
        self.bias_s = nn.Parameter(torch.zeros((1, 1, 1, self.n_channels, 3)))

    def forward(
        self,
        h_ext_bhwc3: Tensor,
        *,
        quantize: bool = False,
        k_override: Optional[int] = None,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return (settled_s_bhwc3, tens_per_sample, eq_loss, fp_loss)."""
        qf = _q_sym_int8 if quantize else (lambda t: t)
        B, H, W, C, _ = h_ext_bhwc3.shape
        h_ext = qf(h_ext_bhwc3)
        s = h_ext.clone()
        v = torch.zeros_like(s)
        dt = self.dt
        damp = math.exp(-(2.0 * self.alpha + 0.5) * dt)
        k_ticks = self.k_ticks if k_override is None else int(k_override)

        ex_dw_w = qf(self.ex_dw.weight.detach()) if quantize else self.ex_dw.weight
        ex_pw_w = qf(self.ex_pw.weight.detach()) if quantize else self.ex_pw.weight
        aniso_p = qf(self.aniso.detach()) if quantize else self.aniso
        bias_p = qf(self.bias_s.detach()) if quantize else self.bias_s

        s_prev = s
        h_eff = torch.zeros_like(s)
        tens_ps = torch.zeros((B,), device=s.device, dtype=torch.float32)
        use_cuda = (
            self.use_fused_cuda
            and (not quantize)
            and s.is_cuda
            and s.dtype == torch.float32
            and s2_cuda_available()
        )

        for _ in range(k_ticks):
            s_prev = s
            s_nchw = s.permute(0, 3, 4, 1, 2).reshape(B, C * 3, H, W)
            if use_cuda:
                g_wk = fused_s2_wk_edef(s, self.wk_kappa)
                ex_d = F.conv2d(s_nchw, ex_dw_w, padding=1, groups=self.d_spin)
                ex_nchw = F.conv2d(ex_d, ex_pw_w)
                ex = ex_nchw.view(B, C, 3, H, W).permute(0, 3, 4, 1, 2).contiguous()
                s, v, h_eff, tens_full = fused_s2_baoab_tick(
                    s, v, h_ext, ex, aniso_p, bias_p, g_wk, dt, self.mu, damp
                )
                tens_ps = tens_full.mean(dim=(1, 2, 3))
            else:
                # 2D Woinowsky-Krieger stiffening from mean orthogonal spin deformation
                pad = F.pad(s_nchw, (1, 1, 1, 1), mode="replicate")
                n_avg = 0.25 * (
                    pad[:, :, :-2, 1:-1] + pad[:, :, 2:, 1:-1] + pad[:, :, 1:-1, :-2] + pad[:, :, 1:-1, 2:]
                )
                e_def = ((s_nchw - n_avg) ** 2).view(B, C, 3, H, W).sum(dim=2).mean()
                g_wk = 1.0 + self.wk_kappa * e_def

                # Directional 3x3 factorized spin exchange (INT8 conv weights + spin activations in PTQ)
                s_ex_in = qf(s_nchw) if quantize else s_nchw
                ex_d = F.conv2d(s_ex_in, ex_dw_w, padding=1, groups=self.d_spin)
                ex_nchw = F.conv2d(ex_d, ex_pw_w)
                ex = ex_nchw.view(B, C, 3, H, W).permute(0, 3, 4, 1, 2)

                h_raw = h_ext + bias_p + aniso_p * s + g_wk * ex
                h_eff, tens = glial_unit_ball_project(h_raw)
                tens_ps = tens.mean(dim=(1, 2))

                # Critically damped BAOAB on S^2 (mu = 6.0, alpha = 2.2, FP32 geometry)
                v1 = _project_tangent_s2(s, v) + (0.5 * dt * self.mu) * torch.cross(s, h_eff, dim=-1)
                s_mid = _cayley_s2_rotate(s, (0.25 * dt) * v1)
                v1_t = _parallel_transport_s2(s, s_mid, v1)
                theta = dt * 0.25 * (s_mid * h_eff).sum(dim=-1, keepdim=True)
                v2 = damp * (torch.cos(theta) * v1_t + torch.sin(theta) * torch.cross(s_mid, v1_t, dim=-1))
                s = _cayley_s2_rotate(s_mid, (0.25 * dt) * v2)
                v2_t = _parallel_transport_s2(s_mid, s, v2)
                v = _project_tangent_s2(s, v2_t + (0.5 * dt * self.mu) * torch.cross(s, h_eff, dim=-1))

        eq_loss = (torch.cross(s, h_eff, dim=-1) ** 2).sum(dim=-1).mean() + (v ** 2).sum(dim=-1).mean() / self.mu
        fp_loss = ((s - s_prev) ** 2).sum(dim=-1).mean()
        s_out = qf(s) if quantize else s
        return s_out, tens_ps, eq_loss, fp_loss


# Backward-compatible export name
KadanoffS2Stage = S2ConvStage


class BinocularS2VisualCortex(nn.Module):
    """Fixed pure-physics binocular S^2 visual cortex (S^2-V2, 5,797 params default).

    - Shared Siamese Left & Right V1 (24x24 -> 12x12, single batched 2B pass).
    - Early geometric stereo disparity (s_L x s_R on S^2) fused into 12x12 -> 6x6 stage.
    - 6x6 factorized refinement stage with alpha=2.2 critical damping & L_eq + L_fp.
    - Zero LayerNorm, zero BatchNorm, zero GroupNorm, zero buried MLPs.
    """

    def __init__(
        self,
        c0: int = 4,
        c1: int = 5,
        k_ticks: int = 2,
        alpha: float = 2.2,
        use_fused_cuda: bool = True,
        seed: int = 37,
    ) -> None:
        super().__init__()
        self.c0 = int(c0)
        self.c1 = int(c1)
        self.alpha = float(alpha)
        self.use_fused_cuda = bool(use_fused_cuda)
        d0 = self.c0 * 3
        d1 = self.c1 * 3

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            # Stage 0: Shared Siamese L/R V1 (24x24 -> 12x12)
            self.proj0 = nn.Conv2d(3, d0, kernel_size=3, stride=2, padding=1, bias=True)
            self.stage0 = S2ConvStage(
                n_channels=self.c0, k_ticks=k_ticks, alpha=self.alpha, use_fused_cuda=self.use_fused_cuda, seed=seed + 1
            )

            # Stage 1: Early binocular fusion (12x12 -> 6x6, cat([0.5*(sL+sR), sL x sR]))
            self.proj1 = nn.Conv2d(2 * d0, d1, kernel_size=3, stride=2, padding=1, bias=True)
            self.stage1 = S2ConvStage(
                n_channels=self.c1, k_ticks=k_ticks, alpha=self.alpha, use_fused_cuda=self.use_fused_cuda, seed=seed + 17
            )

            # Stage 2: 6x6 -> 6x6 factorized refinement
            self.proj2_dw = nn.Conv2d(d1, d1, kernel_size=3, padding=1, groups=d1, bias=False)
            self.proj2_pw = nn.Conv2d(d1, d1, kernel_size=1, bias=True)
            self.stage2 = S2ConvStage(
                n_channels=self.c1, k_ticks=k_ticks, alpha=self.alpha, use_fused_cuda=self.use_fused_cuda, seed=seed + 37
            )

        # Unburied linear readouts directly off settled 6x6 S^2 spins (6*c1 dims = 30 default)
        self.readout = nn.Linear(self.c1 * 6, len(VISION_CLASSES), bias=True)
        self.bearing_head = nn.Linear(self.c1 * 6, len(VISION_CLASSES) * 2, bias=True)
        self.door_color_head = nn.Linear(self.c1 * 6, 1, bias=True)
        g_lin = torch.linspace(-1.0, 1.0, 6, dtype=torch.float32)
        gy, gx = torch.meshgrid(g_lin, g_lin, indexing="ij")
        self.register_buffer("grid_x", gx.contiguous().view(1, 1, 6, 6))
        self.register_buffer("grid_y", gy.contiguous().view(1, 1, 6, 6))
        with torch.no_grad():
            self.readout.weight.zero_()
            self.readout.bias.fill_(-0.5)
            self.bearing_head.weight.zero_()
            self.bearing_head.bias.zero_()
            self.door_color_head.weight.zero_()
            self.door_color_head.bias.zero_()

    @property
    def core_bytes(self) -> int:
        return int(sum(p.numel() * 2 for p in self.parameters()))  # FP16 active footprint

    def forward(
        self,
        eye_left: Tensor,
        eye_right: Tensor,
        *,
        quantize: bool = False,
        k_override: Optional[int] = None,
    ) -> Dict[str, object]:
        """Forward pass for binocular (B, 24, 24, 3) stereo eye tensors."""
        qf = _q_sym_int8 if quantize else (lambda t: t)
        B = eye_left.shape[0]
        d0 = self.c0 * 3
        d1 = self.c1 * 3

        # Stage 0: single batched Siamese pass for both eyes (2B, 3, 24, 24)
        eyes_cat = torch.cat([eye_left, eye_right], dim=0).permute(0, 3, 1, 2).contiguous()
        p0_w = qf(self.proj0.weight.detach()) if quantize else self.proj0.weight
        p0_b = qf(self.proj0.bias.detach()) if quantize else self.proj0.bias
        h0 = F.conv2d(qf(eyes_cat), p0_w, p0_b, stride=2, padding=1)
        s0_all, t0_all, eq0, fp0 = self.stage0(_norm_s2_nchw(h0), quantize=quantize, k_override=k_override)
        s0_l, s0_r = s0_all[:B], s0_all[B:]
        tl0_ps, tr0_ps = t0_all[:B], t0_all[B:]
        t0_ps = 0.5 * (tl0_ps + tr0_ps)

        # Early geometric binocular stereo disparity (cross product on S^2)
        stereo_vec = torch.cross(s0_l, s0_r, dim=-1)  # (B, 12, 12, C0, 3)
        disparity_mag = stereo_vec.norm(dim=-1).mean(dim=(1, 2, 3))  # (B,)
        m0 = 0.5 * (s0_l + s0_r)
        fuse0 = torch.cat([m0, stereo_vec], dim=3).permute(0, 3, 4, 1, 2).reshape(B, 2 * d0, 12, 12)

        # Stage 1: Early binocular fusion (12x12 -> 6x6)
        p1_w = qf(self.proj1.weight.detach()) if quantize else self.proj1.weight
        p1_b = qf(self.proj1.bias.detach()) if quantize else self.proj1.bias
        h1 = F.conv2d(qf(fuse0), p1_w, p1_b, stride=2, padding=1)
        s1, t1_ps, eq1, fp1 = self.stage1(_norm_s2_nchw(h1), quantize=quantize, k_override=k_override)
        s1_nchw = s1.permute(0, 3, 4, 1, 2).reshape(B, d1, 6, 6)

        # Stage 2: 6x6 factorized refinement
        p2dw_w = qf(self.proj2_dw.weight.detach()) if quantize else self.proj2_dw.weight
        p2pw_w = qf(self.proj2_pw.weight.detach()) if quantize else self.proj2_pw.weight
        p2pw_b = qf(self.proj2_pw.bias.detach()) if quantize else self.proj2_pw.bias
        h2 = F.conv2d(F.conv2d(qf(s1_nchw), p2dw_w, padding=1, groups=d1), p2pw_w, p2pw_b)
        s2, t2_ps, eq2, fp2 = self.stage2(_norm_s2_nchw(h2), quantize=quantize, k_override=k_override)
        s2_nchw = s2.permute(0, 3, 4, 1, 2).reshape(B, d1, 6, 6)

        # Unburied pooled & retinotopic spatial moment readouts (6x6 grid)
        ventral_feat = s2_nchw.mean(dim=(2, 3))
        dorsal_feat = s2_nchw.amax(dim=(2, 3))
        feat = qf(torch.cat([ventral_feat, dorsal_feat], dim=-1))

        mx = (s2_nchw * self.grid_x).mean(dim=(2, 3))
        my = (s2_nchw * self.grid_y).mean(dim=(2, 3))
        dorsal_xy_feat = qf(torch.cat([mx, my], dim=-1))

        rw = qf(self.readout.weight.detach()) if quantize else self.readout.weight
        rb = qf(self.readout.bias.detach()) if quantize else self.readout.bias
        bw = qf(self.bearing_head.weight.detach()) if quantize else self.bearing_head.weight
        bb = qf(self.bearing_head.bias.detach()) if quantize else self.bearing_head.bias
        dw = qf(self.door_color_head.weight.detach()) if quantize else self.door_color_head.weight
        db = qf(self.door_color_head.bias.detach()) if quantize else self.door_color_head.bias

        logits = F.linear(feat, rw, rb)
        bearing_xy = torch.tanh(F.linear(dorsal_xy_feat, bw, bb)).view(B, len(VISION_CLASSES), 2)
        door_color_logit = F.linear(feat, dw, db).squeeze(-1)

        glial_ps = (t0_ps + t1_ps + t2_ps) / 3.0
        gl_mean = float(((tl0_ps + t1_ps + t2_ps) / 3.0).detach().mean().item())
        gr_mean = float(((tr0_ps + t1_ps + t2_ps) / 3.0).detach().mean().item())

        return {
            "s0_l": s0_l,
            "s0_r": s0_r,
            "s1_l": s0_l,  # alias for connectome V1-L anchor & legacy consumers
            "s1_r": s0_r,  # alias for connectome V1-R anchor & legacy consumers
            "s1": s1,
            "s2": s2,
            "hiddens": [s0_all, s1, s2],
            "stereo_vec": stereo_vec,
            "disparity": disparity_mag,
            "ventral_feat": ventral_feat,
            "dorsal_feat": dorsal_feat,
            "dorsal_xy_feat": dorsal_xy_feat,
            "feat": feat,
            "logits": logits,
            "bearing_xy": bearing_xy,
            "door_color_logit": door_color_logit,
            "glial_l": gl_mean,
            "glial_r": gr_mean,
            "glial_ps": glial_ps,
            "eq_loss": (eq0 + eq1 + eq2) / 3.0,
            "fp_loss": (fp0 + fp1 + fp2) / 3.0,
        }

    def online_visual_update(
        self,
        feat: Tensor,
        target_vec: Tensor,
        lr: float = 0.08,
        dorsal_xy_feat: Optional[Tensor] = None,
        gt_offsets: Optional[Dict[str, Tuple[float, float]]] = None,
        door_is_blue: Optional[float] = None,
    ) -> None:
        """Zero-BPTT online delta-rule update on unburied readouts (strictly no_grad)."""
        with torch.no_grad():
            f = feat.detach().reshape(-1)
            t = target_vec.detach().reshape(-1).to(dtype=f.dtype, device=f.device)
            probs = torch.sigmoid(self.readout(f))
            err = t - probs
            self.readout.weight.add_(lr * torch.outer(err, f))
            self.readout.bias.add_(lr * 0.35 * err)
            self.readout.weight.clamp_(-3.0, 3.0)
            self.readout.bias.clamp_(-3.0, 3.0)

            if dorsal_xy_feat is not None and gt_offsets:
                df = dorsal_xy_feat.detach().reshape(-1).to(dtype=f.dtype, device=f.device)
                pred_b = torch.tanh(self.bearing_head(df)).view(len(VISION_CLASSES), 2)
                for ci, cname in enumerate(VISION_CLASSES):
                    if cname in gt_offsets:
                        tx, ty = gt_offsets[cname]
                        ex = float(tx) - float(pred_b[ci, 0].item())
                        ey = float(ty) - float(pred_b[ci, 1].item())
                        self.bearing_head.weight[2 * ci].add_(lr * 0.6 * ex * df)
                        self.bearing_head.weight[2 * ci + 1].add_(lr * 0.6 * ey * df)
                        self.bearing_head.bias[2 * ci].add_(lr * 0.25 * ex)
                        self.bearing_head.bias[2 * ci + 1].add_(lr * 0.25 * ey)
                self.bearing_head.weight.clamp_(-3.0, 3.0)
                self.bearing_head.bias.clamp_(-3.0, 3.0)

            if door_is_blue is not None:
                p_blue = float(torch.sigmoid(self.door_color_head(f)).item())
                e_dc = float(door_is_blue) - p_blue
                self.door_color_head.weight.add_(lr * 0.6 * e_dc * f.unsqueeze(0))
                self.door_color_head.bias.add_(lr * 0.25 * e_dc)
                self.door_color_head.weight.clamp_(-3.0, 3.0)
                self.door_color_head.bias.clamp_(-3.0, 3.0)

    def decode_pixel_percepts(
        self,
        out: Dict[str, object],
        self_pos: Sequence[float],
        *,
        view_radius: float = 4.8,
        prob_thresh: float = 0.50,
        width: float = 16.0,
        height: float = 12.0,
    ) -> Tuple[List[Dict[str, object]], Optional[Tuple[float, float]]]:
        """Reconstruct perceived objects & partner position 100% from S^2 pixel outputs."""
        probs = torch.sigmoid(out["logits"].reshape(-1))  # type: ignore[union-attr]
        bxy = out["bearing_xy"].reshape(len(VISION_CLASSES), 2)  # type: ignore[union-attr]
        p_door_blue = float(torch.sigmoid(out["door_color_logit"].reshape(-1)[0]).item())  # type: ignore[union-attr]
        sx, sy = float(self_pos[0]), float(self_pos[1])
        objs: List[Dict[str, object]] = []
        partner_pos: Optional[Tuple[float, float]] = None

        for ci, cname in enumerate(VISION_CLASSES):
            if float(probs[ci].item()) < prob_thresh:
                continue
            px = max(0.35, min(width - 0.35, sx + float(bxy[ci, 0].item()) * view_radius))
            py = max(0.35, min(height - 0.35, sy + float(bxy[ci, 1].item()) * view_radius))
            gx, gy = int(px), int(py)
            if cname == "partner":
                partner_pos = (px, py)
            elif cname == "food":
                objs.append({"name": "food", "kind": "food", "color": "red", "pos": [gx, gy], "locked": False})
            elif cname == "drink":
                objs.append({"name": "drink", "kind": "drink", "color": "blue", "pos": [gx, gy], "locked": False})
            elif cname == "red_key":
                objs.append({"name": "red_key", "kind": "key", "color": "red", "pos": [gx, gy], "locked": False})
            elif cname == "blue_key":
                objs.append({"name": "blue_key", "kind": "key", "color": "blue", "pos": [gx, gy], "locked": False})
            elif cname == "door":
                dcol = "blue" if p_door_blue >= 0.5 else "red"
                objs.append({"name": "door", "kind": "door", "color": dcol, "pos": [gx, gy], "locked": True})
            elif cname == "switch":
                objs.append({"name": "switch", "kind": "switch", "color": "amber", "pos": [gx, gy], "locked": True})
            elif cname == "danger":
                objs.append({"name": "danger", "kind": "danger", "color": "red", "pos": [gx, gy], "locked": False})
        return objs, partner_pos


def generate_gpu_binocular_batch(
    batch_size: int,
    device: torch.device,
    generator: torch.Generator,
    *,
    size: int = 24,
    view_radius: float = 4.8,
    stereo_baseline: float = 0.25,
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Synthesize B randomized occluded 24x24 stereo RGB scenes directly in VRAM."""
    B = int(batch_size)
    dev = device
    lin = torch.linspace(-view_radius, view_radius, size, device=dev, dtype=torch.float32)
    gy, gx = torch.meshgrid(lin, lin, indexing="ij")
    gx = gx.view(1, size, size)
    gy = gy.view(1, size, size)

    # Randomized occlusion wall distance (horizontal or vertical locked barrier per scene)
    half_b = 0.5 * float(stereo_baseline)
    eye_l = torch.zeros((B, size, size, 3), device=dev, dtype=torch.float32)
    eye_r = torch.zeros((B, size, size, 3), device=dev, dtype=torch.float32)
    eye_l[..., 0], eye_l[..., 1], eye_l[..., 2] = 0.05, 0.08, 0.14
    eye_r[..., 0], eye_r[..., 1], eye_r[..., 2] = 0.05, 0.08, 0.14

    gt_present = torch.zeros((B, len(VISION_CLASSES)), device=dev, dtype=torch.float32)
    gt_offsets = torch.zeros((B, len(VISION_CLASSES), 2), device=dev, dtype=torch.float32)
    gt_door_blue = (torch.rand((B,), generator=generator, device=dev) < 0.5).float()

    # Draw occasional wall band
    has_wall = torch.rand((B,), generator=generator, device=dev) < 0.70
    wall_off = (torch.rand((B,), generator=generator, device=dev) * 2.0 - 1.0) * (view_radius * 0.65)
    wall_band = has_wall.view(B, 1, 1) & ((gy - wall_off.view(B, 1, 1)).abs() < 0.28)
    wall_rgb = torch.tensor([0.42, 0.50, 0.62], device=dev)
    eye_l = torch.where(wall_band.unsqueeze(-1), wall_rgb, eye_l)
    eye_r = torch.where(wall_band.unsqueeze(-1), wall_rgb, eye_r)

    class_colors = torch.tensor(
        [
            [0.29, 0.87, 0.50],  # food
            [0.22, 0.74, 0.97],  # drink
            [0.97, 0.35, 0.35],  # red_key
            [0.38, 0.65, 0.98],  # blue_key
            [0.97, 0.35, 0.35],  # door (overridden per sample red/blue)
            [0.98, 0.75, 0.14],  # switch
            [0.99, 0.18, 0.18],  # danger
            [0.91, 0.47, 0.98],  # partner
        ],
        device=dev,
        dtype=torch.float32,
    )
    door_blue_rgb = torch.tensor([0.38, 0.65, 0.98], device=dev)
    door_red_rgb = torch.tensor([0.97, 0.35, 0.35], device=dev)

    for ci in range(len(VISION_CLASSES)):
        vis = torch.rand((B,), generator=generator, device=dev) < 0.42
        ox = (torch.rand((B,), generator=generator, device=dev) * 2.0 - 1.0) * (view_radius * 0.82)
        oy = (torch.rand((B,), generator=generator, device=dev) * 2.0 - 1.0) * (view_radius * 0.82)
        rad = 0.62 if ci in (4, 5) else 0.52
        ml = vis.view(B, 1, 1) & (((gx - (ox + half_b).view(B, 1, 1)) ** 2 + (gy - oy.view(B, 1, 1)) ** 2) <= rad * rad)
        mr = vis.view(B, 1, 1) & (((gx - (ox - half_b).view(B, 1, 1)) ** 2 + (gy - oy.view(B, 1, 1)) ** 2) <= rad * rad)
        if ci == 4:
            rgb = torch.where(gt_door_blue.view(B, 1, 1, 1) > 0.5, door_blue_rgb, door_red_rgb)
            eye_l = torch.where(ml.unsqueeze(-1), rgb, eye_l)
            eye_r = torch.where(mr.unsqueeze(-1), rgb, eye_r)
        else:
            rgb = class_colors[ci]
            eye_l = torch.where(ml.unsqueeze(-1), rgb, eye_l)
            eye_r = torch.where(mr.unsqueeze(-1), rgb, eye_r)
        gt_present[:, ci] = (ml.any(dim=(1, 2)) | mr.any(dim=(1, 2))).float()
        gt_offsets[:, ci, 0] = (ox / view_radius).clamp(-1.0, 1.0)
        gt_offsets[:, ci, 1] = (oy / view_radius).clamp(-1.0, 1.0)

    mid = size // 2
    eye_l[:, mid, mid, :] = 0.94
    eye_r[:, mid, mid, :] = 0.94
    return eye_l, eye_r, gt_present, gt_offsets, gt_door_blue, gt_present[:, 4]


def quantize_visual_cortex_w8a8(
    cortex: BinocularS2VisualCortex,
    eye_left: Tensor,
    eye_right: Tensor,
    gt_present: Tensor,
) -> Dict[str, float]:
    """Full end-to-end symmetric per-tensor W8A8 INT8 audit across all stages & heads."""
    with torch.no_grad():
        out_fp = cortex(eye_left, eye_right, quantize=False)
        out_q = cortex(eye_left, eye_right, quantize=True)
        logits_fp = out_fp["logits"].to(dtype=torch.float32)  # type: ignore[union-attr]
        logits_q = out_q["logits"].to(dtype=torch.float32)  # type: ignore[union-attr]

        all_fp = [p for p in cortex.parameters()]
        fp32_bytes = sum(p.numel() * 4 for p in all_fp)
        int8_bytes = sum(p.numel() * 1 for p in all_fp) + 4 * len(all_fp)

        cos = float(
            (
                (logits_fp * logits_q).sum(dim=-1)
                / (logits_fp.norm(dim=-1) * logits_q.norm(dim=-1)).clamp_min(1e-12)
            )
            .mean()
            .item()
        )
        gt_b = (gt_present.to(dtype=torch.float32) >= 0.5).float()
        acc_fp = float(((torch.sigmoid(logits_fp) >= 0.5).float() == gt_b).float().mean().item()) * 100.0
        acc_q = float(((torch.sigmoid(logits_q) >= 0.5).float() == gt_b).float().mean().item()) * 100.0
        return {
            "compression_ratio": round(float(fp32_bytes) / float(max(1, int8_bytes)), 2),
            "max_logit_err": round(float((logits_fp - logits_q).abs().max().item()), 6),
            "cosine_sim": round(cos, 6),
            "acc_fp_pct": round(acc_fp, 2),
            "acc_int8_pct": round(acc_q, 2),
            "acc_drop_pp": round(acc_q - acc_fp, 3),
        }


__all__ = [
    "VISION_CLASSES",
    "encode_rgb_b64",
    "render_binocular_eye_views",
    "generate_gpu_binocular_batch",
    "quantize_visual_cortex_w8a8",
    "S2ConvStage",
    "KadanoffS2Stage",
    "BinocularS2VisualCortex",
]
