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
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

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
) -> Tuple[Tensor, Dict[str, float]]:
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

    def _is_point_occluded(ox: float, oy: float) -> bool:
        if door_locked and ((oy - wall_y) * (ey - wall_y) < 0.0):
            return True
        if wall_x_f is not None and gates_locked and ((ox - wall_x_f) * (ex - wall_x_f) < 0.0):
            return True
        return False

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
            elif kind == "drink":
                present["drink"] = 1.0
            elif kind == "key":
                present["red_key" if color == "red" else "blue_key"] = 1.0
            elif kind == "door":
                present["door"] = 1.0
            elif kind == "switch":
                present["switch"] = 1.0
            elif kind == "danger":
                present["danger"] = 1.0

    # Draw partner if visible & unoccluded
    if partner_pos is not None:
        px, py = float(partner_pos[0]), float(partner_pos[1])
        if not _is_point_occluded(px, py):
            pmask = ((wx - px) ** 2 + (wy - py) ** 2 <= 0.60 * 0.60) & (~oob)
            if bool(pmask.any().item()):
                p_rgb = [0.20, 0.83, 0.60] if partner_is_a else [0.91, 0.47, 0.98]
                img[pmask] = torch.tensor(p_rgb, dtype=torch.float32)
                present["partner"] = 1.0

    # Tiny center fovea crosshair pixel showing self center
    mid = size // 2
    img[mid, mid] = torch.tensor([0.92, 0.95, 0.98], dtype=torch.float32)
    return img, present


def render_binocular_eye_views(
    pos: Sequence[float],
    world: object,
    *,
    partner_pos: Optional[Sequence[float]] = None,
    partner_is_a: bool = False,
    size: int = 24,
    view_radius: float = 4.8,
    stereo_baseline: float = 0.25,
) -> Tuple[Tensor, Tensor, Dict[str, float]]:
    """Render binocular stereo Left & Right 24x24 RGB eyes with true wall occlusion."""
    half_b = 0.5 * float(stereo_baseline)
    eye_l, p_l = _render_single_eye(
        (float(pos[0]) - half_b, float(pos[1])),
        world,
        partner_pos=partner_pos,
        partner_is_a=partner_is_a,
        size=size,
        view_radius=view_radius,
    )
    eye_r, p_r = _render_single_eye(
        (float(pos[0]) + half_b, float(pos[1])),
        world,
        partner_pos=partner_pos,
        partner_is_a=partner_is_a,
        size=size,
        view_radius=view_radius,
    )
    present = {cls: (1.0 if (p_l[cls] > 0.5 or p_r[cls] > 0.5) else 0.0) for cls in VISION_CLASSES}
    return eye_l, eye_r, present


class KadanoffS2Stage(nn.Module):
    """One pure-physics S^2 grid stage: BAOAB (mu=6.0) + 2D WK stiffening + Glial projection.

    Zero LayerNorm, zero BatchNorm, zero buried MLPs.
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
        """Input x: (B, H, W, D_in) -> settled spins s: (B, H, W, C, 3), mean_glial_tension."""
        B, H, W, _ = x.shape
        raw = self.proj(x).view(B, H, W, self.n_channels, 3)
        h_ext = _norm_s2(raw)
        s = h_ext.clone()
        v = torch.zeros_like(s)
        dt = self.dt
        damp = math.exp(-(2.0 * 0.25 + 0.5) * dt)
        last_tens = 0.0

        for _ in range(self.k_ticks):
            # 4-neighbor orthogonal spin sums via zero-padded shifts
            s_perm = s.permute(0, 3, 4, 1, 2).reshape(B, self.n_channels * 3, H, W)
            pad = F.pad(s_perm, (1, 1, 1, 1), mode="replicate")
            n_sum = (
                pad[:, :, :-2, 1:-1]
                + pad[:, :, 2:, 1:-1]
                + pad[:, :, 1:-1, :-2]
                + pad[:, :, 1:-1, 2:]
            )
            n_sum = n_sum.reshape(B, self.n_channels, 3, H, W).permute(0, 3, 4, 1, 2)
            # 2D Woinowsky-Krieger stiffening from mean orthogonal spin deformation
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

            # Critically damped BAOAB step on S^2 (mu = 6.0)
            v1 = _project_tangent_s2(s, v) + (0.5 * dt * self.mu) * torch.cross(s, h_eff, dim=-1)
            s_mid = _cayley_s2_rotate(s, (0.25 * dt) * v1)
            v1_t = _parallel_transport_s2(s, s_mid, v1)
            # O step: energy-conserving swirl + friction
            theta = dt * 0.25 * (s_mid * h_eff).sum(dim=-1, keepdim=True)
            v2 = damp * (torch.cos(theta) * v1_t + torch.sin(theta) * torch.cross(s_mid, v1_t, dim=-1))
            s = _cayley_s2_rotate(s_mid, (0.25 * dt) * v2)
            v2_t = _parallel_transport_s2(s_mid, s, v2)
            v = _project_tangent_s2(s, v2_t + (0.5 * dt * self.mu) * torch.cross(s, h_eff, dim=-1))

        return s, last_tens


class BinocularS2VisualCortex(nn.Module):
    """Symmetric Left & Right V1 S^2 Kadanoff visual cortex (24x24 -> 8x8 -> 4x4).

    Extracts binocular stereo disparity directly via s_L x s_R on S^2.
    """

    def __init__(self, c0: int = 6, c1: int = 8, k_ticks: int = 2, seed: int = 37) -> None:
        super().__init__()
        self.c0 = int(c0)
        self.c1 = int(c1)
        # Stage 0: 24x24x3 -> 8x8 non-overlapping 3x3 patches (27 dims)
        self.l_stage0 = KadanoffS2Stage(d_in=27, n_channels=c0, k_ticks=k_ticks, seed=seed)
        self.r_stage0 = KadanoffS2Stage(d_in=27, n_channels=c0, k_ticks=k_ticks, seed=seed + 101)
        # Stage 1: Kadanoff 2x2 block-spin pooling: 8x8 -> 4x4 (4 * c0 * 3 dims)
        self.l_stage1 = KadanoffS2Stage(d_in=4 * c0 * 3, n_channels=c1, k_ticks=k_ticks, seed=seed + 17)
        self.r_stage1 = KadanoffS2Stage(d_in=4 * c0 * 3, n_channels=c1, k_ticks=k_ticks, seed=seed + 118)
        # Unburied linear readout directly off pooled binocular spins + stereo cross-product
        self.readout = nn.Linear(c1 * 6, len(VISION_CLASSES), bias=True)
        with torch.no_grad():
            self.readout.weight.zero_()
            self.readout.bias.fill_(-0.5)

    @property
    def core_bytes(self) -> int:
        return int(sum(p.numel() * 2 for p in self.parameters()))  # FP16 active footprint

    @staticmethod
    def _patch3x3(img: Tensor) -> Tensor:
        """(B, 24, 24, 3) -> (B, 8, 8, 27)."""
        B, H, W, C = img.shape
        ph, pw = H // 3, W // 3
        p = img[:, : ph * 3, : pw * 3, :].reshape(B, ph, 3, pw, 3, C)
        return p.permute(0, 1, 3, 2, 4, 5).reshape(B, ph, pw, 27)

    @staticmethod
    def _kadanoff_2x2(s: Tensor) -> Tensor:
        """(B, 8, 8, C0, 3) -> (B, 4, 4, 4*C0*3)."""
        B, H, W, C, _ = s.shape
        bh, bw = H // 2, W // 2
        b = s[:, : bh * 2, : bw * 2, :, :].reshape(B, bh, 2, bw, 2, C, 3)
        return b.permute(0, 1, 3, 2, 4, 5, 6).reshape(B, bh, bw, 4 * C * 3)

    def forward(self, eye_left: Tensor, eye_right: Tensor) -> Dict[str, object]:
        """Forward pass for binocular (B, 24, 24, 3) stereo eye tensors."""
        pl = self._patch3x3(eye_left)
        pr = self._patch3x3(eye_right)
        s0_l, tl0 = self.l_stage0(pl)
        s0_r, tr0 = self.r_stage0(pr)
        s1_l, tl1 = self.l_stage1(self._kadanoff_2x2(s0_l))
        s1_r, tr1 = self.r_stage1(self._kadanoff_2x2(s0_r))

        # Geometric binocular stereo disparity: cross product on S^2
        stereo_vec = torch.cross(s1_l, s1_r, dim=-1)  # (B, 4, 4, C1, 3)
        disparity_mag = stereo_vec.norm(dim=-1).mean(dim=(1, 2, 3))  # (B,)

        ventral_feat = (0.5 * (s1_l + s1_r)).mean(dim=(1, 2)).reshape(eye_left.shape[0], -1)
        dorsal_feat = stereo_vec.mean(dim=(1, 2)).reshape(eye_left.shape[0], -1)
        feat = torch.cat([ventral_feat, dorsal_feat], dim=-1)
        logits = self.readout(feat)

        return {
            "s1_l": s1_l,
            "s1_r": s1_r,
            "stereo_vec": stereo_vec,
            "disparity": disparity_mag,
            "ventral_feat": ventral_feat,
            "dorsal_feat": dorsal_feat,
            "feat": feat,
            "logits": logits,
            "glial_l": 0.5 * (tl0 + tl1),
            "glial_r": 0.5 * (tr0 + tr1),
        }

    def online_visual_update(self, feat: Tensor, target_vec: Tensor, lr: float = 0.08) -> None:
        """Zero-BPTT online delta-rule update on unburied readout (strictly no_grad)."""
        with torch.no_grad():
            f = feat.detach().reshape(-1)
            t = target_vec.detach().reshape(-1).to(dtype=f.dtype, device=f.device)
            probs = torch.sigmoid(self.readout(f))
            err = t - probs
            self.readout.weight.add_(lr * torch.outer(err, f))
            self.readout.bias.add_(lr * 0.35 * err)
            self.readout.weight.clamp_(-3.0, 3.0)
            self.readout.bias.clamp_(-3.0, 3.0)


__all__ = [
    "VISION_CLASSES",
    "encode_rgb_b64",
    "render_binocular_eye_views",
    "KadanoffS2Stage",
    "BinocularS2VisualCortex",
]
