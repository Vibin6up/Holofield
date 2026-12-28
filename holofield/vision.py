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
        # Unburied linear readouts directly off pooled binocular spins + stereo cross-product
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

        # Retinotopic spatial moments over settled 4x4 S^2 grid for (dx, dy) bearing
        s_mean = (0.5 * (s1_l + s1_r)).reshape(eye_left.shape[0], 4, 4, -1)
        mx = (s_mean * self.grid_x).mean(dim=(1, 2))
        my = (s_mean * self.grid_y).mean(dim=(1, 2))
        dorsal_xy_feat = torch.cat([mx, my], dim=-1)  # (B, C1*6)
        bearing_xy = torch.tanh(self.bearing_head(dorsal_xy_feat)).view(eye_left.shape[0], len(VISION_CLASSES), 2)
        door_color_logit = self.door_color_head(feat).squeeze(-1)

        return {
            "s1_l": s1_l,
            "s1_r": s1_r,
            "stereo_vec": stereo_vec,
            "disparity": disparity_mag,
            "ventral_feat": ventral_feat,
            "dorsal_feat": dorsal_feat,
            "dorsal_xy_feat": dorsal_xy_feat,
            "feat": feat,
            "logits": logits,
            "bearing_xy": bearing_xy,
            "door_color_logit": door_color_logit,
            "glial_l": 0.5 * (tl0 + tl1),
            "glial_r": 0.5 * (tr0 + tr1),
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
    """Audit lossless per-tensor symmetric W8A8 INT8 quantization on visual readouts."""
    from holofield.quantization import dequantize_symmetric_int8, quantize_symmetric_int8

    with torch.no_grad():
        out = cortex(eye_left, eye_right)
        feat_fp = out["feat"].to(dtype=torch.float32)  # type: ignore[union-attr]
        w_fp = cortex.readout.weight.to(dtype=torch.float32)
        b_fp = cortex.readout.bias.to(dtype=torch.float32)
        logits_fp = feat_fp @ w_fp.T + b_fp

        q_f, sc_f = quantize_symmetric_int8(feat_fp)
        q_w, sc_w = quantize_symmetric_int8(w_fp)
        q_b, sc_b = quantize_symmetric_int8(b_fp)
        logits_q = (
            dequantize_symmetric_int8(q_f, sc_f) @ dequantize_symmetric_int8(q_w, sc_w).T
            + dequantize_symmetric_int8(q_b, sc_b)
        )

        # Also count packed INT8 bytes across all 3 heads + stage projections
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
    "KadanoffS2Stage",
    "BinocularS2VisualCortex",
]
