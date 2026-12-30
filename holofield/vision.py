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
"""Phase 5A-3 Binocular S^2 Visual Cortex (S^2-V2.1) & True-Occluded 24x24 RGB Renderer.

Pure-physics visual front-end (zero LayerNorm, zero BatchNorm, zero GroupNorm, zero buried MLPs):
  - Native BC3HW ((B, C, 3, H, W)) layout aliases NCHW ((B, C*3, H, W)) with zero transpose copies.
  - Shared Siamese Left/Right V1 (24x24 -> 12x12) + early s_L x s_R binocular fusion (12x12 -> 6x6)
    + factorized 6x6 refinement stage with alpha=2.2 critical damping & L_eq + L_fp.
  - Singularity-free Rodrigues rotation with exact Taylor fallback matching fused SM_86 CUDA kernels.
  - Antipodal S^2 readout [mean, amax, -amin] + unburied 1x1 linear vMF spatial softmax readout
    + explicit door/switch lock-state heads.
  - Distinct non-colliding RGB encodings across all classes, lock states, and both partner colors.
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

from holofield.s2_cuda import fused_s2_baoab_tick, fused_s2_stage_mono, fused_s2_wk_edef, s2_cuda_available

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

# Distinct non-colliding RGB hues (no collision between unlocked doors/switches/gates and food/keys/danger)
RGB_FLOOR: Tuple[float, float, float] = (0.05, 0.08, 0.14)
RGB_OOB: Tuple[float, float, float] = (0.02, 0.03, 0.05)
RGB_OCCLUDED: Tuple[float, float, float] = (0.025, 0.035, 0.06)
RGB_WALL: Tuple[float, float, float] = (0.42, 0.50, 0.62)
RGB_FOOD: Tuple[float, float, float] = (0.20, 0.88, 0.36)
RGB_DRINK: Tuple[float, float, float] = (0.12, 0.82, 0.98)
RGB_RED_KEY: Tuple[float, float, float] = (0.98, 0.46, 0.18)
RGB_BLUE_KEY: Tuple[float, float, float] = (0.32, 0.42, 0.99)
RGB_DOOR_RED_LOCKED: Tuple[float, float, float] = (0.84, 0.12, 0.62)
RGB_DOOR_BLUE_LOCKED: Tuple[float, float, float] = (0.14, 0.16, 0.72)
RGB_DOOR_UNLOCKED: Tuple[float, float, float] = (0.68, 0.98, 0.82)
RGB_SWITCH_LOCKED: Tuple[float, float, float] = (0.98, 0.86, 0.10)
RGB_SWITCH_UNLOCKED: Tuple[float, float, float] = (0.64, 0.92, 0.14)
RGB_GATE_LOCKED: Tuple[float, float, float] = (0.62, 0.52, 0.36)
RGB_GATE_UNLOCKED: Tuple[float, float, float] = (0.46, 0.64, 0.58)
RGB_DANGER: Tuple[float, float, float] = (0.99, 0.04, 0.06)
RGB_PARTNER_A: Tuple[float, float, float] = (0.08, 0.92, 0.72)
RGB_PARTNER_B: Tuple[float, float, float] = (0.92, 0.44, 0.99)

_EYE_GRID_CACHE: Dict[Tuple[int, float, str], Tuple[Tensor, Tensor]] = {}
_SYNTH_CACHE: Dict[Tuple[str, int, float], Dict[str, Tensor]] = {}


def _get_eye_grid(size: int, view_radius: float, device: torch.device) -> Tuple[Tensor, Tensor]:
    key = (int(size), float(view_radius), str(device))
    cached = _EYE_GRID_CACHE.get(key)
    if cached is not None:
        return cached
    if len(_EYE_GRID_CACHE) >= 16:
        _EYE_GRID_CACHE.pop(next(iter(_EYE_GRID_CACHE)))
    lin = torch.linspace(-view_radius, view_radius, size, device=device, dtype=torch.float32)
    gy, gx = torch.meshgrid(lin, lin, indexing="ij")
    _EYE_GRID_CACHE[key] = (gx.contiguous(), gy.contiguous())
    return _EYE_GRID_CACHE[key]


def _rodrigues_s2_rotate(s: Tensor, w: Tensor, dim: int = -1) -> Tensor:
    """Singularity-free norm-preserving Rodrigues SO(3) rotation with exact Taylor fallback."""
    a2 = (w * w).sum(dim=dim, keepdim=True)
    small = a2 < 1e-6
    safe_a2 = torch.where(small, torch.ones_like(a2), a2)
    a = torch.sqrt(safe_a2)
    sn = torch.sin(a)
    cs = torch.cos(a)
    a4 = a2 * a2
    A = torch.where(small, 1.0 - a2 * (1.0 / 6.0) + a4 * (1.0 / 120.0), sn / a)
    B = torch.where(small, 0.5 - a2 * (1.0 / 24.0) + a4 * (1.0 / 720.0), (1.0 - cs) / safe_a2)
    C = torch.where(small, 1.0 - 0.5 * a2 + a4 * (1.0 / 24.0), cs)
    ws = torch.linalg.cross(w, s, dim=dim)
    dws = (w * s).sum(dim=dim, keepdim=True)
    r = C * s + A * ws + (B * dws) * w
    return r / r.norm(dim=dim, keepdim=True).clamp_min(1e-8)


# Backward-compatible internal alias
_cayley_s2_rotate = _rodrigues_s2_rotate


def _project_tangent_s2(s: Tensor, v: Tensor, dim: int = -1) -> Tensor:
    return v - (s * v).sum(dim=dim, keepdim=True) * s


def _parallel_transport_s2(s_old: Tensor, s_new: Tensor, v: Tensor, dim: int = -1) -> Tensor:
    """Tangential projection + norm preservation keeping v in T_{s_new} S^2."""
    del s_old
    v_t = _project_tangent_s2(s_new, v, dim=dim)
    v_n = v.norm(dim=dim, keepdim=True)
    vt_n = v_t.norm(dim=dim, keepdim=True)
    scale = torch.where(vt_n > 1e-8, v_n / vt_n.clamp_min(1e-8), torch.ones_like(v_n))
    return v_t * scale


def _norm_s2_bc3hw(z_nchw: Tensor) -> Tensor:
    """Normalize (B, C*3, H, W) tensor per spin channel into BC3HW (B, C, 3, H, W)."""
    B, D, H, W = z_nchw.shape
    s = z_nchw.view(B, D // 3, 3, H, W)
    return s / torch.sqrt((s * s).sum(dim=2, keepdim=True) + 1e-8)


def _norm_s2(z: Tensor) -> Tensor:
    return z / torch.sqrt((z * z).sum(dim=-1, keepdim=True) + 1e-8)


def _glial_bc3hw(h_raw: Tensor) -> Tuple[Tensor, Tensor]:
    """Open unit-ball Glial projection on BC3HW (B, C, 3, H, W)."""
    h_sq = (h_raw * h_raw).sum(dim=2, keepdim=True)
    h_eff = h_raw * torch.rsqrt(h_sq + 1.0)
    tens = torch.sqrt(h_sq.clamp_min(1e-12)).squeeze(2)  # (B, C, H, W)
    return h_eff, tens


def encode_rgb_b64(img_hw3: Tensor) -> str:
    """Encode (H, W, 3) float [0, 1] RGB tensor into compact raw uint8 base64 string."""
    arr = (img_hw3.detach().clamp(0.0, 1.0).cpu().numpy() * 255.0).round().astype(np.uint8)
    return base64.b64encode(arr.tobytes()).decode("ascii")


def _object_rgb(kind: str, color: str, locked: bool) -> Tuple[float, float, float]:
    if kind == "food":
        return RGB_FOOD
    if kind == "drink":
        return RGB_DRINK
    if kind == "key":
        return RGB_RED_KEY if color == "red" else RGB_BLUE_KEY
    if kind == "door":
        if not locked:
            return RGB_DOOR_UNLOCKED
        return RGB_DOOR_RED_LOCKED if color == "red" else RGB_DOOR_BLUE_LOCKED
    if kind == "switch":
        return RGB_SWITCH_LOCKED if locked else RGB_SWITCH_UNLOCKED
    if kind == "gate":
        return RGB_GATE_LOCKED if locked else RGB_GATE_UNLOCKED
    if kind == "danger":
        return RGB_DANGER
    return RGB_PARTNER_B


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

    gx, gy = _get_eye_grid(size, view_radius, torch.device("cpu"))
    wx = ex + gx
    wy = ey + gy

    img = torch.zeros((size, size, 3), dtype=torch.float32)
    img[..., 0], img[..., 1], img[..., 2] = RGB_FLOOR
    oob = (wx < 0.0) | (wx > width) | (wy < 0.0) | (wy > height)
    img[oob] = torch.tensor(RGB_OOB, dtype=torch.float32)

    occluded = torch.zeros((size, size), dtype=torch.bool)
    wall_color = torch.tensor(RGB_WALL, dtype=torch.float32)

    h_band = (wy - wall_y).abs() < 0.28
    in_h_gap = torch.zeros((size, size), dtype=torch.bool)
    for g0, g1 in h_gaps:
        in_h_gap |= (wx >= float(g0)) & (wx <= float(g1))
    h_solid = h_band & (door_locked | (~in_h_gap))
    img[h_solid] = wall_color
    if door_locked:
        occluded |= ((wy - wall_y) * (ey - wall_y)) < 0.0

    if wall_x_f is not None:
        v_band = (wx - wall_x_f).abs() < 0.28
        in_v_gap = torch.zeros((size, size), dtype=torch.bool)
        for g0, g1 in v_gaps:
            in_v_gap |= (wy >= float(g0)) & (wy <= float(g1))
        v_solid = v_band & (gates_locked | (~in_v_gap))
        img[v_solid] = wall_color
        if gates_locked:
            occluded |= ((wx - wall_x_f) * (ex - wall_x_f)) < 0.0

    img[occluded] = torch.tensor(RGB_OCCLUDED, dtype=torch.float32)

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

    for o in objects:
        kind = str(getattr(o, "kind", ""))
        color = str(getattr(o, "color", ""))
        locked = bool(getattr(o, "locked", False))
        ox = float(o.pos[0]) + 0.5
        oy = float(o.pos[1]) + 0.5
        if kind not in ("door", "gate") and _is_point_occluded(ox, oy):
            continue
        dist_sq = (wx - ox) ** 2 + (wy - oy) ** 2
        rad = 0.62 if kind in ("door", "switch") else (0.55 if kind == "danger" else 0.52)
        mask = (dist_sq <= rad * rad) & (~oob)
        if bool(mask.any().item()):
            img[mask] = torch.tensor(_object_rgb(kind, color, locked), dtype=torch.float32)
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

    if partner_pos is not None:
        px, py = float(partner_pos[0]), float(partner_pos[1])
        if not _is_point_occluded(px, py):
            pmask = ((wx - px) ** 2 + (wy - py) ** 2 <= 0.60 * 0.60) & (~oob)
            if bool(pmask.any().item()):
                img[pmask] = torch.tensor(RGB_PARTNER_A if partner_is_a else RGB_PARTNER_B, dtype=torch.float32)
                present["partner"] = 1.0
                _set_off("partner", px, py)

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
    """Graph-capturable symmetric per-tensor INT8 ([-127, 127], zero host .item() sync)."""
    xf = x.to(dtype=torch.float32)
    scale = (xf.abs().amax() / 127.0).clamp_min(1e-12)
    return torch.clamp(torch.round(xf / scale), -127.0, 127.0) * scale


def _q_s2_fixed(x: Tensor) -> Tensor:
    """Fixed 1/127 symmetric INT8 quantization for unit S^2 spins (zero runtime scale drift)."""
    return torch.clamp(torch.round(x.to(dtype=torch.float32) * 127.0), -127.0, 127.0) / 127.0


def _q_rgb_centered_int8(x_centered: Tensor) -> Tensor:
    """Fixed 0.5/127 symmetric INT8 for [-0.5, +0.5] padded RGB (halves quantization step)."""
    return torch.clamp(torch.round(x_centered.to(dtype=torch.float32) * 254.0), -127.0, 127.0) / 254.0


def _q_sym_int8_ste(x: Tensor) -> Tensor:
    """Straight-through symmetric per-tensor INT8 wrapper (zero extra params, graph-safe)."""
    xq = _q_sym_int8(x)
    return x + (xq - x).detach()


def _q_s2_fixed_ste(x: Tensor) -> Tensor:
    """Straight-through fixed 1/127 INT8 wrapper for unit S^2 boundary spins."""
    xq = _q_s2_fixed(x)
    return x + (xq - x).detach()


def _q_rgb_centered_int8_ste(x_centered: Tensor) -> Tensor:
    """Straight-through fixed 0.5/127 INT8 wrapper for centered padded RGB input."""
    xq = _q_rgb_centered_int8(x_centered)
    return x_centered + (xq - x_centered).detach()


def _equalize_dw_pw_pair(w_dw: Tensor, w_pw: Tensor) -> Tuple[Tensor, Tensor]:
    """Data-free Sinkhorn Cross-Layer Equalization (CLE, Nagel et al. ICCV 2019) for DW+PW pair.

    Mathematically exact: scales DW channel d by 1/g_d and PW input channel d by g_d.
    """
    d = w_dw.shape[0]
    r_dw = w_dw.abs().view(d, -1).amax(dim=1).clamp_min(1e-8)
    r_pw = w_pw.abs().transpose(0, 1).contiguous().view(d, -1).amax(dim=1).clamp_min(1e-8)
    g = torch.sqrt(r_dw / r_pw).clamp(1e-4, 1e4)
    w_dw_eq = w_dw / g.view(d, 1, 1, 1)
    w_pw_eq = w_pw * g.view(1, d, 1, 1)
    return w_dw_eq, w_pw_eq


def _fold_conv_triplet_gauge(weight: Tensor, bias: Optional[Tensor]) -> Tuple[Tensor, Optional[Tensor]]:
    """Fold R_+^C triplet Frobenius scale gauge into unit-Frobenius triplets before W8A8.

    For any linear map feeding _norm_s2_bc3hw, scaling each 3-channel output triplet (w_c, b_c)
    by 1 / ||w_c||_F is mathematically exact on S^2 and eliminates cross-channel quantization cliffs.
    """
    d_out = weight.shape[0]
    if d_out % 3 != 0:
        return weight, bias
    c = d_out // 3
    w_grp = weight.view(c, 3, *weight.shape[1:])
    norms = torch.sqrt((w_grp * w_grp).sum(dim=tuple(range(1, w_grp.ndim)), keepdim=True)).clamp_min(1e-8)
    w_folded = (w_grp / norms).reshape_as(weight)
    b_folded = (bias.view(c, 3) / norms.view(c, 1)).reshape_as(bias) if bias is not None else None
    return w_folded, b_folded


class S2ConvStage(nn.Module):
    """Native BC3HW pure-physics 2D S^2 stage: 3x3 directional spin exchange + WK + Glial + BAOAB.

    Zero LayerNorm, zero BatchNorm, zero GroupNorm, zero buried MLPs, zero transpose copies.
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
        use_dilated_wave: bool = False,
        use_mean_field: bool = False,
        use_mono_kernel: bool = False,
        dm_gain: float = 0.0,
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
        self.use_dilated_wave = bool(use_dilated_wave)
        self.use_mean_field = bool(use_mean_field)
        self.use_mono_kernel = bool(use_mono_kernel)
        self.dm_gain = float(dm_gain)

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.ex_dw = nn.Conv2d(
                self.d_spin, self.d_spin, kernel_size=3, padding=1, groups=self.d_spin, bias=False
            )
            self.ex_pw = nn.Conv2d(self.d_spin, self.d_spin, kernel_size=1, bias=False)
        self.aniso = nn.Parameter(torch.full((1, self.n_channels, 3, 1, 1), 0.35))
        self.bias_s = nn.Parameter(torch.zeros((1, self.n_channels, 3, 1, 1)))
        if self.use_mean_field:
            self.w_global: Optional[nn.Parameter] = nn.Parameter(
                torch.zeros((1, self.n_channels, 3, 1, 1))
            )
        else:
            self.w_global = None

    def forward(
        self,
        h_ext_bc3hw: Tensor,
        *,
        quantize: bool = False,
        k_override: Optional[int] = None,
        s_init_bc3hw: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Return (settled_s_bc3hw, tens_per_sample, eq_loss, fp_loss, wk_edef_ps)."""
        qf = _q_sym_int8 if quantize else (lambda t: t)
        qs2 = _q_s2_fixed if quantize else (lambda t: t)
        B, C, _, H, W = h_ext_bc3hw.shape
        h_ext = qs2(h_ext_bc3hw)
        s = h_ext if s_init_bc3hw is None else qs2(s_init_bc3hw)
        dt = self.dt
        damp = math.exp(-(2.0 * self.alpha + 0.5) * dt)
        k_ticks = self.k_ticks if k_override is None else int(k_override)

        if quantize:
            ex_dw_eq, ex_pw_eq = _equalize_dw_pw_pair(self.ex_dw.weight.detach(), self.ex_pw.weight.detach())
            ex_dw_w = qf(ex_dw_eq)
            ex_pw_w = qf(ex_pw_eq)
        else:
            ex_dw_w = self.ex_dw.weight
            ex_pw_w = self.ex_pw.weight
        aniso_p = qf(self.aniso.detach()) if quantize else self.aniso
        bias_p = qf(self.bias_s.detach()) if quantize else self.bias_s
        wg_p = (
            (qf(self.w_global.detach()) if quantize else self.w_global)
            if (self.use_mean_field and self.w_global is not None)
            else None
        )

        use_cuda = (
            self.use_fused_cuda
            and (not quantize)
            and s.is_cuda
            and s.dtype == torch.float32
            and s2_cuda_available()
        )
        use_mono = (
            self.use_mono_kernel
            and use_cuda
            and (self.dm_gain == 0.0)
            and (s_init_bc3hw is None)
            and (
                (C <= 6 and (H * W) <= 144 and (C * H * W) <= 768)
                or (
                    (not torch.is_grad_enabled())
                    and (
                        (C == 8 and H == 16 and W == 16)
                        or (C == 12 and H == 8 and W == 8)
                    )
                )
            )
        )
        if use_mono:
            s, s_prev, v, h_eff, tens_full, g_wk_t0 = fused_s2_stage_mono(
                h_ext,
                ex_dw_w,
                ex_pw_w,
                aniso_p,
                bias_p,
                wg_p,
                k_ticks,
                dt,
                self.mu,
                damp,
                self.wk_kappa,
                self.use_dilated_wave,
                bool(wg_p is not None),
            )
            wk_edef_ps = (g_wk_t0.detach() - 1.0) / max(1e-6, self.wk_kappa)
            tens_ps = tens_full.mean(dim=(1, 2, 3))
            eq_loss = (torch.linalg.cross(s, h_eff, dim=2) ** 2).sum(dim=2).mean() + (v ** 2).sum(dim=2).mean() / self.mu
            fp_loss = ((s - s_prev) ** 2).sum(dim=2).mean()
            return s, tens_ps, eq_loss, fp_loss, wk_edef_ps

        v = torch.zeros_like(s)

        s_prev = s
        h_eff = s
        tens_full = None
        wk_edef_ps = torch.zeros((B,), device=s.device, dtype=torch.float32)

        for k in range(k_ticks):
            s_prev = s
            s_nchw = s.view(B, self.d_spin, H, W)
            dil = 2 if (self.use_dilated_wave and (k % 2 == 1)) else 1
            he_eff = h_ext
            if wg_p is not None:
                s_mean = s.mean(dim=(3, 4), keepdim=True)
                he_eff = h_ext + wg_p * s_mean
            if use_cuda:
                g_wk = fused_s2_wk_edef(s, self.wk_kappa)
                ex_d = F.conv2d(s_nchw, ex_dw_w, padding=dil, dilation=dil, groups=self.d_spin)
                ex = F.conv2d(ex_d, ex_pw_w).view(B, C, 3, H, W)
                if self.dm_gain != 0.0:
                    from holofield.spinor_math import chiral_dm_field_s2

                    ex = ex + chiral_dm_field_s2(s, dm_gain=self.dm_gain)
                s, v, h_eff, tens_full = fused_s2_baoab_tick(
                    s, v, he_eff, ex, aniso_p, bias_p, g_wk, dt, self.mu, damp
                )
                if k == 0:
                    wk_edef_ps = ((g_wk.detach() - 1.0) / max(1e-6, self.wk_kappa)).expand(B)
            else:
                pad = F.pad(s_nchw, (1, 1, 1, 1), mode="replicate")
                n_avg = 0.25 * (
                    pad[:, :, :-2, 1:-1] + pad[:, :, 2:, 1:-1] + pad[:, :, 1:-1, :-2] + pad[:, :, 1:-1, 2:]
                )
                diff_sq = ((s_nchw - n_avg) ** 2).view(B, C, 3, H, W).sum(dim=2)
                e_def_ps = diff_sq.mean(dim=(1, 2, 3))
                if k == 0:
                    wk_edef_ps = e_def_ps.detach()
                if self.use_mono_kernel or quantize:
                    g_wk = (1.0 + self.wk_kappa * e_def_ps).view(B, 1, 1, 1, 1)
                else:
                    g_wk = 1.0 + self.wk_kappa * e_def_ps.mean()

                s_ex_in = _q_s2_fixed(s_nchw) if quantize else s_nchw
                ex_d = (
                    qf(F.conv2d(s_ex_in, ex_dw_w, padding=dil, dilation=dil, groups=self.d_spin))
                    if quantize
                    else F.conv2d(s_ex_in, ex_dw_w, padding=dil, dilation=dil, groups=self.d_spin)
                )
                ex = (
                    qf(F.conv2d(ex_d, ex_pw_w)).view(B, C, 3, H, W)
                    if quantize
                    else F.conv2d(ex_d, ex_pw_w).view(B, C, 3, H, W)
                )
                if self.dm_gain != 0.0:
                    from holofield.spinor_math import chiral_dm_field_s2

                    ex = ex + chiral_dm_field_s2(s, dm_gain=self.dm_gain)

                h_raw = he_eff + bias_p + aniso_p * s + g_wk * ex
                h_eff, tens_full = _glial_bc3hw(h_raw)

                # True 0.5*dt half-steps matching spinor_math.baoab_step_s2 & CUDA kernel
                v1 = _project_tangent_s2(s, v, dim=2) + (0.5 * dt * self.mu) * torch.linalg.cross(s, h_eff, dim=2)
                s_mid = _rodrigues_s2_rotate(s, (0.5 * dt) * v1, dim=2)
                v1_t = _parallel_transport_s2(s, s_mid, v1, dim=2)
                theta = (0.25 * dt) * (s_mid * h_eff).sum(dim=2, keepdim=True)
                v2 = damp * (torch.cos(theta) * v1_t + torch.sin(theta) * torch.linalg.cross(s_mid, v1_t, dim=2))
                s = _rodrigues_s2_rotate(s_mid, (0.5 * dt) * v2, dim=2)
                v2_t = _parallel_transport_s2(s_mid, s, v2, dim=2)
                v = _project_tangent_s2(s, v2_t + (0.5 * dt * self.mu) * torch.linalg.cross(s, h_eff, dim=2), dim=2)
                if quantize:
                    s = _q_s2_fixed(s)

        tens_ps = tens_full.mean(dim=(1, 2, 3)) if tens_full is not None else torch.zeros((B,), device=s.device)
        eq_loss = (torch.linalg.cross(s, h_eff, dim=2) ** 2).sum(dim=2).mean() + (v ** 2).sum(dim=2).mean() / self.mu
        fp_loss = ((s - s_prev) ** 2).sum(dim=2).mean()
        s_out = _q_s2_fixed(s) if quantize else s
        return s_out, tens_ps, eq_loss, fp_loss, wk_edef_ps


# Backward-compatible export name
KadanoffS2Stage = S2ConvStage


class S2iPCJFBAdapter(nn.Module):
    """Lightweight top-down vMF predictive-coding adapter for single-phase S2-iPC-JFB (~1.85 KiB FP16).

    Predicts lower-stage S^2 spin fields from detached higher-stage equilibria:
      stage2 (d1, 6x6) --1x1 conv--> stage1 (d1, 6x6)
      stage1 (d1, 6x6) --2x2 deconv-> stage0 (d0, 12x12)
    """

    def __init__(self, d0: int = 12, d1: int = 15, seed: int = 91) -> None:
        super().__init__()
        self.d0 = int(d0)
        self.d1 = int(d1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            self.pred_2to1 = nn.Conv2d(self.d1, self.d1, kernel_size=1, bias=False)
            self.pred_1to0 = nn.ConvTranspose2d(self.d1, self.d0, kernel_size=2, stride=2, bias=False)
            with torch.no_grad():
                nn.init.eye_(self.pred_2to1.weight.view(self.d1, self.d1))
                self.pred_2to1.weight.mul_(0.5)
                nn.init.normal_(self.pred_1to0.weight, mean=0.0, std=0.08)

    @property
    def fp16_bytes(self) -> int:
        return int(sum(p.numel() * 2 for p in self.parameters()))

    @staticmethod
    def tangent_error(pred_nchw: Tensor, target_bc3hw: Tensor) -> Tuple[Tensor, Tensor]:
        """Project S^2 top-down prediction error onto tangent space T_{s*} S^2."""
        s_hat = _norm_s2_bc3hw(pred_nchw)
        s_tgt = target_bc3hw
        dot = (s_hat * s_tgt).sum(dim=2, keepdim=True)
        eps = s_hat - dot * s_tgt
        err_mean = (eps * eps).sum(dim=2).mean()
        return eps, err_mean


class BinocularS2VisualCortex(nn.Module):
    """Native BC3HW pure-physics binocular S^2 visual cortex (S^2-V2.1, 5,656 params default).

    - Shared Siamese Left/Right V1 (24x24 -> 12x12, single batched 2B pass).
    - Early geometric stereo disparity (s_L x s_R on S^2) fused into 12x12 -> 6x6 stage.
    - Antipodal S^2 readout [mean, amax, -amin] + unburied 1x1 linear vMF spatial softmax readout.
    - Explicit door/switch lock-state heads for truthful --pixel-only world perception.
    - Zero LayerNorm, zero BatchNorm, zero GroupNorm, zero buried MLPs, zero mid-forward syncs.
    """

    def __init__(
        self,
        c0: int = 4,
        c1: int = 5,
        k_ticks: int = 2,
        dt: float = 0.1,
        alpha: float = 2.2,
        mu: float = 6.0,
        wk_kappa: float = 0.25,
        use_fused_cuda: bool = True,
        use_dilated_wave: bool = False,
        use_mean_field: bool = False,
        use_mono_kernel: bool = False,
        use_cl30_stereo: bool = False,
        use_boundary_ste: bool = False,
        enable_ipc_jfb: bool = False,
        multi_peak_collapse: bool = False,
        seed: int = 37,
    ) -> None:
        super().__init__()
        self.c0 = int(c0)
        self.c1 = int(c1)
        self.k_ticks = int(k_ticks)
        self.dt = float(dt)
        self.alpha = float(alpha)
        self.mu = float(mu)
        self.wk_kappa = float(wk_kappa)
        self.use_fused_cuda = bool(use_fused_cuda)
        self.use_dilated_wave = bool(use_dilated_wave)
        self.use_mean_field = bool(use_mean_field)
        self.use_mono_kernel = bool(use_mono_kernel)
        self.use_cl30_stereo = bool(use_cl30_stereo)
        self.use_boundary_ste = bool(use_boundary_ste)
        self.enable_ipc_jfb = bool(enable_ipc_jfb)
        self.multi_peak_collapse = bool(multi_peak_collapse)
        d0 = self.c0 * 3
        d1 = self.c1 * 3

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.proj0 = nn.Conv2d(3, d0, kernel_size=3, stride=2, padding=1, bias=True)
            self.stage0 = S2ConvStage(
                n_channels=self.c0,
                k_ticks=k_ticks,
                dt=self.dt,
                mu=self.mu,
                alpha=self.alpha,
                wk_kappa=self.wk_kappa,
                use_fused_cuda=self.use_fused_cuda,
                use_dilated_wave=self.use_dilated_wave,
                use_mean_field=self.use_mean_field,
                use_mono_kernel=self.use_mono_kernel,
                seed=seed + 1,
            )
            p1_in = (2 * d0 + self.c0) if self.use_cl30_stereo else (2 * d0)
            self.proj1 = nn.Conv2d(p1_in, d1, kernel_size=3, stride=2, padding=1, bias=True)
            self.stage1 = S2ConvStage(
                n_channels=self.c1,
                k_ticks=k_ticks,
                dt=self.dt,
                mu=self.mu,
                alpha=self.alpha,
                wk_kappa=self.wk_kappa,
                use_fused_cuda=self.use_fused_cuda,
                use_dilated_wave=self.use_dilated_wave,
                use_mean_field=self.use_mean_field,
                use_mono_kernel=self.use_mono_kernel,
                seed=seed + 17,
            )
            self.proj2_dw = nn.Conv2d(d1, d1, kernel_size=3, padding=1, groups=d1, bias=False)
            self.proj2_pw = nn.Conv2d(d1, d1, kernel_size=1, bias=True)
            self.stage2 = S2ConvStage(
                n_channels=self.c1,
                k_ticks=k_ticks,
                dt=self.dt,
                mu=self.mu,
                alpha=self.alpha,
                wk_kappa=self.wk_kappa,
                use_fused_cuda=self.use_fused_cuda,
                use_dilated_wave=self.use_dilated_wave,
                use_mean_field=self.use_mean_field,
                use_mono_kernel=self.use_mono_kernel,
                seed=seed + 37,
            )

            # Antipodal S^2 readout [mean, amax, -amin] -> 3 * d1 = 45 dims default
            feat_dim = 3 * d1
            self.readout = nn.Linear(feat_dim, len(VISION_CLASSES), bias=True)
            self.door_color_head = nn.Linear(feat_dim, 1, bias=True)
            self.door_locked_head = nn.Linear(feat_dim, 1, bias=True)
            self.switch_locked_head = nn.Linear(feat_dim, 1, bias=True)
            # Unburied 1x1 linear vMF spatial attention readout (128p vs 496p global moment head)
            self.loc_head = nn.Conv2d(d1, len(VISION_CLASSES), kernel_size=1, bias=True)

            g_lin = torch.linspace(-1.0, 1.0, 6, dtype=torch.float32)
            gy, gx = torch.meshgrid(g_lin, g_lin, indexing="ij")
            self.register_buffer("grid_x", gx.contiguous().view(1, 1, 36))
            self.register_buffer("grid_y", gy.contiguous().view(1, 1, 36))
            with torch.no_grad():
                self.readout.weight.zero_()
                self.readout.bias.fill_(-0.5)
                self.door_color_head.weight.zero_()
                self.door_color_head.bias.zero_()
                self.door_locked_head.weight.zero_()
                self.door_locked_head.bias.fill_(0.5)
                self.switch_locked_head.weight.zero_()
                self.switch_locked_head.bias.fill_(0.5)
                self.loc_head.weight.normal_(0.0, 0.05)
                self.loc_head.bias.zero_()
            self.ipc_adapter: Optional[S2iPCJFBAdapter] = (
                S2iPCJFBAdapter(d0=d0, d1=d1, seed=int(seed) + 53) if self.enable_ipc_jfb else None
            )

    def infer_fast(
        self,
        eye_left: Tensor,
        eye_right: Tensor,
        *,
        k_override: Optional[int] = None,
    ) -> Dict[str, object]:
        """Fast eval-only inference auto-dispatching to the single-launch SM_86 megakernel on CUDA."""
        return self.forward(
            eye_left,
            eye_right,
            k_override=k_override,
            return_intermediates=False,
        )

    @property
    def core_bytes(self) -> int:
        return int(sum(p.numel() * 2 for p in self.parameters()))  # FP16 active footprint

    def fold_triplet_scale_gauge(self) -> None:
        """In-place exact R_+^C triplet norm folding + bi-level Sinkhorn CLE (P2)."""
        with torch.no_grad():
            for layer in (self.proj0, self.proj1):
                wf, bf = _fold_conv_triplet_gauge(layer.weight, layer.bias)
                layer.weight.copy_(wf)
                if layer.bias is not None and bf is not None:
                    layer.bias.copy_(bf)
            w_dw, w_pw, b_pw = self.proj2_dw.weight, self.proj2_pw.weight, self.proj2_pw.bias
            for _ in range(3):
                w_dw, w_pw = _equalize_dw_pw_pair(w_dw, w_pw)
                w_pw, b_pw = _fold_conv_triplet_gauge(w_pw, b_pw)
            self.proj2_dw.weight.copy_(w_dw)
            self.proj2_pw.weight.copy_(w_pw)
            if self.proj2_pw.bias is not None and b_pw is not None:
                self.proj2_pw.bias.copy_(b_pw)
            for stg in (self.stage0, self.stage1, self.stage2):
                ew_dw, ew_pw = _equalize_dw_pw_pair(stg.ex_dw.weight, stg.ex_pw.weight)
                stg.ex_dw.weight.copy_(ew_dw)
                stg.ex_pw.weight.copy_(ew_pw)

    def forward(
        self,
        eye_left: Tensor,
        eye_right: Tensor,
        *,
        quantize: bool = False,
        k_override: Optional[int] = None,
        use_centered_rgb: bool = True,
        return_intermediates: bool = True,
    ) -> Dict[str, object]:
        """Forward pass for binocular (B, 24, 24, 3) stereo eye tensors."""
        if (
            (not return_intermediates)
            and (not self.training)
            and (not torch.is_grad_enabled())
            and (not quantize)
            and eye_left.is_cuda
            and eye_left.dtype == torch.float32
            and self.use_fused_cuda
            and self.c0 == 4
            and self.c1 == 5
            and (not self.use_cl30_stereo)
            and s2_cuda_available()
        ):
            from holofield.s2_cuda import s2_cortex_infer_mega

            return s2_cortex_infer_mega(self, eye_left, eye_right, k_override=k_override)  # type: ignore[return-value]
        use_ste = bool(self.training and self.use_boundary_ste and (not quantize))
        if quantize:
            qf = _q_sym_int8
            qs2 = _q_s2_fixed
            qrgb = _q_rgb_centered_int8
        elif use_ste:
            qf = _q_sym_int8_ste
            qs2 = _q_s2_fixed_ste
            qrgb = _q_rgb_centered_int8_ste
        else:
            qf = lambda t: t
            qs2 = lambda t: t
            qrgb = lambda t: t
        B = eye_left.shape[0]
        d0 = self.c0 * 3
        d1 = self.c1 * 3

        # Stage 0: batched Siamese L/R V1 pass in NCHW / BC3HW (zero transpose copies)
        eyes_cat = torch.cat([eye_left, eye_right], dim=0).permute(0, 3, 1, 2).contiguous()
        if quantize or use_ste:
            p0_src_w = self.proj0.weight.detach() if quantize else self.proj0.weight
            p0_src_b = self.proj0.bias.detach() if quantize else self.proj0.bias
            p0_wf, p0_bf = _fold_conv_triplet_gauge(p0_src_w, p0_src_b)
            p0_w = qf(p0_wf)
            p0_b = p0_bf  # keep bias FP32/INT32 inside fused _norm_s2_bc3hw
            if use_centered_rgb:
                # Fix P1: Pad 0.0 first, shift by -0.5 into [-0.5, +0.5], absorb +0.5*sum(W) into bias
                eyes_pad = F.pad(eyes_cat, (1, 1, 1, 1), mode="constant", value=0.0) - 0.5
                p0_b_eff = p0_b + 0.5 * p0_w.sum(dim=(1, 2, 3))
                h0 = F.conv2d(qrgb(eyes_pad), p0_w, p0_b_eff, stride=2, padding=0)
            else:
                h0 = F.conv2d(qf(eyes_cat), p0_w, p0_b, stride=2, padding=1)
        else:
            p0_w, p0_b = self.proj0.weight, self.proj0.bias
            h0 = F.conv2d(eyes_cat, p0_w, p0_b, stride=2, padding=1)
        # Do NOT fake-quantize unbounded h0 before _norm_s2_bc3hw (INT32 accum fuses directly into norm)
        s0_all, t0_all, eq0, fp0, wk0_all = self.stage0(_norm_s2_bc3hw(h0), quantize=quantize, k_override=k_override)
        if use_ste:
            s0_all = qs2(s0_all)
        s0_l, s0_r = s0_all[:B], s0_all[B:]
        tl0_ps, tr0_ps = t0_all[:B], t0_all[B:]
        t0_ps = 0.5 * (tl0_ps + tr0_ps)

        # Early binocular cross-product stereo interaction on S^2 (BC3HW)
        stereo_vec = torch.linalg.cross(s0_l, s0_r, dim=2)  # (B, C0, 3, 12, 12)
        disparity_mag = stereo_vec.norm(dim=2).mean(dim=(1, 2, 3))  # (B,)
        m0 = 0.5 * (s0_l + s0_r)
        if quantize or use_ste:
            # Separate fixed 1/127 for unit-mean m0 vs dynamic INT8 for small-norm stereo_vec
            fuse0_core = torch.cat([qs2(m0), qf(stereo_vec)], dim=1).view(B, 2 * d0, 12, 12)
            if self.use_cl30_stereo:
                stereo_dot = (s0_l * s0_r).sum(dim=2)
                fuse0 = torch.cat([fuse0_core, qs2(stereo_dot)], dim=1)
            else:
                fuse0 = fuse0_core
        elif self.use_cl30_stereo:
            stereo_dot = (s0_l * s0_r).sum(dim=2)  # (B, C0, 12, 12)
            fuse0 = torch.cat([torch.cat([m0, stereo_vec], dim=1).view(B, 2 * d0, 12, 12), stereo_dot], dim=1)
        else:
            fuse0 = torch.cat([m0, stereo_vec], dim=1).view(B, 2 * d0, 12, 12)

        # Stage 1: Early binocular fusion (12x12 -> 6x6)
        if quantize or use_ste:
            p1_src_w = self.proj1.weight.detach() if quantize else self.proj1.weight
            p1_src_b = self.proj1.bias.detach() if quantize else self.proj1.bias
            p1_wf, p1_bf = _fold_conv_triplet_gauge(p1_src_w, p1_src_b)
            p1_w = qf(p1_wf)
            p1_b = p1_bf
        else:
            p1_w, p1_b = self.proj1.weight, self.proj1.bias
        h1 = F.conv2d(fuse0, p1_w, p1_b, stride=2, padding=1)
        s1, t1_ps, eq1, fp1, _ = self.stage1(_norm_s2_bc3hw(h1), quantize=quantize, k_override=k_override)
        if use_ste:
            s1 = qs2(s1)
        s1_nchw = s1.view(B, d1, 6, 6)

        # Stage 2: 6x6 factorized refinement
        if quantize or use_ste:
            p2dw_src = self.proj2_dw.weight.detach() if quantize else self.proj2_dw.weight
            p2pw_src = self.proj2_pw.weight.detach() if quantize else self.proj2_pw.weight
            p2b_src = self.proj2_pw.bias.detach() if quantize else self.proj2_pw.bias
            p2dw_eq, p2pw_eq = _equalize_dw_pw_pair(p2dw_src, p2pw_src)
            p2pw_wf, p2pw_bf = _fold_conv_triplet_gauge(p2pw_eq, p2b_src)
            p2dw_w = qf(p2dw_eq)
            p2pw_w = qf(p2pw_wf)
            p2pw_b = p2pw_bf
        else:
            p2dw_w = self.proj2_dw.weight
            p2pw_w, p2pw_b = self.proj2_pw.weight, self.proj2_pw.bias
        h2_d = F.conv2d(qs2(s1_nchw), p2dw_w, padding=1, groups=d1)
        if quantize or use_ste:
            h2_d = qf(h2_d)
        h2 = F.conv2d(h2_d, p2pw_w, p2pw_b)
        s2, t2_ps, eq2, fp2, _ = self.stage2(_norm_s2_bc3hw(h2), quantize=quantize, k_override=k_override)
        if use_ste:
            s2 = qs2(s2)
        s2_nchw = s2.view(B, d1, 6, 6)

        # Antipodal S^2 readout [mean, amax, -amin] restores north/south O(3) symmetry
        ventral_feat = s2_nchw.mean(dim=(2, 3))
        pos_peak = s2_nchw.amax(dim=(2, 3))
        neg_peak = -s2_nchw.amin(dim=(2, 3))
        feat = qs2(torch.cat([ventral_feat, pos_peak, neg_peak], dim=-1))

        # Unburied 1x1 linear vMF spatial softmax bearing readout (zero background dilution)
        lw = qf(self.loc_head.weight.detach() if quantize else self.loc_head.weight) if (quantize or use_ste) else self.loc_head.weight
        lb = self.loc_head.bias.detach() if quantize else self.loc_head.bias
        loc_logits = F.conv2d(qs2(s2_nchw), lw, lb).view(B, len(VISION_CLASSES), 36)
        loc_probs = torch.softmax(loc_logits, dim=-1)
        peak_info: Optional[Dict[str, Tensor]] = None
        if self.multi_peak_collapse and not self.training:
            peak_info = collapse_spatial_peaks(loc_probs, self.grid_x, self.grid_y, top_m=3)
            bearing_xy = peak_info["collapsed_xy"]
        else:
            bx = (loc_probs * self.grid_x).sum(dim=-1)
            by = (loc_probs * self.grid_y).sum(dim=-1)
            bearing_xy = torch.stack([bx, by], dim=-1)  # strictly in [-1, 1]

        rw = qf(self.readout.weight.detach() if quantize else self.readout.weight) if (quantize or use_ste) else self.readout.weight
        rb = self.readout.bias.detach() if quantize else self.readout.bias
        dcw = qf(self.door_color_head.weight.detach() if quantize else self.door_color_head.weight) if (quantize or use_ste) else self.door_color_head.weight
        dcb = self.door_color_head.bias.detach() if quantize else self.door_color_head.bias
        dlw = qf(self.door_locked_head.weight.detach() if quantize else self.door_locked_head.weight) if (quantize or use_ste) else self.door_locked_head.weight
        dlb = self.door_locked_head.bias.detach() if quantize else self.door_locked_head.bias
        slw = qf(self.switch_locked_head.weight.detach() if quantize else self.switch_locked_head.weight) if (quantize or use_ste) else self.switch_locked_head.weight
        slb = self.switch_locked_head.bias.detach() if quantize else self.switch_locked_head.bias

        logits = F.linear(feat, rw, rb)
        door_color_logit = F.linear(feat, dcw, dcb).squeeze(-1)
        door_locked_logit = F.linear(feat, dlw, dlb).squeeze(-1)
        switch_locked_logit = F.linear(feat, slw, slb).squeeze(-1)

        glial_ps = (t0_ps + t1_ps + t2_ps) / 3.0
        # Return detached 0-D tensors (zero mid-forward .item() host sync!)
        gl_t = ((tl0_ps + t1_ps + t2_ps) / 3.0).detach().mean()
        gr_t = ((tr0_ps + t1_ps + t2_ps) / 3.0).detach().mean()
        if self.training and not quantize:
            # Skip redundant 7-kernel F.pad('replicate') OOD diagnostic during training
            wk_edef_ps = 0.5 * (wk0_all[:B] + wk0_all[B:])
        else:
            # Per-sample Stage-0 spatial spin frustration (strong monotonic OOD signal)
            s0_diff_sq = (
                (s0_all.view(2 * B, d0, 12, 12) - F.pad(s0_all.view(2 * B, d0, 12, 12), (1, 1, 1, 1), mode="replicate")[:, :, :-2, 1:-1]) ** 2
            ).detach().view(2 * B, self.c0, 3, 12, 12).sum(dim=2).mean(dim=(1, 2, 3))
            wk_edef_ps = 0.5 * (s0_diff_sq[:B] + s0_diff_sq[B:])

        out_dict: Dict[str, object] = {
            "s0_l": s0_l,
            "s0_r": s0_r,
            "s1_l": s0_l,  # alias for connectome V1-L anchor & compat
            "s1_r": s0_r,  # alias for connectome V1-R anchor & compat
            "s1": s1,
            "s2": s2,
            "hiddens": [s0_all, s1, s2],
            "stereo_vec": stereo_vec,
            "disparity": disparity_mag,
            "ventral_feat": ventral_feat,
            "dorsal_feat": pos_peak,
            "dorsal_xy_feat": s2_nchw.detach(),
            "feat": feat,
            "logits": logits,
            "bearing_xy": bearing_xy,
            "loc_logits": loc_logits,
            "door_color_logit": door_color_logit,
            "door_locked_logit": door_locked_logit,
            "switch_locked_logit": switch_locked_logit,
            "glial_l": gl_t,
            "glial_r": gr_t,
            "glial_ps": glial_ps,
            "wk_edef_ps": wk_edef_ps,
            "eq_loss": (eq0 + eq1 + eq2) / 3.0,
            "fp_loss": (fp0 + fp1 + fp2) / 3.0,
        }
        if peak_info is not None:
            out_dict["top_peaks"] = peak_info["top_peaks"]
            out_dict["bimodal_entropy"] = peak_info["bimodal_entropy"]
            out_dict["spatial_p_abstain"] = peak_info["spatial_p_abstain"]
        return out_dict

    def online_visual_update(
        self,
        feat: Tensor,
        target_vec: Tensor,
        lr: float = 0.08,
        dorsal_xy_feat: Optional[Tensor] = None,
        gt_offsets: Optional[Dict[str, Tuple[float, float]]] = None,
        door_is_blue: Optional[float] = None,
        door_is_locked: Optional[float] = None,
        switch_is_locked: Optional[float] = None,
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

            # 4-line zero-BPTT vMF spatial-softmax delta update on loc_head
            if dorsal_xy_feat is not None and gt_offsets:
                s2_map = dorsal_xy_feat.detach()[0].reshape(self.c1 * 3, 36)  # (d1, 36)
                gx = self.grid_x.reshape(36).to(dtype=s2_map.dtype, device=s2_map.device)
                gy = self.grid_y.reshape(36).to(dtype=s2_map.dtype, device=s2_map.device)
                lw_2d = self.loc_head.weight.view(len(VISION_CLASSES), self.c1 * 3)
                for ci, cname in enumerate(VISION_CLASSES):
                    off = gt_offsets.get(cname)
                    if off is None or float(t[ci].item()) < 0.5:
                        continue
                    tx, ty = float(off[0]), float(off[1])
                    tgt_p = torch.softmax(-6.0 * ((gx - tx) ** 2 + (gy - ty) ** 2), dim=0)
                    cur_p = torch.softmax(lw_2d[ci] @ s2_map + self.loc_head.bias[ci], dim=0)
                    d_loc = tgt_p - cur_p
                    lw_2d[ci].add_(lr * 0.5 * (s2_map @ d_loc))
                    self.loc_head.bias[ci].add_(lr * 0.1 * d_loc.sum())
                self.loc_head.weight.clamp_(-3.0, 3.0)
                self.loc_head.bias.clamp_(-3.0, 3.0)

            for val, head in (
                (door_is_blue, self.door_color_head),
                (door_is_locked, self.door_locked_head),
                (switch_is_locked, self.switch_locked_head),
            ):
                if val is not None:
                    p = float(torch.sigmoid(head(f)).item())
                    e = float(val) - p
                    head.weight.add_(lr * 0.6 * e * f.unsqueeze(0))
                    head.bias.add_(lr * 0.25 * e)
                    head.weight.clamp_(-3.0, 3.0)
                    head.bias.clamp_(-3.0, 3.0)

    def online_ipc_jfb_step(
        self,
        eye_left: Tensor,
        eye_right: Tensor,
        target_vec: Tensor,
        *,
        lr: float = 3e-3,
        lr_pred: float = 5e-3,
        beta_pc: float = 0.02,
        ach_level: float = 0.5,
        astro_scale: float = 1.0,
        shuffle_trace: bool = False,
        generator: Optional[torch.Generator] = None,
    ) -> Dict[str, float]:
        """Single-phase 1x-forward-cost S2-iPC-JFB online Wake plasticity (no BPTT across K ticks).

        Runs K-1 ticks under no_grad() to obtain detached pre-equilibrium spin fields, then executes
        1 differentiable tangent-Cayley JFB step per stage with local top-down vMF predictive-coding
        errors on T_{s*} S^2. Updates parameters in-place without leaving persistent .grad buffers.
        """
        if self.ipc_adapter is None:
            dev = next(self.parameters()).device
            self.ipc_adapter = S2iPCJFBAdapter(d0=self.c0 * 3, d1=self.c1 * 3).to(device=dev)
        adapter = self.ipc_adapter
        B = eye_left.shape[0]
        d0 = self.c0 * 3
        d1 = self.c1 * 3
        k_pre = max(0, self.k_ticks - 1)
        tgt = target_vec.detach().to(dtype=torch.float32, device=eye_left.device)
        if tgt.ndim == 1:
            tgt = tgt.unsqueeze(0).expand(B, -1)
        if shuffle_trace:
            # Anti-slop TimeShuffledTrace control: break target-feature correspondence
            g_dev = generator.device if generator is not None else tgt.device
            perm = torch.randperm(tgt.numel(), generator=generator, device=g_dev).to(tgt.device)
            tgt = tgt.reshape(-1)[perm].view_as(tgt)

        # Phase A: detached K-1 forward prefix (zero loop graph retention)
        with torch.no_grad():
            eyes_cat = torch.cat([eye_left, eye_right], dim=0).permute(0, 3, 1, 2).contiguous()
            h0_det = F.conv2d(eyes_cat, self.proj0.weight, self.proj0.bias, stride=2, padding=1)
            s0_pre = _norm_s2_bc3hw(h0_det)
            if k_pre > 0:
                s0_pre, _, _, _, _ = self.stage0(s0_pre, k_override=k_pre)
            s0_pre = s0_pre.detach()

            m0_pre = 0.5 * (s0_pre[:B] + s0_pre[B:])
            st_pre = torch.linalg.cross(s0_pre[:B], s0_pre[B:], dim=2)
            fuse_pre = torch.cat([m0_pre, st_pre], dim=1).view(B, 2 * d0, 12, 12)
            if self.use_cl30_stereo:
                dot_pre = (s0_pre[:B] * s0_pre[B:]).sum(dim=2)
                fuse_pre = torch.cat([fuse_pre, dot_pre], dim=1)
            h1_det = F.conv2d(fuse_pre, self.proj1.weight, self.proj1.bias, stride=2, padding=1)
            s1_pre = _norm_s2_bc3hw(h1_det)
            if k_pre > 0:
                s1_pre, _, _, _, _ = self.stage1(s1_pre, k_override=k_pre)
            s1_pre = s1_pre.detach()

            h2_pre_d = F.conv2d(s1_pre.view(B, d1, 6, 6), self.proj2_dw.weight, padding=1, groups=d1)
            h2_pre = F.conv2d(h2_pre_d, self.proj2_pw.weight, self.proj2_pw.bias)
            s2_pre = _norm_s2_bc3hw(h2_pre)
            if k_pre > 0:
                s2_pre, _, _, _, _ = self.stage2(s2_pre, k_override=k_pre)
            s2_pre = s2_pre.detach()

        # Phase B: 1-step differentiable tangent-Cayley JFB per stage with spherical anchor blend
        # (prevents dt^2 attenuation of proj0/1/2 while keeping K-1 ticks strictly detached)
        with torch.enable_grad():
            h0_jfb = F.conv2d(eyes_cat, self.proj0.weight, self.proj0.bias, stride=2, padding=1)
            s0_in = 0.5 * s0_pre + 0.5 * _norm_s2_bc3hw(h0_jfb)
            s0_in = s0_in / s0_in.norm(dim=2, keepdim=True).clamp_min(1e-6)
            s0_all, _, _, _, _ = self.stage0(s0_in, k_override=1)
            s0_l, s0_r = s0_all[:B], s0_all[B:]

            m0 = 0.5 * (s0_l + s0_r)
            m0_unit = m0 / m0.norm(dim=2, keepdim=True).clamp_min(1e-6)
            st_vec = torch.linalg.cross(s0_l, s0_r, dim=2)
            fuse0 = torch.cat([m0, st_vec], dim=1).view(B, 2 * d0, 12, 12)
            if self.use_cl30_stereo:
                fuse0 = torch.cat([fuse0, (s0_l * s0_r).sum(dim=2)], dim=1)

            h1_jfb = F.conv2d(fuse0, self.proj1.weight, self.proj1.bias, stride=2, padding=1)
            s1_in = 0.5 * s1_pre + 0.5 * _norm_s2_bc3hw(h1_jfb)
            s1_in = s1_in / s1_in.norm(dim=2, keepdim=True).clamp_min(1e-6)
            s1, _, _, _, _ = self.stage1(s1_in, k_override=1)
            s1_nchw = s1.view(B, d1, 6, 6)

            h2_d = F.conv2d(s1_nchw, self.proj2_dw.weight, padding=1, groups=d1)
            h2_jfb = F.conv2d(h2_d, self.proj2_pw.weight, self.proj2_pw.bias)
            s2_in = 0.5 * s2_pre + 0.5 * _norm_s2_bc3hw(h2_jfb)
            s2_in = s2_in / s2_in.norm(dim=2, keepdim=True).clamp_min(1e-6)
            s2, _, _, _, _ = self.stage2(s2_in, k_override=1)
            s2_nchw = s2.view(B, d1, 6, 6)

            # Local top-down vMF predictive-coding tangent errors (detached targets -> strictly local)
            pred_1 = adapter.pred_2to1(s2.detach().view(B, d1, 6, 6))
            _, pc_err1 = adapter.tangent_error(pred_1, s1)
            pred_0 = adapter.pred_1to0(s1.detach().view(B, d1, 6, 6))
            _, pc_err0 = adapter.tangent_error(pred_0, m0_unit)

            feat = torch.cat(
                [s2_nchw.mean(dim=(2, 3)), s2_nchw.amax(dim=(2, 3)), -s2_nchw.amin(dim=(2, 3))],
                dim=-1,
            )
            logits = self.readout(feat)
            bce = F.binary_cross_entropy_with_logits(logits, tgt)
            loss = bce + float(beta_pc) * (pc_err0 + pc_err1)

            pred_params = list(adapter.parameters())
            core_params = [
                p for p in (
                    list(self.proj0.parameters())
                    + list(self.stage0.parameters())
                    + list(self.proj1.parameters())
                    + list(self.stage1.parameters())
                    + list(self.proj2_dw.parameters())
                    + list(self.proj2_pw.parameters())
                    + list(self.stage2.parameters())
                    + list(self.readout.parameters())
                )
            ]
            all_params = core_params + pred_params
            grads = torch.autograd.grad(loss, all_params, allow_unused=True)

        eff_lr = float(lr) * (0.5 + max(0.0, min(1.0, float(ach_level)))) * max(0.05, float(astro_scale))
        eff_lr_pred = float(lr_pred) * (0.5 + max(0.0, min(1.0, float(ach_level))))
        n_core = len(core_params)
        with torch.no_grad():
            for i, (p, g) in enumerate(zip(all_params, grads)):
                if g is None or not torch.isfinite(g).all():
                    continue
                g_clip = g.clamp(-5.0, 5.0)
                step_sz = eff_lr if i < n_core else eff_lr_pred
                p.add_(-step_sz * g_clip)
                p.clamp_(-3.0, 3.0)

        return {
            "loss": float(loss.detach().item()),
            "bce": float(bce.detach().item()),
            "pc_err0": float(pc_err0.detach().item()),
            "pc_err1": float(pc_err1.detach().item()),
            "eff_lr": eff_lr,
        }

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
        """Reconstruct perceived objects (including true lock states) strictly from S^2 pixels."""
        probs = torch.sigmoid(out["logits"].reshape(-1))  # type: ignore[union-attr]
        bxy = out["bearing_xy"].reshape(len(VISION_CLASSES), 2)  # type: ignore[union-attr]
        p_door_blue = float(torch.sigmoid(out["door_color_logit"].reshape(-1)[0]).item())  # type: ignore[union-attr]
        p_door_locked = float(torch.sigmoid(out["door_locked_logit"].reshape(-1)[0]).item())  # type: ignore[union-attr]
        p_sw_locked = float(torch.sigmoid(out["switch_locked_logit"].reshape(-1)[0]).item())  # type: ignore[union-attr]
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
                objs.append({"name": "door", "kind": "door", "color": dcol, "pos": [gx, gy], "locked": p_door_locked >= 0.5})
            elif cname == "switch":
                objs.append({"name": "switch", "kind": "switch", "color": "amber", "pos": [gx, gy], "locked": p_sw_locked >= 0.5})
            elif cname == "danger":
                objs.append({"name": "danger", "kind": "danger", "color": "red", "pos": [gx, gy], "locked": False})
        return objs, partner_pos


def _get_synth_cache(device: torch.device, size: int, view_radius: float) -> Dict[str, Tensor]:
    key = (str(device), int(size), float(view_radius))
    cached = _SYNTH_CACHE.get(key)
    if cached is not None:
        return cached
    if len(_SYNTH_CACHE) >= 16:
        _SYNTH_CACHE.pop(next(iter(_SYNTH_CACHE)))
    lin = torch.linspace(-view_radius, view_radius, size, device=device, dtype=torch.float32)
    gy, gx = torch.meshgrid(lin, lin, indexing="ij")
    cache = {
        "gx": gx.contiguous().view(1, size, size),
        "gy": gy.contiguous().view(1, size, size),
        "floor": torch.tensor(RGB_FLOOR, device=device, dtype=torch.float32),
        "oob": torch.tensor(RGB_OOB, device=device, dtype=torch.float32),
        "occ": torch.tensor(RGB_OCCLUDED, device=device, dtype=torch.float32),
        "wall": torch.tensor(RGB_WALL, device=device, dtype=torch.float32),
        "door_blue": torch.tensor(RGB_DOOR_BLUE_LOCKED, device=device, dtype=torch.float32),
        "door_red": torch.tensor(RGB_DOOR_RED_LOCKED, device=device, dtype=torch.float32),
        "door_open": torch.tensor(RGB_DOOR_UNLOCKED, device=device, dtype=torch.float32),
        "sw_locked": torch.tensor(RGB_SWITCH_LOCKED, device=device, dtype=torch.float32),
        "sw_open": torch.tensor(RGB_SWITCH_UNLOCKED, device=device, dtype=torch.float32),
        "gate_locked": torch.tensor(RGB_GATE_LOCKED, device=device, dtype=torch.float32),
        "gate_open": torch.tensor(RGB_GATE_UNLOCKED, device=device, dtype=torch.float32),
        "partner_a": torch.tensor(RGB_PARTNER_A, device=device, dtype=torch.float32),
        "partner_b": torch.tensor(RGB_PARTNER_B, device=device, dtype=torch.float32),
        "colors": torch.tensor(
            [
                RGB_FOOD,
                RGB_DRINK,
                RGB_RED_KEY,
                RGB_BLUE_KEY,
                RGB_DOOR_RED_LOCKED,
                RGB_SWITCH_LOCKED,
                RGB_DANGER,
                RGB_PARTNER_B,
            ],
            device=device,
            dtype=torch.float32,
        ),
        "radii_sq": torch.tensor(
            [0.52**2, 0.52**2, 0.52**2, 0.52**2, 0.62**2, 0.62**2, 0.55**2, 0.60**2],
            device=device,
            dtype=torch.float32,
        ),
    }
    _SYNTH_CACHE[key] = cache
    return cache


def generate_gpu_binocular_batch(
    batch_size: int,
    device: torch.device,
    generator: torch.Generator,
    *,
    size: int = 24,
    view_radius: float = 4.8,
    stereo_baseline: float = 0.25,
    return_lock_states: bool = False,
):
    """Synthesize B true-occluded 24x24 stereo RGB 4-room scenes directly in VRAM.

    Matches _render_single_eye exactly: horizontal & vertical walls, dimmed occlusion,
    OOB border shading, unlocked doors/switches, both teal Partner-A & orchid Partner-B,
    and post-composite unoccluded ground-truth visibility masks.
    """
    B = int(batch_size)
    dev = device
    c = _get_synth_cache(dev, size, view_radius)
    gx = c["gx"]  # (1, S, S)
    gy = c["gy"]
    half_b = 0.5 * float(stereo_baseline)

    eye_l = c["floor"].view(1, 1, 1, 3).expand(B, size, size, 3).clone()
    eye_r = c["floor"].view(1, 1, 1, 3).expand(B, size, size, 3).clone()

    # Occasional OOB borders simulating agents near room edges
    oob_x_side = torch.rand((B, 1, 1), generator=generator, device=dev) < 0.35
    oob_y_side = torch.rand((B, 1, 1), generator=generator, device=dev) < 0.35
    oob_x_pos = (torch.rand((B, 1, 1), generator=generator, device=dev) * 2.0 - 1.0) * view_radius
    oob_y_pos = (torch.rand((B, 1, 1), generator=generator, device=dev) * 2.0 - 1.0) * view_radius
    oob_x_flip = torch.rand((B, 1, 1), generator=generator, device=dev) < 0.5
    oob_y_flip = torch.rand((B, 1, 1), generator=generator, device=dev) < 0.5
    oob_x = oob_x_side & torch.where(oob_x_flip, gx > oob_x_pos, gx < oob_x_pos)
    oob_y = oob_y_side & torch.where(oob_y_flip, gy > oob_y_pos, gy < oob_y_pos)
    # Cap OOB region so viewport stays meaningfully populated
    oob = (oob_x | oob_y) & ((gx.abs() > 1.0) | (gy.abs() > 1.0))
    eye_l = torch.where(oob.unsqueeze(-1), c["oob"], eye_l)
    eye_r = torch.where(oob.unsqueeze(-1), c["oob"], eye_r)

    # Randomized horizontal & vertical walls + true line-of-sight occlusion
    gt_door_blue = (torch.rand((B,), generator=generator, device=dev) < 0.5).float()
    gt_door_locked = (torch.rand((B,), generator=generator, device=dev) < 0.78).float()
    gt_switch_locked = (torch.rand((B,), generator=generator, device=dev) < 0.78).float()
    partner_is_a = torch.rand((B,), generator=generator, device=dev) < 0.50

    has_h_wall = torch.rand((B,), generator=generator, device=dev) < 0.70
    h_off = (torch.rand((B,), generator=generator, device=dev) * 2.0 - 1.0) * (view_radius * 0.65)
    # Avoid wall crossing dead center ey == 0
    h_off = torch.where(h_off.abs() < 0.45, torch.sign(h_off + 1e-4) * 0.45, h_off)
    h_band = has_h_wall.view(B, 1, 1) & ((gy - h_off.view(B, 1, 1)).abs() < 0.28)
    occ_h = has_h_wall.view(B, 1, 1) & (gt_door_locked.view(B, 1, 1) > 0.5) & ((gy - h_off.view(B, 1, 1)) * (-h_off.view(B, 1, 1)) < 0.0)

    has_v_wall = torch.rand((B,), generator=generator, device=dev) < 0.50
    v_off = (torch.rand((B,), generator=generator, device=dev) * 2.0 - 1.0) * (view_radius * 0.65)
    v_off = torch.where(v_off.abs() < 0.45, torch.sign(v_off + 1e-4) * 0.45, v_off)
    v_band = has_v_wall.view(B, 1, 1) & ((gx - v_off.view(B, 1, 1)).abs() < 0.28)
    occ_v = has_v_wall.view(B, 1, 1) & (gt_switch_locked.view(B, 1, 1) > 0.5) & ((gx - v_off.view(B, 1, 1)) * (-v_off.view(B, 1, 1)) < 0.0)

    occluded = (occ_h | occ_v) & (~oob)
    eye_l = torch.where(h_band.unsqueeze(-1) & (~oob.unsqueeze(-1)), c["wall"], eye_l)
    eye_r = torch.where(h_band.unsqueeze(-1) & (~oob.unsqueeze(-1)), c["wall"], eye_r)
    eye_l = torch.where(v_band.unsqueeze(-1) & (~oob.unsqueeze(-1)), c["wall"], eye_l)
    eye_r = torch.where(v_band.unsqueeze(-1) & (~oob.unsqueeze(-1)), c["wall"], eye_r)
    eye_l = torch.where(occluded.unsqueeze(-1), c["occ"], eye_l)
    eye_r = torch.where(occluded.unsqueeze(-1), c["occ"], eye_r)

    # Randomized vertical-wall distractor gate circles (not in VISION_CLASSES; matches _render_single_eye)
    has_gate = has_v_wall & (torch.rand((B,), generator=generator, device=dev) < 0.70)
    gate_y = (torch.rand((B,), generator=generator, device=dev) * 2.0 - 1.0) * (view_radius * 0.80)
    g_dxl = gx - (v_off + half_b).view(B, 1, 1)
    g_dxr = gx - (v_off - half_b).view(B, 1, 1)
    g_dy = gy - gate_y.view(B, 1, 1)
    g_ml = has_gate.view(B, 1, 1) & ((g_dxl * g_dxl + g_dy * g_dy) <= (0.52**2)) & (~oob)
    g_mr = has_gate.view(B, 1, 1) & ((g_dxr * g_dxr + g_dy * g_dy) <= (0.52**2)) & (~oob)
    gate_col = torch.where(gt_switch_locked.view(B, 1, 1, 1) > 0.5, c["gate_locked"], c["gate_open"])
    eye_l = torch.where(g_ml.unsqueeze(-1), gate_col, eye_l)
    eye_r = torch.where(g_mr.unsqueeze(-1), gate_col, eye_r)

    # Vectorized 8-class sprite sampling & occlusion masking
    n_cls = len(VISION_CLASSES)
    vis = torch.rand((B, n_cls), generator=generator, device=dev) < 0.44
    ox = (torch.rand((B, n_cls), generator=generator, device=dev) * 2.0 - 1.0) * (view_radius * 0.82)
    oy = (torch.rand((B, n_cls), generator=generator, device=dev) * 2.0 - 1.0) * (view_radius * 0.82)
    # Doors live on wall_y when horizontal wall is drawn
    oy[:, 4] = torch.where(has_h_wall, h_off, oy[:, 4])

    pt_occ_h = has_h_wall.unsqueeze(1) & (gt_door_locked.unsqueeze(1) > 0.5) & ((oy - h_off.unsqueeze(1)) * (-h_off.unsqueeze(1)) < 0.0)
    pt_occ_v = has_v_wall.unsqueeze(1) & (gt_switch_locked.unsqueeze(1) > 0.5) & ((ox - v_off.unsqueeze(1)) * (-v_off.unsqueeze(1)) < 0.0)
    pt_occ = pt_occ_h | pt_occ_v
    pt_occ[:, 4] = False  # Doors sit on the wall boundary itself
    vis = vis & (~pt_occ)

    rad_sq = c["radii_sq"].view(1, n_cls, 1, 1)
    dxl = gx.unsqueeze(1) - (ox + half_b).view(B, n_cls, 1, 1)
    dxr = gx.unsqueeze(1) - (ox - half_b).view(B, n_cls, 1, 1)
    dy = gy.unsqueeze(1) - oy.view(B, n_cls, 1, 1)
    ml = vis.view(B, n_cls, 1, 1) & ((dxl * dxl + dy * dy) <= rad_sq) & (~oob.unsqueeze(1))
    mr = vis.view(B, n_cls, 1, 1) & ((dxr * dxr + dy * dy) <= rad_sq) & (~oob.unsqueeze(1))

    # Track winner class per pixel (last writer wins in painter order -> accurate post-composite GT!)
    cls_ids = torch.arange(1, n_cls + 1, device=dev, dtype=torch.int32).view(1, n_cls, 1, 1)
    id_l = (ml.to(torch.int32) * cls_ids).amax(dim=1)  # (B, S, S)
    id_r = (mr.to(torch.int32) * cls_ids).amax(dim=1)

    # Composite per-sample RGB palette (handles door lock/color, switch lock, partner A/B)
    pal = c["colors"].unsqueeze(0).expand(B, n_cls, 3).clone()
    d_col = torch.where(gt_door_blue.view(B, 1) > 0.5, c["door_blue"], c["door_red"])
    pal[:, 4, :] = torch.where(gt_door_locked.view(B, 1) > 0.5, d_col, c["door_open"])
    pal[:, 5, :] = torch.where(gt_switch_locked.view(B, 1) > 0.5, c["sw_locked"], c["sw_open"])
    pal[:, 7, :] = torch.where(partner_is_a.view(B, 1), c["partner_a"], c["partner_b"])

    # Gather composite colors cleanly
    b_idx = torch.arange(B, device=dev).view(B, 1, 1).expand(B, size, size)
    has_l = id_l > 0
    has_r = id_r > 0
    col_l = pal[b_idx, (id_l - 1).clamp_min(0)]
    col_r = pal[b_idx, (id_r - 1).clamp_min(0)]
    eye_l = torch.where(has_l.unsqueeze(-1), col_l, eye_l)
    eye_r = torch.where(has_r.unsqueeze(-1), col_r, eye_r)

    mid = size // 2
    eye_l[:, mid, mid, :] = 0.94
    eye_r[:, mid, mid, :] = 0.94

    # Ground truth strictly from unoccluded surviving pixels AFTER compositing
    gt_present = ((id_l.unsqueeze(1) == cls_ids) | (id_r.unsqueeze(1) == cls_ids)).any(dim=(2, 3)).float()
    gt_offsets = torch.stack(
        [(ox / view_radius).clamp(-1.0, 1.0), (oy / view_radius).clamp(-1.0, 1.0)],
        dim=-1,
    )
    if return_lock_states:
        return eye_l, eye_r, gt_present, gt_offsets, gt_door_blue, gt_present[:, 4], gt_door_locked, gt_switch_locked
    return eye_l, eye_r, gt_present, gt_offsets, gt_door_blue, gt_present[:, 4]


def quantize_visual_cortex_w8a8(
    cortex: BinocularS2VisualCortex,
    eye_left: Tensor,
    eye_right: Tensor,
    gt_present: Tensor,
) -> Dict[str, float]:
    """Full end-to-end symmetric per-tensor W8A8 INT8 audit across all stages & heads."""
    with torch.no_grad():
        cortex.fold_triplet_scale_gauge()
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


def collapse_spatial_peaks(
    loc_probs: Tensor,
    grid_x: Tensor,
    grid_y: Tensor,
    top_m: int = 3,
    min_sep: float = 0.35,
    gamma_0: float = 0.08,
) -> Dict[str, Tensor]:
    """Parameter-free 3x3 NMS + Born/hazard spatial peak collapse (0 midpoint wall hits!).

    Args:
        loc_probs: (B, C, N_cells) spatial softmax map where N_cells = H * H.
        grid_x, grid_y: (1, 1, N_cells) normalized bearing coordinates in [-1, 1].
    Returns dict with:
        - collapsed_xy: (B, C, 2) winning real mode coordinates (never midpoint-averaged).
        - top_peaks: (B, C, top_m, 3) packed (prob, x, y) for top distinct spatial modes.
        - bimodal_entropy: (B, C) entropy over top-2 distinct modes in [0, ln(2)].
        - spatial_p_abstain: (B, C) competing-hazard abstention (>0.45 on symmetric twins).
    """
    bsz, n_cls, n_cells = loc_probs.shape
    side = max(1, int(math.isqrt(n_cells)))
    if side * side != n_cells:
        side = n_cells
        probs_2d = loc_probs.view(bsz * n_cls, 1, 1, n_cells)
    else:
        probs_2d = loc_probs.view(bsz * n_cls, 1, side, side)

    local_max = F.max_pool2d(probs_2d, kernel_size=3, stride=1, padding=1)
    is_peak = (probs_2d >= local_max - 1e-7).to(dtype=loc_probs.dtype)
    peak_scores = (probs_2d * is_peak).view(bsz, n_cls, n_cells)

    gx = grid_x.reshape(1, 1, n_cells).to(device=loc_probs.device, dtype=loc_probs.dtype)
    gy = grid_y.reshape(1, 1, n_cells).to(device=loc_probs.device, dtype=loc_probs.dtype)

    # Greedy distinct-mode suppression ensures mode 2 is spatially separated from mode 1
    rem = peak_scores.clone()
    # Fallback to raw probabilities if plateau leaves all-zero peak map
    raw_fallback = loc_probs.clone()
    empty_mask = rem.sum(dim=-1, keepdim=True) <= 1e-12
    rem = torch.where(empty_mask, raw_fallback, rem)

    peaks_p: List[Tensor] = []
    peaks_x: List[Tensor] = []
    peaks_y: List[Tensor] = []
    min_sep_sq = float(min_sep) * float(min_sep)
    for _ in range(max(2, int(top_m))):
        p_best, idx_best = rem.max(dim=-1, keepdim=True)  # (B, C, 1)
        x_best = torch.gather(gx.expand(bsz, n_cls, n_cells), dim=-1, index=idx_best)
        y_best = torch.gather(gy.expand(bsz, n_cls, n_cells), dim=-1, index=idx_best)
        peaks_p.append(p_best.squeeze(-1))
        peaks_x.append(x_best.squeeze(-1))
        peaks_y.append(y_best.squeeze(-1))
        dx = gx - x_best
        dy = gy - y_best
        too_close = (dx * dx + dy * dy) < min_sep_sq
        rem = rem.masked_fill(too_close, 0.0)

    p_stack = torch.stack(peaks_p[:top_m], dim=-1)
    x_stack = torch.stack(peaks_x[:top_m], dim=-1)
    y_stack = torch.stack(peaks_y[:top_m], dim=-1)
    top_peaks = torch.stack([p_stack, x_stack, y_stack], dim=-1)  # (B, C, top_m, 3)

    p1 = peaks_p[0].clamp(min=0.0)
    p2 = peaks_p[1].clamp(min=0.0)
    pair_sum = (p1 + p2).clamp(min=1e-12)
    q1 = (p1 / pair_sum).clamp(min=1e-9, max=1.0 - 1e-9)
    q2 = (p2 / pair_sum).clamp(min=1e-9, max=1.0 - 1e-9)
    bimodal_entropy = -(q1 * torch.log(q1) + q2 * torch.log(q2))
    # Competing-hazard margin abstention: near 1.0 when p1 ~= p2 (symmetric twin tie),
    # near gamma_0 / (p1 + gamma_0) when unimodal.
    margin = (p1 - p2).clamp(min=0.0)
    spatial_p_abstain = (1.0 - margin / (pair_sum + float(gamma_0))).clamp(0.0, 1.0)
    collapsed_xy = torch.stack([peaks_x[0], peaks_y[0]], dim=-1)
    return {
        "collapsed_xy": collapsed_xy,
        "top_peaks": top_peaks,
        "bimodal_entropy": bimodal_entropy,
        "spatial_p_abstain": spatial_p_abstain,
    }


__all__ = [
    "VISION_CLASSES",
    "encode_rgb_b64",
    "render_binocular_eye_views",
    "generate_gpu_binocular_batch",
    "quantize_visual_cortex_w8a8",
    "collapse_spatial_peaks",
    "S2ConvStage",
    "KadanoffS2Stage",
    "S2iPCJFBAdapter",
    "BinocularS2VisualCortex",
]
