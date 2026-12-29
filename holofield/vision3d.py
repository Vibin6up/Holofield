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
"""Phase 2A 3D Active-Stereo Retinal S^2 Visual Cortex (32x32, aligned D0=24 / D1=36).

Implements (zero BatchNorm / LayerNorm / GroupNorm / buried MLPs):
  - Hyperbolic-sine foveation ray grid (~3.1x edge acuity @ gamma=1.8, >4x uniform @ gamma=3.3).
  - Parameter-free BiologicalRetinaFrontEnd: per-sample Naka-Rushton gain control +
    centered log-chromaticity Von Kries opponent channels (M_DoG, P_RG, K_BY, E_dt).
  - ActiveOculomotorController: unit-quaternion SU(2) eye-head-body kinematic chain +
    zero-BPTT foveal cross-product vergence reflex + metric triangulation Z_fix.
  - BinocularS2VisualCortex3D: aligned D0=24 (16x16) / D1=36 (8x8) S^2 stages with
    3-tap horizontal Panum fusional stencil (delta in {-1, 0, +1}) & SM_86 6->3 reduced-SMEM kernels.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from holofield.spinor_math import quat_mul
from holofield.vision import (
    VISION_CLASSES,
    S2ConvStage,
    _equalize_dw_pw_pair,
    _fold_conv_triplet_gauge,
    _norm_s2_bc3hw,
    _q_s2_fixed,
    _q_sym_int8,
)


def make_sinh_foveation_grid(
    size: int = 32,
    gamma_fov: float = 1.8,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Return normalized (1, size, size, 2) foveated sampling coordinates in [-1, 1].

    Uses u = sinh(gamma_fov * xi) / sinh(gamma_fov) for smooth central magnification while
    preserving regular grid topology for BC3HW 3x3 convolutions.
    """
    dev = torch.device(device) if device is not None else torch.device("cpu")
    xi = torch.linspace(-1.0, 1.0, int(size), device=dev, dtype=dtype)
    if float(gamma_fov) > 1e-4:
        g = float(gamma_fov)
        u = torch.sinh(g * xi) / math.sinh(g)
    else:
        u = xi
    gy, gx = torch.meshgrid(u, u, indexing="ij")
    return torch.stack([gx, gy], dim=-1).unsqueeze(0).contiguous()


def foveate_rgb(img_bhwc: Tensor, grid: Tensor) -> Tensor:
    """Resample (B, H, W, 3) RGB frames onto a precomputed sinh foveation grid via grid_sample."""
    B = img_bhwc.shape[0]
    g = grid.to(device=img_bhwc.device, dtype=img_bhwc.dtype)
    if g.shape[0] != B:
        g = g.expand(B, -1, -1, -1)
    x = img_bhwc.permute(0, 3, 1, 2).contiguous()
    y = F.grid_sample(x, g, mode="bilinear", padding_mode="border", align_corners=True)
    return y.permute(0, 2, 3, 1).contiguous()


class BiologicalRetinaFrontEnd(nn.Module):
    """Parameter-free Naka-Rushton + Von Kries centered log-chromaticity LGN front-end (0 params)."""

    def __init__(self, naka_n: float = 0.85, eps_log: float = 1e-6, eps_nr: float = 1e-4) -> None:
        super().__init__()
        self.naka_n = float(naka_n)
        self.eps_log = float(eps_log)
        self.eps_nr = float(eps_nr)

    def forward(
        self,
        rgb_bhwc: Tensor,
        prev_log_lum: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Convert (B, H, W, 3) RGB [0, 1] -> (lgn_b4hw [M_DoG, P_RG, K_BY, E_dt], log_lum_detached)."""
        x = rgb_bhwc.permute(0, 3, 1, 2).contiguous().clamp_min(0.0)
        n = self.naka_n

        # Strictly per-sample Naka-Rushton photoreceptor adaptation (B=1 exact, zero BN/LN)
        sigma_spatial = F.avg_pool2d(x, kernel_size=5, stride=1, padding=2)
        sigma_frame = x.mean(dim=(2, 3), keepdim=True)
        sigma_loc = (0.7 * sigma_spatial + 0.3 * sigma_frame).clamp_min(1e-6)
        xn = x.clamp_min(1e-8).pow(n)
        sn = sigma_loc.pow(n)
        r_nr = xn / (xn + sn + self.eps_nr)

        # Magnocellular luminance DoG high-pass contrast
        r_lum = 0.299 * r_nr[:, 0:1] + 0.587 * r_nr[:, 1:2] + 0.114 * r_nr[:, 2:3]
        m_dog = r_lum - F.avg_pool2d(r_lum, kernel_size=3, stride=1, padding=1)

        # Centered log-chromaticity opponent channels (exact Von Kries diagonal WB invariance)
        log_r = torch.log(x[:, 0:1] + self.eps_log)
        log_g = torch.log(x[:, 1:2] + self.eps_log)
        log_b = torch.log(x[:, 2:3] + self.eps_log)
        p_rg = log_r - log_g
        p_rg = p_rg - p_rg.mean(dim=(2, 3), keepdim=True)
        k_by = log_b - 0.5 * log_r - 0.5 * log_g
        k_by = k_by - k_by.mean(dim=(2, 3), keepdim=True)

        # Magnocellular ON/OFF temporal log-luminance event channel
        lum = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]).clamp_min(0.0)
        log_lum = torch.log(lum + 0.02)
        if prev_log_lum is None:
            e_dt = torch.zeros_like(log_lum)
        else:
            e_dt = torch.tanh(4.0 * (log_lum - prev_log_lum.to(device=log_lum.device, dtype=log_lum.dtype)))

        lgn = torch.cat([m_dog, p_rg, k_by, e_dt], dim=1)
        return lgn, log_lum.detach()


def axis_angle_quat(axis: Tuple[float, float, float], angle_rad: float, dtype: torch.dtype = torch.float32) -> Tensor:
    """Return unit quaternion (w, x, y, z) representing rotation by angle_rad around axis."""
    ax, ay, az = axis
    nrm = math.sqrt(ax * ax + ay * ay + az * az)
    if nrm < 1e-12:
        return torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=dtype)
    half = 0.5 * float(angle_rad)
    s = math.sin(half) / nrm
    return torch.tensor([math.cos(half), ax * s, ay * s, az * s], dtype=dtype)


class ActiveOculomotorController:
    """3-DOF (yaw, pitch, vergence) SU(2) eye-head-body kinematic chain + foveal vergence reflex."""

    def __init__(
        self,
        eye_baseline: float = 0.065,
        init_vergence: float = 0.08,
        min_vergence: float = 0.02,
        max_vergence: float = 0.85,
        rest_vergence: float = 0.06,
        max_pitch: float = 1.05,
    ) -> None:
        self.eye_baseline = float(eye_baseline)
        self.vergence = float(init_vergence)
        self.min_vergence = float(min_vergence)
        self.max_vergence = float(max_vergence)
        self.rest_vergence = float(rest_vergence)
        self.max_pitch = float(max_pitch)
        self.yaw: float = 0.0
        self.pitch: float = 0.0
        self.q_body: Tensor = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32)

    def set_head_gaze(self, yaw: float, pitch: float) -> None:
        self.yaw = float(yaw)
        self.pitch = max(-self.max_pitch, min(self.max_pitch, float(pitch)))

    def eye_world_quaternions(self) -> Tuple[Tensor, Tensor]:
        """Compute exact unit-norm q_world<-eye_L and q_world<-eye_R."""
        q_b = self.q_body / self.q_body.norm().clamp_min(1e-12)
        q_yaw = axis_angle_quat((0.0, 1.0, 0.0), self.yaw, dtype=q_b.dtype)
        q_pitch = axis_angle_quat((1.0, 0.0, 0.0), self.pitch, dtype=q_b.dtype)
        q_head = quat_mul(q_yaw, q_pitch)
        q_vl = axis_angle_quat((0.0, 1.0, 0.0), +0.5 * self.vergence, dtype=q_b.dtype)
        q_vr = axis_angle_quat((0.0, 1.0, 0.0), -0.5 * self.vergence, dtype=q_b.dtype)
        q_l = quat_mul(quat_mul(q_b, q_head), q_vl)
        q_r = quat_mul(quat_mul(q_b, q_head), q_vr)
        return q_l / q_l.norm().clamp_min(1e-12), q_r / q_r.norm().clamp_min(1e-12)

    def step_vergence_reflex(
        self,
        s0_l: Tensor,
        s0_r: Tensor,
        w_hor: Optional[Tensor] = None,
        eta_verg: float = 0.35,
        lambda_v: float = 0.02,
    ) -> float:
        """Zero-BPTT foveal cross-product vergence reflex minimizing horopter disparity."""
        with torch.no_grad():
            H, W = s0_l.shape[-2], s0_l.shape[-1]
            h0, h1 = max(0, H // 2 - 2), min(H, H // 2 + 2)
            w0, w1 = max(0, W // 2 - 2), min(W, W // 2 + 2)
            fov_l = s0_l[..., h0:h1, w0:w1]
            fov_r = s0_r[..., h0:h1, w0:w1]
            cr = torch.linalg.cross(fov_l, fov_r, dim=2)
            if w_hor is None:
                axis = torch.tensor([0.0, 1.0, 0.0], device=cr.device, dtype=cr.dtype).view(1, 1, 3, 1, 1)
            else:
                axis = w_hor.to(device=cr.device, dtype=cr.dtype).view(1, 1, 3, 1, 1)
            err = float((cr * axis).sum(dim=2).mean().item())
            self.vergence = max(
                self.min_vergence,
                min(self.max_vergence, self.vergence + float(eta_verg) * err - float(lambda_v) * (self.vergence - self.rest_vergence)),
            )
            return self.vergence

    def fixation_depth(self) -> float:
        """Exact metric stereo triangulation Z_fix = B_eye / (2 * tan(theta_verg / 2))."""
        denom = 2.0 * math.tan(0.5 * max(self.min_vergence, self.vergence))
        return self.eye_baseline / max(1e-8, denom)


def _shift_x_replicate(t: Tensor, delta: int) -> Tensor:
    """Shift a BC3HW tensor horizontally along W by delta pixels with replicate border padding."""
    if delta == 0:
        return t
    if delta > 0:
        pad = t[..., :1].expand(*t.shape[:-1], delta)
        return torch.cat([pad, t[..., :-delta]], dim=-1)
    d = -delta
    pad = t[..., -1:].expand(*t.shape[:-1], d)
    return torch.cat([t[..., d:], pad], dim=-1)


class BinocularS2VisualCortex3D(nn.Module):
    """Aligned 3D active-stereo retinal S^2 visual cortex (32x32, D0=24 @ 16x16, D1=36 @ 8x8).

    Includes:
      - Parameter-free BiologicalRetinaFrontEnd (Naka-Rushton + Von Kries log-chromaticity).
      - 3-tap horizontal Panum fusional stencil (delta in {-1, 0, +1}) + dot agreement.
      - Zero LayerNorm / BatchNorm / GroupNorm / buried MLPs.
      - Uses SM_86 6->3 reduced-SMEM dynamic mono-kernels on CUDA when use_mono_kernel=True.
    """

    def __init__(
        self,
        c0: int = 8,
        c1: int = 12,
        img_size: int = 32,
        k_ticks: int = 1,
        dt: float = 0.18,
        alpha: float = 2.0,
        mu: float = 6.0,
        wk_kappa: float = 0.25,
        use_fused_cuda: bool = True,
        use_dilated_wave: bool = False,
        use_mean_field: bool = True,
        use_mono_kernel: bool = True,
        use_retina: bool = True,
        seed: int = 101,
    ) -> None:
        super().__init__()
        self.c0 = int(c0)
        self.c1 = int(c1)
        self.img_size = int(img_size)
        self.k_ticks = int(k_ticks)
        self.dt = float(dt)
        self.alpha = float(alpha)
        self.mu = float(mu)
        self.wk_kappa = float(wk_kappa)
        self.use_fused_cuda = bool(use_fused_cuda)
        self.use_dilated_wave = bool(use_dilated_wave)
        self.use_mean_field = bool(use_mean_field)
        self.use_mono_kernel = bool(use_mono_kernel)
        self.use_retina = bool(use_retina)

        d0 = self.c0 * 3  # 24 default
        d1 = self.c1 * 3  # 36 default
        in_ch = 4 if self.use_retina else 3
        # Panum 3-tap fuse: m0 (d0) + cross(-1, 0, +1) (3*d0) + dot (c0) = 4*d0 + c0 = 104
        fuse_ch = 4 * d0 + self.c0
        grid_side = max(1, self.img_size // 4)
        self._grid_side = grid_side
        n_cells = grid_side * grid_side

        self.retina: Optional[BiologicalRetinaFrontEnd] = BiologicalRetinaFrontEnd() if self.use_retina else None
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.proj0 = nn.Conv2d(in_ch, d0, kernel_size=3, stride=2, padding=1, bias=True)
            self.stage0 = S2ConvStage(
                n_channels=self.c0,
                k_ticks=self.k_ticks,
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
            self.proj1 = nn.Conv2d(fuse_ch, d1, kernel_size=3, stride=2, padding=1, bias=True)
            self.stage1 = S2ConvStage(
                n_channels=self.c1,
                k_ticks=self.k_ticks,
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
                k_ticks=self.k_ticks,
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

        feat_dim = 3 * d1  # 108 default
        self.readout = nn.Linear(feat_dim, len(VISION_CLASSES), bias=True)
        self.depth_head = nn.Linear(feat_dim, 1, bias=True)
        self.door_color_head = nn.Linear(feat_dim, 1, bias=True)
        self.door_locked_head = nn.Linear(feat_dim, 1, bias=True)
        self.switch_locked_head = nn.Linear(feat_dim, 1, bias=True)
        self.loc_head = nn.Conv2d(d1, len(VISION_CLASSES), kernel_size=1, bias=True)

        g_lin = torch.linspace(-1.0, 1.0, grid_side, dtype=torch.float32)
        gy, gx = torch.meshgrid(g_lin, g_lin, indexing="ij")
        self.register_buffer("grid_x", gx.contiguous().view(1, 1, n_cells))
        self.register_buffer("grid_y", gy.contiguous().view(1, 1, n_cells))
        with torch.no_grad():
            self.readout.weight.normal_(0.0, 0.04)
            self.readout.bias.fill_(-0.5)
            self.depth_head.weight.zero_()
            self.depth_head.bias.zero_()
            self.door_color_head.weight.zero_()
            self.door_color_head.bias.zero_()
            self.door_locked_head.weight.zero_()
            self.door_locked_head.bias.fill_(0.5)
            self.switch_locked_head.weight.zero_()
            self.switch_locked_head.bias.fill_(0.5)
            self.loc_head.weight.normal_(0.0, 0.05)
            self.loc_head.bias.zero_()

    def fold_triplet_scale_gauge(self) -> None:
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

    def infer_fast(
        self,
        eye_left: Tensor,
        eye_right: Tensor,
        *,
        prev_log_lum_l: Optional[Tensor] = None,
        prev_log_lum_r: Optional[Tensor] = None,
        k_override: Optional[int] = None,
    ) -> Dict[str, object]:
        return self.forward(
            eye_left,
            eye_right,
            prev_log_lum_l=prev_log_lum_l,
            prev_log_lum_r=prev_log_lum_r,
            k_override=k_override,
            return_intermediates=False,
        )

    def forward(
        self,
        eye_left: Tensor,
        eye_right: Tensor,
        *,
        prev_log_lum_l: Optional[Tensor] = None,
        prev_log_lum_r: Optional[Tensor] = None,
        quantize: bool = False,
        k_override: Optional[int] = None,
        return_intermediates: bool = True,
    ) -> Dict[str, object]:
        qf = _q_sym_int8 if quantize else (lambda t: t)
        qs2 = _q_s2_fixed if quantize else (lambda t: t)
        B, H_in, W_in, _ = eye_left.shape
        d0 = self.c0 * 3
        d1 = self.c1 * 3
        h1_s, w1_s = H_in // 2, W_in // 2
        h2_s, w2_s = h1_s // 2, w1_s // 2
        n_cells = h2_s * w2_s

        if self.retina is not None:
            lgn_l, ll_l = self.retina(eye_left, prev_log_lum=prev_log_lum_l)
            lgn_r, ll_r = self.retina(eye_right, prev_log_lum=prev_log_lum_r)
            in_cat = torch.cat([lgn_l, lgn_r], dim=0)
        else:
            in_cat = torch.cat([eye_left, eye_right], dim=0).permute(0, 3, 1, 2).contiguous()
            ll_l = ll_r = None

        p0_w = qf(_fold_conv_triplet_gauge(self.proj0.weight.detach(), self.proj0.bias.detach())[0]) if quantize else self.proj0.weight
        p0_b = _fold_conv_triplet_gauge(self.proj0.weight.detach(), self.proj0.bias.detach())[1] if quantize else self.proj0.bias
        h0 = F.conv2d(qf(in_cat) if quantize else in_cat, p0_w, p0_b, stride=2, padding=1)
        s0_all, t0_all, eq0, fp0, wk0_all = self.stage0(_norm_s2_bc3hw(h0), quantize=quantize, k_override=k_override)
        s0_l, s0_r = s0_all[:B], s0_all[B:]
        t0_ps = 0.5 * (t0_all[:B] + t0_all[B:])

        # 3-tap horizontal Panum fusional stencil: delta in {-1, 0, +1}
        m0 = 0.5 * (s0_l + s0_r)
        st_m1 = torch.linalg.cross(s0_l, _shift_x_replicate(s0_r, -1), dim=2)
        st_0 = torch.linalg.cross(s0_l, s0_r, dim=2)
        st_p1 = torch.linalg.cross(s0_l, _shift_x_replicate(s0_r, +1), dim=2)
        st_dot = (s0_l * s0_r).sum(dim=2)
        signed_disp = (st_p1.norm(dim=2) - st_m1.norm(dim=2)).mean(dim=(1, 2, 3))
        disparity_mag = st_0.norm(dim=2).mean(dim=(1, 2, 3))

        if quantize:
            fuse_core = torch.cat([qs2(m0), qf(st_m1), qf(st_0), qf(st_p1)], dim=1).view(B, 4 * d0, h1_s, w1_s)
            fuse0 = torch.cat([fuse_core, qs2(st_dot)], dim=1)
        else:
            fuse_core = torch.cat([m0, st_m1, st_0, st_p1], dim=1).view(B, 4 * d0, h1_s, w1_s)
            fuse0 = torch.cat([fuse_core, st_dot], dim=1)

        p1_w = qf(_fold_conv_triplet_gauge(self.proj1.weight.detach(), self.proj1.bias.detach())[0]) if quantize else self.proj1.weight
        p1_b = _fold_conv_triplet_gauge(self.proj1.weight.detach(), self.proj1.bias.detach())[1] if quantize else self.proj1.bias
        h1 = F.conv2d(fuse0, p1_w, p1_b, stride=2, padding=1)
        s1, t1_ps, eq1, fp1, _ = self.stage1(_norm_s2_bc3hw(h1), quantize=quantize, k_override=k_override)
        s1_nchw = s1.view(B, d1, h2_s, w2_s)

        if quantize:
            p2dw_eq, p2pw_eq = _equalize_dw_pw_pair(self.proj2_dw.weight.detach(), self.proj2_pw.weight.detach())
            p2pw_wf, p2pw_bf = _fold_conv_triplet_gauge(p2pw_eq, self.proj2_pw.bias.detach())
            p2dw_w, p2pw_w, p2pw_b = qf(p2dw_eq), qf(p2pw_wf), p2pw_bf
        else:
            p2dw_w, p2pw_w, p2pw_b = self.proj2_dw.weight, self.proj2_pw.weight, self.proj2_pw.bias
        h2_d = F.conv2d(qs2(s1_nchw), p2dw_w, padding=1, groups=d1)
        h2 = F.conv2d(qf(h2_d) if quantize else h2_d, p2pw_w, p2pw_b)
        s2, t2_ps, eq2, fp2, _ = self.stage2(_norm_s2_bc3hw(h2), quantize=quantize, k_override=k_override)
        s2_nchw = s2.view(B, d1, h2_s, w2_s)

        feat = qs2(torch.cat([s2_nchw.mean(dim=(2, 3)), s2_nchw.amax(dim=(2, 3)), -s2_nchw.amin(dim=(2, 3))], dim=-1))
        lw = qf(self.loc_head.weight.detach()) if quantize else self.loc_head.weight
        lb = self.loc_head.bias.detach() if quantize else self.loc_head.bias
        loc_logits = F.conv2d(qs2(s2_nchw), lw, lb).view(B, len(VISION_CLASSES), n_cells)
        loc_probs = torch.softmax(loc_logits, dim=-1)
        bx = (loc_probs * self.grid_x).sum(dim=-1)
        by = (loc_probs * self.grid_y).sum(dim=-1)
        bearing_xy = torch.stack([bx, by], dim=-1)

        rw = qf(self.readout.weight.detach()) if quantize else self.readout.weight
        rb = self.readout.bias.detach() if quantize else self.readout.bias
        dw = qf(self.depth_head.weight.detach()) if quantize else self.depth_head.weight
        db = self.depth_head.bias.detach() if quantize else self.depth_head.bias
        dcw = qf(self.door_color_head.weight.detach()) if quantize else self.door_color_head.weight
        dcb = self.door_color_head.bias.detach() if quantize else self.door_color_head.bias
        dlw = qf(self.door_locked_head.weight.detach()) if quantize else self.door_locked_head.weight
        dlb = self.door_locked_head.bias.detach() if quantize else self.door_locked_head.bias
        slw = qf(self.switch_locked_head.weight.detach()) if quantize else self.switch_locked_head.weight
        slb = self.switch_locked_head.bias.detach() if quantize else self.switch_locked_head.bias

        out: Dict[str, object] = {
            "logits": F.linear(feat, rw, rb),
            "depth_pred": F.linear(feat, dw, db).squeeze(-1),
            "bearing_xy": bearing_xy,
            "door_color_logit": F.linear(feat, dcw, dcb).squeeze(-1),
            "door_locked_logit": F.linear(feat, dlw, dlb).squeeze(-1),
            "switch_locked_logit": F.linear(feat, slw, slb).squeeze(-1),
            "disparity": disparity_mag,
            "signed_disparity": signed_disp,
            "glial_ps": (t0_ps + t1_ps + t2_ps) / 3.0,
            "wk_edef_ps": 0.5 * (wk0_all[:B] + wk0_all[B:]),
            "log_lum_l": ll_l,
            "log_lum_r": ll_r,
            "eq_loss": (eq0 + eq1 + eq2) / 3.0,
            "fp_loss": (fp0 + fp1 + fp2) / 3.0,
        }
        if return_intermediates:
            out["s0_l"] = s0_l
            out["s0_r"] = s0_r
            out["s1"] = s1
            out["s2"] = s2
            out["hiddens"] = [s0_all, s1, s2]
            out["feat"] = feat
        return out


__all__ = [
    "make_sinh_foveation_grid",
    "foveate_rgb",
    "BiologicalRetinaFrontEnd",
    "axis_angle_quat",
    "ActiveOculomotorController",
    "BinocularS2VisualCortex3D",
]
