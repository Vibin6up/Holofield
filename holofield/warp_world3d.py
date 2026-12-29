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
"""Phase 2B hybrid NVIDIA Warp batched 3D stereo raycaster & kinematics.

Features:
  - `@wp.kernel` batched 3D stereo raycaster (`B = 1..4,096` rooms, `N_dyn <= 16`
    analytical primitives: SPHERE, BOX, CYLINDER, SLATTED_FENCE, RAMP, PARTNER_HEAD).
  - Hyperbolic-sine foveation ray grid + SU(2) eye-head-body quaternion chain
    aligned with `ActiveOculomotorController`.
  - 1 hard shadow ray + Lambertian + procedural 3D textures + Planckian
    `2200K-7500K` Von Kries illuminant RGB multiplier.
  - Exact PyTorch CPU fallback when running on CPU or without Warp CUDA.
  - `StrictPixelProxy` isolation: pixel-only agents receive RGB eyes, drives, and
    proprioceptive velocity only — never symbolic primitive coordinates or depth.
"""

from __future__ import annotations

import math
import time
from typing import Dict, Optional, Sequence, Tuple

import torch
from torch import Tensor

from holofield.verify import StrictPixelProxy

try:
    import warp as wp  # type: ignore[import-untyped]

    _HAS_WARP = True
except Exception:  # pragma: no cover - optional runtime dependency fallback
    wp = None
    _HAS_WARP = False

PRIM_NONE: int = 0
PRIM_SPHERE: int = 1
PRIM_BOX: int = 2
PRIM_CYLINDER: int = 3
PRIM_SLATTED_FENCE: int = 4
PRIM_RAMP: int = 5
PRIM_PARTNER_HEAD: int = 6

MAX_PRIMS: int = 64
FLAG_SOLID: int = 1
FLAG_CLIMBABLE: int = 2
FLAG_ANIMATE: int = 4
FLAG_VISIBLE: int = 8
FLAG_EMISSIVE: int = 16

_WARP_INIT_DONE = False


def has_warp_cuda() -> bool:
    """Return True if `warp-lang` is installed and sees at least one CUDA device."""
    global _WARP_INIT_DONE
    if not _HAS_WARP or not torch.cuda.is_available():
        return False
    try:
        if not _WARP_INIT_DONE:
            wp.init()
            _WARP_INIT_DONE = True
        return wp.get_cuda_device_count() > 0
    except Exception:
        return False


def planckian_cct_rgb(kelvin: float) -> Tuple[float, float, float]:
    """Approximate linear Planckian blackbody RGB gain for CCT in [2200K, 7500K].

    Normalized so luminance is approximately 1.0, giving strong diagonal Von Kries
    gains across warm tungsten (2200K) vs cool daylight (7500K).
    """
    t = max(1000.0, min(15000.0, float(kelvin))) / 100.0
    if t <= 66.0:
        r = 1.0
        g = max(0.0, min(1.0, (99.4708025861 * math.log(t) - 161.1195681661) / 255.0))
        if t <= 19.0:
            b = 0.0
        else:
            b = max(0.0, min(1.0, (138.5177312231 * math.log(t - 10.0) - 305.0447927307) / 255.0))
    else:
        r = max(0.0, min(1.0, 329.698727446 * ((t - 60.0) ** -0.1332047592) / 255.0))
        g = max(0.0, min(1.0, 288.1221695283 * ((t - 60.0) ** -0.0755148492) / 255.0))
        b = 1.0
    lum = max(1e-4, 0.299 * r + 0.587 * g + 0.114 * b)
    return (r / lum, g / lum, b / lum)


if _HAS_WARP:

    @wp.func
    def _wp_sinh(x: float) -> float:
        ex = wp.exp(x)
        return 0.5 * (ex - 1.0 / ex)

    @wp.func
    def _wp_qmul(
        aw: float, ax: float, ay: float, az: float,
        bw: float, bx: float, by: float, bz: float,
    ) -> wp.vec4:
        return wp.vec4(
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        )

    @wp.func
    def _wp_qrot(qw: float, qx: float, qy: float, qz: float, v: wp.vec3) -> wp.vec3:
        # Rotate v by unit quaternion (w, x, y, z)
        qvec = wp.vec3(qx, qy, qz)
        t = 2.0 * wp.cross(qvec, v)
        return v + qw * t + wp.cross(qvec, t)

    @wp.func
    def _wp_hit_sphere(
        ro: wp.vec3, rd: wp.vec3, c: wp.vec3, r: float
    ) -> wp.vec4:
        # Returns (t, nx, ny, nz) with t < 0 if miss
        oc = ro - c
        b = wp.dot(oc, rd)
        disc = b * b - (wp.dot(oc, oc) - r * r)
        if disc < 0.0:
            return wp.vec4(-1.0, 0.0, 1.0, 0.0)
        sq = wp.sqrt(disc)
        t = -b - sq
        if t < 0.01:
            t = -b + sq
        if t < 0.01:
            return wp.vec4(-1.0, 0.0, 1.0, 0.0)
        p = ro + rd * t
        n = wp.normalize(p - c)
        return wp.vec4(t, n[0], n[1], n[2])

    @wp.func
    def _wp_hit_aabb(
        ro: wp.vec3, rd: wp.vec3, c: wp.vec3, he: wp.vec3
    ) -> wp.vec4:
        bmin = c - he
        bmax = c + he
        inv_x = 1.0 / (rd[0] + wp.where(wp.abs(rd[0]) < 1.0e-7, 1.0e-7, 0.0))
        inv_y = 1.0 / (rd[1] + wp.where(wp.abs(rd[1]) < 1.0e-7, 1.0e-7, 0.0))
        inv_z = 1.0 / (rd[2] + wp.where(wp.abs(rd[2]) < 1.0e-7, 1.0e-7, 0.0))
        tx1 = (bmin[0] - ro[0]) * inv_x
        tx2 = (bmax[0] - ro[0]) * inv_x
        ty1 = (bmin[1] - ro[1]) * inv_y
        ty2 = (bmax[1] - ro[1]) * inv_y
        tz1 = (bmin[2] - ro[2]) * inv_z
        tz2 = (bmax[2] - ro[2]) * inv_z
        tmin_x = wp.min(tx1, tx2)
        tmax_x = wp.max(tx1, tx2)
        tmin_y = wp.min(ty1, ty2)
        tmax_y = wp.max(ty1, ty2)
        tmin_z = wp.min(tz1, tz2)
        tmax_z = wp.max(tz1, tz2)
        t_enter = wp.max(wp.max(tmin_x, tmin_y), tmin_z)
        t_exit = wp.min(wp.min(tmax_x, tmax_y), tmax_z)
        if t_exit < wp.max(t_enter, 0.01) or t_enter < 0.01:
            return wp.vec4(-1.0, 0.0, 1.0, 0.0)
        nx = float(0.0)
        ny = float(0.0)
        nz = float(0.0)
        if t_enter == tmin_x:
            nx = wp.where(rd[0] > 0.0, -1.0, 1.0)
        elif t_enter == tmin_y:
            ny = wp.where(rd[1] > 0.0, -1.0, 1.0)
        else:
            nz = wp.where(rd[2] > 0.0, -1.0, 1.0)
        return wp.vec4(t_enter, nx, ny, nz)

    @wp.func
    def _wp_hit_cylinder_y(
        ro: wp.vec3, rd: wp.vec3, c: wp.vec3, radius: float, hh: float
    ) -> wp.vec4:
        ox = ro[0] - c[0]
        oz = ro[2] - c[2]
        a = rd[0] * rd[0] + rd[2] * rd[2]
        best_t = float(1.0e20)
        bnx = float(0.0)
        bny = float(1.0)
        bnz = float(0.0)
        if a > 1.0e-8:
            b = ox * rd[0] + oz * rd[2]
            cc = ox * ox + oz * oz - radius * radius
            disc = b * b - a * cc
            if disc >= 0.0:
                sq = wp.sqrt(disc)
                t0 = (-b - sq) / a
                if t0 > 0.01 and t0 < best_t:
                    py = ro[1] + rd[1] * t0
                    if wp.abs(py - c[1]) <= hh:
                        best_t = t0
                        bnx = (ox + rd[0] * t0) / radius
                        bny = 0.0
                        bnz = (oz + rd[2] * t0) / radius
        if wp.abs(rd[1]) > 1.0e-7:
            t_top = (c[1] + hh - ro[1]) / rd[1]
            if t_top > 0.01 and t_top < best_t:
                px = ro[0] + rd[0] * t_top - c[0]
                pz = ro[2] + rd[2] * t_top - c[2]
                if px * px + pz * pz <= radius * radius:
                    best_t = t_top
                    bnx = 0.0
                    bny = 1.0
                    bnz = 0.0
        if best_t > 1.0e10:
            return wp.vec4(-1.0, 0.0, 1.0, 0.0)
        return wp.vec4(best_t, bnx, bny, bnz)

    @wp.func
    def _wp_hit_slatted_fence(
        ro: wp.vec3, rd: wp.vec3, c: wp.vec3, he: wp.vec3, slat_period: float
    ) -> wp.vec4:
        # Test up to 7 vertical slats along X (oriented across Z)
        n_slats = 7
        period = wp.where(slat_period > 0.05, slat_period, (2.0 * he[0]) / float(n_slats))
        slat_hw = 0.24 * period
        best_t = float(1.0e20)
        bnx = float(0.0)
        bny = float(1.0)
        bnz = float(0.0)
        x_start = c[0] - he[0] + 0.5 * period
        for i in range(n_slats):
            sx = x_start + float(i) * period
            if sx <= c[0] + he[0] + 0.01:
                h = _wp_hit_aabb(ro, rd, wp.vec3(sx, c[1], c[2]), wp.vec3(slat_hw, he[1], he[2]))
                if h[0] > 0.01 and h[0] < best_t:
                    best_t = h[0]
                    bnx = h[1]
                    bny = h[2]
                    bnz = h[3]
        if best_t > 1.0e10:
            return wp.vec4(-1.0, 0.0, 1.0, 0.0)
        return wp.vec4(best_t, bnx, bny, bnz)

    @wp.func
    def _wp_hit_prim(
        ro: wp.vec3,
        rd: wp.vec3,
        prim_data: wp.array3d(dtype=float),
        b: int,
        p: int,
        ignore_group: int,
    ) -> wp.vec4:
        kind = int(prim_data[b, p, 0] + 0.5)
        if kind == 0:
            return wp.vec4(-1.0, 0.0, 1.0, 0.0)
        flags = int(prim_data[b, p, 11] + 0.5)
        if (flags & 8) == 0:
            return wp.vec4(-1.0, 0.0, 1.0, 0.0)
        if ignore_group > 0 and int(prim_data[b, p, 15] + 0.5) == ignore_group:
            return wp.vec4(-1.0, 0.0, 1.0, 0.0)
        c = wp.vec3(prim_data[b, p, 1], prim_data[b, p, 2], prim_data[b, p, 3])
        he = wp.vec3(prim_data[b, p, 4], prim_data[b, p, 5], prim_data[b, p, 6])
        if kind == 1 or kind == 6:
            return _wp_hit_sphere(ro, rd, c, he[0])
        if kind == 2 or kind == 5:
            return _wp_hit_aabb(ro, rd, c, he)
        if kind == 3:
            return _wp_hit_cylinder_y(ro, rd, c, he[0], he[1])
        if kind == 4:
            return _wp_hit_slatted_fence(ro, rd, c, he, prim_data[b, p, 14])
        return wp.vec4(-1.0, 0.0, 1.0, 0.0)

    @wp.kernel
    def render_stereo_3d_warp_kernel(
        prim_data: wp.array3d(dtype=float),
        lights: wp.array2d(dtype=float),
        agent_state: wp.array2d(dtype=float),
        out_rgb: wp.array(dtype=float),
        out_depth: wp.array(dtype=float),
        B: int,
        H: int,
        W: int,
        gamma_fov: float,
        tan_half_fov: float,
        eye_baseline: float,
        room_h: float,
        ignore_group: int,
    ):
        tid = wp.tid()
        hw = H * W
        b = tid // (2 * hw)
        rem = tid - b * (2 * hw)
        eye = rem // hw
        pix = rem - eye * hw
        iy = pix // W
        ix = pix - iy * W
        if b >= B:
            return

        # Sinh foveated normalized screen coordinates in [-1, 1]
        xi_x = (2.0 * (float(ix) + 0.5) / float(W)) - 1.0
        xi_y = (2.0 * (float(iy) + 0.5) / float(H)) - 1.0
        if gamma_fov > 1.0e-4:
            inv_s = 1.0 / _wp_sinh(gamma_fov)
            u = _wp_sinh(gamma_fov * xi_x) * inv_s
            v = _wp_sinh(gamma_fov * xi_y) * inv_s
        else:
            u = xi_x
            v = xi_y

        px = agent_state[b, 0]
        py = agent_state[b, 1]
        pz = agent_state[b, 2]
        yaw = agent_state[b, 6]
        pitch = agent_state[b, 7]
        verg = agent_state[b, 8]
        bqx = agent_state[b, 9]
        bqy = agent_state[b, 10]
        bqz = agent_state[b, 11]
        bqw = agent_state[b, 12]
        room_hw = agent_state[b, 13]
        room_hd = agent_state[b, 14]

        # Build SU(2) eye-head-body quaternion chain matching ActiveOculomotorController
        hy = 0.5 * yaw
        hp = 0.5 * pitch
        hv = wp.where(eye == 0, 0.5 * verg, -0.5 * verg)
        q_head = _wp_qmul(wp.cos(hy), 0.0, wp.sin(hy), 0.0, wp.cos(hp), wp.sin(hp), 0.0, 0.0)
        q_bh = _wp_qmul(bqw, bqx, bqy, bqz, q_head[0], q_head[1], q_head[2], q_head[3])
        q_eye = _wp_qmul(q_bh[0], q_bh[1], q_bh[2], q_bh[3], wp.cos(hv), 0.0, wp.sin(hv), 0.0)
        eye_off_local = wp.vec3(wp.where(eye == 0, -0.5 * eye_baseline, 0.5 * eye_baseline), 0.0, 0.0)
        eye_off = _wp_qrot(q_bh[0], q_bh[1], q_bh[2], q_bh[3], eye_off_local)
        ro = wp.vec3(px, py, pz) + eye_off

        ray_local = wp.normalize(wp.vec3(u * tan_half_fov, -v * tan_half_fov, 1.0))
        rd = wp.normalize(_wp_qrot(q_eye[0], q_eye[1], q_eye[2], q_eye[3], ray_local))

        # Room envelope intersection (floor, ceiling, 4 walls)
        best_t = float(1.0e20)
        bnx = float(0.0)
        bny = float(1.0)
        bnz = float(0.0)
        hit_kind = int(0)
        hit_p = int(-1)
        alb_r = float(0.35)
        alb_g = float(0.37)
        alb_b = float(0.40)
        tex_id = int(0)
        emissive = int(0)

        if rd[1] < -1.0e-5:
            tf = (0.0 - ro[1]) / rd[1]
            if tf > 0.01 and tf < best_t:
                best_t = tf
                bnx = 0.0
                bny = 1.0
                bnz = 0.0
                hit_kind = 100  # floor
                tex_id = 1
                alb_r = 0.34
                alb_g = 0.36
                alb_b = 0.38
        elif rd[1] > 1.0e-5:
            tc = (room_h - ro[1]) / rd[1]
            if tc > 0.01 and tc < best_t:
                best_t = tc
                bnx = 0.0
                bny = -1.0
                bnz = 0.0
                hit_kind = 101  # ceiling
                tex_id = 0
                alb_r = 0.48
                alb_g = 0.50
                alb_b = 0.54

        if wp.abs(rd[0]) > 1.0e-5:
            tx = wp.where(rd[0] > 0.0, (room_hw - ro[0]) / rd[0], (-room_hw - ro[0]) / rd[0])
            if tx > 0.01 and tx < best_t:
                best_t = tx
                bnx = wp.where(rd[0] > 0.0, -1.0, 1.0)
                bny = 0.0
                bnz = 0.0
                hit_kind = 102
                tex_id = 3
                alb_r = 0.52
                alb_g = 0.50
                alb_b = 0.48

        if wp.abs(rd[2]) > 1.0e-5:
            tz = wp.where(rd[2] > 0.0, (room_hd - ro[2]) / rd[2], (-room_hd - ro[2]) / rd[2])
            if tz > 0.01 and tz < best_t:
                best_t = tz
                bnx = 0.0
                bny = 0.0
                bnz = wp.where(rd[2] > 0.0, -1.0, 1.0)
                hit_kind = 103
                tex_id = 3
                alb_r = 0.46
                alb_g = 0.49
                alb_b = 0.52

        # Intersect up to 32 dynamic primitives
        for p in range(64):
            h = _wp_hit_prim(ro, rd, prim_data, b, p, ignore_group)
            if h[0] > 0.01 and h[0] < best_t:
                best_t = h[0]
                bnx = h[1]
                bny = h[2]
                bnz = h[3]
                hit_p = p
                hit_kind = int(prim_data[b, p, 0] + 0.5)
                alb_r = prim_data[b, p, 7]
                alb_g = prim_data[b, p, 8]
                alb_b = prim_data[b, p, 9]
                tex_id = int(prim_data[b, p, 10] + 0.5)
                flags_p = int(prim_data[b, p, 11] + 0.5)
                emissive = flags_p & 16

        hp_pos = ro + rd * best_t
        hn = wp.vec3(bnx, bny, bnz)

        # Procedural 3D textures + crisp marmoset/partner face shader on PARTNER_HEAD
        if tex_id == 1:
            ck = (int(wp.floor(hp_pos[0] * 1.5)) + int(wp.floor(hp_pos[2] * 1.5))) & 1
            mult = wp.where(ck == 0, 0.84, 1.04)
            alb_r = alb_r * mult
            alb_g = alb_g * mult
            alb_b = alb_b * mult
        elif tex_id == 2:
            grain = 0.92 + 0.10 * wp.sin(hp_pos[1] * 18.0 + hp_pos[0] * 5.0)
            alb_r = alb_r * grain
            alb_g = alb_g * grain
            alb_b = alb_b * grain
        elif tex_id == 3:
            sp = 0.96 + 0.04 * wp.sin(hp_pos[0] * 5.0) * wp.cos(hp_pos[1] * 5.0 + hp_pos[2] * 5.0)
            alb_r = alb_r * sp
            alb_g = alb_g * sp
            alb_b = alb_b * sp
        elif tex_id == 4:
            # Banded marmoset tail rings
            ring = wp.where(wp.sin(hp_pos[1] * 36.0) > 0.0, 0.62, 1.18)
            alb_r = alb_r * ring
            alb_g = alb_g * ring
            alb_b = alb_b * ring
        elif tex_id == 5:
            # Soft two-tone agouti fur micro-grain
            fur = 0.90 + 0.10 * wp.sin(hp_pos[1] * 28.0 + hp_pos[0] * 11.0 + hp_pos[2] * 7.0)
            alb_r = alb_r * fur
            alb_g = alb_g * fur
            alb_b = alb_b * fur

        if hit_kind == 6 and hit_p >= 0:
            pc = wp.vec3(prim_data[b, hit_p, 1], prim_data[b, hit_p, 2], prim_data[b, hit_p, 3])
            pr = prim_data[b, hit_p, 4]
            pyaw = prim_data[b, hit_p, 12]
            ppitch = prim_data[b, hit_p, 13]
            ld = wp.normalize(hp_pos - pc)
            sy = wp.sin(pyaw)
            cy = wp.cos(pyaw)
            sp_p = wp.sin(ppitch)
            cp = wp.cos(ppitch)
            g_fwd = wp.vec3(sy * cp, sp_p, cy * cp)
            g_right = wp.vec3(cy, 0.0, -sy)
            g_up = wp.cross(g_fwd, g_right)
            f_ = wp.dot(ld, g_fwd)
            u_ = wp.dot(ld, g_right)
            v_ = wp.dot(ld, g_up)
            if f_ < 0.15:
                # Subtle darker crown/back-of-head for unambiguous head orientation
                alb_r = alb_r * 0.68
                alb_g = alb_g * 0.68
                alb_b = alb_b * 0.68
            elif pr > 0.01:
                if f_ > 0.65 and wp.abs(u_) < 0.13 and v_ > 0.30 and v_ < 0.52:
                    # White forehead blaze
                    alb_r = 0.96
                    alb_g = 0.95
                    alb_b = 0.92
                elif f_ > 0.72 and wp.abs(u_) < 0.11 and v_ > -0.24 and v_ < -0.06:
                    # Cute muzzle/dark nose
                    alb_r = 0.16
                    alb_g = 0.12
                    alb_b = 0.12
                elif f_ > 0.45:
                    du_l = u_ + 0.30
                    du_r = u_ - 0.30
                    dv_e = v_ - 0.14
                    d_l = wp.sqrt(du_l * du_l + dv_e * dv_e)
                    d_r = wp.sqrt(du_r * du_r + dv_e * dv_e)
                    d_eye = wp.min(d_l, d_r)
                    if d_eye < 0.12:
                        alb_r = 0.06
                        alb_g = 0.07
                        alb_b = 0.09
                    elif d_eye < 0.19:
                        alb_r = 0.95
                        alb_g = 0.95
                        alb_b = 0.93

        # 1 hard shadow ray toward primary light
        lpos = wp.vec3(lights[b, 0], lights[b, 1], lights[b, 2])
        to_l = lpos - hp_pos
        dist_l = wp.length(to_l)
        ldir = to_l / wp.max(dist_l, 1.0e-5)
        ndotl = wp.max(0.0, wp.dot(hn, ldir))
        shadow = float(1.0)
        if ndotl > 0.001 and emissive == 0:
            sro = hp_pos + hn * 0.025
            for p in range(64):
                if p != hit_p:
                    sh = _wp_hit_prim(sro, ldir, prim_data, b, p, 0)
                    if sh[0] > 0.01 and sh[0] < dist_l - 0.03:
                        shadow = 0.18
                        break

        amb = lights[b, 6]
        illum = amb + shadow * ndotl
        spec = float(0.0)
        if tex_id == 0 and emissive == 0 and ndotl > 0.0:
            hvec = wp.normalize(ldir - rd)
            spec = 0.22 * shadow * wp.pow(wp.max(0.0, wp.dot(hn, hvec)), 24.0)
        if emissive != 0:
            illum = 1.15
        out_r = wp.clamp((alb_r * illum + spec) * lights[b, 3], 0.0, 1.0)
        out_g = wp.clamp((alb_g * illum + spec) * lights[b, 4], 0.0, 1.0)
        out_b = wp.clamp((alb_b * illum + spec) * lights[b, 5], 0.0, 1.0)

        rgb_base = tid * 3
        out_rgb[rgb_base + 0] = out_r
        out_rgb[rgb_base + 1] = out_g
        out_rgb[rgb_base + 2] = out_b
        out_depth[tid] = best_t

    @wp.kernel
    def render_mono_camera_warp_kernel(
        prim_data: wp.array3d(dtype=float),
        lights: wp.array2d(dtype=float),
        out_rgb: wp.array(dtype=float),
        b: int,
        H: int,
        W: int,
        pos_x: float,
        pos_y: float,
        pos_z: float,
        yaw: float,
        pitch: float,
        gamma_fov: float,
        tan_half_fov: float,
        room_hw: float,
        room_hd: float,
        room_h: float,
        ignore_group: int,
    ):
        tid = wp.tid()
        iy = tid // W
        ix = tid - iy * W
        if iy >= H:
            return

        xi_x = (2.0 * (float(ix) + 0.5) / float(W)) - 1.0
        xi_y = (2.0 * (float(iy) + 0.5) / float(H)) - 1.0
        if gamma_fov > 1.0e-4:
            inv_s = 1.0 / _wp_sinh(gamma_fov)
            u = _wp_sinh(gamma_fov * xi_x) * inv_s
            v = _wp_sinh(gamma_fov * xi_y) * inv_s
        else:
            u = xi_x
            v = xi_y

        aspect = float(W) / wp.max(1.0, float(H))
        hy = 0.5 * yaw
        hp = 0.5 * pitch
        q_cam = _wp_qmul(wp.cos(hy), 0.0, wp.sin(hy), 0.0, wp.cos(hp), wp.sin(hp), 0.0, 0.0)
        ro = wp.vec3(pos_x, pos_y, pos_z)
        ray_local = wp.normalize(wp.vec3(u * tan_half_fov * aspect, -v * tan_half_fov, 1.0))
        rd = wp.normalize(_wp_qrot(q_cam[0], q_cam[1], q_cam[2], q_cam[3], ray_local))

        best_t = float(1.0e20)
        bnx = float(0.0)
        bny = float(1.0)
        bnz = float(0.0)
        hit_kind = int(0)
        hit_p = int(-1)
        alb_r = float(0.35)
        alb_g = float(0.37)
        alb_b = float(0.40)
        tex_id = int(0)
        emissive = int(0)

        if rd[1] < -1.0e-5:
            tf = (0.0 - ro[1]) / rd[1]
            if tf > 0.01 and tf < best_t:
                best_t = tf
                bnx = 0.0
                bny = 1.0
                bnz = 0.0
                hit_kind = 100
                tex_id = 1
                alb_r = 0.34
                alb_g = 0.36
                alb_b = 0.38
        elif rd[1] > 1.0e-5:
            tc = (room_h - ro[1]) / rd[1]
            if tc > 0.01 and tc < best_t:
                best_t = tc
                bnx = 0.0
                bny = -1.0
                bnz = 0.0
                hit_kind = 101
                tex_id = 0
                alb_r = 0.48
                alb_g = 0.50
                alb_b = 0.54

        if wp.abs(rd[0]) > 1.0e-5:
            tx = wp.where(rd[0] > 0.0, (room_hw - ro[0]) / rd[0], (-room_hw - ro[0]) / rd[0])
            if tx > 0.01 and tx < best_t:
                best_t = tx
                bnx = wp.where(rd[0] > 0.0, -1.0, 1.0)
                bny = 0.0
                bnz = 0.0
                hit_kind = 102
                tex_id = 3
                alb_r = 0.52
                alb_g = 0.50
                alb_b = 0.48

        if wp.abs(rd[2]) > 1.0e-5:
            tz = wp.where(rd[2] > 0.0, (room_hd - ro[2]) / rd[2], (-room_hd - ro[2]) / rd[2])
            if tz > 0.01 and tz < best_t:
                best_t = tz
                bnx = 0.0
                bny = 0.0
                bnz = wp.where(rd[2] > 0.0, -1.0, 1.0)
                hit_kind = 103
                tex_id = 3
                alb_r = 0.46
                alb_g = 0.49
                alb_b = 0.52

        for p in range(64):
            h = _wp_hit_prim(ro, rd, prim_data, b, p, ignore_group)
            if h[0] > 0.01 and h[0] < best_t:
                best_t = h[0]
                bnx = h[1]
                bny = h[2]
                bnz = h[3]
                hit_p = p
                hit_kind = int(prim_data[b, p, 0] + 0.5)
                alb_r = prim_data[b, p, 7]
                alb_g = prim_data[b, p, 8]
                alb_b = prim_data[b, p, 9]
                tex_id = int(prim_data[b, p, 10] + 0.5)
                flags_p = int(prim_data[b, p, 11] + 0.5)
                emissive = flags_p & 16

        hp_pos = ro + rd * best_t
        hn = wp.vec3(bnx, bny, bnz)

        if tex_id == 1:
            ck = (int(wp.floor(hp_pos[0] * 1.5)) + int(wp.floor(hp_pos[2] * 1.5))) & 1
            mult = wp.where(ck == 0, 0.84, 1.04)
            alb_r = alb_r * mult
            alb_g = alb_g * mult
            alb_b = alb_b * mult
        elif tex_id == 2:
            grain = 0.92 + 0.10 * wp.sin(hp_pos[1] * 18.0 + hp_pos[0] * 5.0)
            alb_r = alb_r * grain
            alb_g = alb_g * grain
            alb_b = alb_b * grain
        elif tex_id == 3:
            sp = 0.96 + 0.04 * wp.sin(hp_pos[0] * 5.0) * wp.cos(hp_pos[1] * 5.0 + hp_pos[2] * 5.0)
            alb_r = alb_r * sp
            alb_g = alb_g * sp
            alb_b = alb_b * sp
        elif tex_id == 4:
            ring = wp.where(wp.sin(hp_pos[1] * 36.0) > 0.0, 0.62, 1.18)
            alb_r = alb_r * ring
            alb_g = alb_g * ring
            alb_b = alb_b * ring
        elif tex_id == 5:
            fur = 0.90 + 0.10 * wp.sin(hp_pos[1] * 28.0 + hp_pos[0] * 11.0 + hp_pos[2] * 7.0)
            alb_r = alb_r * fur
            alb_g = alb_g * fur
            alb_b = alb_b * fur

        if hit_kind == 6 and hit_p >= 0:
            pc = wp.vec3(prim_data[b, hit_p, 1], prim_data[b, hit_p, 2], prim_data[b, hit_p, 3])
            pr = prim_data[b, hit_p, 4]
            pyaw = prim_data[b, hit_p, 12]
            ppitch = prim_data[b, hit_p, 13]
            ld = wp.normalize(hp_pos - pc)
            sy = wp.sin(pyaw)
            cy = wp.cos(pyaw)
            sp_p = wp.sin(ppitch)
            cp = wp.cos(ppitch)
            g_fwd = wp.vec3(sy * cp, sp_p, cy * cp)
            g_right = wp.vec3(cy, 0.0, -sy)
            g_up = wp.cross(g_fwd, g_right)
            f_ = wp.dot(ld, g_fwd)
            u_ = wp.dot(ld, g_right)
            v_ = wp.dot(ld, g_up)
            if f_ < 0.15:
                alb_r = alb_r * 0.68
                alb_g = alb_g * 0.68
                alb_b = alb_b * 0.68
            elif pr > 0.01:
                if f_ > 0.65 and wp.abs(u_) < 0.13 and v_ > 0.30 and v_ < 0.52:
                    alb_r = 0.96
                    alb_g = 0.95
                    alb_b = 0.92
                elif f_ > 0.72 and wp.abs(u_) < 0.11 and v_ > -0.24 and v_ < -0.06:
                    alb_r = 0.16
                    alb_g = 0.12
                    alb_b = 0.12
                elif f_ > 0.45:
                    du_l = u_ + 0.30
                    du_r = u_ - 0.30
                    dv_e = v_ - 0.14
                    d_l = wp.sqrt(du_l * du_l + dv_e * dv_e)
                    d_r = wp.sqrt(du_r * du_r + dv_e * dv_e)
                    d_eye = wp.min(d_l, d_r)
                    if d_eye < 0.12:
                        alb_r = 0.06
                        alb_g = 0.07
                        alb_b = 0.09
                    elif d_eye < 0.19:
                        alb_r = 0.95
                        alb_g = 0.95
                        alb_b = 0.93

        lpos = wp.vec3(lights[b, 0], lights[b, 1], lights[b, 2])
        to_l = lpos - hp_pos
        dist_l = wp.length(to_l)
        ldir = to_l / wp.max(dist_l, 1.0e-5)
        ndotl = wp.max(0.0, wp.dot(hn, ldir))
        shadow = float(1.0)
        if ndotl > 0.001 and emissive == 0:
            sro = hp_pos + hn * 0.025
            for p in range(64):
                if p != hit_p:
                    sh = _wp_hit_prim(sro, ldir, prim_data, b, p, 0)
                    if sh[0] > 0.01 and sh[0] < dist_l - 0.03:
                        shadow = 0.18
                        break

        amb = lights[b, 6]
        illum = amb + shadow * ndotl
        spec = float(0.0)
        if tex_id == 0 and emissive == 0 and ndotl > 0.0:
            hvec = wp.normalize(ldir - rd)
            spec = 0.22 * shadow * wp.pow(wp.max(0.0, wp.dot(hn, hvec)), 24.0)
        if emissive != 0:
            illum = 1.15
        rgb_base = tid * 3
        out_rgb[rgb_base + 0] = wp.clamp((alb_r * illum + spec) * lights[b, 3], 0.0, 1.0)
        out_rgb[rgb_base + 1] = wp.clamp((alb_g * illum + spec) * lights[b, 4], 0.0, 1.0)
        out_rgb[rgb_base + 2] = wp.clamp((alb_b * illum + spec) * lights[b, 5], 0.0, 1.0)

    @wp.kernel
    def step_3d_physics_warp_kernel(
        prim_data: wp.array3d(dtype=float),
        agent_state: wp.array2d(dtype=float),
        actions: wp.array2d(dtype=float),
        B: int,
        dt: float,
        agent_radius: float,
        eye_height: float,
    ):
        b = wp.tid()
        if b >= B:
            return
        px = agent_state[b, 0]
        py = agent_state[b, 1]
        pz = agent_state[b, 2]
        vx = agent_state[b, 3]
        vy = agent_state[b, 4]
        vz = agent_state[b, 5]
        yaw = agent_state[b, 6]
        pitch = agent_state[b, 7]
        verg = agent_state[b, 8]
        room_hw = agent_state[b, 13]
        room_hd = agent_state[b, 14]

        fwd = actions[b, 0]
        strafe = actions[b, 1]
        dyaw = actions[b, 2]
        dpitch = actions[b, 3]
        dverg = actions[b, 4]
        jump = actions[b, 5]

        yaw = yaw + dyaw
        pitch = wp.clamp(pitch + dpitch, -1.05, 1.05)
        verg = wp.clamp(verg + dverg, 0.02, 0.85)

        sy = wp.sin(yaw)
        cy = wp.cos(yaw)
        tvx = (fwd * sy + strafe * cy)
        tvz = (fwd * cy - strafe * sy)
        vx = 0.65 * vx + 0.35 * tvx
        vz = 0.65 * vz + 0.35 * tvz

        nx = wp.clamp(px + vx * dt, -room_hw + agent_radius, room_hw - agent_radius)
        nz = wp.clamp(pz + vz * dt, -room_hd + agent_radius, room_hd - agent_radius)

        # Collision sliding & ramp height query
        floor_y = float(0.0)
        for p in range(64):
            kind = int(prim_data[b, p, 0] + 0.5)
            flags = int(prim_data[b, p, 11] + 0.5)
            if kind == 0 or (flags & 8) == 0:
                continue
            cx = prim_data[b, p, 1]
            cy_p = prim_data[b, p, 2]
            cz = prim_data[b, p, 3]
            hx = prim_data[b, p, 4]
            hy_p = prim_data[b, p, 5]
            hz = prim_data[b, p, 6]
            if kind == 5 and (flags & 2) != 0:
                if wp.abs(nx - cx) <= hx and wp.abs(nz - cz) <= hz:
                    frac = wp.clamp((nz - (cz - hz)) / wp.max(2.0 * hz, 1.0e-4), 0.0, 1.0)
                    floor_y = wp.max(floor_y, frac * 2.0 * hy_p)
            elif (flags & 1) != 0:
                if kind == 1 or kind == 3 or kind == 6:
                    dx = nx - cx
                    dz = nz - cz
                    min_d = hx + agent_radius
                    d2 = dx * dx + dz * dz
                    if d2 < min_d * min_d:
                        d = wp.sqrt(wp.max(d2, 1.0e-6))
                        nx = cx + dx * (min_d / d)
                        nz = cz + dz * (min_d / d)
                else:
                    # BOX or SLATTED_FENCE solid footprint with sliding
                    ex = hx + agent_radius
                    ez = hz + agent_radius
                    dx = nx - cx
                    dz = nz - cz
                    if wp.abs(dx) < ex and wp.abs(dz) < ez:
                        px_pen = ex - wp.abs(dx)
                        pz_pen = ez - wp.abs(dz)
                        if px_pen < pz_pen:
                            nx = cx + wp.where(dx >= 0.0, ex, -ex)
                            vx = 0.0
                        else:
                            nz = cz + wp.where(dz >= 0.0, ez, -ez)
                            vz = 0.0

        target_y = floor_y + eye_height
        if py <= target_y + 0.02 and jump > 0.5:
            vy = 2.8
        vy = vy - 9.81 * dt
        py = py + vy * dt
        if py < target_y:
            py = target_y
            vy = 0.0

        agent_state[b, 0] = nx
        agent_state[b, 1] = py
        agent_state[b, 2] = nz
        agent_state[b, 3] = vx
        agent_state[b, 4] = vy
        agent_state[b, 5] = vz
        agent_state[b, 6] = yaw
        agent_state[b, 7] = pitch
        agent_state[b, 8] = verg


def _qrot_torch(q_wxyz: Tensor, v: Tensor) -> Tensor:
    """Rotate (..., 3) vector v by unit quaternion q=(w, x, y, z)."""
    w = q_wxyz[..., 0:1]
    qv = q_wxyz[..., 1:4]
    t = 2.0 * torch.linalg.cross(qv, v, dim=-1)
    return v + w * t + torch.linalg.cross(qv, t, dim=-1)


def _qmul_torch(a: Tensor, b: Tensor) -> Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dim=-1,
    )


def _hit_aabb_torch(ro: Tensor, rd: Tensor, c: Tensor, he: Tensor) -> Tuple[Tensor, Tensor]:
    bmin = c - he
    bmax = c + he
    safe_rd = torch.where(rd.abs() < 1e-7, torch.full_like(rd, 1e-7), rd)
    inv_rd = 1.0 / safe_rd
    t1 = (bmin - ro) * inv_rd
    t2 = (bmax - ro) * inv_rd
    tmin = torch.minimum(t1, t2)
    tmax = torch.maximum(t1, t2)
    t_enter = tmin.amax(dim=-1)
    t_exit = tmax.amin(dim=-1)
    hit = (t_exit >= torch.maximum(t_enter, torch.full_like(t_enter, 0.01))) & (t_enter >= 0.01)
    t_out = torch.where(hit, t_enter, torch.full_like(t_enter, 1e20))
    nx = torch.where(t_enter == tmin[..., 0], torch.where(rd[..., 0] > 0, -1.0, 1.0), 0.0)
    ny = torch.where((t_enter != tmin[..., 0]) & (t_enter == tmin[..., 1]), torch.where(rd[..., 1] > 0, -1.0, 1.0), 0.0)
    nz = torch.where((t_enter != tmin[..., 0]) & (t_enter != tmin[..., 1]), torch.where(rd[..., 2] > 0, -1.0, 1.0), 0.0)
    n_out = torch.stack([nx, ny, nz], dim=-1)
    return t_out, n_out


def _render_stereo_3d_torch(
    prim_data: Tensor,
    lights: Tensor,
    agent_state: Tensor,
    *,
    height: int = 32,
    width: int = 32,
    gamma_fov: float = 1.8,
    tan_half_fov: float = 0.72,
    eye_baseline: float = 0.065,
    room_h: float = 2.6,
    ignore_group: int = 0,
) -> Tuple[Tensor, Tensor]:
    """Exact PyTorch fallback matching `render_stereo_3d_warp_kernel`."""
    B = prim_data.shape[0]
    dev = prim_data.device
    dt = prim_data.dtype
    xi_x = torch.linspace(-1.0 + 1.0 / width, 1.0 - 1.0 / width, width, device=dev, dtype=dt)
    xi_y = torch.linspace(-1.0 + 1.0 / height, 1.0 - 1.0 / height, height, device=dev, dtype=dt)
    if gamma_fov > 1e-4:
        inv_s = 1.0 / math.sinh(gamma_fov)
        u = torch.sinh(gamma_fov * xi_x) * inv_s
        v = torch.sinh(gamma_fov * xi_y) * inv_s
    else:
        u, v = xi_x, xi_y
    gv, gu = torch.meshgrid(v, u, indexing="ij")
    ray_local = torch.stack([gu * tan_half_fov, -gv * tan_half_fov, torch.ones_like(gu)], dim=-1)
    ray_local = ray_local / ray_local.norm(dim=-1, keepdim=True).clamp_min(1e-8)  # (H, W, 3)

    out_rgb_list = []
    out_depth_list = []
    p_pos = agent_state[:, 0:3]
    yaw = agent_state[:, 6]
    pitch = agent_state[:, 7]
    verg = agent_state[:, 8]
    q_body = torch.stack([agent_state[:, 12], agent_state[:, 9], agent_state[:, 10], agent_state[:, 11]], dim=-1)
    room_hw = agent_state[:, 13:14, None]
    room_hd = agent_state[:, 14:15, None]

    hy, hp = 0.5 * yaw, 0.5 * pitch
    z0 = torch.zeros_like(hy)
    q_yaw = torch.stack([torch.cos(hy), z0, torch.sin(hy), z0], dim=-1)
    q_pitch = torch.stack([torch.cos(hp), torch.sin(hp), z0, z0], dim=-1)
    q_bh = _qmul_torch(q_body, _qmul_torch(q_yaw, q_pitch))

    for eye in (0, 1):
        hv = (0.5 if eye == 0 else -0.5) * verg
        q_v = torch.stack([torch.cos(hv), z0, torch.sin(hv), z0], dim=-1)
        q_eye = _qmul_torch(q_bh, q_v)[:, None, None, :].expand(B, height, width, 4)
        off_l = torch.tensor([-0.5 * eye_baseline if eye == 0 else 0.5 * eye_baseline, 0.0, 0.0], device=dev, dtype=dt).expand(B, 3)
        ro = (p_pos + _qrot_torch(q_bh, off_l))[:, None, None, :].expand(B, height, width, 3)
        rd = _qrot_torch(q_eye, ray_local[None].expand(B, height, width, 3))
        rd = rd / rd.norm(dim=-1, keepdim=True).clamp_min(1e-8)

        best_t = torch.full((B, height, width), 1e20, device=dev, dtype=dt)
        best_n = torch.zeros((B, height, width, 3), device=dev, dtype=dt)
        best_n[..., 1] = 1.0
        best_alb = torch.full((B, height, width, 3), 0.35, device=dev, dtype=dt)
        best_tex = torch.zeros((B, height, width), device=dev, dtype=torch.long)
        best_kind = torch.zeros((B, height, width), device=dev, dtype=torch.long)
        best_p = torch.full((B, height, width), -1, device=dev, dtype=torch.long)
        best_emissive = torch.zeros((B, height, width), device=dev, dtype=torch.bool)

        # Floor
        tf = torch.where(rd[..., 1] < -1e-5, -ro[..., 1] / rd[..., 1].clamp_max(-1e-5), torch.full_like(best_t, 1e20))
        mf = (tf > 0.01) & (tf < best_t)
        best_t = torch.where(mf, tf, best_t)
        best_n = torch.where(mf[..., None], torch.tensor([0.0, 1.0, 0.0], device=dev, dtype=dt), best_n)
        best_alb = torch.where(mf[..., None], torch.tensor([0.34, 0.36, 0.38], device=dev, dtype=dt), best_alb)
        best_tex = torch.where(mf, torch.ones_like(best_tex), best_tex)

        # Ceiling
        tc = torch.where(rd[..., 1] > 1e-5, (room_h - ro[..., 1]) / rd[..., 1].clamp_min(1e-5), torch.full_like(best_t, 1e20))
        mc = (tc > 0.01) & (tc < best_t)
        best_t = torch.where(mc, tc, best_t)
        best_n = torch.where(mc[..., None], torch.tensor([0.0, -1.0, 0.0], device=dev, dtype=dt), best_n)
        best_alb = torch.where(mc[..., None], torch.tensor([0.48, 0.50, 0.54], device=dev, dtype=dt), best_alb)
        best_tex = torch.where(mc, torch.zeros_like(best_tex), best_tex)

        # X walls
        sx = torch.where(rd[..., 0].abs() < 1e-5, torch.full_like(rd[..., 0], 1e-5), rd[..., 0])
        tx = torch.where(rd[..., 0] > 0, (room_hw - ro[..., 0]) / sx, (-room_hw - ro[..., 0]) / sx)
        mx = (rd[..., 0].abs() > 1e-5) & (tx > 0.01) & (tx < best_t)
        nx_w = torch.stack([torch.where(rd[..., 0] > 0, -1.0, 1.0), torch.zeros_like(tx), torch.zeros_like(tx)], dim=-1)
        best_t = torch.where(mx, tx, best_t)
        best_n = torch.where(mx[..., None], nx_w, best_n)
        best_alb = torch.where(mx[..., None], torch.tensor([0.52, 0.50, 0.48], device=dev, dtype=dt), best_alb)
        best_tex = torch.where(mx, torch.full_like(best_tex, 3), best_tex)

        # Z walls
        sz = torch.where(rd[..., 2].abs() < 1e-5, torch.full_like(rd[..., 2], 1e-5), rd[..., 2])
        tz = torch.where(rd[..., 2] > 0, (room_hd - ro[..., 2]) / sz, (-room_hd - ro[..., 2]) / sz)
        mz = (rd[..., 2].abs() > 1e-5) & (tz > 0.01) & (tz < best_t)
        nz_w = torch.stack([torch.zeros_like(tz), torch.zeros_like(tz), torch.where(rd[..., 2] > 0, -1.0, 1.0)], dim=-1)
        best_t = torch.where(mz, tz, best_t)
        best_n = torch.where(mz[..., None], nz_w, best_n)
        best_alb = torch.where(mz[..., None], torch.tensor([0.46, 0.49, 0.52], device=dev, dtype=dt), best_alb)
        best_tex = torch.where(mz, torch.full_like(best_tex, 3), best_tex)

        # Dynamic primitives
        for p in range(prim_data.shape[1]):
            pd = prim_data[:, p, :]
            kind = (pd[:, 0] + 0.5).long()
            flags = (pd[:, 11] + 0.5).long()
            vis = (kind > 0) & ((flags & FLAG_VISIBLE) != 0)
            if ignore_group > 0:
                grp = (pd[:, 15] + 0.5).long()
                vis = vis & (grp != int(ignore_group))
            if not bool(vis.any()):
                continue
            c = pd[:, 1:4][:, None, None, :].expand(B, height, width, 3)
            he = pd[:, 4:7][:, None, None, :].expand(B, height, width, 3)
            t_hit = torch.full_like(best_t, 1e20)
            n_hit = torch.zeros_like(best_n)
            n_hit[..., 1] = 1.0

            is_sph = ((kind == PRIM_SPHERE) | (kind == PRIM_PARTNER_HEAD)) & vis
            if bool(is_sph.any()):
                oc = ro - c
                b_ = (oc * rd).sum(dim=-1)
                r_ = he[..., 0]
                disc = b_ * b_ - ((oc * oc).sum(dim=-1) - r_ * r_)
                sq = torch.sqrt(disc.clamp_min(0.0))
                t0 = -b_ - sq
                t1 = -b_ + sq
                ts = torch.where(t0 > 0.01, t0, torch.where(t1 > 0.01, t1, torch.full_like(t0, 1e20)))
                valid = (disc >= 0.0) & is_sph[:, None, None]
                ps = ro + rd * ts[..., None]
                ns = (ps - c) / r_[..., None].clamp_min(1e-6)
                t_hit = torch.where(valid, ts, t_hit)
                n_hit = torch.where(valid[..., None], ns, n_hit)

            is_box = ((kind == PRIM_BOX) | (kind == PRIM_RAMP)) & vis
            if bool(is_box.any()):
                tb, nb = _hit_aabb_torch(ro, rd, c, he)
                valid = is_box[:, None, None]
                t_hit = torch.where(valid, tb, t_hit)
                n_hit = torch.where(valid[..., None], nb, n_hit)

            is_cyl = (kind == PRIM_CYLINDER) & vis
            if bool(is_cyl.any()):
                ox = ro[..., 0] - c[..., 0]
                oz = ro[..., 2] - c[..., 2]
                r_ = he[..., 0]
                hh = he[..., 1]
                a = rd[..., 0] ** 2 + rd[..., 2] ** 2
                bc = ox * rd[..., 0] + oz * rd[..., 2]
                cc = ox * ox + oz * oz - r_ * r_
                disc = bc * bc - a * cc
                sq = torch.sqrt(disc.clamp_min(0.0))
                t0 = (-bc - sq) / a.clamp_min(1e-8)
                py0 = ro[..., 1] + rd[..., 1] * t0
                ok_s = (a > 1e-8) & (disc >= 0.0) & (t0 > 0.01) & ((py0 - c[..., 1]).abs() <= hh)
                tcyl = torch.where(ok_s, t0, torch.full_like(t0, 1e20))
                ncyl = torch.stack([(ox + rd[..., 0] * t0) / r_.clamp_min(1e-6), torch.zeros_like(t0), (oz + rd[..., 2] * t0) / r_.clamp_min(1e-6)], dim=-1)
                valid = is_cyl[:, None, None]
                t_hit = torch.where(valid, tcyl, t_hit)
                n_hit = torch.where(valid[..., None], ncyl, n_hit)

            is_fen = (kind == PRIM_SLATTED_FENCE) & vis
            if bool(is_fen.any()):
                slat_p = pd[:, 14]
                period = torch.where(slat_p > 0.05, slat_p, (2.0 * pd[:, 4]) / 7.0)
                t_fen = torch.full_like(best_t, 1e20)
                n_fen = torch.zeros_like(best_n)
                n_fen[..., 1] = 1.0
                for si in range(7):
                    sx = (pd[:, 1] - pd[:, 4] + (si + 0.5) * period)[:, None, None]
                    sc = torch.stack([sx.expand(B, height, width), c[..., 1], c[..., 2]], dim=-1)
                    she = torch.stack([(0.24 * period)[:, None, None].expand(B, height, width), he[..., 1], he[..., 2]], dim=-1)
                    tsl, nsl = _hit_aabb_torch(ro, rd, sc, she)
                    in_span = sx <= (pd[:, 1] + pd[:, 4] + 0.01)[:, None, None]
                    better = in_span & (tsl > 0.01) & (tsl < t_fen)
                    t_fen = torch.where(better, tsl, t_fen)
                    n_fen = torch.where(better[..., None], nsl, n_fen)
                valid = is_fen[:, None, None]
                t_hit = torch.where(valid, t_fen, t_hit)
                n_hit = torch.where(valid[..., None], n_fen, n_hit)

            take = (t_hit > 0.01) & (t_hit < best_t)
            best_t = torch.where(take, t_hit, best_t)
            best_n = torch.where(take[..., None], n_hit, best_n)
            best_alb = torch.where(take[..., None], pd[:, 7:10][:, None, None, :], best_alb)
            best_tex = torch.where(take, (pd[:, 10] + 0.5).long()[:, None, None], best_tex)
            best_kind = torch.where(take, kind[:, None, None], best_kind)
            best_p = torch.where(take, torch.full_like(best_p, p), best_p)
            best_emissive = torch.where(take, ((flags & FLAG_EMISSIVE) != 0)[:, None, None], best_emissive)

        hp_pos = ro + rd * best_t[..., None]
        ck = (torch.floor(hp_pos[..., 0] * 1.5).long() + torch.floor(hp_pos[..., 2] * 1.5).long()) & 1
        m1 = torch.where(ck == 0, 0.84, 1.04)
        m2 = 0.92 + 0.10 * torch.sin(hp_pos[..., 1] * 18.0 + hp_pos[..., 0] * 5.0)
        m3 = 0.96 + 0.04 * torch.sin(hp_pos[..., 0] * 5.0) * torch.cos(hp_pos[..., 1] * 5.0 + hp_pos[..., 2] * 5.0)
        m4 = torch.where(torch.sin(hp_pos[..., 1] * 36.0) > 0.0, 0.62, 1.18)
        m5 = 0.90 + 0.10 * torch.sin(hp_pos[..., 1] * 28.0 + hp_pos[..., 0] * 11.0 + hp_pos[..., 2] * 7.0)
        tex_m = torch.where(
            best_tex == 1, m1,
            torch.where(best_tex == 2, m2,
            torch.where(best_tex == 3, m3,
            torch.where(best_tex == 4, m4,
            torch.where(best_tex == 5, m5, torch.ones_like(m1)))))
        )
        best_alb = best_alb * tex_m[..., None]

        # Crisp marmoset/partner face shader for P4 gaze cues & visual clarity
        is_ph = best_kind == PRIM_PARTNER_HEAD
        if bool(is_ph.any()):
            idx = best_p.clamp_min(0)
            p_gather = torch.gather(
                prim_data, 1, idx.view(B, -1, 1).expand(B, height * width, 16)
            ).view(B, height, width, 16)
            ld = hp_pos - p_gather[..., 1:4]
            ld = ld / ld.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            pyaw = p_gather[..., 12]
            ppitch = p_gather[..., 13]
            sy, cy = torch.sin(pyaw), torch.cos(pyaw)
            sp_p, cp = torch.sin(ppitch), torch.cos(ppitch)
            g_fwd = torch.stack([sy * cp, sp_p, cy * cp], dim=-1)
            g_right = torch.stack([cy, torch.zeros_like(cy), -sy], dim=-1)
            g_up = torch.linalg.cross(g_fwd, g_right, dim=-1)
            f_ = (ld * g_fwd).sum(dim=-1)
            u_ = (ld * g_right).sum(dim=-1)
            v_ = (ld * g_up).sum(dim=-1)
            back = is_ph & (f_ < 0.15)
            best_alb = torch.where(back[..., None], best_alb * 0.68, best_alb)
            front = is_ph & (~back)
            blaze = front & (f_ > 0.65) & (u_.abs() < 0.13) & (v_ > 0.30) & (v_ < 0.52)
            nose = front & (f_ > 0.72) & (u_.abs() < 0.11) & (v_ > -0.24) & (v_ < -0.06)
            d_l = torch.sqrt((u_ + 0.30) ** 2 + (v_ - 0.14) ** 2)
            d_r = torch.sqrt((u_ - 0.30) ** 2 + (v_ - 0.14) ** 2)
            d_eye = torch.minimum(d_l, d_r)
            sclera = front & (f_ > 0.45) & (d_eye < 0.19) & (~blaze) & (~nose)
            pupil = front & (f_ > 0.45) & (d_eye < 0.12) & (~blaze) & (~nose)
            best_alb = torch.where(blaze[..., None], torch.tensor([0.96, 0.95, 0.92], device=dev, dtype=dt), best_alb)
            best_alb = torch.where(nose[..., None], torch.tensor([0.16, 0.12, 0.12], device=dev, dtype=dt), best_alb)
            best_alb = torch.where(sclera[..., None], torch.tensor([0.95, 0.95, 0.93], device=dev, dtype=dt), best_alb)
            best_alb = torch.where(pupil[..., None], torch.tensor([0.06, 0.07, 0.09], device=dev, dtype=dt), best_alb)

        # Lambertian + 1 hard shadow ray (CPU fallback checks sphere/box occlusion)
        lpos = lights[:, 0:3][:, None, None, :]
        to_l = lpos - hp_pos
        dist_l = to_l.norm(dim=-1).clamp_min(1e-5)
        ldir = to_l / dist_l[..., None]
        ndotl = (best_n * ldir).sum(dim=-1).clamp_min(0.0)
        shadow = torch.ones_like(best_t)
        sro = hp_pos + best_n * 0.025
        for p in range(prim_data.shape[1]):
            pd = prim_data[:, p, :]
            kind = (pd[:, 0] + 0.5).long()
            flags = (pd[:, 11] + 0.5).long()
            vis = (kind > 0) & ((flags & FLAG_VISIBLE) != 0)
            if ignore_group > 0:
                grp = (pd[:, 15] + 0.5).long()
                vis = vis & (grp != int(ignore_group))
            if not bool(vis.any()):
                continue
            not_self = (best_p != p) & vis[:, None, None]
            c = pd[:, 1:4][:, None, None, :].expand(B, height, width, 3)
            he = pd[:, 4:7][:, None, None, :].expand(B, height, width, 3)
            is_s = (kind == PRIM_SPHERE) | (kind == PRIM_PARTNER_HEAD)
            if bool(is_s.any()):
                oc = sro - c
                b_ = (oc * ldir).sum(dim=-1)
                r_ = he[..., 0]
                disc = b_ * b_ - ((oc * oc).sum(dim=-1) - r_ * r_)
                ts = -b_ - torch.sqrt(disc.clamp_min(0.0))
                occ = not_self & is_s[:, None, None] & (disc >= 0.0) & (ts > 0.01) & (ts < dist_l - 0.03)
                shadow = torch.where(occ, torch.full_like(shadow, 0.18), shadow)
            is_b = (kind == PRIM_BOX) | (kind == PRIM_RAMP)
            if bool(is_b.any()):
                tb, _ = _hit_aabb_torch(sro, ldir, c, he)
                occ = not_self & is_b[:, None, None] & (tb > 0.01) & (tb < dist_l - 0.03)
                shadow = torch.where(occ, torch.full_like(shadow, 0.18), shadow)
            is_c = kind == PRIM_CYLINDER
            if bool(is_c.any()):
                ox = sro[..., 0] - c[..., 0]
                oz = sro[..., 2] - c[..., 2]
                r_ = he[..., 0]
                hh = he[..., 1]
                a_ = ldir[..., 0] ** 2 + ldir[..., 2] ** 2
                b_ = ox * ldir[..., 0] + oz * ldir[..., 2]
                cc_ = ox * ox + oz * oz - r_ * r_
                disc = b_ * b_ - a_ * cc_
                tc0 = (-b_ - torch.sqrt(disc.clamp_min(0.0))) / a_.clamp_min(1e-8)
                py0 = sro[..., 1] + ldir[..., 1] * tc0
                hit_side = (a_ > 1e-8) & (disc >= 0.0) & (tc0 > 0.01) & (tc0 < dist_l - 0.03) & ((py0 - c[..., 1]).abs() <= hh)
                t_top = (c[..., 1] + hh - sro[..., 1]) / torch.where(ldir[..., 1].abs() < 1e-7, torch.full_like(ldir[..., 1], 1e-7), ldir[..., 1])
                pxt = sro[..., 0] + ldir[..., 0] * t_top - c[..., 0]
                pzt = sro[..., 2] + ldir[..., 2] * t_top - c[..., 2]
                hit_top = (ldir[..., 1].abs() > 1e-7) & (t_top > 0.01) & (t_top < dist_l - 0.03) & (pxt * pxt + pzt * pzt <= r_ * r_)
                occ = not_self & is_c[:, None, None] & (hit_side | hit_top)
                shadow = torch.where(occ, torch.full_like(shadow, 0.18), shadow)
            is_f = kind == PRIM_SLATTED_FENCE
            if bool(is_f.any()):
                slat_p = pd[:, 14]
                period = torch.where(slat_p > 0.05, slat_p, (2.0 * pd[:, 4]) / 7.0)
                hit_f = torch.zeros_like(shadow, dtype=torch.bool)
                for si in range(7):
                    sx = (pd[:, 1] - pd[:, 4] + (si + 0.5) * period)[:, None, None]
                    sc = torch.stack([sx.expand(B, height, width), c[..., 1], c[..., 2]], dim=-1)
                    she = torch.stack([(0.24 * period)[:, None, None].expand(B, height, width), he[..., 1], he[..., 2]], dim=-1)
                    tsl, _ = _hit_aabb_torch(sro, ldir, sc, she)
                    in_span = sx <= (pd[:, 1] + pd[:, 4] + 0.01)[:, None, None]
                    hit_f = hit_f | (in_span & (tsl > 0.01) & (tsl < dist_l - 0.03))
                occ = not_self & is_f[:, None, None] & hit_f
                shadow = torch.where(occ, torch.full_like(shadow, 0.18), shadow)

        amb = lights[:, 6][:, None, None]
        illum = torch.where(best_emissive, torch.full_like(ndotl, 1.15), amb + shadow * ndotl)
        hvec = ldir - rd
        hvec = hvec / hvec.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        spec = torch.where(
            (best_tex == 0) & (~best_emissive) & (ndotl > 0.0),
            0.22 * shadow * (best_n * hvec).sum(dim=-1).clamp_min(0.0).pow(24.0),
            torch.zeros_like(ndotl),
        )
        lrgb = lights[:, 3:6][:, None, None, :]
        rgb = ((best_alb * illum[..., None] + spec[..., None]) * lrgb).clamp(0.0, 1.0)
        out_rgb_list.append(rgb)
        out_depth_list.append(best_t)

    return torch.stack(out_rgb_list, dim=1).contiguous(), torch.stack(out_depth_list, dim=1).contiguous()


def _step_3d_physics_torch(
    prim_data: Tensor,
    agent_state: Tensor,
    actions: Tensor,
    *,
    dt: float = 0.05,
    agent_radius: float = 0.22,
    eye_height: float = 0.45,
) -> None:
    """In-place PyTorch CPU/GPU physics fallback matching `step_3d_physics_warp_kernel`."""
    px, py, pz = agent_state[:, 0], agent_state[:, 1], agent_state[:, 2]
    vx, vy, vz = agent_state[:, 3], agent_state[:, 4], agent_state[:, 5]
    yaw, pitch, verg = agent_state[:, 6], agent_state[:, 7], agent_state[:, 8]
    room_hw, room_hd = agent_state[:, 13], agent_state[:, 14]

    fwd, strafe = actions[:, 0], actions[:, 1]
    yaw = yaw + actions[:, 2]
    pitch = (pitch + actions[:, 3]).clamp(-1.05, 1.05)
    verg = (verg + actions[:, 4]).clamp(0.02, 0.85)
    jump = actions[:, 5]

    sy, cy = torch.sin(yaw), torch.cos(yaw)
    tvx = fwd * sy + strafe * cy
    tvz = fwd * cy - strafe * sy
    vx = 0.65 * vx + 0.35 * tvx
    vz = 0.65 * vz + 0.35 * tvz
    nx = torch.clamp(px + vx * dt, -room_hw + agent_radius, room_hw - agent_radius)
    nz = torch.clamp(pz + vz * dt, -room_hd + agent_radius, room_hd - agent_radius)

    floor_y = torch.zeros_like(px)
    for p in range(prim_data.shape[1]):
        pd = prim_data[:, p, :]
        kind = (pd[:, 0] + 0.5).long()
        flags = (pd[:, 11] + 0.5).long()
        vis = (kind > 0) & ((flags & FLAG_VISIBLE) != 0)
        if not bool(vis.any()):
            continue
        cx, cy_p, cz = pd[:, 1], pd[:, 2], pd[:, 3]
        hx, hy_p, hz = pd[:, 4], pd[:, 5], pd[:, 6]
        is_ramp = vis & (kind == PRIM_RAMP) & ((flags & FLAG_CLIMBABLE) != 0)
        if bool(is_ramp.any()):
            on_r = is_ramp & ((nx - cx).abs() <= hx) & ((nz - cz).abs() <= hz)
            frac = ((nz - (cz - hz)) / (2.0 * hz).clamp_min(1e-4)).clamp(0.0, 1.0)
            floor_y = torch.where(on_r, torch.maximum(floor_y, frac * 2.0 * hy_p), floor_y)
        is_solid = vis & ((flags & FLAG_SOLID) != 0) & (~is_ramp)
        is_cyl = is_solid & ((kind == PRIM_SPHERE) | (kind == PRIM_CYLINDER) | (kind == PRIM_PARTNER_HEAD))
        if bool(is_cyl.any()):
            dx, dz = nx - cx, nz - cz
            min_d = hx + agent_radius
            d = torch.sqrt((dx * dx + dz * dz).clamp_min(1e-8))
            hit = is_cyl & (d < min_d)
            nx = torch.where(hit, cx + dx * (min_d / d), nx)
            nz = torch.where(hit, cz + dz * (min_d / d), nz)
        is_box = is_solid & ((kind == PRIM_BOX) | (kind == PRIM_SLATTED_FENCE))
        if bool(is_box.any()):
            ex, ez = hx + agent_radius, hz + agent_radius
            dx, dz = nx - cx, nz - cz
            hit = is_box & (dx.abs() < ex) & (dz.abs() < ez)
            px_pen = ex - dx.abs()
            pz_pen = ez - dz.abs()
            push_x = hit & (px_pen < pz_pen)
            push_z = hit & (~(px_pen < pz_pen))
            nx = torch.where(push_x, cx + torch.where(dx >= 0.0, ex, -ex), nx)
            vx = torch.where(push_x, torch.zeros_like(vx), vx)
            nz = torch.where(push_z, cz + torch.where(dz >= 0.0, ez, -ez), nz)
            vz = torch.where(push_z, torch.zeros_like(vz), vz)

    target_y = floor_y + eye_height
    vy = torch.where((py <= target_y + 0.02) & (jump > 0.5), torch.full_like(vy, 2.8), vy)
    vy = vy - 9.81 * dt
    py = py + vy * dt
    landed = py < target_y
    py = torch.where(landed, target_y, py)
    vy = torch.where(landed, torch.zeros_like(vy), vy)

    agent_state[:, 0] = nx
    agent_state[:, 1] = py
    agent_state[:, 2] = nz
    agent_state[:, 3] = vx
    agent_state[:, 4] = vy
    agent_state[:, 5] = vz
    agent_state[:, 6] = yaw
    agent_state[:, 7] = pitch
    agent_state[:, 8] = verg


class WarpWorld3D:
    """Hybrid NVIDIA Warp batched 3D stereo world with exact PyTorch CPU fallback."""

    def __init__(
        self,
        batch_size: int = 1,
        height: int = 32,
        width: int = 32,
        gamma_fov: float = 1.8,
        tan_half_fov: float = 0.72,
        eye_baseline: float = 0.065,
        room_half_w: float = 3.0,
        room_half_d: float = 3.0,
        room_h: float = 2.6,
        eye_height: float = 0.45,
        device: torch.device | str = "cuda",
        use_warp: bool = True,
        seed: int = 202601,
    ) -> None:
        dev = torch.device(device)
        if dev.type == "cuda" and not torch.cuda.is_available():
            dev = torch.device("cpu")
        self.device = dev
        self.batch_size = int(batch_size)
        self.height = int(height)
        self.width = int(width)
        self.gamma_fov = float(gamma_fov)
        self.tan_half_fov = float(tan_half_fov)
        self.eye_baseline = float(eye_baseline)
        self.room_half_w = float(room_half_w)
        self.room_half_d = float(room_half_d)
        self.room_h = float(room_h)
        self.eye_height = float(eye_height)
        self.use_warp = bool(use_warp and dev.type == "cuda" and has_warp_cuda())
        self._wp_dev = f"cuda:{dev.index or 0}" if self.use_warp else "cpu"

        self.prim_data = torch.zeros((self.batch_size, MAX_PRIMS, 16), device=dev, dtype=torch.float32)
        self.lights = torch.zeros((self.batch_size, 8), device=dev, dtype=torch.float32)
        self.agent_state = torch.zeros((self.batch_size, 16), device=dev, dtype=torch.float32)
        self._rgb_buf = torch.zeros((self.batch_size, 2, self.height, self.width, 3), device=dev, dtype=torch.float32)
        self._depth_buf = torch.zeros((self.batch_size, 2, self.height, self.width), device=dev, dtype=torch.float32)
        self.drives = torch.zeros((self.batch_size, 4), device=dev, dtype=torch.float32)
        self.homeostatic_drives = self.drives
        self.reset(seed=seed)

    def reset(self, seed: int = 202601) -> None:
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        self.prim_data.zero_()
        self.agent_state.zero_()
        self.agent_state[:, 1] = self.eye_height
        self.agent_state[:, 2] = -1.6
        self.agent_state[:, 8] = 0.06  # resting vergence
        self.agent_state[:, 12] = 1.0  # identity body quaternion w=1
        self.agent_state[:, 13] = self.room_half_w
        self.agent_state[:, 14] = self.room_half_d

        self.set_illuminant_cct(5500.0, light_pos=(0.8, 2.2, 0.2), ambient=0.28)

        # Default rich 3D room: red sphere, slatted fence, blue cylinder, ramp
        xs = (torch.rand((self.batch_size,), generator=g) - 0.5) * 1.6
        xs = xs.to(self.device)
        # Slot 0: red sphere (food-like visual prototype)
        self.prim_data[:, 0, 0] = PRIM_SPHERE
        self.prim_data[:, 0, 1] = xs
        self.prim_data[:, 0, 2] = 0.28
        self.prim_data[:, 0, 3] = 0.9
        self.prim_data[:, 0, 4] = 0.28
        self.prim_data[:, 0, 7] = 0.92
        self.prim_data[:, 0, 8] = 0.20
        self.prim_data[:, 0, 9] = 0.18
        self.prim_data[:, 0, 10] = 0
        self.prim_data[:, 0, 11] = FLAG_SOLID | FLAG_VISIBLE

        # Slot 1: wooden slatted fence (stereo depth test)
        self.prim_data[:, 1, 0] = PRIM_SLATTED_FENCE
        self.prim_data[:, 1, 1] = 0.0
        self.prim_data[:, 1, 2] = 0.45
        self.prim_data[:, 1, 3] = -0.35
        self.prim_data[:, 1, 4] = 0.90
        self.prim_data[:, 1, 5] = 0.45
        self.prim_data[:, 1, 6] = 0.04
        self.prim_data[:, 1, 7] = 0.62
        self.prim_data[:, 1, 8] = 0.44
        self.prim_data[:, 1, 9] = 0.26
        self.prim_data[:, 1, 10] = 2
        self.prim_data[:, 1, 11] = FLAG_SOLID | FLAG_VISIBLE
        self.prim_data[:, 1, 14] = 0.26

        # Slot 2: blue cylinder
        self.prim_data[:, 2, 0] = PRIM_CYLINDER
        self.prim_data[:, 2, 1] = 1.2
        self.prim_data[:, 2, 2] = 0.35
        self.prim_data[:, 2, 3] = 1.1
        self.prim_data[:, 2, 4] = 0.20
        self.prim_data[:, 2, 5] = 0.35
        self.prim_data[:, 2, 7] = 0.18
        self.prim_data[:, 2, 8] = 0.42
        self.prim_data[:, 2, 9] = 0.92
        self.prim_data[:, 2, 10] = 3
        self.prim_data[:, 2, 11] = FLAG_SOLID | FLAG_VISIBLE

        self.drives.fill_(0.5)

    def set_illuminant_cct(
        self,
        kelvin: float,
        light_pos: Tuple[float, float, float] = (0.8, 2.2, 0.2),
        ambient: float = 0.28,
    ) -> None:
        r, g, b = planckian_cct_rgb(kelvin)
        self.lights[:, 0] = float(light_pos[0])
        self.lights[:, 1] = float(light_pos[1])
        self.lights[:, 2] = float(light_pos[2])
        self.lights[:, 3] = float(r)
        self.lights[:, 4] = float(g)
        self.lights[:, 5] = float(b)
        self.lights[:, 6] = float(ambient)
        self.lights[:, 7] = float(kelvin)

    @property
    def proprio_vel_3d(self) -> Tensor:
        """Self-motion velocity & head rates (safe proprioception for StrictPixelProxy)."""
        return self.agent_state[:, 3:6].clone()

    def step(self, actions: Tensor, dt: float = 0.05) -> None:
        act = actions.to(device=self.device, dtype=torch.float32).contiguous()
        if act.ndim == 1:
            act = act.unsqueeze(0).expand(self.batch_size, -1).contiguous()
        if act.shape[1] < 6:
            pad = torch.zeros((self.batch_size, 6 - act.shape[1]), device=self.device, dtype=torch.float32)
            act = torch.cat([act, pad], dim=1)
        if self.use_warp:
            wp.launch(
                kernel=step_3d_physics_warp_kernel,
                dim=self.batch_size,
                inputs=[
                    wp.from_torch(self.prim_data),
                    wp.from_torch(self.agent_state),
                    wp.from_torch(act),
                    self.batch_size,
                    float(dt),
                    0.22,
                    self.eye_height,
                ],
                device=self._wp_dev,
            )
        else:
            _step_3d_physics_torch(
                self.prim_data,
                self.agent_state,
                act,
                dt=dt,
                agent_radius=0.22,
                eye_height=self.eye_height,
            )

    def _render_internal(self, ignore_group: int = 0) -> Tuple[Tensor, Tensor]:
        if self.use_warp:
            total = self.batch_size * 2 * self.height * self.width
            wp.launch(
                kernel=render_stereo_3d_warp_kernel,
                dim=total,
                inputs=[
                    wp.from_torch(self.prim_data),
                    wp.from_torch(self.lights),
                    wp.from_torch(self.agent_state),
                    wp.from_torch(self._rgb_buf.view(-1)),
                    wp.from_torch(self._depth_buf.view(-1)),
                    self.batch_size,
                    self.height,
                    self.width,
                    self.gamma_fov,
                    self.tan_half_fov,
                    self.eye_baseline,
                    self.room_h,
                    int(ignore_group),
                ],
                device=self._wp_dev,
            )
            return self._rgb_buf, self._depth_buf
        rgb, depth = _render_stereo_3d_torch(
            self.prim_data,
            self.lights,
            self.agent_state,
            height=self.height,
            width=self.width,
            gamma_fov=self.gamma_fov,
            tan_half_fov=self.tan_half_fov,
            eye_baseline=self.eye_baseline,
            room_h=self.room_h,
            ignore_group=int(ignore_group),
        )
        self._rgb_buf.copy_(rgb)
        self._depth_buf.copy_(depth)
        return self._rgb_buf, self._depth_buf

    def render_binocular(self, ignore_group: int = 0) -> Tuple[Tensor, Tensor]:
        """Return `(eye_l, eye_r)` each `(B, H, W, 3)` FP32 in [0, 1] (zero depth/oracle leak)."""
        rgb, _ = self._render_internal(ignore_group=ignore_group)
        return rgb[:, 0].contiguous(), rgb[:, 1].contiguous()

    def render_audit_depth(self, ignore_group: int = 0) -> Tuple[Tensor, Tensor]:
        """Audit-only metric depth `(depth_l, depth_r)` (blocked by `StrictPixelProxy`)."""
        _, depth = self._render_internal(ignore_group=ignore_group)
        return depth[:, 0].contiguous(), depth[:, 1].contiguous()

    def render_camera(
        self,
        pos: Tuple[float, float, float],
        yaw: float,
        pitch: float,
        *,
        width: int = 320,
        height: int = 200,
        gamma_fov: float = 0.0,
        tan_half_fov: float = 0.72,
        ignore_group: int = 0,
        room_idx: int = 0,
    ) -> Tensor:
        """Render a single `(H, W, 3)` spectator/visitor camera (outside StrictPixelProxy)."""
        H, W = int(height), int(width)
        b = int(room_idx)
        out = torch.empty((H, W, 3), device=self.device, dtype=torch.float32)
        if self.use_warp:
            wp.launch(
                kernel=render_mono_camera_warp_kernel,
                dim=H * W,
                inputs=[
                    wp.from_torch(self.prim_data),
                    wp.from_torch(self.lights),
                    wp.from_torch(out.view(-1)),
                    b,
                    H,
                    W,
                    float(pos[0]),
                    float(pos[1]),
                    float(pos[2]),
                    float(yaw),
                    float(pitch),
                    float(gamma_fov),
                    float(tan_half_fov),
                    self.room_half_w,
                    self.room_half_d,
                    self.room_h,
                    int(ignore_group),
                ],
                device=self._wp_dev,
            )
            return out

        # PyTorch CPU/fallback renderer (respects aspect ratio + ignore_group)
        dev = self.device
        dt = torch.float32
        aspect = float(W) / max(1.0, float(H))
        xi_x = torch.linspace(-1.0 + 1.0 / W, 1.0 - 1.0 / W, W, device=dev, dtype=dt)
        xi_y = torch.linspace(-1.0 + 1.0 / H, 1.0 - 1.0 / H, H, device=dev, dtype=dt)
        if gamma_fov > 1e-4:
            inv_s = 1.0 / math.sinh(gamma_fov)
            u = torch.sinh(gamma_fov * xi_x) * inv_s
            v = torch.sinh(gamma_fov * xi_y) * inv_s
        else:
            u, v = xi_x, xi_y
        gv, gu = torch.meshgrid(v, u, indexing="ij")
        ray_local = torch.stack([gu * tan_half_fov * aspect, -gv * tan_half_fov, torch.ones_like(gu)], dim=-1)
        ray_local = ray_local / ray_local.norm(dim=-1, keepdim=True).clamp_min(1e-8)

        hy, hp = 0.5 * float(yaw), 0.5 * float(pitch)
        q_yaw = torch.tensor([math.cos(hy), 0.0, math.sin(hy), 0.0], device=dev, dtype=dt)
        q_pitch = torch.tensor([math.cos(hp), math.sin(hp), 0.0, 0.0], device=dev, dtype=dt)
        q_cam = _qmul_torch(q_yaw, q_pitch).view(1, 1, 4).expand(H, W, 4)
        ro = torch.tensor(pos, device=dev, dtype=dt).view(1, 1, 3).expand(H, W, 3)
        rd = _qrot_torch(q_cam, ray_local)
        rd = rd / rd.norm(dim=-1, keepdim=True).clamp_min(1e-8)

        pd_b = self.prim_data[b : b + 1]
        lt_b = self.lights[b : b + 1]
        # Reuse stereo fallback geometry via single-eye dummy agent pose isn't aspect-aware; do concise vectorized pass
        best_t = torch.full((H, W), 1e20, device=dev, dtype=dt)
        best_n = torch.zeros((H, W, 3), device=dev, dtype=dt)
        best_n[..., 1] = 1.0
        best_alb = torch.full((H, W, 3), 0.35, device=dev, dtype=dt)
        best_tex = torch.zeros((H, W), device=dev, dtype=torch.long)
        best_kind = torch.zeros((H, W), device=dev, dtype=torch.long)
        best_p = torch.full((H, W), -1, device=dev, dtype=torch.long)
        best_emissive = torch.zeros((H, W), device=dev, dtype=torch.bool)

        tf = torch.where(rd[..., 1] < -1e-5, -ro[..., 1] / rd[..., 1].clamp_max(-1e-5), torch.full_like(best_t, 1e20))
        mf = (tf > 0.01) & (tf < best_t)
        best_t = torch.where(mf, tf, best_t)
        best_n = torch.where(mf[..., None], torch.tensor([0.0, 1.0, 0.0], device=dev, dtype=dt), best_n)
        best_alb = torch.where(mf[..., None], torch.tensor([0.34, 0.36, 0.38], device=dev, dtype=dt), best_alb)
        best_tex = torch.where(mf, torch.ones_like(best_tex), best_tex)

        tc = torch.where(rd[..., 1] > 1e-5, (self.room_h - ro[..., 1]) / rd[..., 1].clamp_min(1e-5), torch.full_like(best_t, 1e20))
        mc = (tc > 0.01) & (tc < best_t)
        best_t = torch.where(mc, tc, best_t)
        best_n = torch.where(mc[..., None], torch.tensor([0.0, -1.0, 0.0], device=dev, dtype=dt), best_n)
        best_alb = torch.where(mc[..., None], torch.tensor([0.48, 0.50, 0.54], device=dev, dtype=dt), best_alb)
        best_tex = torch.where(mc, torch.zeros_like(best_tex), best_tex)

        sx = torch.where(rd[..., 0].abs() < 1e-5, torch.full_like(rd[..., 0], 1e-5), rd[..., 0])
        tx = torch.where(rd[..., 0] > 0, (self.room_half_w - ro[..., 0]) / sx, (-self.room_half_w - ro[..., 0]) / sx)
        mx = (rd[..., 0].abs() > 1e-5) & (tx > 0.01) & (tx < best_t)
        nx_w = torch.stack([torch.where(rd[..., 0] > 0, -1.0, 1.0), torch.zeros_like(tx), torch.zeros_like(tx)], dim=-1)
        best_t = torch.where(mx, tx, best_t)
        best_n = torch.where(mx[..., None], nx_w, best_n)
        best_alb = torch.where(mx[..., None], torch.tensor([0.52, 0.50, 0.48], device=dev, dtype=dt), best_alb)
        best_tex = torch.where(mx, torch.full_like(best_tex, 3), best_tex)

        sz = torch.where(rd[..., 2].abs() < 1e-5, torch.full_like(rd[..., 2], 1e-5), rd[..., 2])
        tz = torch.where(rd[..., 2] > 0, (self.room_half_d - ro[..., 2]) / sz, (-self.room_half_d - ro[..., 2]) / sz)
        mz = (rd[..., 2].abs() > 1e-5) & (tz > 0.01) & (tz < best_t)
        nz_w = torch.stack([torch.zeros_like(tz), torch.zeros_like(tz), torch.where(rd[..., 2] > 0, -1.0, 1.0)], dim=-1)
        best_t = torch.where(mz, tz, best_t)
        best_n = torch.where(mz[..., None], nz_w, best_n)
        best_alb = torch.where(mz[..., None], torch.tensor([0.46, 0.49, 0.52], device=dev, dtype=dt), best_alb)
        best_tex = torch.where(mz, torch.full_like(best_tex, 3), best_tex)

        for p in range(pd_b.shape[1]):
            pd = pd_b[0, p]
            kind = int(pd[0].item() + 0.5)
            flags = int(pd[11].item() + 0.5)
            if kind == 0 or (flags & FLAG_VISIBLE) == 0:
                continue
            if ignore_group > 0 and int(pd[15].item() + 0.5) == int(ignore_group):
                continue
            c = pd[1:4].view(1, 1, 3).expand(H, W, 3)
            he = pd[4:7].view(1, 1, 3).expand(H, W, 3)
            t_hit = torch.full_like(best_t, 1e20)
            n_hit = torch.zeros_like(best_n)
            n_hit[..., 1] = 1.0
            if kind in (PRIM_SPHERE, PRIM_PARTNER_HEAD):
                oc = ro - c
                b_ = (oc * rd).sum(dim=-1)
                r_ = float(pd[4].item())
                disc = b_ * b_ - ((oc * oc).sum(dim=-1) - r_ * r_)
                sq = torch.sqrt(disc.clamp_min(0.0))
                t0, t1 = -b_ - sq, -b_ + sq
                ts = torch.where(t0 > 0.01, t0, torch.where(t1 > 0.01, t1, torch.full_like(t0, 1e20)))
                valid = disc >= 0.0
                ps = ro + rd * ts[..., None]
                ns = (ps - c) / max(r_, 1e-6)
                t_hit = torch.where(valid, ts, t_hit)
                n_hit = torch.where(valid[..., None], ns, n_hit)
            elif kind in (PRIM_BOX, PRIM_RAMP):
                t_hit, n_hit = _hit_aabb_torch(ro, rd, c, he)
            elif kind == PRIM_CYLINDER:
                ox, oz = ro[..., 0] - c[..., 0], ro[..., 2] - c[..., 2]
                r_, hh = float(pd[4].item()), float(pd[5].item())
                a = rd[..., 0] ** 2 + rd[..., 2] ** 2
                bc = ox * rd[..., 0] + oz * rd[..., 2]
                cc = ox * ox + oz * oz - r_ * r_
                disc = bc * bc - a * cc
                sq = torch.sqrt(disc.clamp_min(0.0))
                t0 = (-bc - sq) / a.clamp_min(1e-8)
                py0 = ro[..., 1] + rd[..., 1] * t0
                ok_s = (a > 1e-8) & (disc >= 0.0) & (t0 > 0.01) & ((py0 - c[..., 1]).abs() <= hh)
                t_hit = torch.where(ok_s, t0, t_hit)
                n_hit = torch.where(ok_s[..., None], torch.stack([(ox + rd[..., 0] * t0) / max(r_, 1e-6), torch.zeros_like(t0), (oz + rd[..., 2] * t0) / max(r_, 1e-6)], dim=-1), n_hit)
                t_top = (c[..., 1] + hh - ro[..., 1]) / torch.where(rd[..., 1].abs() < 1e-7, torch.full_like(rd[..., 1], 1e-7), rd[..., 1])
                pxt, pzt = ro[..., 0] + rd[..., 0] * t_top - c[..., 0], ro[..., 2] + rd[..., 2] * t_top - c[..., 2]
                ok_t = (rd[..., 1].abs() > 1e-7) & (t_top > 0.01) & (t_top < t_hit) & (pxt * pxt + pzt * pzt <= r_ * r_)
                t_hit = torch.where(ok_t, t_top, t_hit)
                n_hit = torch.where(ok_t[..., None], torch.tensor([0.0, 1.0, 0.0], device=dev, dtype=dt), n_hit)
            elif kind == PRIM_SLATTED_FENCE:
                sp_ = float(pd[14].item())
                period = sp_ if sp_ > 0.05 else (2.0 * float(pd[4].item())) / 7.0
                for si in range(7):
                    sx = float(pd[1].item()) - float(pd[4].item()) + (si + 0.5) * period
                    if sx <= float(pd[1].item()) + float(pd[4].item()) + 0.01:
                        sc = torch.tensor([sx, float(pd[2].item()), float(pd[3].item())], device=dev, dtype=dt).view(1, 1, 3).expand(H, W, 3)
                        she = torch.tensor([0.24 * period, float(pd[5].item()), float(pd[6].item())], device=dev, dtype=dt).view(1, 1, 3).expand(H, W, 3)
                        tsl, nsl = _hit_aabb_torch(ro, rd, sc, she)
                        better = (tsl > 0.01) & (tsl < t_hit)
                        t_hit = torch.where(better, tsl, t_hit)
                        n_hit = torch.where(better[..., None], nsl, n_hit)
            take = (t_hit > 0.01) & (t_hit < best_t)
            best_t = torch.where(take, t_hit, best_t)
            best_n = torch.where(take[..., None], n_hit, best_n)
            best_alb = torch.where(take[..., None], pd[7:10].view(1, 1, 3), best_alb)
            best_tex = torch.where(take, int(pd[10].item() + 0.5), best_tex)
            best_kind = torch.where(take, kind, best_kind)
            best_p = torch.where(take, p, best_p)
            best_emissive = torch.where(take, (flags & FLAG_EMISSIVE) != 0, best_emissive)

        hp_pos = ro + rd * best_t[..., None]
        ck = (torch.floor(hp_pos[..., 0] * 1.5).long() + torch.floor(hp_pos[..., 2] * 1.5).long()) & 1
        m1 = torch.where(ck == 0, 0.84, 1.04)
        m2 = 0.92 + 0.10 * torch.sin(hp_pos[..., 1] * 18.0 + hp_pos[..., 0] * 5.0)
        m3 = 0.96 + 0.04 * torch.sin(hp_pos[..., 0] * 5.0) * torch.cos(hp_pos[..., 1] * 5.0 + hp_pos[..., 2] * 5.0)
        m4 = torch.where(torch.sin(hp_pos[..., 1] * 36.0) > 0.0, 0.62, 1.18)
        m5 = 0.90 + 0.10 * torch.sin(hp_pos[..., 1] * 28.0 + hp_pos[..., 0] * 11.0 + hp_pos[..., 2] * 7.0)
        tex_m = torch.where(
            best_tex == 1, m1,
            torch.where(best_tex == 2, m2,
            torch.where(best_tex == 3, m3,
            torch.where(best_tex == 4, m4,
            torch.where(best_tex == 5, m5, torch.ones_like(m1)))))
        )
        best_alb = best_alb * tex_m[..., None]

        is_ph = best_kind == PRIM_PARTNER_HEAD
        if bool(is_ph.any()):
            p_g = pd_b[0][best_p.clamp_min(0)]
            ld = hp_pos - p_g[..., 1:4]
            ld = ld / ld.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            pyaw, ppitch = p_g[..., 12], p_g[..., 13]
            sy, cy = torch.sin(pyaw), torch.cos(pyaw)
            sp_p, cp = torch.sin(ppitch), torch.cos(ppitch)
            g_fwd = torch.stack([sy * cp, sp_p, cy * cp], dim=-1)
            g_right = torch.stack([cy, torch.zeros_like(cy), -sy], dim=-1)
            g_up = torch.linalg.cross(g_fwd, g_right, dim=-1)
            f_ = (ld * g_fwd).sum(dim=-1)
            u_ = (ld * g_right).sum(dim=-1)
            v_ = (ld * g_up).sum(dim=-1)
            back = is_ph & (f_ < 0.15)
            best_alb = torch.where(back[..., None], best_alb * 0.68, best_alb)
            front = is_ph & (~back)
            blaze = front & (f_ > 0.65) & (u_.abs() < 0.13) & (v_ > 0.30) & (v_ < 0.52)
            nose = front & (f_ > 0.72) & (u_.abs() < 0.11) & (v_ > -0.24) & (v_ < -0.06)
            d_l = torch.sqrt((u_ + 0.30) ** 2 + (v_ - 0.14) ** 2)
            d_r = torch.sqrt((u_ - 0.30) ** 2 + (v_ - 0.14) ** 2)
            d_eye = torch.minimum(d_l, d_r)
            sclera = front & (f_ > 0.45) & (d_eye < 0.19) & (~blaze) & (~nose)
            pupil = front & (f_ > 0.45) & (d_eye < 0.12) & (~blaze) & (~nose)
            best_alb = torch.where(blaze[..., None], torch.tensor([0.96, 0.95, 0.92], device=dev, dtype=dt), best_alb)
            best_alb = torch.where(nose[..., None], torch.tensor([0.16, 0.12, 0.12], device=dev, dtype=dt), best_alb)
            best_alb = torch.where(sclera[..., None], torch.tensor([0.95, 0.95, 0.93], device=dev, dtype=dt), best_alb)
            best_alb = torch.where(pupil[..., None], torch.tensor([0.06, 0.07, 0.09], device=dev, dtype=dt), best_alb)

        lpos = lt_b[0, 0:3].view(1, 1, 3)
        to_l = lpos - hp_pos
        dist_l = to_l.norm(dim=-1).clamp_min(1e-5)
        ldir = to_l / dist_l[..., None]
        ndotl = (best_n * ldir).sum(dim=-1).clamp_min(0.0)
        illum = torch.where(best_emissive, torch.full_like(ndotl, 1.15), float(lt_b[0, 6].item()) + ndotl)
        hvec = ldir - rd
        hvec = hvec / hvec.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        spec = torch.where((best_tex == 0) & (~best_emissive) & (ndotl > 0.0), 0.22 * (best_n * hvec).sum(dim=-1).clamp_min(0.0).pow(24.0), torch.zeros_like(ndotl))
        return ((best_alb * illum[..., None] + spec[..., None]) * lt_b[0, 3:6].view(1, 1, 3)).clamp(0.0, 1.0)

    def as_pixel_proxy(self) -> StrictPixelProxy:
        """Return a read-only `StrictPixelProxy` blocking all symbolic/oracle/depth access."""
        return StrictPixelProxy(self)


def benchmark_warp_throughput(
    batch_sizes: Sequence[int] = (1024, 4096),
    size: int = 32,
    steps: int = 20,
    warmup: int = 5,
) -> Dict[str, object]:
    """Benchmark batched WarpWorld3D stereo raycasting + physics throughput and VRAM on CUDA."""
    if not has_warp_cuda():
        return {"available": False, "reason": "Warp CUDA not available"}
    results = []
    for B in batch_sizes:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        world = WarpWorld3D(batch_size=int(B), height=int(size), width=int(size), device="cuda", use_warp=True)
        actions = torch.zeros((int(B), 6), device="cuda", dtype=torch.float32)
        actions[:, 0] = 0.4
        actions[:, 2] = 0.02
        for _ in range(int(warmup)):
            world.step(actions)
            world.render_binocular()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(int(steps)):
            world.step(actions)
            world.render_binocular()
        torch.cuda.synchronize()
        dt = max(1e-9, time.perf_counter() - t0)
        room_steps_s = (int(B) * int(steps)) / dt
        eye_frames_s = 2.0 * room_steps_s
        peak_mib = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        results.append(
            {
                "batch_size": int(B),
                "size": int(size),
                "steps": int(steps),
                "elapsed_s": dt,
                "room_steps_per_s": room_steps_s,
                "eye_frames_per_s": eye_frames_s,
                "peak_vram_mib": peak_mib,
                "warp_device": world._wp_dev,
            }
        )
    return {"available": True, "results": results}


__all__ = [
    "PRIM_NONE",
    "PRIM_SPHERE",
    "PRIM_BOX",
    "PRIM_CYLINDER",
    "PRIM_SLATTED_FENCE",
    "PRIM_RAMP",
    "PRIM_PARTNER_HEAD",
    "MAX_PRIMS",
    "FLAG_SOLID",
    "FLAG_CLIMBABLE",
    "FLAG_ANIMATE",
    "FLAG_VISIBLE",
    "FLAG_EMISSIVE",
    "has_warp_cuda",
    "planckian_cct_rgb",
    "WarpWorld3D",
    "benchmark_warp_throughput",
]
