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
"""Zero-SFU geometric & spinor primitives for SU(2), S^(D-1), and Poincare H^3.

Conceptual inspiration:
  - Krishnaprasad & Tan (2001): Cayley-LLG norm-preserving integration.
  - Lohe (2009): non-Abelian Kuramoto dynamics on S^2 and SU(2).
  - Lipton, Mirollo, & Strogatz (2021): conformal Mobius dynamics on S^(D-1).
  - van Oosterom & Strackee (1983): exact spherical triangle solid angle.
  - Bachmann et al. (2020) / Gu et al. (2019): kappa-stereographic mixed curvature.
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
from torch import Tensor


def quat_conj(q: Tensor) -> Tensor:
    """Quaternion conjugate q* = (q0, -qx, -qy, -qz) for q[..., 4]."""
    return torch.cat((q[..., :1], -q[..., 1:]), dim=-1)


def quat_im(q: Tensor) -> Tensor:
    """Imaginary (Lie algebra su(2)) part Im(q) = (qx, qy, qz)."""
    return q[..., 1:]


def quat_mul(a: Tensor, b: Tensor) -> Tensor:
    """Hamilton product a * b for quaternions ordered (q0, qx, qy, qz)."""
    a0, ax, ay, az = a.unbind(dim=-1)
    b0, bx, by, bz = b.unbind(dim=-1)
    c0 = a0 * b0 - ax * bx - ay * by - az * bz
    cx = a0 * bx + ax * b0 + ay * bz - az * by
    cy = a0 * by - ax * bz + ay * b0 + az * bx
    cz = a0 * bz + ax * by - ay * bx + az * b0
    return torch.stack((c0, cx, cy, cz), dim=-1)


def quat_apply_vec(q: Tensor, v: Tensor) -> Tensor:
    """Rotate 3-vector v by unit quaternion q via Ad(q)(v) = Im(q (0, v) q*)."""
    zeros = torch.zeros_like(v[..., :1])
    qv = torch.cat((zeros, v), dim=-1)
    return quat_mul(quat_mul(q, qv), quat_conj(q))[..., 1:]


def cayley_su2(w: Tensor) -> Tensor:
    """Zero-SFU Cayley map su(2) -> SU(2) ~= S^3 (1 scalar div, 0 sqrt/sin/cos).

    cay(w) = ((1 - ||w||^2) + 2 w) / (1 + ||w||^2), identically unit-norm.
    """
    r2 = (w * w).sum(dim=-1, keepdim=True)
    inv_denom = 1.0 / (1.0 + r2)
    q0 = (1.0 - r2) * inv_denom
    q_vec = (2.0 * inv_denom) * w
    return torch.cat((q0, q_vec), dim=-1)


def cayley_fiber_rotor(half_angle: Tensor) -> Tensor:
    """Right-multiplication U(1) Hopf fiber rotor cay(half_angle * k)."""
    t = half_angle
    t2 = t * t
    inv_denom = 1.0 / (1.0 + t2)
    q0 = (1.0 - t2) * inv_denom
    qz = (2.0 * t) * inv_denom
    zeros = torch.zeros_like(q0)
    return torch.stack((q0, zeros, zeros, qz), dim=-1)


def hopf_project_s2(q: Tensor) -> Tensor:
    """First Hopf fibration pi(q) = q k q* in S^2 (12 FLOPs, 0 divs/SFUs).

    Invariant under right U(1) fiber phase q -> q exp(i chi k),
    equivariant under left global action q -> U q: pi(U q) = Ad(U) pi(q).
    """
    q0, qx, qy, qz = q.unbind(dim=-1)
    sx = 2.0 * (qx * qz + q0 * qy)
    sy = 2.0 * (qy * qz - q0 * qx)
    sz = q0 * q0 - qx * qx - qy * qy + qz * qz
    return torch.stack((sx, sy, sz), dim=-1)


def hopf_phase_overlap(psi_a: Tensor, psi_b: Tensor) -> Tensor:
    """Coherent spinor inner product <psi_a, psi_b> (preserves sign & interference)."""
    return (psi_a * psi_b).sum(dim=-1)


def solid_angle_van_oosterom(s_i: Tensor, s_j: Tensor, s_k: Tensor) -> Tensor:
    """Exact signed spherical triangle solid angle Omega_ijk in [-2*pi, 2*pi].

    Unlike the Euclidean triple product (which vanishes on great circles),
    van Oosterom & Strackee (1983) yields +-2*pi at equatorial/hemispherical limits.
    """
    cross_jk = torch.linalg.cross(s_j, s_k, dim=-1)
    num = (s_i * cross_jk).sum(dim=-1)
    den = (
        1.0
        + (s_i * s_j).sum(dim=-1)
        + (s_j * s_k).sum(dim=-1)
        + (s_k * s_i).sum(dim=-1)
    )
    return 2.0 * torch.atan2(num, den)


def mobius_retraction_sd(s: Tensor, h: Tensor, gamma_dt: float | Tensor) -> Tensor:
    """Zero-root O(D) conformal Mobius retraction on S^(D-1) (1 div, 0 sqrt).

    For ||s|| = 1 and a = u / (1 + ||u||^2) with u = 0.5 * gamma_dt * h:
      T_a(s) = ((1 - ||a||^2) s + 2(1 + a.s) a) / (1 + 2 a.s + ||a||^2)
    satisfies ||T_a(s)|| == 1 identically on any sphere dimension D.
    """
    u = 0.5 * gamma_dt * h
    u2 = (u * u).sum(dim=-1, keepdim=True)
    a = u / (1.0 + u2)
    r2 = (a * a).sum(dim=-1, keepdim=True)
    c = (a * s).sum(dim=-1, keepdim=True)
    num = (1.0 - r2) * s + 2.0 * (1.0 + c) * a
    den = 1.0 + 2.0 * c + r2
    return num / den


def tangent_project_sd(s: Tensor, h: Tensor) -> Tensor:
    """Project ambient field h onto the tangent space T_s S^(D-1)."""
    return h - (h * s).sum(dim=-1, keepdim=True) * s


def mobius_add_poincare(x: Tensor, y: Tensor, c: float = 1.0) -> Tensor:
    """Mobius gyroaddition x (+) y in the Poincare ball B^d_c (zero sqrt)."""
    x2 = (x * x).sum(dim=-1, keepdim=True)
    y2 = (y * y).sum(dim=-1, keepdim=True)
    xy = (x * y).sum(dim=-1, keepdim=True)
    num = (1.0 + 2.0 * c * xy + c * y2) * x + (1.0 - c * x2) * y
    den = 1.0 + 2.0 * c * xy + (c * c) * x2 * y2
    return num / den.clamp_min(1e-12)


def clamp_poincare_rational(y: Tensor, c: float = 1.0, max_sq: float = 0.995) -> Tensor:
    """Smooth zero-sqrt rational radial clamp enforcing c * ||y||^2 <= max_sq."""
    cy2 = c * (y * y).sum(dim=-1, keepdim=True)
    # Only rescale points exceeding max_sq, using rational bound sqrt-free approximation:
    # if cy2 > max_sq, scale by max_sq / cy2 (strictly <= sqrt(max_sq / cy2) < 1).
    over = cy2 > max_sq
    scale = torch.where(over, max_sq / cy2.clamp_min(1e-12), torch.ones_like(cy2))
    return y * scale


def poincare_mobius_step(
    y: Tensor,
    v: Tensor,
    c: float = 1.0,
    dt: float = 0.1,
    max_sq: float = 0.995,
) -> Tensor:
    """Zero-sqrt Poincare-ball gyrovector update enforcing c * ||y||^2 <= max_sq."""
    cy2 = c * (y * y).sum(dim=-1, keepdim=True)
    # Rational bounded tangent increment scaled by inverse conformal factor (1 - c||y||^2)/2
    step = (0.5 * dt * (1.0 - cy2)) * v
    step_cy2 = c * (step * step).sum(dim=-1, keepdim=True)
    step = step / (1.0 + step_cy2)
    out = mobius_add_poincare(y, step, c=c)
    return clamp_poincare_rational(out, c=c, max_sq=max_sq)


def poincare_distance(x: Tensor, y: Tensor, c: float = 1.0, eps: float = 1e-12) -> Tensor:
    """Exact geodesic distance d_H(x, y) in the Poincare ball B^d_c."""
    diff = mobius_add_poincare(-x, y, c=c)
    norm_d = torch.sqrt((diff * diff).sum(dim=-1).clamp_min(eps))
    arg = (math.sqrt(c) * norm_d).clamp(max=1.0 - 1e-7)
    return (2.0 / math.sqrt(c)) * torch.atanh(arg)


def poincare_to_su2_cayley(y: Tensor, c: float = 1.0) -> Tensor:
    """Zero-SFU Gudermannian-Cayley conformal diffeomorphism B^3_c -> S^3_+ subset SU(2).

    Phi_GC(y) = ((1 - c||y||^2) / (1 + c||y||^2), 2 sqrt(c) y / (1 + c||y||^2))
    Under c||y||^2 <= 0.995: q0 = sech(sqrt(c) d_H) >= 2.506e-3 > 0 (no antipodal collision).
    """
    sqrt_c = math.sqrt(c)
    cy2 = c * (y * y).sum(dim=-1, keepdim=True)
    inv_denom = 1.0 / (1.0 + cy2)
    q0 = (1.0 - cy2) * inv_denom
    q_vec = (2.0 * sqrt_c * inv_denom) * y
    return torch.cat((q0, q_vec), dim=-1)


def su2_to_poincare_cayley(q: Tensor, c: float = 1.0) -> Tensor:
    """Exact zero-SFU inverse Phi_GC^{-1}(q0, q_vec) = q_vec / (sqrt(c) * (1 + q0))."""
    sqrt_c = math.sqrt(c)
    q0 = q[..., :1]
    q_vec = q[..., 1:]
    return q_vec / (sqrt_c * (1.0 + q0).clamp_min(1e-12))


def poincare_to_su2_isometric(
    y: Tensor,
    c: float = 1.0,
    max_sq: float = 0.995,
    eps: float = 1e-3,
) -> Tensor:
    """Opt-in radial-isometric normal-coordinate bridge Phi_iso for deep trees (uses SFUs)."""
    sqrt_c = math.sqrt(c)
    d_max = (2.0 / sqrt_c) * math.atanh(math.sqrt(max_sq))
    eta_d = (0.5 * math.pi - eps) / d_max
    norm_y = torch.sqrt((y * y).sum(dim=-1, keepdim=True).clamp_min(1e-24))
    arg = (sqrt_c * norm_y).clamp(max=1.0 - 1e-7)
    d_h = (2.0 / sqrt_c) * torch.atanh(arg)
    alpha = eta_d * d_h
    q0 = torch.cos(alpha)
    # Removable sinc limit at y -> 0
    small = norm_y < 1e-7
    scale = torch.where(small, torch.full_like(norm_y, 2.0 * eta_d), torch.sin(alpha) / norm_y)
    return torch.cat((q0, y * scale), dim=-1)


def random_unit_su2(
    shape: Tuple[int, ...],
    generator: torch.Generator | None = None,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> Tensor:
    """Sample approximately Haar-uniform unit quaternions on S^3 ~= SU(2)."""
    g = torch.randn((*shape, 4), generator=generator, dtype=torch.float64)
    g = g / g.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return g.to(device=device, dtype=dtype)


def random_unit_sd(
    shape: Tuple[int, ...],
    dim: int,
    generator: torch.Generator | None = None,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> Tensor:
    """Sample Haar-uniform unit vectors on S^(dim-1)."""
    g = torch.randn((*shape, dim), generator=generator, dtype=torch.float64)
    g = g / g.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return g.to(device=device, dtype=dtype)


def haar_temperature(d_h: int, sphere_dim: int, haar_calibrate: bool = True) -> float:
    """Haar-calibrated routing temperature beta_h = D / sqrt(d_h) on unit S^(D-1) blocks.

    Applied to the UNNORMALIZED block-sum inner product S = sum_{b=1}^{d_h/D} q_b . k_b.
    """
    if haar_calibrate:
        return float(sphere_dim) / math.sqrt(float(d_h))
    return 1.0 / math.sqrt(float(d_h))


__all__ = [
    "quat_conj",
    "quat_im",
    "quat_mul",
    "quat_apply_vec",
    "cayley_su2",
    "cayley_fiber_rotor",
    "hopf_project_s2",
    "hopf_phase_overlap",
    "solid_angle_van_oosterom",
    "mobius_retraction_sd",
    "tangent_project_sd",
    "mobius_add_poincare",
    "clamp_poincare_rational",
    "poincare_mobius_step",
    "poincare_distance",
    "poincare_to_su2_cayley",
    "su2_to_poincare_cayley",
    "poincare_to_su2_isometric",
    "random_unit_su2",
    "random_unit_sd",
    "haar_temperature",
]
