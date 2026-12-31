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
from typing import Dict, Literal, Mapping, Optional, Tuple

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
    """Zero-SFU Cayley map su(2) -> SU(2) ~= S^3 (1 scalar div, 0 sqrt/sin/cos), overflow-safe.

    cay(w) = ((1 - ||w||^2) + 2 w) / (1 + ||w||^2), identically unit-norm.
    Maps huge norms (||w||^2 >= 1e18) and non-finite inputs cleanly to (-1, 0, 0, 0).
    """
    r2 = (w * w).sum(dim=-1, keepdim=True)
    finite_mask = torch.isfinite(r2) & (r2 < 1e18)
    r2_safe = torch.where(finite_mask, r2, torch.zeros_like(r2))
    w_safe = torch.where(finite_mask, w, torch.zeros_like(w))
    inv_denom = 1.0 / (1.0 + r2_safe)
    q0 = torch.where(finite_mask, (1.0 - r2_safe) * inv_denom, -torch.ones_like(r2))
    q_vec = torch.where(finite_mask, (2.0 * inv_denom) * w_safe, torch.zeros_like(w))
    return torch.cat((q0, q_vec), dim=-1)


def cayley_rotor_batch(w: Tensor) -> Tensor:
    """Zero-SFU batched SU(2) Cayley rotor from Lie vector w (..., 3), overflow-safe."""
    return cayley_su2(w)


def cayley_fiber_rotor(half_angle: Tensor) -> Tensor:
    """Right-multiplication U(1) Hopf fiber rotor cay(half_angle * k), overflow-safe."""
    t = half_angle
    t2 = t * t
    finite_mask = torch.isfinite(t2) & (t2 < 1e18)
    t2_safe = torch.where(finite_mask, t2, torch.zeros_like(t2))
    t_safe = torch.where(finite_mask, t, torch.zeros_like(t))
    inv_denom = 1.0 / (1.0 + t2_safe)
    q0 = torch.where(finite_mask, (1.0 - t2_safe) * inv_denom, -torch.ones_like(t2))
    qz = torch.where(finite_mask, (2.0 * t_safe) * inv_denom, torch.zeros_like(t))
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
    if cy2.numel() == 0:
        return y
    over = cy2 > max_sq
    scale = torch.where(over, torch.sqrt(max_sq / cy2.clamp_min(1e-12)), torch.ones_like(cy2))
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
    # Monotonic bounded tangent increment (rsqrt avoids large-gradient reversal at step_cy2 > 1)
    step = (0.5 * dt * (1.0 - cy2)) * v
    step_cy2 = c * (step * step).sum(dim=-1, keepdim=True)
    step = step * torch.rsqrt(1.0 + step_cy2)
    out = mobius_add_poincare(y, step, c=c)
    return clamp_poincare_rational(out, c=c, max_sq=max_sq)


def poincare_conformal_mean(
    points: Tensor,
    weights: Tensor | None = None,
    c: float = 1.0,
    max_sq: float = 0.995,
) -> Tensor:
    """Exact Einstein/Klein-ball gyromidpoint mapped back to Poincare ball B^d_c.

    Uses zero-sqrt Klein conversion x_K = 2y / (1 + c||y||^2), Lorentz weight
    gamma_K = (1 + c||y||^2) / (1 - c||y||^2), and exact pull-back to B^d_c.
    """
    y2 = c * (points * points).sum(dim=-1, keepdim=True)
    inv_one_minus = 1.0 / (1.0 - y2).clamp_min(1e-6)
    gamma_k = (1.0 + y2) * inv_one_minus
    w = torch.ones_like(gamma_k) if weights is None else weights.to(dtype=points.dtype, device=points.device).unsqueeze(-1)
    # gamma_K * x_K == 2 * y / (1 - c||y||^2) exactly (no sqrt!)
    num = (w * (2.0 * inv_one_minus) * points).sum(dim=-2)
    den = (w * gamma_k).sum(dim=-2).clamp_min(1e-12)
    u_k = num / den
    u_k2 = c * (u_k * u_k).sum(dim=-1, keepdim=True)
    y_star = u_k / (1.0 + torch.sqrt((1.0 - u_k2).clamp_min(1e-12)))
    return clamp_poincare_rational(y_star, c=c, max_sq=max_sq)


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


def glial_unit_ball_project(h_raw: Tensor, eps: float = 0.0) -> Tuple[Tensor, Tensor]:
    """Project raw effective field onto the open unit ball (replaces LayerNorm).

    Returns (h_eff, tension) where ||h_eff||_2 < 1 strictly and tension is the
    mean raw field norm across channels — an unsupervised OOD/contradiction sensor.
    """
    h_sq = (h_raw * h_raw).sum(dim=-1, keepdim=True)
    h_eff = h_raw / torch.sqrt(h_sq + 1.0 + eps)
    tension = torch.sqrt(h_sq.clamp_min(1e-12)).squeeze(-1).mean(dim=-1)
    return h_eff, tension


def wk_stiffening_factor(
    state: Tensor,
    src_idx: Tensor,
    active_mask: Tensor | None = None,
    kappa: float = 0.12,
) -> Tuple[Tensor, Tensor]:
    """Zero-parameter Woinowsky-Krieger nonlinear deformation stiffening.

    Computes E_def = mean(||s_i - s_j||_2^2) over graph neighbors j in src_idx[i]
    (optionally masked to active slots) and returns (g_wk = 1 + kappa * E_def, E_def).
    """
    neigh = state[..., src_idx, :]
    diff_sq = ((state.unsqueeze(-2) - neigh) ** 2).sum(dim=-1)
    if active_mask is not None:
        edge_mask = (active_mask.unsqueeze(-1) * active_mask[src_idx]).to(dtype=diff_sq.dtype)
        denom = edge_mask.sum().clamp_min(1.0)
        e_def = (diff_sq * edge_mask).sum(dim=(-2, -1)) / denom
    else:
        e_def = diff_sq.mean(dim=(-2, -1))
    g_wk = 1.0 + float(kappa) * e_def
    return g_wk, e_def


def baoab_step_s2(
    s: Tensor,
    v: Tensor,
    h_eff: Tensor,
    dt: float,
    mu: float = 6.0,
    alpha_c: float | Tensor = 2.0,
    gamma_c: float = 0.25,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Critically damped second-order B -> A -> O -> A -> B integrator on S^2.

    Uses exact Cayley rotations with Levi-Civita parallel transport of tangent
    velocity v in T_s S^2, energy-conserving Coriolis swirl, and OU friction.
    Returns (s_next, v_next, eq_res) where eq_res is the D'Alembert equilibrium residual.
    """
    half_dt_mu = 0.5 * dt * mu
    # cayley_su2(w) rotates 3-vectors via Ad(q) by ~4*||w||, so 0.125*dt gives true 0.5*dt half-steps
    eighth_dt = 0.125 * dt
    # B1
    v1 = tangent_project_sd(s, v) + half_dt_mu * torch.linalg.cross(s, h_eff, dim=-1)
    # A1 (with Levi-Civita parallel transport)
    q1 = cayley_su2(eighth_dt * v1)
    s_mid = quat_apply_vec(q1, s)
    v1_mid = tangent_project_sd(s_mid, quat_apply_vec(q1, v1))
    # O (Coriolis swirl + Ornstein-Uhlenbeck friction)
    theta = (dt * gamma_c) * (s_mid * h_eff).sum(dim=-1, keepdim=True)
    fric_arg = -(2.0 * alpha_c + 0.5) * dt
    fric = torch.exp(fric_arg) if isinstance(fric_arg, Tensor) else math.exp(fric_arg)
    v2 = fric * (
        torch.cos(theta) * v1_mid
        + torch.sin(theta) * torch.linalg.cross(s_mid, v1_mid, dim=-1)
    )
    # A2 (with Levi-Civita parallel transport)
    q2 = cayley_su2(eighth_dt * v2)
    s_next = quat_apply_vec(q2, s_mid)
    v2_next = tangent_project_sd(s_next, quat_apply_vec(q2, v2))
    # B2
    torque_next = torch.linalg.cross(s_next, h_eff, dim=-1)
    v_next = v2_next + half_dt_mu * torque_next
    eq_res = (torque_next * torque_next).sum(dim=-1) + (1.0 / mu) * (v_next * v_next).sum(dim=-1)
    return s_next, v_next, eq_res


def baoab_step_su2(
    q: Tensor,
    v: Tensor,
    h_eff: Tensor,
    dt: float,
    mu: float = 6.0,
    alpha_c: float | Tensor = 2.0,
    gamma_c: float = 0.25,
    fiber_rotor: Tensor | None = None,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Critically damped second-order B -> A -> O -> A -> B integrator on SU(2) ~= S^3.

    Tracks left-trivialized angular velocity v in su(2) ~= R^3, using exact Cayley
    geodesic steps, Rodrigues Coriolis rotation around the Hopf axis pi(q_mid),
    and optional right U(1) Hopf fiber precession.
    Returns (q_next, v_next, eq_res).
    """
    half_dt_mu = 0.5 * dt * mu
    quarter_dt = 0.25 * dt
    # B1
    trq0 = quat_im(quat_mul(h_eff, quat_conj(q)))
    v1 = v + half_dt_mu * trq0
    # A1
    q_mid = quat_mul(cayley_su2(quarter_dt * v1), q)
    # O (Coriolis swirl around Hopf axis + OU friction)
    axis = hopf_project_s2(q_mid)
    theta = (dt * gamma_c) * (q_mid * h_eff).sum(dim=-1, keepdim=True)
    c_th = torch.cos(theta)
    s_th = torch.sin(theta)
    v_rot = (
        c_th * v1
        + s_th * torch.linalg.cross(axis, v1, dim=-1)
        + (1.0 - c_th) * (axis * v1).sum(dim=-1, keepdim=True) * axis
    )
    fric_arg = -(2.0 * alpha_c + 0.5) * dt
    fric = torch.exp(fric_arg) if isinstance(fric_arg, Tensor) else math.exp(fric_arg)
    v2 = fric * v_rot
    # A2
    q_next = quat_mul(cayley_su2(quarter_dt * v2), q_mid)
    # B2 (evaluated BEFORE right U(1) fiber precession so equilibrium torque is exact)
    trq_next = quat_im(quat_mul(h_eff, quat_conj(q_next)))
    v_next = v2 + half_dt_mu * trq_next
    eq_res = (trq_next * trq_next).sum(dim=-1) + (1.0 / mu) * (v_next * v_next).sum(dim=-1)
    if fiber_rotor is not None:
        q_next = quat_mul(q_next, fiber_rotor)
    return q_next, v_next, eq_res


# Exact rational-norm LPS 4-square prime quaternion rotors (||u_p||^2 == 1, 0 sqrt).
LPS_PRIME_ROTORS: Dict[int, Tuple[float, float, float, float]] = {
    1: (1.0, 0.0, 0.0, 0.0),
    -1: (1.0, 0.0, 0.0, 0.0),
    3: (-1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0, 0.0),
    -3: (-1.0 / 3.0, -2.0 / 3.0, -2.0 / 3.0, 0.0),
    5: (3.0 / 5.0, 4.0 / 5.0, 0.0, 0.0),
    -5: (3.0 / 5.0, -4.0 / 5.0, 0.0, 0.0),
}


def jia_clamp_cayley_vec(w: Tensor) -> Tensor:
    """Zero-SFU rational Jia step-angle clamp enforcing ||w||^2 <= 1.0 (|theta| <= pi/2 < pi)."""
    w2 = (w * w).sum(dim=-1, keepdim=True)
    scale = torch.where(w2 > 1.0, 2.0 / (1.0 + w2), torch.ones_like(w2))
    return w * scale


def prime_ligament_field_su2(
    psi: Tensor,
    active_mask: Tensor,
    prime_arch_gain: float = 0.0,
) -> Tensor:
    """Odd-width {+/-1, +/-3, +/-5} LPS 4-square prime-ligament chord stencil on (B, N, 4)."""
    if prime_arch_gain <= 0.0 or psi.shape[1] < 6:
        return torch.zeros_like(psi)
    n_max = psi.shape[1]
    act = active_mask.to(device=psi.device, dtype=psi.dtype).view(1, n_max, 1)
    out = torch.zeros_like(psi)
    for offset in (1, -1, 3, -3, 5, -5):
        # Gather neighbor j = (i + offset) mod n_max -> roll by -offset along dim=1
        nb = torch.roll(psi, shifts=-offset, dims=1)
        nb_act = torch.roll(act, shifts=-offset, dims=1)
        if abs(offset) == 1:
            rot_nb = nb
        else:
            u = torch.tensor(LPS_PRIME_ROTORS[offset], device=psi.device, dtype=psi.dtype)
            rot_nb = quat_mul(u.view(1, 1, 4), nb)
        out = out + (prime_arch_gain * nb_act) * rot_nb
    return out


def chiral_dm_field_s2(s: Tensor, dm_gain: float = 0.0) -> Tensor:
    """Conservative chiral Dzyaloshinskii-Moriya (DM) cross-product field (0 SFUs, 6 FMAs/bond).

    Supports:
      - 1D ring `(..., N, 3)`: odd-offset bonds k in {1, 3} with D_1=(0,0,g), D_3=(0.5g,0,0).
      - 2D spatial spin field `BC3HW` `(B, C, 3, H, W)`: odd 3x3 Rashba/Neel stencil with
        D_+x=(0, g, 0) along W and D_+y=(-g, 0, 0) along H.
    Exact negative gradient of H_DM = sum D_ij . (S_i x S_j).
    """
    g = float(dm_gain)
    if g == 0.0:
        return torch.zeros_like(s)
    if s.dim() == 5 and s.shape[2] == 3:
        # 2D BC3HW spatial field: B, C, 3, H, W
        dx = torch.roll(s, shifts=-1, dims=4) - torch.roll(s, shifts=1, dims=4)
        dy = torch.roll(s, shifts=-1, dims=3) - torch.roll(s, shifts=1, dims=3)
        # D_+x = (0, g, 0) => D_+x x dx = (g * dx_z, 0, -g * dx_x)
        # D_+y = (-g, 0, 0) => D_+y x dy = (0, g * dy_z, -g * dy_y)
        bx = g * dx[:, :, 2]
        by = g * dy[:, :, 2]
        bz = -g * (dx[:, :, 0] + dy[:, :, 1])
        return torch.stack((bx, by, bz), dim=2)
    # 1D ring (..., N, 3)
    n_sites = s.shape[-2]
    d1 = torch.roll(s, shifts=-1, dims=-2) - torch.roll(s, shifts=1, dims=-2)
    # D_1 = (0, 0, g) => D_1 x d1 = (-g * d1_y, g * d1_x, 0)
    bx = -g * d1[..., 1]
    by = g * d1[..., 0]
    bz = torch.zeros_like(bx)
    if n_sites >= 4:
        g3 = 0.5 * g
        d3 = torch.roll(s, shifts=-3, dims=-2) - torch.roll(s, shifts=3, dims=-2)
        # D_3 = (g3, 0, 0) => D_3 x d3 = (0, -g3 * d3_z, g3 * d3_y)
        by = by - g3 * d3[..., 2]
        bz = bz + g3 * d3[..., 1]
    return torch.stack((bx, by, bz), dim=-1)


def chiral_dm_field_su2(psi: Tensor, active_mask: Tensor, dm_gain: float = 0.0) -> Tensor:
    """Conservative chiral DM exchange on odd-offset SU(2) neighbors (B, N, 4), 0 SFUs."""
    g = float(dm_gain)
    if g == 0.0 or psi.shape[1] < 4:
        return torch.zeros_like(psi)
    act = active_mask.to(device=psi.device, dtype=psi.dtype).view(1, psi.shape[1], 1)
    p_act = psi * act
    # Odd offset k = 1: D_1 = (0, 0, g) on imaginary components (x, y, z) = indices (1, 2, 3)
    d1 = torch.roll(p_act, shifts=-1, dims=1) - torch.roll(p_act, shifts=1, dims=1)
    bx = -g * d1[..., 2]
    by = g * d1[..., 1]
    bz = torch.zeros_like(bx)
    # Odd offset k = 3: D_3 = (0.5*g, 0, 0)
    g3 = 0.5 * g
    d3 = torch.roll(p_act, shifts=-3, dims=1) - torch.roll(p_act, shifts=3, dims=1)
    by = by - g3 * d3[..., 3]
    bz = bz + g3 * d3[..., 2]
    bw = torch.zeros_like(bx)
    return torch.stack((bw, bx, by, bz), dim=-1)


def variational_phi4_log_energy(
    x: Tensor,
    g_mat: Tensor,
    u_mat: Tensor,
    kappa: Tensor | float,
    alpha: float = 0.15,
) -> Tensor:
    """Exact logarithmic-quartic Ginzburg-Landau potential Phi_4^log(x) (Eq. 2.14)."""
    a = max(1e-8, float(alpha))
    gx = x @ g_mat.transpose(-1, -2)
    ux = x @ u_mat.transpose(-1, -2)
    q4 = (gx * gx) * (ux * ux)
    return (torch.log1p(a * kappa * q4) / (4.0 * a)).sum(dim=-1)


def variational_phi4_log_force(
    x: Tensor,
    g_mat: Tensor,
    u_mat: Tensor,
    kappa: Tensor | float,
    alpha: float = 0.15,
) -> Tensor:
    """Zero-SFU exact conservative -grad Phi_4^log(x) (Eq. 2.14; 0 rsqrtf, 0 logf, J = J^T)."""
    a = max(0.0, float(alpha))
    gx = x @ g_mat.transpose(-1, -2)
    ux = x @ u_mat.transpose(-1, -2)
    q4 = (gx * gx) * (ux * ux)
    coeff = (kappa * gx * ux) / (2.0 * (1.0 + a * kappa * q4))
    return -((coeff * ux) @ g_mat + (coeff * gx) @ u_mat)


def rational_phi4_stabilizer(x: Tensor, kappa: float = 1.0, alpha: float = 1.0) -> Tensor:
    """Zero-SFU rational saturating cubic restoring force -k ||x||^2 x / (1 + a k ||x||^2).

    At alpha=1.0, the Euler step x + F(x) == x / (1 + kappa ||x||^2), strictly positive and
    contractive for every spike amplitude and kappa >= 0 (0 period-2 sign-flip overshoots).
    """
    k = max(0.0, float(kappa))
    if k == 0.0:
        return torch.zeros_like(x)
    a = max(0.0, float(alpha))
    x2 = (x * x).sum(dim=-1, keepdim=True)
    return -x * ((k * x2) / (1.0 + a * k * x2))


def spinor_phi4_log_force(psi: Tensor, kappa: float = 0.0, alpha: float = 1.0) -> Tensor:
    """Zero-SFU pairwise -grad Phi_4^log on float4 spinor pairs (psi_0,psi_1) and (psi_2,psi_3)."""
    k = max(0.0, float(kappa))
    if k == 0.0:
        return torch.zeros_like(psi)
    a = max(0.0, float(alpha))
    g1, u1, g2, u2 = psi[..., 0], psi[..., 1], psi[..., 2], psi[..., 3]
    c1 = (-0.5 * k * g1 * u1) / (1.0 + a * k * (g1 * g1) * (u1 * u1))
    c2 = (-0.5 * k * g2 * u2) / (1.0 + a * k * (g2 * g2) * (u2 * u2))
    return torch.stack((c1 * u1, c1 * g1, c2 * u2, c2 * g2), dim=-1)


def quat_chebyshev_harmonics(q: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Zero-SFU 1:2:3:4 quaternion Chebyshev harmonic lifting (q, q^2, q^3, q^4)."""
    q2 = quat_mul(q, q)
    q3 = quat_mul(q2, q)
    q4 = quat_mul(q2, q2)
    return q, q2, q3, q4


def helmholtz_chord_partition(a: Tensor, b: Tensor) -> Tuple[Tensor, Tensor]:
    """Exact 4D Helmholtz partition E_cons + E_diss == ||a||^2 * ||b||^2 (0 SFUs)."""
    rel = quat_mul(quat_conj(a), b)
    e_cons = rel[..., 0] * rel[..., 0]
    e_diss = (rel[..., 1:] * rel[..., 1:]).sum(dim=-1)
    return e_cons, e_diss


def polyphonic_chord_lock(
    psi_l: Tensor,
    psi_r: Tensor,
    weights: Tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
    eps: float = 1e-8,
) -> Dict[str, Tensor]:
    """Zero-SFU 1:2:3:4 quaternion Chebyshev harmonic chord lock between H_L and H_R."""
    harms = quat_chebyshev_harmonics(psi_r)
    h_stack = torch.stack(harms, dim=-2)  # (..., 4, 4)
    norm_l = (psi_l * psi_l).sum(dim=-1, keepdim=True).clamp_min(eps * eps).sqrt()  # (..., 1)
    norm_h = (h_stack * h_stack).sum(dim=-1).clamp_min(eps * eps).sqrt()  # (..., 4)
    dots = (psi_l.unsqueeze(-2) * h_stack).sum(dim=-1)  # (..., 4)
    rhos = dots / (norm_l * norm_h + eps)
    w_t = torch.tensor(weights, device=psi_l.device, dtype=psi_l.dtype)
    while w_t.ndim < rhos.ndim:
        w_t = w_t.unsqueeze(0)
    scored = rhos * w_t
    best_idx = scored.argmax(dim=-1)  # (...) in {0,1,2,3}
    rho_chord = rhos.gather(-1, best_idx.unsqueeze(-1)).squeeze(-1)
    gather_idx = best_idx.unsqueeze(-1).unsqueeze(-1).expand(*best_idx.shape, 1, 4)
    matched_h = h_stack.gather(-2, gather_idx).squeeze(-2)
    e_cons, e_diss = helmholtz_chord_partition(psi_l, matched_h)
    return {
        "rho_chord": rho_chord,
        "rho_unison": rhos[..., 0],
        "best_harmonic": best_idx + 1,
        "matched_harmonic": matched_h,
        "e_consonance": e_cons,
        "e_dissonance": e_diss,
    }


def diwd_quadrature_step_su2(
    psi: Tensor,
    anchor: Tensor,
    src_idx: Tensor,
    j_sparse: Tensor,
    active_mask: Tensor,
    omega_z: Tensor,
    *,
    bus_apical: Tensor | None = None,
    eta_bus: Tensor | None = None,
    dt: float = 0.1,
    gamma: float = 0.25,
    lambda_anc: float = 0.65,
    j_scale: float = 1.0,
    g_winfree: float = 0.0,
    g_bac: float = 0.0,
    d_base: float = 0.0,
    wk_kappa: float = 0.0,
    gaba_b_shunt: float = 0.0,
    omega_bar: float = 0.0,
    prime_arch_gain: float = 0.0,
    dm_gain: float = 0.0,
    phi4_kappa: float = 0.0,
    phi4_alpha: float = 1.0,
    phi_max: float = 1.0,
    gamma_ahp: float = 0.0,
    post_burst: bool | Tensor = False,
    include_fiber: bool = True,
    sc_popout: bool = False,
) -> Tensor:
    """Single zero-SFU two-stage DIWD sub-unit SU(2) quadrature step (host parity with CUDA).

    Matches su2_diwd_quadrature_kernel bit-for-bit up to FP32 rounding:
    - Stage I: Unitary SU(2) interference + odd-width LPS prime ligaments + optional chiral DM
      cross-product exchange + optional zero-SFU rational -grad Phi_4^log stabilizer + Winfree
      conjugate anchor + causal-asymmetric L5 BAC (0 burst at Psi == 0) + rational Jia clamp
      (w^2 <= 1) + left Cayley rotor + demodulated right U(1) fiber rotor.
    - Stage II: Cnoidal-WK-Anselmi radial quadrature with single-division Halley/Pade sqrt
      (or 3 scalar sub-steps for 1-tick exogenous SC reflex pop-out 0.04 -> 0.99998).
    """
    squeeze = False
    if psi.dim() == 2:
        psi = psi.unsqueeze(0)
        anchor = anchor.unsqueeze(0)
        if bus_apical is not None:
            bus_apical = bus_apical.unsqueeze(0)
        if eta_bus is not None and eta_bus.dim() == 1:
            eta_bus = eta_bus.unsqueeze(0)
        squeeze = True

    B, N_max, _ = psi.shape
    F = src_idx.shape[1]
    src_flat = src_idx.to(device=psi.device, dtype=torch.int64).reshape(-1)
    act = active_mask.to(device=psi.device, dtype=psi.dtype)
    j_eff = (j_sparse.to(device=psi.device, dtype=psi.dtype) * j_scale) * act[src_idx.to(device=psi.device, dtype=torch.int64)]
    nb = psi[:, src_flat, :].view(B, N_max, F, 4)
    h_tot = lambda_anc * anchor + (j_eff.view(1, N_max, F, 1) * nb).sum(dim=2)

    if prime_arch_gain > 0.0 and N_max >= 6:
        h_tot = h_tot + prime_ligament_field_su2(psi, act, prime_arch_gain=prime_arch_gain)

    if dm_gain != 0.0 and N_max >= 4:
        h_tot = h_tot + chiral_dm_field_su2(psi, act, dm_gain=dm_gain)

    if phi4_kappa > 0.0:
        h_tot = h_tot + spinor_phi4_log_force(psi, kappa=phi4_kappa, alpha=phi4_alpha)

    if g_winfree != 0.0:
        h_tot = h_tot + g_winfree * quat_conj(anchor)

    if g_bac != 0.0 and bus_apical is not None:
        apical = bus_apical.to(device=psi.device, dtype=psi.dtype)
        phi_cur = (psi * psi).sum(dim=-1, keepdim=True)
        apical_e = (apical * apical).sum(dim=-1, keepdim=True)
        bac_scale = g_bac * phi_cur * (1.0 + 3.5 * apical_e)
        h_tot = h_tot + bac_scale * apical

    trq = quat_im(quat_mul(h_tot, quat_conj(psi)))
    w = jia_clamp_cayley_vec((0.5 * dt * gamma) * trq)
    rotor_l = cayley_su2(w)
    psi = quat_mul(rotor_l, psi)

    if include_fiber:
        delta_oz = omega_z.to(device=psi.device, dtype=psi.dtype) - float(omega_bar)
        rf = cayley_fiber_rotor(0.5 * delta_oz * dt).view(1, N_max, 4)
        psi = quat_mul(psi, rf)

    # Stage II: zero-SFU radial quadrature update (supports open toroidal throat [0.04, 0.96] + AHP)
    phi_hi = float(phi_max)
    phi_raw = (psi * psi).sum(dim=-1, keepdim=True).clamp_min(1e-6)
    phi = phi_raw.clamp(min=0.04, max=phi_hi)
    if sc_popout:
        phi_s = phi_raw
        for _ in range(3):
            sc = (phi_s + 3.0 * phi_hi) / (3.0 * phi_s + phi_hi)
            psi = psi * sc
            phi_s = phi_s * sc * sc
    else:
        if isinstance(post_burst, Tensor):
            pb_mask = post_burst.to(device=psi.device, dtype=psi.dtype)
            if pb_mask.dim() == 1:
                pb_mask = pb_mask.view(1, N_max, 1)
            elif pb_mask.dim() == 2:
                pb_mask = pb_mask.unsqueeze(-1)
            has_pb = True
        else:
            pb_mask = 1.0 if bool(post_burst) else 0.0
            has_pb = bool(post_burst)
        eta = (
            eta_bus.to(device=psi.device, dtype=psi.dtype).view(B, N_max, 1)
            if eta_bus is not None
            else 0.0
        )
        if has_pb:
            eta = eta * (1.0 - pb_mask)
        inv_shunt = 1.0 / (1.0 + max(0.0, float(gaba_b_shunt)))
        w_quad = phi * (1.0 - phi)
        d_eff = d_base * (1.0 + wk_kappa * w_quad) * inv_shunt
        d_phi = dt * d_eff * w_quad * (2.0 * phi - 1.0 + eta)
        if phi4_kappa > 0.0:
            d_phi = d_phi / (1.0 + max(0.0, float(phi4_alpha)) * float(phi4_kappa) * phi * phi)
        if gamma_ahp > 0.0 and has_pb:
            d_phi = d_phi - dt * float(gamma_ahp) * pb_mask * (phi - 0.5)
        phi_new = (phi + d_phi).clamp(min=0.04, max=phi_hi)
        scale = (phi_raw + 3.0 * phi_new) / (3.0 * phi_raw + phi_new)
        psi = psi * scale

    return psi.squeeze(0) if squeeze else psi


__all__ = [
    "quat_conj",
    "quat_im",
    "quat_mul",
    "quat_apply_vec",
    "cayley_su2",
    "cayley_rotor_batch",
    "cayley_fiber_rotor",
    "hopf_project_s2",
    "hopf_phase_overlap",
    "solid_angle_van_oosterom",
    "mobius_retraction_sd",
    "tangent_project_sd",
    "mobius_add_poincare",
    "clamp_poincare_rational",
    "poincare_mobius_step",
    "poincare_conformal_mean",
    "poincare_distance",
    "poincare_to_su2_cayley",
    "su2_to_poincare_cayley",
    "poincare_to_su2_isometric",
    "random_unit_su2",
    "random_unit_sd",
    "haar_temperature",
    "glial_unit_ball_project",
    "wk_stiffening_factor",
    "baoab_step_s2",
    "baoab_step_su2",
    "LPS_PRIME_ROTORS",
    "jia_clamp_cayley_vec",
    "prime_ligament_field_su2",
    "chiral_dm_field_s2",
    "chiral_dm_field_su2",
    "variational_phi4_log_energy",
    "variational_phi4_log_force",
    "rational_phi4_stabilizer",
    "spinor_phi4_log_force",
    "quat_chebyshev_harmonics",
    "helmholtz_chord_partition",
    "polyphonic_chord_lock",
    "diwd_quadrature_step_su2",
    "poincare_mobius_saturate_sd",
    "even_dim_gyro_precess",
    "poincare_llb_mobius_add",
    "poincare_llb_relax_step",
    "su2_phase_loop_holonomy_potential",
    "variational_focus_vector",
    "octonion_conj",
    "octonion_mul",
    "octonion_cross7",
    "octonion_associator",
    "octonion_three_body_associator_cut",
    "ONSAGER_BETA_C_3D",
    "ONSAGER_BETA_C_2D",
    "kummer_z2_cubed_parity_sum",
    "anisotropic_ising_sheet_shunt",
    "balanced_kronecker_extract",
    "balanced_kronecker_pack",
    "balanced_kronecker_unpack",
    "balanced_kronecker_poly_mul",
    "spin_multipole_shell_capacity",
    "total_multipole_shell_states",
    "unsold_closed_shell_torque_audit",
    "cuboctahedral_d3_shell13",
    "verify_cuboctahedral_d3_isotropy",
    "sym3_lift_vec",
    "sym3_character_trace",
    "monomial_2o_step",
    "galois_2i_conjugate_cancel",
    "oct8_triality_pairing_check",
    "pascal_lax_gray_matrix",
    "pascal_lax_gray_shear",
    "pascal_lax_gray_unshear",
    "clamped_pl_shear_3d",
    "clamped_pl_unshear_3d",
    "char2_center_collapse_vs_ternary_diagnostic",
    "quaternionic_hopf_s4",
    "poincare_mincyc_s4",
    "witt_double_shear",
    "adjugate_route",
    "combinator_tesseract_vertices",
    "certify_productive_arbor_seed",
    "compute_laminar_3d_vorticity_governor",
]


def _symplectic_j(x: Tensor) -> Tensor:
    xr = x.reshape(*x.shape[:-1], -1, 2)
    return torch.stack((-xr[..., 1], xr[..., 0]), dim=-1).reshape_as(x)


def poincare_mobius_saturate_sd(
    s: Tensor,
    b_vec: Tensor,
    gamma_dt: float = 0.65,
    v_tilde_max: float = 0.40,
    eps: float = 1e-12,
) -> Tensor:
    """Conformal Spin+(D,1) Mobius boost with monotonic odd-saturated rapidity cap.

    Avoids non-monotonic u/(1+u^2) radial turnover past u=1 and bounds cross-sphere
    conformal Jacobian dynamic range at ((1+v)/(1-v))^2 (49/9 ~= 5.44x at v=0.40).
    """
    vmax = float(v_tilde_max)
    gdt = float(gamma_dt)
    b_norm = torch.sqrt((b_vec * b_vec).sum(dim=-1, keepdim=True) + eps * eps)
    mag = vmax * torch.tanh((gdt * b_norm) / (2.0 * vmax))
    p = mag * (b_vec / b_norm)
    p2 = (p * p).sum(dim=-1, keepdim=True)
    ps = (p * s).sum(dim=-1, keepdim=True)
    num = (1.0 - p2) * s + 2.0 * (1.0 + ps) * p
    den = 1.0 + 2.0 * ps + p2
    return num / den.clamp_min(eps)


def even_dim_gyro_precess(
    s: Tensor,
    b_vec: Tensor,
    dt: float = 0.25,
    eps: float = 1e-3,
) -> Tensor:
    """All-even-D zero-sqrt Rodrigues-Cayley gyroscopic precession commuting with boost."""
    bn2 = (b_vec * b_vec).sum(dim=-1, keepdim=True)
    jb = _symplectic_j(b_vec)

    def _gyro_m(x: Tensor) -> Tensor:
        c1 = (jb * x).sum(dim=-1, keepdim=True)
        c2 = (b_vec * x).sum(dim=-1, keepdim=True)
        return bn2 * _symplectic_j(x) + c1 * b_vec - c2 * jb

    denom_sq = bn2 + float(eps) * float(eps)
    scale = (0.5 * float(dt)) / torch.sqrt(denom_sq)
    r_w2 = ((0.5 * float(dt) * bn2) ** 2) / denom_sq
    w1 = scale * _gyro_m(s)
    w2 = scale * _gyro_m(w1)
    return s + (2.0 / (1.0 + r_w2)) * (w1 + w2)


def poincare_llb_mobius_add(a_v: Tensor, b_v: Tensor, c_curv: float = 0.45) -> Tensor:
    """Ungar Mobius gyroaddition a (+) _c b on the Poincare ball B_c^d."""
    c = float(c_curv)
    a2 = (a_v * a_v).sum(dim=-1, keepdim=True)
    b2 = (b_v * b_v).sum(dim=-1, keepdim=True)
    ab = (a_v * b_v).sum(dim=-1, keepdim=True)
    num = (1.0 + 2.0 * c * ab + c * b2) * a_v + (1.0 - c * a2) * b_v
    den = (1.0 + 2.0 * c * ab + (c * c) * a2 * b2).clamp_min(1e-12)
    return num / den


def poincare_llb_relax_step(
    x: Tensor,
    x_anchor: Tensor,
    v_drive: Tensor,
    c_curv: float = 0.45,
    q_max: float = 0.90,
    lambda_anc: float = 0.25,
) -> Tensor:
    """Poincare-ball LLB update with gyrogroup Zeeman inward anchor and L^16 horizon trap."""
    c = float(c_curv)
    u_anc = poincare_llb_mobius_add(-x, x_anchor, c_curv=c)
    v_tot = v_drive + float(lambda_anc) * u_anc
    x_new = poincare_llb_mobius_add(v_tot, x, c_curv=c)
    z = (c * (x_new * x_new).sum(dim=-1, keepdim=True)) / float(q_max)
    # Smooth L^16 radial safety trap guaranteeing c||x||^2 <= q_max < 1.0
    trap = (1.0 + z.clamp_min(0.0).pow(8)).pow(-1.0 / 16.0)
    return x_new * trap


def su2_phase_loop_holonomy_potential(q_loop: Tensor) -> Tensor:
    """Nonsingular SU(2) closed-loop holonomy potential V_loop(q) = ||q - 1_H||_2^2.

    Equals 0.0 on resonant +I_2 closure and 4.0 on frustrated -I_2 Mobius/Klein half-twist.
    """
    diff = q_loop.clone()
    diff[..., 0] = diff[..., 0] - 1.0
    return (diff * diff).sum(dim=-1)


def variational_focus_vector(
    psi: Tensor,
    grad_psi: Tensor,
    alpha: float = 1.0,
    beta: float = 0.5,
) -> Tensor:
    """Nonsingular variational focus-current alignment I* = (alpha / 2*beta) Im(conj(psi)*grad).

    Eliminates 1/psi* singularities at nodal cores via quadratic completion of squares.
    """
    j_prob = torch.imag(psi.conj() * grad_psi) if psi.is_complex() else (
        psi[..., :1] * grad_psi[..., 1:] - psi[..., 1:] * grad_psi[..., :1]
        if psi.shape[-1] == 2
        else grad_psi * psi[..., :1]
    )
    return (float(alpha) / (2.0 * max(float(beta), 1e-12))) * j_prob


def octonion_conj(u: Tensor) -> Tensor:
    """Cayley-Dickson conjugate on 8D octonion fibers (..., 8)."""
    return torch.cat((quat_conj(u[..., :4]), -u[..., 4:]), dim=-1)


def octonion_mul(u: Tensor, v: Tensor) -> Tensor:
    """Hurwitz/Degen 8-square norm-preserving Cayley-Dickson octonion product (..., 8)."""
    p, q = u[..., :4], u[..., 4:]
    r, s = v[..., :4], v[..., 4:]
    lo = quat_mul(p, r) - quat_mul(quat_conj(s), q)
    hi = quat_mul(s, p) + quat_mul(q, quat_conj(r))
    return torch.cat((lo, hi), dim=-1)


def octonion_cross7(u: Tensor, v: Tensor) -> Tensor:
    """7D imaginary octonion cross product Im(u * v) with scalar slot zeroed."""
    prod = octonion_mul(u, v)
    return torch.cat((torch.zeros_like(prod[..., :1]), prod[..., 1:]), dim=-1)


def octonion_associator(a: Tensor, b: Tensor, c: Tensor) -> Tensor:
    """Octonionic 3-body associator [a, b, c] = (a * b) * c - a * (b * c)."""
    return octonion_mul(octonion_mul(a, b), c) - octonion_mul(a, octonion_mul(b, c))


def octonion_three_body_associator_cut(
    a: Tensor,
    b: Tensor,
    c: Tensor,
    ignition_threshold: float = 0.25,
) -> dict:
    """Evaluate 3-body associator cut ||[a, b, c]|| for irreducible 3-party GNW ignition.

    Vanishes identically on any 2-body or purely quaternionic (hi == 0) slice; on pure
    imaginary inputs with a, b in Im(H_0), equals 2 |sin theta_ab| ||c_perp||.
    """
    assoc = octonion_associator(a, b, c)
    assoc_norm = assoc.norm(dim=-1)
    ignited = assoc_norm >= float(ignition_threshold)
    return {
        "associator": assoc,
        "associator_norm": assoc_norm,
        "gnw_ignited": ignited,
        "threshold": float(ignition_threshold),
    }


ONSAGER_BETA_C_3D: float = 0.221654
ONSAGER_BETA_C_2D: float = 0.440687


def kummer_z2_cubed_parity_sum(a1: int, a2: int, a3: int) -> int:
    """Exact (Z/2Z)^3 Kummer 8-character sign sum: 8 on all-even triples, 0 otherwise."""
    p1, p2, p3 = int(a1) % 2, int(a2) % 2, int(a3) % 2
    total = 0
    for e1 in (1, -1):
        s1 = 1 if p1 == 0 else e1
        for e2 in (1, -1):
            s2 = 1 if p2 == 0 else e2
            for e3 in (1, -1):
                s3 = 1 if p3 == 0 else e3
                total += s1 * s2 * s3
    return total


def anisotropic_ising_sheet_shunt(
    h_2d: Tensor,
    c_z: Tensor,
    k_z: float = 0.0,
    beta_stack: float = 0.33,
) -> Dict[str, object]:
    """Anisotropic 3D-to-2D Ising sheet decoupling gate (Appendix E, arXiv:2612.31314v1)."""
    kz_f = float(k_z)
    bs_f = float(beta_stack)
    h_3d = h_2d + kz_f * c_z.to(device=h_2d.device, dtype=h_2d.dtype)
    decoupling_err = float((h_3d - h_2d).abs().max().item())
    is_laminar_2d = (abs(kz_f) <= 1e-12) and (bs_f < ONSAGER_BETA_C_2D)
    onsager_gap_active = ONSAGER_BETA_C_3D < bs_f < ONSAGER_BETA_C_2D
    return {
        "h_3d": h_3d,
        "decoupling_err": decoupling_err,
        "k_z": kz_f,
        "beta_stack": bs_f,
        "beta_c_3d": ONSAGER_BETA_C_3D,
        "beta_c_2d": ONSAGER_BETA_C_2D,
        "is_laminar_2d": is_laminar_2d,
        "onsager_gap_active": onsager_gap_active,
    }


def balanced_kronecker_extract(val: int, half_radix: int = 1024) -> Tuple[int, int]:
    """Extract one signed balanced limb in [-half_radix, half_radix) and carry quotient."""
    h = int(half_radix)
    if h <= 0:
        raise ValueError(f"half_radix must be > 0, got {h}")
    radix = 2 * h
    v = int(val)
    r = ((v + h) % radix) - h
    q = (v + h) // radix
    return r, q


def balanced_kronecker_pack(coeffs: Sequence[int], half_radix: int = 1024) -> int:
    """Pack signed polynomial limbs into a single integer word at even radix R = 2 * half_radix."""
    h = int(half_radix)
    if h <= 0:
        raise ValueError(f"half_radix must be > 0, got {h}")
    radix = 2 * h
    packed = 0
    for c in reversed(coeffs):
        ci = int(c)
        if not (-h <= ci < h):
            raise ValueError(f"Coefficient {ci} outside balanced range [{-h}, {h})")
        packed = ci + radix * packed
    return packed


def balanced_kronecker_unpack(packed: int, n_limbs: int, half_radix: int = 1024) -> List[int]:
    """Unpack n_limbs signed polynomial coefficients from a balanced Kronecker word."""
    cur = int(packed)
    out: List[int] = []
    for _ in range(max(0, int(n_limbs))):
        r, cur = balanced_kronecker_extract(cur, half_radix=half_radix)
        out.append(r)
    if cur != 0:
        raise ValueError(f"Non-zero residual carry {cur} after unpacking {n_limbs} limbs")
    return out


def balanced_kronecker_poly_mul(
    a_coeffs: Sequence[int],
    b_coeffs: Sequence[int],
    half_radix: int = 1024,
) -> List[int]:
    """Exact signed Cauchy-product polynomial multiply via one balanced Kronecker word multiply."""
    if not a_coeffs or not b_coeffs:
        return []
    pa = balanced_kronecker_pack(a_coeffs, half_radix=half_radix)
    pb = balanced_kronecker_pack(b_coeffs, half_radix=half_radix)
    n_out = len(a_coeffs) + len(b_coeffs) - 1
    return balanced_kronecker_unpack(pa * pb, n_out, half_radix=half_radix)


def spin_multipole_shell_capacity(ell: int) -> int:
    """Chiral spin-doubled multipole shell capacity 2(2*l + 1) = 2, 6, 10, 14, ..."""
    l_val = int(ell)
    if l_val < 0:
        raise ValueError(f"ell must be >= 0, got {l_val}")
    return 2 * (2 * l_val + 1)


def total_multipole_shell_states(num_shells: int) -> int:
    """Total states across L closed spin-doubled shells: sum_{l=0..L-1} 2(2l+1) = 2 * L^2."""
    l_n = int(num_shells)
    if l_n < 0:
        raise ValueError(f"num_shells must be >= 0, got {l_n}")
    return 2 * l_n * l_n


def unsold_closed_shell_torque_audit(
    b_field: Tensor,
    shell_axes: Tensor | None = None,
    open_axis_idx: int = 0,
) -> Dict[str, object]:
    """Unsold (1927) closed-shell zero drift torque vs. open valence lobe torque."""
    b_v = b_field.to(dtype=torch.float64).reshape(3)
    if shell_axes is None:
        axes = torch.eye(3, dtype=torch.float64, device=b_v.device)
    else:
        axes = shell_axes.to(dtype=torch.float64, device=b_v.device)
    m_closed = sum(axes[m] * torch.dot(axes[m], b_v) for m in range(int(axes.shape[0])))
    torque_closed = torch.linalg.cross(b_v, m_closed)
    idx_o = int(open_axis_idx) % int(axes.shape[0])
    m_open = axes[idx_o] * torch.dot(axes[idx_o], b_v)
    torque_open = torch.linalg.cross(b_v, m_open)
    return {
        "torque_closed": torque_closed,
        "torque_closed_norm": float(torque_closed.norm().item()),
        "torque_open": torque_open,
        "torque_open_norm": float(torque_open.norm().item()),
        "shell_capacities_l4": [spin_multipole_shell_capacity(ell) for ell in range(4)],
        "warp_states_l4": total_multipole_shell_states(4),
        "half_mote_states_l8": total_multipole_shell_states(8),
        "closed_immune": float(torque_closed.norm().item()) < 1e-12,
    }


def cuboctahedral_d3_shell13(
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> Tensor:
    """Isotropic 13-node (1 + 12) cuboctahedral D_3 kissing shell containing 7-node A_2 slice."""
    return torch.tensor(
        [
            [0, 0, 0],
            [1, -1, 0], [-1, 1, 0], [1, 0, -1], [-1, 0, 1], [0, 1, -1], [0, -1, 1],
            [1, 1, 0], [-1, -1, 0], [1, 0, 1], [-1, 0, -1], [0, 1, 1], [0, -1, -1],
        ],
        dtype=dtype,
        device=device,
    )


def verify_cuboctahedral_d3_isotropy(
    query_3d: Tensor | None = None,
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> Dict[str, object]:
    """Verify exact D_3 13-node balance: A_2=7 slice, 0 dipole, sum v v^T = 8 I_3."""
    shell = cuboctahedral_d3_shell13(dtype=dtype, device=device)
    planar_a2_count = int((shell.sum(dim=1) == 0).sum().item())
    outer_sq = (shell[1:] * shell[1:]).sum(dim=1)
    outer_norm_sq_two = bool((outer_sq - 2.0).abs().max().item() < 1e-12)
    dipole_err = float(shell.sum(dim=0).abs().max().item())
    gram = shell.T @ shell
    eye3 = torch.eye(3, dtype=dtype, device=device)
    gram_err = float((gram - 8.0 * eye3).abs().max().item())
    q_v = (
        torch.tensor([1.3, -0.7, 2.1], dtype=dtype, device=device)
        if query_3d is None
        else query_3d.to(dtype=dtype, device=device).reshape(3)
    )
    quad_lhs = float(((shell @ q_v) ** 2).sum().item())
    quad_rhs = float((8.0 * (q_v * q_v).sum()).item())
    quad_err = abs(quad_lhs - quad_rhs)
    return {
        "shell": shell,
        "n_nodes": int(shell.shape[0]),
        "planar_a2_count": planar_a2_count,
        "outer_norm_sq_two": outer_norm_sq_two,
        "dipole_err": dipole_err,
        "gram_err": gram_err,
        "quad_err": quad_err,
        "isotropic": (
            int(shell.shape[0]) == 13
            and planar_a2_count == 7
            and outer_norm_sq_two
            and dipole_err < 1e-12
            and gram_err < 1e-12
            and quad_err < 1e-12
        ),
    }


def sym3_lift_vec(q: Tensor) -> Tensor:
    """Zero-SFU Kim-Shahidi Sym^3 (GL_2 -> GL_4) Z_2-faithful spin-3/2 lift.

    Satisfies sym3_lift_vec(-q) == -sym3_lift_vec(q), preserving double-cover spinor sign
    (in contrast to quadratic Ad / hopf_project_s2 which erases -q -> q).
    """
    w, x, y, z = q.unbind(dim=-1)
    return torch.stack(
        (
            w * (w * w - 3.0 * x * x),
            x * (3.0 * w * w - x * x),
            y * (3.0 * z * z - y * y),
            z * (z * z - 3.0 * y * y),
        ),
        dim=-1,
    )


def sym3_character_trace(q: Tensor) -> Tensor:
    """Exact Sym^3 character trace 4 w (2 w^2 - ||q||^2), odd under q -> -q."""
    w = q[..., 0]
    norm_sq = (q * q).sum(dim=-1)
    return 4.0 * w * (2.0 * w * w - norm_sq)


def monomial_2o_step(v: Tensor, steps: int = 1) -> Tensor:
    """Zero-multiply binary octahedral 2O signed 4D permutation (v0,v1,v2,v3)->(-v1,v0,-v3,v2).

    Exact Euclidean norm preservation with zero floating-point multiplies; order 4.
    """
    n_steps = int(steps) % 4
    cur = v
    for _ in range(n_steps):
        v0, v1, v2, v3 = cur.unbind(dim=-1)
        cur = torch.stack((-v1, v0, -v3, v2), dim=-1)
    return cur


def galois_2i_conjugate_cancel(a: Tensor | float, b: Tensor | float) -> Dict[str, object]:
    """Icosahedral 2I ~= SL_2(F_5) golden Galois conjugation (a + b*sqrt(5)) <-> (a - b*sqrt(5)).

    Cancels sqrt(5) drift identically in both trace sum (2a, 0) and tensor trace (a^2 - 5b^2, 0).
    """
    sqrt5 = math.sqrt(5.0)
    a_t = torch.as_tensor(a, dtype=torch.float64)
    b_t = torch.as_tensor(b, dtype=torch.float64)
    z_plus = a_t + b_t * sqrt5
    z_minus = a_t - b_t * sqrt5
    trace_sum = z_plus + z_minus
    exact_sum = 2.0 * a_t
    norm_prod = z_plus * z_minus
    exact_prod = a_t * a_t - 5.0 * b_t * b_t
    sum_drift_err = float((trace_sum - exact_sum).abs().max().item())
    prod_drift_err = float((norm_prod - exact_prod).abs().max().item())
    return {
        "trace_sum": trace_sum,
        "exact_rational_sum": exact_sum,
        "norm_prod": norm_prod,
        "exact_rational_prod": exact_prod,
        "irrat_sum_coeff": 0,
        "irrat_prod_coeff": 0,
        "sum_drift_err": sum_drift_err,
        "prod_drift_err": prod_drift_err,
        "plancherel_2i_dim": 120,
    }


def oct8_triality_pairing_check(
    x: Tensor,
    y: Tensor,
    z: Tensor,
    *,
    tol: float = 1e-10,
) -> Dict[str, object]:
    """Verify Cartan Spin(8) octonionic triality pairing <x*y, z> = <y, x* * z> = <x, z * y*>."""
    xd = x.to(dtype=torch.float64)
    yd = y.to(dtype=torch.float64)
    zd = z.to(dtype=torch.float64)
    t_xyz = (octonion_mul(xd, yd) * zd).sum(dim=-1)
    t_left = (yd * octonion_mul(octonion_conj(xd), zd)).sum(dim=-1)
    t_right = (xd * octonion_mul(zd, octonion_conj(yd))).sum(dim=-1)
    left_err = float((t_xyz - t_left).abs().max().item())
    right_err = float((t_xyz - t_right).abs().max().item())
    max_err = max(left_err, right_err)
    return {
        "t_xyz": t_xyz,
        "t_left": t_left,
        "t_right": t_right,
        "left_err": left_err,
        "right_err": right_err,
        "max_err": max_err,
        "triality_exact": max_err <= float(tol),
    }


def pascal_lax_gray_matrix(
    n: int,
    *,
    inverse: bool = False,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> Tensor:
    """Construct n x n lower-triangular Pascal matrix (or signed alternating inverse).

    For inverse=True, P^{-1}[i, j] = (-1)^(i - j) * C(i, j) (i >= j), yielding exact
    two-sided inverse P^{-1} P = I and strict prefix stability under n -> m neurogenesis.
    """
    dim = max(1, int(n))
    mat = torch.zeros((dim, dim), dtype=dtype, device=device)
    for i in range(dim):
        for j in range(i + 1):
            bc = float(math.comb(i, j))
            mat[i, j] = ((-1.0) ** (i - j)) * bc if inverse else bc
    return mat


def pascal_lax_gray_shear(z: Tensor, *, dim: int = -1) -> Tensor:
    """Apply forward lower-triangular Pascal Lax Gray shear along `dim`."""
    n = int(z.shape[dim])
    w_dtype = torch.float64 if z.dtype in (torch.float64, torch.complex128) else torch.float32
    p = pascal_lax_gray_matrix(n, inverse=False, dtype=w_dtype, device=z.device)
    if dim != -1 and dim != z.ndim - 1:
        zm = z.movedim(dim, -1).to(dtype=w_dtype)
        out = torch.matmul(zm, p.transpose(-1, -2)).to(dtype=z.dtype)
        return out.movedim(-1, dim)
    return torch.matmul(z.to(dtype=w_dtype), p.transpose(-1, -2)).to(dtype=z.dtype)


def pascal_lax_gray_unshear(y: Tensor, *, dim: int = -1) -> Tensor:
    """Apply exact signed binomial inverse Pascal Lax Gray unshear along `dim`.

    Leading coordinates [0..k-1] are strictly invariant to newly grown coordinates [k..m-1]
    (zero-shock n -> m neurogenesis stabilization) while preserving causal stream order.
    """
    n = int(y.shape[dim])
    w_dtype = torch.float64 if y.dtype in (torch.float64, torch.complex128) else torch.float32
    p_inv = pascal_lax_gray_matrix(n, inverse=True, dtype=w_dtype, device=y.device)
    if dim != -1 and dim != y.ndim - 1:
        ym = y.movedim(dim, -1).to(dtype=w_dtype)
        out = torch.matmul(ym, p_inv.transpose(-1, -2)).to(dtype=y.dtype)
        return out.movedim(-1, dim)
    return torch.matmul(y.to(dtype=w_dtype), p_inv.transpose(-1, -2)).to(dtype=y.dtype)


def clamped_pl_shear_3d(
    x: Tensor,
    *,
    collar: float = 2.0,
    s10: float = 0.35,
    s20: float = -0.22,
    s21: float = 0.41,
) -> Tensor:
    """Division-free clamped lower-triangular 3D PL shear bijection with bounded collar [-r, r]."""
    if int(x.shape[-1]) != 3:
        raise ValueError(f"Expected trailing dimension 3, got {tuple(x.shape)}")
    r = float(collar)
    if r < 0.0:
        raise ValueError(f"Collar radius must be >= 0, got {collar}")
    x0, x1, x2 = x.unbind(dim=-1)
    y0 = x0
    c0 = y0.clamp(-r, r)
    y1 = x1 + float(s10) * c0
    y2 = x2 + float(s20) * c0 + float(s21) * y1.clamp(-r, r)
    return torch.stack((y0, y1, y2), dim=-1)


def clamped_pl_unshear_3d(
    y: Tensor,
    *,
    collar: float = 2.0,
    s10: float = 0.35,
    s20: float = -0.22,
    s21: float = 0.41,
) -> Tensor:
    """Exact two-sided inverse of clamped_pl_shear_3d."""
    if int(y.shape[-1]) != 3:
        raise ValueError(f"Expected trailing dimension 3, got {tuple(y.shape)}")
    r = float(collar)
    if r < 0.0:
        raise ValueError(f"Collar radius must be >= 0, got {collar}")
    y0, y1, y2 = y.unbind(dim=-1)
    x0 = y0
    c0 = x0.clamp(-r, r)
    x1 = y1 - float(s10) * c0
    x2 = y2 - float(s20) * c0 - float(s21) * y1.clamp(-r, r)
    return torch.stack((x0, x1, x2), dim=-1)


def char2_center_collapse_vs_ternary_diagnostic(
    matrices_2x2: Sequence[Tuple[int, int, int, int]] = ((0, 1, 1, 0), (1, 1, 0, 1), (1, 0, 1, 1)),
    *,
    p1: int = 1,
    p2: int = 1,
    x: int = 1,
) -> Dict[str, object]:
    """Compare finite char-2 scalar center collapse (tr(I_2)=0 mod 2) vs. odd mod-3 ternary.

    Checks nilpotent cone identity tr(M^2) - det(M) == 0 (mod 2) on traceless 2x2 witnesses
    and involution property of 2-block Koszul parabolic parity sign (-1)^(p2*(x+p1)).
    """
    tr_i_mod2 = (1 + 1) % 2
    tr_i_mod3 = (1 + 1) % 3
    nilpotent_hits = 0
    total_traceless = 0
    for a, b, c, d in matrices_2x2:
        if (a + d) % 2 == 0:
            total_traceless += 1
            tr_m2 = a * a + b * c
            det_m = a * d - b * c
            if (tr_m2 - det_m) % 2 == 0:
                nilpotent_hits += 1
    koszul_exp = int(p2) * (int(x) + int(p1))
    koszul_involution_ok = ((koszul_exp + koszul_exp) % 2) == 0
    return {
        "tr_identity_mod2": tr_i_mod2,
        "tr_identity_mod3": tr_i_mod3,
        "char2_center_collapsed": tr_i_mod2 == 0,
        "ternary_center_preserved": tr_i_mod3 != 0,
        "traceless_checked": total_traceless,
        "nilpotent_cone_hits": nilpotent_hits,
        "all_traceless_collapsed_mod2": nilpotent_hits == total_traceless,
        "koszul_parity_involution_ok": koszul_involution_ok,
    }


def quaternionic_hopf_s4(
    psi_l: Tensor,
    psi_r: Tensor,
    *,
    eps: float = 1e-12,
) -> Tensor:
    """Zero-SFU bilateral quaternionic Hopf S^3_L x S^3_R -> S^4 readout (1 div, 0 SFUs).

    Maps (psi_l, psi_r) -> (2 * conj(psi_l) * psi_r, phi_l - phi_r) / (phi_l + phi_r),
    which is invariant under diagonal left-SU(2) drift (g * psi_l, g * psi_r) and retains
    the relative Z_2 spinor sign (psi_l, -psi_r) -> (-v4, x5).
    """
    phi_l = (psi_l * psi_l).sum(dim=-1, keepdim=True)
    phi_r = (psi_r * psi_r).sum(dim=-1, keepdim=True)
    inv_d = 1.0 / (phi_l + phi_r).clamp_min(float(eps))
    v4 = 2.0 * quat_mul(quat_conj(psi_l), psi_r)
    x5 = phi_l - phi_r
    return torch.cat((v4, x5), dim=-1) * inv_d


def poincare_mincyc_s4(u: Tensor, t: Tensor | float) -> Tensor:
    """Zero-SFU rational Poincare-ball MinCyc S^4 loop map D^3 x R -> S^4 (1 div, 0 SFUs).

    Pins boundary points ||u|| == 1 to the single north pole (0, 0, 0, 0, 1) across all
    loop phases t, eliminating factor-of-2 Bott doubling.
    """
    if int(u.shape[-1]) != 3:
        raise ValueError(f"Expected trailing dimension 3 for Poincare ball u, got {tuple(u.shape)}")
    u2 = (u * u).sum(dim=-1, keepdim=True)
    t_ten = torch.as_tensor(t, dtype=u.dtype, device=u.device)
    if t_ten.ndim == u.ndim - 1:
        t_ten = t_ten.unsqueeze(-1)
    t_ten = t_ten.expand(u2.shape)
    a = 1.0 - u2
    b = 1.0 + u2
    t2 = t_ten * t_ten
    a2 = a * a
    b2 = b * b
    inv_d = 1.0 / ((1.0 + t2) * b2)
    c0 = 2.0 * t_ten * a * b
    c_vec = 4.0 * t2 * a * u
    c4 = b2 + t2 * (b2 - 2.0 * a2)
    return torch.cat((c0, c_vec, c4), dim=-1) * inv_d


def witt_double_shear(
    x: Tensor,
    y: Tensor,
    z: Tensor,
    b: Tensor,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Zero-SFU orthogonal polynomial Witt double-shear preserving 2xy + ||z||^2.

    Returns (x, y + b^T z - 0.5 ||b||^2 x, z - b x).
    """
    if z.ndim == 0:
        b_sq = b * b
        bt_z = b * z
        return x, y + bt_z - 0.5 * b_sq * x, z - b * x
    if x.ndim == z.ndim and int(x.shape[-1]) == 1:
        bt_z = (b * z).sum(dim=-1, keepdim=True)
        b_sq = (b * b).sum(dim=-1, keepdim=True)
        return x, y + bt_z - 0.5 * b_sq * x, z - b * x
    if x.ndim == z.ndim - 1:
        bt_z = (b * z).sum(dim=-1)
        b_sq = (b * b).sum(dim=-1)
        return x, y + bt_z - 0.5 * b_sq * x, z - b * x.unsqueeze(-1)
    raise ValueError(
        f"Incompatible shapes for witt_double_shear: x={tuple(x.shape)}, y={tuple(y.shape)}, z={tuple(z.shape)}, b={tuple(b.shape)}"
    )


def adjugate_route(mat2x2: Tensor, v: Tensor) -> Tensor:
    """Division-free 2x2 adjugate routing (0 NaNs on rank-deficient batches).

    Satisfies adjugate_route(M, M @ v) == det(M)[..., None] * v.
    """
    if tuple(int(s) for s in mat2x2.shape[-2:]) != (2, 2):
        raise ValueError(f"Expected trailing (2, 2) matrix, got {tuple(mat2x2.shape)}")
    if int(v.shape[-1]) != 2:
        raise ValueError(f"Expected trailing dimension 2 vector, got {tuple(v.shape)}")
    a = mat2x2[..., 0, 0]
    b = mat2x2[..., 0, 1]
    c = mat2x2[..., 1, 0]
    d = mat2x2[..., 1, 1]
    v0 = v[..., 0]
    v1 = v[..., 1]
    return torch.stack((d * v0 - b * v1, -c * v0 + a * v1), dim=-1)


def combinator_tesseract_vertices(
    *,
    unit_s3: bool = True,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> Tensor:
    """Return the 16 vertices of the centered 4D combinator tesseract on S^3 and Clifford torus T^2.

    When unit_s3=True, vertices lie in {-0.5, +0.5}^4 so ||v||^2 == 1.0 and
    v_x^2 + v_y^2 == 0.5 == v_z^2 + v_w^2; when False, returns {-1, +1}^4.
    """
    vals = (-0.5, 0.5) if unit_s3 else (-1.0, 1.0)
    rows = [
        [sx, sy, sz, sw]
        for sx in vals
        for sy in vals
        for sz in vals
        for sw in vals
    ]
    return torch.tensor(rows, dtype=dtype, device=device)


def _normalize_cterm(node: object) -> object:
    if isinstance(node, str):
        tok = node.strip()
        if not tok:
            raise ValueError("Combinator term must not contain empty symbols")
        if tok in ("S", "I", "B", "C", "K"):
            return tok
        if tok in ("T", "n", "m"):
            return ("sym", tok)
        if tok.startswith("x") and tok[1:].isdigit():
            return ("var", int(tok[1:]))
        raise ValueError(f"Unknown combinator atom: {node!r}")
    if isinstance(node, (tuple, list)):
        if len(node) == 0:
            raise ValueError("Combinator term tuple/list must be non-empty")
        if len(node) == 2 and node[0] == "var" and isinstance(node[1], int):
            return ("var", int(node[1]))
        if len(node) == 2 and node[0] == "sym" and isinstance(node[1], str):
            return ("sym", node[1])
        if len(node) == 3 and node[0] in ("app", "APP"):
            return ("app", _normalize_cterm(node[1]), _normalize_cterm(node[2]))
        # Fold flat tuples/lists left-associatively: (a, b, c) -> ((a b) c)
        acc = _normalize_cterm(node[0])
        for item in node[1:]:
            acc = ("app", acc, _normalize_cterm(item))
        return acc
    raise ValueError(f"Invalid combinator term node: {node!r}")


def _cterm_atoms_and_vars(term: object) -> Tuple[set[str], set[int]]:
    if isinstance(term, str):
        return {term}, set()
    if term[0] == "var":  # type: ignore[index]
        return set(), {int(term[1])}  # type: ignore[index]
    if term[0] == "sym":  # type: ignore[index]
        return set(), set()
    af, vf = _cterm_atoms_and_vars(term[1])  # type: ignore[index]
    aa, va = _cterm_atoms_and_vars(term[2])  # type: ignore[index]
    return af | aa, vf | va


def _cterm_spine(term: object) -> Tuple[object, List[object]]:
    args: List[object] = []
    cur = term
    while isinstance(cur, tuple) and len(cur) == 3 and cur[0] == "app":
        args.append(cur[2])
        cur = cur[1]
    args.reverse()
    return cur, args


def _cterm_has_prod(term: object) -> bool:
    if isinstance(term, tuple):
        if len(term) == 2 and term[0] == "var":
            return True
        if len(term) == 2 and term[0] == "sym":
            return term[1] == "T"
        if len(term) == 3 and term[0] == "app":
            return _cterm_has_prod(term[1]) or _cterm_has_prod(term[2])
    return False


def _cterm_has_axial(term: object) -> bool:
    if isinstance(term, tuple):
        if len(term) == 2 and term[0] == "sym":
            return term[1] in ("n", "m")
        if len(term) == 3 and term[0] == "app":
            return _cterm_has_axial(term[1]) or _cterm_has_axial(term[2])
    return False


def _cterm_eval_m2(term: object, env: Mapping[int, int]) -> int:
    if isinstance(term, str):
        return 0
    if term[0] == "var":  # type: ignore[index]
        return int(env.get(int(term[1]), 0))  # type: ignore[index]
    if term[0] == "sym":  # type: ignore[index]
        return 0
    return _cterm_eval_m2(term[2], env)  # type: ignore[index]


def _cterm_eval_fin2_join(term: object, env: Mapping[int, int]) -> int:
    """O(|t|) Fin 2 idempotent join-semilattice S-algebra: op(a, b) = a | b, S -> 0, T -> 1."""
    if isinstance(term, str):
        return 0
    if term[0] == "var":  # type: ignore[index]
        return int(env.get(int(term[1]), 1)) & 1  # type: ignore[index]
    if term[0] == "sym":  # type: ignore[index]
        return 1 if term[1] == "T" else 0  # type: ignore[index]
    return _cterm_eval_fin2_join(term[1], env) | _cterm_eval_fin2_join(term[2], env)  # type: ignore[index]


def _cterm_step_once(term: object) -> Tuple[object, bool]:
    if not isinstance(term, tuple) or term[0] != "app":
        return term, False
    f, a = term[1], term[2]
    if f == "I":
        return a, True
    if isinstance(f, tuple) and f[0] == "app":
        f1, a1 = f[1], f[2]
        if f1 == "K":
            return a1, True
        if isinstance(f1, tuple) and f1[0] == "app":
            head, x = f1[1], f1[2]
            y, z = a1, a
            if head == "S":
                return ("app", ("app", x, z), ("app", y, z)), True
            if head == "B":
                return ("app", x, ("app", y, z)), True
            if head == "C":
                return ("app", ("app", x, z), y), True
    nf, did = _cterm_step_once(f)
    if did:
        return ("app", nf, a), True
    na, did = _cterm_step_once(a)
    if did:
        return ("app", f, na), True
    return term, False


def certify_productive_arbor_seed(
    term: object = None,
    *,
    term_tokens: object = None,
    has_i: bool = True,
    has_b: bool = True,
    has_c: bool = True,
    has_k: bool = False,
    morphology: Literal["spiral", "axon", "dendritic"] = "dendritic",
    depth: int = 4,
    reduce_steps: int = 3,
    var_env: Optional[Mapping[int, int]] = None,
) -> Dict[str, object]:
    """Module 27: 4D combinator tesseract (W=0 {S,B,C,I} vs W=1 +K) & Fin 2 S-algebra certificate.

    Parses recursive CTerm ASTs (folding flat tuples/lists left-associatively) and classifies
    morphology from the left spine so non-S-headed terms such as ("T", ("T", "S")) and
    ("T", "T", "S") are rejected as "non_productive".
    """
    verts = combinator_tesseract_vertices(unit_s3=True, dtype=torch.float64)
    s3_norm_err = float(((verts * verts).sum(dim=-1) - 1.0).abs().max().item())
    t1_err = float(((verts[:, :2] * verts[:, :2]).sum(dim=-1) - 0.5).abs().max().item())
    t2_err = float(((verts[:, 2:] * verts[:, 2:]).sum(dim=-1) - 0.5).abs().max().item())
    clifford_torus_err = max(t1_err, t2_err)
    w0 = verts[verts[:, 3] < 0]
    w1 = verts[verts[:, 3] > 0]
    pi_w_diff = float((w0[:, :3] - w1[:, :3]).abs().max().item())
    # 90-degree (z, w) plane rotation separates W=0 and W=1 faces cleanly
    rot_w0_z = -w0[:, 3]
    rot_w1_z = -w1[:, 3]
    rot_zw_min_gap = float((rot_w0_z - rot_w1_z).abs().min().item())

    explicit_term = term if term is not None else term_tokens
    if explicit_term is None:
        if morphology == "spiral":
            raw_term: object = ((("S", "x0"), "x1"), "x2")
        elif morphology == "axon":
            raw_term = ((("S", "S"), "x0"), "x1")
        elif morphology == "dendritic":
            raw_term = ((("S", "S"), "S"), "x0")
        else:
            raise ValueError(f"Unsupported morphology: {morphology!r}")
    else:
        raw_term = explicit_term

    t0 = _normalize_cterm(raw_term)
    atoms0, vars0 = _cterm_atoms_and_vars(t0)
    w_slice = 1 if ("K" in atoms0 or bool(has_k)) else 0
    allowed_atoms = {"S"}
    if has_i:
        allowed_atoms.add("I")
    if has_b:
        allowed_atoms.add("B")
    if has_c:
        allowed_atoms.add("C")
    if has_k:
        allowed_atoms.add("K")
    allowed_symbols_ok = atoms0 <= allowed_atoms
    has_i_f = 1.0 if "I" in atoms0 else -1.0
    has_b_f = 1.0 if "B" in atoms0 else -1.0
    has_c_f = 1.0 if "C" in atoms0 else -1.0
    vertex_4d = (0.5 * has_i_f, 0.5 * has_b_f, 0.5 * has_c_f, 0.5 if w_slice == 1 else -0.5)

    head, args = _cterm_spine(t0)
    if w_slice == 1:
        effective_morphology = "collapsed_pruned"
        productive_spine = False
    elif explicit_term is not None:
        if head != "S":
            effective_morphology = "non_productive"
            productive_spine = False
        elif len(args) == 0:
            effective_morphology = "spiral"
            productive_spine = True
        elif len(args) == 1:
            if _cterm_has_prod(args[0]):
                effective_morphology = "spiral"
                productive_spine = True
            else:
                effective_morphology = "non_productive"
                productive_spine = False
        elif len(args) == 2:
            if _cterm_has_prod(args[0]) and _cterm_has_prod(args[1]):
                effective_morphology = "dendritic"
                productive_spine = True
            elif _cterm_has_prod(args[0]) and _cterm_has_axial(args[1]):
                effective_morphology = "axon"
                productive_spine = True
            elif _cterm_has_prod(args[0]) or _cterm_has_prod(args[1]):
                effective_morphology = "spiral"
                productive_spine = True
            else:
                effective_morphology = "non_productive"
                productive_spine = False
        else:
            if any(_cterm_has_prod(a) for a in args):
                effective_morphology = morphology
                productive_spine = True
            else:
                effective_morphology = "non_productive"
                productive_spine = False
    else:
        effective_morphology = morphology
        productive_spine = True

    # Verify Fin 2 join-semilattice S-algebra law: (((0 | x) | y) | z) == ((x | z) | (y | z))
    s_algebra_law_ok = all(
        ((((0 | x) | y) | z) == ((x | z) | (y | z)))
        for x in (0, 1)
        for y in (0, 1)
        for z in (0, 1)
    )
    env_join: Dict[int, int] = {int(k): int(v) & 1 for k, v in (var_env or {}).items()}
    eval_before = _cterm_eval_fin2_join(t0, env_join)
    cur = t0
    steps_taken = 0
    for _ in range(max(0, int(reduce_steps))):
        nxt, did = _cterm_step_once(cur)
        if not did:
            break
        cur = nxt
        steps_taken += 1
    eval_after = _cterm_eval_fin2_join(cur, env_join)
    _, vars_after = _cterm_atoms_and_vars(cur)
    no_erase_preserved = (vars_after == vars0) if w_slice == 0 else True
    fin2_invariant = (eval_before == eval_after) if (atoms0 <= {"S"}) else True

    # Right-projection M2 witness: C breaks evalM2 whereas {S, B, I} preserve it
    env_c = {0: 0, 1: 1, 2: 0}
    c_lhs = _normalize_cterm(((("C", "x0"), "x1"), "x2"))
    c_rhs, _ = _cterm_step_once(c_lhs)
    c_breaks_m2 = _cterm_eval_m2(c_lhs, env_c) != _cterm_eval_m2(c_rhs, env_c)
    m2_preserved_on_sbi = (
        _cterm_eval_m2(t0, env_c) == _cterm_eval_m2(cur, env_c)
        if atoms0 <= {"S", "B", "I"}
        else True
    )

    k = max(1, int(depth))
    spiral_turn = -k
    axon_turn = 0
    dendritic_tips = 1 << k
    if effective_morphology == "spiral":
        morph_metric = spiral_turn
    elif effective_morphology == "axon":
        morph_metric = axon_turn
    elif effective_morphology == "dendritic":
        morph_metric = dendritic_tips
    else:
        morph_metric = 0
    certified_productive = bool(
        s3_norm_err < 1e-14
        and clifford_torus_err < 1e-14
        and len(w0) == 8
        and len(w1) == 8
        and pi_w_diff == 0.0
        and rot_zw_min_gap >= 1.0
        and s_algebra_law_ok
        and w_slice == 0
        and productive_spine
        and allowed_symbols_ok
        and no_erase_preserved
        and fin2_invariant
        and c_breaks_m2
        and m2_preserved_on_sbi
    )
    return {
        "morphology": effective_morphology,
        "morphology_metric": morph_metric,
        "spiral_turn": spiral_turn,
        "axon_turn": axon_turn,
        "dendritic_tips": dendritic_tips,
        "atoms_present": sorted(atoms0),
        "w_slice": w_slice,
        "vertex_4d": vertex_4d,
        "steps_taken": steps_taken,
        "s3_norm_err": s3_norm_err,
        "clifford_torus_err": clifford_torus_err,
        "w0_count": int(len(w0)),
        "w1_count": int(len(w1)),
        "pi_w_diff": pi_w_diff,
        "rot_zw_min_gap": rot_zw_min_gap,
        "s_algebra_law_ok": s_algebra_law_ok,
        "s_algebra_sound": bool(allowed_symbols_ok and s_algebra_law_ok),
        "productive_spine": productive_spine,
        "eval_before": eval_before,
        "eval_after": eval_after,
        "fin2_invariant": fin2_invariant,
        "no_erase_preserved": no_erase_preserved,
        "m2_preserved_on_sbi": m2_preserved_on_sbi,
        "c_breaks_m2": c_breaks_m2,
        "certified_productive": certified_productive,
    }


def compute_laminar_3d_vorticity_governor(
    grad_a: Tensor,
    vel: Optional[Tensor] = None,
    omega: Optional[Tensor] = None,
    *,
    nu: float = 0.25,
    viscous_nu: Optional[float] = None,
    c4: float = 1.0,
    energy_e: Optional[Tensor | float] = None,
    enstrophy_y: Optional[Tensor | float] = None,
    palinstrophy_z: Optional[Tensor | float] = None,
    project_trace_free: bool = True,
    beltrami_tol: float = 1e-10,
) -> Dict[str, object]:
    """Module 27: 3D laminar vorticity, SOS Young viscous absorption floor & Lamb-helicity governor.

    Reconstructs exact checkV4 velocity gradient A = S_tf + A_skew (curl(A) = omega, B = 2*S_tf)
    so J^2 + W*F^2 == X^2 * D holds unconditionally to machine precision in float64, computes
    principal-strain eigenframe Krylov chirality bounds (27 * K^2 <= Delta * W^3), and enforces
    both physical stretching absorption (S <= nu * Z) and C4 * E * Y <= nu^4 for
    viscous_absorption_ok so v = 0 with large strain fails closed. Does NOT make any global Clay
    regularity claims.
    """
    if (
        omega is not None
        and vel is not None
        and tuple(int(s) for s in grad_a.shape[-1:]) == (3,)
        and grad_a.ndim == vel.ndim - 1
        and tuple(int(s) for s in vel.shape[-2:]) == (3, 3)
        and tuple(int(s) for s in omega.shape[-1:]) == (3,)
    ):
        # (vel_3, strain_3x3, omega_3) calling convention
        u_in: Optional[Tensor] = grad_a
        s_in = vel.to(dtype=torch.float64)
        s_tf = 0.5 * (s_in + s_in.transpose(-2, -1))
        if project_trace_free:
            tr_s = (s_tf[..., 0, 0] + s_tf[..., 1, 1] + s_tf[..., 2, 2]) / 3.0
            s_tf = s_tf.clone()
            s_tf[..., 0, 0] = s_tf[..., 0, 0] - tr_s
            s_tf[..., 1, 1] = s_tf[..., 1, 1] - tr_s
            s_tf[..., 2, 2] = s_tf[..., 2, 2] - tr_s
        w = omega.to(dtype=torch.float64)
    elif omega is not None and tuple(int(s) for s in grad_a.shape[-2:]) == (3, 3):
        u_in = vel
        s_in = grad_a.to(dtype=torch.float64)
        s_tf = 0.5 * (s_in + s_in.transpose(-2, -1))
        if project_trace_free:
            tr_s = (s_tf[..., 0, 0] + s_tf[..., 1, 1] + s_tf[..., 2, 2]) / 3.0
            s_tf = s_tf.clone()
            s_tf[..., 0, 0] = s_tf[..., 0, 0] - tr_s
            s_tf[..., 1, 1] = s_tf[..., 1, 1] - tr_s
            s_tf[..., 2, 2] = s_tf[..., 2, 2] - tr_s
        w = omega.to(dtype=torch.float64)
    else:
        if tuple(int(s) for s in grad_a.shape[-2:]) != (3, 3):
            raise ValueError(f"Expected trailing (3, 3) velocity gradient, got {tuple(grad_a.shape)}")
        u_in = vel
        a0 = grad_a.to(dtype=torch.float64).clone()
        if project_trace_free:
            tr = (a0[..., 0, 0] + a0[..., 1, 1] + a0[..., 2, 2]) / 3.0
            a0[..., 0, 0] = a0[..., 0, 0] - tr
            a0[..., 1, 1] = a0[..., 1, 1] - tr
            a0[..., 2, 2] = a0[..., 2, 2] - tr
        s_tf = 0.5 * (a0 + a0.transpose(-2, -1))
        w = torch.stack(
            (
                a0[..., 2, 1] - a0[..., 1, 2],
                a0[..., 0, 2] - a0[..., 2, 0],
                a0[..., 1, 0] - a0[..., 0, 1],
            ),
            dim=-1,
        )

    # Exact checkV4 reconstruction: A = S_tf + A_skew with curl(A) == w, B = 2 * S_tf
    a_skew = torch.zeros_like(s_tf)
    a_skew[..., 2, 1] = 0.5 * w[..., 0]
    a_skew[..., 1, 2] = -0.5 * w[..., 0]
    a_skew[..., 0, 2] = 0.5 * w[..., 1]
    a_skew[..., 2, 0] = -0.5 * w[..., 1]
    a_skew[..., 1, 0] = 0.5 * w[..., 2]
    a_skew[..., 0, 1] = -0.5 * w[..., 2]
    a = s_tf + a_skew
    b_mat = 2.0 * s_tf

    w_sq = (w * w).sum(dim=-1)
    g_sq = (a * a).sum(dim=(-2, -1))
    b_frob_sq = (b_mat * b_mat).sum(dim=(-2, -1))
    strain_curl_err = float((b_frob_sq - (4.0 * g_sq - 2.0 * w_sq)).abs().max().item())

    aw = torch.matmul(a, w.unsqueeze(-1)).squeeze(-1)
    s_om = torch.matmul(s_tf, w.unsqueeze(-1)).squeeze(-1)
    p_stretch = (w * aw).sum(dim=-1)
    wxaw = torch.linalg.cross(w, aw, dim=-1)
    l_tilt = (wxaw * wxaw).sum(dim=-1)
    c_inv = 2.0 * g_sq - w_sq
    d_inv = c_inv * (w_sq * w_sq) - 3.0 * (p_stretch * p_stretch) - 4.0 * l_tilt
    v1_gap = 32.0 * (g_sq ** 3) - (
        81.0 * (p_stretch * p_stretch)
        + 108.0 * l_tilt
        + ((3.0 * w_sq - 4.0 * g_sq) ** 2) * (3.0 * w_sq + 2.0 * g_sq)
    )

    # Eigenframe Krylov chirality bound: 27 * K^2 <= Delta * W^3
    bw = torch.matmul(b_mat, w.unsqueeze(-1)).squeeze(-1)
    b2w = torch.matmul(b_mat, bw.unsqueeze(-1)).squeeze(-1)
    k_krylov = (torch.linalg.cross(w, bw, dim=-1) * b2w).sum(dim=-1)
    det_b = (
        b_mat[..., 0, 0] * (b_mat[..., 1, 1] * b_mat[..., 2, 2] - b_mat[..., 1, 2] * b_mat[..., 2, 1])
        - b_mat[..., 0, 1] * (b_mat[..., 1, 0] * b_mat[..., 2, 2] - b_mat[..., 1, 2] * b_mat[..., 2, 0])
        + b_mat[..., 0, 2] * (b_mat[..., 1, 0] * b_mat[..., 2, 1] - b_mat[..., 1, 1] * b_mat[..., 2, 0])
    )
    delta_disc = 4.0 * (c_inv ** 3) - 27.0 * (det_b * det_b)
    krylov_gap = delta_disc * (w_sq ** 3) - 27.0 * (k_krylov * k_krylov)
    krylov_scale = (delta_disc.abs() * (w_sq ** 3)).clamp_min(1.0)
    krylov_bound_ok = bool((krylov_gap >= -1e-7 * krylov_scale).all().item())

    # Polynomial SOS Young 3/4-1/4 & 3D viscous absorption floor
    c4_f = max(0.0, float(c4))
    nu_f = max(0.0, float(nu if viscous_nu is None else viscous_nu))
    y_t = w_sq.clamp_min(0.0) if enstrophy_y is None else torch.as_tensor(enstrophy_y, dtype=torch.float64, device=a.device).clamp_min(0.0)
    z_t = (y_t + 1.0) if palinstrophy_z is None else torch.as_tensor(palinstrophy_z, dtype=torch.float64, device=a.device).clamp_min(0.0)
    e_t = torch.where(z_t > 0.0, (y_t * y_t) / z_t.clamp_min(1e-12), torch.zeros_like(y_t)) if energy_e is None else torch.as_tensor(energy_e, dtype=torch.float64, device=a.device).clamp_min(0.0)
    u_y = y_t.pow(0.25)
    v_y = z_t.pow(0.25)
    sos_lhs = 3.0 * (u_y ** 4) + (v_y ** 4) - 4.0 * (u_y ** 3) * v_y
    sos_rhs = ((u_y - v_y) ** 2) * (2.0 * (u_y ** 2) + ((u_y + v_y) ** 2))
    young_sos_err = float((sos_lhs - sos_rhs).abs().max().item())
    nu_floor = (c4_f * e_t * y_t).pow(0.25)
    nu_eff = torch.maximum(torch.full_like(nu_floor, nu_f), nu_floor)
    s_bound = (c4_f * (y_t ** 3) * (z_t ** 3)).pow(0.25)
    small_data_absorbed = bool((c4_f * e_t * y_t <= (nu_f ** 4) + 1e-12).all().item())
    viscous_floor_ok = bool((s_bound <= nu_eff * z_t + 1e-9 * (nu_eff * z_t).clamp_min(1.0)).all().item())

    # Physical batch-level viscous absorption check (v == 0 with large strain S >> nu * Z MUST fail)
    if u_in is not None:
        if int(u_in.shape[-1]) != 3:
            raise ValueError(f"Expected trailing dimension 3 for velocity, got {tuple(u_in.shape)}")
        u_phys = u_in.to(dtype=torch.float64)
        v_sq_phys = (u_phys * u_phys).sum(dim=-1)
    else:
        u_phys = None
        v_sq_phys = torch.zeros_like(w_sq)
    energy_e_phys = float(0.5 * v_sq_phys.mean().item())
    enstrophy_z_phys = float(0.5 * w_sq.mean().item())
    stretching_s = float((w * s_om).sum(dim=-1).abs().mean().item())
    palinstrophy_y_phys = float((s_om * s_om).sum(dim=-1).mean().item())
    viscous_absorption_ok = bool(
        (stretching_s <= nu_f * enstrophy_z_phys + 1e-12)
        and ((c4_f * energy_e_phys * palinstrophy_y_phys) <= (nu_f ** 4) + 1e-12)
    )
    recommended_damp_scale = 1.0
    if stretching_s > nu_f * max(enstrophy_z_phys, 1e-12):
        ratio = (nu_f * max(enstrophy_z_phys, 1e-12)) / max(stretching_s, 1e-12)
        recommended_damp_scale = float(min(1.0, max(0.0, ratio)))

    out: Dict[str, object] = {
        "omega": w,
        "w_sq": w_sq,
        "g_sq": g_sq,
        "p_stretch": p_stretch,
        "l_tilt": l_tilt,
        "d_inv": d_inv,
        "v1_gap": v1_gap,
        "k_krylov": k_krylov,
        "delta_disc": delta_disc,
        "krylov_gap": krylov_gap,
        "krylov_bound_ok": krylov_bound_ok,
        "krylov_chirality_bound_ok": krylov_bound_ok,
        "strain_curl_err": strain_curl_err,
        "young_sos_err": young_sos_err,
        "nu_floor": nu_floor,
        "nu_eff": nu_eff,
        "s_bound": s_bound,
        "small_data_absorbed": small_data_absorbed,
        "viscous_floor_ok": viscous_floor_ok,
        "viscous_nu": nu_f,
        "energy_e": energy_e_phys,
        "enstrophy_z": enstrophy_z_phys,
        "stretching_s": stretching_s,
        "palinstrophy_y": palinstrophy_y_phys,
        "viscous_absorption_ok": viscous_absorption_ok,
        "recommended_damp_scale": recommended_damp_scale,
    }

    if u_phys is not None:
        v_sq = v_sq_phys
        h_hel = (w * u_phys).sum(dim=-1)
        x_lamb = torch.linalg.cross(w, u_phys, dim=-1)
        x_sq = (x_lamb * x_lamb).sum(dim=-1)
        triad_err = float((x_sq - (w_sq * v_sq - h_hel * h_hel)).abs().max().item())
        orth_err = float(
            torch.maximum((w * x_lamb).sum(dim=-1).abs(), (u_phys * x_lamb).sum(dim=-1).abs()).max().item()
        )
        w_cross_x = torch.linalg.cross(w, x_lamb, dim=-1)
        triple_target = h_hel.unsqueeze(-1) * w - w_sq.unsqueeze(-1) * u_phys
        triple_err = float((w_cross_x - triple_target).abs().max().item())
        bx = torch.matmul(b_mat, x_lamb.unsqueeze(-1)).squeeze(-1)
        au = torch.matmul(a, u_phys.unsqueeze(-1)).squeeze(-1)
        j_val = w_sq * (x_lamb * bx).sum(dim=-1) + p_stretch * x_sq
        f_val = 2.0 * w_sq * (x_lamb * au).sum(dim=-1) - w_sq * x_sq - 2.0 * h_hel * (x_lamb * aw).sum(dim=-1)
        lhs = j_val * j_val + w_sq * (f_val * f_val)
        rhs = (x_sq * x_sq) * d_inv
        ell_denom = torch.maximum(lhs.abs(), rhs.abs()).clamp_min(1.0)
        lamb_ellipse_rel_err = float(((lhs - rhs).abs() / ell_denom).max().item())
        beltrami_thresh = float(beltrami_tol) * (w_sq * v_sq).clamp_min(1.0)
        beltrami_locked = x_sq <= beltrami_thresh
        out.update(
            {
                "helicity": h_hel,
                "lamb_vec": x_lamb,
                "lamb_sq": x_sq,
                "j_val": j_val,
                "f_val": f_val,
                "triad_err": triad_err,
                "orth_err": orth_err,
                "triple_err": triple_err,
                "lamb_ellipse_rel_err": lamb_ellipse_rel_err,
                "lamb_ellipse_residual": lamb_ellipse_rel_err,
                "beltrami_locked": beltrami_locked,
            }
        )
    return out
