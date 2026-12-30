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
"""O(N_c) EquivariantFrameReadout with relative holonomy Q_AB and two-sided h3 gauge.

Addresses:
  - Villar et al. (2021) / Weyl completeness: preserves full indexed geometry & chirality.
  - Puny et al. (2022): canonical equivariant frame transport (Q_A, {q_tilde_i}).
  - Reimann et al. (2017): optional anchor weights sourced from directed-simplex sink spinors.
  - Holofield v1.4 gauge rule: lifted h3 packets MUST canonicalize via two-sided conjugation
    Q_A* Phi_GC(y) Q_A so hyperbolic tree-depth q0 = sech(sqrt(c) d_H) stays frame-invariant.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from holofield.spinor_math import (
    hopf_project_s2,
    poincare_to_su2_cayley,
    quat_conj,
    quat_mul,
    solid_angle_van_oosterom,
)


@dataclass
class FramePacket:
    """Paired equivariant packet emitted onto HolographicWaveBus / Holon taps."""

    frame_rotor: Tensor  # Q_A in SU(2), shape (..., 4)
    canonical_states: Tensor  # q_tilde_i in SU(2) or s_tilde_i in S^2, shape (..., N_c, D)
    sink_solid_angles: Tensor | None = None


def relative_holonomy(q_frame_a: Tensor, q_frame_b: Tensor) -> Tensor:
    """Compute diagonal-SU(2)-invariant relative holonomy Q_AB = Q_A* Q_B."""
    return quat_mul(quat_conj(q_frame_a), q_frame_b)


def canonicalize_su2_frame(
    q: Tensor,
    anchor_weights: Tensor | None = None,
    eps: float = 1e-8,
) -> Tuple[Tensor, Tensor]:
    """Sign-free, branch-cut-free SU(2) canonicalization from sink-weighted spinors.

    Under any left action q_i -> U q_i (U in SU(2), including -I), the normalized
    linear combination Q_A = sum(w_i q_i) / ||sum(w_i q_i)|| transforms as Q_A -> U Q_A,
    so q_tilde_i = Q_A* q_i is exact-invariant to machine precision and smooth for gradcheck.

    Args:
        q: Unit spinors (..., N_c, 4).
        anchor_weights: Non-negative sink weights (N_c,) or (..., N_c). Defaults to channel 0-biased.
    Returns:
        (Q_A, q_tilde) with shapes (..., 4) and (..., N_c, 4).
    """
    n_c = q.shape[-2]
    if anchor_weights is None:
        # Smooth non-uniform default favoring low-index / sink channels without cancellation
        w = torch.linspace(1.0, 0.25, n_c, dtype=q.dtype, device=q.device)
        w = w / w.sum()
    else:
        w = anchor_weights.to(dtype=q.dtype, device=q.device)
        w = w / w.sum(dim=-1, keepdim=True).clamp_min(eps)
    while w.ndim < q.ndim - 1:
        w = w.unsqueeze(0)

    comb = (w.unsqueeze(-1) * q).sum(dim=-2)  # (..., 4)
    norm_c = torch.sqrt((comb * comb).sum(dim=-1, keepdim=True) + eps * eps)
    # Smooth fallback to first channel if weighted sum cancels near zero
    q0_fallback = q[..., 0, :]
    use_fallback = (comb * comb).sum(dim=-1, keepdim=True) < (1e-6)
    raw = torch.where(use_fallback, q0_fallback, comb)
    norm_r = torch.sqrt((raw * raw).sum(dim=-1, keepdim=True) + 1e-24)
    q_frame = raw / norm_r
    # Expand frame conjugate to match N_c
    q_tilde = quat_mul(quat_conj(q_frame).unsqueeze(-2).expand_as(q), q)
    return q_frame, q_tilde


def canonicalize_h3_two_sided(
    y: Tensor,
    q_frame: Tensor,
    c: float = 1.0,
) -> Tensor:
    """Mandatory two-sided conjugation gauge for lifted Poincare-ball states.

    Computes q_tilde(y) = Q_A* Phi_GC(y) Q_A === Phi_GC(F_A^T y).
    Unlike one-sided left multiplication, scalar tree-depth q0 = sech(sqrt(c) d_H)
    remains strictly frame-invariant under any rotation R = Ad(U) in SO(3).
    """
    q_lifted = poincare_to_su2_cayley(y, c=c)
    qf = q_frame
    while qf.ndim < q_lifted.ndim:
        qf = qf.unsqueeze(-2)
    qf = qf.expand_as(q_lifted)
    return quat_mul(quat_mul(quat_conj(qf), q_lifted), qf)


def canonicalize_so3_gram_schmidt(
    s: Tensor,
    w1: Tensor | None = None,
    w2: Tensor | None = None,
    eps: float = 1e-12,
) -> Tuple[Tensor, Tensor]:
    """Differentiable O(N_c) right-handed SO(3) frame canonicalization for S^2 vectors."""
    n_c = s.shape[-2]
    if w1 is None:
        w1 = torch.zeros(n_c, dtype=s.dtype, device=s.device)
        w1[0] = 1.0
    if w2 is None:
        w2 = torch.zeros(n_c, dtype=s.dtype, device=s.device)
        w2[min(1, n_c - 1)] = 1.0
    a1 = (w1.view(*([1] * (s.ndim - 2)), n_c, 1) * s).sum(dim=-2)
    a2 = (w2.view(*([1] * (s.ndim - 2)), n_c, 1) * s).sum(dim=-2)
    e1 = a1 / torch.sqrt((a1 * a1).sum(dim=-1, keepdim=True) + eps)
    proj = (a2 * e1).sum(dim=-1, keepdim=True) * e1
    u2 = a2 - proj
    e2 = u2 / torch.sqrt((u2 * u2).sum(dim=-1, keepdim=True) + eps)
    e3 = torch.linalg.cross(e1, e2, dim=-1)
    frame = torch.stack((e1, e2, e3), dim=-1)  # (..., 3, 3), columns are basis vectors
    s_tilde = torch.einsum("...ij,...ni->...nj", frame, s)
    return frame, s_tilde


class EquivariantFrameReadout(nn.Module):
    """O(N_c) complete equivariant readout using optional directed-simplex sink weights."""

    def __init__(
        self,
        n_channels: int,
        sink_weights: Tensor | None = None,
        compute_solid_angles: bool = False,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.compute_solid_angles = compute_solid_angles
        if sink_weights is None:
            init_w = torch.linspace(1.0, 0.25, n_channels, dtype=dtype)
        else:
            init_w = sink_weights.to(dtype=dtype).clone()
        init_w = init_w / init_w.sum().clamp_min(1e-8)
        self.register_buffer("sink_weights", init_w)

    def update_sink_weights(self, sink_scores: Tensor) -> None:
        """Update anchor emphasis from Reimann et al. (2017) sink-spinor scores."""
        w = torch.softmax(sink_scores.to(dtype=self.sink_weights.dtype), dim=-1)
        self.sink_weights.copy_(w)

    def forward(self, q: Tensor) -> FramePacket:
        q_frame, q_tilde = canonicalize_su2_frame(q, anchor_weights=self.sink_weights)
        omega = None
        if self.compute_solid_angles and q.shape[-2] >= 3:
            s = hopf_project_s2(q_tilde)
            omega = solid_angle_van_oosterom(s[..., 0, :], s[..., 1, :], s[..., 2, :])
        return FramePacket(frame_rotor=q_frame, canonical_states=q_tilde, sink_solid_angles=omega)


def dual_uniform_centered_born_pool(x: Tensor, phi: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    """Orthogonal dual uniform mean + centered Born-density pooling (0 background leakage).

    Because <1, phi - mean(phi)> == 0 identically, the centered Born pool is strictly orthogonal
    to uniform spatial mean pooling and isolates localized high-density peaks with zero bias leak.
    """
    u_mean = x.mean(dim=-2)
    phi_f = phi.to(dtype=x.dtype, device=x.device)
    phi_c = phi_f - phi_f.mean(dim=-1, keepdim=True)
    b_pool = (phi_c.unsqueeze(-1) * x).mean(dim=-2)
    return u_mean, b_pool, torch.cat((u_mean, b_pool), dim=-1)


class CenteredBornValueReadout(nn.Module):
    """Compact (< 256 B in FP16 for D <= 63) dual uniform + centered-Born value/EFE readout."""

    def __init__(self, d_in: int = 36, dtype: torch.dtype = torch.float16, seed: Optional[int] = None) -> None:
        super().__init__()
        self.d_in = int(d_in)
        if seed is not None:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(seed))
                self.proj = nn.Linear(2 * self.d_in, 1, bias=True).to(dtype=dtype)
        else:
            self.proj = nn.Linear(2 * self.d_in, 1, bias=True).to(dtype=dtype)
        with torch.no_grad():
            self.proj.weight.zero_()
            self.proj.bias.zero_()

    @property
    def nbytes(self) -> int:
        return int(sum(p.numel() * p.element_size() for p in self.parameters()))

    def forward_features(self, x: Tensor, phi: Tensor) -> Tuple[Tensor, Tensor]:
        _, _, dual = dual_uniform_centered_born_pool(x, phi)
        w = self.proj.weight.to(device=dual.device, dtype=dual.dtype)
        b = self.proj.bias.to(device=dual.device, dtype=dual.dtype)
        val = torch.nn.functional.linear(dual, w, b).squeeze(-1)
        return dual, val

    def forward(self, x: Tensor, phi: Tensor) -> Tensor:
        return self.forward_features(x, phi)[1]


__all__ = [
    "FramePacket",
    "relative_holonomy",
    "canonicalize_su2_frame",
    "canonicalize_h3_two_sided",
    "canonicalize_so3_gram_schmidt",
    "EquivariantFrameReadout",
    "dual_uniform_centered_born_pool",
    "CenteredBornValueReadout",
    "symplectic_j_apply",
    "chiral_pair_2to1_gqa",
]


def symplectic_j_apply(x: Tensor) -> Tensor:
    """Canonical symplectic quarter-turn J(x_{2k}, x_{2k+1}) = (-x_{2k+1}, x_{2k})."""
    xr = x.reshape(*x.shape[:-1], -1, 2)
    return torch.stack((-xr[..., 1], xr[..., 0]), dim=-1).reshape_as(x)


def chiral_pair_2to1_gqa(
    q1: Tensor,
    q2: Tensor,
    keys: Tensor,
    values: Tensor | None = None,
) -> Dict[str, Tensor]:
    """Chiral-Pair 2:1 GQA (k_2 = J k_1, v_2 = J v_1) restoring full rank-4 Pauli span.

    Returns Pauli coordinates (h0, hx, hy, hz) and 2x2 Hermitian Born-Lowdin POVM matrices
    satisfying sum_j A_j == I_2 at zero extra KV cache footprint.
    """
    j_keys = symplectic_j_apply(keys)
    s11 = keys @ q1
    c12 = j_keys @ q1
    c21 = keys @ q2
    s22 = j_keys @ q2
    pauli = torch.stack(
        (0.5 * (s11 + s22), 0.5 * (c12 + c21), 0.5 * (c12 - c21), 0.5 * (s11 - s22)),
        dim=-1,
    )
    h0, hx, hy, hz = pauli[..., 0], pauli[..., 1], pauli[..., 2], pauli[..., 3]
    row0 = torch.stack((h0 + hz, hx - 1j * hy), dim=-1)
    row1 = torch.stack((hx + 1j * hy, h0 - hz), dim=-1)
    h_mats = torch.stack((row0, row1), dim=-2).to(dtype=torch.complex128)
    w_mats = torch.linalg.matrix_exp(h_mats)
    z_mat = w_mats.sum(dim=0)
    evals, evecs = torch.linalg.eigh(z_mat)
    z_inv_sqrt = evecs @ torch.diag(evals.clamp_min(1e-12).rsqrt().to(torch.complex128)) @ evecs.conj().T
    povm = z_inv_sqrt.unsqueeze(0) @ w_mats @ z_inv_sqrt.unsqueeze(0)
    out: Dict[str, Tensor] = {"pauli": pauli, "povm": povm, "j_keys": j_keys}
    if values is not None:
        j_vals = symplectic_j_apply(values)
        weights = torch.real(povm.diagonal(dim1=-2, dim2=-1)).mean(dim=-1).to(dtype=values.dtype)
        out["pooled"] = (weights.unsqueeze(-1) * values).sum(dim=0)
        out["j_values"] = j_vals
    return out
