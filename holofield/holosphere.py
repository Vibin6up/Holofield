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
"""Holosphere: compact open-spinor microcircuit supporting SU(2), S^2, S^(D-1), and H^3.

Implements:
  - Explicit open-spinor parameter triple (omega, gamma, lambda_anc) with graded
    intrinsic timescales (Murray et al., 2014; Hasson et al., 2008) and bounded
    task-adaptive dynamic timescale stretching gamma(t) (Gao et al., 2020).
  - Zero-SFU SU(2) Cayley-Kuramoto-Lohe update with right U(1) fiber precession.
  - Zero-root O(D) conformal Mobius retraction for D=3 (S^2), D=4 (S^3), D=8 (S^7).
  - Poincare-ball H^3 gyrovector dynamics with rational clamp c||y||^2 <= 0.995.
  - Content vs. status spinor slice partition (Liang et al., 2026).
  - O(1) streaming anchor-decay input residual (InfiLoop / NNT re-injection).
  - Fixed-envelope slot pool (mature / immature / dormant) & constant-fan-in SRigL
    directed acyclic k-simplex wiring (Reimann et al., 2017) with sink scores.
  - GenericLyapunovHalter (critically damped monotonic energy stopping).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Literal, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from holofield.frame_readout import EquivariantFrameReadout, FramePacket
from holofield.spinor_math import (
    cayley_fiber_rotor,
    cayley_su2,
    mobius_retraction_sd,
    poincare_mobius_step,
    quat_conj,
    quat_im,
    quat_mul,
    random_unit_sd,
    random_unit_su2,
    tangent_project_sd,
)

ManifoldKind = Literal["su2", "s2", "sd", "h3"]

SLOT_DORMANT = 0
SLOT_IMMATURE = 1
SLOT_MATURE = 2


@dataclass
class HolosphereConfig:
    """Configuration for a single compact Holosphere ganglion."""

    name: str = "core"
    manifold: ManifoldKind = "su2"
    n_content: int = 24
    n_status: int = 8
    n_dormant: int = 8
    sphere_dim: int = 4  # 4 for su2, 3 for s2/h3, arbitrary D (e.g. 8) for sd
    fan_in: int = 6
    omega: float = 0.35
    gamma: float = 0.25
    gamma_min: float = 0.04
    gamma_max: float = 0.90
    lambda_anc: float = 0.65
    dt: float = 0.1
    curvature_c: float = 1.0
    j_scale: float = 0.25
    simplex_bias: float = 0.85
    hierarchy_h: float = 0.5
    role_tier: str = "periphery"
    dtype: torch.dtype = torch.float32

    @property
    def n_active_init(self) -> int:
        return self.n_content + self.n_status

    @property
    def n_max(self) -> int:
        return self.n_content + self.n_status + self.n_dormant

    @property
    def state_dim(self) -> int:
        if self.manifold == "su2":
            return 4
        if self.manifold in ("s2", "h3"):
            return 3
        return self.sphere_dim


class GenericLyapunovHalter:
    """Energy-monotonic stopping monitor requiring zero learned halting network."""

    def __init__(self, tol: float = 1e-6, max_steps: int = 64, min_steps: int = 2) -> None:
        self.tol = tol
        self.max_steps = max_steps
        self.min_steps = min_steps

    @staticmethod
    def energy(state: Tensor, anchor: Tensor, coupling_field: Tensor, lambda_anc: float) -> Tensor:
        """Quadratic spherical/ambient Lyapunov energy E(s) = -0.5 <s, J s> - lambda_anc <s, u>."""
        e_coup = -0.5 * (state * coupling_field).sum(dim=(-2, -1))
        e_anc = -lambda_anc * (state * anchor).sum(dim=(-2, -1))
        return e_coup + e_anc

    def should_halt(self, step: int, prev_e: Tensor, curr_e: Tensor) -> bool:
        if step + 1 < self.min_steps:
            return False
        if step + 1 >= self.max_steps:
            return True
        delta = (prev_e - curr_e).abs().max().item()
        return delta < self.tol


def build_directed_simplex_edges(
    n_max: int,
    fan_in: int,
    generator: torch.Generator | None = None,
    simplex_bias: float = 0.85,
) -> Tuple[Tensor, Tensor]:
    """Build constant-fan-in SRigL adjacency biased toward directed acyclic k-simplices.

    Prefers edges j -> i with j < i (natural N_content -> N_status ordering), penalizing
    reciprocal 2-cycles i <-> j, and favoring transitive closure j -> k -> i => j -> i.
    Returns (src_idx[n_max, fan_in], sink_scores[n_max]).
    """
    f = min(fan_in, max(1, n_max - 1))
    src_idx = torch.zeros((n_max, f), dtype=torch.long)
    adj = torch.zeros((n_max, n_max), dtype=torch.bool)
    for i in range(n_max):
        candidates = [j for j in range(n_max) if j != i]
        scores = []
        for j in candidates:
            # Transitive acyclic bias: favor j < i and already-present 2-hop paths
            fwd = 2.0 if j < i else -1.5
            rand_noise = float(torch.rand((), generator=generator).item())
            score = simplex_bias * fwd + (1.0 - simplex_bias) * rand_noise + 0.15 * rand_noise
            scores.append((score, j))
        scores.sort(key=lambda x: x[0], reverse=True)
        chosen = [j for _, j in scores[:f]]
        for k, j in enumerate(chosen):
            src_idx[i, k] = j
            adj[j, i] = True
    # Re-pass to reinforce transitive closure on late (status / sink) nodes without changing F
    if simplex_bias > 0.0 and n_max >= 4:
        for i in range(2, n_max):
            # Keep existing in-edges, prefer edges closing directed triangles j->m->i
            current = set(src_idx[i].tolist())
            in_scores = []
            for j in range(n_max):
                if j == i:
                    continue
                if adj[i, j]:  # penalize reciprocal 2-cycle
                    pen = -2.0
                else:
                    pen = 0.0
                two_hop = int((adj[j] & adj[:, i]).sum().item())
                fwd = 1.0 if j < i else -0.8
                keep = 0.5 if j in current else 0.0
                rand_tie = 0.05 * float(torch.rand((), generator=generator).item())
                in_scores.append((simplex_bias * (fwd + 0.6 * two_hop + pen) + keep + rand_tie, j))
            in_scores.sort(key=lambda x: x[0], reverse=True)
            chosen = [j for _, j in in_scores[:f]]
            # Clear old incoming edges for i, install new ones
            adj[:, i] = False
            for k, j in enumerate(chosen):
                src_idx[i, k] = j
                adj[j, i] = True
    sink_scores = compute_sink_scores(src_idx, n_max)
    return src_idx, sink_scores


def compute_sink_scores(src_idx: Tensor, n_max: int) -> Tensor:
    """Estimate directed-simplex sink centrality s_i = in_triangles(i) + acyclic_in(i) - out_deg(i)."""
    adj = torch.zeros((n_max, n_max), dtype=torch.float32, device=src_idx.device)
    rows = torch.arange(n_max, device=src_idx.device).unsqueeze(1).expand_as(src_idx)
    adj[src_idx, rows] = 1.0
    # Number of directed triangles where i is the sink (j->m, j->i, m->i)
    two_paths = adj @ adj
    in_triangles = (two_paths * adj).sum(dim=0)
    in_deg = adj.sum(dim=0)
    out_deg = adj.sum(dim=1)
    # Reciprocal penalty
    recip = (adj * adj.T).sum(dim=0)
    return in_triangles + 0.5 * in_deg - 0.35 * out_deg - 0.5 * recip


def build_random_sparse_edges(
    n_max: int,
    fan_in: int,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Erdos-Renyi constant-fan-in control graph for test_14 ablation."""
    f = min(fan_in, max(1, n_max - 1))
    src_idx = torch.zeros((n_max, f), dtype=torch.long)
    for i in range(n_max):
        perm = torch.randperm(n_max, generator=generator)
        chosen = [int(j.item()) for j in perm if int(j.item()) != i][:f]
        src_idx[i] = torch.tensor(chosen, dtype=torch.long)
    return src_idx


class Holosphere(nn.Module):
    """Compact open-spinor microcircuit with fixed-envelope morphogenesis & frame readout."""

    def __init__(
        self,
        config: HolosphereConfig | None = None,
        seed: int = 1337,
    ) -> None:
        super().__init__()
        self.cfg = config or HolosphereConfig()
        gen = torch.Generator(device="cpu").manual_seed(seed)
        dt = self.cfg.dtype
        n_max = self.cfg.n_max
        d = self.cfg.state_dim
        f = min(self.cfg.fan_in, max(1, n_max - 1))
        self.fan_in = f

        # Pre-allocated constant-envelope spinor pool (mature / immature / dormant)
        slot_state = torch.full((n_max,), SLOT_DORMANT, dtype=torch.int8)
        slot_state[: self.cfg.n_active_init] = SLOT_MATURE
        self.register_buffer("slot_state", slot_state)
        self.register_buffer("slot_age", torch.zeros((n_max,), dtype=torch.float16))
        self.register_buffer("nmda_survival", torch.zeros((n_max,), dtype=dt))

        # Critical-period developmental state
        self.maturity: float = 0.0
        self.cp_state: Literal["PRE", "OPEN", "PNN_LOCKED"] = "OPEN"

        # Constant-fan-in SRigL directed acyclic k-simplex wiring
        src_idx, sink_scores = build_directed_simplex_edges(
            n_max=n_max,
            fan_in=f,
            generator=gen,
            simplex_bias=self.cfg.simplex_bias,
        )
        self.register_buffer("src_idx", src_idx)
        self.register_buffer("sink_scores", sink_scores.to(dtype=dt))

        # Sparse edge couplings J_sparse[n_max, fan_in] scaled for Wake hemispherical contraction
        raw_j = torch.randn((n_max, f), generator=gen, dtype=torch.float64) * (
            self.cfg.j_scale / math.sqrt(float(f))
        )
        # Dormant slots have strictly zero outgoing/readout weight (Dual GradMax invariant)
        j_mat = raw_j.to(dtype=dt)
        self.j_sparse = nn.Parameter(j_mat)

        # Dual GradMax projection weights (W_out strictly 0 for dormant slots -> 0.0 Step-0 diff)
        w_out = torch.randn((n_max, d), generator=gen, dtype=torch.float64) * (1.0 / math.sqrt(float(n_max)))
        w_out[self.cfg.n_active_init :] = 0.0
        self.w_out = nn.Parameter(w_out.to(dtype=dt))

        # Intrinsic skew-symmetric precession frequencies (keeps live Hopf fiber clock)
        if self.cfg.manifold == "su2":
            omega_base = torch.zeros((n_max, 3), dtype=torch.float64)
            omega_base[:, 2] = self.cfg.omega * (0.5 + torch.rand((n_max,), generator=gen, dtype=torch.float64))
            self.register_buffer("omega_vec", omega_base.to(dtype=dt))
        else:
            omega_freq = self.cfg.omega * (0.5 + torch.rand((n_max,), generator=gen, dtype=torch.float64))
            self.register_buffer("omega_vec", omega_freq.to(dtype=dt))

        # Default live state
        init_state = self.sample_initial_state(batch_shape=(), generator=gen)
        self.register_buffer("state", init_state)
        self.register_buffer("last_anchor", init_state.clone())
        self.register_buffer("last_energy", torch.zeros((), dtype=dt))

        # Equivariant frame readout sourced from sink spinors
        self.frame_readout = EquivariantFrameReadout(
            n_channels=n_max,
            sink_weights=torch.softmax(sink_scores, dim=-1),
            dtype=dt,
        )

    def sample_initial_state(
        self,
        batch_shape: Tuple[int, ...] = (),
        generator: torch.Generator | None = None,
    ) -> Tensor:
        n_max = self.cfg.n_max
        d = self.cfg.state_dim
        if self.cfg.manifold == "su2":
            return random_unit_su2((*batch_shape, n_max), generator=generator, dtype=self.cfg.dtype, device=self.j_sparse.device)
        if self.cfg.manifold == "h3":
            y = torch.randn((*batch_shape, n_max, 3), generator=generator, dtype=torch.float64) * 0.15
            return y.to(device=self.j_sparse.device, dtype=self.cfg.dtype)
        return random_unit_sd((*batch_shape, n_max), dim=d, generator=generator, dtype=self.cfg.dtype, device=self.j_sparse.device)

    @property
    def active_mask(self) -> Tensor:
        return (self.slot_state != SLOT_DORMANT).to(dtype=self.j_sparse.dtype)

    @property
    def core_bytes(self) -> int:
        """Exact byte footprint of the Holosphere's packed core buffers & parameters."""
        total = 0
        for p in self.parameters():
            total += p.numel() * p.element_size()
        for b in self.buffers():
            total += b.numel() * b.element_size()
        return total

    def _gather_field(self, x: Tensor, j_scale: float = 1.0) -> Tensor:
        """Compute local recurrent field h_rec[i] = sum_{k} J_{i,k} * active[j_k] * x[j_k]."""
        # x shape: (..., N_max, D)
        active = self.active_mask
        j_eff = (self.j_sparse * j_scale) * active[self.src_idx]
        # Gather neighbor states: (..., N_max, F, D)
        gathered = x[..., self.src_idx, :]
        return (gathered * j_eff.unsqueeze(-1)).sum(dim=-2)

    def _streaming_anchor(self, anchor_0: Tensor, dynamic_drive: Tensor | None, beta_k: float) -> Tensor:
        """O(1) streaming anchor-decay input residual (InfiLoop / NNT bottom re-injection)."""
        if dynamic_drive is None:
            return anchor_0
        return (1.0 - beta_k) * anchor_0 + beta_k * dynamic_drive

    def dynamic_gamma(
        self,
        hold_signal: Tensor | float,
        a1r_gamma_mult: float = 1.0,
    ) -> Tensor:
        """Bounded task-adaptive relaxation rate gamma(t) in [gamma_min, gamma_max] (Gao et al., 2020).

        High hold_signal -> low gamma (longer working-memory persistence).
        Low/negative hold_signal -> high gamma (rapid reset/flush once goal resolves).
        Strictly positive gamma_min > 0 preserves anti-Liouville-lock contraction.
        """
        h_sig = torch.as_tensor(hold_signal, dtype=self.j_sparse.dtype, device=self.j_sparse.device)
        gate = torch.sigmoid(h_sig)
        gamma_task = self.cfg.gamma_min + (self.cfg.gamma_max - self.cfg.gamma_min) * (1.0 - gate)
        return torch.clamp(
            gamma_task * float(a1r_gamma_mult),
            min=self.cfg.gamma_min,
            max=self.cfg.gamma_max,
        )

    def step(
        self,
        state: Tensor,
        anchor: Tensor,
        gamma_override: float | Tensor | None = None,
        j_scale: float = 1.0,
        omega_override: float | None = None,
        lambda_anc_override: float | None = None,
        dynamic_drive: Tensor | None = None,
        beta_k: float = 0.0,
        include_fiber: bool = True,
    ) -> Tuple[Tensor, Tensor]:
        """Execute one zero-SFU geometric update step. Returns (next_state, energy)."""
        dt = self.cfg.dt
        gamma: float | Tensor = self.cfg.gamma if gamma_override is None else gamma_override
        gamma_is_zero = (not isinstance(gamma, Tensor)) and (gamma == 0.0)
        lam = self.cfg.lambda_anc if lambda_anc_override is None else lambda_anc_override
        eff_anc = self._streaming_anchor(anchor, dynamic_drive, beta_k)
        h_rec = self._gather_field(state, j_scale=j_scale)
        h_tot = h_rec + lam * eff_anc

        energy = GenericLyapunovHalter.energy(state, eff_anc, h_rec, lam)

        if self.cfg.manifold == "su2":
            # Lie-algebra torque driving state toward h_tot without leaving S^3
            # For unit q and target h: Im(h * q*) vanishes when q aligns with h
            torque = quat_im(quat_mul(h_tot, quat_conj(state)))
            w = (0.5 * dt * gamma) * torque
            if omega_override is not None:
                # Left global precession (nonzero only when caller requests it)
                w = w + (0.5 * dt * omega_override) * torch.tensor(
                    [0.0, 0.0, 1.0], dtype=state.dtype, device=state.device
                )
            rotor_left = cayley_su2(w)
            next_q = quat_mul(rotor_left, state)
            if include_fiber:
                # Right U(1) Hopf fiber precession preserves Bloch projection & left SU(2) equivariance
                fib_ang = (0.5 * dt) * self.omega_vec[..., 2:3]
                if omega_override is not None:
                    fib_ang = fib_ang + (0.5 * dt * omega_override)
                next_q = quat_mul(next_q, cayley_fiber_rotor(fib_ang.squeeze(-1)))
            return next_q, energy

        if self.cfg.manifold == "h3":
            # Damped attraction toward h_tot inside Poincare ball B^3_c
            v = gamma * (h_tot - state)
            if omega_override is not None and omega_override != 0.0:
                # Skew rotation in (x, y) breaks Vainberg reciprocity when gamma==0
                rot = torch.stack((-state[..., 1], state[..., 0], torch.zeros_like(state[..., 2])), dim=-1)
                v = v + omega_override * rot
            next_y = poincare_mobius_step(state, v, c=self.cfg.curvature_c, dt=dt, max_sq=0.995)
            return next_y, energy

        # Generalized S^(D-1) (covers "s2" D=3 and "sd" D=8 / arbitrary D)
        h_tan = tangent_project_sd(state, h_tot)
        omega_val = self.cfg.omega if omega_override is None else omega_override
        if omega_val != 0.0:
            # Skew-symmetric adjacent-pair rotation preserves ||s|| == 1 identically (Liouville when gamma==0)
            s_even = state[..., 0::2]
            s_odd = state[..., 1::2]
            skew = torch.zeros_like(state)
            n_pairs = min(s_even.shape[-1], s_odd.shape[-1])
            skew[..., 0 : 2 * n_pairs : 2] = -s_odd[..., :n_pairs]
            skew[..., 1 : 2 * n_pairs : 2] = s_even[..., :n_pairs]
            # Scale step direction: gamma governs dissipative attraction, omega_val governs unitary rotation
            if gamma_is_zero:
                return mobius_retraction_sd(state, skew, omega_val * dt), energy
            h_eff = gamma * h_tan + omega_val * skew
            return mobius_retraction_sd(state, h_eff, dt), energy
        return mobius_retraction_sd(state, h_tan, gamma * dt), energy

    def run_loops(
        self,
        anchor: Tensor,
        initial_state: Tensor | None = None,
        steps: int = 32,
        gamma_override: float | None = None,
        j_scale: float = 1.0,
        omega_override: float | None = None,
        lambda_anc_override: float | None = None,
        include_fiber: bool = True,
        halter: GenericLyapunovHalter | None = None,
        no_grad_loops: bool = False,
        streaming_beta_max: float = 0.0,
    ) -> Tuple[Tensor, list[float], int]:
        """Run K damped open-spinor loops; returns (final_state, energies, executed_steps)."""
        s = anchor.clone() if initial_state is None else initial_state.clone()
        energies: list[float] = []
        prev_e: Tensor | None = None
        ctx = torch.no_grad() if no_grad_loops else torch.enable_grad()
        executed = 0
        with ctx:
            for k in range(steps):
                beta_k = streaming_beta_max * (1.0 - math.exp(-0.1 * k)) if streaming_beta_max > 0.0 else 0.0
                s, e = self.step(
                    state=s,
                    anchor=anchor,
                    gamma_override=gamma_override,
                    j_scale=j_scale,
                    omega_override=omega_override,
                    lambda_anc_override=lambda_anc_override,
                    dynamic_drive=s if beta_k > 0.0 else None,
                    beta_k=beta_k,
                    include_fiber=include_fiber,
                )
                energies.append(float(e.mean().item()))
                executed = k + 1
                if halter is not None and prev_e is not None and halter.should_halt(k, prev_e, e):
                    break
                prev_e = e
        return s, energies, executed

    def readout_vector(self, state: Tensor) -> Tensor:
        """Linear readout honoring Dual GradMax invariant (dormant slots contribute exactly 0.0)."""
        w_masked = self.w_out * self.active_mask.unsqueeze(-1)
        return (state * w_masked).sum(dim=-2)

    def content_status_split(self, state: Tensor) -> Tuple[Tensor, Tensor]:
        """Return explicit (N_content, N_status) slices preventing horizon overwrites."""
        nc = self.cfg.n_content
        ns = self.cfg.n_status
        return state[..., :nc, :], state[..., nc : nc + ns, :]

    def frame_packet(self, state: Tensor | None = None) -> FramePacket:
        s = self.state if state is None else state
        if self.cfg.manifold == "su2":
            return self.frame_readout(s)
        raise ValueError(f"frame_packet expects su2 manifold, got {self.cfg.manifold}")

    def jfb_step(
        self,
        anchor: Tensor,
        target_vec: Tensor,
        k_equilibrium: int = 32,
        gamma_override: float | None = None,
    ) -> Tuple[Tensor, Tensor]:
        """Zero-BPTT 1-step Jacobian-Free Backpropagation (Fung et al., AAAI 2022).

        Runs K loops inside no_grad() to q*, then executes exactly 1 differentiable step.
        Returns (loss, grad_j_sparse) in O(1) loop memory.
        """
        q_star, _, _ = self.run_loops(
            anchor=anchor,
            steps=k_equilibrium,
            gamma_override=gamma_override,
            no_grad_loops=True,
        )
        q_star = q_star.detach()
        q_hat, _ = self.step(
            state=q_star,
            anchor=anchor,
            gamma_override=gamma_override,
            include_fiber=False,
        )
        pred = self.readout_vector(q_hat)
        loss = 0.5 * ((pred - target_vec) ** 2).sum()
        (grad_j,) = torch.autograd.grad(loss, self.j_sparse, allow_unused=True)
        if grad_j is None:
            grad_j = torch.zeros_like(self.j_sparse)
        return loss.detach(), grad_j.detach()


__all__ = [
    "ManifoldKind",
    "SLOT_DORMANT",
    "SLOT_IMMATURE",
    "SLOT_MATURE",
    "HolosphereConfig",
    "GenericLyapunovHalter",
    "build_directed_simplex_edges",
    "build_random_sparse_edges",
    "compute_sink_scores",
    "Holosphere",
]
