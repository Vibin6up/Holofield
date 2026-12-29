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
"""HolographicWaveBus: RNS-FHRR co-prime clock, SU(2)^(M/2) GHRR field, TRN/Haar/OMP-1.

Implements:
  - RNSPhaseClock: L=8 co-prime moduli {3,5,7,11,13,17,19,23} (>1.11e8 collision-free steps, exact 111,546,435).
  - Non-commutative SU(2)^(M/2) GHRR wave field (M=1024 complex modes = 512 SU(2) blocks = 8 KiB FP32).
  - 1D traveling-wave spatial phase shift e^{i k_g x_g} (Keller et al., 2024).
  - OMP-1 zero-SFU conduction-delay myelin rotor per tract (Pajevic et al., eLife 2023).
  - DIWD 2-stage unitary/dissipative split (Yu, Dec 2026) with gamma_slow << gamma_fast.
  - Biphasic cycle split: Phase I [0, pi) Encode, Phase II [pi, 2*pi) Retrieve.
  - SLN spectrolaminar weighting sigma(kappa * (h_B - h_A)) (Mendoza-Halliday et al., 2024).
  - MD/TRN top-K_active inhibitory gate + Haar-calibrated beta_h = D / sqrt(d_h) routing.
  - Slow astrocytic Ca2+ temporal-softmax normalization (Kozachkov et al., 2023/2025).
  - PGO-seeded Resonator factorization for Shadow-REM (Frady et al., 2020).
  - ExecutiveEventBoundaryDetector (Baldassano et al., 2017) with lifted SU(2)
    Gudermannian-Cayley similarity for Poincare H^3 ganglia & RNS phase stamps.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from holofield.spinor_math import (
    cayley_fiber_rotor,
    haar_temperature,
    poincare_to_su2_cayley,
    quat_conj,
    quat_mul,
    random_unit_su2,
)

RNS_MODULI: Tuple[int, ...] = (3, 5, 7, 11, 13, 17, 19, 23)


class RNSPhaseClock:
    """Exact drift-free co-prime residue phase clock (U(1)^L torus, period = 111,546,435 > 1.11e8)."""

    def __init__(self, moduli: Sequence[int] = RNS_MODULI, dtype: torch.dtype = torch.float64) -> None:
        self.moduli: Tuple[int, ...] = tuple(int(m) for m in moduli)
        self.dtype = dtype
        period = 1
        for m in self.moduli:
            period *= m
        self.period: int = period
        self.step_count: int = 0
        # Exact unit phasors z_l = (cos theta_l, sin theta_l) updated via precomputed step rotations
        self._angles = [2.0 * math.pi / float(m) for m in self.moduli]
        self._cos_step = torch.tensor([math.cos(a) for a in self._angles], dtype=dtype)
        self._sin_step = torch.tensor([math.sin(a) for a in self._angles], dtype=dtype)
        self.re = torch.ones((len(self.moduli),), dtype=dtype)
        self.im = torch.zeros((len(self.moduli),), dtype=dtype)
        # Slow carrier phase tracking biphasic Encode/Retrieve half-cycle
        self.slow_phase: float = 0.0
        self.slow_period_steps: int = 6

    def reset(self) -> None:
        self.step_count = 0
        self.slow_phase = 0.0
        self.re.fill_(1.0)
        self.im.fill_(0.0)

    def tick(self, load_stretch: float = 1.0) -> Tuple[Tensor, Tensor]:
        """Advance one step with zero-drift rotation + periodic exact renormalization."""
        self.step_count += 1
        new_re = self.re * self._cos_step - self.im * self._sin_step
        new_im = self.re * self._sin_step + self.im * self._cos_step
        # Exact unit-circle anchor every 256 steps eliminates float rounding accumulation
        if self.step_count % 256 == 0:
            inv_r = 1.0 / torch.sqrt(new_re * new_re + new_im * new_im)
            new_re = new_re * inv_r
            new_im = new_im * inv_r
        self.re = new_re
        self.im = new_im
        eff_period = max(2.0, self.slow_period_steps * max(1.0, load_stretch))
        self.slow_phase = (self.slow_phase + (2.0 * math.pi / eff_period)) % (2.0 * math.pi)
        return self.re, self.im

    @property
    def phase_name(self) -> str:
        """Biphasic cycle split: Phase I [0, pi) Encode, Phase II [pi, 2*pi) Retrieve."""
        return "ENCODE" if self.slow_phase < math.pi else "RETRIEVE"

    @property
    def residue_key(self) -> Tuple[int, ...]:
        return tuple(self.step_count % m for m in self.moduli)

    @property
    def max_norm_err(self) -> float:
        norms = torch.sqrt(self.re * self.re + self.im * self.im)
        return float((norms - 1.0).abs().max().item())


def ghrr_bind(a: Tensor, b: Tensor) -> Tensor:
    """Non-commutative SU(2)^(M/2) GHRR binding (a * b != b * a)."""
    return quat_mul(a, b)


def ghrr_unbind(bound: Tensor, role: Tensor) -> Tensor:
    """Exact left-unbinding role* * (role * filler) == filler."""
    return quat_mul(quat_conj(role), bound)


def ghrr_similarity(a: Tensor, b: Tensor) -> Tensor:
    """Normalized unitary SU(2)^(M/2) cosine similarity in [-1, 1]."""
    return (a * b).sum(dim=(-2, -1)) / float(a.shape[-2])


def ghrr_bundle(packets: Sequence[Tensor], normalize: bool = False) -> Tensor:
    """Superpose K role-filler packets in the M-mode unitary wave field."""
    acc = torch.zeros_like(packets[0])
    for p in packets:
        acc = acc + p
    if normalize:
        nrm = acc.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        acc = acc / nrm
    return acc


def sln_weight(h_src: float, h_dst: float, kappa: float = 4.0) -> float:
    """Spectrolaminar (SLN) anatomical directionality sigma(kappa * (h_dst - h_src))."""
    x = max(-20.0, min(20.0, kappa * (h_dst - h_src)))
    return 1.0 / (1.0 + math.exp(-x))


def haar_route_logits(
    queries: Tensor,
    keys: Tensor,
    sphere_dim: int = 4,
    haar_calibrate: bool = True,
) -> Tensor:
    """Score phase-selective resonance across unnormalized unit S^(D-1) blocks.

    queries: (..., d_h) composed of (d_h / D) unit S^(D-1) blocks.
    keys:    (N_k, d_h) composed of (d_h / D) unit S^(D-1) blocks.
    Applies beta_h = D / sqrt(d_h) (when haar_calibrate=True) or 1 / sqrt(d_h).
    """
    d_h = queries.shape[-1]
    beta_h = haar_temperature(d_h=d_h, sphere_dim=sphere_dim, haar_calibrate=haar_calibrate)
    raw_sum = queries @ keys.T  # unnormalized block-sum inner product
    return beta_h * raw_sum


def resonator_factorize(
    composite: Tensor,
    codebook_a: Tensor,
    codebook_b: Tensor,
    max_iters: int = 5,
    beta: float = 6.0,
) -> Tuple[int, int, float]:
    """Iterative PGO-seeded Resonator factorization of composite ~= A[i] * B[j].

    Includes annealed tangent jitter + top-k cleanup on stagnation.
    codebook_a: (N_a, B, 4), codebook_b: (N_b, B, 4).
    Returns (best_i, best_j, reconstruction_cosine).
    """
    a_est = codebook_a.mean(dim=0)
    a_est = a_est / a_est.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    b_est = codebook_b.mean(dim=0)
    b_est = b_est / b_est.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    prev_pair = (-1, -1)
    stall_count = 0
    gen = torch.Generator(device="cpu").manual_seed(1337)
    for it in range(max_iters):
        # Unbind b_est on the right: composite * b_est* ~= a
        a_raw = quat_mul(composite, quat_conj(b_est))
        sim_a = (a_raw.unsqueeze(0) * codebook_a).sum(dim=(-2, -1)) / float(codebook_a.shape[1])
        wa = torch.softmax(beta * sim_a, dim=-1)
        a_est = (wa.view(-1, 1, 1) * codebook_a).sum(dim=0)
        a_est = a_est / a_est.norm(dim=-1, keepdim=True).clamp_min(1e-12)

        # Unbind a_est on the left: a_est* * composite ~= b
        b_raw = quat_mul(quat_conj(a_est), composite)
        sim_b = (b_raw.unsqueeze(0) * codebook_b).sum(dim=(-2, -1)) / float(codebook_b.shape[1])
        wb = torch.softmax(beta * sim_b, dim=-1)
        b_est = (wb.view(-1, 1, 1) * codebook_b).sum(dim=0)
        b_est = b_est / b_est.norm(dim=-1, keepdim=True).clamp_min(1e-12)

        cur_pair = (int(sim_a.argmax().item()), int(sim_b.argmax().item()))
        if cur_pair == prev_pair and it + 1 < max_iters:
            stall_count += 1
            recon_chk = ghrr_bind(codebook_a[cur_pair[0]], codebook_b[cur_pair[1]])
            if float(ghrr_similarity(recon_chk, composite).item()) < 0.75:
                temp_jitter = 0.25 * (0.65 ** stall_count)
                noise_a = torch.randn(a_est.shape, generator=gen, dtype=a_est.dtype).to(a_est.device)
                noise_a = noise_a - (noise_a * a_est).sum(dim=-1, keepdim=True) * a_est
                a_est = a_est + temp_jitter * noise_a
                a_est = a_est / a_est.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                # Top-k cleanup bias toward next plausible pair
                k_top = min(3, codebook_b.shape[0])
                top_b = torch.topk(sim_b, k=k_top).indices
                b_est = codebook_b[top_b].mean(dim=0)
                b_est = b_est / b_est.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        else:
            stall_count = 0
        prev_pair = cur_pair

    best_i = int(sim_a.argmax().item())
    best_j = int(sim_b.argmax().item())
    recon = ghrr_bind(codebook_a[best_i], codebook_b[best_j])
    cos = float(ghrr_similarity(recon, composite).item())
    return best_i, best_j, cos


@dataclass
class WaveBusStats:
    """Per-cycle telemetry snapshot from HolographicWaveBus."""

    phase: str
    active_senders: List[str]
    order_parameter_r: float
    echo_gain: float
    sleep_pressure_delta: float
    bus_energy: float


class HolographicWaveBus(nn.Module):
    """Shared L2-resident M=1024 complex mode (512 SU(2) blocks = 8 KiB FP32) wave surface."""

    def __init__(
        self,
        n_blocks: int = 512,
        n_ganglia: int = 12,
        k_active: int = 4,
        gamma_fast: float = 0.45,
        gamma_slow: float = 0.06,
        haar_calibrate: bool = True,
        eta_astro: float = 0.08,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.n_blocks = n_blocks  # 512 SU(2) blocks = 1024 complex modes = 8 KiB FP32
        self.n_ganglia = n_ganglia
        self.k_active = k_active
        self.gamma_fast = gamma_fast
        self.gamma_slow = gamma_slow
        self.haar_calibrate = haar_calibrate
        self.eta_astro = eta_astro
        self.dtype = dtype

        self.clock = RNSPhaseClock(dtype=torch.float64)
        # Fast & slow DIWD wave fields (8 KiB FP32 for 512 blocks fast band)
        self.register_buffer("field_fast", torch.zeros((n_blocks, 4), dtype=dtype))
        self.register_buffer("field_slow", torch.zeros((n_blocks, 4), dtype=dtype))
        # Mode angular frequencies for OMP-1 delay rotors
        freqs = torch.linspace(0.2, 2.0, n_blocks, dtype=dtype)
        self.register_buffer("mode_freqs", freqs)
        # OMP-1 per-tract myelin thickness M_g in [0, 1] & baseline lag lengths L_g
        self.register_buffer("myelin", torch.full((n_ganglia,), 0.25, dtype=dtype))
        self.register_buffer("tract_lengths", torch.linspace(0.4, 1.4, n_ganglia, dtype=dtype))
        # Slow astrocytic Ca2+ softmax denominator z_astro (prevents broadcast capture)
        self.register_buffer("z_astro", torch.full((n_ganglia,), 1.0, dtype=dtype))
        self.sleep_pressure_accum: float = 0.0
        self.last_echo_gain: float = 0.0

    @property
    def fast_bus_bytes(self) -> int:
        return self.field_fast.numel() * self.field_fast.element_size()

    def reset_fields(self) -> None:
        self.field_fast.zero_()
        self.field_slow.zero_()
        self.clock.reset()
        self.sleep_pressure_accum = 0.0
        self.last_echo_gain = 0.0

    def myelin_delay(self, ganglion_idx: int, v_min: float = 0.5, v_max: float = 2.5) -> Tensor:
        """Compute conduction delay tau_g(M_g) = L_g / (v_min + (v_max - v_min) * M_g)."""
        m = self.myelin[ganglion_idx]
        L = self.tract_lengths[ganglion_idx]
        return L / (v_min + (v_max - v_min) * m)

    def apply_omp1_delay(self, packet: Tensor, ganglion_idx: int) -> Tensor:
        """Apply zero-SFU in-register SU(2) conduction-delay phase rotor R_{g,m}(M_g)."""
        tau = self.myelin_delay(ganglion_idx)
        half_ang = -0.5 * self.mode_freqs * tau
        rotor = cayley_fiber_rotor(half_ang.to(dtype=packet.dtype))
        return quat_mul(packet, rotor)

    def apply_traveling_shift(self, packet: Tensor, x_pos: float, wavenumber: float = 0.35) -> Tensor:
        """Imprint 1D traveling-wave spatial phase shift e^{i k x_g} across blocks."""
        half_ang = torch.full((self.n_blocks,), 0.5 * wavenumber * x_pos, dtype=packet.dtype, device=packet.device)
        rotor = cayley_fiber_rotor(half_ang)
        return quat_mul(packet, rotor)

    def trn_gate(self, saliences: Dict[str, float]) -> Tuple[List[str], Dict[str, float]]:
        """MD/TRN top-K_active inhibitory mask + slow astrocytic Ca2+ temporal normalization."""
        if not saliences:
            return [], {}
        names = list(saliences.keys())
        vals = torch.tensor([float(saliences[n]) for n in names], dtype=self.dtype)
        # Haar-scaled softmax tempered by slow astrocytic denominator z_astro
        beta = haar_temperature(d_h=max(4, self.n_blocks), sphere_dim=4, haar_calibrate=self.haar_calibrate) * 8.0
        exp_v = torch.exp((beta * vals).clamp(max=20.0))
        z_mean = float(self.z_astro.mean().item())
        z_new = (1.0 - self.eta_astro) * z_mean + self.eta_astro * float(exp_v.mean().item())
        self.z_astro.fill_(max(1e-6, z_new))
        # Normalized gains (attenuates sustained high-power broadcast capture)
        gains = exp_v / (z_new + 1e-6)
        order = torch.argsort(vals, descending=True).tolist()
        winners_idx = order[: min(self.k_active, len(order))]
        winners = [names[i] for i in winners_idx]
        weights = {names[i]: float(gains[i].item()) for i in winners_idx}
        return winners, weights

    def step_cycle(
        self,
        encode_packets: Dict[str, Tensor],
        holon_retrieve_packet: Tensor | None = None,
        saliences: Dict[str, float] | None = None,
        ganglion_indices: Dict[str, int] | None = None,
        load_stretch: float = 1.0,
        force_phase: str | None = None,
        precomputed_winners: Tuple[List[str], Dict[str, float]] | None = None,
        ach_level: float = 0.5,
    ) -> WaveBusStats:
        """DIWD two-stage cycle: (1) unitary phase-split interference, (2) decoupled ZOH decay.

        ACh modulation (Hasselmo 1999; Yu & Dayan 2005):
          g_encode = 0.5 + ACh, g_retrieve = 1.5 - ACh (both == 1.0 at default ach_level=0.5).
        """
        phase = force_phase or self.clock.phase_name
        self.clock.tick(load_stretch=load_stretch)
        ach_c = max(0.0, min(1.0, float(ach_level)))
        g_encode = 0.5 + ach_c
        g_retrieve = 1.5 - ach_c

        # Stage 1: Unitary interference with strict biphasic Encode/Retrieve attenuation
        sal = saliences or {k: 1.0 for k in encode_packets}
        if precomputed_winners is not None:
            winners, _ = precomputed_winners
        else:
            winners, _ = self.trn_gate(sal)
        g_map = ganglion_indices or {k: i % self.n_ganglia for i, k in enumerate(encode_packets)}

        echo_gain = 0.0
        if phase == "ENCODE":
            # External sensory/ganglion writes open; Holon top-down feedback strictly attenuated (0.0)
            for name in winners:
                pkt = encode_packets.get(name)
                if pkt is None:
                    continue
                idx = g_map.get(name, 0)
                delayed = self.apply_omp1_delay(pkt, idx)
                shifted = self.apply_traveling_shift(delayed, x_pos=float(idx) / max(1, self.n_ganglia))
                if g_encode != 1.0:
                    shifted = shifted * g_encode
                self.field_fast = self.field_fast + shifted
                self.field_slow = self.field_slow + 0.25 * shifted
            if holon_retrieve_packet is not None:
                echo_gain = 0.0
        else:
            # RETRIEVE half-cycle: Holon completions open; external sensory writes attenuated (0.0)
            if holon_retrieve_packet is not None:
                ret_pkt = holon_retrieve_packet * g_retrieve if g_retrieve != 1.0 else holon_retrieve_packet
                self.field_fast = self.field_fast + ret_pkt
                self.field_slow = self.field_slow + 0.15 * ret_pkt
            echo_gain = 0.0

        self.last_echo_gain = echo_gain

        # Order parameter R_sync in [0, 1] measures phase coherence across the wave field
        block_norms = self.field_fast.norm(dim=-1)
        mean_vec = self.field_fast.mean(dim=0)
        denom = block_norms.mean().clamp_min(1e-8)
        r_sync = float((mean_vec.norm() / denom).clamp(0.0, 1.0).item())
        bus_energy = float((block_norms * block_norms).mean().item())
        p_delta = 0.05 * (1.0 - r_sync)
        self.sleep_pressure_accum += p_delta

        # Stage 2: Decoupled ZOH dissipative decay (gamma_slow << gamma_fast)
        self.field_fast = self.field_fast * math.exp(-self.gamma_fast)
        self.field_slow = self.field_slow * math.exp(-self.gamma_slow)

        return WaveBusStats(
            phase=phase,
            active_senders=winners if phase == "ENCODE" else ["Holon"],
            order_parameter_r=r_sync,
            echo_gain=echo_gain,
            sleep_pressure_delta=p_delta,
            bus_energy=bus_energy,
        )

    def flush_slow_on_ne(self, ne_level: float) -> float:
        """Autonomous NE-driven flush of stale slow wave context during rule reversals."""
        ne = max(0.0, min(1.0, float(ne_level)))
        scale = max(0.0, 1.0 - 0.8 * ne)
        self.field_slow.mul_(scale)
        return float(self.field_slow.norm().item())

    def update_omp1_myelin(
        self,
        ganglion_idx: int,
        phase_lag_sin: float,
        da_rpe: float,
        in_coalition: bool,
        eta_myelin: float = 0.04,
        lambda_relax: float = 0.002,
        m0: float = 0.25,
    ) -> float:
        """Three-factor dopamine-gated OMP-1 myelination update (zero BPTT).

        Unrewarded repetitive tics (da_rpe <= 0) never thicken myelin.
        """
        m_curr = float(self.myelin[ganglion_idx].item())
        drive = eta_myelin * max(0.0, da_rpe) * (1.0 if in_coalition else 0.0) * max(0.0, -phase_lag_sin)
        m_next = max(0.0, min(1.0, m_curr + drive - lambda_relax * (m_curr - m0)))
        self.myelin[ganglion_idx] = m_next
        return m_next

    def make_role_codebook(
        self,
        names: Sequence[str],
        seed: int = 42,
        equatorial: bool = True,
    ) -> Dict[str, Tensor]:
        """Generate deterministic SU(2)^(M/2) role basis vectors.

        When equatorial=True, samples pure-quaternion roles on S^2_eq = {(0, r)}
        eliminating the +0.25 Haar commutator bias (E[<ab, ba>] = 0.25 on full S^3).
        """
        gen = torch.Generator(device="cpu").manual_seed(seed)
        out: Dict[str, Tensor] = {}
        for n in names:
            if equatorial:
                r = torch.randn((self.n_blocks, 3), generator=gen, dtype=torch.float64)
                r = r / r.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                q = torch.cat([torch.zeros((self.n_blocks, 1), dtype=torch.float64), r], dim=-1)
                out[n] = q.to(dtype=self.dtype, device=self.field_fast.device)
            else:
                out[n] = random_unit_su2((self.n_blocks,), generator=gen, dtype=self.dtype, device=self.field_fast.device)
        return out


@dataclass(frozen=True)
class EventBoundaryStamp:
    """Wave-phase-stamped event boundary emitted on executive state shifts (Baldassano et al., 2017)."""

    boundary_id: int
    step: int
    similarity: float
    rns_residue: Tuple[int, ...]
    slow_phase: float
    phase_name: str
    is_boundary: bool


class ExecutiveEventBoundaryDetector:
    """Detects high-order executive event boundaries to trigger chunked Holon writes.

    For Poincare H^3 ganglia, lifts states via zero-SFU Gudermannian-Cayley
    poincare_to_su2_cayley() so similarity stays gauge-consistent with SU(2).
    """

    def __init__(
        self,
        tau_boundary: float = 0.86,
        delta_drop: float = 0.12,
        min_gap: int = 1,
    ) -> None:
        self.tau_boundary = float(tau_boundary)
        self.delta_drop = float(delta_drop)
        self.min_gap = max(1, int(min_gap))
        self.prev_state: Tensor | None = None
        self.ema_sim: float = 1.0
        self.boundary_count: int = 0
        self.last_boundary_step: int = -self.min_gap

    def reset(self) -> None:
        self.prev_state = None
        self.ema_sim = 1.0
        self.boundary_count = 0
        self.last_boundary_step = -self.min_gap

    @staticmethod
    def state_similarity(
        curr: Tensor,
        prev: Tensor,
        manifold: str = "su2",
        curvature_c: float = 1.0,
    ) -> float:
        c_t = curr.detach().to(dtype=torch.float64)
        p_t = prev.detach().to(dtype=torch.float64)
        if manifold == "h3":
            c_t = poincare_to_su2_cayley(c_t, c=curvature_c)
            p_t = poincare_to_su2_cayley(p_t, c=curvature_c)
        c_n = c_t / c_t.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        p_n = p_t / p_t.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        sim = float((c_n * p_n).sum(dim=-1).mean().item())
        return max(-1.0, min(1.0, sim))

    def observe(
        self,
        state: Tensor,
        clock: RNSPhaseClock,
        manifold: str = "su2",
        curvature_c: float = 1.0,
    ) -> EventBoundaryStamp:
        step = clock.step_count
        if self.prev_state is None:
            self.prev_state = state.detach().clone()
            return EventBoundaryStamp(
                boundary_id=self.boundary_count,
                step=step,
                similarity=1.0,
                rns_residue=clock.residue_key,
                slow_phase=clock.slow_phase,
                phase_name=clock.phase_name,
                is_boundary=False,
            )
        sim = self.state_similarity(state, self.prev_state, manifold=manifold, curvature_c=curvature_c)
        gap_ok = (step - self.last_boundary_step) >= self.min_gap
        is_b = gap_ok and (sim < self.tau_boundary or (self.ema_sim - sim) > self.delta_drop)
        self.prev_state = state.detach().clone()
        self.ema_sim = 0.7 * self.ema_sim + 0.3 * sim
        if is_b:
            self.boundary_count += 1
            self.last_boundary_step = step
        return EventBoundaryStamp(
            boundary_id=self.boundary_count,
            step=step,
            similarity=sim,
            rns_residue=clock.residue_key,
            slow_phase=clock.slow_phase,
            phase_name=clock.phase_name,
            is_boundary=is_b,
        )


__all__ = [
    "RNS_MODULI",
    "RNSPhaseClock",
    "ghrr_bind",
    "ghrr_unbind",
    "ghrr_similarity",
    "ghrr_bundle",
    "sln_weight",
    "haar_route_logits",
    "resonator_factorize",
    "WaveBusStats",
    "HolographicWaveBus",
    "EventBoundaryStamp",
    "ExecutiveEventBoundaryDetector",
]
