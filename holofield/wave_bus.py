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

import itertools
import math
from collections import deque
from dataclasses import dataclass
from typing import Callable, Dict, List, Literal, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from holofield.moram import (
    RNS_WIDEN_HORIZON,
    unwiden_bucket_rns_key,
    widen_bucket_with_rns_residue,
)
from holofield.spinor_math import (
    cayley_fiber_rotor,
    haar_temperature,
    pascal_lax_gray_shear,
    pascal_lax_gray_unshear,
    poincare_to_su2_cayley,
    quat_conj,
    quat_mul,
    random_unit_su2,
)

RNS_MODULI: Tuple[int, ...] = (3, 5, 7, 11, 13, 17, 19, 23)
NEAR_PRIMES: Tuple[int, int, int] = (3, 5, 7)
FAR_PRIMES: Tuple[int, int, int] = (17, 19, 23)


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
        # Holofield v4.0 intrinsic causal-diamond proper-time accumulator
        self._proper_time_accum: float = 0.0
        self._proper_time_total: float = 0.0
        # Holofield v4.1 split external/internal proper time & adaptive Vernier PLL
        self.proper_time_ext: float = 0.0
        self.proper_time_int: float = 0.0
        self.vernier_pll: AdaptiveVernierPLL | None = None
        # Holofield v4.3 dual near/far prime-graph contradiction & bias detector
        self.prime_detector = DualPrimeGraphDetector()

    def reset(self) -> None:
        self.step_count = 0
        self.slow_phase = 0.0
        self._proper_time_accum = 0.0
        self._proper_time_total = 0.0
        self.proper_time_ext = 0.0
        self.proper_time_int = 0.0
        self.re.fill_(1.0)
        self.im.fill_(0.0)
        self.prime_detector.reset()

    def advance_split_proper_time(
        self,
        dtau_ext: float,
        dtau_int: float = 0.0,
        tick_quantum: float = 0.15,
    ) -> Dict[str, float]:
        """Advance external sensory and internal counterfactual proper time separately."""
        d_ext = max(0.0, float(dtau_ext))
        d_int = max(0.0, float(dtau_int))
        self.proper_time_ext += d_ext
        self.proper_time_int += d_int
        n_ticks = self.advance_proper_time(d_ext + d_int, tick_quantum=tick_quantum)
        return {
            "dtau_ext": d_ext,
            "dtau_int": d_int,
            "proper_time_ext": self.proper_time_ext,
            "proper_time_int": self.proper_time_int,
            "ticks": float(n_ticks),
        }

    def advance_proper_time(self, delta_tau_cog: float, tick_quantum: float = 0.15) -> int:
        """Advance RNS episodic clock strictly by intrinsic causal-diamond proper time.

        During blank-wall idle ticks (V_diamond == 0 -> delta_tau_cog == 0), integer
        clock ticks do not advance, preserving episodic proper-time ordering.
        """
        dt = max(0.0, float(delta_tau_cog))
        if dt <= 0.0:
            return 0
        self._proper_time_total += dt
        self._proper_time_accum += dt
        q = max(1e-6, float(tick_quantum))
        n_ticks = int(self._proper_time_accum // q)
        if n_ticks > 0:
            self._proper_time_accum -= n_ticks * q
            for _ in range(n_ticks):
                self.tick()
        return n_ticks

    def rrns_encode(self, t_cog: Optional[int] = None) -> Tuple[int, ...]:
        """Encode integer clock tick into 8 redundant coprime residues."""
        val = self.step_count if t_cog is None else int(t_cog)
        return tuple(val % m for m in self.moduli)

    @staticmethod
    def _crt_pair(r1: int, m1: int, r2: int, m2: int) -> Tuple[int, int]:
        a, b, x0, x1 = m1, m2, 1, 0
        while b:
            q = a // b
            a, b = b, a - q * b
            x0, x1 = x1, x0 - q * x1
        return (r1 + m1 * ((r2 - r1) * x0 % m2)) % (m1 * m2), m1 * m2

    def rrns_decode(
        self,
        residues: Sequence[Optional[int]],
        max_range: int = 255255,
    ) -> Tuple[int, int]:
        """6-of-8 double-erasure recovery & 7-of-8 single-prime error correction (d_min = 3).

        Returns (recovered_t_cog, bad_channel_index_or_minus1).
        """
        valid = [(i, int(r) % self.moduli[i], self.moduli[i]) for i, r in enumerate(residues) if r is not None]
        if len(valid) < 6:
            raise ValueError(f"RRNS requires at least 6 valid residues, got {len(valid)}")
        if len(valid) == 6:
            r, m = valid[0][1], valid[0][2]
            for _, ri, mi in valid[1:]:
                r, m = self._crt_pair(r, m, ri, mi)
            return r, -1
        for sub in itertools.combinations(valid, 6):
            r, m = sub[0][1], sub[0][2]
            for _, ri, mi in sub[1:]:
                r, m = self._crt_pair(r, m, ri, mi)
            if r < max_range:
                bad = [idx for idx, ri, mi in valid if (r % mi) != ri]
                if len(bad) <= 1:
                    return r, (bad[0] if bad else -1)
        raise ValueError("Uncorrectable RRNS syndrome (>1 corrupted channel)")

    def tick(self, load_stretch: float = 1.0) -> Tuple[Tensor, Tensor]:
        """Advance one step with zero-drift rotation + zero-SFU FMA unit-circle polisher."""
        self.step_count += 1
        new_re = self.re * self._cos_step - self.im * self._sin_step
        new_im = self.re * self._sin_step + self.im * self._cos_step
        # Zero-SFU, zero-division Newton unit-circle polisher (eliminates float drift quadratically)
        r2 = new_re * new_re + new_im * new_im
        s = 1.5 - 0.5 * r2
        self.re = new_re * s
        self.im = new_im * s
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
        self.clifford_tracker = CliffordTorusOrthantTracker(window=128)
        self.prime_detector = self.clock.prime_detector
        self.now_buffer = ComovingNowSkewPadeBuffer(
            n_taps=16,
            n_channels=4,
            gamma_drain=0.25,
            dt=0.1,
            dtype=torch.float64,
        )
        self.log_prime_bank = LogPrimeCarrierBank()
        self.sleep_pressure_accum: float = 0.0
        self.last_echo_gain: float = 0.0

    def log_prime_comma_telemetry(self, t: Optional[float] = None) -> Dict[str, object]:
        """Return continuous log-prime carrier Pythagorean comma (531441/524288) lock metric."""
        t_val = float(self.clock.step_count if t is None else t)
        return self.log_prime_bank.pythagorean_comma_lock_metric(t=t_val)

    def raychaudhuri_field_diagnostic(self) -> Dict[str, object]:
        """Estimate expansion/shear/vorticity Raychaudhuri diagnostic on fast wave field."""
        vec = self.field_fast.detach().to(dtype=torch.float64)[..., 1:4]
        if vec.shape[0] < 3:
            return raychaudhuri_vorticity_diagnostic(0.0, 0.0, 0.0)
        dv = torch.roll(vec, shifts=-1, dims=0) - torch.roll(vec, shifts=1, dims=0)
        v_centered = vec - vec.mean(dim=0, keepdim=True)
        # Regress spatial Jacobian J ≈ (dv^T v) (v^T v + eps I)^{-1}
        gram = v_centered.T @ v_centered + 1e-6 * torch.eye(3, dtype=torch.float64, device=vec.device)
        jac = torch.linalg.solve(gram, v_centered.T @ dv).T
        return raychaudhuri_vorticity_diagnostic(flow_jacobian=jac)

    def observe_prime_graph_energy(
        self,
        score: float | None = None,
        *,
        step: int = 0,
        ledger: object | None = None,
        eval_every: int = 1,
    ) -> Dict[str, object]:
        """Record a scalar wave energy sample and evaluate near/far prime-graph alignment."""
        val = (
            float(score)
            if score is not None
            else float(self.field_fast.detach().pow(2).sum().item())
        )
        return self.prime_detector.observe_score(
            val,
            step=step,
            ledger=ledger,
            eval_every=eval_every,
        )

    @property
    def fast_bus_bytes(self) -> int:
        return self.field_fast.numel() * self.field_fast.element_size()

    def reset_fields(self) -> None:
        self.field_fast.zero_()
        self.field_slow.zero_()
        self.clock.reset()
        self.now_buffer.reset()
        self.sleep_pressure_accum = 0.0
        self.last_echo_gain = 0.0

    def step_comoving_now(self, drive_now: Optional[Tensor] = None, steps: int = 1) -> Tensor:
        """Advance co-moving NOW (s=0) skew-Pade Cayley delay buffer."""
        return self.now_buffer.step(drive_now=drive_now, steps=steps)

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
        self.now_buffer.step(drive_now=0.05 * mean_vec.detach().to(dtype=torch.float64))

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

    def okham_scale_telemetry(self, sigma: float = 0.5) -> Dict[str, float]:
        """Return OKHAM d=2 reflected angular-momentum balance telemetry across fast/slow bus arms."""
        x_fwd = float(self.field_fast.detach().norm().item())
        y_bwd = float(self.field_slow.detach().norm().item())
        emp = okham_balance_from_arms(x_fwd, y_bwd)
        ref = okham_d2_angular_momentum_lock(sigma=sigma)
        return {
            "x_fwd": emp["x_fwd"],
            "y_bwd": emp["y_bwd"],
            "delta2_bus": emp["delta2"],
            "delta2_ref": ref["delta2"],
            "e2_ref": ref["e2"],
            "identity_err_ref": ref["identity_err"],
        }

    def pack_sparse_field(
        self,
        *,
        bus: Literal["fast", "slow"] = "fast",
        threshold: float = 0.0,
    ) -> Tuple[Tensor, Tensor, Tuple[int, ...]]:
        """Pack active [Maybe Spinor] blocks from the fast or slow bus without bias leakage."""
        src = self.field_fast if bus == "fast" else self.field_slow
        return pack_maybe_spinor_sparse(src, threshold=threshold)

    def unpack_sparse_field(
        self,
        active_idx: Tensor,
        active_vals: Tensor,
        orig_shape: Tuple[int, ...],
        *,
        dtype: Optional[torch.dtype] = None,
    ) -> Tensor:
        """Unpack sparse bus packet back into a zero-padded dense spinor field tensor."""
        return unpack_maybe_spinor_sparse(
            active_idx,
            active_vals,
            orig_shape,
            dtype=self.dtype if dtype is None else dtype,
        )


def mobius_strip_harmonics(band_amps: Tensor) -> Tensor:
    """Exact finite lower-triangular Mobius overtone stripping (I + T_div)^{-1} x.

    Zero truncation error across harmonic WaveBus bands (1-indexed divisibility).
    """
    n = int(band_amps.shape[-1])
    t_div = torch.zeros((n, n), dtype=band_amps.dtype, device=band_amps.device)
    for a in range(1, n + 1):
        for b in range(1, a):
            if a % b == 0:
                t_div[a - 1, b - 1] = 1.0
    eye = torch.eye(n, dtype=band_amps.dtype, device=band_amps.device)
    if band_amps.dim() == 1:
        return torch.linalg.solve(eye + t_div, band_amps)
    return torch.linalg.solve(eye + t_div, band_amps.transpose(-1, -2)).transpose(-1, -2)


def kalmar_accumulate_harmonics(band_amps: Tensor) -> Tensor:
    """Dual lower-triangular Kalmar harmonic resolvent (I - T_div)^{-1} x."""
    n = int(band_amps.shape[-1])
    t_div = torch.zeros((n, n), dtype=band_amps.dtype, device=band_amps.device)
    for a in range(1, n + 1):
        for b in range(1, a):
            if a % b == 0:
                t_div[a - 1, b - 1] = 1.0
    eye = torch.eye(n, dtype=band_amps.dtype, device=band_amps.device)
    if band_amps.dim() == 1:
        return torch.linalg.solve(eye - t_div, band_amps)
    return torch.linalg.solve(eye - t_div, band_amps.transpose(-1, -2)).transpose(-1, -2)


def meissner_screen_factor(
    a_bus_perp_sq: Tensor | float,
    r_sync: float,
    phi_bar: float,
    d_eff: float,
    g_2: float = 4.0,
) -> Tensor:
    """London/Meissner phase-locked distractor screening 1 / (1 + g_2 * n_s * ||A_perp||^2)."""
    n_s = (max(0.0, float(r_sync)) ** 2) * max(0.0, float(phi_bar)) * (1.0 + 64.0 * max(0.0, float(d_eff)))
    a2 = torch.as_tensor(a_bus_perp_sq, dtype=torch.float32).clamp(min=0.0)
    return 1.0 / (1.0 + float(g_2) * n_s * a2)


def l5_bac_bilinear_couple(
    psi_basal: Tensor,
    psi_apical: Tensor,
    l6b_orexin: float = 1.0,
    ping_gamma: float = 1.0,
    beta_bac: float = 3.5,
    g_priming: float = 0.25,
) -> Tensor:
    """Causal-asymmetric L5 BAC bilinear coupling (EXACT 0.0 output when Psi_basal == 0)."""
    basal_e = (psi_basal * psi_basal).sum(dim=-1, keepdim=True)
    apical_e = (psi_apical * psi_apical).sum(dim=-1, keepdim=True)
    gate = max(0.0, float(l6b_orexin)) * max(0.0, float(ping_gamma))
    return gate * (
        psi_basal * (1.0 + float(beta_bac) * apical_e)
        + float(g_priming) * basal_e * psi_apical
    )


def abrikosov_vortex_core(slow_phase_rad: float, n_blocks: int = 512) -> int:
    """Spiral vortex core index r_0 shifting smoothly between ENCODE [0,pi) and RETRIEVE [pi,2pi)."""
    frac = (float(slow_phase_rad) % (2.0 * math.pi)) / (2.0 * math.pi)
    if frac < 0.5:
        return int((0.15 + 0.30 * (frac * 2.0)) * n_blocks) % max(1, n_blocks)
    return int((0.55 + 0.35 * ((frac - 0.5) * 2.0)) * n_blocks) % max(1, n_blocks)


def toroidal_rns_wave_key(
    symbol: str = "",
    coords: Sequence[float] | None = None,
    d_k: int = 32,
    coord_scale: float = 0.55,
    dtype: torch.dtype = torch.float64,
) -> Tensor:
    """Continuous toroidal RNS-FHRR algebraic wave key on S^(d_k-1) (ZERO SHA-256!).

    - For continuous coordinates `(x, y, ...)`: gentle RNS-prime harmonic phases produce
      smooth overlap cos(k(x), k(x+dx)) > 0.85 for small shifts while dropping off at distance.
    - For discrete symbols: deterministic polynomial residue encoding modulo the 8 coprime
      RNS primes (3, 5, 7, 11, 13, 17, 19, 23) + position-dependent non-commutative phase
      yields near-orthogonal unit keys without cryptographic hashing.
    """
    n_pairs = max(1, int(d_k) // 2)
    mods = RNS_MODULI
    vals: List[float] = []
    # Compute smooth continuous coordinate phase offsets
    c_list = [float(c) for c in coords] if coords else []
    # Compute deterministic algebraic symbol seed phases (zero hashlib / SHA-256!)
    s_bytes = symbol.encode("utf-8") if symbol else b""
    sym_acc = [0.0] * len(mods)
    if s_bytes:
        for pos, b in enumerate(s_bytes):
            for mi, p in enumerate(mods):
                # Position-weighted coprime polynomial phase modulo prime p
                sym_acc[mi] += float(((b + 1) * (pos + 1) * (mi + 3)) % (2 * p)) * (math.pi / float(p))
    for k in range(n_pairs):
        p = float(mods[k % len(mods)])
        ang = 0.0
        if s_bytes:
            # Mix multiple prime harmonics with character-position dispersion
            ang += sym_acc[k % len(mods)] * (1.0 + 0.37 * float(k // len(mods)))
            ang += sym_acc[(k + 3) % len(mods)] * 0.6180339887498949 * float(k + 1)
            ang += float((k + 1) * len(s_bytes)) * (2.0 * math.pi / p)
        if c_list:
            # Gentle toroidal frequency ladder so nearby coords share cos > 0.85
            freq = coord_scale * (0.35 + 0.85 * (float(k % 8) / 7.0)) * (1.0 / (1.0 + 0.08 * float(k // 8)))
            for ci, cv in enumerate(c_list):
                dir_w = math.cos(float(k + 1) * 1.13 + float(ci) * 1.57079632679)
                ang += freq * cv * dir_w
        vals.append(math.cos(ang))
        vals.append(math.sin(ang))
    while len(vals) < int(d_k):
        vals.append(1.0)
    v = torch.tensor(vals[: int(d_k)], dtype=dtype)
    return v / v.norm().clamp_min(1e-12)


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
        if manifold == "su2" and c_t.shape[-1] == 4 and p_t.shape[-1] == 4:
            c_phi = (c_t * c_t).sum(dim=-1)
            p_phi = (p_t * p_t).sum(dim=-1)
            re_ip = (
                c_t[..., 0] * p_t[..., 0]
                + c_t[..., 3] * p_t[..., 3]
                + c_t[..., 1] * p_t[..., 1]
                + c_t[..., 2] * p_t[..., 2]
            )
            im_ip = (
                p_t[..., 0] * c_t[..., 3]
                - p_t[..., 3] * c_t[..., 0]
                - p_t[..., 1] * c_t[..., 2]
                + p_t[..., 2] * c_t[..., 1]
            )
            fid = (re_ip * re_ip + im_ip * im_ip) / (c_phi * p_phi).clamp_min(1e-18)
            amp_match = (2.0 * c_phi * p_phi) / (c_phi * c_phi + p_phi * p_phi).clamp_min(1e-18)
            sim = float((fid * amp_match).mean().item())
            return max(0.0, min(1.0, sim))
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


@dataclass
class CavityEnergyLedger:
    """Exact 5-bucket nested cavity energy conservation ledger (+ collapse back-reaction work)."""

    e_active: float = 0.0
    e_stored: float = 0.0
    e_transferred: float = 0.0
    e_damped: float = 0.0
    e_collapse_work: float = 0.0

    @property
    def total(self) -> float:
        return float(
            self.e_active
            + self.e_stored
            + self.e_transferred
            + self.e_damped
            + self.e_collapse_work
        )

    def record_storage(self, delta: float) -> None:
        d = float(delta)
        self.e_active -= d
        self.e_stored += d

    def record_transfer(self, delta: float) -> None:
        d = float(delta)
        self.e_active -= d
        self.e_transferred += d

    def record_damping(self, delta: float) -> None:
        d = float(delta)
        self.e_active -= d
        self.e_damped += d

    def book_collapse_work(self, work: float) -> None:
        w = float(work)
        self.e_active -= w
        self.e_collapse_work += w


def cayley_rabi_2shell_step(
    psi_inner: Tensor,
    psi_middle: Tensor,
    t_rabi: float = 0.35,
) -> Tuple[Tensor, Tensor]:
    """Zero-SFU unitary Cayley 2-shell Rabi coupling (100% transfer at t=1 vs <=50% diffusion)."""
    t = float(t_rabi)
    t2 = t * t
    inv = 1.0 / (1.0 + t2)
    c = (1.0 - t2) * inv
    s = (2.0 * t) * inv
    return c * psi_inner - s * psi_middle, s * psi_inner + c * psi_middle


def cayley_rabi_3shell_step(
    psi_inner: Tensor,
    psi_middle: Tensor,
    psi_outer: Tensor,
    tau: float = 0.35,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Zero-SFU unitary Cayley 3-shell Rabi coupling (Inner <-> Middle <-> Outer).

    Exact Cayley transform U = (I + tau*A)(I - tau*A)^{-1} of the skew-symmetric tridiagonal
    generator A = [[0, 1, 0], [-1, 0, 1], [0, -1, 0]]; preserves sum ||psi_s||^2 identically.
    """
    t = float(tau)
    t2 = t * t
    inv = 1.0 / (1.0 + 2.0 * t2)
    # Row 0: [1, 2t, 2t^2] / (1 + 2t^2)
    # Row 1: [-2t, 1 - 2t^2, 2t] / (1 + 2t^2)
    # Row 2: [2t^2, -2t, 1] / (1 + 2t^2)
    p_in = inv * (psi_inner + (2.0 * t) * psi_middle + (2.0 * t2) * psi_outer)
    p_mid = inv * ((-2.0 * t) * psi_inner + (1.0 - 2.0 * t2) * psi_middle + (2.0 * t) * psi_outer)
    p_out = inv * ((2.0 * t2) * psi_inner + (-2.0 * t) * psi_middle + psi_outer)
    return p_in, p_mid, p_out


def nested_wheel_multichord_step(
    ring: Tensor,
    nucleus: Tensor | None = None,
    *,
    chord_offsets: Sequence[int] | None = None,
    spoke_gain: float = 0.15,
    dt_unitary: float = 0.25,
    unitary: bool = False,
) -> Tuple[Tensor, Tensor | None]:
    """Nested-wheel {+/-1, +/-3, +/-5, +/-N/4, +/-N/2} multi-chord + spoke routing.

    - unitary=False: symmetric dyadic midpoint exchanges conserving exact total sum.
    - unitary=True:  skew-Hermitian Cayley unitary propagation preserving antipodal
                     quarter-turn (|0> +/- |N/2> -> N/4) 2x / 0 interference.
    """
    n = int(ring.shape[0])
    offsets = (
        tuple(int(o) for o in chord_offsets)
        if chord_offsets is not None
        else tuple(sorted({o for o in (1, 3, 5, max(1, n // 4), max(1, n // 2)) if 0 < o < n}))
    )
    if unitary:
        # Build exact symmetric graph Laplacian L and step via Cayley (I - i*dt*L)(I + i*dt*L)^{-1}
        l_mat = torch.zeros((n, n), dtype=torch.float64, device=ring.device)
        for off in offsets:
            for i in range(n):
                j = (i + off) % n
                l_mat[i, i] += 1.0
                l_mat[i, j] -= 1.0
                if j != i:
                    l_mat[j, j] += 1.0
                    l_mat[j, i] -= 1.0
        eye = torch.eye(n, dtype=torch.complex128, device=ring.device)
        lc = (0.5 * float(dt_unitary)) * l_mat.to(dtype=torch.complex128)
        psi_c = ring.to(dtype=torch.complex128)
        rhs = (eye - 1j * lc) @ psi_c
        out_c = torch.linalg.solve(eye + 1j * lc, rhs)
        return out_c, nucleus

    e = ring.clone()
    for off in offsets:
        limit = (n // 2) if (off * 2 == n) else n
        for i in range(limit):
            j = (i + off) % n
            if i == j:
                continue
            mid = 0.5 * (e[i] + e[j])
            e[i] = mid
            e[j] = mid
    nuc_out = nucleus
    if nucleus is not None and float(spoke_gain) > 0.0:
        sg = max(0.0, min(0.5, float(spoke_gain)))
        mean_r = e.mean(dim=0)
        delta = sg * (mean_r - nucleus)
        nuc_out = nucleus + delta
        e = e - delta / float(n)
    return e, nuc_out


def biharmonic_enstrophy_damp(field: Tensor, nu: float = 0.04) -> Tuple[Tensor, float]:
    """Selective biharmonic -nu * Delta^2 enstrophy damping along dim=0 (0 loss on fundamental)."""
    lap1 = torch.roll(field, -1, dims=0) + torch.roll(field, 1, dims=0) - 2.0 * field
    lap2 = torch.roll(lap1, -1, dims=0) + torch.roll(lap1, 1, dims=0) - 2.0 * lap1
    damped = field - float(nu) * lap2
    e_before = float((field * field).sum().item())
    e_after = float((damped * damped).sum().item())
    return damped, max(0.0, e_before - e_after)


class DefaultModeCavity:
    """Quiet-room reflective WaveBus <-> Holon Default-Mode cavity (V1 == 0.0, HYPOTHESIS)."""

    def __init__(self, n_sites: int = 16, dtype: torch.dtype = torch.float64) -> None:
        self.n_sites = int(n_sites)
        self.dtype = dtype
        self.cavity_field = torch.zeros((self.n_sites,), dtype=dtype)
        self.ledger = CavityEnergyLedger(e_active=0.0)
        self.hypotheses_emitted: int = 0
        self.last_proposal_id: int | None = None
        self.unicursal_shell: int = 0
        self.unicursal_visited_mask: int = 0

    def reset(self, init_field: Tensor | None = None) -> None:
        if init_field is not None:
            self.cavity_field = init_field.detach().to(dtype=self.dtype).clone()
        else:
            self.cavity_field.zero_()
        e0 = float((self.cavity_field * self.cavity_field).sum().item())
        self.ledger = CavityEnergyLedger(e_active=e0)
        self.hypotheses_emitted = 0
        self.last_proposal_id = None
        self.unicursal_shell = 0
        self.unicursal_visited_mask = 0

    def step_cavity(
        self,
        psi_ext: Tensor,
        holon_chord: Tensor,
        *,
        phi_goal: float = 0.80,
        nu_biharm: float = 0.04,
        g_cavity: float = 0.14,
        alpha_sat: float = 0.25,
        seam_thresh: float = 0.20,
        holon: object | None = None,
        tap_name: str = "default",
    ) -> Dict[str, object]:
        """Step reflective DMN cavity keeping V1 strictly 0.0 when psi_ext == 0."""
        pe = psi_ext.detach().to(dtype=self.dtype)
        hc = holon_chord.detach().to(dtype=self.dtype).reshape(-1)
        if hc.numel() != self.n_sites:
            buf = torch.zeros((self.n_sites,), dtype=self.dtype, device=pe.device)
            n = min(self.n_sites, hc.numel())
            buf[:n] = hc[:n]
            hc = buf

        # Strict L5 BAC zero-hallucination gate on primary V1
        v1_out = l5_bac_bilinear_couple(pe, self.cavity_field.to(device=pe.device, dtype=self.dtype)[: pe.shape[-1]] if pe.numel() <= self.n_sites else pe)
        v1_max = float(v1_out.abs().max().item()) if v1_out.numel() > 0 else 0.0

        # Split proper time: dtau_ext == 0 in dark room while dtau_int > 0
        dtau_ext = float((pe * pe).sum().sqrt().item())
        phi_mem = float((hc * hc).mean().item())
        dtau_int = math.sqrt(max(0.0, 2.0 * phi_mem * max(0.0, float(phi_goal))))

        # Seed subtle memory echo on cavity field + apply selective biharmonic enstrophy damping
        u = self.cavity_field.to(device=pe.device, dtype=self.dtype) + 0.02 * hc
        u_d, d_enst = biharmonic_enstrophy_damp(u, nu=nu_biharm)
        self.ledger.record_damping(d_enst)
        mean_c = u_d.mean()
        # Rational Phi_4-saturated constructive cavity gain (0 SFUs)
        u_next = u_d + float(g_cavity) * mean_c / (1.0 + float(alpha_sat) * mean_c * mean_c)
        self.cavity_field = u_next.detach()
        self.ledger.e_active = float((u_next * u_next).sum().item())

        fund_amp = float(u_next.mean().abs().item())
        noise_amp = float((u_next - u_next.mean()).abs().max().item())
        breached = fund_amp >= float(seam_thresh)
        emitted_pid: int | None = None
        if breached and holon is not None and hasattr(holon, "write_episode") and tap_name in getattr(holon, "taps", {}):
            from holofield.holon import SourceTag

            d_k = int(getattr(holon, "d_k"))
            d_out = int(getattr(holon, "d_out"))
            k_h = toroidal_rns_wave_key(symbol=f"hyp:{self.hypotheses_emitted}", d_k=d_k, dtype=torch.float64)
            v_h = torch.zeros((d_out,), dtype=torch.float64)
            n_v = min(d_out, u_next.numel())
            v_h[:n_v] = u_next[:n_v].detach().cpu().to(dtype=torch.float64)
            w_res = holon.write_episode(  # type: ignore[attr-defined]
                tap_name=tap_name,
                raw_key=k_h,
                value=v_h,
                source_tag=SourceTag.HYPOTHESIS,
                gloss="dmn_spontaneous_hypothesis",
                protect_anchor=False,
            )
            emitted_pid = int(w_res.get("proposal_id", -1)) if isinstance(w_res, dict) else None
            self.last_proposal_id = emitted_pid
            self.hypotheses_emitted += 1
        elif breached:
            self.hypotheses_emitted += 1

        visited_shell = self.unicursal_shell
        self.unicursal_visited_mask |= 1 << visited_shell
        self.unicursal_shell = chartres_unicursal_next(visited_shell)

        return {
            "v1_max": v1_max,
            "dtau_ext": dtau_ext,
            "dtau_int": dtau_int,
            "fund_amp": fund_amp,
            "noise_amp": noise_amp,
            "seam_breached": breached,
            "proposal_id": emitted_pid,
            "probe_query": "?" if breached else "",
            "efference_pred": u_next.detach().clone(),
            "unicursal_shell": visited_shell,
            "unicursal_next_shell": self.unicursal_shell,
            "unicursal_visited_count": self.unicursal_visited_mask.bit_count(),
        }


class AdaptiveVernierPLL:
    """Zero-SFU adaptive master tempo PLL, survival-threshold bonds & Debye-Waller jitter gate."""

    def __init__(
        self,
        k_pll: float = 0.25,
        theta_surv: float = 0.30,
        theta_jitter: float = 0.35,
        moduli: Sequence[int] = RNS_MODULI,
    ) -> None:
        self.alpha_tempo: float = 1.0
        self.k_pll = float(k_pll)
        self.theta_surv = float(theta_surv)
        self.theta_jitter = float(theta_jitter)
        self.moduli: Tuple[int, ...] = tuple(int(m) for m in moduli)
        self.bonds = torch.zeros((len(self.moduli),), dtype=torch.float64)

    def reset(self) -> None:
        self.alpha_tempo = 1.0
        self.bonds.zero_()

    def step_pll(self, tempo_obs: float) -> float:
        """Zero-SFU rational PLL contraction toward observed tempo stretch."""
        self.alpha_tempo = self.alpha_tempo + self.k_pll * (float(tempo_obs) - self.alpha_tempo)
        return self.alpha_tempo

    def update_survival_bonds(
        self,
        corrs: Tensor,
        theta_surv: float | None = None,
        gain: float = 0.1,
    ) -> Tensor:
        """Hard survival-threshold bonds: sub-threshold decoys extinguish identically to 0.0."""
        th = self.theta_surv if theta_surv is None else float(theta_surv)
        c = corrs.to(dtype=self.bonds.dtype, device=self.bonds.device)
        if c.numel() != self.bonds.numel():
            self.bonds = torch.zeros_like(c)
        alive = c > th
        self.bonds = torch.where(alive, self.bonds + float(gain) * (c - th), torch.zeros_like(self.bonds))
        return self.bonds

    def evaluate_jitter_combs(
        self,
        clock: RNSPhaseClock,
        residues: Sequence[Optional[int]] | None = None,
        *,
        sigma_t: float = 0.0,
        phase_samples: Tensor | None = None,
        theta_jitter: float | None = None,
    ) -> Dict[str, object]:
        """Debye-Waller jitter gate dropping washed-out fast combs to 0.0 / P_abstain."""
        tj = self.theta_jitter if theta_jitter is None else float(theta_jitter)
        if phase_samples is not None:
            re_m = torch.cos(phase_samples).mean(dim=0)
            im_m = torch.sin(phase_samples).mean(dim=0)
            coherences = torch.sqrt(re_m * re_m + im_m * im_m)
        else:
            # Zero-SFU 8-fold rational cubic survival Debye-Waller approximation exp(-2 pi^2 s^2 / p^2)
            p_t = torch.tensor(self.moduli, dtype=torch.float64)
            args = (2.0 * (math.pi ** 2) * (float(sigma_t) ** 2)) / (p_t * p_t)
            u = torch.clamp(args, max=25.0) * 0.125
            s1 = 6.0 / (6.0 + u * (6.0 + u * (3.0 + u)))
            s2 = s1 * s1
            s4 = s2 * s2
            coherences = s4 * s4

        active_mask = coherences > tj
        active_count = int(active_mask.sum().item())
        active_primes = [self.moduli[i] for i in range(len(self.moduli)) if bool(active_mask[i].item())]
        span = 1
        for p in active_primes:
            span *= p

        decoded_tick: Optional[int] = None
        bad_idx: int = -1
        p_abstain = 1.0
        if residues is not None and active_count >= 6:
            masked: List[Optional[int]] = [
                (residues[i] if bool(active_mask[i].item()) else None)
                for i in range(len(self.moduli))
            ]
            try:
                decoded_tick, bad_idx = clock.rrns_decode(masked)
                p_abstain = 0.0
            except ValueError:
                decoded_tick = None
                p_abstain = 1.0
        elif active_count >= 6:
            p_abstain = 0.0

        return {
            "coherences": coherences,
            "active_mask": active_mask,
            "active_count": active_count,
            "active_primes": active_primes,
            "vernier_span": span,
            "decoded_tick": decoded_tick,
            "bad_idx": bad_idx,
            "p_abstain": p_abstain,
        }


def promote_cycle_nucleus(prev_nucleus: Tensor, cycle_rotor: Tensor) -> Tuple[Tensor, Tensor]:
    """Bind cycle rotor non-commutatively onto nucleus: (N_t = C_t * N_{t-1}, conj(C_t))."""
    c_u = cycle_rotor / cycle_rotor.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    n_t = quat_mul(c_u, prev_nucleus)
    return n_t, quat_conj(c_u)


def hpp_tlm_90deg_step(field_4hw: Tensor, wall_mask: Tensor | None = None) -> Tensor:
    """Zero-trig, zero-sqrt HPP/TLM 90-degree head-on cardinal unitary scattering sheet.

    field_4hw channels: 0=E, 1=N, 2=W, 3=S. Strictly energy-conserving and involutive (U^2 = I).
    """
    d_e, d_n, d_w, d_s = field_4hw[0], field_4hw[1], field_4hw[2], field_4hw[3]
    q_sc = 0.5 * ((d_e + d_w) - (d_n + d_s))
    s_e = d_e - q_sc
    s_n = d_n + q_sc
    s_w = d_w - q_sc
    s_s = d_s + q_sc
    if wall_mask is not None:
        o_e = torch.where(wall_mask, d_w, s_e)
        o_n = torch.where(wall_mask, d_s, s_n)
        o_w = torch.where(wall_mask, d_e, s_w)
        o_s = torch.where(wall_mask, d_n, s_s)
        s_e, s_n, s_w, s_s = o_e, o_n, o_w, o_s
    return torch.stack(
        [
            torch.roll(s_e, shifts=1, dims=1),
            torch.roll(s_n, shifts=-1, dims=0),
            torch.roll(s_w, shifts=-1, dims=1),
            torch.roll(s_s, shifts=1, dims=0),
        ],
        dim=0,
    )


def su2_orthant_codes(q: Tensor) -> Tensor:
    """Map (..., 4) SU(2) spinors onto {+1, -1}^4 tesseract orthant indices 0..15."""
    b0 = (q[..., 0] >= 0.0).to(dtype=torch.int64)
    b1 = (q[..., 1] >= 0.0).to(dtype=torch.int64)
    b2 = (q[..., 2] >= 0.0).to(dtype=torch.int64)
    b3 = (q[..., 3] >= 0.0).to(dtype=torch.int64)
    return (b0 << 3) | (b1 << 2) | (b2 << 1) | b3


def su2_orthant_bitmask(q: Tensor) -> int:
    """Return 16-bit occupancy mask of visited {+1, -1}^4 orthants for spinor batch q."""
    codes = su2_orthant_codes(q).detach().reshape(-1).cpu().tolist()
    mask = 0
    for c in codes:
        mask |= 1 << (int(c) & 15)
    return mask


class CliffordTorusOrthantTracker:
    """Live {+1, -1}^4 (16-orthant) SU(2) Clifford-torus occupancy & AHP detuning tracker.

    - CREATIVE mode: coprime Bohr-lift windings (1, sqrt(5)) stepped with zero-SFU
      2D rational Cayley rotors sweep >= 14/16 (typ. 16/16) orthants over 64-128 ticks.
    - LOGIC mode: rational chord knot lock (e.g. 1:1) stays confined to <= 6/16 (typ. 4/16).
    - trigger_ahp_detune(): releases rational lock back to coprime windings without
      resetting torus phase, recovering >= 14/16 orthants within 64 ticks.
    """

    def __init__(
        self,
        window: int = 128,
        dt_phase: float = 0.73,
        mode: Literal["CREATIVE", "LOGIC"] = "CREATIVE",
    ) -> None:
        self.window = max(16, int(window))
        self.dt_phase = float(dt_phase)
        self.mode: Literal["CREATIVE", "LOGIC"] = mode
        inv_s2 = 1.0 / math.sqrt(2.0)
        self._z1_re = inv_s2
        self._z1_im = 0.0
        self._z2_re = inv_s2
        self._z2_im = 0.0
        self._masks: deque[int] = deque(maxlen=self.window)
        self._w1 = 1.0
        self._w2 = math.sqrt(5.0) if mode == "CREATIVE" else 1.0
        self._r1_c, self._r1_s = self._make_rotor_2d(self._w1 * self.dt_phase)
        self._r2_c, self._r2_s = self._make_rotor_2d(self._w2 * self.dt_phase)
        self.last_norm_err: float = 0.0
        self.ahp_detune_count: int = 0

    @staticmethod
    def _make_rotor_2d(angle: float) -> Tuple[float, float]:
        t = math.tan(0.5 * float(angle))
        t2 = t * t
        inv = 1.0 / (1.0 + t2)
        return (1.0 - t2) * inv, (2.0 * t) * inv

    def set_mode(
        self,
        mode: Literal["CREATIVE", "LOGIC"],
        harmonic_ratio: Tuple[float, float] | None = None,
        clear_window: bool = False,
    ) -> None:
        self.mode = mode
        if harmonic_ratio is not None:
            self._w1, self._w2 = float(harmonic_ratio[0]), float(harmonic_ratio[1])
        elif mode == "CREATIVE":
            self._w1, self._w2 = 1.0, math.sqrt(5.0)
        else:
            # Rational 1:1 chord knot lock: align z2 phase with z1 so trajectory stays on <=4 orthants
            self._w1, self._w2 = 1.0, 1.0
            self._z2_re, self._z2_im = self._z1_re, self._z1_im
        self._r1_c, self._r1_s = self._make_rotor_2d(self._w1 * self.dt_phase)
        self._r2_c, self._r2_s = self._make_rotor_2d(self._w2 * self.dt_phase)
        if clear_window:
            self._masks.clear()

    def trigger_ahp_detune(self) -> None:
        """Post-burst AHP ratio detuning back to coprime CREATIVE Bohr-lift exploration."""
        self.set_mode("CREATIVE", harmonic_ratio=(1.0, math.sqrt(5.0)), clear_window=True)
        self.ahp_detune_count += 1

    @property
    def occupancy_mask(self) -> int:
        mask = 0
        for m in self._masks:
            mask |= m
        return mask

    @property
    def visited_orthants(self) -> int:
        return self.occupancy_mask.bit_count()

    def observe_spinors(self, q: Tensor) -> Dict[str, int]:
        m = su2_orthant_bitmask(q)
        self._masks.append(m)
        um = self.occupancy_mask
        return {"tick_mask": m, "mask_u16": um, "visited_orthants": um.bit_count()}

    def step_torus(
        self,
        steps: int = 1,
        mode: Literal["CREATIVE", "LOGIC"] | None = None,
        dtype: torch.dtype = torch.float64,
    ) -> Dict[str, object]:
        if mode is not None and mode != self.mode:
            self.set_mode(mode, clear_window=True)
        max_err = 0.0
        inv_s2 = 1.0 / math.sqrt(2.0)
        for _ in range(max(1, int(steps))):
            nz1r = self._r1_c * self._z1_re - self._r1_s * self._z1_im
            nz1i = self._r1_s * self._z1_re + self._r1_c * self._z1_im
            nz2r = self._r2_c * self._z2_re - self._r2_s * self._z2_im
            nz2i = self._r2_s * self._z2_re + self._r2_c * self._z2_im
            self._z1_re, self._z1_im = nz1r, nz1i
            self._z2_re, self._z2_im = nz2r, nz2i
            q_sq = nz1r * nz1r + nz1i * nz1i + nz2r * nz2r + nz2i * nz2i
            err = abs(math.sqrt(q_sq) - 1.0)
            if err > max_err:
                max_err = err
            # Keep exact Clifford-torus balance |z1|=|z2|=1/sqrt(2) with zero long-run drift
            n1 = math.sqrt(max(1e-24, nz1r * nz1r + nz1i * nz1i))
            n2 = math.sqrt(max(1e-24, nz2r * nz2r + nz2i * nz2i))
            self._z1_re, self._z1_im = (nz1r / n1) * inv_s2, (nz1i / n1) * inv_s2
            self._z2_re, self._z2_im = (nz2r / n2) * inv_s2, (nz2i / n2) * inv_s2
            code = (
                ((1 if self._z1_re >= 0.0 else 0) << 3)
                | ((1 if self._z1_im >= 0.0 else 0) << 2)
                | ((1 if self._z2_re >= 0.0 else 0) << 1)
                | (1 if self._z2_im >= 0.0 else 0)
            )
            self._masks.append(1 << code)
        self.last_norm_err = max_err
        q_cur = torch.tensor(
            [self._z1_re, self._z1_im, self._z2_re, self._z2_im], dtype=dtype
        )
        um = self.occupancy_mask
        return {
            "q": q_cur,
            "mask_u16": um,
            "visited_orthants": um.bit_count(),
            "mode": self.mode,
            "norm_err": max_err,
        }


def smem_swz256(slot: int | Tensor) -> int | Tensor:
    """2-tap cyclic GF(2) disjoint-bit XOR shared-memory bank-conflict-free swizzle.

    Exact involution on both [0, 64) (slot >> 6 == 0) and [0, 256) matching
    holofield/cuda/su2_cayley_kernel.cu; 8/8 bank spread across {1, 2, 4, 8, 16, 32}.
    """
    return slot ^ (((slot >> 3) ^ (slot >> 6)) & 7)


def compute_vortex_dipole_and_aspect_drag(
    jx: Tensor,
    jy: Tensor | None = None,
    *,
    lift_cl: float = 1.0,
    aspect_ratio: float | None = None,
    stokes_box: Tuple[int, int, int, int] | None = None,
) -> Dict[str, object]:
    """Lift 2D (J_x, J_y) or 4-channel HPP wave sheets into out-of-plane omega_z curl.

    Verifies the discrete Stokes area-vs-perimeter circulation identity, reports
    counter-rotating (+Gamma, -Gamma) tip-vortex core balance, and computes Prandtl
    induced metabolic drag C_D,i = C_L^2 / (pi * AR) across active RNS x WaveBus span.
    """
    if jy is None:
        if jx.dim() != 3 or int(jx.shape[0]) != 4:
            raise ValueError("Single-tensor input must be a 4-channel HPP sheet of shape (4, H, W)")
        jx_2d = (jx[0] - jx[2]).to(dtype=torch.float64)
        jy_2d = (jx[1] - jx[3]).to(dtype=torch.float64)
    else:
        if jx.dim() != 2 or jy.dim() != 2 or jx.shape != jy.shape:
            raise ValueError("jx and jy must be matching 2D tensors of shape (H, W)")
        jx_2d = jx.to(dtype=torch.float64)
        jy_2d = jy.to(dtype=torch.float64)

    h_dim, w_dim = int(jx_2d.shape[0]), int(jx_2d.shape[1])
    if h_dim < 4 or w_dim < 4:
        raise ValueError(f"Wave sheet must be at least 4x4, got ({h_dim}, {w_dim})")

    u_h = 0.5 * (jx_2d[:, :-1] + jx_2d[:, 1:])  # (H, W - 1)
    v_v = 0.5 * (jy_2d[:-1, :] + jy_2d[1:, :])  # (H - 1, W)
    omega_z = u_h[:-1, :] + v_v[:, 1:] - u_h[1:, :] - v_v[:, :-1]  # (H - 1, W - 1)

    if stokes_box is None:
        y0 = max(0, (h_dim - 1) // 4)
        y1 = min(h_dim - 1, max(y0 + 1, (3 * (h_dim - 1)) // 4))
        x0 = max(0, (w_dim - 1) // 4)
        x1 = min(w_dim - 1, max(x0 + 1, (3 * (w_dim - 1)) // 4))
    else:
        y0, y1, x0, x1 = (int(v) for v in stokes_box)

    stokes_area = float(omega_z[y0:y1, x0:x1].sum().item())
    stokes_perim = float(
        (
            u_h[y0, x0:x1].sum()
            + v_v[y0:y1, x1].sum()
            - u_h[y1, x0:x1].sum()
            - v_v[y0:y1, x0].sum()
        ).item()
    )
    stokes_error = abs(stokes_area - stokes_perim)

    pos_core = float(omega_z.max().item())
    neg_core = float(omega_z.min().item())
    pos_circulation = float(omega_z.clamp_min(0.0).sum().item())
    neg_circulation = float(omega_z.clamp_max(0.0).sum().item())
    net_vorticity = float(omega_z.sum().item())
    dipole_core_sum = pos_core + neg_core

    ar = (
        float(aspect_ratio)
        if aspect_ratio is not None
        else float(max(w_dim, 1)) / float(len(RNS_MODULI))
    )
    ar = max(1e-6, ar)
    induced_drag = (float(lift_cl) ** 2) / (math.pi * ar)

    return {
        "omega_z": omega_z,
        "u_h": u_h,
        "v_v": v_v,
        "stokes_area": stokes_area,
        "stokes_perim": stokes_perim,
        "stokes_error": stokes_error,
        "pos_core": pos_core,
        "neg_core": neg_core,
        "dipole_core_sum": dipole_core_sum,
        "pos_circulation": pos_circulation,
        "neg_circulation": neg_circulation,
        "net_vorticity": net_vorticity,
        "aspect_ratio": ar,
        "induced_drag": induced_drag,
    }


def masked_modular_variance_drop(
    prime_p: int,
    scores: Tensor | None = None,
) -> Dict[str, float]:
    """Evaluate masked modular shift variance drop (1.0 -> 0.5 on centered observables)."""
    p = int(prime_p)
    if p < 2:
        raise ValueError(f"prime_p must be >= 2, got {prime_p}")
    if scores is None:
        xs_p = torch.arange(p, dtype=torch.int64)
        fp = torch.where(
            xs_p == 0,
            torch.zeros_like(xs_p, dtype=torch.float64),
            torch.where(
                xs_p <= (p // 2),
                torch.ones_like(xs_p, dtype=torch.float64),
                -torch.ones_like(xs_p, dtype=torch.float64),
            ),
        )
    else:
        fp = scores.to(dtype=torch.float64).reshape(-1)
        if int(fp.numel()) != p:
            raise ValueError(f"scores must have length prime_p={p}, got {fp.numel()}")
        xs_p = torch.arange(p, dtype=torch.int64, device=fp.device)

    fp = fp - fp.mean()
    rms = torch.sqrt((fp * fp).mean()).clamp_min(1e-12)
    fp = fp / rms
    ms_p = xs_p.unsqueeze(0)
    xx_p = xs_p.unsqueeze(1)
    f1 = fp[xx_p]
    f2_masked = fp[(xx_p - ms_p) % p]
    var_unmasked = float(((0.5 * (f1 + f1)) ** 2).mean().item())
    var_masked = float(((0.5 * (f1 + f2_masked)) ** 2).mean().item())
    return {
        "prime": float(p),
        "var_unmasked": var_unmasked,
        "var_masked": var_masked,
        "ratio": var_masked / max(var_unmasked, 1e-12),
    }


def leave_one_digit_out_stencil_check(
    side_observations: Tensor,
    baseline_observations: Tensor | None = None,
    *,
    tol: float = 1e-6,
) -> Dict[str, object]:
    """3-side leave-one-digit-out 2/3 stencil recovery & blind single-digit shift detector."""
    obs = side_observations.to(dtype=torch.float64)
    if obs.shape != (3, 3):
        raise ValueError(f"Expected (3, 3) side_observations matrix, got {tuple(obs.shape)}")
    mask_3 = ~torch.eye(3, dtype=torch.bool, device=obs.device)
    multiplicity_ok = bool((mask_3.sum(dim=0) == 2).all().item())
    recovered = torch.stack([obs[1, 0], obs[0, 1], obs[0, 2]])
    c_errs = [
        abs(float((obs[1, 0] - obs[2, 0]).item())),
        abs(float((obs[0, 1] - obs[2, 1]).item())),
        abs(float((obs[0, 2] - obs[1, 2]).item())),
    ]
    consistency_error = max(c_errs)

    side_diffs: List[float] | None = None
    blind_shift_digit: int | None = None
    if baseline_observations is not None:
        base = baseline_observations.to(dtype=torch.float64, device=obs.device)
        if base.shape != (3, 3):
            raise ValueError(f"Expected (3, 3) baseline_observations matrix, got {tuple(base.shape)}")
        diffs_t = (obs - base).abs().sum(dim=1)
        side_diffs = [float(diffs_t[i].item()) for i in range(3)]
        blind_sides = [i for i, d in enumerate(side_diffs) if d <= float(tol)]
        loud_sides = [i for i, d in enumerate(side_diffs) if d > float(tol)]
        if len(blind_sides) == 1 and len(loud_sides) == 2:
            blind_shift_digit = blind_sides[0]

    return {
        "multiplicity_ok": multiplicity_ok,
        "recovered_digits": recovered,
        "consistency_error": consistency_error,
        "side_diffs": side_diffs,
        "blind_shift_digit": blind_shift_digit,
    }


class DualPrimeGraphDetector:
    """Dual Near/Far prime-graph contradiction & low-order periodic bias detector.

    Compares Near-Prime ({3, 5, 7}) residue-binned masked pair energy drops against
    Far-Prime ({17, 19, 23}) periodic smoothed-cost telescoping deltas (~0.0 identically).
    Emits an EpistemicQuestion(ambiguity_kind="PRIME_SCALE_BIAS") when the cross-scale
    gap exceeds theta_prime, blocking unverified promotion to VERIFIED memory.
    """

    def __init__(
        self,
        max_window: int = 512,
        theta_prime: float = 0.12,
        min_samples: int = 69,
    ) -> None:
        self.max_window = max(69, int(max_window))
        self.theta_prime = float(theta_prime)
        self.min_samples = max(46, int(min_samples))
        self._scores: deque[float] = deque(maxlen=self.max_window)
        self.last_near_drop: float = 0.0
        self.last_far_delta: float = 0.0
        self.last_gap: float = 0.0
        self.dominant_near_prime: int = NEAR_PRIMES[0]
        self.bias_alert_active: bool = False
        self.last_question: object | None = None

    def reset(self) -> None:
        self._scores.clear()
        self.last_near_drop = 0.0
        self.last_far_delta = 0.0
        self.last_gap = 0.0
        self.dominant_near_prime = NEAR_PRIMES[0]
        self.bias_alert_active = False
        self.last_question = None

    def summary(self) -> Dict[str, object]:
        return {
            "delta_e_near": self.last_near_drop,
            "delta_e_far": self.last_far_delta,
            "prime_graph_gap": self.last_gap,
            "theta_prime": self.theta_prime,
            "dominant_near_prime": self.dominant_near_prime,
            "bias_detected": self.bias_alert_active,
            "epistemic_question": self.last_question,
        }

    def evaluate_signal(
        self,
        scores: Tensor | Sequence[float] | None = None,
        *,
        theta_prime: float | None = None,
        step: int = 0,
        ledger: object | None = None,
    ) -> Dict[str, object]:
        thresh = float(self.theta_prime if theta_prime is None else theta_prime)
        if scores is None:
            if len(self._scores) < self.min_samples:
                self.last_near_drop = 0.0
                self.last_far_delta = 0.0
                self.last_gap = 0.0
                self.bias_alert_active = False
                self.last_question = None
                return self.summary()
            sig = torch.tensor(list(self._scores), dtype=torch.float64)
        elif isinstance(scores, Tensor):
            sig = scores.detach().to(dtype=torch.float64).reshape(-1)
        else:
            sig = torch.tensor(list(scores), dtype=torch.float64).reshape(-1)

        n_steps = int(sig.numel())
        if n_steps < 46:
            self.last_near_drop = 0.0
            self.last_far_delta = 0.0
            self.last_gap = 0.0
            self.bias_alert_active = False
            self.last_question = None
            return self.summary()

        sig = sig - sig.mean()
        rms = float(torch.sqrt((sig * sig).mean()).item())
        if rms <= 1e-8 or not math.isfinite(rms):
            self.last_near_drop = 0.0
            self.last_far_delta = 0.0
            self.last_gap = 0.0
            self.bias_alert_active = False
            self.last_question = None
            return self.summary()
        sig = sig / rms

        t_idx = torch.arange(n_steps, dtype=torch.int64, device=sig.device)
        best_drop = 0.0
        best_prime = NEAR_PRIMES[0]
        for p in NEAR_PRIMES:
            rem = t_idx % p
            bins_list = [sig[rem == r].mean() for r in range(p)]
            bins = torch.stack(bins_list)
            e_pair_unmasked = float(((0.5 * (bins + bins)) ** 2).mean().item())
            e_pair_masked = float(((0.5 * (bins.unsqueeze(1) + bins.unsqueeze(0))) ** 2).mean().item())
            drop_p = max(0.0, e_pair_unmasked - e_pair_masked)
            if drop_p >= best_drop:
                best_drop = drop_p
                best_prime = p

        far_deltas: List[float] = []
        for p in FAR_PRIMES:
            n_full = (n_steps // p) * p
            if n_full < p:
                continue
            seg = sig[:n_full].reshape(-1, p)
            c_phase = (seg * seg).mean(dim=0)
            c_closed = torch.cat([c_phase, c_phase[:1]], dim=0)
            far_deltas.append(abs(float((c_closed[1:] - c_closed[:-1]).sum().item())))
        delta_e_far = (sum(far_deltas) / len(far_deltas)) if far_deltas else 0.0

        gap = abs(best_drop - delta_e_far)
        alert = bool(gap > thresh)

        self.last_near_drop = best_drop
        self.last_far_delta = delta_e_far
        self.last_gap = gap
        self.dominant_near_prime = best_prime
        self.bias_alert_active = alert

        q_obj: object | None = None
        if alert:
            from holofield.evidence_ledger import EpistemicQuestion

            q_obj = EpistemicQuestion(
                why_syndrome=float(gap),
                what_anchor="dual_prime_graph",
                where_slot=int(best_prime),
                ambiguity_kind="PRIME_SCALE_BIAS",
                p_abstain=min(1.0, float(gap)),
                step=int(step),
            )
            if ledger is not None and hasattr(ledger, "append_epistemic_question"):
                ledger.append_epistemic_question(  # type: ignore[attr-defined]
                    step=int(step),
                    question=q_obj,
                    source_tag="DUAL_PRIME_GRAPH_DETECTOR",
                )
        self.last_question = q_obj
        return {
            "delta_e_near": best_drop,
            "delta_e_far": delta_e_far,
            "prime_graph_gap": gap,
            "theta_prime": thresh,
            "dominant_near_prime": best_prime,
            "bias_detected": alert,
            "epistemic_question": q_obj,
        }

    def observe_score(
        self,
        score: float,
        *,
        step: int = 0,
        ledger: object | None = None,
        eval_every: int = 1,
    ) -> Dict[str, object]:
        s_val = float(score)
        if not math.isfinite(s_val):
            return self.summary()
        self._scores.append(s_val)
        n_buf = len(self._scores)
        if n_buf >= self.min_samples and (n_buf % max(1, int(eval_every)) == 0):
            return self.evaluate_signal(step=step, ledger=ledger)
        return self.summary()


__all__ = [
    "RNS_MODULI",
    "NEAR_PRIMES",
    "FAR_PRIMES",
    "RNS_WIDEN_HORIZON",
    "RNSPhaseClock",
    "widen_bucket_with_rns_residue",
    "unwiden_bucket_rns_key",
    "smem_swz256",
    "compute_vortex_dipole_and_aspect_drag",
    "masked_modular_variance_drop",
    "leave_one_digit_out_stencil_check",
    "DualPrimeGraphDetector",
    "ghrr_bind",
    "ghrr_unbind",
    "ghrr_similarity",
    "ghrr_bundle",
    "sln_weight",
    "haar_route_logits",
    "resonator_factorize",
    "mobius_strip_harmonics",
    "kalmar_accumulate_harmonics",
    "meissner_screen_factor",
    "l5_bac_bilinear_couple",
    "abrikosov_vortex_core",
    "toroidal_rns_wave_key",
    "CavityEnergyLedger",
    "cayley_rabi_2shell_step",
    "cayley_rabi_3shell_step",
    "nested_wheel_multichord_step",
    "biharmonic_enstrophy_damp",
    "DefaultModeCavity",
    "AdaptiveVernierPLL",
    "promote_cycle_nucleus",
    "hpp_tlm_90deg_step",
    "su2_orthant_codes",
    "su2_orthant_bitmask",
    "CliffordTorusOrthantTracker",
    "WaveBusStats",
    "HolographicWaveBus",
    "EventBoundaryStamp",
    "ExecutiveEventBoundaryDetector",
    "shifted_loxo_rel_32plane_kernel",
    "CausalEwaldFarFieldAccumulator",
    "huginn_detached_wave_loop",
    "GenesisBipolarLeadLagFilter",
    "walsh_hadamard_4hub_mix",
    "multiprime_softw_subadditivity_audit",
    "JetFiltrationShtukaTracker",
    "okham_d2_angular_momentum_lock",
    "okham_balance_from_arms",
    "euler_binomial_tail_weights",
    "euler_binomial_damped_sum",
    "CHARTRES_12_SHELL_NEXT",
    "CHARTRES_UNICURSAL_ORDER",
    "chartres_unicursal_next",
    "chartres_unicursal_orbit",
    "skew_pade_dissipation_quad",
    "ComovingNowSkewPadeBuffer",
    "LOG_PRIME_PRIMES",
    "PYTHAGOREAN_COMMA_NUM",
    "PYTHAGOREAN_COMMA_DEN",
    "PYTHAGOREAN_COMMA_GAP",
    "PYTHAGOREAN_COMMA_RATIO",
    "LogPrimeCarrierBank",
    "raychaudhuri_vorticity_diagnostic",
    "pack_maybe_spinor_sparse",
    "unpack_maybe_spinor_sparse",
    "zero_bias_sparse_linear",
    "naturality_prism_predict",
    "naturality_prism_split_defect",
    "hypergrid_2d_anchor_skeleton",
    "hypergrid_canon_chain2_recover",
    "verify_source_positive_dag_wavefront",
    "pascal_lax_gray_shear",
    "pascal_lax_gray_unshear",
    "augmentation_ideal_vacuum_guard",
    "transport_branch_to_base_b0",
    "real_branch_transport_merge",
    "simplex5_cubature84",
]


def pack_maybe_spinor_sparse(
    x: Tensor,
    *,
    threshold: float = 0.0,
) -> Tuple[Tensor, Tensor, Tuple[int, ...]]:
    """Zero-bias distributive [Maybe Spinor] compaction into (active_idx, active_vals, orig_shape).

    For 1D vectors, drops entries with |x_i| <= threshold; for ND tensors with trailing spinor
    block dim, drops blocks whose L2 norm is <= threshold. Empty packets stay strictly zero.
    """
    orig_shape = tuple(int(s) for s in x.shape)
    thr = max(0.0, float(threshold))
    if x.ndim == 1:
        mask = x.abs() > thr
        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        return idx, x[idx], orig_shape
    flat = x.reshape(-1, orig_shape[-1])
    norms = torch.linalg.norm(flat.to(dtype=torch.float32), dim=-1)
    mask = norms > thr
    idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
    return idx, flat[idx], orig_shape


def unpack_maybe_spinor_sparse(
    active_idx: Tensor,
    active_vals: Tensor,
    orig_shape: Tuple[int, ...],
    *,
    dtype: Optional[torch.dtype] = None,
) -> Tensor:
    """Reconstruct zero-padded dense tensor from a [Maybe Spinor] sparse packet."""
    out_dtype = active_vals.dtype if dtype is None else dtype
    if len(orig_shape) == 1:
        out = torch.zeros(orig_shape, dtype=out_dtype, device=active_vals.device)
        if active_idx.numel() > 0:
            out[active_idx] = active_vals.to(dtype=out_dtype)
        return out
    n_blocks = int(math.prod(orig_shape[:-1]))
    out = torch.zeros((n_blocks, orig_shape[-1]), dtype=out_dtype, device=active_vals.device)
    if active_idx.numel() > 0:
        out[active_idx] = active_vals.to(dtype=out_dtype)
    return out.reshape(orig_shape)


def zero_bias_sparse_linear(
    weight: Tensor,
    active_idx: Tensor,
    active_vals: Tensor,
) -> Tensor:
    """Zero-bias linear map evaluated strictly over active packet slots (exact dense parity)."""
    if active_idx.numel() == 0:
        return torch.zeros((weight.shape[0],), dtype=weight.dtype, device=weight.device)
    return torch.matmul(weight[:, active_idx], active_vals.to(dtype=weight.dtype, device=weight.device))


def naturality_prism_predict(
    g_cat: Tensor,
    alpha_bridge: Tensor,
    x_a: Tensor,
    *,
    f_vis: Optional[Tensor] = None,
) -> Dict[str, object]:
    """Naturality-prism (alpha_b o F_f = G_f o alpha_a) 1-shot category completion.

    Predicts target category representation G_f(alpha_a(x_a)) from 3 known prism edges;
    when f_vis is supplied, also computes the commuting observation alpha_b(F_f(x_a)) and defect.
    """
    gf = g_cat.to(dtype=torch.float64)
    ab = alpha_bridge.to(dtype=torch.float64)
    xa = x_a.to(dtype=torch.float64)
    cat_b_pred = torch.matmul(gf, torch.matmul(ab, xa))
    out: Dict[str, object] = {"cat_b_pred": cat_b_pred}
    if f_vis is not None:
        fv = f_vis.to(dtype=torch.float64)
        cat_b_obs = torch.matmul(ab, torch.matmul(fv, xa))
        defect = float(torch.linalg.norm(cat_b_pred - cat_b_obs).item())
        out["cat_b_obs"] = cat_b_obs
        out["naturality_defect"] = defect
        out["commutes"] = defect < 1e-10
    return out


def naturality_prism_split_defect(
    gfa_pred: Tensor,
    out1: Tensor,
    out2: Tensor,
    *,
    tol: float = 1e-9,
) -> Dict[str, object]:
    """Coarse-lumping surprise detector: positive squared naturality defect forces a split."""
    gp = gfa_pred.to(dtype=torch.float64)
    o1 = out1.to(dtype=torch.float64)
    o2 = out2.to(dtype=torch.float64)
    d1 = float(((o1 - gp) ** 2).sum().item())
    d2 = float(((o2 - gp) ** 2).sum().item())
    defect_sq = d1 + d2
    return {
        "defect_out1_sq": d1,
        "defect_out2_sq": d2,
        "split_defect_sq": defect_sq,
        "requires_split": defect_sq > float(tol),
    }


def hypergrid_2d_anchor_skeleton(
    t1: int,
    t2: int,
) -> Dict[str, object]:
    """Canonical 2D Hypergrid V_2-free spanning-tree anchor skeleton (sat* = t1 + t2 - 1)."""
    r = max(1, int(t1))
    c = max(1, int(t2))
    coords = [(x, 0) for x in range(r)] + [(r - 1, y) for y in range(1, c)]
    n_anchors = len(coords)
    full_cells = r * c
    return {
        "t1": r,
        "t2": c,
        "coords": coords,
        "n_anchors": n_anchors,
        "full_cells": full_cells,
        "compression_ratio": float(full_cells) / float(n_anchors),
    }


def hypergrid_canon_chain2_recover(
    row_col0: Tensor,
    last_row: Tensor,
    pivot: Optional[Tensor] = None,
    *,
    mode: Literal["additive", "su2"] = "additive",
) -> Tensor:
    """Uniform depth-2 canonical L-chain recovery on [t1] x [t2] (zero multi-hop drift).

    mode="additive": M(x, y) = M(x, 0) + M(t1-1, y) - M(t1-1, 0) (log-gain / scalar table).
    mode="su2":      G(x, y) = G(x, 0) * conj(G(t1-1, 0)) * G(t1-1, y) (flat SU(2) gauge table).
    """
    if mode == "additive":
        r0 = row_col0
        rl = last_row
        piv = rl[0] if pivot is None else pivot
        return r0.unsqueeze(1) + rl.unsqueeze(0) - piv
    if mode == "su2":
        r0 = row_col0.to(dtype=torch.float64)
        rl = last_row.to(dtype=torch.float64)
        piv = rl[0] if pivot is None else pivot.to(dtype=torch.float64)
        piv_norm_sq = (piv * piv).sum(dim=-1, keepdim=True).clamp_min(1e-12)
        piv_inv = quat_conj(piv) / piv_norm_sq
        # g_rec[x, y] = r0[x] * piv_inv * rl[y]
        left = quat_mul(r0, piv_inv.unsqueeze(0).expand_as(r0))  # [t1, 4]
        t1 = int(r0.shape[0])
        t2 = int(rl.shape[0])
        return quat_mul(
            left.unsqueeze(1).expand(t1, t2, 4),
            rl.unsqueeze(0).expand(t1, t2, 4),
        ).to(dtype=row_col0.dtype)
    raise ValueError(f"Unsupported hypergrid recovery mode: {mode!r}")


def verify_source_positive_dag_wavefront(
    depths: Sequence[int],
    vals: Sequence[float],
) -> Dict[str, object]:
    """Check strict depth-descent DAG anchoring & associative wave-front schedule invariance."""
    d_list = [int(d) for d in depths]
    strictly_ascending = all(d_list[i] < d_list[i + 1] for i in range(len(d_list) - 1))
    non_negative_source = (len(d_list) == 0) or (d_list[0] >= 0)
    span_ok = (len(d_list) < 2) or (d_list[-1] >= len(d_list) - 1)
    v = [float(x) for x in vals]
    if len(v) == 4:
        a, b, c, d = v
        s_par = (a + (b + c)) + d
        s_left = ((a + b) + c) + d
        s_swap = ((a + c) + b) + d
        sched_err = max(abs(s_par - s_left), abs(s_par - s_swap))
    else:
        s_par = sum(v)
        s_rev = sum(reversed(v))
        sched_err = abs(s_par - s_rev)
    return {
        "strictly_ascending_depths": strictly_ascending,
        "non_negative_source": non_negative_source,
        "depth_span_ok": span_ok,
        "anchored_acyclic": strictly_ascending and non_negative_source and span_ok,
        "wavefront_sum": s_par,
        "schedule_err": sched_err,
        "schedule_invariant": sched_err < 1e-12,
    }


LOG_PRIME_PRIMES: Tuple[int, ...] = (2, 3, 5, 7, 11, 13, 17, 19)
PYTHAGOREAN_COMMA_NUM: int = 531441   # 3^12
PYTHAGOREAN_COMMA_DEN: int = 524288   # 2^19
PYTHAGOREAN_COMMA_GAP: int = 7153     # 531441 - 524288 = 23 * 311
PYTHAGOREAN_COMMA_RATIO: float = float(PYTHAGOREAN_COMMA_NUM) / float(PYTHAGOREAN_COMMA_DEN)


class LogPrimeCarrierBank:
    """Continuous log-prime carrier bank omega_l = omega_0 * ln(p_l) with Pythagorean comma lock metric.

    By Baker (1966) / unique prime factorization (2^(a+1) != 3^b), log-prime frequencies are
    Q-linearly independent, preventing rational harmonic cross-lock while tracking the
    Pythagorean comma 3^12 / 2^19 = 531441 / 524288 (gap = 7153 = 23 * 311).
    """

    def __init__(
        self,
        primes: Sequence[int] = LOG_PRIME_PRIMES,
        omega0: float = 1.0,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        self.primes: Tuple[int, ...] = tuple(int(p) for p in primes)
        if not self.primes or len(set(self.primes)) != len(self.primes) or any(p < 2 for p in self.primes):
            raise ValueError(f"Expected distinct prime bases >= 2, got {self.primes}")
        self.omega0: float = float(omega0)
        self.dtype = dtype
        self.omegas: Tensor = torch.tensor(
            [self.omega0 * math.log(float(p)) for p in self.primes],
            dtype=dtype,
        )

    def phasors(self, t: Tensor | float) -> Tuple[Tensor, Tensor]:
        t_t = torch.as_tensor(t, dtype=self.dtype)
        ang = t_t.unsqueeze(-1) * self.omegas.to(device=t_t.device)
        return torch.cos(ang), torch.sin(ang)

    def pythagorean_comma_lock_metric(self, t: float = 1.0) -> Dict[str, object]:
        t_val = float(t)
        log_detune = self.omega0 * (12.0 * math.log(3.0) - 19.0 * math.log(2.0))
        phase_slip = log_detune * t_val
        lock_metric = abs(math.sin(0.5 * phase_slip))
        return {
            "comma_num": PYTHAGOREAN_COMMA_NUM,
            "comma_den": PYTHAGOREAN_COMMA_DEN,
            "comma_gap": PYTHAGOREAN_COMMA_GAP,
            "comma_ratio": PYTHAGOREAN_COMMA_RATIO,
            "comma_factors_ok": (23 * 311 == PYTHAGOREAN_COMMA_GAP) and (3**12 - 2**19 == PYTHAGOREAN_COMMA_GAP),
            "gersonides_pairs_ok": (2**1 - 3**0 == 1) and (3**1 - 2**1 == 1) and (2**2 - 3**1 == 1) and (3**2 - 2**3 == 1),
            "log_detune": log_detune,
            "phase_slip_rad": phase_slip,
            "lock_metric": lock_metric,
            "lock_avoided": (lock_metric > 0.0) if t_val > 0.0 else False,
        }


def raychaudhuri_vorticity_diagnostic(
    theta: Tensor | float = 0.0,
    sigma: Tensor | float = 0.0,
    omega: Tensor | float = 0.0,
    *,
    flow_jacobian: Optional[Tensor] = None,
) -> Dict[str, object]:
    """Raychaudhuri focusing rate -(theta^2) - 3*sigma^2 + 3*omega^2 (vorticity anti-collapse)."""
    if flow_jacobian is not None:
        j = flow_jacobian.to(dtype=torch.float64)
        d = int(j.shape[-1])
        sym = 0.5 * (j + j.transpose(-1, -2))
        skew = 0.5 * (j - j.transpose(-1, -2))
        th = torch.diagonal(sym, dim1=-2, dim2=-1).sum(dim=-1)
        eye_d = torch.eye(d, dtype=torch.float64, device=j.device)
        shear_mat = sym - (th.unsqueeze(-1).unsqueeze(-1) / max(float(d), 1.0)) * eye_d
        sg = torch.sqrt((0.5 * (shear_mat * shear_mat).sum(dim=(-2, -1))).clamp_min(0.0))
        om = torch.sqrt((0.5 * (skew * skew).sum(dim=(-2, -1))).clamp_min(0.0))
    else:
        th = torch.as_tensor(theta, dtype=torch.float64)
        sg = torch.as_tensor(sigma, dtype=torch.float64)
        om = torch.as_tensor(omega, dtype=torch.float64)
    curl_free_rate = -(th * th) - 3.0 * (sg * sg)
    rate = curl_free_rate + 3.0 * (om * om)
    return {
        "theta": float(th.mean().item()),
        "sigma": float(sg.mean().item()),
        "omega": float(om.mean().item()),
        "curl_free_rate": float(curl_free_rate.mean().item()),
        "rate": float(rate.mean().item()),
        "curl_free_collapsing": bool((curl_free_rate < 0.0).all().item()),
        "vorticity_anti_collapse": bool((rate > 0.0).all().item()),
    }


CHARTRES_12_SHELL_NEXT: Tuple[int, ...] = (5, 8, 1, 2, 3, 6, 7, 4, 9, 10, 11, 0)
CHARTRES_UNICURSAL_ORDER: Tuple[int, ...] = (0, 5, 6, 7, 4, 3, 2, 1, 8, 9, 10, 11)


def chartres_unicursal_next(shell_idx: int) -> int:
    """12-node Chartres unicursal shell permutation (0 = Witness + 11 concentric shells)."""
    return CHARTRES_12_SHELL_NEXT[int(shell_idx) % 12]


def chartres_unicursal_orbit(start_shell: int = 0, steps: int = 12) -> List[int]:
    """Return visited shell indices along the dead-end-free 12-shell Chartres cycle."""
    node = int(start_shell) % 12
    visited: List[int] = []
    for _ in range(max(0, int(steps))):
        visited.append(node)
        node = chartres_unicursal_next(node)
    return visited


def skew_pade_dissipation_quad(
    state: Tensor,
    couplings: Optional[Sequence[float] | Tensor] = None,
    gamma_drain: float = 0.25,
) -> Dict[str, float]:
    """Evaluate <c, (S - gamma E_00) c> == -gamma ||c_0||^2 <= 0 on skew-Pade delay state."""
    c_t = state.to(dtype=torch.float64)
    if c_t.dim() == 1:
        c_mat = c_t.unsqueeze(-1)
    else:
        c_mat = c_t
    n_taps = int(c_mat.shape[0])
    skew = torch.zeros((n_taps, n_taps), dtype=torch.float64, device=c_mat.device)
    if couplings is None:
        s_vals = [1.0] * max(0, n_taps - 1)
    elif isinstance(couplings, Tensor):
        s_vals = couplings.detach().reshape(-1).to(dtype=torch.float64).tolist()
    else:
        s_vals = [float(v) for v in couplings]
    for i in range(min(n_taps - 1, len(s_vals))):
        skew[i, i + 1] = float(s_vals[i])
        skew[i + 1, i] = -float(s_vals[i])
    drain = torch.zeros((n_taps, n_taps), dtype=torch.float64, device=c_mat.device)
    g_val = float(gamma_drain)
    if n_taps > 0:
        drain[0, 0] = g_val
    gen_mat = skew - drain
    quad_val = float((c_mat * (gen_mat @ c_mat)).sum().item())
    c0_sq = float((c_mat[0] * c_mat[0]).sum().item()) if n_taps > 0 else 0.0
    expected = -(g_val * c0_sq)
    return {
        "quad_value": quad_val,
        "expected": expected,
        "identity_err": abs(quad_val - expected),
        "passive": quad_val <= 1e-12,
    }


class ComovingNowSkewPadeBuffer:
    """Passive co-moving NOW (s=0) skew-symmetric Pade [1/1] Cayley delay buffer.

    Generator: G = S - gamma * E_00 (skew-symmetric shift coupling S plus horizon drain
    at tap 0). Stepped with exact Cayley midpoint propagator (I - 0.5*dt*G)^{-1} (I + 0.5*dt*G),
    guaranteeing non-increasing passive energy (||c_t||^2 <= ||c_0||^2) for arbitrary rollouts.
    """

    def __init__(
        self,
        n_taps: int = 16,
        n_channels: int = 4,
        gamma_drain: float = 0.25,
        dt: float = 0.1,
        couplings: Optional[Sequence[float]] = None,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str = "cpu",
    ) -> None:
        self.n_taps = max(2, int(n_taps))
        self.n_channels = max(1, int(n_channels))
        self.gamma_drain = max(0.0, float(gamma_drain))
        self.dt = max(1e-6, float(dt))
        self.dtype = dtype
        self.device = torch.device(device)

        if couplings is None:
            self.couplings: List[float] = [1.0] * (self.n_taps - 1)
        else:
            vals = [float(v) for v in couplings]
            if len(vals) < self.n_taps - 1:
                vals = vals + [1.0] * (self.n_taps - 1 - len(vals))
            self.couplings = vals[: self.n_taps - 1]

        skew = torch.zeros((self.n_taps, self.n_taps), dtype=torch.float64, device=self.device)
        for i in range(self.n_taps - 1):
            skew[i, i + 1] = self.couplings[i]
            skew[i + 1, i] = -self.couplings[i]
        drain = torch.zeros((self.n_taps, self.n_taps), dtype=torch.float64, device=self.device)
        drain[0, 0] = self.gamma_drain
        self.gen_mat = skew - drain
        eye_n = torch.eye(self.n_taps, dtype=torch.float64, device=self.device)
        step_f64 = torch.linalg.solve(
            eye_n - 0.5 * self.dt * self.gen_mat,
            eye_n + 0.5 * self.dt * self.gen_mat,
        )
        self.step_mat = step_f64.to(dtype=dtype)
        self.state = torch.zeros((self.n_taps, self.n_channels), dtype=dtype, device=self.device)

    @property
    def nbytes(self) -> int:
        return int(self.state.numel() * self.state.element_size())

    def reset(self, init_tap0: Optional[Tensor] = None) -> None:
        self.state.zero_()
        if init_tap0 is not None:
            t0 = init_tap0.detach().to(device=self.device, dtype=self.dtype).reshape(-1)
            n = min(self.n_channels, int(t0.numel()))
            self.state[0, :n] = t0[:n]

    def energy(self) -> float:
        return float((self.state * self.state).sum().item())

    def quadratic_dissipation(self, state: Optional[Tensor] = None) -> Dict[str, float]:
        s_t = self.state if state is None else state
        return skew_pade_dissipation_quad(s_t, couplings=self.couplings, gamma_drain=self.gamma_drain)

    def step(self, drive_now: Optional[Tensor] = None, *, steps: int = 1) -> Tensor:
        """Advance passive Cayley midpoint step(s), optionally injecting tap-0 NOW drive."""
        n_steps = max(1, int(steps))
        for _ in range(n_steps):
            if drive_now is not None:
                d_v = drive_now.detach().to(device=self.device, dtype=self.dtype).reshape(-1)
                n_c = min(self.n_channels, int(d_v.numel()))
                self.state[0, :n_c] = self.state[0, :n_c] + self.dt * d_v[:n_c]
            self.state = self.step_mat @ self.state
        return self.state


def shifted_loxo_rel_32plane_kernel(
    k_hat: Tensor,
    lam_r: Tensor,
    dt_lag: float,
    eps_rel2: float = 1e-4,
) -> Tensor:
    """Overflow-free shifted 32-plane Gilbert-damped eps-Loxo-Rel survival kernel."""
    m_pl = int(lam_r.numel())
    k_pl2 = (k_hat.reshape(*k_hat.shape[:-1], m_pl, 2) ** 2).sum(dim=-1)
    p_j = (k_pl2 + float(eps_rel2) / float(m_pl)) / (1.0 + float(eps_rel2))
    dlam = lam_r - lam_r.min()
    return (p_j * torch.exp(-dlam * float(dt_lag))).sum(dim=-1)


class CausalEwaldFarFieldAccumulator:
    """Compact 609-float/head (m_h=16) causal Ewald far-field accumulator with AM-GM positivity."""

    def __init__(
        self,
        m_h: int = 16,
        delta: float = 0.05,
        eta: float = 0.12,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        self.m_h = int(m_h)
        self.delta = float(delta)
        self.eta = float(eta)
        self.c_perp = 1.0 / (2.0 * math.sqrt(2.0))
        self.dtype = dtype
        self.state_floats: int = 2 * self.m_h * self.m_h + 6 * self.m_h + 1
        self._buf = torch.zeros((self.state_floats,), dtype=dtype)

    @property
    def state_bytes(self) -> int:
        return int(self._buf.numel() * self._buf.element_size())

    def far_pair_weight(self, q_unit: Tensor, k_unit: Tensor, lag: float) -> Tensor:
        """Exact non-negative AM-GM causal Ewald far-field kernel weight w_far >= 0."""
        q_p, q_m = 0.5 * (1.0 + q_unit[..., 0]), 0.5 * (1.0 - q_unit[..., 0])
        k_p, k_m = 0.5 * (1.0 + k_unit[..., 0]), 0.5 * (1.0 - k_unit[..., 0])
        d_lag = float(lag)
        e_p = math.exp(-self.delta * d_lag)
        e_m = math.exp(-(self.delta + 2.0 * self.eta) * d_lag)
        e_g = math.exp(-(self.delta + self.eta) * d_lag)
        return (
            q_p * k_p * e_p
            + q_m * k_m * e_m
            + self.c_perp * (q_unit[..., 1:] * k_unit[..., 1:]).sum(dim=-1) * e_g
        )


def huginn_detached_wave_loop(
    state: Tensor,
    step_fn,
    *,
    pre_steps: int = 4,
    grad_steps: int = 2,
) -> Tensor:
    """Huginn-style detached fixed-point burn-in followed by fixed-depth differentiable unroll."""
    h = state
    with torch.no_grad():
        for _ in range(max(0, int(pre_steps))):
            h = step_fn(h)
    h = h.detach().requires_grad_(bool(state.requires_grad))
    for _ in range(max(1, int(grad_steps))):
        h = step_fn(h)
    return h


class GenesisBipolarLeadLagFilter:
    """Zero-SFU bilinear Tustin constant-phase Genesis lead-lag pivot filter.

    Transfer: T_eta(s) = (w0 + eta * s) / (eta * w0 + s).
    - eta < 1: H_R smoothing (gamma > 0)
    - eta = 1: identity (gamma = 0)
    - eta > 1: H_L dispersion-free predictive edge sharpening (gamma < 0)
    Unit pivot gain |T_eta(i*w0)| == 1 and exact reciprocity T_eta(s)*T_{1/eta}(s) == 1.
    """

    def __init__(
        self,
        n_channels: int = 16,
        eta: float = 0.5,
        omega0: float = 1.0,
        dt: float = 0.1,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.n_channels = int(n_channels)
        self.eta = max(1e-4, float(eta))
        self.omega0 = max(1e-4, float(omega0))
        self.dt = max(1e-5, float(dt))
        self.dtype = dtype
        self.x_prev = torch.zeros((self.n_channels,), dtype=dtype)
        self.y_prev = torch.zeros((self.n_channels,), dtype=dtype)
        self._update_coeffs()

    def _update_coeffs(self) -> None:
        # Bilinear transform s = (2/dt) * (1 - z^-1)/(1 + z^-1)
        k = 2.0 / self.dt
        den = self.eta * self.omega0 + k
        self.b0 = (self.omega0 + self.eta * k) / den
        self.b1 = (self.omega0 - self.eta * k) / den
        self.a1 = (self.eta * self.omega0 - k) / den

    @property
    def nbytes(self) -> int:
        return int((self.x_prev.numel() + self.y_prev.numel()) * self.x_prev.element_size())

    def reset(self) -> None:
        self.x_prev.zero_()
        self.y_prev.zero_()

    def step(self, x: Tensor) -> Tensor:
        xv = x.detach().to(dtype=self.dtype).reshape(-1)
        if xv.numel() != self.n_channels:
            buf = torch.zeros((self.n_channels,), dtype=self.dtype)
            n = min(self.n_channels, xv.numel())
            buf[:n] = xv[:n]
            xv = buf
        y = self.b0 * xv + self.b1 * self.x_prev - self.a1 * self.y_prev
        self.x_prev = xv
        self.y_prev = y
        return y

    @staticmethod
    def eval_transfer(freqs: Tensor, eta: float = 0.5, omega0: float = 1.0) -> Tensor:
        s = 1j * freqs.to(dtype=torch.float64)
        e = float(eta)
        w0 = float(omega0)
        return (w0 + e * s) / (e * w0 + s)


def walsh_hadamard_4hub_mix(x4: Tensor) -> Tensor:
    """Zero-multiply 4-corner Walsh-Hadamard center-hub mixer (H_4^2 = 4 I_4)."""
    a, b, c, d = x4[..., 0], x4[..., 1], x4[..., 2], x4[..., 3]
    return torch.stack(
        (a + b + c + d, a - b + c - d, a + b - c - d, a - b - c + d),
        dim=-1,
    )


def multiprime_softw_subadditivity_audit(primes: Sequence[int] = RNS_MODULI) -> bool:
    """Verify pairwise direct-sum subadditivity r1 + r2 < r1 * r2 across all active RNS primes."""
    ps = [int(p) for p in primes]
    return all((p1 + p2) < (p1 * p2) for p1 in ps for p2 in ps)


class JetFiltrationShtukaTracker:
    """Tracks 2D inclusion-exclusion jet-filtration barcodes & Wake/NREM leg charge balance."""

    def __init__(self, max_depth: int = 3) -> None:
        self.max_depth = int(max_depth)
        self.birth_legs: int = 0
        self.consolidation_legs: int = 0
        self.last_off_diag: int = 0

    @property
    def net_leg_charge(self) -> int:
        return int(self.birth_legs - self.consolidation_legs)

    @property
    def nbytes(self) -> int:
        return 32

    def record_birth_leg(self, count: int = 1) -> None:
        self.birth_legs += int(count)

    def record_consolidation_leg(self, count: int = 1) -> None:
        self.consolidation_legs += int(count)

    def balance_consolidation_legs(self) -> int:
        pending = self.birth_legs - self.consolidation_legs
        if pending > 0:
            self.consolidation_legs += pending
        return pending

    @staticmethod
    def compute_barcode(d_table: Tensor) -> Dict[str, object]:
        """Compute m_{ij} = d_{ij} - d_{i+1,j} - d_{i,j+1} + d_{i+1,j+1} & verify rank conservation."""
        k = int(d_table.shape[0]) - 1
        m = d_table[:k, :k] - d_table[1 : k + 1, :k] - d_table[:k, 1 : k + 1] + d_table[1 : k + 1, 1 : k + 1]
        off = m - torch.diag(torch.diag(m))
        return {
            "barcode": m,
            "total_rank": int(m.sum().item()),
            "d00": int(d_table[0, 0].item()),
            "conserved": int(m.sum().item()) == int(d_table[0, 0].item()),
            "off_diag_l1": int(off.abs().sum().item()),
        }

    def check_dilation_invariance(self, dims: Sequence[int]) -> Dict[str, object]:
        """Pure tempo/scale dilation (P == Q) produces zero off-diagonal barcode entries."""
        ns = list(int(x) for x in dims) + [0]
        k1 = len(ns)
        d_mat = torch.tensor([[ns[max(i, j)] for j in range(k1)] for i in range(k1)], dtype=torch.int64)
        res = self.compute_barcode(d_mat)
        self.last_off_diag = int(res["off_diag_l1"])  # type: ignore[arg-type]
        return res


def okham_d2_angular_momentum_lock(sigma: float = 0.5) -> Dict[str, float]:
    """Unconditional OKHAM d=2 reflected angular-momentum scale-lock identity.

    For dyadic arms x_2 = 2^{-sigma}, y_2 = 2^{sigma - 1} (2*x_2*y_2 == 1):
    e_2 = x_2^2 + y_2^2, delta_2 = -ln(2)*(x_2^2 - y_2^2), and
    delta_2^2 == ln(2)^2 * (e_2^2 - 1), vanishing iff sigma == 0.5 (x_2 == y_2).
    """
    sig = float(sigma)
    ln2 = math.log(2.0)
    x2 = 2.0 ** (-sig)
    y2 = 2.0 ** (sig - 1.0)
    e2 = x2 * x2 + y2 * y2
    delta2 = -ln2 * (x2 * x2 - y2 * y2)
    identity_err = abs(delta2 * delta2 - (ln2 * ln2) * (e2 * e2 - 1.0))
    return {
        "sigma": sig,
        "x2": x2,
        "y2": y2,
        "e2": e2,
        "delta2": delta2,
        "identity_err": identity_err,
        "balanced": identity_err < 1e-12 and abs(delta2) < 1e-12,
    }


def okham_balance_from_arms(x_fwd: Tensor | float, y_bwd: Tensor | float, eps: float = 1e-12) -> Dict[str, float]:
    """Evaluate normalized OKHAM d=2 angular-momentum mismatch across empirical forward/backward arms."""
    xf = float(x_fwd.detach().norm().item()) if isinstance(x_fwd, Tensor) else max(0.0, float(x_fwd))
    yb = float(y_bwd.detach().norm().item()) if isinstance(y_bwd, Tensor) else max(0.0, float(y_bwd))
    ln2 = math.log(2.0)
    prod = 2.0 * xf * yb
    if prod > float(eps):
        scale = 1.0 / math.sqrt(prod)
        xn = xf * scale
        yn = yb * scale
        e2 = xn * xn + yn * yn
        delta2 = -ln2 * (xn * xn - yn * yn)
        identity_err = abs(delta2 * delta2 - (ln2 * ln2) * (e2 * e2 - 1.0))
    else:
        e2 = 0.0
        delta2 = -ln2 * (xf * xf - yb * yb)
        identity_err = 0.0
    return {
        "x_fwd": xf,
        "y_bwd": yb,
        "e2": e2,
        "delta2": delta2,
        "identity_err": identity_err,
    }


def euler_binomial_tail_weights(
    k_taps: int = 32,
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> Tensor:
    """Order-K Euler-binomial tail damping weights w_r = (sum_{ell=r+1..K} C(K, ell)) / 2^K."""
    k = max(1, int(k_taps))
    denom = float(2 ** k)
    vals = [sum(math.comb(k, ell) for ell in range(r + 1, k + 1)) / denom for r in range(k)]
    return torch.tensor(vals, dtype=dtype, device=device)


def euler_binomial_damped_sum(terms: Tensor, k_taps: int = 32) -> Tensor:
    """Sum alternating series along last dim with K-tap Euler-binomial tail smoothing."""
    n = int(terms.shape[-1])
    k = min(max(1, int(k_taps)), n)
    w_dtype = torch.float64 if terms.dtype in (torch.float64, torch.complex128) else torch.float32
    w_tail = euler_binomial_tail_weights(k, dtype=w_dtype, device=terms.device)
    if terms.is_complex():
        w_tail = w_tail.to(dtype=terms.dtype)
    if n <= k:
        return (terms * w_tail).sum(dim=-1)
    prefix = terms[..., :-k].sum(dim=-1)
    tail = (terms[..., -k:] * w_tail).sum(dim=-1)
    return prefix + tail


def augmentation_ideal_vacuum_guard(
    w: Tensor,
    *,
    dim: int = -1,
    lift_op: Optional[Tensor] = None,
) -> Tensor:
    """A-Positive augmentation-ideal vacuum guard P = I - e (0.0 rest drift).

    Projects out the bare DC vacuum component before horizontal/predictive inverse lifts;
    when lift_op is supplied, applies lift_op to the vacuum-projected tensor.
    """
    w_aug = w - w.mean(dim=dim, keepdim=True)
    if lift_op is None:
        return w_aug
    return torch.matmul(w_aug, lift_op.to(dtype=w_aug.dtype, device=w_aug.device).transpose(-1, -2))


def transport_branch_to_base_b0(
    b: Tensor,
    a: Tensor,
    x: Tensor,
    *,
    s0: Tensor | float = 1.0,
) -> Tensor:
    """Transport a 2nd-order branch state back to base 0: B_0 = B + X A + 0.5 X^2 S_0."""
    return b + x * a + 0.5 * (x * x) * s0


def real_branch_transport_merge(
    b_left: Tensor,
    a_left: Tensor,
    x_left: Tensor,
    b_right: Tensor,
    a_right: Tensor,
    x_right: Tensor,
    *,
    s0: Tensor | float = 1.0,
) -> Dict[str, Tensor]:
    """Real-Branch transport-before-averaging bilateral callosal merge.

    Transports both branches via B_0 = B + X A + 0.5 X^2 S_0 before averaging so
    quadratic drift cancels identically instead of leaking +A_i^2 bias.
    """
    b0_left = transport_branch_to_base_b0(b_left, a_left, x_left, s0=s0)
    b0_right = transport_branch_to_base_b0(b_right, a_right, x_right, s0=s0)
    b0_merged = 0.5 * (b0_left + b0_right)
    b_naive = 0.5 * (b_left + b_right)
    return {
        "b0_merged": b0_merged,
        "b0_left": b0_left,
        "b0_right": b0_right,
        "b_naive": b_naive,
        "quadratic_drift_canceled": b_naive - b0_merged,
    }


_SIMPLEX5_CUB84_CACHE: Dict[Tuple[str, torch.dtype, str, Optional[int]], Tuple[Tensor, Tensor]] = {}


def _simplex5_cubature84_nodes(
    *,
    coords: Literal["barycentric", "odd_lattice"] = "barycentric",
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> Tuple[Tensor, Tensor]:
    """Generate/cache the 84 nodes (1+6+21+56 <= 3*32 CUDA warps) and exact degree-7 Delta_5 weights."""
    dev = torch.device(device)
    key = (coords, dtype, dev.type, dev.index)
    hit = _SIMPLEX5_CUB84_CACHE.get(key)
    if hit is not None:
        return hit
    c_coeffs = (-220.0, 66.0, -12.0, 1.0)
    denom_exact = float(64 * math.factorial(12))
    nodes: List[List[float]] = []
    weights: List[float] = []

    def _gen(rem: int, depth: int, cur: List[int], d_ord: int) -> None:
        if depth == 5:
            ks = cur + [rem]
            if coords == "barycentric":
                s_den = float(2 * d_ord + 6)
                nodes.append([(2 * k + 1) / s_den for k in ks])
                weights.append(c_coeffs[d_ord] * (s_den ** 7) / denom_exact)
            elif coords == "odd_lattice":
                nodes.append([float(2 * k + 1) for k in ks])
                weights.append(c_coeffs[d_ord] / denom_exact)
            else:
                raise ValueError(f"Unsupported coords mode: {coords!r}")
            return
        for k in range(rem + 1):
            _gen(rem - k, depth + 1, cur + [k], d_ord)

    for d_ord in range(4):
        _gen(d_ord, 0, [], d_ord)
    pair = (
        torch.tensor(nodes, dtype=dtype, device=dev),
        torch.tensor(weights, dtype=dtype, device=dev),
    )
    _SIMPLEX5_CUB84_CACHE[key] = pair
    return pair


def simplex5_cubature84(
    fn: Callable[[Tensor], Tensor],
    *,
    coords: Literal["barycentric", "odd_lattice"] = "barycentric",
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> Tensor:
    """84-node 3-warp exact degree-7 6-modality Delta_5 simplex cubature.

    Uses compositions of orders d=0..3 (1+6+21+56 = 84 nodes) with base coefficients
    (-220, +66, -12, +1) / (64 * 12!). Default coords="barycentric" returns the exact
    simplex integral int_{Delta_5} fn(p) dp (degree <= 7); coords="odd_lattice" evaluates
    on unnormalized odd-integer lattice nodes (2*k_i + 1) for homogeneous degree-7 polynomials.
    """
    pts, w = _simplex5_cubature84_nodes(coords=coords, dtype=dtype, device=device)
    try:
        vals = fn(pts)
        if not isinstance(vals, Tensor) or vals.ndim == 0 or int(vals.shape[0]) != 84:
            vals = torch.stack([torch.as_tensor(fn(pt), dtype=dtype, device=device) for pt in pts], dim=0)
    except Exception:
        vals = torch.stack([torch.as_tensor(fn(pt), dtype=dtype, device=device) for pt in pts], dim=0)
    vals_t = vals.to(dtype=dtype, device=device)
    w_view = w.reshape(84, *([1] * (vals_t.ndim - 1)))
    return (w_view * vals_t).sum(dim=0)
