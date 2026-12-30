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
"""HomeostaticSleepController + 96 B AstrocytePurinergicState (Wake / NREM-SHY / Resonator-REM)."""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor

from holofield.holon import Holon
from holofield.neuromodulation import BeliefSuccessorFeatures
from holofield.verify import (
    AnchorEvidenceGate,
    OracleMutationTester,
    SurpriseGate,
    write_secure_json,
)
from holofield.wave_bus import (
    CHARTRES_12_SHELL_NEXT,
    CHARTRES_UNICURSAL_ORDER,
    chartres_unicursal_next,
    chartres_unicursal_orbit,
    ghrr_bind,
    ghrr_similarity,
    resonator_factorize,
)


class AstrocytePurinergicState:
    """Exact 96-byte glial state: [z_astro, A] FP32 x 12 ganglia (Halassa 2009; Kozachkov 2023/2025).

    - Slow astrocytic Ca2+ denominator z_astro attenuates sustained broadcast capture.
    - Saturating adenosine A(t) in [0, 1] applies active late-Wake A1R presynaptic damping:
        J_eff = J / (1 + kappa_a1 * A),  gamma_eff = gamma * (1 + kappa_gamma * A)
      and clears exponentially proportional to verified NREM SHY compaction ratio.
    """

    def __init__(
        self,
        n_ganglia: int = 12,
        tau_wake: float = 12.0,
        tau_clear: float = 2.5,
        eta_astro: float = 0.08,
        eta_shy: float = 1.6,
        kappa_a1: float = 1.25,
        kappa_gamma: float = 0.80,
    ) -> None:
        self.n_ganglia = n_ganglia
        self.tau_wake = tau_wake
        self.tau_clear = tau_clear
        self.eta_astro = eta_astro
        self.eta_shy = eta_shy
        self.kappa_a1 = kappa_a1
        self.kappa_gamma = kappa_gamma
        # Single packed FP32 buffer: 2 * 12 * 4 = 96 bytes exact (MUST stay 96 B!)
        self.buf = np.zeros((n_ganglia, 2), dtype=np.float32)
        self.buf[:, 0] = 1.0  # z_astro initial = 1.0
        self.buf[:, 1] = 0.05  # A(0) baseline adenosine = 0.05
        # Slow astrocytic metaplasticity stability shield m_astro (+56 B @ 14 ganglia, NE-unlocked)
        self.m_astro = np.zeros((n_ganglia,), dtype=np.float32)
        # Holofield v4.0 scalar glial impedance attributes (0 extra bytes in buf / m_astro!)
        self.d_left: float = 5.0 / 64.0
        self.d_right: float = 0.0
        self.alpha_ecs: float = 1.0
        self.so_phase: float = 0.0

    @staticmethod
    def xs_fork_cost(d_fork: float) -> float:
        """Thermodynamic fork-collapse cost XS(d) = -0.5 * ln(1 - 4 * d^2)."""
        d2 = min(0.2499, max(0.0, float(d_fork)) ** 2)
        return -0.5 * math.log(max(1e-6, 1.0 - 4.0 * d2))

    def ephaptic_gain(self, mode: str = "WAKE", ne_level: float = 0.5) -> float:
        """Glial extracellular impedance gain g_eph = 1 / alpha_ECS (Wake > NREM > REM)."""
        ne = max(0.0, min(1.0, float(ne_level)))
        m_u = str(mode).upper()
        if m_u == "WAKE":
            alpha_ecs = 0.72 + 0.10 * (1.0 - ne)
        elif m_u == "NREM":
            alpha_ecs = 1.18 + 0.12 * (1.0 - ne)
        else:  # REM
            alpha_ecs = 1.55 + 0.15 * (1.0 - ne)
        self.alpha_ecs = alpha_ecs
        return 1.0 / alpha_ecs

    @staticmethod
    def nrem_so_phase_gate(so_phase_rad: float) -> float:
        """NREM slow-oscillation post-peak up-state phase gate (>4x post-peak vs trough)."""
        # Peak at pi/2; post-peak up-state centered near 0.65 * pi, trough near 1.5 * pi
        dist_post = math.cos(float(so_phase_rad) - 0.65 * math.pi)
        return 0.35 + 1.85 * max(0.0, 0.5 * (dist_post + 1.0)) ** 2

    @property
    def nbytes(self) -> int:
        return int(self.buf.nbytes)

    @property
    def metaplasticity_nbytes(self) -> int:
        return int(self.m_astro.nbytes)

    def update_metaplasticity(
        self,
        ganglion_idx: int,
        activity: float,
        da_pos: float,
        ne_level: float = 0.0,
        eta_up: float = 0.08,
        eta_decay: float = 0.002,
        ne_unlock: float = 0.75,
    ) -> float:
        """Update slow per-ganglion stability shield m_astro in [0, 1] (unlocked by NE)."""
        idx = int(max(0, min(self.n_ganglia - 1, ganglion_idx)))
        m = float(self.m_astro[idx])
        gain = eta_up * max(0.0, float(activity)) * max(0.0, float(da_pos))
        m_next = m + gain - eta_decay * m
        ne = max(0.0, min(1.0, float(ne_level)))
        if ne > 0.0:
            m_next *= max(0.0, 1.0 - ne_unlock * ne)
        m_next = max(0.0, min(1.0, m_next))
        self.m_astro[idx] = np.float32(m_next)
        return m_next

    def unlock_on_ne(self, ne_level: float, ne_unlock: float = 0.75) -> None:
        """Globally unlock astrocytic stability shields on unexpected-uncertainty NE spike."""
        ne = max(0.0, min(1.0, float(ne_level)))
        if ne <= 0.0:
            return
        self.m_astro *= np.float32(max(0.0, 1.0 - ne_unlock * ne))

    def effective_lr_scale(self, ganglion_idx: int, ne_level: float = 0.0) -> float:
        """Return effective learning-rate multiplier in [0.05, 1.0] (high m_astro shields until NE rises)."""
        idx = int(max(0, min(self.n_ganglia - 1, ganglion_idx)))
        m = float(self.m_astro[idx])
        ne = max(0.0, min(1.0, float(ne_level)))
        return max(0.05, min(1.0, (1.0 - 0.85 * m) + 0.85 * m * ne))

    @property
    def z_astro(self) -> np.ndarray:
        return self.buf[:, 0]

    @property
    def adenosine(self) -> np.ndarray:
        return self.buf[:, 1]

    @property
    def mean_adenosine(self) -> float:
        return float(self.buf[:, 1].mean())

    def update_astro_gain(self, saliences: np.ndarray, beta_h: float = 2.0) -> np.ndarray:
        """Update slow temporal-softmax denominator and return normalized TRN gains."""
        exp_s = np.exp(np.clip(beta_h * saliences, -12.0, 12.0)).astype(np.float32)
        total_exp = float(exp_s.sum())
        self.buf[:, 0] = (1.0 - self.eta_astro) * self.buf[:, 0] + self.eta_astro * total_exp
        return exp_s / (self.buf[:, 0] + 1e-6)

    def accumulate_wake(
        self,
        bus_energy: float,
        cf_err_sq: float,
        r_sync: float,
        dt: float = 1.0,
        alpha_met: float = 0.35,
        alpha_surp: float = 0.45,
        alpha_desync: float = 0.30,
        d_fork: float = 0.0,
    ) -> float:
        """Saturating adenosine accumulation across all ganglia during Wake (incl. XS(d_L) fork cost)."""
        fork_cost = self.xs_fork_cost(d_fork) if d_fork > 0.0 else 0.0
        load = (
            alpha_met * bus_energy
            + alpha_surp * cf_err_sq
            + alpha_desync * (1.0 - r_sync)
            + 2.5 * fork_cost
        )
        a = self.buf[:, 1]
        da = (dt / self.tau_wake) * (1.0 - a) * max(0.0, load)
        self.buf[:, 1] = np.clip(a + da, 0.0, 1.0)
        return self.mean_adenosine

    def a1r_modulation(self, ganglion_idx: int = 0) -> Tuple[float, float]:
        """Return (j_mult, gamma_mult) under late-Wake A1R presynaptic inhibition."""
        a = float(self.buf[ganglion_idx, 1])
        return (1.0 / (1.0 + self.kappa_a1 * a)), (1.0 + self.kappa_gamma * a)

    def clear_nrem(self, dt_nrem: float = 2.0, rho_compacted: float = 0.0) -> float:
        """SHY-coupled exponential adenosine clearance during NREM/REM sleep."""
        factor = math.exp(-dt_nrem / self.tau_clear - self.eta_shy * max(0.0, rho_compacted))
        self.buf[:, 1] = np.clip(self.buf[:, 1] * factor, 0.02, 1.0)
        return self.mean_adenosine


@dataclass
class BufferedEpisode:
    tap_name: str
    raw_key: Tensor
    value: Tensor
    residual: float
    source: str = "ENVIRONMENT_ORACLE"
    gloss: str = ""


@dataclass
class EpisodicTransition:
    """Compact wake transition entry for bidirectional EVB SWR & 1-hop counterfactual REM."""

    step: int
    tap_name: str
    phi_s: Tensor
    action: int
    r_imm: float
    phi_next: Tensor
    da_rpe: float
    source_tag: str = "SELF_PERCEPT"
    raw_key: Tensor | None = None
    value: Tensor | None = None
    gloss: str = ""


def tag_selective_shy_downscale(
    weight: Tensor,
    protected_mask: Tensor | None = None,
    m_astro_val: float = 0.0,
    gamma_down: float = 0.04,
) -> Tuple[Tensor, float]:
    """Tag-selective SHY downscaling leaving tagged/protected entries bit-exact (<= 1e-12 drift)."""
    w = weight.detach().clone()
    m = max(0.0, min(1.0, float(m_astro_val)))
    scale = 1.0 - max(0.0, min(0.5, float(gamma_down))) * (1.0 - m)
    if protected_mask is None:
        return w * scale, 0.0
    pm = protected_mask.to(dtype=torch.bool, device=w.device)
    out = torch.where(pm, w, w * scale)
    drift = float((out[pm] - w[pm]).abs().max().item()) if bool(pm.any().item()) else 0.0
    return out, drift


@dataclass
class SleepReceipt:
    cycle_id: int
    mode: str
    accepted: bool
    reason: str
    compaction_ratio: float
    spawns: int
    adenosine_before: float
    adenosine_after: float
    sha256: str = ""
    extra: Dict[str, object] = field(default_factory=dict)


class PythagoreanDriftTracker:
    """Multi-cycle Pythagorean drift coherence guard against slow aligned poisoning.

    Tracks a bounded window of detached FP32 CPU weight deltas ΔW_1..ΔW_T across
    NREM/REM sleep consolidations and computes:
        κ_T = ||Σ ΔW_t||_F / sqrt(Σ ||ΔW_t||_F^2 + ε)
    Orthogonal updates yield κ_T ≈ 1.0 (allowed), while persistent collinear
    poisoning drives κ_T ≈ sqrt(T) > max_kappa (rejected with 0.0-drift rollback).
    """

    def __init__(
        self,
        max_window: int = 24,
        max_kappa: float = 2.2,
        min_samples: int = 4,
        eps: float = 1e-9,
    ) -> None:
        self.max_window = int(max(2, max_window))
        self.max_kappa = float(max_kappa)
        self.min_samples = int(max(2, min_samples))
        self.eps = float(eps)
        self._deltas: Deque[Tensor] = deque(maxlen=self.max_window)
        self.last_kappa: float = 0.0
        self.accepted_count: int = 0
        self.rejected_count: int = 0

    def preview_kappa(self, candidate_delta: Tensor) -> Tuple[bool, float]:
        """Return (allowed, kappa_t) without mutating internal window history."""
        d = candidate_delta.detach().reshape(-1).to(dtype=torch.float32, device="cpu")
        if float(d.norm().item()) <= self.eps:
            return True, self.last_kappa
        matching = [x for x in self._deltas if x.numel() == d.numel()]
        items = matching[-(self.max_window - 1) :] + [d]
        sum_norm = float(torch.stack(items, dim=0).sum(dim=0).norm().item())
        sum_sq = sum(float((x * x).sum().item()) for x in items)
        kappa = sum_norm / math.sqrt(sum_sq + self.eps)
        if len(items) < self.min_samples or sum_sq <= 1e-12:
            return True, kappa
        return (kappa <= self.max_kappa), kappa

    def commit_delta(self, candidate_delta: Tensor) -> float:
        """Record an accepted detached FP32 CPU delta and return updated kappa_t."""
        d = candidate_delta.detach().reshape(-1).to(dtype=torch.float32, device="cpu").clone()
        _, kappa = self.preview_kappa(d)
        if float(d.norm().item()) > self.eps:
            self._deltas.append(d)
        self.last_kappa = float(kappa)
        self.accepted_count += 1
        return self.last_kappa

    def record_rejection(self, kappa: float) -> None:
        self.last_kappa = float(kappa)
        self.rejected_count += 1


class HomeostaticSleepController:
    """State-driven Wake / NREM-SHY / Resonator-REM controller with 0o600 SHA-256 receipts."""

    def __init__(
        self,
        holon: Holon,
        p_thresh: float = 0.60,
        surprise_thresh: float = 0.20,
        receipt_dir: str | Path | None = None,
        n_ganglia: int = 12,
        max_drift_window: int = 24,
        max_drift_kappa: float = 2.2,
    ) -> None:
        self.holon = holon
        self.p_thresh = p_thresh
        self.surprise_gate = SurpriseGate(threshold=surprise_thresh)
        self.anchor_gate = AnchorEvidenceGate()
        self.mutation_tester = OracleMutationTester()
        self.astro = AstrocytePurinergicState(n_ganglia=n_ganglia)
        self.drift_tracker = PythagoreanDriftTracker(max_window=max_drift_window, max_kappa=max_drift_kappa)
        self.receipt_dir = Path(receipt_dir) if receipt_dir is not None else None
        self.inbox: List[BufferedEpisode] = []
        self.episodic_ring: Deque[EpisodicTransition] = deque(maxlen=256)
        self.need_sr = BeliefSuccessorFeatures(d_phi=32)
        self.dream_quarantine: List[Dict[str, object]] = []
        self.cycle_id: int = 0
        self.mode: str = "WAKE"
        self.receipts: List[SleepReceipt] = []
        self.dmn_unicursal_shell: int = 0
        self.dmn_unicursal_visited_mask: int = 0

    def record_transition(self, trans: EpisodicTransition) -> None:
        """Append a detached FP32 CPU transition into the bounded 256-entry episodic ring."""
        self.episodic_ring.append(
            EpisodicTransition(
                step=int(trans.step),
                tap_name=str(trans.tap_name),
                phi_s=trans.phi_s.detach().to(dtype=torch.float32, device="cpu").clone(),
                action=int(trans.action),
                r_imm=float(trans.r_imm),
                phi_next=trans.phi_next.detach().to(dtype=torch.float32, device="cpu").clone(),
                da_rpe=float(trans.da_rpe),
                source_tag=str(trans.source_tag),
                raw_key=(
                    trans.raw_key.detach().to(dtype=torch.float32, device="cpu").clone()
                    if trans.raw_key is not None
                    else None
                ),
                value=(
                    trans.value.detach().to(dtype=torch.float32, device="cpu").clone()
                    if trans.value is not None
                    else None
                ),
                gloss=str(trans.gloss),
            )
        )

    def run_nrem_evb_replay(
        self,
        current_phi: Tensor | None = None,
        w_drive: Tensor | None = None,
        max_sweeps: int = 16,
        gamma_rl: float = 0.90,
    ) -> SleepReceipt:
        """Active bidirectional NREM-SWR replay scored by EVB = Gain x Need (Mattar & Daw 2018)."""
        self.mode = "NREM"
        self.cycle_id += 1
        a_before = self.astro.mean_adenosine
        if not self.episodic_ring:
            self.mode = "WAKE"
            rec = SleepReceipt(
                cycle_id=self.cycle_id,
                mode="NREM_EVB",
                accepted=False,
                reason="EMPTY_EPISODIC_RING",
                compaction_ratio=0.0,
                spawns=0,
                adenosine_before=a_before,
                adenosine_after=a_before,
                extra={"direction": "NONE", "replayed": 0, "mean_evb": 0.0},
            )
            return self._record_receipt(rec)

        transitions = list(self.episodic_ring)
        if current_phi is not None:
            psi_curr = self.need_sr.predict_psi(current_phi)
        else:
            psi_curr = torch.stack([t.phi_s for t in transitions], dim=0).mean(dim=0)

        scored: List[Tuple[float, float, float, int, EpisodicTransition]] = []
        max_gain = 0.0
        for idx, tr in enumerate(transitions):
            gain_k = abs(tr.da_rpe) + abs(tr.r_imm)
            if gain_k > max_gain:
                max_gain = gain_k
            p_s = tr.phi_s
            if p_s.numel() != psi_curr.numel():
                buf = torch.zeros_like(psi_curr)
                n = min(buf.numel(), p_s.numel())
                buf[:n] = p_s.reshape(-1)[:n]
                p_s = buf
            need_k = max(0.05, float(torch.dot(psi_curr, p_s.reshape(-1)).abs().item()))
            evb_k = gain_k * need_k
            scored.append((evb_k, gain_k, need_k, idx, tr))

        if max_gain >= 0.35:
            direction = "REVERSE_SWR"
            # Prioritize highest EVB, breaking ties backward from recent goal states
            scored.sort(key=lambda x: (x[0], x[3]), reverse=True)
        else:
            direction = "FORWARD_SWR"
            # Prioritize highest Need, progressing forward temporally
            scored.sort(key=lambda x: (x[2], -x[3]), reverse=True)

        selected = scored[: max(1, int(max_sweeps))]
        if direction == "REVERSE_SWR":
            selected.sort(key=lambda x: x[3], reverse=True)
        else:
            selected.sort(key=lambda x: x[3])

        td_err_before = 0.0
        td_err_after = 0.0
        evb_sum = 0.0
        with torch.no_grad():
            for evb_k, _, _, _, tr in selected:
                evb_sum += evb_k
                v_c = self.need_sr.value(tr.phi_s, w_drive=w_drive)
                v_n = self.need_sr.value(tr.phi_next, w_drive=w_drive)
                td_err_before += abs(tr.r_imm + gamma_rl * v_n - v_c)
                self.need_sr.td_update(
                    tr.phi_s,
                    tr.phi_next,
                    r_imm=tr.r_imm,
                    gamma_rl=gamma_rl,
                    w_drive=w_drive,
                )
                v_c2 = self.need_sr.value(tr.phi_s, w_drive=w_drive)
                v_n2 = self.need_sr.value(tr.phi_next, w_drive=w_drive)
                td_err_after += abs(tr.r_imm + gamma_rl * v_n2 - v_c2)

        n_rep = len(selected)
        mean_evb = evb_sum / float(max(1, n_rep))
        a_after = self.astro.clear_nrem(dt_nrem=1.2, rho_compacted=min(0.6, 0.04 * n_rep))
        self.mode = "WAKE"
        extra: Dict[str, object] = {
            "direction": direction,
            "replayed": n_rep,
            "mean_evb": round(mean_evb, 4),
            "max_gain": round(max_gain, 4),
            "td_err_before": round(td_err_before, 4),
            "td_err_after": round(td_err_after, 4),
        }
        rec = SleepReceipt(
            cycle_id=self.cycle_id,
            mode="NREM_EVB",
            accepted=True,
            reason=f"EVB_{direction}_COMMITTED",
            compaction_ratio=min(1.0, float(n_rep) / float(max(1, len(transitions)))),
            spawns=0,
            adenosine_before=a_before,
            adenosine_after=a_after,
            extra=extra,
        )
        return self._record_receipt(rec)

    def run_active_counterfactual_rem(
        self,
        tap_name: str,
        parent_a: EpisodicTransition,
        parent_b: EpisodicTransition,
        raw_key: Tensor,
        proposed_value: Tensor,
        codebook_a: Tensor,
        codebook_b: Tensor,
        candidate_composite: Tensor,
        glial_tension: float,
        ne_level: float = 0.0,
        max_glial_tension: float = 0.45,
        min_cycle_cos: float = 0.85,
    ) -> SleepReceipt:
        """1-hop counterfactual PAD/Resonator REM with all 4 hard anti-hallucination guards."""
        self.mode = "REM"
        self.cycle_id += 1
        a_before = self.astro.mean_adenosine
        snap = self.holon.snapshot()

        def _reject(reason: str, extra: Dict[str, object] | None = None) -> SleepReceipt:
            self.holon.restore(snap)
            self.mode = "WAKE"
            rec = SleepReceipt(
                cycle_id=self.cycle_id,
                mode="REM_CF",
                accepted=False,
                reason=reason,
                compaction_ratio=0.0,
                spawns=0,
                adenosine_before=a_before,
                adenosine_after=self.astro.mean_adenosine,
                extra=extra or {},
            )
            return self._record_receipt(rec)

        # Guard 1: Depth-1 Grounded Parent Rule (forbids dream-of-dream recursion)
        if parent_a.source_tag != "SELF_PERCEPT" or parent_b.source_tag != "SELF_PERCEPT":
            return _reject(
                "UNGROUNDED_PARENT_REJECTED",
                {"parent_a_src": parent_a.source_tag, "parent_b_src": parent_b.source_tag},
            )

        # Guard 2: Zero-NE REM requirement
        if float(ne_level) > 0.05:
            return _reject("REM_REQUIRES_ZERO_NE", {"ne_level": round(float(ne_level), 4)})

        # Guard 3: Resonator cycle-consistency >= min_cycle_cos + glial plausibility rejector
        _, _, recon_cos = resonator_factorize(candidate_composite, codebook_a, codebook_b, max_iters=5)
        if recon_cos < min_cycle_cos:
            return _reject("CYCLE_CONSISTENCY_FAILED", {"cycle_cos": round(float(recon_cos), 4)})
        if float(glial_tension) > float(max_glial_tension):
            return _reject(
                "GLIAL_IMPLAUSIBLE_CHIMERA",
                {"glial_tension": round(float(glial_tension), 4), "max_glial_tension": float(max_glial_tension)},
            )

        # Guard 4: Pythagorean drift coherence + bit-exact anchor non-regression
        pre_anchors: List[Tuple[str, Tensor, Tensor]] = []
        for t_n, t_obj in self.holon.taps.items():
            for pk, pv in zip(t_obj.protected_keys, t_obj.protected_vals):
                pre_anchors.append((t_n, pk.clone(), pv.clone()))
        w_before = self.holon.channels[0].weight.detach().clone()

        cand_delta = proposed_value.detach().reshape(-1).to(dtype=torch.float32, device="cpu")
        ok_drift, kappa_t = self.drift_tracker.preview_kappa(cand_delta)
        if not ok_drift:
            self.drift_tracker.record_rejection(kappa_t)
            return _reject("PYTHAGOREAN_DRIFT_POISON", {"kappa_t": round(kappa_t, 4)})

        # Store strictly in quarantine as DREAM_SYNTHETIC (NEVER as SELF_PERCEPT or MATURE_ANCHOR!)
        w_res = self.holon.write_episode(
            tap_name=tap_name,
            raw_key=raw_key,
            value=proposed_value,
            source_tag="DREAM_SYNTHETIC",
            gloss=f"rem_cf_{parent_a.step}_{parent_b.step}",
        )
        max_anchor_drift = 0.0
        for _, pk, _ in pre_anchors:
            drift = float(((self.holon.channels[0].weight @ pk) - (w_before @ pk)).abs().max().item())
            if drift > max_anchor_drift:
                max_anchor_drift = drift
        if max_anchor_drift > 1e-12:
            return _reject("NON_REGRESSION_DRIFT", {"max_anchor_drift": max_anchor_drift})

        kappa_committed = self.drift_tracker.commit_delta(cand_delta)
        self.dream_quarantine.append(
            {
                "cycle_id": self.cycle_id,
                "tap": tap_name,
                "parent_steps": (parent_a.step, parent_b.step),
                "source_tag": "DREAM_SYNTHETIC",
                "proposal_id": w_res.get("proposal_id"),
                "cycle_cos": round(float(recon_cos), 4),
                "glial_tension": round(float(glial_tension), 4),
            }
        )
        if len(self.dream_quarantine) > 64:
            self.dream_quarantine = self.dream_quarantine[-64:]

        a_after = self.astro.clear_nrem(dt_nrem=0.8, rho_compacted=0.15)
        self.mode = "WAKE"
        extra = {
            "source_tag": "DREAM_SYNTHETIC",
            "quarantine_status": w_res.get("status"),
            "proposal_id": w_res.get("proposal_id"),
            "cycle_cos": round(float(recon_cos), 4),
            "glial_tension": round(float(glial_tension), 4),
            "kappa_t": round(kappa_committed, 4),
            "max_anchor_drift": max_anchor_drift,
        }
        rec = SleepReceipt(
            cycle_id=self.cycle_id,
            mode="REM_CF",
            accepted=True,
            reason="REM_COUNTERFACTUAL_QUARANTINED",
            compaction_ratio=0.0,
            spawns=0,
            adenosine_before=a_before,
            adenosine_after=a_after,
            extra=extra,
        )
        return self._record_receipt(rec)

    def run_phasic_rem_hfo_cycle(
        self,
        candidates: List[Dict[str, object]],
        top_k: int = 3,
        ne_level: float = 0.0,
    ) -> List[SleepReceipt]:
        """Run sparse top-k phasic-REM HFO counterfactual consolidation."""
        if not candidates:
            return []
        ranked = sorted(candidates, key=lambda c: float(c.get("salience", 0.0)), reverse=True)
        receipts: List[SleepReceipt] = []
        for cand in ranked[: max(1, int(top_k))]:
            rec = self.run_active_counterfactual_rem(
                parent_a=cand["parent_a"],  # type: ignore[arg-type]
                parent_b=cand["parent_b"],  # type: ignore[arg-type]
                tap_name=str(cand["tap_name"]),
                raw_key=cand["raw_key"],  # type: ignore[arg-type]
                proposed_value=cand["proposed_value"],  # type: ignore[arg-type]
                codebook_a=cand["codebook_a"],  # type: ignore[arg-type]
                codebook_b=cand["codebook_b"],  # type: ignore[arg-type]
                candidate_composite=cand["candidate_composite"],  # type: ignore[arg-type]
                glial_tension=float(cand.get("glial_tension", 0.1)),
                ne_level=ne_level,
            )
            receipts.append(rec)
        return receipts

    def _record_receipt(self, rec: SleepReceipt) -> SleepReceipt:
        self.receipts.append(rec)
        if len(self.receipts) > 128:
            self.receipts = self.receipts[-128:]
        return rec

    def observe_wake_episode(
        self,
        tap_name: str,
        raw_key: Tensor,
        value: Tensor,
        residual: float,
        source: str = "ENVIRONMENT_ORACLE",
        bus_energy: float = 0.4,
        r_sync: float = 0.5,
        gloss: str = "",
    ) -> Tuple[bool, str]:
        ok, reason = self.surprise_gate.evaluate(residual=residual, source=source)
        if not ok:
            return False, reason
        self.inbox.append(
            BufferedEpisode(
                tap_name=tap_name,
                raw_key=raw_key.detach().clone(),
                value=value.detach().clone(),
                residual=residual,
                source=source,
                gloss=gloss,
            )
        )
        self.astro.accumulate_wake(bus_energy=bus_energy, cf_err_sq=residual * residual, r_sync=r_sync)
        return True, reason

    def should_sleep(self) -> bool:
        return self.astro.mean_adenosine >= self.p_thresh

    def run_nrem_shy(self, tap_name: str | None = None, use_shy: bool = True) -> SleepReceipt:
        """Spindle write-masked NREM consolidation with SHY SVD compaction pre-AutoMitosis."""
        self.mode = "NREM"
        self.cycle_id += 1
        a_before = self.astro.mean_adenosine
        by_tap: Dict[str, List[BufferedEpisode]] = {}
        for ep in self.inbox:
            if tap_name is not None and ep.tap_name != tap_name:
                continue
            by_tap.setdefault(ep.tap_name, []).append(ep)

        snap = self.holon.snapshot()
        w0_before = self.holon.channels[0].weight.detach().clone()
        total_spawns = 0
        comp_ratios: List[float] = []
        for t_name, eps in by_tap.items():
            rk = torch.stack([e.raw_key for e in eps], dim=0)
            vl = torch.stack([e.value for e in eps], dim=0)
            res = self.holon.consolidate_nrem_shy(t_name, rk, vl, use_shy=use_shy)
            comp_ratios.append(float(res["compaction_ratio"]))
            total_spawns += int(res["spawns"])

        delta_w0 = self.holon.channels[0].weight.detach() - w0_before
        ok_drift, kappa_t = self.drift_tracker.preview_kappa(delta_w0)
        if not ok_drift:
            self.holon.restore(snap)
            if tap_name is None:
                self.inbox.clear()
            else:
                self.inbox = [e for e in self.inbox if e.tap_name != tap_name]
            self.drift_tracker.record_rejection(kappa_t)
            self.mode = "WAKE"
            extra = {"kappa_t": round(kappa_t, 4)}
            payload = {
                "cycle_id": self.cycle_id,
                "mode": "NREM",
                "timestamp": time.time(),
                "accepted": False,
                "reason": "PYTHAGOREAN_DRIFT_POISON",
                "compaction_ratio": 0.0,
                "spawns": 0,
                "adenosine_before": a_before,
                "adenosine_after": self.astro.mean_adenosine,
                "extra": extra,
            }
            digest = ""
            if self.receipt_dir is not None:
                digest = write_secure_json(self.receipt_dir / f"sleep_cycle_{self.cycle_id:04d}.json", payload)
            rec = SleepReceipt(
                cycle_id=self.cycle_id,
                mode="NREM",
                accepted=False,
                reason="PYTHAGOREAN_DRIFT_POISON",
                compaction_ratio=0.0,
                spawns=0,
                adenosine_before=a_before,
                adenosine_after=self.astro.mean_adenosine,
                sha256=digest,
                extra=extra,
            )
            return self._record_receipt(rec)

        kappa_t = self.drift_tracker.commit_delta(delta_w0)
        mean_comp = float(sum(comp_ratios) / len(comp_ratios)) if comp_ratios else 0.0
        if tap_name is None:
            self.inbox.clear()
        else:
            self.inbox = [e for e in self.inbox if e.tap_name != tap_name]
        a_after = self.astro.clear_nrem(dt_nrem=2.0, rho_compacted=mean_comp)
        self.mode = "WAKE"

        extra = {"kappa_t": round(kappa_t, 4)}
        payload = {
            "cycle_id": self.cycle_id,
            "mode": "NREM",
            "timestamp": time.time(),
            "accepted": True,
            "reason": "NREM_SHY_COMMITTED",
            "compaction_ratio": mean_comp,
            "spawns": total_spawns,
            "adenosine_before": a_before,
            "adenosine_after": a_after,
            "extra": extra,
        }
        digest = ""
        if self.receipt_dir is not None:
            digest = write_secure_json(self.receipt_dir / f"sleep_cycle_{self.cycle_id:04d}.json", payload)
        rec = SleepReceipt(
            cycle_id=self.cycle_id,
            mode="NREM",
            accepted=True,
            reason="NREM_SHY_COMMITTED",
            compaction_ratio=mean_comp,
            spawns=total_spawns,
            adenosine_before=a_before,
            adenosine_after=a_after,
            sha256=digest,
            extra=extra,
        )
        return self._record_receipt(rec)

    def run_shadow_rem_proposal(
        self,
        tap_name: str,
        raw_key: Tensor,
        proposed_value: Tensor,
        oracle_fn: Callable[[object], bool],
        valid_case: object,
        mutants: List[Tuple[str, object]],
        source_tag: str = "SELF_PERCEPT",
        has_independent_oracle: bool = True,
        cycle_recon_cos: float = 1.0,
        codebook_a: Tensor | None = None,
        codebook_b: Tensor | None = None,
        composite: Tensor | None = None,
        min_cycle_cos: float = 0.85,
    ) -> SleepReceipt:
        """Isolated Shadow-REM with 4-stage commit gate and atomic 0.0-drift rollback."""
        self.mode = "REM"
        self.cycle_id += 1
        a_before = self.astro.mean_adenosine
        snap = self.holon.snapshot()

        def _reject(reason: str, extra: Dict[str, object] | None = None) -> SleepReceipt:
            self.holon.restore(snap)
            self.mode = "WAKE"
            payload = {
                "cycle_id": self.cycle_id,
                "mode": "REM",
                "timestamp": time.time(),
                "accepted": False,
                "reason": reason,
                "compaction_ratio": 0.0,
                "spawns": 0,
                "adenosine_before": a_before,
                "adenosine_after": self.astro.mean_adenosine,
                "extra": extra or {},
            }
            digest = ""
            if self.receipt_dir is not None:
                digest = write_secure_json(self.receipt_dir / f"sleep_cycle_{self.cycle_id:04d}.json", payload)
            rec = SleepReceipt(
                cycle_id=self.cycle_id,
                mode="REM",
                accepted=False,
                reason=reason,
                compaction_ratio=0.0,
                spawns=0,
                adenosine_before=a_before,
                adenosine_after=self.astro.mean_adenosine,
                sha256=digest,
                extra=extra or {},
            )
            return self._record_receipt(rec)

        # Optional PGO-seeded Resonator factorization check
        if codebook_a is not None and codebook_b is not None and composite is not None:
            _, _, recon_cos = resonator_factorize(composite, codebook_a, codebook_b, max_iters=5)
            cycle_recon_cos = min(cycle_recon_cos, recon_cos)

        # Stage 1: Round-trip cycle consistency
        if cycle_recon_cos < min_cycle_cos:
            return _reject("CYCLE_CONSISTENCY_FAILED", {"cycle_cos": cycle_recon_cos})

        # Stage 2: AnchorEvidenceGate + OracleMutationTester (10/10 mutant kill)
        if self.anchor_gate.evaluate(source_tag, has_independent_oracle) == "AWAITING_ANCHOR":
            return _reject("AWAITING_ANCHOR")
        m_rep = self.mutation_tester.test_oracle(oracle_fn, valid_case, mutants)
        if m_rep.verdict != "PASS":
            return _reject(m_rep.verdict, {"killed": m_rep.killed, "total": m_rep.total_mutants})

        # Apply proposal in isolated shadow state
        pre_anchors: List[Tuple[str, Tensor, Tensor]] = []
        for t_n, t_obj in self.holon.taps.items():
            for pk, pv in zip(t_obj.protected_keys, t_obj.protected_vals):
                pre_anchors.append((t_n, pk.clone(), pv.clone()))

        w_before = self.holon.channels[0].weight.clone()
        self.holon.write_episode(
            tap_name=tap_name,
            raw_key=raw_key,
            value=proposed_value,
            source_tag=source_tag,  # type: ignore[arg-type]
            protect_anchor=False,
        )
        # Stage 3 & 4: Joint-nullspace orthogonality & bit-exact non-regression drift audit
        max_anchor_drift = 0.0
        for _, pk, pv in pre_anchors:
            v_after = self.holon.channels[0].weight @ pk
            v_before = w_before @ pk
            drift = float((v_after - v_before).abs().max().item())
            if drift > max_anchor_drift:
                max_anchor_drift = drift
        if max_anchor_drift > 1e-12:
            return _reject("NON_REGRESSION_DRIFT", {"max_anchor_drift": max_anchor_drift})

        delta_w0 = self.holon.channels[0].weight.detach() - w_before.detach()
        ok_drift, kappa_t = self.drift_tracker.preview_kappa(delta_w0)
        if not ok_drift:
            self.drift_tracker.record_rejection(kappa_t)
            return _reject("PYTHAGOREAN_DRIFT_POISON", {"kappa_t": round(kappa_t, 4)})
        kappa_t = self.drift_tracker.commit_delta(delta_w0)

        a_after = self.astro.clear_nrem(dt_nrem=1.0, rho_compacted=0.2)
        self.mode = "WAKE"
        extra = {
            "max_anchor_drift": max_anchor_drift,
            "killed": m_rep.killed,
            "kappa_t": round(kappa_t, 4),
        }
        payload = {
            "cycle_id": self.cycle_id,
            "mode": "REM",
            "timestamp": time.time(),
            "accepted": True,
            "reason": "REM_PROPOSAL_COMMITTED",
            "compaction_ratio": 0.0,
            "spawns": 0,
            "adenosine_before": a_before,
            "adenosine_after": a_after,
            "extra": extra,
        }
        digest = ""
        if self.receipt_dir is not None:
            digest = write_secure_json(self.receipt_dir / f"sleep_cycle_{self.cycle_id:04d}.json", payload)
        rec = SleepReceipt(
            cycle_id=self.cycle_id,
            mode="REM",
            accepted=True,
            reason="REM_PROPOSAL_COMMITTED",
            compaction_ratio=0.0,
            spawns=0,
            adenosine_before=a_before,
            adenosine_after=a_after,
            sha256=digest,
            extra=extra,
        )
        return self._record_receipt(rec)

    def step_quiet_default_mode(
        self,
        cavity: object,
        psi_ext: Tensor,
        holon_chord: Tensor,
        *,
        phi_goal: float = 0.80,
        tap_name: str = "default",
    ) -> Dict[str, object]:
        """Delegate quiet-room Default-Mode reflective cavity tick along Chartres 12-shell cycle."""
        shell_now = self.dmn_unicursal_shell
        self.dmn_unicursal_visited_mask |= 1 << shell_now
        self.dmn_unicursal_shell = chartres_unicursal_next(shell_now)
        out = dict(
            cavity.step_cavity(  # type: ignore[attr-defined]
                psi_ext=psi_ext,
                holon_chord=holon_chord,
                phi_goal=phi_goal,
                holon=self.holon,
                tap_name=tap_name,
            )
        )
        out["dmn_unicursal_shell"] = shell_now
        out["dmn_unicursal_next"] = self.dmn_unicursal_shell
        out["dmn_unicursal_visited"] = self.dmn_unicursal_visited_mask.bit_count()
        return out

    def scan_unicursal_dmn_shells(
        self,
        shell_fields: Optional[Sequence[Tensor] | Tensor] = None,
        *,
        steps: int = 12,
        cavity: Optional[object] = None,
        phi_goal: float = 0.80,
        tap_name: str = "default",
    ) -> Dict[str, object]:
        """Scan quiet-room DMN shells in Chartres 12-node unicursal Hamiltonian order."""
        start_shell = self.dmn_unicursal_shell
        visited: List[int] = []
        last_out: Optional[Dict[str, object]] = None
        n_steps = max(0, int(steps))
        for _ in range(n_steps):
            shell_idx = self.dmn_unicursal_shell
            visited.append(shell_idx)
            if cavity is not None:
                if shell_fields is not None:
                    chord = shell_fields[shell_idx % len(shell_fields)]
                else:
                    n_s = int(getattr(cavity, "n_sites", 16))
                    chord = torch.full((n_s,), 0.25, dtype=torch.float64)
                psi_z = torch.zeros_like(chord)
                last_out = self.step_quiet_default_mode(
                    cavity,
                    psi_z,
                    chord,
                    phi_goal=phi_goal,
                    tap_name=tap_name,
                )
            else:
                self.dmn_unicursal_visited_mask |= 1 << shell_idx
                self.dmn_unicursal_shell = chartres_unicursal_next(shell_idx)
        returned = (self.dmn_unicursal_shell == start_shell) if (n_steps > 0 and n_steps % 12 == 0) else False
        return {
            "visited_order": visited,
            "unique_shells": len(set(visited)),
            "returned_to_witness": returned,
            "end_shell": self.dmn_unicursal_shell,
            "last_cavity_output": last_out,
        }


__all__ = [
    "AstrocytePurinergicState",
    "BufferedEpisode",
    "EpisodicTransition",
    "tag_selective_shy_downscale",
    "SleepReceipt",
    "PythagoreanDriftTracker",
    "HomeostaticSleepController",
    "CHARTRES_12_SHELL_NEXT",
    "CHARTRES_UNICURSAL_ORDER",
    "chartres_unicursal_next",
    "chartres_unicursal_orbit",
]
