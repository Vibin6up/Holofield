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
"""HomeostaticSleepController + 96 B AstrocytePurinergicState (Wake / NREM-SHY / Resonator-REM)."""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Deque, Dict, List, Tuple

import numpy as np
import torch
from torch import Tensor

from holofield.holon import Holon
from holofield.verify import (
    AnchorEvidenceGate,
    OracleMutationTester,
    SurpriseGate,
    write_secure_json,
)
from holofield.wave_bus import ghrr_bind, ghrr_similarity, resonator_factorize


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
        # Single packed FP32 buffer: 2 * 12 * 4 = 96 bytes exact
        self.buf = np.zeros((n_ganglia, 2), dtype=np.float32)
        self.buf[:, 0] = 1.0  # z_astro initial = 1.0
        self.buf[:, 1] = 0.05  # A(0) baseline adenosine = 0.05

    @property
    def nbytes(self) -> int:
        return int(self.buf.nbytes)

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
    ) -> float:
        """Saturating adenosine accumulation across all ganglia during Wake."""
        load = alpha_met * bus_energy + alpha_surp * cf_err_sq + alpha_desync * (1.0 - r_sync)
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
        self.cycle_id: int = 0
        self.mode: str = "WAKE"
        self.receipts: List[SleepReceipt] = []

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


__all__ = [
    "AstrocytePurinergicState",
    "BufferedEpisode",
    "SleepReceipt",
    "PythagoreanDriftTracker",
    "HomeostaticSleepController",
]
