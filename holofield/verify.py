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
"""Verification, anti-vacuity, conformal surprise gating & mutation testing (OpenStriker pattern)."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Sequence, Set, Tuple


def assert_disjoint_splits(
    train_items: Iterable[str],
    eval_items: Iterable[str],
    label: str = "split",
) -> None:
    """Assert zero entity/template overlap between train and evaluation sets."""
    tr: Set[str] = set(train_items)
    ev: Set[str] = set(eval_items)
    overlap = tr.intersection(ev)
    if overlap:
        raise AssertionError(f"Split leakage in {label}: {len(overlap)} overlapping items (sample={sorted(overlap)[:5]})")


class SurpriseGate:
    """Filters Wake candidate episodes; unconditionally rejects WORKER_SELF_REPORT."""

    def __init__(self, threshold: float = 0.20) -> None:
        self.threshold = threshold

    def evaluate(self, residual: float, source: str = "ENVIRONMENT_ORACLE") -> Tuple[bool, str]:
        if source == "WORKER_SELF_REPORT":
            return False, "REJECT_SELF_REPORT"
        if residual >= self.threshold:
            return True, "ACCEPT_SURPRISE"
        return False, "REJECT_LOW_SURPRISE"


@dataclass
class AdaptiveConformalCalibrator:
    """Online ACI threshold tracker with hard safety clamp min_safety_tau."""

    alpha_target: float = 0.10
    gamma_aci: float = 0.05
    tau: float = 0.20
    min_safety_tau: float = 0.08
    max_tau: float = 0.90

    def update(self, score: float, miscovered: bool) -> float:
        err = 1.0 if miscovered else 0.0
        self.tau = self.tau + self.gamma_aci * (err - self.alpha_target)
        self.tau = max(self.min_safety_tau, min(self.max_tau, self.tau))
        return self.tau


class AnchorEvidenceGate:
    """Quarantines unlabeled or peer-only proposals in AWAITING_ANCHOR."""

    def evaluate(self, source_tag: str, has_independent_oracle: bool) -> str:
        if source_tag == "PARTNER_TESTIMONY" and not has_independent_oracle:
            return "AWAITING_ANCHOR"
        if not has_independent_oracle:
            return "AWAITING_ANCHOR"
        return "CERTIFIED_ANCHOR"


@dataclass
class MutationReport:
    total_mutants: int
    killed: int
    survived: List[str] = field(default_factory=list)
    verdict: str = "PASS"

    @property
    def kill_rate(self) -> float:
        return float(self.killed) / float(max(1, self.total_mutants))


class OracleMutationTester:
    """Tests an independent oracle against planted mutants (10/10 kill required)."""

    def test_oracle(
        self,
        oracle_fn: Callable[[object], bool],
        valid_case: object,
        mutants: Sequence[Tuple[str, object]],
    ) -> MutationReport:
        if not oracle_fn(valid_case):
            return MutationReport(
                total_mutants=len(mutants),
                killed=0,
                survived=[name for name, _ in mutants],
                verdict="INVALID_ORACLE_REJECTS_VALID",
            )
        killed = 0
        survived: List[str] = []
        for name, mutant_case in mutants:
            if not oracle_fn(mutant_case):
                killed += 1
            else:
                survived.append(name)
        verdict = "PASS" if (killed == len(mutants) and len(mutants) > 0) else "VACUOUS_ORACLE"
        return MutationReport(
            total_mutants=len(mutants),
            killed=killed,
            survived=survived,
            verdict=verdict,
        )


def write_secure_json(path: str | Path, payload: Dict[str, object]) -> str:
    """Write atomic 0o600 JSON receipt and return its SHA-256 hex digest."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    tmp = p.with_suffix(p.suffix + ".tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, raw)
    finally:
        os.close(fd)
    os.chmod(str(tmp), 0o600)
    os.replace(str(tmp), str(p))
    return digest


@dataclass
class MDLBitBudgetGate:
    """Minimum Description Length / thermodynamic bit-budget gate.

    Realizes the concrete numerator tradeoff:
      allow iff surprise_or_delta_S > lambda_b * b_req * cost_bit
    Gating both when to wake an external frozen LLM advisor (token-bit cost) and
    when to commit a verified proposal into protected Holon memory (weight-bit cost).
    """

    lambda_b: float = 1.0e-3
    cost_bit_int8: float = 1.0
    cost_bit_fp16: float = 2.0
    cost_bit_fp32: float = 4.0
    cost_bit_llm_token: float = 1.5
    wakes_allowed: int = 0
    wakes_suppressed: int = 0
    commits_allowed: int = 0
    commits_suppressed: int = 0

    def bit_penalty(self, b_req: int, cost_bit: float = 1.0) -> float:
        return float(self.lambda_b) * float(max(0, int(b_req))) * float(cost_bit)

    def should_wake_advisor(
        self,
        cb_err: float,
        glial_ood: float,
        uncertainty: float = 0.0,
        deadlock_ticks: int = 0,
        est_tokens: int = 24,
        bits_per_token: int = 16,
    ) -> Tuple[bool, Dict[str, float]]:
        s_ledger = (
            float(cb_err)
            + 2.5 * float(glial_ood)
            + 0.12 * min(2.0, max(0.0, float(uncertainty)))
            + 0.03 * min(20, max(0, int(deadlock_ticks)))
        )
        b_req = int(est_tokens) * int(bits_per_token)
        penalty = self.bit_penalty(b_req, cost_bit=self.cost_bit_llm_token)
        allow = s_ledger > penalty
        if allow:
            self.wakes_allowed += 1
        else:
            self.wakes_suppressed += 1
        return allow, {
            "s_ledger": round(s_ledger, 4),
            "b_req": float(b_req),
            "bit_penalty": round(penalty, 4),
            "net_gain": round(s_ledger - penalty, 4),
        }

    def should_commit_memory(
        self,
        delta_surprise: float,
        d_vec: int = 32,
        bits_per_weight: int = 8,
    ) -> Tuple[bool, Dict[str, float]]:
        b_req = int(d_vec) * int(bits_per_weight)
        cost_map = {8: self.cost_bit_int8, 16: self.cost_bit_fp16, 32: self.cost_bit_fp32}
        cost_bit = cost_map.get(int(bits_per_weight), float(bits_per_weight) / 8.0)
        penalty = self.bit_penalty(b_req, cost_bit=cost_bit)
        allow = float(delta_surprise) > penalty
        if allow:
            self.commits_allowed += 1
        else:
            self.commits_suppressed += 1
        return allow, {
            "delta_s": round(float(delta_surprise), 4),
            "b_req": float(b_req),
            "bit_penalty": round(penalty, 4),
            "net_gain": round(float(delta_surprise) - penalty, 4),
        }

    def snapshot(self) -> Dict[str, object]:
        return {
            "lambda_b": self.lambda_b,
            "wakes_allowed": self.wakes_allowed,
            "wakes_suppressed": self.wakes_suppressed,
            "commits_allowed": self.commits_allowed,
            "commits_suppressed": self.commits_suppressed,
        }


__all__ = [
    "assert_disjoint_splits",
    "SurpriseGate",
    "AdaptiveConformalCalibrator",
    "AnchorEvidenceGate",
    "MDLBitBudgetGate",
    "MutationReport",
    "OracleMutationTester",
    "write_secure_json",
]
