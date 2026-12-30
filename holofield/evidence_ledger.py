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
"""Immutable append-only SHA-256 hash-chained EvidenceLedger (0o600).

Strictly separates immutable raw observations and belief-revision provenance from
mutable adaptive Holon weights, complementing Sperber (2010) epistemic vigilance
and Baldassano et al. (2017) event-boundary-triggered episodic encoding.

Zero bytes added to the active L2 brain footprint. Any single-byte mutation,
insertion, or deletion on disk breaks SHA-256 chain verification immediately.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import torch
from torch import Tensor

from holofield.neuromodulation import (
    dehaene_j_space_cone_triad,
    mean_centered_unembed_project,
    reward_orthogonal_witness_lock,
)

RecordType = Literal["OBSERVATION", "EVENT_BOUNDARY", "BELIEF_REVISION", "FORGET", "EPISTEMIC_QUESTION"]

GENESIS_HASH = "0" * 64


@dataclass(frozen=True)
class EpistemicQuestion:
    """First-class abstention object raised on high bilateral syndrome or ambiguity."""

    why_syndrome: float
    what_anchor: str
    where_slot: int
    ambiguity_kind: str = "BILATERAL_SYNDROME"
    p_abstain: float = 0.0
    step: int = 0

    def to_dict(self) -> Dict[str, object]:
        return {
            "why_syndrome": round(float(self.why_syndrome), 6),
            "what_anchor": str(self.what_anchor),
            "where_slot": int(self.where_slot),
            "ambiguity_kind": str(self.ambiguity_kind),
            "p_abstain": round(float(self.p_abstain), 6),
            "step": int(self.step),
        }


@dataclass(frozen=True)
class EvidenceRecord:
    """Single immutable hash-chained record in the EvidenceLedger."""

    entry_id: int
    step: int
    record_type: RecordType
    source_tag: str
    event_boundary_id: int | None
    rns_residue: Tuple[int, ...]
    wave_phase: str
    payload: Dict[str, object]
    revises_entry_id: int | None
    triggered_by_entry_id: int | None
    prev_hash: str
    entry_hash: str

    def to_dict(self) -> Dict[str, object]:
        d = asdict(self)
        d["rns_residue"] = list(self.rns_residue)
        return d


def _compute_record_hash(fields_without_hash: Dict[str, object]) -> str:
    canonical = json.dumps(fields_without_hash, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _verify_record_sequence(raw_records: Sequence[Dict[str, object]]) -> Tuple[bool, str]:
    prev = GENESIS_HASH
    for expected_id, raw in enumerate(raw_records):
        if raw.get("entry_id") != expected_id:
            return False, f"entry_id gap or reorder at index {expected_id}: got {raw.get('entry_id')}"
        if raw.get("prev_hash") != prev:
            return False, f"prev_hash mismatch at entry_id={expected_id}"
        stored_hash = raw.get("entry_hash")
        if not isinstance(stored_hash, str):
            return False, f"missing entry_hash at entry_id={expected_id}"
        body = {k: v for k, v in raw.items() if k != "entry_hash"}
        recomputed = _compute_record_hash(body)
        if stored_hash != recomputed:
            return False, f"SHA-256 tamper detected at entry_id={expected_id}"
        prev = stored_hash
    return True, "OK"


def _verify_file_streaming(path: Path) -> Tuple[bool, str, int, str]:
    """Stream-verify a JSONL ledger in O(1) RAM. Returns (ok, msg, count, tip_hash)."""
    if not path.exists():
        return False, f"file does not exist: {path}", 0, GENESIS_HASH
    prev = GENESIS_HASH
    count = 0
    try:
        with open(path, "r", encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, start=1):
                s = line.strip()
                if not s:
                    continue
                raw = json.loads(s)
                if not isinstance(raw, dict):
                    return False, f"invalid JSON object at line {lineno}", count, prev
                if raw.get("entry_id") != count:
                    return (
                        False,
                        f"entry_id gap or reorder at index {count}: got {raw.get('entry_id')}",
                        count,
                        prev,
                    )
                if raw.get("prev_hash") != prev:
                    return False, f"prev_hash mismatch at entry_id={count}", count, prev
                stored_hash = raw.get("entry_hash")
                if not isinstance(stored_hash, str):
                    return False, f"missing entry_hash at entry_id={count}", count, prev
                body = {k: v for k, v in raw.items() if k != "entry_hash"}
                if stored_hash != _compute_record_hash(body):
                    return False, f"SHA-256 tamper detected at entry_id={count}", count, prev
                prev = stored_hash
                count += 1
    except Exception as exc:
        return False, f"corrupt JSONL: {exc}", count, prev
    return True, "OK", count, prev


class EvidenceLedger:
    """Append-only SHA-256 hash-chained evidence log (in-memory or 0o600 JSONL)."""

    def __init__(self, path: str | Path | None = None, tail_limit: int = 256) -> None:
        self.path: Path | None = Path(path) if path is not None else None
        self.tail_limit: int = max(16, int(tail_limit))
        self._lock = threading.Lock()
        self._append_fd: int | None = None
        self._records: List[EvidenceRecord] = []
        self._total_count: int = 0
        self._verified_len: int = 0
        self._verified_tip_hash: str = GENESIS_HASH
        self._pre_tick_log_priors: Dict[str, Tuple[int, Tensor]] = {}
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self.path.exists():
                ok, msg, count, tip = _verify_file_streaming(self.path)
                if not ok:
                    raise ValueError(f"Existing EvidenceLedger failed verification: {msg}")
                with open(self.path, "r", encoding="utf-8") as fh:
                    for line in fh:
                        line = line.strip()
                        if not line:
                            continue
                        raw = json.loads(line)
                        self._records.append(self._from_dict(raw))
                        if len(self._records) > self.tail_limit:
                            self._records = self._records[-self.tail_limit :]
                self._total_count = count
                self._verified_len = count
                self._verified_tip_hash = tip
                os.chmod(self.path, 0o600)
            else:
                fd = os.open(str(self.path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                os.close(fd)
                os.chmod(self.path, 0o600)
            self._append_fd = os.open(str(self.path), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        else:
            self._total_count = len(self._records)
            self._verified_len = self._total_count
            self._verified_tip_hash = self._records[-1].entry_hash if self._records else GENESIS_HASH

    def close(self) -> None:
        with self._lock:
            if self._append_fd is not None:
                try:
                    os.close(self._append_fd)
                except OSError:
                    pass
                self._append_fd = None

    def __del__(self) -> None:
        fd = getattr(self, "_append_fd", None)
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
            self._append_fd = None

    @staticmethod
    def _from_dict(raw: Dict[str, object]) -> EvidenceRecord:
        return EvidenceRecord(
            entry_id=int(raw["entry_id"]),  # type: ignore[arg-type]
            step=int(raw["step"]),  # type: ignore[arg-type]
            record_type=str(raw["record_type"]),  # type: ignore[arg-type]
            source_tag=str(raw["source_tag"]),
            event_boundary_id=(
                int(raw["event_boundary_id"]) if raw.get("event_boundary_id") is not None else None
            ),  # type: ignore[arg-type]
            rns_residue=tuple(int(x) for x in raw.get("rns_residue", ())),  # type: ignore[union-attr]
            wave_phase=str(raw.get("wave_phase", "ENCODE")),
            payload=dict(raw.get("payload", {})),  # type: ignore[arg-type]
            revises_entry_id=(
                int(raw["revises_entry_id"]) if raw.get("revises_entry_id") is not None else None
            ),  # type: ignore[arg-type]
            triggered_by_entry_id=(
                int(raw["triggered_by_entry_id"]) if raw.get("triggered_by_entry_id") is not None else None
            ),  # type: ignore[arg-type]
            prev_hash=str(raw["prev_hash"]),
            entry_hash=str(raw["entry_hash"]),
        )

    def __len__(self) -> int:
        return self._total_count

    @property
    def records(self) -> Tuple[EvidenceRecord, ...]:
        return tuple(self._records)

    def _append(
        self,
        step: int,
        record_type: RecordType,
        source_tag: str,
        event_boundary_id: int | None,
        rns_residue: Sequence[int],
        wave_phase: str,
        payload: Dict[str, object],
        revises_entry_id: int | None = None,
        triggered_by_entry_id: int | None = None,
    ) -> EvidenceRecord:
        with self._lock:
            entry_id = self._total_count
            prev_hash = self._records[-1].entry_hash if self._records else self._verified_tip_hash
            body: Dict[str, object] = {
                "entry_id": entry_id,
                "step": int(step),
                "record_type": record_type,
                "source_tag": str(source_tag),
                "event_boundary_id": int(event_boundary_id) if event_boundary_id is not None else None,
                "rns_residue": [int(x) for x in rns_residue],
                "wave_phase": str(wave_phase),
                "payload": payload,
                "revises_entry_id": int(revises_entry_id) if revises_entry_id is not None else None,
                "triggered_by_entry_id": int(triggered_by_entry_id) if triggered_by_entry_id is not None else None,
                "prev_hash": prev_hash,
            }
            entry_hash = _compute_record_hash(body)
            rec = EvidenceRecord(
                entry_id=entry_id,
                step=int(step),
                record_type=record_type,
                source_tag=str(source_tag),
                event_boundary_id=int(event_boundary_id) if event_boundary_id is not None else None,
                rns_residue=tuple(int(x) for x in rns_residue),
                wave_phase=str(wave_phase),
                payload=dict(payload),
                revises_entry_id=int(revises_entry_id) if revises_entry_id is not None else None,
                triggered_by_entry_id=int(triggered_by_entry_id) if triggered_by_entry_id is not None else None,
                prev_hash=prev_hash,
                entry_hash=entry_hash,
            )
            if self.path is not None:
                line = (json.dumps(rec.to_dict(), sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
                if self._append_fd is None:
                    self._append_fd = os.open(str(self.path), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
                os.write(self._append_fd, line)
            self._records.append(rec)
            if self.path is not None and len(self._records) > self.tail_limit:
                self._records = self._records[-self.tail_limit :]
            self._total_count = entry_id + 1
            if self._verified_len == entry_id and self._verified_tip_hash == prev_hash:
                self._verified_len = entry_id + 1
                self._verified_tip_hash = entry_hash
            return rec

    def append_observation(
        self,
        step: int,
        payload: Dict[str, object],
        source_tag: str = "SELF_PERCEPT",
        event_boundary_id: int | None = None,
        rns_residue: Sequence[int] = (),
        wave_phase: str = "ENCODE",
    ) -> EvidenceRecord:
        return self._append(
            step=step,
            record_type="OBSERVATION",
            source_tag=source_tag,
            event_boundary_id=event_boundary_id,
            rns_residue=rns_residue,
            wave_phase=wave_phase,
            payload=payload,
        )

    def append_event_boundary(
        self,
        step: int,
        boundary_id: int,
        similarity: float,
        rns_residue: Sequence[int] = (),
        wave_phase: str = "ENCODE",
        summary: Dict[str, object] | None = None,
    ) -> EvidenceRecord:
        body: Dict[str, object] = {"similarity": round(float(similarity), 6)}
        if summary:
            body.update(summary)
        return self._append(
            step=step,
            record_type="EVENT_BOUNDARY",
            source_tag="EXECUTIVE_MONITOR",
            event_boundary_id=boundary_id,
            rns_residue=rns_residue,
            wave_phase=wave_phase,
            payload=body,
        )

    def append_epistemic_question(
        self,
        step: int,
        question: EpistemicQuestion,
        source_tag: str = "CALLOSAL_SYNDROME_MONITOR",
        event_boundary_id: int | None = None,
        rns_residue: Sequence[int] = (),
        wave_phase: str = "RETRIEVE",
    ) -> EvidenceRecord:
        return self._append(
            step=step,
            record_type="EPISTEMIC_QUESTION",
            source_tag=source_tag,
            event_boundary_id=event_boundary_id,
            rns_residue=rns_residue,
            wave_phase=wave_phase,
            payload=question.to_dict(),
        )

    def append_belief_revision(
        self,
        step: int,
        holon_name: str,
        tap_name: str,
        revises_entry_id: int | None,
        triggered_by_entry_id: int,
        action: Literal["REVISE", "FORGET"] = "REVISE",
        event_boundary_id: int | None = None,
        rns_residue: Sequence[int] = (),
        wave_phase: str = "ENCODE",
        detail: Dict[str, object] | None = None,
    ) -> EvidenceRecord:
        rec_type: RecordType = "FORGET" if action == "FORGET" else "BELIEF_REVISION"
        body: Dict[str, object] = {
            "holon": holon_name,
            "tap": tap_name,
            "action": action,
        }
        if detail:
            body.update(detail)
        return self._append(
            step=step,
            record_type=rec_type,
            source_tag="HOLON_GOVERNOR",
            event_boundary_id=event_boundary_id,
            rns_residue=rns_residue,
            wave_phase=wave_phase,
            payload=body,
            revises_entry_id=revises_entry_id,
            triggered_by_entry_id=triggered_by_entry_id,
        )

    def get_record(self, entry_id: int) -> EvidenceRecord:
        if entry_id < 0 or entry_id >= self._total_count:
            raise IndexError(f"entry_id {entry_id} out of range (len={self._total_count})")
        offset = self._total_count - len(self._records)
        if entry_id >= offset:
            return self._records[entry_id - offset]
        if self.path is not None and self.path.exists():
            with open(self.path, "r", encoding="utf-8") as fh:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    raw = json.loads(s)
                    if int(raw.get("entry_id", -1)) == entry_id:
                        return self._from_dict(raw)
        raise IndexError(f"entry_id {entry_id} not available")

    def verify_chain_fast(self) -> Tuple[bool, str]:
        """O(1) incremental chain check against verified tip (full check runs on load/periodic)."""
        with self._lock:
            n = self._total_count
            if n == 0:
                return True, "OK"
            if self._verified_len == n and self._records and self._records[-1].entry_hash == self._verified_tip_hash:
                return True, "OK"
        return self.verify_chain()

    def verify_chain(self) -> Tuple[bool, str]:
        with self._lock:
            if self.path is not None and self.path.exists():
                ok, msg, count, tip = _verify_file_streaming(self.path)
                if ok and count == self._total_count:
                    self._verified_len = count
                    self._verified_tip_hash = tip
                elif ok and count != self._total_count:
                    return False, f"ledger length mismatch: file={count} mem={self._total_count}"
                return ok, msg
            ok, msg = _verify_record_sequence([r.to_dict() for r in self._records])
            if ok:
                self._verified_len = self._total_count
                self._verified_tip_hash = self._records[-1].entry_hash if self._records else GENESIS_HASH
            return ok, msg

    @classmethod
    def verify_file(cls, path: str | Path) -> Tuple[bool, str]:
        ok, msg, _, _ = _verify_file_streaming(Path(path))
        return ok, msg

    def trace_provenance(self, revision_entry_id: int) -> Dict[str, object]:
        chain_valid, chain_msg = self.verify_chain()
        rev = self.get_record(revision_entry_id)
        orig = self.get_record(rev.revises_entry_id) if rev.revises_entry_id is not None else None
        trig = self.get_record(rev.triggered_by_entry_id) if rev.triggered_by_entry_id is not None else None
        return {
            "chain_valid": chain_valid,
            "chain_msg": chain_msg,
            "revision": rev,
            "original_observation": orig,
            "triggering_observation": trig,
        }


    def evaluate_epistemic_debt(
        self,
        probs: Tensor | Sequence[float],
        *,
        tie2: Optional[bool] = None,
        tie_tol: float = 1e-3,
    ) -> float:
        """Evaluate zero-SFU Astra future-obligation epistemic debt on current belief probabilities."""
        return compute_astra_epistemic_debt(probs, tie2=tie2, tie_tol=tie_tol)

    def decompose_j_space_triad(
        self,
        x: Tensor,
        w_unembed: Optional[Tensor] = None,
        k_cone: int = 16,
    ) -> Dict[str, Tensor]:
        """Decompose activation x into centered J'-space GNW cone triad (J' + G + R)."""
        return dehaene_j_space_cone_triad(x, w_unembed=w_unembed, k_cone=k_cone)

    def audit_witness_norm_lock(
        self,
        q: Tensor,
        xi_perturbation: Tensor,
        *,
        project_orthogonal: bool = True,
        collinear_eta: float = 0.25,
    ) -> Dict[str, Tensor]:
        """Audit reward-orthogonal C2 Witness norm lock <q, q + xi_orth> == ||q||^2."""
        return reward_orthogonal_witness_lock(
            q,
            xi_perturbation,
            project_orthogonal=project_orthogonal,
            collinear_eta=collinear_eta,
        )

    def retain_pre_tick_log_prior(
        self,
        channel: str,
        log_prior_pt: Tensor | Sequence[float] | float,
        *,
        step: int = 0,
    ) -> Tensor:
        """Retain pre-tick log-prior p_t so exact sensory surprise q_t - p_t stays identifiable."""
        pt = torch.as_tensor(log_prior_pt, dtype=torch.float64).detach().clone()
        self._pre_tick_log_priors[str(channel)] = (int(step), pt)
        return pt

    def get_retained_log_prior(self, channel: str) -> Optional[Tensor]:
        entry = self._pre_tick_log_priors.get(str(channel))
        return None if entry is None else entry[1].clone()

    def evaluate_sensory_surprise(
        self,
        channel: str,
        log_posterior_qt: Tensor | Sequence[float] | float,
        *,
        log_prior_pt: Optional[Tensor | Sequence[float] | float] = None,
        record_observation: bool = False,
        step: int = 0,
        source_tag: str = "SELF_PERCEPT",
        event_boundary_id: int | None = None,
        rns_residue: Sequence[int] = (),
        wave_phase: str = "ENCODE",
    ) -> Dict[str, object]:
        """Recover exact sensory surprise q_t - p_t using retained pre-tick log-prior p_t."""
        key = str(channel)
        if log_prior_pt is None:
            entry = self._pre_tick_log_priors.get(key)
            if entry is None:
                raise KeyError(f"No retained pre-tick log-prior p_t for channel {key!r}")
            pt = entry[1]
        else:
            pt = torch.as_tensor(log_prior_pt, dtype=torch.float64).detach()
        res = compute_prior_likelihood_surprise(pt, log_posterior_qt)
        if record_observation:
            payload: Dict[str, object] = {
                "channel": key,
                "log_prior_pt": res["log_prior_pt"].reshape(-1).tolist(),  # type: ignore[union-attr]
                "log_posterior_qt": res["log_posterior_qt"].reshape(-1).tolist(),  # type: ignore[union-attr]
                "sensory_surprise": res["sensory_surprise"].reshape(-1).tolist(),  # type: ignore[union-attr]
                "l2_surprise": res["l2_surprise"],
            }
            rec = self.append_observation(
                step=step,
                payload=payload,
                source_tag=source_tag,
                event_boundary_id=event_boundary_id,
                rns_residue=rns_residue,
                wave_phase=wave_phase,
            )
            res["record"] = rec
        return res


@dataclass(frozen=True)
class WitnessLeverPoint:
    """Division-free associative 3D Witness lever-balance monoid element (m, m*x, m*y, m*z)."""

    m: float
    px: float
    py: float
    pz: float

    @classmethod
    def from_mass_pos(cls, m: float, pos: Sequence[float] | Tensor) -> "WitnessLeverPoint":
        mf = float(m)
        if isinstance(pos, Tensor):
            vals = pos.detach().reshape(3).to(dtype=torch.float64).tolist()
        else:
            vals = [float(v) for v in pos]
        if len(vals) != 3:
            raise ValueError(f"Expected 3D position for WitnessLeverPoint, got length {len(vals)}")
        return cls(m=mf, px=mf * vals[0], py=mf * vals[1], pz=mf * vals[2])

    def merge(self, other: "WitnessLeverPoint") -> "WitnessLeverPoint":
        """Associative, commutative division-free leverMerge."""
        return WitnessLeverPoint(
            m=self.m + other.m,
            px=self.px + other.px,
            py=self.py + other.py,
            pz=self.pz + other.pz,
        )


def steiner_witness_lever_residual(
    m1: float,
    p1: Tensor | Sequence[float],
    m2: float,
    p2: Tensor | Sequence[float],
) -> Dict[str, float]:
    """Cleared-denominator 3D Lagrange-Steiner rest-mass identity for Witness levers."""
    mf1, mf2 = float(m1), float(m2)
    v1 = p1.detach().reshape(3).to(dtype=torch.float64) if isinstance(p1, Tensor) else torch.tensor([float(c) for c in p1], dtype=torch.float64)
    v2 = p2.detach().reshape(3).to(dtype=torch.float64) if isinstance(p2, Tensor) else torch.tensor([float(c) for c in p2], dtype=torch.float64)
    if v1.numel() != 3 or v2.numel() != 3:
        raise ValueError("p1 and p2 must be 3D vectors")
    lhs = float(
        (
            (mf1 + mf2) * (mf1 * (v1 * v1).sum() + mf2 * (v2 * v2).sum())
            - ((mf1 * v1 + mf2 * v2) ** 2).sum()
        ).item()
    )
    rhs = float((mf1 * mf2 * ((v1 - v2) ** 2).sum()).item())
    return {
        "lhs": lhs,
        "rhs": rhs,
        "identity_err": abs(lhs - rhs),
        "nonneg": rhs >= 0.0,
    }


def compute_astra_epistemic_debt(
    probs: Tensor | Sequence[float],
    *,
    tie2: Optional[bool] = None,
    tie_tol: float = 1e-3,
) -> float:
    """Zero-SFU Astra future-obligation epistemic debt potential V(q_eff, m).

    V(q_eff, m) = 1.5 * (1 - sum_i p_i^2) + 0.21 * 1_{m=2}
    Equals 0.0 on pure resolved beliefs [1, 0, 0], rises strictly with Gini/Tsallis-2
    impurity, and equals 0.96 on a binary tie [0.5, 0.5, 0.0] with m=2.
    """
    if isinstance(probs, Tensor):
        vals = [max(0.0, float(v)) for v in probs.detach().reshape(-1).to(dtype=torch.float64).tolist()]
    else:
        vals = [max(0.0, float(v)) for v in probs]
    if not vals:
        return 0.0
    total = sum(vals)
    if total > 0.0:
        normed = [v / total for v in vals]
    else:
        normed = [0.0 for _ in vals]
    sum_sq = sum(v * v for v in normed)
    if tie2 is None:
        s_vals = sorted(normed, reverse=True)
        tol = float(tie_tol)
        is_tie2 = (
            len(s_vals) >= 2
            and s_vals[1] > tol
            and abs(s_vals[0] - s_vals[1]) <= tol
            and (len(s_vals) < 3 or (s_vals[1] - s_vals[2]) > tol)
        )
    else:
        is_tie2 = bool(tie2)
    return float(1.5 * (1.0 - sum_sq) + (0.21 if is_tie2 else 0.0))


__all__ = [
    "GENESIS_HASH",
    "RecordType",
    "EpistemicQuestion",
    "EvidenceRecord",
    "EvidenceLedger",
    "compute_astra_epistemic_debt",
    "mean_centered_unembed_project",
    "dehaene_j_space_cone_triad",
    "reward_orthogonal_witness_lock",
    "WitnessLeverPoint",
    "steiner_witness_lever_residual",
    "compute_prior_likelihood_surprise",
]


def compute_prior_likelihood_surprise(
    log_prior_pt: Tensor | Sequence[float] | float,
    log_posterior_qt: Tensor | Sequence[float] | float,
) -> Dict[str, object]:
    """Recover exact sensory surprise d_t = q_t - p_t from pre-tick log-prior p_t & posterior q_t.

    Resolves COLLAPSE-IDENTIFIABILITY-001 non-identifiability where distinct (p, d) pairs
    (e.g. (3, -1) and (1, +1)) overwrite into the identical collapsed posterior q = 2.
    """
    pt = torch.as_tensor(log_prior_pt, dtype=torch.float64).detach()
    qt = torch.as_tensor(log_posterior_qt, dtype=torch.float64).detach()
    if pt.shape != qt.shape:
        raise ValueError(f"Shape mismatch: log_prior_pt {tuple(pt.shape)} != log_posterior_qt {tuple(qt.shape)}")
    surp = qt - pt
    return {
        "log_prior_pt": pt,
        "log_posterior_qt": qt,
        "sensory_surprise": surp,
        "l2_surprise": float(surp.reshape(-1).norm().item()),
        "signed_mean_surprise": float(surp.mean().item()),
    }
