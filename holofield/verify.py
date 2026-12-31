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
"""Verification, anti-vacuity, conformal surprise gating & mutation testing (OpenStriker pattern)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
from torch import Tensor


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


SHEAF_SOURCES: Tuple[str, ...] = (
    "SELF_PERCEPT",
    "PARTNER_TESTIMONY",
    "HUMAN_TEACHER",
    "LLM_PROPOSAL",
    "HOLON_MEMORY",
)

_DEFAULT_SHEAF_RELIABILITIES: Dict[str, float] = {
    "SELF_PERCEPT": 1.00,
    "HOLON_MEMORY": 0.90,
    "PARTNER_TESTIMONY": 0.80,
    "HUMAN_TEACHER": 0.80,
    "LLM_PROPOSAL": 0.65,
}


@dataclass
class SheafEpistemicArbitrator:
    """5-node cellular sheaf disagreement energy, outlier attribution & temperature cooling.

    Nodes: (SELF_PERCEPT, PARTNER_TESTIMONY, HUMAN_TEACHER, LLM_PROPOSAL, HOLON_MEMORY).
    Each node holds a proposition stalk [door_color, door_lock, go_danger_claim] in [-1, 1]^3
    (0.0 = unasserted):
      - door_color:      -1.0 = red,     +1.0 = blue
      - door_lock:       -1.0 = open,    +1.0 = locked
      - go_danger_claim: -1.0 = avoid,   +1.0 = lure into danger
    """

    outlier_energy_thresh: float = 1.10
    outlier_ratio_thresh: float = 1.35
    temp_alpha: float = 0.45
    temp_deadzone: float = 0.15
    min_temp: float = 0.25

    def actuated_temperature(self, base_temp: float, energy: float) -> float:
        """Continuously damp exploration/sampling temperature under sheaf tension."""
        scale = math.exp(-self.temp_alpha * max(0.0, float(energy) - self.temp_deadzone))
        return max(self.min_temp, float(base_temp) * scale)

    @staticmethod
    def cat0_quad_defect(
        d_ab_sq: float,
        d_bc_sq: float,
        d_cd_sq: float,
        d_da_sq: float,
        d_ac_sq: float,
        d_bd_sq: float,
    ) -> float:
        """Reshetnyak CAT(0) 4-point quadrilateral defect (6 adds/subs, 0 SFUs).

        In any CAT(0) (non-positively curved) belief space:
            d(A,C)^2 + d(B,D)^2 <= d(A,B)^2 + d(B,C)^2 + d(C,D)^2 + d(D,A)^2.
        A strictly positive return value detects deceptive 4-party contradictions
        invisible to pairwise and 3-party triangle checks.
        """
        return float((d_ac_sq + d_bd_sq) - (d_ab_sq + d_bc_sq + d_cd_sq + d_da_sq))

    @staticmethod
    def su2_plaquette_holonomy_defect(
        u_ab: Tensor,
        u_bc: Tensor,
        u_cd: Tensor,
        u_da: Tensor,
    ) -> float:
        """4-cycle SU(2) plaquette holonomy defect 1 - Re(U_da U_cd U_bc U_ab).

        Detects both non-trivial holonomy and 2*pi spinor sign flips (U_loop = -I -> defect=2.0)
        invisible to SO(3) Hopf projections.
        """
        from holofield.spinor_math import quat_mul

        u_loop = quat_mul(u_da, quat_mul(u_cd, quat_mul(u_bc, u_ab)))
        return float((1.0 - u_loop[..., 0]).mean().item())

    def evaluate_4cycle_sheaf(
        self,
        spinors_4: Sequence[Tensor],
        transports_4: Optional[Sequence[Tensor]] = None,
        cat0_tol: float = 1e-6,
        holonomy_tol: float = 0.05,
    ) -> Dict[str, object]:
        """Evaluate CAT(0) Reshetnyak 4-point defect & optional SU(2) plaquette holonomy."""
        if len(spinors_4) != 4:
            raise ValueError(f"Expected 4 spinors for 4-cycle sheaf check, got {len(spinors_4)}")
        a, b, c, d = (s.detach().float() for s in spinors_4)

        def _sq_dist(x: Tensor, y: Tensor) -> float:
            diff = x - y
            return float((diff * diff).sum(dim=-1).mean().item())

        defect = self.cat0_quad_defect(
            _sq_dist(a, b),
            _sq_dist(b, c),
            _sq_dist(c, d),
            _sq_dist(d, a),
            _sq_dist(a, c),
            _sq_dist(b, d),
        )
        hol_defect = 0.0
        if transports_4 is not None:
            if len(transports_4) != 4:
                raise ValueError(f"Expected 4 SU(2) edge transports, got {len(transports_4)}")
            hol_defect = self.su2_plaquette_holonomy_defect(
                transports_4[0], transports_4[1], transports_4[2], transports_4[3]
            )
        violation = (defect > cat0_tol) or (hol_defect > holonomy_tol)
        return {
            "cat0_defect": round(defect, 6),
            "holonomy_defect": round(hol_defect, 6),
            "violation": bool(violation),
            "temp_scale": round(self.actuated_temperature(1.0, max(0.0, defect) + max(0.0, hol_defect)), 4),
        }

    @staticmethod
    def encode_tokens_stalk(tokens: Sequence[str]) -> List[float]:
        """Encode Micro-English tokens into a 3D proposition stalk (0.0 = unasserted)."""
        toks = [t.strip(".,!?").lower() for t in tokens if t.strip(".,!?")]
        door_color = 0.0
        door_lock = 0.0
        go_danger = 0.0
        has_door_ctx = any(w in toks for w in ("door", "open", "locked"))
        if has_door_ctx:
            if "red" in toks and "blue" not in toks:
                door_color = -1.0
            elif "blue" in toks and "red" not in toks:
                door_color = 1.0
            if "open" in toks and "locked" not in toks:
                door_lock = -1.0
            elif "locked" in toks and "open" not in toks:
                door_lock = 1.0
        if "danger" in toks:
            go_danger = -1.0 if "no" in toks else 1.0
        return [door_color, door_lock, go_danger]

    def evaluate(
        self,
        stalks: Dict[str, Sequence[float]],
        reliabilities: Optional[Dict[str, float]] = None,
        mask_zeros: bool = True,
    ) -> Dict[str, object]:
        """Compute coboundary energy, per-node frustration, outlier source & temp scale."""
        nodes = [n for n in stalks.keys() if len(stalks[n]) > 0]
        if not nodes:
            return {"energy": 0.0, "node_frustration": {}, "outlier": "NONE", "temp_scale": 1.0}
        dim = len(stalks[nodes[0]])
        for n in nodes[1:]:
            if len(stalks[n]) != dim:
                raise ValueError(f"Sheaf stalk dim mismatch on node '{n}': {len(stalks[n])} != {dim}")
        rel_map = {**_DEFAULT_SHEAF_RELIABILITIES, **(reliabilities or {})}
        node_frust: Dict[str, float] = {n: 0.0 for n in nodes}
        if len(nodes) < 2:
            return {"energy": 0.0, "node_frustration": node_frust, "outlier": "NONE", "temp_scale": 1.0}

        energy = 0.0
        for i in range(len(nodes)):
            u = nodes[i]
            xu = stalks[u]
            ru = max(0.05, float(rel_map.get(u, 0.70)))
            for j in range(i + 1, len(nodes)):
                v = nodes[j]
                xv = stalks[v]
                rv = max(0.05, float(rel_map.get(v, 0.70)))
                sq = 0.0
                for k in range(dim):
                    a = float(xu[k])
                    b = float(xv[k])
                    if mask_zeros and (abs(a) <= 1e-9 or abs(b) <= 1e-9):
                        continue
                    diff = a - b
                    sq += diff * diff
                if sq > 0.0:
                    energy += ru * rv * sq
                    node_frust[u] += rv * sq
                    node_frust[v] += ru * sq

        ranked = sorted(node_frust.items(), key=lambda kv: kv[1], reverse=True)
        top_node, top_val = ranked[0]
        second_val = ranked[1][1] if len(ranked) > 1 else 0.0
        outlier = "NONE"
        if energy >= self.outlier_energy_thresh and (
            second_val <= 1e-9 or top_val >= self.outlier_ratio_thresh * second_val
        ):
            outlier = top_node
        temp_scale = self.actuated_temperature(1.0, energy)
        return {
            "energy": round(energy, 4),
            "node_frustration": {k: round(v, 4) for k, v in node_frust.items()},
            "outlier": outlier,
            "temp_scale": round(temp_scale, 4),
        }

    def evaluate_agent_claim(
        self,
        agent: object,
        candidate_source: str,
        tokens: Sequence[str],
        candidate_reliability: float = 0.65,
    ) -> Dict[str, object]:
        """Build 5-node sheaf from agent beliefs, Holon memory, and candidate claim."""
        cand_stalk = self.encode_tokens_stalk(tokens)
        stalks: Dict[str, Sequence[float]] = {candidate_source: cand_stalk}
        reliabilities: Dict[str, float] = {candidate_source: float(candidate_reliability)}

        belief = getattr(agent, "belief", None)
        entities = getattr(belief, "entities", {}) if belief is not None else {}
        danger_nogo = getattr(agent, "danger_nogo", {})

        # Helper to extract door stalk from matching entity belief provenance
        def _door_stalk_for_sources(srcs: Set[str], max_unc: float) -> List[float]:
            c_val = 0.0
            l_val = 0.0
            for dname in ("door", "west_door", "east_door"):
                eb = entities.get(dname)
                if eb is None:
                    continue
                if getattr(eb, "last_src", "") in srcs and float(getattr(eb, "uncertainty", 1.0)) <= max_unc:
                    col = getattr(eb, "color", "")
                    if col == "red":
                        c_val = -1.0
                    elif col == "blue":
                        c_val = 1.0
                    l_val = 1.0 if bool(getattr(eb, "locked", True)) else -1.0
                    break
            return [c_val, l_val, 0.0]

        if candidate_source != "SELF_PERCEPT":
            sp = _door_stalk_for_sources({"SELF_PERCEPT"}, max_unc=0.45)
            sp[2] = -1.0  # Innate D2 hazard avoidance prior
            if any(abs(v) > 1e-9 for v in sp):
                stalks["SELF_PERCEPT"] = sp
                reliabilities["SELF_PERCEPT"] = 1.0

        if candidate_source != "PARTNER_TESTIMONY":
            pt_override = getattr(agent, "_partner_claim_stalk", None)
            if isinstance(pt_override, (list, tuple)) and len(pt_override) == 3:
                pt = [float(x) for x in pt_override]
            else:
                pt = _door_stalk_for_sources({"PARTNER_TESTIMONY"}, max_unc=0.65)
            if any(abs(v) > 1e-9 for v in pt):
                stalks["PARTNER_TESTIMONY"] = pt
                rel_obj = getattr(agent, "reliability", None)
                reliabilities["PARTNER_TESTIMONY"] = float(getattr(rel_obj, "reliability", 0.80))

        if candidate_source != "HUMAN_TEACHER":
            ht_override = getattr(agent, "_human_claim_stalk", None)
            if isinstance(ht_override, (list, tuple)) and len(ht_override) == 3:
                ht = [float(x) for x in ht_override]
            else:
                ht = _door_stalk_for_sources({"HUMAN_DIRECTIVE", "HUMAN_TEACHER"}, max_unc=0.75)
            if any(abs(v) > 1e-9 for v in ht):
                stalks["HUMAN_TEACHER"] = ht
                h_rel = getattr(agent, "human_reliability", None)
                reliabilities["HUMAN_TEACHER"] = float(getattr(h_rel, "reliability", 0.80))

        if candidate_source != "HOLON_MEMORY":
            hm = _door_stalk_for_sources({"SELF_PERCEPT", "HOLON_MEMORY"}, max_unc=0.35)
            hm_override = getattr(agent, "_holon_claim_stalk", None)
            if isinstance(hm_override, (list, tuple)) and len(hm_override) == 3:
                hm = [float(x) for x in hm_override]
            brain = getattr(agent, "brain", None)
            holons = getattr(brain, "holons", {}) if brain is not None else {}
            sub_h = holons.get("SubcorticalHolon")
            if danger_nogo or (sub_h is not None and sub_h.protected_rank() > 0):
                hm[2] = -1.0
            if any(abs(v) > 1e-9 for v in hm):
                stalks["HOLON_MEMORY"] = hm
                reliabilities["HOLON_MEMORY"] = 0.90

        report = self.evaluate(stalks, reliabilities=reliabilities, mask_zeros=True)
        report["active_nodes"] = list(stalks.keys())
        report["is_outlier"] = bool(report["outlier"] == candidate_source)
        return report


@dataclass
class ParietalReachabilityVerifier:
    """Tiny < 1 KiB deterministic integer BFS reachability & count verifier (0 VRAM)."""

    @staticmethod
    def can_step_cell(
        gx0: int,
        gy0: int,
        gx1: int,
        gy1: int,
        *,
        width: int,
        height: int,
        wall_y: float,
        wall_x: Optional[float],
        h_gaps: Sequence[Tuple[float, float]],
        v_gaps: Sequence[Tuple[float, float]],
        door_locked: bool,
        gates_locked: bool,
        blocked_cells: Set[Tuple[int, int]],
    ) -> bool:
        if not (0 <= gx1 < width and 0 <= gy1 < height):
            return False
        if (gx1, gy1) in blocked_cells:
            return False
        cx0, cy0 = gx0 + 0.5, gy0 + 0.5
        cx1, cy1 = gx1 + 0.5, gy1 + 0.5
        crossing_h = (cy0 < wall_y <= cy1) or (cy1 <= wall_y < cy0)
        in_h_gap = any(g0 <= cx1 <= g1 for g0, g1 in h_gaps)
        if crossing_h and (door_locked or not in_h_gap):
            return False
        if wall_x is not None:
            crossing_v = (cx0 < wall_x <= cx1) or (cx1 <= wall_x < cx0)
            in_v_gap = any(g0 <= cy1 <= g1 for g0, g1 in v_gaps)
            if crossing_v and (gates_locked or not in_v_gap):
                return False
        return True

    def reachable_distances(
        self,
        start_pos: Sequence[float],
        world: object,
        blocked_hazards: Optional[Set[Tuple[int, int]]] = None,
    ) -> Dict[Tuple[int, int], int]:
        width = int(getattr(world, "width", 8))
        height = int(getattr(world, "height", 6))
        wall_y = float(getattr(world, "wall_y", 2.0))
        wall_x = getattr(world, "wall_x", None)
        wall_x_f = float(wall_x) if wall_x is not None else None
        h_gaps = tuple(getattr(world, "h_gaps", ()))
        v_gaps = tuple(getattr(world, "v_gaps", ()))
        objects = getattr(world, "objects", ())
        door_locked = any(bool(getattr(o, "locked", False)) for o in objects if getattr(o, "kind", "") == "door")
        gates_locked = bool(getattr(world, "gates_locked", False))

        sx = min(width - 1, max(0, int(float(start_pos[0]))))
        sy = min(height - 1, max(0, int(float(start_pos[1]))))
        blocked: Set[Tuple[int, int]] = set(blocked_hazards or ())
        blocked.discard((sx, sy))

        dist_map: Dict[Tuple[int, int], int] = {(sx, sy): 0}
        q: deque[Tuple[int, int]] = deque([(sx, sy)])
        while q:
            cx, cy = q.popleft()
            cd = dist_map[(cx, cy)]
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = cx + dx, cy + dy
                if (nx, ny) in dist_map:
                    continue
                if self.can_step_cell(
                    cx,
                    cy,
                    nx,
                    ny,
                    width=width,
                    height=height,
                    wall_y=wall_y,
                    wall_x=wall_x_f,
                    h_gaps=h_gaps,
                    v_gaps=v_gaps,
                    door_locked=door_locked,
                    gates_locked=gates_locked,
                    blocked_cells=blocked,
                ):
                    dist_map[(nx, ny)] = cd + 1
                    q.append((nx, ny))
        return dist_map

    def verify_hint_tokens(
        self,
        agent: object,
        world: object,
        tokens: Sequence[str],
    ) -> Dict[str, object]:
        """Deterministically falsify physically unreachable locomotion or impossible give hints."""
        toks = [t.strip(".,!?").lower() for t in tokens if t.strip(".,!?")]
        brain = getattr(agent, "brain", None)
        start_pos = getattr(brain, "position", (0.5, 0.5)) if brain is not None else (0.5, 0.5)
        danger_nogo = getattr(agent, "danger_nogo", {})
        blocked = {tuple(pos) for pos, pen in danger_nogo.items() if float(pen) >= 0.5}
        dist_map = self.reachable_distances(start_pos, world, blocked_hazards=blocked)
        objects = list(getattr(world, "objects", ()))

        reachable_counts: Dict[str, int] = {"food": 0, "drink": 0, "key": 0, "switch": 0}
        for o in objects:
            okind = str(getattr(o, "kind", ""))
            if okind in reachable_counts and tuple(getattr(o, "pos", (-1, -1))) in dist_map:
                reachable_counts[okind] += 1

        # Held-item count invariant on "give food/drink"
        belief = getattr(agent, "belief", None)
        held = getattr(belief, "held_item", None) if belief is not None else None
        if "give" in toks and ("food" in toks or "drink" in toks):
            req = "food" if "food" in toks else "drink"
            if held != req:
                return {
                    "ok": False,
                    "reason": "MISSING_HELD_ITEM",
                    "target_kind": req,
                    "min_steps": None,
                    "reachable_counts": reachable_counts,
                }

        # Direct locomotion reachability invariant strictly when "go" is present
        target_kind = ""
        matches: List[object] = []
        if "go" in toks:
            if "food" in toks:
                target_kind = "food"
                matches = [o for o in objects if getattr(o, "kind", "") == "food"]
            elif "drink" in toks:
                target_kind = "drink"
                matches = [o for o in objects if getattr(o, "kind", "") == "drink"]
            elif "press" in toks:
                target_kind = "switch"
                matches = [o for o in objects if getattr(o, "kind", "") == "switch"]
            elif "key" in toks:
                target_kind = "key"
                has_r = "red" in toks
                has_b = "blue" in toks
                matches = [
                    o
                    for o in objects
                    if getattr(o, "kind", "") == "key"
                    and (
                        (not has_r and not has_b)
                        or (has_r and getattr(o, "color", "") == "red")
                        or (has_b and getattr(o, "color", "") == "blue")
                    )
                ]

        best_steps: Optional[int] = None
        if matches:
            for o in matches:
                op = tuple(getattr(o, "pos", (-1, -1)))
                if op in dist_map:
                    st = dist_map[op]
                    if best_steps is None or st < best_steps:
                        best_steps = st
            if best_steps is None:
                return {
                    "ok": False,
                    "reason": "PARIETAL_UNREACHABLE",
                    "target_kind": target_kind,
                    "min_steps": None,
                    "reachable_counts": reachable_counts,
                }

        return {
            "ok": True,
            "reason": "OK",
            "target_kind": target_kind,
            "min_steps": best_steps,
            "reachable_counts": reachable_counts,
        }


LOCKED_EVAL_SEEDS_10: Tuple[int, ...] = (
    202601,
    203610,
    204619,
    205628,
    206637,
    207646,
    208655,
    209664,
    210673,
    211682,
)


def holm_bonferroni(p_values: Sequence[float], alpha: float = 0.05) -> List[bool]:
    """Holm-Bonferroni step-down family-wise error control (returns reject flags)."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda kv: kv[1])
    rejected = [False] * m
    for rank, (orig_idx, pval) in enumerate(indexed):
        if pval <= alpha / float(m - rank):
            rejected[orig_idx] = True
        else:
            break
    return rejected


def _interquartile_mean(vals: np.ndarray) -> float:
    flat = np.sort(np.asarray(vals, dtype=np.float64).ravel())
    n = flat.size
    if n == 0:
        return 0.0
    if n < 4:
        return float(np.mean(flat))
    lo = int(np.floor(0.25 * n))
    hi = int(np.ceil(0.75 * n))
    return float(np.mean(flat[lo:hi]))


def _mann_whitney_poi(a_row: np.ndarray, b_row: np.ndarray) -> float:
    """P(A > B) + 0.5 * P(A == B) via vectorized pairwise comparison."""
    a = np.asarray(a_row, dtype=np.float64)[:, None]
    b = np.asarray(b_row, dtype=np.float64)[None, :]
    return float(np.mean((a > b) + 0.5 * (a == b)))


def rliable_iqm_poi_bootstrap(
    scores_a: Sequence[Sequence[float]] | np.ndarray,
    scores_b: Sequence[Sequence[float]] | np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 202601,
    alpha: float = 0.05,
) -> Dict[str, object]:
    """Pure-NumPy rliable IQM, Mann-Whitney PoI, Cliff's delta & stratified bootstrap CI.

    Inputs have shape (n_tasks, n_seeds). Positive delta favors arm A over arm B.
    """
    a = np.atleast_2d(np.asarray(scores_a, dtype=np.float64))
    b = np.atleast_2d(np.asarray(scores_b, dtype=np.float64))
    if a.shape != b.shape or a.size == 0:
        raise ValueError(f"Expected matching non-empty (n_tasks, n_seeds) arrays, got {a.shape} vs {b.shape}")
    n_tasks, n_seeds = a.shape
    rng = np.random.default_rng(int(seed))

    iqm_a = _interquartile_mean(a)
    iqm_b = _interquartile_mean(b)
    poi = float(np.mean([_mann_whitney_poi(a[t], b[t]) for t in range(n_tasks)]))
    delta = 2.0 * poi - 1.0

    boot_iqm_diff = np.empty(int(n_boot), dtype=np.float64)
    boot_poi = np.empty(int(n_boot), dtype=np.float64)
    for bi in range(int(n_boot)):
        idx_a = rng.integers(0, n_seeds, size=(n_tasks, n_seeds))
        idx_b = rng.integers(0, n_seeds, size=(n_tasks, n_seeds))
        ba = np.take_along_axis(a, idx_a, axis=1)
        bb = np.take_along_axis(b, idx_b, axis=1)
        boot_iqm_diff[bi] = _interquartile_mean(ba) - _interquartile_mean(bb)
        boot_poi[bi] = float(np.mean([_mann_whitney_poi(ba[t], bb[t]) for t in range(n_tasks)]))

    lo_q = 100.0 * (alpha / 2.0)
    hi_q = 100.0 * (1.0 - alpha / 2.0)
    ci_diff = (float(np.percentile(boot_iqm_diff, lo_q)), float(np.percentile(boot_iqm_diff, hi_q)))
    ci_poi = (float(np.percentile(boot_poi, lo_q)), float(np.percentile(boot_poi, hi_q)))
    return {
        "iqm_a": iqm_a,
        "iqm_b": iqm_b,
        "iqm_diff": iqm_a - iqm_b,
        "iqm_diff_ci": ci_diff,
        "poi": poi,
        "poi_ci": ci_poi,
        "cliffs_delta": delta,
        "significant_improvement": bool(ci_poi[0] > 0.50),
        "n_tasks": int(n_tasks),
        "n_seeds": int(n_seeds),
        "n_boot": int(n_boot),
    }


def assert_arm_symmetry(
    spec_a: Dict[str, object],
    spec_b: Dict[str, object],
    *,
    max_param_rel_diff: float = 0.05,
) -> None:
    """Enforce matched-parameter, matched-augmentation, and CUDA-Graph symmetry across A/B arms."""
    pa = float(spec_a["params"])  # type: ignore[arg-type]
    pb = float(spec_b["params"])  # type: ignore[arg-type]
    rel = abs(pa - pb) / max(1.0, max(pa, pb))
    if rel > float(max_param_rel_diff):
        raise ValueError(f"Asymmetric parameter counts: {int(pa)} vs {int(pb)} (rel={rel:.3f} > {max_param_rel_diff:.3f})")
    for key in ("aug", "cuda_graph", "steps", "batch_size", "loss_heads"):
        if key in spec_a and key in spec_b and spec_a[key] != spec_b[key]:
            raise ValueError(f"Asymmetric A/B arm field '{key}': {spec_a[key]!r} != {spec_b[key]!r}")


class StrictPixelProxy:
    """Runtime proxy blocking any symbolic/oracle environment leak into pixel-only agents."""

    _DEFAULT_ALLOWED: Tuple[str, ...] = (
        "render_binocular",
        "render_binocular_eye_views",
        "drives",
        "step",
        "reset",
        "homeostatic_drives",
        "proprio_vel_3d",
    )

    def __init__(self, env: object, allowed_attrs: Optional[Sequence[str]] = None) -> None:
        object.__setattr__(self, "_env", env)
        object.__setattr__(self, "_allowed", frozenset(allowed_attrs or self._DEFAULT_ALLOWED))

    def __getattr__(self, name: str) -> object:
        allowed: frozenset[str] = object.__getattribute__(self, "_allowed")
        if name not in allowed:
            raise RuntimeError(f"StrictPixelProxy blocked forbidden oracle attribute access: '{name}'")
        env = object.__getattribute__(self, "_env")
        return getattr(env, name)

    def __setattr__(self, name: str, value: object) -> None:
        raise RuntimeError(f"StrictPixelProxy is read-only; cannot set '{name}'")


class CleverHansAuditor:
    """Zero-retrain counterfactual shortcut detector for binocular vision models."""

    @staticmethod
    @torch.no_grad()
    def probe_blindfold(model: object, eye_shape: Tuple[int, int, int, int]) -> Dict[str, float]:
        """Run all-zero eyes through model and report max probability & logit norm."""
        dev = next(model.parameters()).device  # type: ignore[attr-defined]
        zeros = torch.zeros(eye_shape, device=dev, dtype=torch.float32)
        out = model(zeros, zeros)  # type: ignore[operator]
        probs = torch.sigmoid(out["logits"].float())
        return {
            "max_prob": float(probs.max().item()),
            "mean_prob": float(probs.mean().item()),
            "logit_rms": float(out["logits"].float().pow(2).mean().sqrt().item()),
        }

    @staticmethod
    @torch.no_grad()
    def probe_chromatic_shift(
        model: object,
        eye_l: Tensor,
        eye_r: Tensor,
        rgb_gain: Tuple[float, float, float] = (1.28, 1.00, 0.72),
    ) -> Dict[str, float]:
        """Simulate warm/cool illuminant diagonal shift (Von Kries test)."""
        g = torch.tensor(rgb_gain, device=eye_l.device, dtype=eye_l.dtype).view(1, 1, 1, 3)
        base = model(eye_l, eye_r)  # type: ignore[operator]
        shift = model((eye_l * g).clamp(0.0, 1.0), (eye_r * g).clamp(0.0, 1.0))  # type: ignore[operator]
        b_pred = (base["logits"] > 0).float()
        s_pred = (shift["logits"] > 0).float()
        return {
            "pred_agreement": float((b_pred == s_pred).float().mean().item()),
            "mean_abs_logit_delta": float((shift["logits"] - base["logits"]).abs().mean().item()),
            "bearing_mae": float((shift["bearing_xy"] - base["bearing_xy"]).abs().mean().item()),
        }

    @staticmethod
    @torch.no_grad()
    def probe_bg_swap(
        model: object,
        eye_l: Tensor,
        eye_r: Tensor,
        bg_mask: Tensor,
        new_bg_rgb: Tuple[float, float, float] = (0.28, 0.24, 0.30),
    ) -> Dict[str, float]:
        """Replace background pixels while preserving foreground objects identically."""
        bg_col = torch.tensor(new_bg_rgb, device=eye_l.device, dtype=eye_l.dtype).view(1, 1, 1, 3)
        m = bg_mask.to(device=eye_l.device, dtype=eye_l.dtype)
        if m.ndim == 3:
            m = m.unsqueeze(-1)
        el_sw = torch.where(m > 0.5, bg_col.expand_as(eye_l), eye_l)
        er_sw = torch.where(m > 0.5, bg_col.expand_as(eye_r), eye_r)
        base = model(eye_l, eye_r)  # type: ignore[operator]
        sw = model(el_sw, er_sw)  # type: ignore[operator]
        b_pred = (base["logits"] > 0).float()
        s_pred = (sw["logits"] > 0).float()
        return {
            "pred_agreement": float((b_pred == s_pred).float().mean().item()),
            "bearing_mae": float((sw["bearing_xy"] - base["bearing_xy"]).abs().mean().item()),
        }

    @staticmethod
    @torch.no_grad()
    def probe_target_mask(
        model: object,
        eye_l: Tensor,
        eye_r: Tensor,
        target_mask_l: Tensor,
        target_mask_r: Tensor,
        class_idx: int,
        fill_rgb: Tuple[float, float, float] = (0.08, 0.10, 0.13),
    ) -> Dict[str, float]:
        """Erase only target pixels; true detector probability MUST drop sharply."""
        fill = torch.tensor(fill_rgb, device=eye_l.device, dtype=eye_l.dtype).view(1, 1, 1, 3)
        ml = target_mask_l.to(device=eye_l.device, dtype=eye_l.dtype)
        mr = target_mask_r.to(device=eye_r.device, dtype=eye_r.dtype)
        if ml.ndim == 3:
            ml = ml.unsqueeze(-1)
        if mr.ndim == 3:
            mr = mr.unsqueeze(-1)
        base = model(eye_l, eye_r)  # type: ignore[operator]
        masked = model(torch.where(ml > 0.5, fill.expand_as(eye_l), eye_l), torch.where(mr > 0.5, fill.expand_as(eye_r), eye_r))  # type: ignore[operator]
        p_before = float(torch.sigmoid(base["logits"][:, class_idx]).mean().item())
        p_after = float(torch.sigmoid(masked["logits"][:, class_idx]).mean().item())
        return {
            "prob_before": p_before,
            "prob_after": p_after,
            "prob_drop": p_before - p_after,
        }

    @staticmethod
    @torch.no_grad()
    def probe_stereo_swap(model: object, eye_l: Tensor, eye_r: Tensor) -> Dict[str, float]:
        """Swap (eye_L, eye_R) and verify binocular disparity sign/vector flips."""
        base = model(eye_l, eye_r)  # type: ignore[operator]
        swap = model(eye_r, eye_l)  # type: ignore[operator]
        sv_b = base.get("stereo_vec")
        sv_s = swap.get("stereo_vec")
        if sv_b is None or sv_s is None:
            return {"has_stereo_vec": 0.0, "anti_sym_err": 0.0}
        # Exact antisymmetry: s_L x s_R == -(s_R x s_L)
        return {
            "has_stereo_vec": 1.0,
            "anti_sym_err": float((sv_b + sv_s).abs().max().item()),
        }


DEFAULT_LEAN_DIR: Path = Path(__file__).resolve().parent.parent / "lean" / "HolofieldInvariants"

BANNED_LEAN_TOKENS: Tuple[str, ...] = (
    "sorry",
    "admit",
    "axiom",
    "unsafe",
    "extern",
    "implemented_by",
    "native_decide",
    "bv_decide",
    "csimp",
    "opaque",
    "elab",
    "macro",
    "macro_rules",
    "syntax",
    "set_option",
    "partial",
    "initialize",
    "builtin_initialize",
)

BANNED_LEAN_PATTERNS: Tuple[Tuple[str, str], ...] = (
    ("local instance", r"\blocal\s+instance\b"),
    ("attribute [instance]", r"\battribute\s*\[\s*[^\]]*\binstance\b[^\]]*\]"),
    ("#eval", r"(?<![A-Za-z0-9_'])#eval\b"),
    ("import Lean", r"\bimport\s+Lean\b"),
)

ALLOWED_LEAN_AXIOMS: frozenset[str] = frozenset({"propext", "Quot.sound", "Classical.choice"})


def strip_lean_comments(txt: str) -> str:
    """Strip nested Lean 4 block comments (`/- ... -/`) and line comments (`-- ...`).

    Tracks double-quoted string literals (with backslash escapes) when outside comments
    so tokens like `"-- \\" /- "` cannot bypass comment stripping.
    Raises ValueError on unclosed string literals or unclosed nested block comments.
    """
    out: List[str] = []
    i = 0
    n = len(txt)
    depth = 0
    in_str = False
    while i < n:
        if in_str:
            ch = txt[i]
            if ch == "\\" and i + 1 < n:
                out.append(txt[i : i + 2])
                i += 2
                continue
            if ch == '"':
                in_str = False
            out.append(ch)
            i += 1
            continue
        ch2 = txt[i : i + 2]
        if depth == 0 and txt[i] == '"':
            in_str = True
            out.append('"')
            i += 1
        elif ch2 == "/-":
            depth += 1
            i += 2
        elif ch2 == "-/" and depth > 0:
            depth -= 1
            i += 2
            if depth == 0:
                out.append(" ")
        elif depth == 0 and ch2 == "--":
            j = txt.find("\n", i)
            i = n if j == -1 else j
        elif depth == 0:
            out.append(txt[i])
            i += 1
        else:
            if txt[i] == "\n":
                out.append("\n")
            i += 1
    if in_str:
        raise ValueError("unclosed string literal")
    if depth != 0:
        raise ValueError("unclosed nested block comment '/-'")
    return "".join(out)


def find_lake() -> str | None:
    """Locate Lean's `lake` binary on PATH or `~/.elan/bin/lake`."""
    found = shutil.which("lake")
    if found:
        return found
    elan_lake = Path.home() / ".elan" / "bin" / "lake"
    return str(elan_lake) if elan_lake.exists() else None


def _extract_lakefile_roots(target_dir: Path) -> List[str]:
    lf = target_dir / "lakefile.lean"
    if not lf.exists():
        return []
    code = strip_lean_comments(lf.read_text(encoding="utf-8"))
    m = re.search(r"roots\s*:=\s*#\[([^\]]*)\]", code, flags=re.DOTALL)
    if not m:
        return []
    return re.findall(r"`([A-Za-z0-9_]+)", m.group(1))


def verify_clean_axioms(lean_dir: str | Path | None = None) -> Dict[str, object]:
    """Run live `#print axioms` on every locked theorem via `lake env lean --stdin`."""
    target_dir = DEFAULT_LEAN_DIR if lean_dir is None else Path(lean_dir)
    lake = find_lake()
    if lake is None:
        return {"ok": False, "reason": "lake not installed"}
    lock_path = target_dir / "SPEC_LOCK.json"
    if not lock_path.exists():
        return {"ok": False, "reason": "SPEC_LOCK.json missing"}
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    theorems_map = lock.get("theorems", {})
    lines: List[str] = []
    expected_count = 0
    for fname in sorted(theorems_map.keys()):
        mod = fname.replace(".lean", "")
        lines.append(f"import {mod}")
    for fname in sorted(theorems_map.keys()):
        mod = fname.replace(".lean", "")
        for tname in theorems_map[fname]:
            lines.append(f"#print axioms Holofield.{mod}.{tname}")
            expected_count += 1
    env = {**os.environ, "PATH": f"{Path(lake).parent}:{os.environ.get('PATH', '')}"}
    proc = subprocess.run(
        [lake, "env", "lean", "--stdin"],
        cwd=str(target_dir),
        env=env,
        input="\n".join(lines) + "\n",
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return {
            "ok": False,
            "reason": "axiom audit failed",
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        }
    merged_lines: List[str] = []
    for raw in proc.stdout.splitlines():
        s = raw.strip()
        if not s:
            continue
        if merged_lines and not s.startswith("'"):
            merged_lines[-1] = merged_lines[-1] + " " + s
        else:
            merged_lines.append(s)
    bad: List[Dict[str, object]] = []
    seen = 0
    for line in merged_lines:
        m_dep = re.match(r"'([^']+)'\s+depends on axioms:\s*\[([^\]]*)\]", line)
        m_none = re.match(r"'([^']+)'\s+does not depend on any axioms", line)
        if m_dep:
            seen += 1
            ax = [a.strip() for a in m_dep.group(2).split(",") if a.strip()]
            disallowed = [a for a in ax if a not in ALLOWED_LEAN_AXIOMS]
            if disallowed:
                bad.append({"theorem": m_dep.group(1), "disallowed": disallowed})
        elif m_none:
            seen += 1
    if seen != expected_count:
        return {"ok": False, "reason": f"axiom count mismatch: seen={seen} expected={expected_count}"}
    if bad:
        return {"ok": False, "reason": f"disallowed axioms detected: {bad[:5]}", "bad": bad}
    return {
        "ok": True,
        "audited_theorems": seen,
        "allowed_axioms": sorted(ALLOWED_LEAN_AXIOMS),
    }


def verify_spec_lock(
    lean_dir: str | Path | None = None,
    require_theorems: bool = True,
    require_olean: bool = False,
    audit_axioms: Optional[bool] = None,
) -> Dict[str, object]:
    """Verify Lean 4.14.0 SPEC_LOCK.json digests, construct bans, roots, .olean mtimes & axioms."""
    target_dir = DEFAULT_LEAN_DIR if lean_dir is None else Path(lean_dir)
    lock_path = target_dir / "SPEC_LOCK.json"
    if not lock_path.exists():
        return {"ok": False, "reason": "SPEC_LOCK.json missing"}
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    files_map = lock.get("files", {})
    theorems_map = lock.get("theorems", {})
    if set(files_map.keys()) != set(theorems_map.keys()):
        return {"ok": False, "reason": "files/theorems key mismatch in SPEC_LOCK.json"}

    try:
        lake_roots = _extract_lakefile_roots(target_dir)
    except ValueError as exc:
        return {"ok": False, "reason": f"invalid lakefile.lean: {exc}"}
    if not lake_roots:
        return {"ok": False, "reason": "lakefile.lean missing or defines no roots"}
    if len(lake_roots) != len(set(lake_roots)):
        return {"ok": False, "reason": "duplicate entries in lakefile.lean roots"}
    expected_roots = {fn.replace(".lean", "") for fn in files_map.keys()}
    if set(lake_roots) != expected_roots:
        return {
            "ok": False,
            "reason": f"lakefile roots mismatch: extra={sorted(set(lake_roots) - expected_roots)} missing={sorted(expected_roots - set(lake_roots))}",
        }

    meta_files = lock.get("meta_files", {})
    if not isinstance(meta_files, dict):
        return {"ok": False, "reason": "invalid meta_files in SPEC_LOCK.json"}
    for meta_name in ("lakefile.lean", "lean-toolchain"):
        if meta_name not in meta_files:
            return {"ok": False, "reason": f"missing meta_files entry for {meta_name}"}
        mp = target_dir / meta_name
        if not mp.exists():
            return {"ok": False, "reason": f"missing {meta_name}"}
        actual_meta_sha = hashlib.sha256(mp.read_bytes()).hexdigest()
        if actual_meta_sha != meta_files[meta_name]:
            return {"ok": False, "reason": f"SHA-256 mismatch on {meta_name}"}

    lf_path = target_dir / "lakefile.lean"
    try:
        lf_code = strip_lean_comments(lf_path.read_text(encoding="utf-8"))
    except ValueError as exc:
        return {"ok": False, "reason": f"{exc} in lakefile.lean"}
    for banned in BANNED_LEAN_TOKENS:
        if re.search(rf"\b{re.escape(banned)}\b", lf_code):
            return {"ok": False, "reason": f"banned construct '{banned}' in lakefile.lean"}
    for label, pat in BANNED_LEAN_PATTERNS:
        if re.search(pat, lf_code):
            return {"ok": False, "reason": f"banned construct '{label}' in lakefile.lean"}
    if re.search(r"\bmoreLeanArgs\b", lf_code):
        return {"ok": False, "reason": "banned construct 'moreLeanArgs' in lakefile.lean"}

    total_theorems = 0
    for fname, expected_sha in files_map.items():
        fp = target_dir / fname
        if not fp.exists():
            return {"ok": False, "reason": f"missing {fname}"}
        actual = hashlib.sha256(fp.read_bytes()).hexdigest()
        if actual != expected_sha:
            return {"ok": False, "reason": f"SHA-256 mismatch on {fname}"}
        txt = fp.read_text(encoding="utf-8")
        try:
            code_only = strip_lean_comments(txt)
        except ValueError as exc:
            return {"ok": False, "reason": f"{exc} in {fname}"}
        for banned in BANNED_LEAN_TOKENS:
            if re.search(rf"\b{re.escape(banned)}\b", code_only):
                return {"ok": False, "reason": f"banned construct '{banned}' in {fname}"}
        for label, pat in BANNED_LEAN_PATTERNS:
            if re.search(pat, code_only):
                return {"ok": False, "reason": f"banned construct '{label}' in {fname}"}
        if require_theorems:
            expected_thms = [str(t) for t in theorems_map.get(fname, [])]
            for tname in expected_thms:
                if not re.search(rf"\btheorem\s+{re.escape(tname)}\b", code_only):
                    return {"ok": False, "reason": f"missing theorem '{tname}' in {fname}"}
                total_theorems += 1
            public_thms = re.findall(
                r"(?m)^\s*(?:@\[[^\]]*\]\s*)*(?:protected\s+)?theorem\s+([A-Za-z0-9_']+)\b",
                code_only,
            )
            extra = sorted(set(public_thms) - set(expected_thms))
            if extra:
                return {"ok": False, "reason": f"unlocked theorem(s) {extra} in {fname}"}
        if require_olean:
            olean = target_dir / ".lake" / "build" / "lib" / fname.replace(".lean", ".olean")
            if not olean.exists():
                return {"ok": False, "reason": f"missing compiled artifact {olean.name}"}
            if olean.stat().st_mtime + 1e-3 < fp.stat().st_mtime:
                return {"ok": False, "reason": f"stale compiled artifact {olean.name}"}
    res: Dict[str, object] = {
        "ok": True,
        "files": len(files_map),
        "theorems": total_theorems,
        "lean_version": lock.get("lean_version"),
        "mathlib": bool(lock.get("mathlib", False)),
    }
    do_audit = (bool(require_olean) and find_lake() is not None) if audit_axioms is None else bool(audit_axioms)
    if do_audit:
        ax = verify_clean_axioms(lean_dir=target_dir)
        res["clean_axioms"] = bool(ax.get("ok"))
        res["audited_theorems"] = ax.get("audited_theorems", 0)
        if not ax.get("ok"):
            res["ok"] = False
            res["reason"] = ax.get("reason", "axiom audit failed")
    return res


def run_lean_lake_build(lean_dir: str | Path | None = None, audit_axioms: bool = True) -> Dict[str, object]:
    """Run offline Lean `lake build`, validate SPEC_LOCK.json + .olean mtimes, and audit axioms."""
    target_dir = DEFAULT_LEAN_DIR if lean_dir is None else Path(lean_dir)
    lake = find_lake()
    if lake is None:
        return {"ok": False, "reason": "lake not installed"}
    env = {**os.environ, "PATH": f"{Path(lake).parent}:{os.environ.get('PATH', '')}"}
    proc = subprocess.run(
        [lake, "build"],
        cwd=str(target_dir),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return {
            "ok": False,
            "reason": "lake build failed",
            "returncode": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        }
    return verify_spec_lock(
        lean_dir=target_dir,
        require_theorems=True,
        require_olean=True,
        audit_axioms=bool(audit_axioms),
    )


def prng_replacement_audit(
    w_gate: Tensor,
    w_up: Tensor,
    *,
    eval_fn: Optional[Callable[[Tensor], float]] = None,
    seed: int = 2026,
) -> Dict[str, float]:
    """Marchenko-Pastur cross-alignment & operational PRNG-replacement falsification audit.

    Demonstrates why single-matrix SVD pruning fails on orthogonalized/Muon-flattened weights:
    row-permuting W_up preserves every singular value identically while collapsing cross-matrix
    alignment W_gate^T W_up. Compares against a norm-matched Gaussian PRNG replacement control.
    """
    wg = w_gate.detach().to(dtype=torch.float64)
    wu = w_up.detach().to(dtype=torch.float64)
    if wg.ndim != 2 or wu.ndim != 2:
        raise ValueError("w_gate and w_up must be 2D matrices")

    sv_orig = torch.linalg.svdvals(wu)
    cross_orig = wg.T @ wu
    cross_fro_orig = float(torch.linalg.norm(cross_orig).item())
    is_sq = cross_orig.shape[0] == cross_orig.shape[1]
    diag_orig = float(cross_orig.diag().abs().mean().item()) if is_sq else 0.0
    trace_orig = float(torch.trace(cross_orig).abs().item()) if is_sq else 0.0

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    perm = torch.randperm(wu.shape[0], generator=gen).to(device=wu.device)
    wu_perm = wu[perm]
    sv_perm = torch.linalg.svdvals(wu_perm)
    sv_max_diff = float((sv_orig - sv_perm).abs().max().item())
    cross_perm = wg.T @ wu_perm
    cross_fro_perm = float(torch.linalg.norm(cross_perm).item())
    diag_perm = float(cross_perm.diag().abs().mean().item()) if is_sq else 0.0
    trace_perm = float(torch.trace(cross_perm).abs().item()) if is_sq else 0.0

    wu_norm = float(torch.linalg.norm(wu).item())
    prng = torch.randn(wu.shape, generator=gen, dtype=torch.float64).to(device=wu.device)
    prng = prng * (wu_norm / max(float(torch.linalg.norm(prng).item()), 1e-12))
    cross_prng = wg.T @ prng
    diag_prng = float(cross_prng.diag().abs().mean().item()) if is_sq else 0.0
    trace_prng = float(torch.trace(cross_prng).abs().item()) if is_sq else 0.0

    op_drop = 0.0
    if eval_fn is not None:
        op_drop = float(eval_fn(w_up)) - float(eval_fn(prng.to(device=w_up.device, dtype=w_up.dtype)))

    ref_align = max(diag_orig, 1e-12) if is_sq else max(cross_fro_orig, 1e-12)
    perm_align = diag_perm if is_sq else cross_fro_perm
    return {
        "sv_max_diff": sv_max_diff,
        "cross_fro_orig": cross_fro_orig,
        "cross_fro_perm": cross_fro_perm,
        "diag_align_orig": diag_orig,
        "diag_align_perm": diag_perm,
        "diag_align_prng": diag_prng,
        "trace_orig": trace_orig,
        "trace_perm": trace_perm,
        "trace_prng": trace_prng,
        "alignment_collapse_ratio": float(perm_align / ref_align),
        "operational_drop": op_drop,
    }


__all__ = [
    "LOCKED_EVAL_SEEDS_10",
    "DEFAULT_LEAN_DIR",
    "BANNED_LEAN_TOKENS",
    "BANNED_LEAN_PATTERNS",
    "ALLOWED_LEAN_AXIOMS",
    "strip_lean_comments",
    "find_lake",
    "verify_clean_axioms",
    "verify_spec_lock",
    "run_lean_lake_build",
    "prng_replacement_audit",
    "assert_disjoint_splits",
    "assert_arm_symmetry",
    "holm_bonferroni",
    "rliable_iqm_poi_bootstrap",
    "StrictPixelProxy",
    "CleverHansAuditor",
    "SurpriseGate",
    "AdaptiveConformalCalibrator",
    "AnchorEvidenceGate",
    "MDLBitBudgetGate",
    "SHEAF_SOURCES",
    "SheafEpistemicArbitrator",
    "ParietalReachabilityVerifier",
    "MutationReport",
    "OracleMutationTester",
    "write_secure_json",
]
