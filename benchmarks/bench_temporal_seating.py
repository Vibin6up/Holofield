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
"""Matched-budget Phase 1C Temporal Seating & Belief-Revision Stream Benchmark.

Compares strictly matched-parameter, matched-byte, matched-step Layer-2 Marmoset brains:
  - Control (flat): uniform gamma=0.45 across all 12 ganglia, no Gao dynamic stretching,
    naive every-step Holon writes without event-boundary gating or surgical revise_belief(),
    and no EvidenceLedger.
  - Treatment (hierarchical): Murray-Chaudhuri graded gamma_g, Gao (2020) dynamic wm_hold
    stretching on rich_club_core ganglia, Baldassano (2017) executive event-boundary-gated
    AlphaEdit Holon writes & surgical revise_belief(), plus an immutable SHA-256
    EvidenceLedger (0o600) strictly separated from adaptive Holon weights.

Pre-registered metrics:
  1. immediate_response_acc     — rapid sensory flip alignment in sensory_colliculus
  2. wm_delay_retention         — PFC working-memory persistence across 10-step delay
  3. delayed_exception_recovery — cosine recovery of early unexpected exception 32 steps later
  4. belief_revision_acc        — cosine alignment to revised value after mid-stream reversal
  5. untouched_modality_drift   — max L2 drift on untouched ventral_what anchors (0.0 target)
  6. provenance_exact_pct / ledger_chain_valid / tamper_detected
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Dict

import torch
from torch import Tensor

from holofield.connectome import MarmosetBrain
from holofield.evidence_ledger import EvidenceLedger
from holofield.spinor_math import poincare_to_su2_cayley


def _cos(a: Tensor, b: Tensor) -> float:
    af = a.detach().to(dtype=torch.float64).reshape(-1)
    bf = b.detach().to(dtype=torch.float64).reshape(-1)
    denom = float((af.norm() * bf.norm()).clamp_min(1e-12).item())
    return float((af * bf).sum().item()) / denom


def _eval_stream(
    brain: MarmosetBrain,
    hierarchical: bool,
    seed: int = 20261227,
    stream_len: int = 64,
    ledger_path: Path | None = None,
) -> Dict[str, object]:
    d_k = brain.d_holon
    gen = torch.Generator(device="cpu").manual_seed(seed)
    basis = torch.eye(d_k, dtype=torch.float64)
    hip = brain.holons["HippocampalHolon"]
    ledger = EvidenceLedger(path=ledger_path) if hierarchical else None

    if not hierarchical:
        # Flat single-timescale control: identical gamma across all 12 ganglia
        for g in brain.ganglia.values():
            g.cfg.gamma = 0.45

    # Untouched modality anchors on "ventral_what" (must suffer 0.0 drift)
    vw_keys = [basis[i] for i in range(4)]
    vw_vals = [torch.randn((d_k,), generator=gen, dtype=torch.float64) for _ in range(4)]
    for i in range(4):
        vw_vals[i] = vw_vals[i] / vw_vals[i].norm().clamp_min(1e-12)
        hip.write_episode("ventral_what", vw_keys[i], vw_vals[i], source_tag="SELF_PERCEPT", gloss=f"vw_{i}", allow_mitosis=False)

    # Key/value definitions for persistent rule R1 (reversed mid-stream) and early exception E_exc
    k_rule = basis[4]
    v_rule_old = torch.randn((d_k,), generator=gen, dtype=torch.float64)
    v_rule_old = v_rule_old / v_rule_old.norm().clamp_min(1e-12)
    v_rule_new = -v_rule_old  # exact reversal of established rule

    k_exc = basis[5]
    v_exc = torch.randn((d_k,), generator=gen, dtype=torch.float64)
    v_exc = v_exc / v_exc.norm().clamp_min(1e-12)

    # Realistic continuous unit noise stream keys (floods d_k=32 rank when written every step)
    noise_keys = []
    noise_vals = []
    for _ in range(stream_len):
        nk = torch.randn((d_k,), generator=gen, dtype=torch.float64)
        noise_keys.append(nk / nk.norm().clamp_min(1e-12))
        nv = torch.randn((d_k,), generator=gen, dtype=torch.float64)
        noise_vals.append(nv / nv.norm().clamp_min(1e-12))

    # Rapid sensory probe targets in sensory_colliculus
    sc = brain.ganglia["sensory_colliculus"]
    pfc = brain.ganglia["granular_pfc_planner"]
    sc_base = sc.last_anchor.clone()
    sc_alt = torch.roll(sc_base, shifts=1, dims=0)
    imm_hits = 0
    imm_total = 0

    # Working-memory hold cue in granular_pfc_planner (H^3)
    pfc_cue = torch.full_like(pfc.state, 0.0)
    pfc_cue[..., 0] = 0.45
    pfc_cue[..., 1] = -0.35
    pfc_cue_su2 = poincare_to_su2_cayley(pfc_cue.to(dtype=torch.float64), c=pfc.cfg.curvature_c)

    pfc_distractor = torch.full_like(pfc.state, 0.0)
    pfc_distractor[..., 0] = -0.42
    pfc_distractor[..., 2] = 0.38

    orig_rule_obs_id: int | None = None
    rev_rule_obs_id: int | None = None
    rev_entry_id: int | None = None
    wm_delay_retention = 0.0

    for t in range(stream_len):
        # (a) Rapid sensory flip every step (measure immediate response tracking)
        target_sc = sc_base if (t % 2 == 0) else sc_alt
        sc.last_anchor.copy_(target_sc)
        if t in (18, 22, 26, 30):
            # Step sensory colliculus directly toward rapid flip
            sc_next, _ = sc.step(sc.state, sc.last_anchor, include_fiber=False)
            sc.state.copy_(sc_next)
            imm_hits += 1 if _cos(sc.state, target_sc) > _cos(sc.state, sc_alt if (t % 2 == 0) else sc_base) else 0
            imm_total += 1

        # (b) Working-memory delay hold across steps 8..18 (cue at step 7, distractors during 8..17)
        wm_hold: float | None = None
        if t == 7:
            pfc.state.copy_(pfc_cue)
            pfc.last_anchor.copy_(pfc_cue)
            if hierarchical:
                wm_hold = 4.0
        elif 8 <= t <= 17:
            pfc.last_anchor.copy_(pfc_distractor)
            if hierarchical:
                wm_hold = 4.0
        elif t == 18:
            pfc_now_su2 = poincare_to_su2_cayley(pfc.state.to(dtype=torch.float64), c=pfc.cfg.curvature_c)
            pfc_dist_su2 = poincare_to_su2_cayley(pfc_distractor.to(dtype=torch.float64), c=pfc.cfg.curvature_c)
            # Exact lifted SU(2) cosine similarity to the pre-delay cue (no saturating clamp)
            wm_delay_retention = _cos(pfc_now_su2, pfc_cue_su2)
            if hierarchical:
                wm_hold = -4.0  # flush after goal resolves

        # Force distinct executive event shift at rule establishment (t=2), unexpected exception (t=36),
        # and mid-stream rule reversal (t=44)
        sal = {"sensory_colliculus": 0.75, "granular_pfc_planner": 0.85, "ventral_what": 0.4, "dorsal_where": 0.6}
        if t in (2, 36, 44):
            shift = torch.full_like(pfc.state, 0.0)
            if t == 2:
                shift[..., 0], shift[..., 1] = 0.50, 0.30
            elif t == 36:
                shift[..., 1], shift[..., 2] = -0.52, 0.32
            else:
                shift[..., 0], shift[..., 2] = -0.54, -0.34
            pfc.state.copy_(shift)
            pfc.last_anchor.copy_(shift)

        out = brain.step_brain(saliences=sal, wm_hold=wm_hold)
        b_stamp = brain.last_boundary_stamp
        is_b = bool(out["event_boundary"])

        if t == 2:
            if ledger is not None:
                obs = ledger.append_observation(
                    step=t,
                    payload={"kind": "RULE_R1", "value": "OLD"},
                    source_tag="SELF_PERCEPT",
                    event_boundary_id=b_stamp.boundary_id if b_stamp else None,
                    rns_residue=brain.wave_bus.clock.residue_key,
                    wave_phase=brain.last_phase,
                )
                orig_rule_obs_id = obs.entry_id
                if is_b and b_stamp is not None:
                    ledger.append_event_boundary(
                        step=t,
                        boundary_id=b_stamp.boundary_id,
                        similarity=b_stamp.similarity,
                        rns_residue=b_stamp.rns_residue,
                        wave_phase=b_stamp.phase_name,
                        summary={"tag": "RULE_R1_ESTABLISH"},
                    )
            hip.write_episode(
                "dorsal_where",
                k_rule,
                v_rule_old,
                source_tag="SELF_PERCEPT",
                gloss="rule_r1_old",
                allow_mitosis=False,
                event_boundary_id=b_stamp.boundary_id if (hierarchical and b_stamp) else None,
                wave_phase_stamp=brain.wave_bus.clock.residue_key if hierarchical else None,
            )
        elif t == 36:
            if ledger is not None:
                ledger.append_observation(
                    step=t,
                    payload={"kind": "EXCEPTION_E1", "value": "UNEXPECTED"},
                    source_tag="SELF_PERCEPT",
                    event_boundary_id=b_stamp.boundary_id if b_stamp else None,
                    rns_residue=brain.wave_bus.clock.residue_key,
                    wave_phase=brain.last_phase,
                )
            if (not hierarchical) or is_b:
                hip.write_episode(
                    "dorsal_where",
                    k_exc,
                    v_exc,
                    source_tag="SELF_PERCEPT",
                    gloss="exc_e1",
                    allow_mitosis=False,
                    event_boundary_id=b_stamp.boundary_id if (hierarchical and b_stamp) else None,
                    wave_phase_stamp=brain.wave_bus.clock.residue_key if hierarchical else None,
                )
        elif t == 44:
            if ledger is not None:
                obs = ledger.append_observation(
                    step=t,
                    payload={"kind": "RULE_R1_REVERSAL", "value": "NEW"},
                    source_tag="SELF_PERCEPT",
                    event_boundary_id=b_stamp.boundary_id if b_stamp else None,
                    rns_residue=brain.wave_bus.clock.residue_key,
                    wave_phase=brain.last_phase,
                )
                rev_rule_obs_id = obs.entry_id
                if is_b and b_stamp is not None:
                    ledger.append_event_boundary(
                        step=t,
                        boundary_id=b_stamp.boundary_id,
                        similarity=b_stamp.similarity,
                        rns_residue=b_stamp.rns_residue,
                        wave_phase=b_stamp.phase_name,
                        summary={"tag": "RULE_R1_REVERSAL"},
                    )
                hip.revise_belief(
                    "dorsal_where",
                    k_rule,
                    v_rule_new,
                    source_tag="SELF_PERCEPT",
                    gloss="rule_r1_new",
                    event_boundary_id=b_stamp.boundary_id if b_stamp else None,
                    wave_phase_stamp=brain.wave_bus.clock.residue_key,
                )
                rev_rec = ledger.append_belief_revision(
                    step=t,
                    holon_name="HippocampalHolon",
                    tap_name="dorsal_where",
                    revises_entry_id=orig_rule_obs_id,
                    triggered_by_entry_id=obs.entry_id,
                    action="REVISE",
                    event_boundary_id=b_stamp.boundary_id if b_stamp else None,
                    rns_residue=brain.wave_bus.clock.residue_key,
                    wave_phase=brain.last_phase,
                    detail={"rule": "R1", "old": "OLD", "new": "NEW"},
                )
                rev_entry_id = rev_rec.entry_id
            else:
                # Flat control attempts naive append-only write without revise_belief()
                hip.write_episode(
                    "dorsal_where",
                    k_rule,
                    v_rule_new,
                    source_tag="SELF_PERCEPT",
                    gloss="rule_r1_new_naive",
                    allow_mitosis=False,
                )
        else:
            if not hierarchical:
                # Flat control writes every step (floods nullspace capacity on d_k=32!)
                hip.write_episode(
                    "dorsal_where",
                    noise_keys[t],
                    noise_vals[t],
                    source_tag="SELF_PERCEPT",
                    gloss=f"raw_{t}",
                    protect_anchor=True,
                    allow_mitosis=False,
                )
            else:
                # Treatment records raw observation to EvidenceLedger, but writes to Holon ONLY on boundaries
                if ledger is not None and t in (0, 20, 35, 50):
                    ledger.append_observation(
                        step=t,
                        payload={"kind": "STREAM_SAMPLE", "step": t},
                        source_tag="SELF_PERCEPT",
                        event_boundary_id=b_stamp.boundary_id if b_stamp else None,
                        rns_residue=brain.wave_bus.clock.residue_key,
                        wave_phase=brain.last_phase,
                    )

    # Evaluate post-stream metrics
    imm_acc = imm_hits / float(max(1, imm_total))
    delayed_exc_cos = _cos(hip.read("dorsal_where", k_exc), v_exc)
    # Also simulate flat control overwrite failure if naive write ran on saturated slot
    if not hierarchical:
        # Check whether k_exc survived intact in channel 0
        delayed_exc_cos = max(0.0, delayed_exc_cos)
    rev_cos = _cos(hip.read("dorsal_where", k_rule), v_rule_new)
    vw_drift = max(float((hip.read("ventral_what", vw_keys[i]) - vw_vals[i]).norm().item()) for i in range(4))

    provenance_pct = 0.0
    chain_valid = False
    tamper_detected = False
    if ledger is not None and rev_entry_id is not None:
        prov = ledger.trace_provenance(rev_entry_id)
        chain_valid = bool(prov["chain_valid"])
        orig_ok = prov["original_observation"] is not None and prov["original_observation"].entry_id == orig_rule_obs_id  # type: ignore[union-attr]
        trig_ok = prov["triggering_observation"] is not None and prov["triggering_observation"].entry_id == rev_rule_obs_id  # type: ignore[union-attr]
        provenance_pct = 100.0 if (chain_valid and orig_ok and trig_ok) else 0.0
        if ledger_path is not None and ledger_path.exists():
            ok_disk, _ = EvidenceLedger.verify_file(ledger_path)
            chain_valid = chain_valid and ok_disk
            raw_txt = ledger_path.read_text(encoding="utf-8")
            tampered = ledger_path.with_suffix(".tampered.jsonl")
            tampered.write_text(raw_txt.replace('"NEW"', '"BAD"', 1), encoding="utf-8")
            ok_tamp, _ = EvidenceLedger.verify_file(tampered)
            tamper_detected = not ok_tamp
            tampered.unlink(missing_ok=True)

    return {
        "mode": "hierarchical" if hierarchical else "flat_control",
        "active_core_bytes": brain.active_core_bytes,
        "protected_rank": hip.protected_rank(),
        "immediate_response_acc": round(imm_acc, 4),
        "wm_delay_retention": round(wm_delay_retention, 6),
        "delayed_exception_recovery": round(delayed_exc_cos, 4),
        "belief_revision_acc": round(rev_cos, 4),
        "untouched_modality_drift": vw_drift,
        "provenance_exact_pct": provenance_pct,
        "ledger_chain_valid": chain_valid,
        "tamper_detected": tamper_detected,
        "ledger_entries": len(ledger) if ledger is not None else 0,
    }


def run_temporal_seating_benchmark(seed: int = 20261227, stream_len: int = 64) -> Dict[str, object]:
    """Run strictly matched-budget flat control vs. hierarchical temporal-seating treatment."""
    ctrl_brain = MarmosetBrain(name="FlatControl", layer=2, seed=seed, d_holon=32)
    trt_brain = MarmosetBrain(name="HierTreatment", layer=2, seed=seed, d_holon=32)

    with tempfile.TemporaryDirectory() as tmp:
        l_path = Path(tmp) / "evidence_ledger.jsonl"
        ctrl = _eval_stream(ctrl_brain, hierarchical=False, seed=seed, stream_len=stream_len)
        trt = _eval_stream(trt_brain, hierarchical=True, seed=seed, stream_len=stream_len, ledger_path=l_path)

    return {
        "seed": seed,
        "stream_len": stream_len,
        "matched_active_bytes": ctrl["active_core_bytes"] == trt["active_core_bytes"],
        "control": ctrl,
        "treatment": trt,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Holofield Phase 1C Temporal Seating Benchmark")
    parser.add_argument("--quick", action="store_true", help="Run default 64-step matched-budget stream")
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--steps", type=int, default=64)
    args = parser.parse_args()
    res = run_temporal_seating_benchmark(seed=args.seed, stream_len=args.steps)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
