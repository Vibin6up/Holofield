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
"""Phase 1C Temporal Seating, Dynamic Timescales, Event Boundaries & EvidenceLedger tests."""

from __future__ import annotations

import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from torch.autograd import gradcheck

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.bench_temporal_seating import run_temporal_seating_benchmark
from holofield.connectome import MarmosetBrain, murray_chaudhuri_params
from holofield.evidence_ledger import EvidenceLedger
from holofield.holon import Holon
from holofield.holosphere import Holosphere, HolosphereConfig
from holofield.wave_bus import ExecutiveEventBoundaryDetector, RNSPhaseClock


class TestHolofieldPhase1Temporal(unittest.TestCase):
    def test_p1_01_graded_murray_hasson_timescales_and_sequence_sensitivity(self) -> None:
        brain = MarmosetBrain(name="TimeCheck", layer=2, seed=42)
        g_sens = brain.ganglia["sensory_colliculus"].cfg.gamma
        g_assoc = brain.ganglia["auditory_text_comprehension"].cfg.gamma
        g_exec = brain.ganglia["social_other_tracker"].cfg.gamma
        self.assertGreater(g_sens, g_assoc)
        self.assertGreater(g_assoc, g_exec)
        self.assertAlmostEqual(g_sens / g_exec, murray_chaudhuri_params(0.05)[0] / murray_chaudhuri_params(1.0)[0], places=6)

        # Hasson (2008) sequence-order sensitivity: high-hierarchy ganglion differs under order permutation
        g_hi_a = Holosphere(HolosphereConfig(manifold="su2", n_content=8, n_status=4, n_dormant=0, gamma=0.12, dtype=torch.float64), seed=9)
        g_hi_b = Holosphere(HolosphereConfig(manifold="su2", n_content=8, n_status=4, n_dormant=0, gamma=0.12, dtype=torch.float64), seed=9)
        a1 = g_hi_a.sample_initial_state()
        a2 = torch.roll(a1, shifts=2, dims=0)
        sa = a1.clone()
        sb = a1.clone()
        for anc in (a1, a2) * 6:
            sa, _ = g_hi_a.step(sa, anc, include_fiber=False)
        for anc in (a2, a1) * 6:
            sb, _ = g_hi_b.step(sb, anc, include_fiber=False)
        self.assertGreater(float((sa - sb).abs().max().item()), 1e-4)

    def test_p1_02_gao_dynamic_gamma_norm_gradcheck_and_wm_hold(self) -> None:
        for manifold in ("su2", "h3"):
            hs = Holosphere(
                HolosphereConfig(manifold=manifold, n_content=6, n_status=2, n_dormant=0, gamma=0.25, gamma_min=0.04, gamma_max=0.90, dtype=torch.float64),
                seed=123,
            )
            g_hold = float(hs.dynamic_gamma(6.0).item())
            g_flush = float(hs.dynamic_gamma(-6.0).item())
            self.assertLess(g_hold, g_flush)
            self.assertGreaterEqual(g_hold, hs.cfg.gamma_min)
            self.assertLessEqual(g_flush, hs.cfg.gamma_max)

            state = hs.sample_initial_state().requires_grad_(True)
            anchor = hs.sample_initial_state().requires_grad_(True)
            hold_sig = torch.tensor(0.25, dtype=torch.float64, requires_grad=True)

            # Norm / ball safety over 16 dynamic steps
            s_run = state.detach().clone()
            for k in range(16):
                g_k = hs.dynamic_gamma(4.0 if k < 10 else -4.0)
                s_run, _ = hs.step(s_run, anchor.detach(), gamma_override=g_k, include_fiber=False)
            if manifold == "su2":
                self.assertLessEqual(float((s_run.norm(dim=-1) - 1.0).abs().max().item()), 1e-12)
            else:
                sq = (s_run * s_run).sum(dim=-1)
                self.assertLessEqual(float(sq.max().item()), 0.995 + 1e-12)

            # FP64 autograd gradcheck <= 1e-9 on (state, anchor, hold_signal)
            def _fn(st: torch.Tensor, an: torch.Tensor, h_s: torch.Tensor) -> torch.Tensor:
                g_eff = hs.dynamic_gamma(h_s)
                nxt, _ = hs.step(st, an, gamma_override=g_eff, include_fiber=False)
                return nxt

            self.assertTrue(gradcheck(_fn, (state, anchor, hold_sig), eps=1e-6, atol=1e-9))

        # High hold_signal retains initial state closer than flush signal under distractor
        hs_r = Holosphere(HolosphereConfig(manifold="su2", n_content=8, n_status=4, n_dormant=0, dtype=torch.float64), seed=7)
        s0 = hs_r.sample_initial_state()
        distractor = torch.roll(s0, shifts=3, dims=0)
        s_hold, s_flush = s0.clone(), s0.clone()
        for _ in range(10):
            s_hold, _ = hs_r.step(s_hold, distractor, gamma_override=hs_r.dynamic_gamma(5.0), include_fiber=False)
            s_flush, _ = hs_r.step(s_flush, distractor, gamma_override=hs_r.dynamic_gamma(-5.0), include_fiber=False)
        sim_hold = float((s_hold * s0).sum(dim=-1).mean().item())
        sim_flush = float((s_flush * s0).sum(dim=-1).mean().item())
        self.assertGreater(sim_hold, sim_flush)

    def test_p1_03_baldassano_event_boundary_holon_writes_and_cls(self) -> None:
        clock = RNSPhaseClock()
        det_su2 = ExecutiveEventBoundaryDetector(tau_boundary=0.86, delta_drop=0.12)
        det_h3 = ExecutiveEventBoundaryDetector(tau_boundary=0.86, delta_drop=0.12)

        q0 = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=torch.float64)
        q1 = torch.tensor([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], dtype=torch.float64)
        self.assertFalse(det_su2.observe(q0, clock, manifold="su2").is_boundary)
        clock.tick()
        self.assertFalse(det_su2.observe(q0, clock, manifold="su2").is_boundary)
        clock.tick()
        st = det_su2.observe(q1, clock, manifold="su2")
        self.assertTrue(st.is_boundary)
        self.assertEqual(st.boundary_id, 1)
        self.assertEqual(len(st.rns_residue), 8)

        # Lifted H^3 boundary check
        y0 = torch.tensor([[0.4, 0.1, 0.0]], dtype=torch.float64)
        y1 = torch.tensor([[-0.5, -0.3, 0.4]], dtype=torch.float64)
        self.assertFalse(det_h3.observe(y0, clock, manifold="h3").is_boundary)
        clock.tick()
        self.assertFalse(det_h3.observe(y0, clock, manifold="h3").is_boundary)
        clock.tick()
        st_h3 = det_h3.observe(y1, clock, manifold="h3")
        self.assertTrue(st_h3.is_boundary)
        self.assertEqual(st_h3.boundary_id, 1)

        # Holon records boundary stamp metadata
        hol = Holon("CLSHolon", d_k=16, d_out=16)
        hol.attach_tap("dorsal_where", 16)
        k = torch.eye(16, dtype=torch.float64)[0]
        v = torch.eye(16, dtype=torch.float64)[1]
        hol.write_episode("dorsal_where", k, v, event_boundary_id=st_h3.boundary_id, wave_phase_stamp=st_h3.rns_residue, gloss="chunk_1")
        self.assertEqual(len(hol.episode_metadata), 1)
        self.assertEqual(hol.episode_metadata[0]["event_boundary_id"], 1)
        self.assertEqual(hol.episode_metadata[0]["wave_phase_stamp"], st_h3.rns_residue)

    def test_p1_04_holon_surgical_belief_revision_zero_untouched_drift(self) -> None:
        hol = Holon("RevHolon", d_k=24, d_out=24)
        hol.attach_tap("ventral_what", 24)
        hol.attach_tap("dorsal_where", 24)
        eye = torch.eye(24, dtype=torch.float64)

        k_untouched, v_untouched = eye[0], eye[10]
        k_rule, v_old, v_new = eye[1], eye[11], eye[12]
        hol.write_episode("ventral_what", k_untouched, v_untouched, source_tag="SELF_PERCEPT", gloss="untouched")
        hol.write_episode("dorsal_where", k_rule, v_old, source_tag="SELF_PERCEPT", gloss="rule_old")

        # PARTNER_TESTIMONY revision must be quarantined with 0.0 drift on mature rule
        q_res = hol.revise_belief("dorsal_where", k_rule, v_new, source_tag="PARTNER_TESTIMONY", gloss="rumor")
        self.assertEqual(q_res["status"], "QUARANTINED")
        self.assertFalse(q_res["revised"])
        self.assertLessEqual(float((hol.read("dorsal_where", k_rule) - v_old).abs().max().item()), 1e-12)

        # SELF_PERCEPT surgical revision replaces v_old -> v_new with 0.0 drift on untouched tap
        r_res = hol.revise_belief("dorsal_where", k_rule, v_new, source_tag="SELF_PERCEPT", gloss="rule_new")
        self.assertEqual(r_res["status"], "WRITTEN")
        self.assertTrue(r_res["revised"])
        self.assertLessEqual(float((hol.read("dorsal_where", k_rule) - v_new).abs().max().item()), 1e-12)
        self.assertLessEqual(float((hol.read("ventral_what", k_untouched) - v_untouched).abs().max().item()), 1e-12)

    def test_p1_05_evidence_ledger_sha256_0600_provenance_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            l_path = Path(tmp) / "ledger.jsonl"
            ledger = EvidenceLedger(path=l_path)
            self.assertEqual(stat.S_IMODE(os.stat(l_path).st_mode), 0o600)

            r0 = ledger.append_observation(step=1, payload={"rule": "door_red"}, source_tag="SELF_PERCEPT", event_boundary_id=1, rns_residue=(1, 1, 1, 1, 1, 1, 1, 1))
            r1 = ledger.append_event_boundary(step=10, boundary_id=2, similarity=0.42, rns_residue=(1, 0, 3, 10, 10, 10, 10, 10))
            r2 = ledger.append_observation(step=10, payload={"rule": "door_blue"}, source_tag="SELF_PERCEPT", event_boundary_id=2, rns_residue=(1, 0, 3, 10, 10, 10, 10, 10))
            r3 = ledger.append_belief_revision(
                step=10,
                holon_name="HippocampalHolon",
                tap_name="dorsal_where",
                revises_entry_id=r0.entry_id,
                triggered_by_entry_id=r2.entry_id,
                action="REVISE",
                event_boundary_id=r1.event_boundary_id,
            )
            self.assertTrue(ledger.verify_chain()[0])
            self.assertTrue(EvidenceLedger.verify_file(l_path)[0])
            prov = ledger.trace_provenance(r3.entry_id)
            self.assertTrue(prov["chain_valid"])
            self.assertEqual(prov["original_observation"].entry_id, r0.entry_id)  # type: ignore[union-attr]
            self.assertEqual(prov["triggering_observation"].entry_id, r2.entry_id)  # type: ignore[union-attr]

            # 1-byte tamper on disk must break verification immediately
            txt = l_path.read_text(encoding="utf-8")
            l_path.write_text(txt.replace("door_red", "door_grn", 1), encoding="utf-8")
            ok_t, msg_t = EvidenceLedger.verify_file(l_path)
            self.assertFalse(ok_t)
            self.assertIn("tamper", msg_t.lower())

    def test_p1_06_temporal_seating_matched_budget_benchmark_passes(self) -> None:
        res = run_temporal_seating_benchmark(seed=20261227, stream_len=64)
        self.assertTrue(res["matched_active_bytes"])
        ctrl = res["control"]
        trt = res["treatment"]
        self.assertLess(trt["protected_rank"], ctrl["protected_rank"])
        self.assertGreater(trt["wm_delay_retention"], ctrl["wm_delay_retention"])
        self.assertGreater(trt["delayed_exception_recovery"], ctrl["delayed_exception_recovery"])
        self.assertGreater(trt["belief_revision_acc"], ctrl["belief_revision_acc"])
        self.assertGreaterEqual(trt["belief_revision_acc"], 0.99)
        self.assertLessEqual(trt["untouched_modality_drift"], 1e-12)
        self.assertEqual(trt["provenance_exact_pct"], 100.0)
        self.assertTrue(trt["ledger_chain_valid"])
        self.assertTrue(trt["tamper_detected"])


if __name__ == "__main__":
    unittest.main()
