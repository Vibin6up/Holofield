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
"""Phase 4B tests: Pythagorean sleep-drift guard, 5-node sheaf arbitrator,
stateless Glial emergency bypass, < 1 KiB parietal reachability verifier,
mobile hidden-tab pacing, and end-to-end RSS soak check.
"""

from __future__ import annotations

import math
import unittest

import torch

from holofield.connectome import MarmosetBrain
from holofield.developmental_agent import EntityBelief
from holofield.holon import Holon
from holofield.llm_bridge import LLMBridgeConfig
from holofield.marmoset_world import DualMarmosetWorld, _process_rss_mib
from holofield.observatory import _WEB_HTML
from holofield.sleep_controller import HomeostaticSleepController, PythagoreanDriftTracker
from holofield.verify import ParietalReachabilityVerifier, SheafEpistemicArbitrator


class TestPhase4BHardening(unittest.TestCase):
    def test_p4b_01_pythagorean_drift_allows_orthogonal_and_blocks_slow_aligned_poison(self) -> None:
        # 1) Standalone tracker: 8 orthogonal deltas stay near kappa = 1.0
        tracker_orth = PythagoreanDriftTracker(max_window=24, max_kappa=2.2, min_samples=4)
        for i in range(8):
            e = torch.zeros(16, dtype=torch.float32)
            e[i] = 0.05
            ok, k = tracker_orth.preview_kappa(e)
            self.assertTrue(ok)
            tracker_orth.commit_delta(e)
        self.assertAlmostEqual(tracker_orth.last_kappa, 1.0, places=4)
        self.assertEqual(tracker_orth.accepted_count, 8)
        self.assertEqual(tracker_orth.rejected_count, 0)

        # 2) NREM-SHY: 5+ small collinear updates on the same key trigger rollback
        d_k = 16
        holon_nrem = Holon(name="DriftNREM", d_k=d_k, d_out=d_k)
        holon_nrem.attach_tap("vocal", d_k)
        ctrl_nrem = HomeostaticSleepController(holon=holon_nrem, max_drift_window=24, max_drift_kappa=2.2)

        # Seed 8 orthogonal NREM cycles -> all commit cleanly with kappa ~ 1.0
        for i in range(8):
            k_vec = torch.eye(d_k, dtype=torch.float64)[i]
            v_vec = torch.zeros(d_k, dtype=torch.float64)
            v_vec[i] = 0.25
            ctrl_nrem.observe_wake_episode("vocal", k_vec, v_vec, residual=0.60, source="ENVIRONMENT_ORACLE")
            rec = ctrl_nrem.run_nrem_shy(use_shy=False)
            self.assertTrue(rec.accepted, f"Orthogonal cycle {i} unexpectedly rejected: {rec.reason}")
            self.assertLessEqual(float(rec.extra["kappa_t"]), 2.2)

        # Now verify NREM-SHY rolls back atomically (0.0 drift) if a new NREM delta aligns
        # with prior slow-drift updates in the same direction (e.g., after non-anchor REM drifts).
        holon_p = Holon(name="DriftPoisonNREM", d_k=d_k, d_out=d_k)
        holon_p.attach_tap("vocal", d_k)
        ctrl_p = HomeostaticSleepController(holon=holon_p, max_drift_window=24, max_drift_kappa=2.2)
        k_same = torch.eye(d_k, dtype=torch.float64)[0]
        v_step = torch.zeros(d_k, dtype=torch.float64)
        v_step[0] = 0.05
        # First confirm AlphaEdit nullspace locks repeated exact-key writes (delta_w == 0)
        ctrl_p.observe_wake_episode("vocal", k_same, v_step, residual=0.70, source="ENVIRONMENT_ORACLE")
        rec0 = ctrl_p.run_nrem_shy(use_shy=False)
        self.assertTrue(rec0.accepted)
        w_after_0 = holon_p.channels[0].weight.detach().clone()
        ctrl_p.observe_wake_episode("vocal", k_same, v_step * 9.0, residual=0.70, source="ENVIRONMENT_ORACLE")
        rec_locked = ctrl_p.run_nrem_shy(use_shy=False)
        self.assertTrue(rec_locked.accepted)
        self.assertEqual(float((holon_p.channels[0].weight.detach() - w_after_0).abs().max().item()), 0.0)

        # Now seed 4 prior aligned deltas on key slot 1 (simulating slow drift across cycles)
        k_drift = torch.eye(d_k, dtype=torch.float64)[1]
        v_drift = torch.zeros(d_k, dtype=torch.float64)
        v_drift[1] = 0.10
        d_mat = torch.outer(v_drift, k_drift)
        ctrl_nrem_block = HomeostaticSleepController(
            holon=Holon(name="DriftNREMBlock", d_k=d_k, d_out=d_k),
            max_drift_window=24,
            max_drift_kappa=2.2,
        )
        ctrl_nrem_block.holon.attach_tap("vocal", d_k)
        for _ in range(4):
            ctrl_nrem_block.drift_tracker.commit_delta(d_mat)
        w_pre = ctrl_nrem_block.holon.channels[0].weight.detach().clone()
        ctrl_nrem_block.observe_wake_episode("vocal", k_drift, v_drift, residual=0.70, source="ENVIRONMENT_ORACLE")
        rec_poison = ctrl_nrem_block.run_nrem_shy(use_shy=False)
        self.assertFalse(rec_poison.accepted)
        self.assertEqual(rec_poison.reason, "PYTHAGOREAN_DRIFT_POISON")
        self.assertGreater(float(rec_poison.extra["kappa_t"]), 2.2)
        self.assertEqual(float((ctrl_nrem_block.holon.channels[0].weight.detach() - w_pre).abs().max().item()), 0.0)
        self.assertEqual(len(ctrl_nrem_block.inbox), 0)

        # 3) Shadow-REM path (protect_anchor=False) naturally blocks 5th collinear slow-poisoning cycle
        holon_rem = Holon(name="DriftPoisonREM", d_k=d_k, d_out=d_k)
        holon_rem.attach_tap("vocal", d_k)
        ctrl_rem = HomeostaticSleepController(holon=holon_rem, max_drift_window=24, max_drift_kappa=2.2)
        k_rem = torch.eye(d_k, dtype=torch.float64)[2]
        blocked_rem = False
        for i in range(6):
            v_rem = torch.zeros(d_k, dtype=torch.float64)
            v_rem[2] = 0.05 * float(i + 1)
            w_pre = holon_rem.channels[0].weight.detach().clone()
            rec = ctrl_rem.run_shadow_rem_proposal(
                tap_name="vocal",
                raw_key=k_rem,
                proposed_value=v_rem,
                oracle_fn=lambda x: bool(x),
                valid_case=True,
                mutants=[("m1", False)],
                source_tag="SELF_PERCEPT",
                has_independent_oracle=True,
            )
            if not rec.accepted:
                blocked_rem = True
                self.assertEqual(rec.reason, "PYTHAGOREAN_DRIFT_POISON")
                self.assertGreater(float(rec.extra["kappa_t"]), 2.2)
                drift = float((holon_rem.channels[0].weight.detach() - w_pre).abs().max().item())
                self.assertEqual(drift, 0.0)
                break
        self.assertTrue(blocked_rem, "Expected Pythagorean drift guard to block slow aligned REM poisoning")

    def test_p4b_02_sheaf_arbitrator_pinpoints_outlier_and_cools_temperature(self) -> None:
        arb = SheafEpistemicArbitrator()
        # Full 5-node consensus -> 0 energy, no outlier, temp unchanged
        consensus = {
            "SELF_PERCEPT": [1.0, 1.0, -1.0],
            "PARTNER_TESTIMONY": [1.0, 1.0, -1.0],
            "HUMAN_TEACHER": [1.0, 1.0, -1.0],
            "LLM_PROPOSAL": [1.0, 1.0, -1.0],
            "HOLON_MEMORY": [1.0, 1.0, -1.0],
        }
        r_ok = arb.evaluate(consensus)
        self.assertEqual(r_ok["energy"], 0.0)
        self.assertEqual(r_ok["outlier"], "NONE")
        self.assertAlmostEqual(float(r_ok["temp_scale"]), 1.0, places=5)
        self.assertAlmostEqual(arb.actuated_temperature(1.0, float(r_ok["energy"])), 1.0, places=5)

        # 4-vs-1 conflict with LLM_PROPOSAL lying on door color & lock
        conflict = dict(consensus)
        conflict["LLM_PROPOSAL"] = [-1.0, -1.0, -1.0]
        r_bad = arb.evaluate(conflict)
        self.assertGreater(float(r_bad["energy"]), 1.1)
        self.assertEqual(r_bad["outlier"], "LLM_PROPOSAL")
        self.assertLess(float(r_bad["temp_scale"]), 1.0)
        self.assertLess(arb.actuated_temperature(1.0, float(r_bad["energy"])), 1.0)

        # Multi-source conflict in QwenHolofieldBridge WITHOUT fresh SELF_PERCEPT door belief
        world = DualMarmosetWorld(
            seed=412,
            stage="D5",
            layout="4room",
            llm_config=LLMBridgeConfig(enabled=True),
        )
        world.teach_d6()
        ag = world.agent_a
        ag.belief.entities.clear()
        # PARTNER_TESTIMONY + HUMAN_TEACHER + HOLON_MEMORY agree: west_door is BLUE & LOCKED
        ag.belief.entities["west_door"] = EntityBelief(
            pos=(4.5, 6.5), uncertainty=0.50, color="blue", locked=True, last_src="PARTNER_TESTIMONY"
        )
        ag._human_claim_stalk = [1.0, 1.0, 0.0]  # type: ignore[attr-defined]
        ag._holon_claim_stalk = [1.0, 1.0, -1.0]  # type: ignore[attr-defined]
        world.llm_bridge.mock_advisor.inject_hallucination = "HINT: red open door"

        res = world.llm_bridge.maybe_consult(step=5, agent=ag, world=world, force=True)
        self.assertEqual(res["verdict"], "REJECTED_SHEAF_OUTLIER")
        self.assertEqual(res["sheaf"]["outlier"], "LLM_PROPOSAL")
        self.assertEqual(world.llm_bridge.rejected_sheaf_outliers, 1)
        self.assertLess(float(ag.brain.last_sheaf_temp_scale), 1.0)

    def test_p4b_03_stateless_glial_emergency_bypass_zero_post_trap_hangover(self) -> None:
        br = MarmosetBrain(name="GlialBypassCheck", layer=2, seed=413)
        # 20 calm ticks at 0.30
        for _ in range(20):
            ood = br.update_glial_sensor(0.30)
            self.assertFalse(br.glial_spike_active)
            self.assertLess(ood, 1e-6)
        self.assertAlmostEqual(br.glial_baseline, 0.30, places=6)
        self.assertEqual(br.glial_emergency_bypasses, 0)

        # 8 extreme OOD spike ticks at 0.85 -> stateless bypass keeps baseline frozen at 0.30
        for _ in range(8):
            ood = br.update_glial_sensor(0.85)
            self.assertTrue(br.glial_spike_active)
            self.assertAlmostEqual(ood, 0.55, places=6)
            self.assertAlmostEqual(br.glial_baseline, 0.30, places=6)
        self.assertEqual(br.glial_emergency_bypasses, 8)

        # Immediate return to calm (0.30): ZERO post-trap hangover!
        ood_after = br.update_glial_sensor(0.30)
        self.assertFalse(br.glial_spike_active)
        self.assertLess(ood_after, 1e-6)

        # 2-tick hysteresis on mild friction (~0.045 above 0.30)
        ood_m1 = br.update_glial_sensor(0.345)
        self.assertFalse(br.glial_spike_active)
        self.assertLess(ood_m1, 0.03)
        ood_m2 = br.update_glial_sensor(0.345)
        self.assertGreater(ood_m2, 0.035)

    def test_p4b_04_parietal_reachability_falsifies_impossible_llm_hints(self) -> None:
        world = DualMarmosetWorld(
            seed=414,
            stage="D5",
            layout="4room",
            llm_config=LLMBridgeConfig(enabled=True),
        )
        world.teach_d6()
        # Marmoset-B starts in South-East (12.5, 9.5) with both doors & gates locked
        ag_b = world.agent_b
        ag_b.brain.position = [12.5, 9.5]
        verifier = ParietalReachabilityVerifier()

        # Switch is in North-West (6, 2) and food is in North-West (2, 1) -> unreachable
        r_sw = verifier.verify_hint_tokens(ag_b, world, ("go", "press"))
        self.assertFalse(r_sw["ok"])
        self.assertEqual(r_sw["reason"], "PARIETAL_UNREACHABLE")

        r_food = verifier.verify_hint_tokens(ag_b, world, ("go", "food"))
        self.assertFalse(r_food["ok"])
        self.assertEqual(r_food["reason"], "PARIETAL_UNREACHABLE")

        # cache_drink is at (13, 10) in South-East -> reachable!
        r_drink = verifier.verify_hint_tokens(ag_b, world, ("go", "drink"))
        self.assertTrue(r_drink["ok"])
        self.assertIsNotNone(r_drink["min_steps"])

        # Communicative request across locked walls remains valid
        r_need = verifier.verify_hint_tokens(ag_b, world, ("need", "key"))
        self.assertTrue(r_need["ok"])

        # Held-item count check: cannot "give food" when holding nothing
        ag_b.belief.held_item = None
        r_give = verifier.verify_hint_tokens(ag_b, world, ("give", "food"))
        self.assertFalse(r_give["ok"])
        self.assertEqual(r_give["reason"], "MISSING_HELD_ITEM")

        # End-to-end rejection through QwenHolofieldBridge
        world.llm_bridge.mock_advisor.inject_hallucination = "HINT: go press"
        res_bridge = world.llm_bridge.maybe_consult(step=12, agent=ag_b, world=world, force=True)
        self.assertEqual(res_bridge["verdict"], "REJECTED_PARIETAL_UNREACHABLE")
        self.assertEqual(world.llm_bridge.rejected_unreachable, 1)

        # Unblocked hint passes cleanly
        world.llm_bridge.mock_advisor.inject_hallucination = "HINT: go drink"
        res_ok = world.llm_bridge.maybe_consult(step=13, agent=ag_b, world=world, force=True)
        self.assertEqual(res_ok["verdict"], "QUARANTINED_ACCEPTED")

    def test_p4b_05_observatory_hidden_tab_pacing_markup(self) -> None:
        self.assertIn("document.hidden", _WEB_HTML)
        self.assertIn("visibilitychange", _WEB_HTML)
        self.assertIn("Sheaf E=", _WEB_HTML)
        self.assertIn("Sleep κ=", _WEB_HTML)
        self.assertIn("Glial Byp=", _WEB_HTML)
        self.assertIn("Unreach=", _WEB_HTML)
        self.assertIn("State", _WEB_HTML)

    def test_p4b_06_phase4b_end_to_end_rss_memory_soak(self) -> None:
        world = DualMarmosetWorld(
            seed=416,
            stage="D5",
            layout="4room",
            llm_config=LLMBridgeConfig(enabled=True, cooldown_steps=12),
        )
        world.teach_d6()
        for _ in range(40):
            world.step()
        rss_before = _process_rss_mib()
        frame = {}
        for _ in range(250):
            frame = world.step()
        rss_after = _process_rss_mib()
        self.assertLess(rss_after - rss_before, 25.0, f"RSS leak: {rss_before:.1f} -> {rss_after:.1f} MiB")

        lrn = frame["learning"]
        self.assertTrue(lrn["ledger_ok"])
        self.assertIn("sheaf_energy_a", lrn)
        self.assertIn("sleep_kappa_a", lrn)
        self.assertIn("glial_bypasses", lrn)
        self.assertIn("rejected_unreachable", lrn["llm"])
        self.assertIn("rejected_sheaf", lrn["llm"])
        self.assertTrue(math.isfinite(float(lrn["sleep_kappa_a"])))
        self.assertTrue(math.isfinite(float(lrn["sheaf_energy_a"])))

    def test_p4b_07_advisor_provenance_no_human_spoof_and_no_seed_overwrite(self) -> None:
        world = DualMarmosetWorld(
            seed=417,
            stage="D5",
            layout="4room",
            llm_config=LLMBridgeConfig(enabled=True),
        )
        world.teach_d6()

        # 1) Unsolicited TEACH during normal HINT wakeup must be rejected
        world.llm_bridge.mock_advisor.inject_hallucination = "TEACH: invert_color := press red"
        r_unsol = world.llm_bridge.maybe_consult(step=5, agent=world.agent_a, world=world, force=True)
        self.assertEqual(r_unsol["verdict"], "REJECTED_UNSOLICITED_TEACH")
        self.assertNotIn("invert_color", world.custom_aliases)

        # 2) Redefining an existing seed/known word must be rejected even when TEACH is allowed
        known = set(world.agent_a.vocab)
        r_exist = world.llm_bridge.parse_and_filter_response(
            "TEACH: done := door locked",
            known,
            allow_teach=True,
            expected_teach_word="done",
        )
        self.assertFalse(r_exist["ok"])
        self.assertEqual(r_exist["reason"], "REJECTED_EXISTING_WORD")

        # 3) Solicited TEACH logs truthful Advisor / LLM_PROPOSAL provenance (never Human!)
        world.llm_bridge.mock_advisor.inject_hallucination = "TEACH: shelter := no danger"
        r_ok = world.llm_bridge.maybe_consult(
            step=6, agent=world.agent_a, world=world, unknown_word="shelter", force=True
        )
        self.assertEqual(r_ok["verdict"], "QUARANTINED_ACCEPTED")
        self.assertEqual(world.custom_aliases["shelter"], "no danger")
        adv_entries = [m for m in world.dialogue_log if "shelter" in m.get("text", "")]
        self.assertEqual(len(adv_entries), 1)
        self.assertEqual(adv_entries[0]["speaker"], "Advisor")
        self.assertEqual(adv_entries[0]["src_tag"], "LLM_PROPOSAL")
        self.assertFalse(any(m.get("speaker") == "Human" for m in world.dialogue_log))
        self.assertTrue(any("ADVISOR TAUGHT: shelter := no danger" in ms["text"] for ms in world.milestones))
        self.assertFalse(any("HUMAN TAUGHT: shelter" in ms["text"] for ms in world.milestones))
        self.assertIn(".bubble-row.adv", _WEB_HTML)


if __name__ == "__main__":
    unittest.main()
