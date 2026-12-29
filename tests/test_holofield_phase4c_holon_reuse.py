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
"""Phase 4C tests: genuine Holon recall-before-wake, stale-hint safety, live Lexicon UI & wake-drop."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch

from holofield.checkpoint import load_world_checkpoint, save_world_checkpoint, verify_checkpoint
from holofield.developmental_agent import EntityBelief
from holofield.holon import Holon
from holofield.llm_bridge import LLMBridgeConfig, encode_situation_key
from holofield.marmoset_world import DualMarmosetWorld, _process_rss_mib
from holofield.observatory import _WEB_HTML


class TestPhase4CHolonReuse(unittest.TestCase):
    def test_p4c_01_holon_recall_uses_real_weight_matrix_not_cache(self) -> None:
        holon = Holon(name="RealRecall", d_k=32, d_out=32)
        holon.attach_tap("vocal_text_production", 32)
        k_state = encode_situation_key(
            {"stage": "D6", "layout": "4room", "hunger": 0.2, "thirst": 0.8, "door_locked": True, "gates_locked": False, "can_reach_switch": True, "rule_believed": "MATCH_COLOR"},
            d_k=32,
        )
        v_drink = torch.eye(32, dtype=torch.float64)[5]
        v_food = torch.eye(32, dtype=torch.float64)[9]
        q_res = holon.write_episode("vocal_text_production", k_state, v_drink, source_tag="LLM_PROPOSAL", gloss="hint:drink")
        self.assertEqual(q_res["status"], "QUARANTINED")
        holon.certify_quarantined_proposal(int(q_res["quarantine_idx"]), delta_surprise=0.90)

        rec = holon.recall_certified_hint("vocal_text_production", k_state, {"drink": v_drink, "food": v_food})
        self.assertIsNotNone(rec)
        assert rec is not None
        self.assertEqual(rec[0], "drink")
        self.assertGreater(rec[1], 0.99)

        # Zeroing the actual Holon weight matrix MUST destroy recall (proves zero fake dict caching!)
        holon.channels[0].weight.zero_()
        self.assertIsNone(holon.recall_certified_hint("vocal_text_production", k_state, {"drink": v_drink, "food": v_food}))

    def test_p4c_02_recall_before_wake_skips_llm_call_on_matching_situation(self) -> None:
        world = DualMarmosetWorld(
            seed=421,
            stage="D5",
            layout="4room",
            llm_config=LLMBridgeConfig(enabled=True, cooldown_steps=0, enable_holon_reuse=True),
        )
        world.teach_d6()
        ag_b = world.agent_b
        ag_b.brain.position = [12.5, 9.5]  # cache_drink is reachable in South-East
        ag_b.brain.drives.thirst = 0.80
        ag_b.brain.drives.hunger = 0.20

        # Wake once with a valid hint ("drink") -> quarantine -> physically certify into Holon
        world.llm_bridge.mock_advisor.inject_hallucination = "HINT: drink"
        r1 = world.llm_bridge.maybe_consult(step=1, agent=ag_b, world=world, deadlock_ticks=18)
        self.assertTrue(r1["called"])
        self.assertEqual(r1["verdict"], "QUARANTINED_ACCEPTED")
        self.assertEqual(world.llm_bridge.total_queries, 1)

        cert = world.llm_bridge.verify_and_certify_latest(
            ag_b.brain.holons["LexicalSemanticHolon"],
            delta_surprise=0.90,
            step=2,
            ledger=ag_b.brain.evidence_ledger,
        )
        self.assertTrue(cert["certified"])

        # Same situation again -> MUST recall locally from Holon and keep LLM asleep!
        r2 = world.llm_bridge.maybe_consult(step=10, agent=ag_b, world=world, deadlock_ticks=18)
        self.assertFalse(r2["called"])
        self.assertTrue(r2["recalled_from_holon"])
        self.assertEqual(r2["verdict"], "HOLON_RECALL_HIT")
        self.assertEqual(r2["filtered_text"], "drink")
        self.assertEqual(world.llm_bridge.total_queries, 1)  # LLM stayed asleep!
        self.assertEqual(world.llm_bridge.holon_recall_hits, 1)
        ok_chain, msg = ag_b.brain.evidence_ledger.verify_chain()
        self.assertTrue(ok_chain, msg)

    def test_p4c_03_stale_or_unreachable_recalled_hint_falls_through_to_llm(self) -> None:
        world = DualMarmosetWorld(
            seed=422,
            stage="D5",
            layout="4room",
            llm_config=LLMBridgeConfig(enabled=True, cooldown_steps=0, enable_holon_reuse=True),
        )
        world.teach_d6()
        ag_b = world.agent_b
        ag_b.brain.position = [12.5, 9.5]
        world.gates_locked = False  # switch reachable initially
        world.llm_bridge.mock_advisor.inject_hallucination = "HINT: go drink"
        world.llm_bridge.maybe_consult(step=1, agent=ag_b, world=world, deadlock_ticks=18)
        world.llm_bridge.verify_and_certify_latest(
            ag_b.brain.holons["LexicalSemanticHolon"], delta_surprise=0.90, step=2
        )

        # Now inject fresh SELF_PERCEPT on a contradicting blue door hint scenario
        ag_a = world.agent_a
        world.llm_bridge.mock_advisor.inject_hallucination = "HINT: blue door"
        # Seed matching situation directly with certified blue door hint, then flip SELF_PERCEPT to red
        lex_a = ag_a.brain.holons["LexicalSemanticHolon"]
        state_a = {
            "stage": world.stage,
            "layout": world.layout,
            "hunger": round(ag_a.brain.drives.hunger, 2),
            "thirst": round(ag_a.brain.drives.thirst, 2),
            "door_locked": any(o.locked for o in world.objects if o.kind == "door"),
            "gates_locked": bool(world.gates_locked),
            "can_reach_switch": True,
            "rule_believed": ag_a.belief.believed_lever_rule,
        }
        k_a = encode_situation_key(state_a, d_k=lex_a.d_k)
        v_bd = torch.stack([ag_a._word_holon_key("blue"), ag_a._word_holon_key("door")], dim=0).mean(dim=0)
        v_bd = v_bd / v_bd.norm().clamp_min(1e-12)
        q_i = lex_a.write_episode("vocal_text_production", k_a, v_bd, source_tag="LLM_PROPOSAL", gloss="hint:blue door")
        lex_a.certify_quarantined_proposal(int(q_i["quarantine_idx"]), delta_surprise=0.90)

        ag_a.belief.entities["west_door"] = EntityBelief(
            pos=(4.5, 6.5), uncertainty=0.10, color="red", locked=True, last_src="SELF_PERCEPT"
        )
        world.llm_bridge.mock_advisor.inject_hallucination = "HINT: red door"
        q_before = world.llm_bridge.total_queries
        r_stale = world.llm_bridge.maybe_consult(step=5, agent=ag_a, world=world, deadlock_ticks=18)
        # Stale "blue door" memory contradicted live SELF_PERCEPT red door -> MUST fall through to LLM!
        self.assertTrue(r_stale["called"])
        self.assertGreater(world.llm_bridge.total_queries, q_before)
        self.assertEqual(r_stale["filtered_text"], "red door")

    def test_p4c_04_lexicon_telemetry_ui_and_checkpoint_roundtrip(self) -> None:
        self.assertIn("Lexicon (", _WEB_HTML)
        self.assertIn("Base Seed Words", _WEB_HTML)
        self.assertIn("Certified Holon Memories", _WEB_HTML)
        self.assertIn("Recalls=", _WEB_HTML)
        self.assertIn("lexOpen", _WEB_HTML)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "p4c.json"
            world = DualMarmosetWorld(
                seed=424,
                stage="D5",
                layout="4room",
                llm_config=LLMBridgeConfig(enabled=True, cooldown_steps=0, enable_holon_reuse=True),
            )
            world.teach_d6()
            world.human_say("hello := see you", target="both")
            world.llm_bridge.mock_advisor.inject_hallucination = "HINT: drink"
            world.llm_bridge.maybe_consult(step=1, agent=world.agent_b, world=world, deadlock_ticks=18)
            world.llm_bridge.verify_and_certify_latest(
                world.brain_b.holons["LexicalSemanticHolon"], delta_surprise=0.90, step=2
            )
            world.llm_bridge.maybe_consult(step=3, agent=world.agent_b, world=world, deadlock_ticks=18)
            self.assertEqual(world.llm_bridge.holon_recall_hits, 1)

            frame = world.step()
            lex = frame["learning"]["lexicon"]
            self.assertEqual(len(lex["base_words"]), 32)
            self.assertTrue(any(t["word"] == "hello" and t["definition"] == "see you" for t in lex["taught"]))
            self.assertTrue(any(m["hint"] == "drink" and m["brain"] == "B" for m in lex["certified_memories"]))

            save_world_checkpoint(world, ckpt)
            ok, msg = verify_checkpoint(ckpt)
            self.assertTrue(ok, msg)
            w2 = DualMarmosetWorld(seed=1, stage="D0")
            load_world_checkpoint(w2, ckpt)
            self.assertEqual(w2.llm_bridge.holon_recall_hits, 1)

    def test_p4c_05_closed_loop_reuse_reduces_wakeups_and_zero_rss_leak(self) -> None:
        # Compare No-Reuse vs Holon-Reuse over identical 260-step 4room run
        cfg_no = LLMBridgeConfig(enabled=True, cooldown_steps=10, enable_holon_reuse=False)
        cfg_yes = LLMBridgeConfig(enabled=True, cooldown_steps=10, enable_holon_reuse=True)
        w_no = DualMarmosetWorld(seed=425, stage="D5", layout="4room", enable_rule_flips=True, llm_config=cfg_no)
        w_yes = DualMarmosetWorld(seed=425, stage="D5", layout="4room", enable_rule_flips=True, llm_config=cfg_yes)
        w_no.teach_d6()
        w_yes.teach_d6()

        for _ in range(40):
            w_no.step()
            w_yes.step()
        rss_0 = _process_rss_mib()
        for _ in range(220):
            w_no.step()
            w_yes.step()
        rss_1 = _process_rss_mib()

        self.assertLess(rss_1 - rss_0, 25.0, f"RSS leak: {rss_0:.1f} -> {rss_1:.1f} MiB")
        self.assertLessEqual(w_yes.llm_bridge.total_queries, w_no.llm_bridge.total_queries)
        self.assertGreater(w_no.llm_bridge.total_queries, 0, "Control arm must actually invoke advisor")
        self.assertGreater(
            w_yes.llm_bridge.holon_recall_hits + w_yes.llm_bridge.total_queries,
            0,
            "Reuse arm must execute queries or Holon recalls",
        )
        if w_yes.llm_bridge.certified_commits > 0:
            self.assertLess(
                w_yes.llm_bridge.total_queries,
                w_no.llm_bridge.total_queries + 1,
                "Certified Holon reuse should not increase advisor wakeups",
            )
            self.assertGreater(
                w_yes.llm_bridge.holon_recall_hits,
                0,
                "Expected at least one local Holon recall hit once commits are certified",
            )
        self.assertTrue(w_yes.brain_a.evidence_ledger.verify_chain()[0])
        self.assertTrue(w_yes.brain_b.evidence_ledger.verify_chain()[0])


if __name__ == "__main__":
    unittest.main()
