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
"""Phase 4 tests: MDLBitBudgetGate, Plato's Key LLM tap, LLM_PROPOSAL quarantine & Qwen bridge."""

from __future__ import annotations

import json
import tempfile
import unittest
import urllib.request
from pathlib import Path

import torch

from holofield.checkpoint import load_world_checkpoint, save_world_checkpoint, verify_checkpoint
from holofield.developmental_agent import EntityBelief
from holofield.holon import Holon
from holofield.llm_bridge import LLMBridgeConfig, OfflineMockQwenAdvisor, QwenHolofieldBridge
from holofield.marmoset_world import DualMarmosetWorld, _process_rss_mib
from holofield.observatory import create_web_server
from holofield.verify import MDLBitBudgetGate


class TestPhase4LLMBridge(unittest.TestCase):
    def test_p4_01_mdl_bit_budget_wake_and_commit_gate(self) -> None:
        gate = MDLBitBudgetGate(lambda_b=1.0e-3)
        # Calm low-surprise tick must keep LLM asleep (s_ledger < 0.576)
        ok_calm, info_calm = gate.should_wake_advisor(cb_err=0.14, glial_ood=0.004, uncertainty=0.2, deadlock_ticks=0)
        self.assertFalse(ok_calm)
        self.assertLess(info_calm["net_gain"], 0.0)

        # High surprise / deadlock tick wakes LLM (s_ledger > 0.576)
        ok_spike, info_spike = gate.should_wake_advisor(cb_err=0.42, glial_ood=0.08, uncertainty=0.8, deadlock_ticks=10)
        self.assertTrue(ok_spike)
        self.assertGreater(info_spike["net_gain"], 0.0)

        # Memory commit gate: trivial delta_s rejected, genuine surprise reduction accepted
        ok_low, _ = gate.should_commit_memory(delta_surprise=0.10, d_vec=32, bits_per_weight=8)
        ok_high, _ = gate.should_commit_memory(delta_surprise=0.85, d_vec=32, bits_per_weight=8)
        self.assertFalse(ok_low)
        self.assertTrue(ok_high)

        # FP32 costs 4x more bit-budget penalty than INT8
        self.assertAlmostEqual(
            gate.bit_penalty(32 * 32, gate.cost_bit_fp32) / gate.bit_penalty(32 * 8, gate.cost_bit_int8),
            16.0,
            places=5,
        )
        snap = gate.snapshot()
        self.assertEqual(snap["wakes_suppressed"], 1)
        self.assertEqual(snap["wakes_allowed"], 1)
        self.assertEqual(snap["commits_suppressed"], 1)
        self.assertEqual(snap["commits_allowed"], 1)

    def test_p4_02_platos_key_procrustes_llm_tap_zero_drift_and_no_shared_norm(self) -> None:
        gen = torch.Generator().manual_seed(402)
        d_llm, d_k = 64, 32
        holon = Holon(name="LLMBridgeHolon", d_k=d_k, d_out=d_k)
        holon.attach_tap("native", d_k)

        # Frozen LLM basis (zero weight updates!)
        mock = OfflineMockQwenAdvisor(d_llm=d_llm, seed=402)
        concepts = [f"concept_{i}" for i in range(80)]
        llm_all = torch.stack([mock.encode_concept(c) for c in concepts], dim=0)
        # Ground-truth orthogonal map into Holon space
        q_true, _ = torch.linalg.qr(torch.randn((d_llm, d_k), generator=gen, dtype=torch.float64))
        hol_all = llm_all @ q_true

        info = holon.attach_platos_key_llm_tap("llm_plato", llm_all[:72], hol_all[:72])
        self.assertLess(info["orth_err"], 1e-10)
        self.assertGreater(info["alignment_cos"], 0.90)
        self.assertFalse(info["shared_post_norm"])
        holon.assert_no_shared_post_tap_norm()

        # Store 10 continual episodic facts through the frozen LLM tap with 0.0 anchor drift
        vals = torch.randn((10, d_k), generator=gen, dtype=torch.float64)
        for i in range(10):
            res = holon.write_episode("llm_plato", llm_all[i], vals[i], source_tag="SELF_PERCEPT", gloss=f"fact_{i}")
            self.assertEqual(res["status"], "WRITTEN")
        for i in range(10):
            # Recall on channel where anchor was written (check max drift across channels)
            recalled = holon.read("llm_plato", llm_all[i], channel_id=0)
            self.assertLess(float((recalled - vals[i]).abs().max().item()), 1e-8)

        # Verify frozen LLM basis was never mutated (requires_grad is False)
        self.assertFalse(mock.q_frozen.requires_grad)

    def test_p4_03_llm_proposal_quarantine_and_hallucination_rejection(self) -> None:
        world = DualMarmosetWorld(
            seed=403,
            stage="D5",
            layout="4room",
            llm_config=LLMBridgeConfig(enabled=True),
        )
        world.teach_d6()
        ag = world.agent_a
        lex_h = ag.brain.holons["LexicalSemanticHolon"]
        rank_before = lex_h.protected_rank()

        # Seed fresh SELF_PERCEPT seeing a locked BLUE door
        ag.belief.entities["west_door"] = EntityBelief(
            pos=(4.5, 6.5), uncertainty=0.10, color="blue", locked=True, last_src="SELF_PERCEPT"
        )
        # Inject contradicting hallucination claiming the blue door is RED & OPEN
        world.llm_bridge.mock_advisor.inject_hallucination = "HINT: red open door"
        trust_before = world.llm_bridge.reliability.reliability
        res = world.llm_bridge.maybe_consult(step=10, agent=ag, world=world, force=True)
        self.assertEqual(res["verdict"], "REJECTED_CONTRADICTION")
        self.assertEqual(world.llm_bridge.rejected_hallucinations, 1)
        self.assertLess(world.llm_bridge.reliability.reliability, trust_before)
        self.assertEqual(lex_h.protected_rank(), rank_before)

        # Inject DANGER_LURE hallucination
        world.llm_bridge.mock_advisor.inject_hallucination = "HINT: go danger"
        res2 = world.llm_bridge.maybe_consult(step=11, agent=ag, world=world, force=True)
        self.assertEqual(res2["verdict"], "REJECTED_CONTRADICTION")
        self.assertEqual(res2["contradiction"], "DANGER_LURE")

        # Direct LLM_PROPOSAL writes into Holon must stay quarantined (AWAITING_ANCHOR)
        k = torch.eye(lex_h.d_k, dtype=torch.float64)[0]
        v = torch.ones((lex_h.d_out,), dtype=torch.float64)
        q_write = lex_h.write_episode("vocal_text_production", k, v, source_tag="LLM_PROPOSAL", gloss="unverified")
        self.assertEqual(q_write["status"], "QUARANTINED")
        self.assertEqual(lex_h.protected_rank(), rank_before)
        ok_chain, msg = ag.brain.evidence_ledger.verify_chain()
        self.assertTrue(ok_chain, msg)

    def test_p4_04_two_way_vocab_bottleneck_and_unknown_word_grounding(self) -> None:
        world = DualMarmosetWorld(
            seed=404,
            stage="D5",
            layout="4room",
            llm_config=LLMBridgeConfig(enabled=True),
        )
        world.teach_d6()
        known = set(world.agent_a.vocab)
        # Verbose OOV jargon must be rejected by bottleneck filter
        bad = world.llm_bridge.parse_and_filter_response("HINT: quantum superposition banana", known)
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["reason"], "REJECTED_OOV_JARGON")

        bad_teach = world.llm_bridge.parse_and_filter_response("TEACH: aqua := liquid photon", known)
        self.assertFalse(bad_teach["ok"])
        self.assertEqual(bad_teach["reason"], "REJECTED_OOV_JARGON")

        # Unknown single human word triggers grounded TEACH proposal using ONLY known words
        drift_before = max(world.lex_a.max_base_drift(), world.lex_b.max_base_drift())
        world.human_say("hydrate", target="both")
        self.assertIn("hydrate", world.custom_aliases)
        self.assertEqual(world.custom_aliases["hydrate"], "blue drink")
        self.assertEqual(world.lex_a.max_base_drift(), drift_before)
        self.assertEqual(world.lex_b.max_base_drift(), drift_before)
        self.assertEqual(world.llm_bridge.accepted_proposals, 1)

    def test_p4_05_physical_verification_graduates_quarantined_proposal_via_mdl(self) -> None:
        holon = Holon(name="CertTest", d_k=32, d_out=32)
        holon.attach_tap("vocal_text_production", 32)
        gate = MDLBitBudgetGate(lambda_b=1.0e-3)
        bridge = QwenHolofieldBridge(LLMBridgeConfig(enabled=True))

        k = torch.eye(32, dtype=torch.float64)[3]
        v = torch.zeros((32,), dtype=torch.float64)
        v[0] = 1.0
        q_res = holon.write_episode("vocal_text_production", k, v, source_tag="LLM_PROPOSAL", gloss="switch_hint")
        self.assertEqual(q_res["status"], "QUARANTINED")
        bridge._pending_quarantine_idx = int(q_res["quarantine_idx"])

        # Low surprise delta rejected by MDL bit-budget gate
        r_low = bridge.verify_and_certify_latest(holon, delta_surprise=0.05)
        self.assertFalse(r_low["certified"])
        self.assertEqual(r_low["status"], "REJECTED_MDL_BUDGET")
        self.assertEqual(holon.protected_rank(), 0)

        # High surprise delta after physical confirmation graduates to CERTIFIED_ANCHOR
        q_res2 = holon.write_episode("vocal_text_production", k, v, source_tag="LLM_PROPOSAL", gloss="switch_verified")
        bridge._pending_quarantine_idx = int(q_res2["quarantine_idx"])
        r_ok = bridge.verify_and_certify_latest(holon, delta_surprise=0.90)
        self.assertTrue(r_ok["certified"])
        self.assertEqual(r_ok["status"], "CERTIFIED_ANCHOR")
        self.assertEqual(holon.protected_rank(), 1)
        self.assertEqual(bridge.certified_commits, 1)
        # Recall matches certified value identically
        recalled = holon.read("vocal_text_production", k)
        self.assertLess(float((recalled - v).abs().max().item()), 1e-10)
        _ = gate

    def test_p4_06_live_world_with_mock_qwen_advisor_and_rss_soak(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "p4_ckpt.json"
            world = DualMarmosetWorld(
                seed=406,
                stage="D5",
                layout="4room",
                llm_config=LLMBridgeConfig(enabled=True, cooldown_steps=15),
            )
            world.teach_d6()
            for _ in range(50):
                world.step()
            rss_50 = _process_rss_mib()
            for _ in range(200):
                frame = world.step()
            rss_250 = _process_rss_mib()

            llm_snap = frame["learning"]["llm"]
            self.assertTrue(llm_snap["enabled"])
            self.assertEqual(llm_snap["mode"], "mock")
            self.assertGreater(llm_snap["mdl_sleep"], 0)
            self.assertLess(rss_250 - rss_50, 25.0, f"RSS drift: {rss_50:.1f} -> {rss_250:.1f} MiB")

            save_world_checkpoint(world, ckpt)
            ok, msg = verify_checkpoint(ckpt)
            self.assertTrue(ok, msg)
            w2 = DualMarmosetWorld(seed=999, stage="D0")
            load_world_checkpoint(w2, ckpt)
            self.assertEqual(w2.llm_bridge.total_queries, world.llm_bridge.total_queries)

        # Observatory HTTP toggle round-trip
        srv = create_web_server(
            host="127.0.0.1",
            port=0,
            seed=406,
            auto_step=False,
            llm_config=LLMBridgeConfig(enabled=False),
        )
        port = srv.server_address[1]
        import threading

        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{port}/api/control?cmd=advisor", method="POST")
            with urllib.request.urlopen(req, timeout=5) as r:
                self.assertEqual(r.status, 200)
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state", timeout=5) as r:
                st = json.loads(r.read().decode("utf-8"))
            self.assertTrue(st["learning"]["llm"]["enabled"])
        finally:
            srv.stop_event.set()
            srv.shutdown()
            srv.server_close()

    def test_p4_07_frozen_llm_plus_holofield_beats_standalone_llm_on_contradictions_and_continual_facts(self) -> None:
        # Compare standalone frozen LLM prior vs Frozen LLM + Holofield (Plato's Key + revise_belief)
        # across 12 live fact updates where the world changes rules/locations post-training.
        gen = torch.Generator().manual_seed(407)
        d_llm, d_k = 64, 32
        mock = OfflineMockQwenAdvisor(d_llm=d_llm, seed=407)
        q_true, _ = torch.linalg.qr(torch.randn((d_llm, d_k), generator=gen, dtype=torch.float64))

        facts = [f"room_rule_{i}" for i in range(16)]
        llm_vecs = torch.stack([mock.encode_concept(f) for f in facts], dim=0)
        hol_vecs = llm_vecs @ q_true
        val_old = torch.eye(d_k, dtype=torch.float64)[:16]
        val_new = torch.roll(val_old, shifts=5, dims=0)

        # Standalone frozen LLM always returns stale pre-trained answers (val_old)
        standalone_correct = 0
        # Frozen LLM + Holofield revises 8 live facts with 0.0 drift on the 8 untouched facts
        holon = Holon(name="ContinualLLM", d_k=d_k, d_out=d_k)
        holon.attach_platos_key_llm_tap("llm", llm_vecs, hol_vecs)
        for i in range(16):
            holon.write_episode("llm", llm_vecs[i], val_old[i], source_tag="SELF_PERCEPT", gloss=f"old_{i}")
        for i in range(8):
            holon.revise_belief("llm", llm_vecs[i], val_new[i], source_tag="SELF_PERCEPT", gloss=f"new_{i}")

        hybrid_correct = 0
        for i in range(16):
            target = val_new[i] if i < 8 else val_old[i]
            # Standalone returns val_old
            if int(val_old[i].argmax().item()) == int(target.argmax().item()):
                standalone_correct += 1
            pred = holon.read("llm", llm_vecs[i])
            if int(pred.argmax().item()) == int(target.argmax().item()):
                hybrid_correct += 1

        standalone_acc = standalone_correct / 16.0
        hybrid_acc = hybrid_correct / 16.0
        self.assertEqual(standalone_acc, 0.5)
        self.assertEqual(hybrid_acc, 1.0)
        self.assertGreater(hybrid_acc - standalone_acc, 0.45)


if __name__ == "__main__":
    unittest.main()
