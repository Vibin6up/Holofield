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
"""Phase 3B tests: full Holosphere/Holon wiring, neurogenesis graduation, human vigilance & pragmatic-only."""

from __future__ import annotations

import json
import os
import stat
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

import torch

from holofield.checkpoint import _canonical_sha256, load_world_checkpoint, save_world_checkpoint, verify_checkpoint
from holofield.developmental_agent import NEURAL_VOCAL_DIM, EntityBelief
from holofield.growth import birth_dual_gradmax_spinor, graduate_or_prune_immature_spinors
from holofield.holosphere import SLOT_DORMANT, SLOT_IMMATURE, SLOT_MATURE
from holofield.marmoset_world import DualMarmosetWorld
from holofield.observatory import create_web_server


class TestPhase3BDeepGrounding(unittest.TestCase):
    def test_p3b_01_holosphere_and_all_three_holons_wired_into_speech_and_action(self) -> None:
        w = DualMarmosetWorld(seed=3201, stage="D5")
        w.step()
        hip = w.brain_a.holons["HippocampalHolon"]
        eye = torch.eye(hip.d_k, dtype=torch.float64)
        vw_before = hip.read("ventral_what", eye[0]).clone()

        # Teaching custom words populates LexicalSemanticHolon without drifting HippocampalHolon
        res = w.human_say("water := blue drink", target="both")
        self.assertTrue(res["ok"])
        self.assertGreater(w.brain_a.holons["LexicalSemanticHolon"].protected_rank(), 0)
        self.assertEqual(float((hip.read("ventral_what", eye[0]) - vw_before).abs().max().item()), 0.0)

        # Spotting danger populates SubcorticalHolon and drives query_subcortical_hazard > 0
        w.agent_a.record_subcortical_hazard(3, 3, source_tag="SELF_PERCEPT")
        self.assertGreater(w.brain_a.holons["SubcorticalHolon"].protected_rank(), 0)
        self.assertGreater(w.agent_a.query_subcortical_hazard(3, 3), 0.3)

        # extract_neural_vocal_features produces a normalized 16-D readout across ganglia + all 3 Holons
        feat = w.agent_a.extract_neural_vocal_features()
        self.assertEqual(feat.shape, (NEURAL_VOCAL_DIM,))
        self.assertGreater(float(feat.norm().item()), 0.99)
        self.assertEqual(float(feat[12].item()) > 0.0, True)

        # Delayed dopamine updates w_neural_vocal
        before_wn = w.agent_a.w_neural_vocal.clone()
        mask = torch.zeros((len(w.agent_a.vocab),), dtype=torch.float32)
        mask[w.agent_a.word_to_idx["water"]] = 1.0
        w.agent_a.neural_vocal_trace.step(torch.outer(feat, mask))
        w.agent_a.neural_vocal_trace.step(torch.zeros_like(w.agent_a.w_neural_vocal))
        elig = w.agent_a.apply_delayed_vocal_feedback(0.75, grounded_hit=True, yoked=False, advance_trace=False)
        self.assertGreater(elig, 0.0)
        self.assertGreater(float((w.agent_a.w_neural_vocal - before_wn).abs().max().item()), 0.0)

    def test_p3b_02_neurogenesis_graduates_useful_immature_spinors_and_prunes_idle(self) -> None:
        w = DualMarmosetWorld(seed=3202, stage="D5")
        pfc = w.brain_a.ganglia["granular_pfc_planner"]
        sc = w.brain_a.ganglia["sensory_colliculus"]
        sc.cp_state = "PNN_LOCKED"
        bytes_before = pfc.core_bytes

        r1 = birth_dual_gradmax_spinor(pfc)
        r2 = birth_dual_gradmax_spinor(pfc)
        self.assertTrue(r1["woken"] and r2["woken"])
        s_hi = int(r1["slot"])
        s_lo = int(r2["slot"])
        with torch.no_grad():
            pfc.nmda_survival[s_hi] = 0.85
            pfc.nmda_survival[s_lo] = 0.02

        graduated_all = []
        pruned_all = []
        for _ in range(4):
            out = graduate_or_prune_immature_spinors(
                pfc, da_credit=0.0, min_mature_age=3.0, min_survival_credit=0.40, theta_surv=0.35
            )
            graduated_all.extend(out["graduated"])
            pruned_all.extend(out["pruned"])

        self.assertIn(s_hi, graduated_all)
        self.assertIn(s_lo, pruned_all)
        self.assertEqual(int(pfc.slot_state[s_hi].item()), SLOT_MATURE)
        self.assertGreater(float(pfc.w_out[s_hi].abs().max().item()), 0.0)
        self.assertEqual(int(pfc.slot_state[s_lo].item()), SLOT_DORMANT)
        self.assertEqual(pfc.core_bytes, bytes_before)

        # Locked PNN ganglion is completely untouched
        locked_out = graduate_or_prune_immature_spinors(sc, da_credit=1.0)
        self.assertTrue(locked_out["skipped_locked"])

    def test_p3b_03_human_epistemic_vigilance_catches_lies_pushes_back_and_enters_skeptical_mode(self) -> None:
        w = DualMarmosetWorld(seed=3203, stage="D5")
        w.step()
        # Seed fresh SELF_PERCEPT of locked blue door + food
        w.agent_a.belief.entities["door"] = EntityBelief(
            pos=(4.5, 2.5), uncertainty=0.05, color="blue", locked=True, last_src="SELF_PERCEPT"
        )
        w.agent_a.belief.known_door_color = "blue"
        w.agent_a.belief.entities["food"] = EntityBelief(
            pos=(1.5, 0.5), uncertainty=0.05, color="red", locked=False, last_src="SELF_PERCEPT"
        )
        trust_0 = w.agent_a.human_reliability.reliability

        # 1. Direct color lie vs live SELF_PERCEPT
        r_lie = w.human_say("red door locked", target="A")
        self.assertEqual(r_lie["directives"]["Marmoset-A"]["directive"], "REJECTED_CONTRADICTION")
        self.assertEqual(r_lie["directives"]["Marmoset-A"]["pushback"], "no blue door")
        self.assertEqual(w.agent_a.belief.known_door_color, "blue")
        self.assertLess(w.agent_a.human_reliability.reliability, trust_0)
        self.assertGreaterEqual(w.contradictions_caught, 1)
        self.assertTrue(w.brain_a.evidence_ledger.verify_chain()[0])
        self.assertTrue(
            any(rec.payload.get("kind") == "HUMAN_CONTRADICTION" for rec in w.brain_a.evidence_ledger.records)
        )

        # 2. Direct danger lure rejected
        r_lure = w.human_say("go danger", target="A")
        self.assertEqual(r_lure["directives"]["Marmoset-A"]["contradiction"], "DANGER_LURE")
        self.assertEqual(r_lure["directives"]["Marmoset-A"]["pushback"], "no danger")

        # 3. Repeated lies drop trust below 0.45 -> skeptical gate ignores motor directives
        for _ in range(8):
            w.human_say("red door locked", target="A")
        self.assertLess(w.agent_a.human_reliability.reliability, 0.45)
        r_skep = w.human_say("go food", target="A")
        self.assertEqual(r_skep["directives"]["Marmoset-A"]["directive"], "SKEPTICAL_IGNORED")
        self.assertIsNone(w.agent_a.belief.directive_target)

        # 4. Truthful claims matching SELF_PERCEPT rebuild trust
        trust_low = w.agent_a.human_reliability.reliability
        for _ in range(10):
            w.human_say("blue door locked", target="A")
        self.assertGreater(w.agent_a.human_reliability.reliability, trust_low)

    def test_p3b_04_pragmatic_only_mode_learns_without_perceptual_target_grading(self) -> None:
        w = DualMarmosetWorld(seed=3204, stage="D5", pragmatic_only=True)
        w_init = w.agent_a.w_vocal.clone()
        wn_init = w.agent_a.w_neural_vocal.clone()
        last = {}
        for _ in range(60):
            last = w.step()
        self.assertTrue(last["learning"]["pragmatic_only"])
        self.assertGreaterEqual(last["learning"]["pragmatic_rewards"], 1)
        self.assertGreater(float((w.agent_a.w_vocal - w_init).abs().max().item()), 0.0)
        self.assertGreater(float((w.agent_a.w_neural_vocal - wn_init).abs().max().item()), 0.0)

    def test_p3b_05_checkpoint_roundtrip_and_real_live_ckpt_upgrade(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir = Path(tmp)
            w = DualMarmosetWorld(seed=3205, stage="D5", checkpoint_dir=ckpt_dir, pragmatic_only=True)
            w.step()
            w.human_say("hello := see you", target="both")
            w.human_say("water := blue drink", target="both")
            w.agent_a.record_subcortical_hazard(3, 3, source_tag="SELF_PERCEPT")
            w.agent_a.belief.entities["door"] = EntityBelief(
                pos=(4.5, 2.5), uncertainty=0.05, color="blue", locked=True, last_src="SELF_PERCEPT"
            )
            w.human_say("red door locked", target="A")
            w.neurogenesis_graduated = 2
            ckpt = w.save_checkpoint()
            assert ckpt is not None
            self.assertEqual(stat.S_IMODE(os.stat(ckpt).st_mode), 0o600)
            ok, msg = verify_checkpoint(ckpt)
            self.assertTrue(ok, msg)

            w2 = DualMarmosetWorld(seed=999, stage="D0")
            load_world_checkpoint(w2, ckpt)
            self.assertTrue(w2.pragmatic_only)
            self.assertEqual(w2.neurogenesis_graduated, 2)
            self.assertEqual(w2.contradictions_caught, 1)
            self.assertLess(w2.agent_a.human_reliability.reliability, 0.80)
            self.assertGreater(w2.brain_a.holons["LexicalSemanticHolon"].protected_rank(), 0)
            self.assertGreater(w2.brain_a.holons["SubcorticalHolon"].protected_rank(), 0)
            self.assertEqual(w2.agent_a.w_neural_vocal.shape, (NEURAL_VOCAL_DIM, len(w2.agent_a.vocab)))

            # Synthesize a legacy Phase 3A checkpoint missing Phase 3B fields
            leg_path = ckpt_dir / "legacy_p3a.json"
            save_world_checkpoint(w, leg_path)
            env = json.loads(leg_path.read_text(encoding="utf-8"))
            p = env["payload"]
            for k in ("pragmatic_only", "pragmatic_rewards", "neurogenesis_graduated", "neurogenesis_pruned", "contradictions_caught"):
                p.pop(k, None)
            for ak in ("agent_a", "agent_b"):
                for k in ("w_neural_vocal", "recorded_hazard_tiles", "recorded_lexical_words", "human_reliability"):
                    p[ak].pop(k, None)
            env["sha256"] = _canonical_sha256(p)
            leg_path.write_text(json.dumps(env, sort_keys=True, separators=(",", ":")), encoding="utf-8")

            w3 = DualMarmosetWorld(seed=777, stage="D0")
            load_world_checkpoint(w3, leg_path)
            self.assertEqual(w3.agent_a.w_neural_vocal.shape, (NEURAL_VOCAL_DIM, len(w3.agent_a.vocab)))
            self.assertAlmostEqual(w3.agent_a.human_reliability.reliability, 0.80, places=4)

        # Read-only upgrade smoke check on real saved live checkpoint if present
        live_ckpt = Path(".holofield_state/live/checkpoint.json")
        if live_ckpt.exists():
            w_live = DualMarmosetWorld(seed=1, stage="D0")
            load_world_checkpoint(w_live, live_ckpt)
            if w_live.custom_aliases:
                self.assertGreater(w_live.brain_a.holons["LexicalSemanticHolon"].protected_rank(), 0)

    def test_p3b_06_observatory_pragmatic_toggle_and_contradiction_ui_roundtrip(self) -> None:
        srv = create_web_server(host="127.0.0.1", port=0, seed=3206, auto_step=False)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            req_p = urllib.request.Request(f"http://127.0.0.1:{port}/api/control?cmd=pragmatic", method="POST")
            with urllib.request.urlopen(req_p, timeout=5) as resp:
                self.assertEqual(resp.status, 200)

            srv.world.agent_a.belief.entities["door"] = EntityBelief(  # type: ignore[attr-defined]
                pos=(4.5, 2.5), uncertainty=0.05, color="blue", locked=True, last_src="SELF_PERCEPT"
            )
            req_chat = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/chat",
                data=json.dumps({"text": "red door locked", "target": "A"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_chat, timeout=5) as resp:
                out = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(len(out["contradictions"]), 1)

            req_step = urllib.request.Request(f"http://127.0.0.1:{port}/api/control?cmd=step", method="POST")
            with urllib.request.urlopen(req_step, timeout=5) as resp:
                self.assertEqual(resp.status, 200)

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state", timeout=5) as resp:
                st = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(st["learning"]["pragmatic_only"])
            self.assertGreaterEqual(st["learning"]["contradictions_caught"], 1)
            self.assertLess(st["learning"]["human_trust_a"], 0.80)
        finally:
            srv.stop_event.set()
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
