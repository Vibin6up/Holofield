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
"""Phase 3A tests: live dynamic spoken vocabulary, grounded directives & backward-compat checkpoints."""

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
from holofield.developmental_agent import FULL_VOCAB_34, EntityBelief
from holofield.marmoset_world import DualMarmosetWorld
from holofield.observatory import create_web_server


class TestPhase3ALiveLearning(unittest.TestCase):
    def test_p3a_01_custom_taught_word_expands_w_vocal_and_is_spoken_organically(self) -> None:
        world = DualMarmosetWorld(seed=3101, stage="D5")
        world.step()
        res = world.human_say("water := blue drink", target="both")
        self.assertTrue(res["ok"])
        self.assertEqual(res["mode"], "TEACH")
        self.assertEqual(res["word"], "water")
        self.assertEqual(res["vocab_size"], len(FULL_VOCAB_34) + 1)
        self.assertEqual(res["base_drift"], 0.0)
        self.assertEqual(world.agent_a.w_vocal.shape, (24, 35))
        self.assertEqual(world.agent_b.w_vocal.shape, (24, 35))
        self.assertEqual(world.agent_a.vocal_trace.e_rise.shape, (24, 35))
        self.assertEqual(world.agent_a.vocal_trace.e_slow.shape, (24, 35))
        self.assertIn("water", world.judge.allowed_vocab)
        self.assertIn("water", world.codec.word_vecs)

        # Place Marmoset-A near blue drink and reinforce drink context so "water" is grounded & speakable
        drink_obj = next(o for o in world.objects if o.kind == "drink")
        world.brain_a.position = [drink_obj.pos[0] + 0.5, drink_obj.pos[1] + 0.5]
        world.brain_a.drives.thirst = 0.80
        vis_a = world._visible_objects_for(world.brain_a)
        ctx_a, _, targets_a = world.agent_a.update_perception(
            vis_a, None, world.width, world.height, stage="D5"
        )
        self.assertIn("drink", targets_a)
        self.assertIn("water", targets_a)

        # Gently strengthen the taught word's column in this context to verify organic sampling & milestone
        w_idx = world.agent_a.word_to_idx["water"]
        with torch.no_grad():
            world.agent_a.w_vocal[:, w_idx] = ctx_a * 4.5
        for _ in range(20):
            world.brain_a.position = [drink_obj.pos[0] + 0.5, drink_obj.pos[1] + 0.5]
            world.brain_a.drives.thirst = 0.80
            world.step()
            if world.custom_words_spoken >= 1:
                break

        self.assertGreaterEqual(world.custom_words_spoken, 1)
        self.assertTrue(
            any('SPOKE TAUGHT WORD: "water"' in str(m["text"]) for m in world.milestones),
            f"Expected SPOKE TAUGHT WORD milestone, got {world.milestones}",
        )

    def test_p3a_02_human_directives_steer_motor_goals_and_no_danger_boosts_opal_d2(self) -> None:
        world = DualMarmosetWorld(seed=3102, stage="D5")
        world.step()

        # Seed known entities on the same side (north room y < 2.0) for deterministic reachability
        world.brain_a.position = [4.5, 1.0]
        world.agent_a.belief.entities["food"] = EntityBelief(pos=(1.5, 0.5), uncertainty=0.05, color="red")
        world.agent_a.belief.entities["danger"] = EntityBelief(pos=(3.5, 3.5), uncertainty=0.05, color="red")
        world.brain_a.drives.hunger = 0.15
        world.brain_a.drives.thirst = 0.15

        # "go food" sets directive_target="food" and steers westward toward x=1.5
        r_food = world.human_say("go food", target="A")
        self.assertTrue(r_food["ok"])
        self.assertEqual(world.agent_a.belief.directive_target, "food")
        self.assertGreater(world.agent_a.belief.directive_ttl, 0)
        act_west_counts = 0
        for _ in range(12):
            world.agent_a.belief.directive_target = "food"
            world.agent_a.belief.directive_ttl = 5
            world.brain_a.position = [4.5, 1.0]
            if world.agent_a.select_action(world.width, world.height, world.door_pos, True) == 3:
                act_west_counts += 1
        self.assertGreaterEqual(act_west_counts, 8)

        # "wait" yields action 6
        r_wait = world.human_say("wait", target="A")
        self.assertTrue(r_wait["ok"])
        self.assertEqual(world.agent_a.belief.directive_target, "wait")
        self.assertEqual(world.agent_a.select_action(world.width, world.height, world.door_pos, True), 6)

        # Record untouched HippocampalHolon ventral_what recall before warning
        hip = world.brain_a.holons["HippocampalHolon"]
        eye = torch.eye(hip.d_k, dtype=torch.float64)
        before_recall = hip.read("ventral_what", eye[0]).clone()
        nogo_before = float(world.brain_a.opal.nogo[3].item())
        tile_before = world.agent_a.danger_nogo.get((3, 3), 0.0)

        # "no go danger" boosts OpAL* D2 and danger_nogo without modifying factual Holon recall
        r_warn = world.human_say("no go danger", target="A")
        self.assertTrue(r_warn["ok"])
        self.assertTrue(r_warn["directives"]["Marmoset-A"]["opal_d2_boosted"])
        self.assertGreater(float(world.brain_a.opal.nogo[3].item()), nogo_before)
        self.assertGreater(world.agent_a.danger_nogo.get((3, 3), 0.0), tile_before)
        after_recall = hip.read("ventral_what", eye[0])
        self.assertEqual(float((after_recall - before_recall).abs().max().item()), 0.0)

    def test_p3a_03_checkpoint_preserves_dynamic_vocab_and_loads_legacy_phase2a_ckpt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir = Path(tmp)
            world = DualMarmosetWorld(seed=3103, stage="D5", checkpoint_dir=ckpt_dir)
            world.step()
            world.human_say("hello := see you", target="both")
            world.human_say("water := blue drink", target="both")
            world.custom_words_spoken = 3
            ckpt_path = world.save_checkpoint()
            self.assertIsNotNone(ckpt_path)
            assert ckpt_path is not None

            mode = stat.S_IMODE(os.stat(ckpt_path).st_mode)
            self.assertEqual(mode, 0o600)
            ok, msg = verify_checkpoint(ckpt_path)
            self.assertTrue(ok, msg)

            # Reload into a fresh world
            reloaded = DualMarmosetWorld(seed=9999, stage="D0")
            load_world_checkpoint(reloaded, ckpt_path)
            self.assertEqual(reloaded.agent_a.w_vocal.shape, (24, 36))
            self.assertEqual(reloaded.agent_b.w_vocal.shape, (24, 36))
            self.assertEqual(reloaded.agent_a.vocal_trace.e_rise.shape, (24, 36))
            self.assertEqual(reloaded.custom_words_spoken, 3)
            self.assertIn("hello", reloaded.custom_aliases)
            self.assertIn("water", reloaded.custom_aliases)
            self.assertIn("water", reloaded.judge.allowed_vocab)
            self.assertEqual(reloaded.lex_a.max_base_drift(), 0.0)
            ok_cor, _, _ = reloaded.codec.corollary_self_check({"OBJ": "water"})
            self.assertTrue(ok_cor)

            # Synthesize a legacy Phase 2A checkpoint missing vocab/custom_aliases/custom_words_spoken
            legacy_world = DualMarmosetWorld(seed=3104, stage="D5")
            legacy_world.step()
            legacy_path = ckpt_dir / "legacy_p2a.json"
            save_world_checkpoint(legacy_world, legacy_path)
            env = json.loads(legacy_path.read_text(encoding="utf-8"))
            payload = env["payload"]
            payload.pop("custom_aliases", None)
            payload.pop("custom_words_spoken", None)
            for ak in ("agent_a", "agent_b"):
                payload[ak].pop("vocab", None)
                payload[ak].pop("custom_word_roles", None)
                payload[ak].pop("custom_word_defs", None)
            env["sha256"] = _canonical_sha256(payload)
            legacy_path.write_text(json.dumps(env, sort_keys=True, separators=(",", ":")), encoding="utf-8")

            from_legacy = DualMarmosetWorld(seed=1111, stage="D0")
            load_world_checkpoint(from_legacy, legacy_path)
            self.assertEqual(from_legacy.agent_a.w_vocal.shape, (24, 34))
            self.assertEqual(len(from_legacy.agent_a.vocab), 34)
            self.assertEqual(from_legacy.custom_aliases, {})
            self.assertEqual(from_legacy.custom_words_spoken, 0)

    def test_p3a_04_human_chat_greeting_and_multiword_caregiver_feedback(self) -> None:
        world = DualMarmosetWorld(seed=3105, stage="D5")
        world.step()
        world.human_say("hello := see you", target="both")

        # Seed a recent vocal trace so caregiver feedback produces nonzero weight update
        world.agent_a.vocal_trace.step(torch.ones_like(world.agent_a.w_vocal) * 0.25)
        world.agent_a.vocal_trace.step(torch.zeros_like(world.agent_a.w_vocal))

        r_greet = world.human_say("hello", target="A")
        self.assertTrue(r_greet["ok"])
        self.assertEqual(world.agent_a.belief.human_attention_ttl, 4)
        _, _, targets = world.agent_a.update_perception([], None, world.width, world.height, stage="D5")
        self.assertIn("see", targets)
        self.assertIn("you", targets)
        self.assertIn("hello", targets)

        # Multi-word coaching ending with "yes" delivers +0.45 feedback
        r_yes = world.human_say("go food yes", target="A")
        self.assertTrue(r_yes["ok"])
        self.assertEqual(r_yes["directives"]["Marmoset-A"]["directive"], "food")
        self.assertAlmostEqual(float(r_yes["directives"]["Marmoset-A"]["feedback"]), 0.45, places=5)

        # Trailing "no" delivers -0.35 feedback
        r_no = world.human_say("go drink no", target="A")
        self.assertTrue(r_no["ok"])
        self.assertAlmostEqual(float(r_no["directives"]["Marmoset-A"]["feedback"]), -0.35, places=5)

    def test_p3a_05_observatory_live_learning_chat_and_telemetry_roundtrip(self) -> None:
        server = create_web_server(
            host="127.0.0.1", port=0, seed=3106, auto_step=False
        )
        port = server.server_address[1]
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()
        try:
            def _post_chat(payload: dict) -> dict:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/chat",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    return json.loads(resp.read().decode("utf-8"))

            r_teach = _post_chat({"text": "snack := red food", "target": "both"})
            self.assertTrue(r_teach["ok"])
            self.assertEqual(r_teach["mode"], "TEACH")
            self.assertEqual(r_teach["word"], "snack")

            r_chat = _post_chat({"text": "go food yes", "target": "A"})
            self.assertTrue(r_chat["ok"])
            self.assertEqual(r_chat["mode"], "CHAT")

            # Advance one step so /api/state reflects updated telemetry
            req_step = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/control?cmd=step", method="POST"
            )
            with urllib.request.urlopen(req_step, timeout=5) as resp:
                self.assertEqual(resp.status, 200)

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state", timeout=5) as resp:
                state = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(state["learning"]["custom_words_taught"], 1)
            self.assertIn("custom_words_spoken", state["learning"])
            self.assertTrue(state["learning"]["ledger_ok"])
        finally:
            server.stop_event.set()
            server.shutdown()
            server.server_close()

    def test_p3a_06_key_mismatch_deduces_rule_without_flip_flop(self) -> None:
        world = DualMarmosetWorld(seed=3107, stage="D5", enable_rule_flips=True)
        world.agent_a.observe_door_unlock(step=1, door_color="red", key_color="red")
        self.assertEqual(world.agent_a.belief.believed_lever_rule, "MATCH_COLOR")

        r1 = world.agent_a.observe_key_mismatch(step=5, door_color="red", tried_key_color="red")
        self.assertTrue(r1["revised"])
        self.assertEqual(r1["new_rule"], "INVERT_COLOR")
        ledger_len_after_r1 = len(world.brain_a.evidence_ledger)

        # Repeating the exact same failing key mismatch must NOT flip-flop or append ledger entries
        r2 = world.agent_a.observe_key_mismatch(step=6, door_color="red", tried_key_color="red")
        self.assertFalse(r2["revised"])
        self.assertEqual(r2["new_rule"], "INVERT_COLOR")
        self.assertIsNone(r2["revision_entry_id"])
        self.assertEqual(len(world.brain_a.evidence_ledger), ledger_len_after_r1)

        # Opposite failing mismatch deduces MATCH_COLOR and records a genuine revision
        r3 = world.agent_a.observe_key_mismatch(step=7, door_color="red", tried_key_color="blue")
        self.assertTrue(r3["revised"])
        self.assertEqual(r3["new_rule"], "MATCH_COLOR")
        self.assertGreater(len(world.brain_a.evidence_ledger), ledger_len_after_r1)


if __name__ == "__main__":
    unittest.main()
