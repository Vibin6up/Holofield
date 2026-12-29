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
"""Phase 2A tests: 0o600 SHA-256 checkpoints, sleep morphogenesis, live rule revision & Observatory."""

from __future__ import annotations

import json
import os
import stat
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from holofield.checkpoint import load_world_checkpoint, save_world_checkpoint, verify_checkpoint
from holofield.evidence_ledger import EvidenceLedger
from holofield.marmoset_world import DualMarmosetWorld
from holofield.observatory import create_web_server


class TestHolofieldPhase2A(unittest.TestCase):
    def test_p2a_01_atomic_0600_checkpoint_roundtrip_and_tamper_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "checkpoint.json"
            w1 = DualMarmosetWorld(seed=2026, mode="autonomous")
            w1.fast_train(40)
            w1.teach_d6()
            w1.save_checkpoint()  # no checkpoint_dir -> None
            meta = save_world_checkpoint(w1, ckpt)
            self.assertTrue(ckpt.exists())
            self.assertEqual(stat.S_IMODE(os.stat(ckpt).st_mode), 0o600)
            self.assertGreater(int(meta["bytes"]), 1000)
            self.assertTrue(verify_checkpoint(ckpt)[0])

            w2 = DualMarmosetWorld(seed=9999, mode="autonomous")
            load_world_checkpoint(w2, ckpt)
            self.assertEqual(w2.step_num, w1.step_num)
            self.assertEqual(w2.stage, w1.stage)
            self.assertTrue(w2.taught_d6)
            self.assertLessEqual(float((w2.agent_a.w_vocal - w1.agent_a.w_vocal).abs().max().item()), 1e-12)
            self.assertLessEqual(float((w2.agent_b.w_cb - w1.agent_b.w_cb).abs().max().item()), 1e-12)
            for h_name in w1.brain_a.holons:
                wa = w1.brain_a.holons[h_name].channels[0].weight
                wb = w2.brain_a.holons[h_name].channels[0].weight
                self.assertLessEqual(float((wa - wb).abs().max().item()), 1e-12)
            for g_name in ("sensory_colliculus", "granular_pfc_planner"):
                s1 = w1.brain_a.ganglia[g_name].state
                s2 = w2.brain_a.ganglia[g_name].state
                self.assertLessEqual(float((s1 - s2).abs().max().item()), 1e-6)
                j1 = w1.brain_a.ganglia[g_name].j_sparse
                j2 = w2.brain_a.ganglia[g_name].j_sparse
                self.assertLessEqual(float((j1 - j2).abs().max().item()), 1e-6)

            # 1-byte tamper must fail verification and raise on load
            txt = ckpt.read_text(encoding="utf-8")
            ckpt.write_text(txt.replace('"MATCH_COLOR"', '"BAD_RULE___"', 1), encoding="utf-8")
            ok, msg = verify_checkpoint(ckpt)
            self.assertFalse(ok)
            self.assertIn("mismatch", msg.lower())
            with self.assertRaises(ValueError):
                load_world_checkpoint(DualMarmosetWorld(seed=1), ckpt)

    def test_p2a_02_live_rule_flip_triggers_holon_revise_belief_and_sha256_provenance(self) -> None:
        w = DualMarmosetWorld(seed=303, mode="autonomous", enable_rule_flips=True)
        hip = w.brain_a.holons["HippocampalHolon"]
        eye = torch.eye(hip.d_k, dtype=torch.float64)
        k_vw, v_vw = eye[0], eye[1]
        k_rule, v_match, v_invert = w.agent_a._rule_vectors()

        # First grounded unlock establishes MATCH_COLOR in HippocampalHolon & EvidenceLedger
        w.agent_a.belief.known_door_color = "blue"
        obs0 = w.agent_a.observe_door_unlock(step=5, door_color="blue", key_color="blue")
        self.assertLessEqual(float((hip.read("dorsal_where", k_rule) - v_match).abs().max().item()), 1e-12)

        # World rule flips -> key mismatch triggers boundary + revise_belief() + provenance link
        new_world_rule = w.flip_lever_rule()
        self.assertEqual(new_world_rule, "INVERT_COLOR")
        res = w.agent_a.observe_key_mismatch(step=12, door_color="blue", tried_key_color="blue")
        self.assertEqual(res["new_rule"], "INVERT_COLOR")
        self.assertTrue(res["boundary_fired"])
        self.assertEqual(w.agent_a.belief.believed_lever_rule, "INVERT_COLOR")
        self.assertEqual(w.agent_a.target_key_color(), "red")

        # HippocampalHolon reflects revised rule with 0.0 drift on untouched ventral_what anchors
        self.assertLessEqual(float((hip.read("dorsal_where", k_rule) - v_invert).abs().max().item()), 1e-12)
        self.assertLessEqual(float((hip.read("ventral_what", k_vw) - v_vw).abs().max().item()), 1e-12)

        prov = w.brain_a.evidence_ledger.trace_provenance(int(res["revision_entry_id"]))  # type: ignore[arg-type]
        self.assertTrue(prov["chain_valid"])
        self.assertEqual(prov["original_observation"].entry_id, obs0)  # type: ignore[union-attr]
        self.assertIsNotNone(prov["triggering_observation"])

    def test_p2a_03_continuous_sleep_morphogenesis_shy_srigl_and_auto_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            w = DualMarmosetWorld(seed=404, mode="autonomous", checkpoint_dir=tmp)
            pfc = w.brain_a.ganglia["granular_pfc_planner"]
            bytes_before = pfc.core_bytes

            # Lock sensory_colliculus with PNN and verify sleep morphogenesis leaves it untouched
            sc = w.brain_a.ganglia["sensory_colliculus"]
            sc.cp_state = "PNN_LOCKED"
            sc_j_before = sc.j_sparse.clone()

            # Trigger NREM sleep cycle on Marmoset-A
            w.brain_a.sleep.astro.buf[:, 1] = 0.72
            w.agent_a.last_cb_err_norm = 0.45
            frame = w.step()

            self.assertGreaterEqual(int(frame["learning"]["sleep_cycles"]), 1)
            self.assertGreaterEqual(int(frame["learning"]["checkpoints"]), 1)
            self.assertEqual(pfc.core_bytes, bytes_before)
            self.assertEqual(float((sc.j_sparse - sc_j_before).abs().max().item()), 0.0)
            for fname in ("checkpoint.json", "evidence_a.jsonl", "evidence_b.jsonl"):
                fp = Path(tmp) / fname
                self.assertTrue(fp.exists())
                self.assertEqual(stat.S_IMODE(os.stat(fp).st_mode), 0o600)
            self.assertTrue(EvidenceLedger.verify_file(Path(tmp) / "evidence_a.jsonl")[0])

    def test_p2a_04_overnight_o1_ring_buffers_and_auto_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            w1 = DualMarmosetWorld(seed=505, mode="autonomous", checkpoint_dir=tmp, enable_rule_flips=True)
            last_f = w1.fast_train(550)
            w1.save_checkpoint()

            # Ring buffers remain strictly bounded even past 512 ticks
            self.assertLessEqual(len(w1.history), 512)
            self.assertLessEqual(len(w1.dialogue_log), 1000)
            self.assertLessEqual(len(w1.milestones), 100)
            self.assertGreaterEqual(int(last_f["learning"]["sleep_cycles"]), 1)

            # Fresh instance auto-resumes seamlessly from checkpoint_dir
            w2 = DualMarmosetWorld(seed=111, mode="autonomous", checkpoint_dir=tmp, enable_rule_flips=True)
            self.assertEqual(w2.step_num, w1.step_num)
            self.assertEqual(w2.stage, w1.stage)
            self.assertEqual(w2.sleep_cycles, w1.sleep_cycles)
            self.assertEqual(w2.doors_opened, w1.doors_opened)
            self.assertTrue(w2.brain_a.evidence_ledger.verify_chain()[0])
            self.assertTrue(w2.brain_b.evidence_ledger.verify_chain()[0])

    def test_p2a_05_observatory_phase2_controls_flip_rule_and_save(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            srv = create_web_server(
                host="127.0.0.1",
                port=0,
                auto_step=False,
                checkpoint_dir=tmp,
                enable_rule_flips=True,
            )
            try:
                port = srv.server_address[1]
                th = threading.Thread(target=srv.serve_forever, daemon=True)
                th.start()

                req_flip = urllib.request.Request(f"http://127.0.0.1:{port}/api/control?cmd=flip_rule", method="POST")
                with urllib.request.urlopen(req_flip, timeout=3) as resp:
                    self.assertEqual(resp.status, 200)

                req_save = urllib.request.Request(f"http://127.0.0.1:{port}/api/control?cmd=save", method="POST")
                with urllib.request.urlopen(req_save, timeout=3) as resp:
                    save_res = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(save_res["ok"])
                    self.assertGreaterEqual(int(save_res["checkpoints"]), 1)

                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state", timeout=3) as resp:
                    st = json.loads(resp.read().decode("utf-8"))
                    lrn = st["learning"]
                    self.assertEqual(lrn["lever_rule"], "INVERT_COLOR")
                    self.assertIn("rule_revisions", lrn)
                    self.assertIn("sleep_cycles", lrn)
                    self.assertTrue(lrn["ledger_ok"])

                ckpt = Path(tmp) / "checkpoint.json"
                self.assertTrue(ckpt.exists())
                self.assertEqual(stat.S_IMODE(os.stat(ckpt).st_mode), 0o600)
            finally:
                srv.stop_event.set()
                srv.shutdown()
                srv.server_close()

    def test_p2a_06_live_wm_hold_engages_during_locked_door_quest(self) -> None:
        w = DualMarmosetWorld(seed=606, mode="autonomous")
        w.agent_a.belief.known_door_color = "blue"
        hip = w.brain_a.holons["HippocampalHolon"]
        eye = torch.eye(hip.d_k, dtype=torch.float64)
        k_vw, v_vw = eye[0], eye[1]
        for _ in range(12):
            w.step()
        pfc = w.brain_a.ganglia["granular_pfc_planner"]
        sq = (pfc.state * pfc.state).sum(dim=-1)
        self.assertLessEqual(float(sq.max().item()), 0.995 + 1e-6)
        self.assertLessEqual(float((hip.read("ventral_what", k_vw) - v_vw).abs().max().item()), 1e-12)

    def test_p2a_07_human_chat_and_custom_word_teach(self) -> None:
        w = DualMarmosetWorld(seed=707, mode="autonomous")
        r_chat = w.human_say("blue door locked", target="A")
        self.assertTrue(r_chat["ok"])
        self.assertEqual(r_chat["mode"], "CHAT")
        self.assertEqual(w.agent_a.belief.known_door_color, "blue")
        self.assertTrue(any(m["speaker"] == "Human" and m["text"] == "blue door locked" for m in w.dialogue_log))
        self.assertTrue(w.brain_a.evidence_ledger.verify_chain()[0])
        self.assertTrue(any(rec.source_tag == "HUMAN_TEACHER" for rec in w.brain_a.evidence_ledger.records))

        r_teach = w.human_say("water := blue drink")
        self.assertTrue(r_teach["ok"])
        self.assertEqual(r_teach["mode"], "TEACH")
        self.assertEqual(r_teach["base_drift"], 0.0)
        self.assertIn("water", w.judge.allowed_vocab)
        self.assertEqual(w.lex_a.max_base_drift(), 0.0)
        self.assertEqual(w.lex_b.max_base_drift(), 0.0)

        # Live HTTP POST /api/chat round-trip on ephemeral Web Observatory
        srv = create_web_server(host="127.0.0.1", port=0, auto_step=False)
        try:
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            payload = json.dumps({"text": "red key", "target": "B"}).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/chat",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                out = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(out["ok"])
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state", timeout=3) as resp:
                st = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(any(m["speaker"] == "Human" and m["text"] == "red key" for m in st["dialogue"]))
        finally:
            srv.stop_event.set()
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
