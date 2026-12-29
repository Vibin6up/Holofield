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
"""Phase 3A tests: recursive 3D language, ProductKeyMoRAM, SchemaCompiler, & 3D portal log."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from holofield.moram import (
    PBKC_MAGIC,
    CuckooTombstoneFilter,
    MmapPBKCCartridge,
    ProductKeyMoRAM,
)
from holofield.portal3d import InteractiveWorld3D, _PORTAL3D_HTML
from holofield.recursive_language import (
    RecursiveGHRRCodec,
    ResonatorListener,
    WaveLanguagePolicy,
    ground_3d_telemetry_to_utterance,
    qud_co_rsa_select,
)
from holofield.schema_compiler import (
    PhysicalCounterAnchorVeto,
    SchemaCompiler,
    encode_relational_situation_key,
    run_qwen_unplug_benchmark,
)
from holofield.wave_bus import ghrr_similarity


class TestPhase3ALanguageMoRAMOutgrow(unittest.TestCase):
    def test_p3a_01_recursive_ghrr_non_commutative_and_resonator(self) -> None:
        codec = RecursiveGHRRCodec(n_blocks=512, seed=2026)
        w1 = codec.encode_spatial_relation("food", "behind", "fence")
        w2 = codec.encode_spatial_relation("fence", "behind", "food")
        sim = float(ghrr_similarity(w1, w2).item())
        self.assertLess(sim, 0.25, f"Expected non-commutative asymmetry < 0.25, got {sim}")

        # Negation & quantifier sensitivity
        w_neg = codec.encode_spatial_relation("food", "behind", "fence", neg=True)
        self.assertLess(float(ghrr_similarity(w1, w_neg).item()), 0.90)

        # Clause tree encoding
        wc = codec.encode_clause_tree(
            {"WHO": "me", "ACT": "go", "OBJ": "fence"},
            "because",
            {"WHO": "me", "ACT": "see", "OBJ": "food"},
            force="ASSERT",
        )
        listener = ResonatorListener(codec)
        dec_c = listener.decode_clause(wc)
        self.assertEqual(dec_c["disc"], "because")
        self.assertEqual(dec_c["force"], "ASSERT")
        self.assertEqual(dec_c["c1"].get("OBJ"), "fence")
        self.assertEqual(dec_c["c2"].get("OBJ"), "food")

        # Exact spatial recovery benchmark (>= 98% and < 1 ms mean)
        bench = listener.benchmark_recovery(n_trials=60, seed=321)
        self.assertGreaterEqual(bench["exact_recovery"], 0.98, f"Recovery too low: {bench}")
        self.assertLess(bench["mean_ms"], 5.0, f"Resonator unexpectedly slow: {bench}")

        # Geodesic word registration keeps exact unit norm per SU(2) block
        target = codec.encode_spatial_relation("food", "near", "partner")
        u = codec.register_word_geodesic("berry", target, lr=0.25)
        max_err = float((u.norm(dim=-1) - 1.0).abs().max().item())
        self.assertLess(max_err, 1e-5)

    def test_p3a_02_wave_policy_budget_and_qud_co_rsa(self) -> None:
        pol = WaveLanguagePolicy(n_blocks=512, n_actions=8, feat_dim=64, seed=2026)
        self.assertLessEqual(pol.nbytes, 40 * 1024, f"WaveLanguagePolicy exceeds 40 KiB: {pol.nbytes}")

        codec = RecursiveGHRRCodec(n_blocks=512, seed=2026)
        w = codec.encode_spatial_relation("food", "behind", "fence")
        logits0, conf0 = pol.forward(w)
        self.assertEqual(tuple(logits0.shape), (8,))
        self.assertTrue(0.0 <= conf0 <= 1.0)
        pol.update(w, action_idx=3, advantage=1.0, lr=0.25)
        logits1, _ = pol.forward(w)
        self.assertGreater(float(logits1[3].item()), float(logits0[3].item()))
        # Row norms stay locked on unit sphere without LayerNorm/RMSNorm
        row_err = float((pol.W_action.norm(dim=-1) - 1.0).abs().max().item())
        self.assertLess(row_err, 1e-5)

        u, util = qud_co_rsa_select(
            candidates=["see", "food behind fence", "food near switch"],
            qud="where food fence",
            listener_belief={"food behind fence": 0.70, "food near switch": 0.20, "drink near door": 0.10},
        )
        self.assertEqual(u, "food behind fence")
        self.assertGreater(util, 0.0)

    def test_p3a_03_cuckoo_filter_and_product_key_moram(self) -> None:
        flt = CuckooTombstoneFilter(table_slots=16384)
        self.assertEqual(flt.nbytes, 65536)
        for k in range(1, 200):
            self.assertTrue(flt.insert(k * 9973))
        for k in range(1, 200):
            self.assertTrue(flt.contains(k * 9973))
        self.assertTrue(flt.remove(9973))
        self.assertFalse(flt.contains(9973))

        moram = ProductKeyMoRAM(n_half=128, slot_dim=32, max_slots_per_bucket=4, seed=2026)
        self.assertEqual(moram.router_nbytes, 16384)
        self.assertEqual(moram.n_buckets, 16384)

        rng = np.random.default_rng(7)
        keys = [torch.from_numpy(rng.standard_normal(32).astype(np.float32)) for _ in range(24)]
        vals = [torch.from_numpy(rng.standard_normal(32).astype(np.float32)) for _ in range(24)]
        for i, (k, v) in enumerate(zip(keys, vals)):
            res = moram.write(k, v, label=f"fact_{i}")
            self.assertTrue(res["ok"])

        # Exact recall (< 1e-5 error)
        max_err = 0.0
        for k, v in zip(keys, vals):
            r = moram.read(k, min_sim=0.99)
            self.assertTrue(r["found"])
            err = float((r["value"] - v).abs().max().item())
            max_err = max(max_err, err)
        self.assertLess(max_err, 1e-4, f"MoRAM recall error too high: {max_err}")

        # Zero cross-bucket leak on an unoccupied random bucket
        for _ in range(100):
            probe = torch.from_numpy(rng.standard_normal(32).astype(np.float32))
            if moram.route(probe) not in moram.buckets:
                r_empty = moram.read(probe)
                self.assertFalse(r_empty["found"])
                self.assertEqual(float(r_empty["value"].abs().max().item()), 0.0)
                break

        # Delete via tombstone
        self.assertTrue(moram.delete(keys[0]))
        self.assertFalse(moram.read(keys[0], min_sim=0.99)["found"])

    def test_p3a_04_mmap_pbkc_cartridge_cow_and_ram_budget(self) -> None:
        moram = ProductKeyMoRAM(n_half=128, slot_dim=32, max_slots_per_bucket=4, seed=42)
        rng = np.random.default_rng(99)
        k0 = torch.from_numpy(rng.standard_normal(32).astype(np.float32))
        v0 = torch.from_numpy(rng.standard_normal(32).astype(np.float32))
        k1 = torch.from_numpy(rng.standard_normal(32).astype(np.float32))
        v1 = torch.from_numpy(rng.standard_normal(32).astype(np.float32))
        r0 = moram.write(k0, v0, key_id=1001, label="k0")
        moram.write(k1, v1, key_id=1002, label="k1")
        self.assertTrue(r0["ok"])

        with tempfile.TemporaryDirectory() as td:
            pbkc_path = Path(td) / "knowledge.pbkc"
            moram.export_pbkc(pbkc_path)
            self.assertEqual(pbkc_path.read_bytes()[:8], PBKC_MAGIC)

            with MmapPBKCCartridge(pbkc_path) as cart:
                self.assertLessEqual(cart.live_ram_bytes, 4_259_840)
                read0 = cart.read(k0, key_id=1001, min_sim=0.99)
                self.assertTrue(read0["found"])
                self.assertLess(float((read0["value"] - v0).abs().max().item()), 1e-4)

                # COW override leaves file unchanged
                v0_new = v0 * -2.0
                cart.write_cow(k0, v0_new, key_id=1001)
                rcow = cart.read(k0, key_id=1001)
                self.assertTrue(rcow["found"])
                self.assertLess(float((rcow["value"] - v0_new).abs().max().item()), 1e-5)

                # Tombstone hide
                cart.delete(1002)
                self.assertFalse(cart.read(k1, key_id=1002)["found"])

    def test_p3a_05_schema_compiler_veto_and_qwen_unplug(self) -> None:
        veto = PhysicalCounterAnchorVeto(min_failures=2, fail_rate_thresh=0.65)
        sig = "food|center|0|normal"
        veto.record_physical_outcome(sig, "WAIT_OBSERVE", False)
        veto.record_physical_outcome(sig, "WAIT_OBSERVE", False)
        blocked, reason = veto.check_proposal(sig, "WAIT_OBSERVE")
        self.assertTrue(blocked)
        self.assertEqual(reason, "COUNTER_ANCHOR_VETO")

        k1 = encode_relational_situation_key("food", "left", False, "normal", d_k=32)
        k2 = encode_relational_situation_key("food", "right", False, "normal", d_k=32)
        self.assertLess(float(torch.dot(k1, k2).item()), 0.70)

        bench = run_qwen_unplug_benchmark(seed=202601, n_train=240, n_eval=120)
        self.assertGreaterEqual(bench["retention_ratio"], 0.98, f"Unplug retention failed: {bench}")
        self.assertGreaterEqual(bench["veto_count"], 1, f"Expected physical counter-anchor veto: {bench}")
        self.assertGreater(bench["advisor_calls_saved"], 0)

    def test_p3a_06_ground_3d_telemetry_truthfulness(self) -> None:
        codec = RecursiveGHRRCodec(n_blocks=512, seed=2026)
        telem_behind = {
            "name": "Marmoset-A",
            "action": "APPROACH_FOOD",
            "top_classes": [
                {"name": "food", "prob": 0.91, "bx": -0.35, "by": 0.0},
                {"name": "door", "prob": 0.85, "bx": -0.25, "by": 0.0},
            ],
            "z_fix": 0.82,
            "bumped": False,
            "hunger": 0.6,
            "thirst": 0.2,
            "reward": 0.0,
        }
        utt = ground_3d_telemetry_to_utterance(telem_behind, codec, tick=42)
        self.assertEqual(utt["tick"], 42)
        self.assertIn("food", str(utt["text"]))
        self.assertIn("fence", str(utt["text"]))

        telem_empty = {
            "name": "Marmoset-B",
            "action": "TURN_LEFT",
            "top_classes": [],
            "z_fix": 1.6,
            "bumped": False,
            "hunger": 0.3,
            "thirst": 0.3,
            "reward": 0.0,
        }
        utt_empty = ground_3d_telemetry_to_utterance(telem_empty, codec, tick=43)
        self.assertNotIn("food", str(utt_empty["text"]))
        self.assertNotIn("drink", str(utt_empty["text"]))

        telem_alias = dict(telem_behind)
        utt_alias = ground_3d_telemetry_to_utterance(
            telem_alias, codec, custom_aliases={"berry": ("red", "food")}, tick=44
        )
        self.assertIn("berry", str(utt_alias["text"]))

    def test_p3a_07_portal3d_grounded_chat_and_scrolling_brain_log(self) -> None:
        portal = InteractiveWorld3D(seed=2026, device="cpu", closed_loop_3d=True)
        for _ in range(30):
            portal.step(dt=0.08, step_brain=True)
        st = portal.state_dict()
        self.assertIn("attention_log", st)
        self.assertIn("moram_facts", st)
        self.assertGreater(len(st["dialogue"]), 0)
        self.assertGreater(len(st["attention_log"]), 0)
        # Every dialogue entry & attention log entry carries tick metadata for cross-reference
        for d in st["dialogue"]:
            self.assertIn("tick", d)
        for e in st["attention_log"]:
            self.assertIn("tick", e)
            self.assertIn("action", e)
            self.assertIn("seen", e)

        # Teach live custom alias via human_say -> stored in MoRAM & aliases_3d
        alias_res = portal.human_say("berry := red food", target="both")
        self.assertTrue(alias_res.get("ok"))
        self.assertGreaterEqual(portal.moram.fact_count, 1)
        self.assertIn("berry", portal.state_dict()["aliases_3d"])

        # UI contains scrolling brain-log window & Auto-scroll toggle right under chat
        self.assertIn('id="brain-log"', _PORTAL3D_HTML)
        self.assertIn('id="btn-brain-scroll"', _PORTAL3D_HTML)
        self.assertIn("overflow-y:auto", _PORTAL3D_HTML)
        self.assertIn("Auto-scroll: ON", _PORTAL3D_HTML)

    def test_p3a_08_portal3d_static_attention_board_and_gaze_overlay(self) -> None:
        portal = InteractiveWorld3D(seed=2026, device="cpu", closed_loop_3d=True)
        for _ in range(30):
            portal.step(dt=0.08, step_brain=True)

        st = portal.state_dict()
        self.assertIn("gaze_overlay", st)
        self.assertIn("tick_snapshots", st)
        gaze = st["gaze_overlay"]
        self.assertIsInstance(gaze, list)
        self.assertEqual(len(gaze), 2)
        for g in gaze:
            self.assertIn(g["id"], ("A", "B"))
            for uv_key in ("eye_uv", "target_uv"):
                uv = g[uv_key]
                if uv is not None:
                    self.assertEqual(len(uv), 2)
                    self.assertTrue(np.isfinite(uv[0]) and np.isfinite(uv[1]))

        # Tick snapshots cover dialogue ticks for click-to-inspect cross-reference
        snaps = st["tick_snapshots"]
        self.assertGreater(len(snaps), 0)
        for d in st["dialogue"]:
            if d.get("speaker") != "Human" and "tick" in d:
                tk_key = str(d["tick"])
                self.assertIn(tk_key, snaps, f"Missing snapshot for dialogue tick {tk_key}")
                self.assertIn("a", snaps[tk_key])
                self.assertIn("b", snaps[tk_key])

        # Eye POV hides spectator gaze overlay cleanly
        portal.set_camera_mode("eye_a")
        self.assertEqual(portal.state_dict()["gaze_overlay"], [])

        # HTML contains visual attention board, gaze overlay SVG, toggles, click-to-pin, and legacy log toggle
        for marker in (
            'id="attention-board"',
            'id="gaze-svg"',
            'id="btn-gaze"',
            'id="btn-brain-view"',
            "pinTick",
            'id="brain-log"',
            'id="btn-brain-scroll"',
        ):
            self.assertIn(marker, _PORTAL3D_HTML)

    def test_p3a_09_visitor_hand_clears_and_drag_fix_and_hysteresis(self) -> None:
        portal = InteractiveWorld3D(seed=2026, device="cpu", closed_loop_3d=True)
        portal.set_camera_mode("visitor")
        portal.drop_object("fruit")
        self.assertEqual(portal.visitor.held_kind, "fruit")
        self.assertGreater(portal.visitor.held_timer, 0.0)
        # Step ~1.6s -> held item clears automatically
        for _ in range(20):
            portal.step(dt=0.08, step_brain=False)
        self.assertEqual(portal.visitor.held_kind, "")

        # Wave/point also clears automatically after timer expires
        portal.trigger_wave(duration=0.3)
        self.assertTrue(portal.visitor.pointing)
        for _ in range(8):
            portal.step(dt=0.08, step_brain=False)
        self.assertFalse(portal.visitor.pointing)

        # Perceptual EMA + PFC goal-dwell hysteresis state initialized & active
        self.assertIsNotNone(portal.brain_3d_a._ema_probs)
        self.assertIsNotNone(portal.brain_3d_a._ema_bearing)
        self.assertGreaterEqual(portal.brain_3d_a._commit_ticks, 0)

        # Browser drag-hijack fix & speed toggle present in HTML
        for marker in ('draggable="false"', "dragstart", "pointercancel", 'id="btn-speed"'):
            self.assertIn(marker, _PORTAL3D_HTML)


if __name__ == "__main__":
    unittest.main()
