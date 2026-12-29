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
"""Phase 3C tests: 4-room cooperative world, dual-hemisphere split & GPU population evolution."""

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

from holofield.checkpoint import load_world_checkpoint, verify_checkpoint
from holofield.gpu_batched_world import BatchedGPUMarmosetWorld
from holofield.hemispheres import DualHemisphereController
from holofield.marmoset_world import DualMarmosetWorld
from holofield.observatory import create_web_server


class TestPhase3CFourRoomAndHemispheres(unittest.TestCase):
    def test_p3c_01_four_room_world_walls_switch_gates_and_coop_doors(self) -> None:
        w = DualMarmosetWorld(seed=3301, stage="D5", layout="4room")
        self.assertEqual(w.layout, "4room")
        self.assertEqual(w.width, 16)
        self.assertEqual(w.height, 12)
        self.assertEqual(w.wall_y, 6.0)
        self.assertEqual(w.wall_x, 8.0)
        self.assertTrue(w.gates_locked)

        # Locked vertical wall at x=8.0 must block Marmoset-A from crossing into NE room
        w.brain_a.position = [7.7, 3.5]
        frame = None
        for _ in range(10):
            if w.gates_locked:
                self.assertLessEqual(w.brain_a.position[0], 8.0)
            frame = w.step()
            if not w.gates_locked:
                break

        # Place Marmoset-A directly on the cooperative switch and verify it unlocks both gates
        sw = next(o for o in w.objects if o.kind == "switch")
        sw.locked = True
        w.gates_locked = True
        w.brain_a.position = [sw.pos[0] + 0.5, sw.pos[1] + 0.5]
        frame = w.step()
        self.assertFalse(w.gates_locked)
        self.assertGreaterEqual(w.switches_activated, 1)
        self.assertTrue(
            all(not o.locked for o in w.objects if o.kind == "gate"),
            "Expected all vertical gates unlocked after switch activation",
        )
        self.assertTrue(
            any(rec.payload.get("kind") == "SWITCH_ACTIVATED" for rec in w.brain_a.evidence_ledger.records)
        )
        self.assertEqual(frame["room"]["layout"], "4room")
        self.assertEqual(len(frame["room"]["walls"]), 2)

        # Run additional ticks to confirm zero crashes and valid positions within [0, 16] x [0, 12]
        for _ in range(40):
            w.step()
            for br in (w.brain_a, w.brain_b):
                self.assertTrue(0.0 <= br.position[0] <= 16.0)
                self.assertTrue(0.0 <= br.position[1] <= 12.0)

    def test_p3c_02_dual_hemisphere_logic_vs_creative_modulation_and_callosal_coherence(self) -> None:
        ctrl = DualHemisphereController()
        pfc_h3 = torch.zeros((16, 3), dtype=torch.float32)
        pfc_h3[:, 0] = 0.25
        soc_su2 = torch.zeros((20, 4), dtype=torch.float32)
        soc_su2[:, 0] = 1.0

        # Calm / low error pushes toward LOGIC
        mod_logic = {}
        for _ in range(12):
            mod_logic = ctrl.step_callosal_bridge(pfc_h3, soc_su2, cb_err=0.05, mean_uncertainty=0.1, surprise_spike=False)
        self.assertGreaterEqual(ctrl.alpha_logic, 0.56)
        self.assertEqual(ctrl.dominant, "LOGIC")
        self.assertTrue(0.0 <= mod_logic["callosal_coherence"] <= 1.0)

        # Surprise spike + high error + uncertainty shifts toward CREATIVE with higher epistemic gain
        mod_creat = {}
        for _ in range(12):
            mod_creat = ctrl.step_callosal_bridge(pfc_h3, soc_su2, cb_err=0.75, mean_uncertainty=1.8, surprise_spike=True)
        self.assertLessEqual(ctrl.alpha_logic, 0.44)
        self.assertEqual(ctrl.dominant, "CREATIVE")
        self.assertGreater(mod_creat["epistemic_mult"], mod_logic["epistemic_mult"])
        self.assertGreater(mod_creat["vocal_temp_mult"], mod_logic["vocal_temp_mult"])
        ctrl.record_breakthrough()
        self.assertEqual(ctrl.creative_breakthroughs, 1)

    def test_p3c_03_live_layout_switch_preserves_brains_holons_and_custom_vocab(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir = Path(tmp)
            w = DualMarmosetWorld(seed=3303, stage="D5", layout="2room", checkpoint_dir=ckpt_dir)
            w.step()
            w.human_say("water := blue drink", target="both")
            hip = w.brain_a.holons["HippocampalHolon"]
            eye = torch.eye(hip.d_k, dtype=torch.float64)
            vw_before = hip.read("ventral_what", eye[0]).clone()
            w_voc_before = w.agent_a.w_vocal.clone()

            sw_res = w.switch_layout("4room")
            self.assertEqual(sw_res["layout"], "4room")
            self.assertEqual(w.width, 16)
            self.assertEqual(w.height, 12)
            self.assertEqual(w.agent_a.w_vocal.shape, (24, 35))
            self.assertEqual(float((w.agent_a.w_vocal - w_voc_before).abs().max().item()), 0.0)
            self.assertIn("water", w.custom_aliases)
            self.assertGreater(w.brain_a.holons["LexicalSemanticHolon"].protected_rank(), 0)
            self.assertEqual(float((hip.read("ventral_what", eye[0]) - vw_before).abs().max().item()), 0.0)

            w.brain_a.hemispheres.alpha_logic = 0.41
            w.brain_a.hemispheres.creative_breakthroughs = 2
            ckpt = w.save_checkpoint()
            assert ckpt is not None
            self.assertEqual(stat.S_IMODE(os.stat(ckpt).st_mode), 0o600)
            ok, msg = verify_checkpoint(ckpt)
            self.assertTrue(ok, msg)

            w2 = DualMarmosetWorld(seed=999, stage="D0")
            load_world_checkpoint(w2, ckpt)
            self.assertEqual(w2.layout, "4room")
            self.assertEqual(w2.width, 16)
            self.assertEqual(w2.height, 12)
            self.assertAlmostEqual(w2.brain_a.hemispheres.alpha_logic, 0.41, places=3)
            self.assertEqual(w2.brain_a.hemispheres.creative_breakthroughs, 2)

    def test_p3c_04_batched_gpu_four_room_evolution_and_custom_vocab_safe_import(self) -> None:
        cont = BatchedGPUMarmosetWorld(batch_size=128, device="cpu", seed=3304, control_mode="contingent", layout="4room")
        yoke = BatchedGPUMarmosetWorld(batch_size=128, device="cpu", seed=3304, control_mode="yoked", layout="4room")
        rc = cont.evolve_generations(n_generations=2, steps_per_gen=20, elite_frac=0.20, mutation_std=0.04)
        ry = yoke.evolve_generations(n_generations=2, steps_per_gen=20, elite_frac=0.20, mutation_std=0.04)
        self.assertEqual(rc["layout"], "4room")
        self.assertGreater(rc["history"][-1]["mean_acc"], ry["history"][-1]["mean_acc"])
        self.assertGreater(rc["history"][-1]["switches"], 0)

        live = DualMarmosetWorld(seed=3304, stage="D5", layout="4room")
        live.human_say("water := blue drink", target="both")
        custom_col_before = live.agent_a.w_vocal[:, 34].clone()
        imp = cont.import_weights_into_world(live)
        self.assertEqual(imp["preserved_custom_cols"], 1)
        self.assertEqual(float((live.agent_a.w_vocal[:, 34] - custom_col_before).abs().max().item()), 0.0)

    def test_p3c_05_observatory_layout_toggle_and_four_room_walls_payload(self) -> None:
        srv = create_web_server(host="127.0.0.1", port=0, seed=3305, auto_step=False)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{port}/api/control?cmd=layout", method="POST")
            with urllib.request.urlopen(req, timeout=5) as resp:
                self.assertEqual(resp.status, 200)
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state", timeout=5) as resp:
                st = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(st["room"]["layout"], "4room")
            self.assertEqual(st["room"]["width"], 16)
            self.assertEqual(st["room"]["height"], 12)
            self.assertEqual(len(st["room"]["walls"]), 2)
            self.assertIn("alpha_logic_a", st["learning"])
        finally:
            srv.stop_event.set()
            srv.shutdown()
            srv.server_close()

    def test_p3c_06_real_live_ckpt_upgrades_cleanly_to_four_room(self) -> None:
        live_ckpt = Path(".holofield_state/live/checkpoint.json")
        if not live_ckpt.exists():
            self.skipTest("no live checkpoint present")
        w = DualMarmosetWorld(seed=1, stage="D0")
        load_world_checkpoint(w, live_ckpt)
        aliases_before = dict(w.custom_aliases)
        w.switch_layout("4room")
        for _ in range(10):
            w.step()
        self.assertEqual(w.layout, "4room")
        self.assertEqual(w.custom_aliases, aliases_before)
        self.assertTrue(w.brain_a.evidence_ledger.verify_chain()[0])
        self.assertTrue(w.brain_b.evidence_ledger.verify_chain()[0])
        if aliases_before:
            self.assertGreater(w.brain_a.holons["LexicalSemanticHolon"].protected_rank(), 0)

    def test_p3c_07_alphanumeric_multiword_alias_and_quadrant_directive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            w = DualMarmosetWorld(seed=3307, stage="D5", layout="4room", checkpoint_dir=tmp)
            w.step()
            r_teach = w.human_say("room1 := you go north west", target="both")
            self.assertTrue(r_teach["ok"], r_teach)
            self.assertEqual(r_teach["word"], "room1")
            self.assertEqual(r_teach["definition"], "you go north west")
            self.assertEqual(r_teach["base_drift"], 0.0)
            self.assertIn("room1", w.judge.allowed_vocab)
            self.assertEqual(w.agent_a.w_vocal.shape, (24, 35))

            r_cmd = w.human_say("room1", target="A")
            self.assertTrue(r_cmd["ok"])
            self.assertEqual(r_cmd["directives"]["Marmoset-A"]["directive"], "quad_nw")
            self.assertEqual(w.agent_a.belief.directive_target, "quad_nw")

            ckpt = w.save_checkpoint()
            assert ckpt is not None
            w2 = DualMarmosetWorld(seed=1, stage="D0")
            load_world_checkpoint(w2, ckpt)
            self.assertEqual(w2.custom_aliases.get("room1"), "you go north west")
            self.assertEqual(w2.agent_a.w_vocal.shape, (24, 35))
            self.assertIn("room1", w2.judge.allowed_vocab)

    def test_p3c_08_prereserved_hungry_thirsty_inherit_seed_weights_and_quadrant_grounding(self) -> None:
        w = DualMarmosetWorld(seed=3308, stage="D5", layout="4room")
        with torch.no_grad():
            w.agent_a.w_vocal[:, w.agent_a.word_to_idx["need"]] = 1.2
            w.agent_a.w_vocal[:, w.agent_a.word_to_idx["food"]] = 0.8
            w.agent_a.w_vocal[:, w.agent_a.word_to_idx["hungry"]].zero_()
        w.human_say("hungry := need food", target="both")
        self.assertGreater(float(w.agent_a.w_vocal[:, w.agent_a.word_to_idx["hungry"]].norm().item()), 0.5)

        w.human_say("room1 := you go north west", target="both")
        w.human_say("room2 := you go south east", target="both")

        # In NW quadrant: room1 grounded, room2 NOT grounded
        w.brain_a.position = [2.5, 2.5]
        _, _, targets_nw = w.agent_a.update_perception([], None, w.width, w.height, stage="D6")
        self.assertIn("room1", targets_nw)
        self.assertNotIn("room2", targets_nw)

        # In SE quadrant: room2 grounded, room1 NOT grounded
        w.brain_a.position = [13.0, 10.0]
        _, _, targets_se = w.agent_a.update_perception([], None, w.width, w.height, stage="D6")
        self.assertIn("room2", targets_se)
        self.assertNotIn("room1", targets_se)

    def test_p3c_09_four_room_respawn_always_places_switch_in_occupied_quadrant(self) -> None:
        w = DualMarmosetWorld(seed=3309, stage="D5", layout="4room")
        placements = [
            ([2.5, 2.5], [2.5, 9.5]),
            ([13.0, 2.5], [13.0, 9.5]),
            ([2.5, 2.5], [13.0, 2.5]),
            ([2.5, 9.5], [13.0, 9.5]),
        ]
        for i in range(12):
            pa, pb = placements[i % len(placements)]
            w.brain_a.position = list(pa)
            w.brain_b.position = list(pb)
            w._respawn_episode_objects()
            sw = next(o for o in w.objects if o.kind == "switch")
            occ = {
                w._quadrant_of(w.brain_a.position[0], w.brain_a.position[1]),
                w._quadrant_of(w.brain_b.position[0], w.brain_b.position[1]),
            }
            self.assertIn(w._quadrant_of(sw.pos[0] + 0.5, sw.pos[1] + 0.5), occ)

    def test_p3c_10_callosum_fiber_invariance_and_bidirectional_sync(self) -> None:
        from holofield.connectome import MarmosetBrain
        from holofield.spinor_math import cayley_fiber_rotor, quat_mul, random_unit_su2

        # 1. Exact U(1) Hopf fiber invariance on callosal_coherence
        gen = torch.Generator().manual_seed(3310)
        pfc_h3 = torch.randn((22, 3), generator=gen, dtype=torch.float32) * 0.25
        soc_su2 = random_unit_su2((34,), generator=gen, dtype=torch.float32)
        fiber_angs = torch.randn((34,), generator=gen, dtype=torch.float32) * 1.7
        soc_rotated = quat_mul(soc_su2, cayley_fiber_rotor(fiber_angs))

        c_base = DualHemisphereController(callosal_coherence=0.50)
        c_rot = DualHemisphereController(callosal_coherence=0.50)
        r_base = c_base.step_callosal_bridge(pfc_h3, soc_su2, cb_err=0.1, mean_uncertainty=0.2)
        r_rot = c_rot.step_callosal_bridge(pfc_h3, soc_rotated, cb_err=0.1, mean_uncertainty=0.2)
        self.assertLess(abs(r_base["callosal_coherence"] - r_rot["callosal_coherence"]), 1e-4)

        # 2. Bidirectional synchronization in calm LOGIC mode with misaligned starting hemispheres
        br = MarmosetBrain(name="SyncCheck", layer=2, seed=3310, bilateral_v4=False)
        pfc_g = br.ganglia["granular_pfc_planner"]
        soc_g = br.ganglia["social_other_tracker"]
        with torch.no_grad():
            # Push PFC to +x in H^3 and Social to antipodal Hopf direction in S^3
            pfc_g.state.fill_(0.0)
            pfc_g.state[:, 0] = 0.55
            pfc_g.last_anchor.copy_(pfc_g.state)
            soc_g.state.fill_(0.0)
            soc_g.state[:, 1] = 1.0  # hopf_project_s2((0,1,0,0)) = (0,0,-1), orthogonal to +x!
            soc_g.last_anchor.copy_(soc_g.state)
            soc_g.state.copy_(torch.tensor([0.0, 0.70710678, 0.0, 0.70710678], dtype=soc_g.state.dtype).expand_as(soc_g.state))
            soc_g.last_anchor.copy_(soc_g.state)
        br.hemispheres.alpha_logic = 0.72
        br.hemispheres.callosal_coherence = 0.10
        init_res = br.hemispheres.step_callosal_bridge(pfc_g.state, soc_g.state, cb_err=0.05, mean_uncertainty=0.1)
        initial_coh = init_res["callosal_coherence"]
        self.assertLess(initial_coh, 0.50)

        for _ in range(35):
            br.step_brain()
            br.hemispheres.step_callosal_bridge(pfc_g.state, soc_g.state, cb_err=0.05, mean_uncertainty=0.1, surprise_spike=False)

        final_coh = br.hemispheres.callosal_coherence
        self.assertGreater(final_coh, initial_coh + 0.15)
        self.assertGreater(final_coh, 0.70)
        self.assertLess(float((soc_g.state.norm(dim=-1) - 1.0).abs().max().item()), 1e-5)
        self.assertLessEqual(float((pfc_g.state * pfc_g.state).sum(dim=-1).max().item()), 0.995)

        # 3. Mode-dependent coupling asymmetry: LOGIC favors L->C, CREATIVE favors C->L
        br.hemispheres.alpha_logic = 0.72
        k_log = br.hemispheres.couple_hemispheres(pfc_g, soc_g)
        self.assertGreater(k_log["k_l2c"], k_log["k_c2l"])
        br.hemispheres.alpha_logic = 0.32
        k_cre = br.hemispheres.couple_hemispheres(pfc_g, soc_g)
        self.assertGreater(k_cre["k_c2l"], k_cre["k_l2c"])

    def test_p3c_11_four_room_respawn_and_resume_always_keep_required_key_reachable(self) -> None:
        for rule in ("MATCH_COLOR", "INVERT_COLOR"):
            for pa, pb, expected_half in (
                ([2.5, 2.5], [12.5, 3.0], "N"),
                ([2.5, 9.0], [12.5, 9.5], "S"),
            ):
                w = DualMarmosetWorld(seed=3311, stage="D6", layout="4room")
                w.lever_rule = rule
                w.brain_a.position = list(pa)
                w.brain_b.position = list(pb)
                w._respawn_episode_objects()
                eff_key = w.effective_required_key_color
                matching = [
                    o for o in w.objects
                    if o.kind == "key"
                    and o.color == eff_key
                    and ("N" if (o.pos[1] + 0.5) < w.wall_y else "S") == expected_half
                ]
                self.assertTrue(matching, f"No reachable key for rule={rule}, half={expected_half}, eff={eff_key}")

        # Deadlocked checkpoint rescue on load
        from holofield.checkpoint import save_world_checkpoint

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "deadlocked.json"
            w = DualMarmosetWorld(seed=3312, stage="D6", layout="4room")
            w.lever_rule = "MATCH_COLOR"
            w.brain_a.position = [5.35, 2.35]
            w.brain_b.position = [7.50, 3.35]
            w.required_key_color = "blue"
            for o in w.objects:
                if o.kind == "door":
                    o.color = "blue"
                    o.locked = True
                elif o.kind == "key" and o.color == "red":
                    o.pos = (9, 3)
                elif o.kind == "key" and o.color == "blue":
                    o.pos = (5, 7)
            save_world_checkpoint(w, ckpt)

            w2 = DualMarmosetWorld(seed=999, stage="D0", layout="4room")
            load_world_checkpoint(w2, ckpt)
            self.assertEqual(w2.effective_required_key_color, "red")
            self.assertEqual(w2.required_key_color, "red")
            for o in w2.objects:
                if o.kind == "door":
                    self.assertEqual(o.color, "red")


if __name__ == "__main__":
    unittest.main()
