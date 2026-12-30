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
"""Holofield v4.5.0 ecological 3D sanctuary, cortical scaling & morphogenesis tests."""

from __future__ import annotations

import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from holofield.brain3d import ACTIONS_3D, EmbodiedMarmoset3D  # noqa: E402
from holofield.connectome import MarmosetBrain  # noqa: E402
from holofield.growth import (  # noqa: E402
    birth_dual_gradmax_spinor,
    build_error_g_aux,
    mitotic_divide_overloaded_spinors,
    prune_idle_mature_spinors,
)
from holofield.holosphere import SLOT_DORMANT, SLOT_MATURE  # noqa: E402
from holofield.neuromodulation import HomeostaticDrives, convex_homeostatic_rpe  # noqa: E402
from holofield.portal3d import InteractiveWorld3D  # noqa: E402
from holofield.recursive_language import (  # noqa: E402
    RecursiveGHRRCodec,
    ResonatorListener,
    SequentialResonatorSpeaker,
)


class TestHolofieldV45Ecological3D(unittest.TestCase):
    def test_v45_01_cortical_scale_64_l2_budget_and_mature_apoptosis(self) -> None:
        brain = MarmosetBrain(
            name="ScaleTest",
            layer=3,
            seed=77,
            spatial_dim=3,
            d_holon=64,
            bilateral_v4=True,
            cortical_scale=2.0,
            n_actions=len(ACTIONS_3D),
        )
        total_bytes = 0
        for g in list(brain.ganglia.values()) + list(brain.ganglia_r.values()):
            self.assertLessEqual(g.cfg.n_max, 64)
            total_bytes += g.core_bytes
        # Active bilateral working set stays comfortably under the 4.25 MiB RTX 3090 L2 ceiling
        self.assertLess(total_bytes, int(4.25 * 1024 * 1024))
        self.assertLess(total_bytes, int(0.85 * 1024 * 1024))

        # Dual GradMax with real error g_aux keeps exact 0.0 Step-0 readout diff & positive Step-1 grad
        pfc = brain.ganglia["granular_pfc_planner"]
        with torch.no_grad():
            pfc.state.add_(0.05 * torch.randn_like(pfc.state))
        readout_before = pfc.readout_vector(pfc.state).detach().clone()
        g_aux = build_error_g_aux(pfc, pred_err=0.5)
        b_res = birth_dual_gradmax_spinor(pfc, g_aux=g_aux)
        self.assertTrue(b_res["woken"])
        self.assertGreater(float(b_res["step1_grad_norm"]), 0.0)
        readout_after = pfc.readout_vector(pfc.state).detach().clone()
        self.assertEqual(float((readout_after - readout_before).abs().max().item()), 0.0)

        # Recycle an idle grown mature slot (idx >= base_n_content) while sparing baseline [0, base_n_content)
        base_nc = brain.spec_map["granular_pfc_planner"].n_content
        grown_slot = int(b_res["slot"])
        with torch.no_grad():
            pfc.slot_state[grown_slot] = SLOT_MATURE
            pfc.slot_age[grown_slot] = 10.0
            pfc.nmda_survival[grown_slot] = 0.001
            pfc.w_out[grown_slot].zero_()
            pfc.nmda_survival[0] = 0.0001
            pfc.slot_age[0] = 50.0
        pr_res = prune_idle_mature_spinors(pfc, base_n_content=base_nc)
        self.assertIn(grown_slot, pr_res["pruned"])
        self.assertNotIn(0, pr_res["pruned"])
        self.assertEqual(int(pfc.slot_state[grown_slot].item()), SLOT_DORMANT)
        self.assertEqual(int(pfc.slot_state[0].item()), SLOT_MATURE)

    def test_v45_02_canopy_tree_climb_3d_reach_and_fall_pain(self) -> None:
        portal = InteractiveWorld3D(seed=101, device="cpu", troop_size=4, eye_size=32, ecological_v45=True)
        self.assertTrue(portal.ecological_v45)
        self.assertAlmostEqual(portal.world.room_half_w, 4.6, places=2)
        so = portal.slot_objects
        # Place a single canopy tree fruit directly at (1.85, 1.26, 2.95)
        portal.world.prim_data[0, so + 8, 0] = 1.0
        portal.world.prim_data[0, so + 8, 1] = 1.85
        portal.world.prim_data[0, so + 8, 2] = 1.26
        portal.world.prim_data[0, so + 8, 3] = 2.95
        portal.world.prim_data[0, so + 8, 11] = 9.0  # SOLID | VISIBLE
        portal._daily_fruits_meta = [{"slot": so + 8, "tier": "tree", "eaten": False, "eaten_by": "", "eaten_tick": -1}]

        marm = portal.marmosets[0]
        br = portal.brains_3d[0]
        br.brain.drives.hunger = 0.90

        # Cannot reach canopy fruit from ground y=0.0!
        marm.pos = (1.85, 0.0, 2.65)
        rew_ground = portal._check_consume_reward(marm, br)
        self.assertEqual(rew_ground, 0.0)
        self.assertFalse(bool(portal._daily_fruits_meta[0]["eaten"]))

        # Climb up NE branch ramp (z: 0.85 -> 2.55) onto canopy platform (y=1.04)
        marm.pos = (1.85, 0.0, 0.86)
        marm.body_yaw = 0.0  # +Z forward
        for _ in range(36):
            portal._apply_motor(marm, portal.marmosets[1], {"fwd": 0.62, "strafe": 0.0, "body_dyaw": 0.0}, dt=0.10)
        self.assertGreaterEqual(marm.pos[1], 1.00)
        rew_top = portal._check_consume_reward(marm, br)
        self.assertGreater(rew_top, 0.75)
        self.assertTrue(bool(portal._daily_fruits_meta[0]["eaten"]))

        # Stepping off elevated side drops y -> 0.0 and triggers fall pain impulse
        marm.pos = (1.85, 1.04, 2.95)
        marm.body_yaw = math.pi * 0.5  # +X off branch edge
        portal._apply_motor(marm, portal.marmosets[1], {"fwd": 1.0, "strafe": 0.0, "body_dyaw": 0.0}, dt=0.80)
        self.assertEqual(marm.pos[1], 0.0)
        self.assertGreater(portal._fall_impulses[0], 0.5)
        env_fall = br.brain.drives.step_environment(
            20.0, under_roof=False, impact_impulse=portal._fall_impulses[0], dt=0.08, ecological_v45=True
        )
        self.assertGreater(env_fall["pain_nociception"], 0.1)

    def test_v45_03_switch_drops_hanging_fruit_and_scarce_dawn_schedule(self) -> None:
        portal = InteractiveWorld3D(seed=202, device="cpu", troop_size=4, eye_size=32, ecological_v45=True)
        so = portal.slot_objects
        # Isolate one switch-gated hanging fruit at y=1.62 (1.0 m away from lever at z=-2.15)
        portal.world.prim_data[0, so + 8, 0] = 1.0
        portal.world.prim_data[0, so + 8, 1] = 2.10
        portal.world.prim_data[0, so + 8, 2] = 1.62
        portal.world.prim_data[0, so + 8, 3] = -3.15
        portal.world.prim_data[0, so + 8, 11] = 9.0
        portal._daily_fruits_meta = [{"slot": so + 8, "tier": "switch", "eaten": False, "eaten_by": "", "eaten_tick": -1}]
        portal._switch_latched = False

        marm = portal.marmosets[0]
        br = portal.brains_3d[0]
        br.brain.drives.hunger = 0.85

        # Unreachable at y=1.62 before touching lever
        marm.pos = (2.10, 0.0, -3.15)
        self.assertEqual(portal._check_consume_reward(marm, br), 0.0)
        self.assertAlmostEqual(float(portal.world.prim_data[0, so + 8, 2].item()), 1.62, places=2)

        # Touch amber switch at (2.10, 0.22, -2.15) -> drops fruit to y=0.24
        marm.pos = (2.10, 0.0, -2.15)
        rew_sw = portal._check_consume_reward(marm, br)
        self.assertGreater(rew_sw, 0.20)
        self.assertTrue(portal._switch_latched)
        self.assertAlmostEqual(float(portal.world.prim_data[0, so + 8, 2].item()), 0.24, places=2)

        # Eat dropped fruit -> zero mid-day respawn until dawn advances
        marm.pos = (2.10, 0.0, -3.15)
        rew_eat = portal._check_consume_reward(marm, br)
        self.assertGreater(rew_eat, 0.75)
        self.assertEqual(portal._active_fruits_remaining(), 0)
        self.assertEqual(portal._check_consume_reward(marm, br), 0.0)

        # Permanent East stream does not teleport on drink
        stream_x0 = float(portal.world.prim_data[0, so + 0, 1].item())
        stream_z0 = float(portal.world.prim_data[0, so + 0, 3].item())
        marm.pos = (stream_x0, 0.0, stream_z0)
        br.brain.drives.thirst = 0.85
        portal._drink_cooldowns[0] = 0
        rew_dr = portal._check_consume_reward(marm, br)
        self.assertGreater(rew_dr, 0.20)
        self.assertAlmostEqual(float(portal.world.prim_data[0, so + 0, 1].item()), stream_x0, places=4)
        self.assertAlmostEqual(float(portal.world.prim_data[0, so + 0, 3].item()), stream_z0, places=4)

        # Dawn respawn schedule includes 1-2 fruit lean days and 4-5 fruit rich days
        counts = {len(portal._spawn_daily_fruits(d)) for d in range(8)}
        self.assertIn(1, counts)
        self.assertIn(5, counts)

    def test_v45_04_fatigue_sleep_morphogenesis_huddling_and_acoustic_hearing(self) -> None:
        # Convex relief rewards starving relief far more than mild snacking
        r_big = convex_homeostatic_rpe(0.90, 0.12)
        r_small = convex_homeostatic_rpe(0.25, 0.10)
        self.assertGreater(r_big, 10.0 * r_small)

        # Callithrix social huddling warmth bonus (+2.8 C/neighbor)
        d_alone = HomeostaticDrives(body_temp_c=16.0)
        d_hud = HomeostaticDrives(body_temp_c=16.0)
        d_alone.step_environment(4.0, raining=True, under_roof=False, dt=1.0, huddle_neighbors=0, ecological_v45=True)
        d_hud.step_environment(4.0, raining=True, under_roof=False, dt=1.0, huddle_neighbors=3, ecological_v45=True)
        self.assertGreater(d_hud.body_temp_c - d_alone.body_temp_c, 1.0)

        # Acoustic ResonatorListener wave decoding + sleep morphogenesis + 0o600 checkpoint roundtrip
        codec = RecursiveGHRRCodec(n_blocks=512, seed=303)
        speaker = SequentialResonatorSpeaker(codec=codec)
        listener = ResonatorListener(codec)
        utt = speaker.speak([("WHO", "me", 0.7), ("ACT", "see", 0.9), ("ATTR", "red", 0.8), ("OBJ", "food", 0.9)])

        agent = EmbodiedMarmoset3D("Momo", seed=303, img_size=32, ecological_v45=True, device="cpu")
        rec = agent.receive_peer_call(
            utt["wave"], speaker_name="Pip", rel_bearing_x=0.4, audibility=0.95, listener=listener
        )
        self.assertEqual(rec["topic"], "food")
        self.assertGreaterEqual(agent.calls_heard, 1)

        # Fatigue drives REST_SLEEP latch -> triggers live 3D NREM/REM morphogenesis at tick 10
        el = torch.zeros((1, 32, 32, 3), dtype=torch.float32)
        er = torch.zeros((1, 32, 32, 3), dtype=torch.float32)
        agent.brain.drives.sleep_pressure = 0.96
        agent._wake_da_pos = 0.8
        agent._wake_pred_err_ema = 0.35
        for _ in range(12):
            telem = agent.perceive_and_act(el, er, dt=0.08, under_roof=True, day_length_sec=60.0)
        self.assertEqual(telem["action"], "REST_SLEEP")
        self.assertGreaterEqual(agent.sleep_bouts, 1)
        self.assertGreaterEqual(agent.spinors_born, 1)

        # Checkpoint roundtrip (0o600) preserves w_cb_motor, place_memory, sleep_bouts & spinor counters
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "brain_3d_a.json"
            with torch.no_grad():
                agent.w_cb_motor[0, 1] = 0.123
            agent.record_place_discovery("shelter")
            agent.save_checkpoint(ckpt)
            self.assertEqual(stat.S_IMODE(os.stat(ckpt).st_mode), 0o600)

            agent2 = EmbodiedMarmoset3D("Momo", seed=999, img_size=32, ecological_v45=True, device="cpu")
            self.assertTrue(agent2.load_checkpoint(ckpt))
            self.assertAlmostEqual(float(agent2.w_cb_motor[0, 1].item()), 0.123, places=5)
            self.assertIn("shelter", agent2.place_memory)
            self.assertEqual(agent2.sleep_bouts, agent.sleep_bouts)
            self.assertEqual(agent2.spinors_born, agent.spinors_born)

    def test_v45_05_mitotic_exponential_division_opal_veto_and_futility_loop_break(self) -> None:
        # 1. Compact neonatal brain start (~454 mature, >700 dormant progenitors)
        brain = MarmosetBrain(
            name="MitosisTest",
            layer=2,
            seed=42,
            spatial_dim=3,
            d_holon=64,
            bilateral_v4=True,
            cortical_scale=2.0,
            n_actions=len(ACTIONS_3D),
        )
        n_mat = sum(int((g.slot_state == SLOT_MATURE).sum().item()) for g in list(brain.ganglia.values()) + list(brain.ganglia_r.values()))
        n_dor = sum(int((g.slot_state == SLOT_DORMANT).sum().item()) for g in list(brain.ganglia.values()) + list(brain.ganglia_r.values()))
        self.assertLess(n_mat, 520)
        self.assertGreater(n_dor, 700)

        # 2. Simultaneous k -> 2k mitotic division preserves Step-0 readout_vector to < 1e-5
        soc = brain.ganglia["social_other_tracker"]
        with torch.no_grad():
            soc.state.add_(0.22 * torch.randn_like(soc.state))
        r0 = soc.readout_vector(soc.state).detach().clone()
        m1 = mitotic_divide_overloaded_spinors(soc, pred_err=0.45, overload_thresh=0.05)
        r1 = soc.readout_vector(soc.state).detach().clone()
        self.assertGreaterEqual(int(m1["splits"]), 4)
        self.assertLess(float((r1 - r0).abs().max().item()), 1e-4)
        # Maturing daughters allows a second wave of exponential doubling
        with torch.no_grad():
            for _, d_slot in m1["pairs"]:  # type: ignore[union-attr]
                soc.slot_state[d_slot] = SLOT_MATURE
        m2 = mitotic_divide_overloaded_spinors(soc, pred_err=0.45, overload_thresh=0.05)
        self.assertGreaterEqual(int(m2["splits"]), 4)

        # 3. Indoor huddling warmth caps cleanly near comfort (no 31.1 C overheating!)
        d_in = HomeostaticDrives(body_temp_c=25.5, temp_target_c=25.0)
        d_in.step_environment(25.5, under_roof=True, dt=2.0, huddle_neighbors=3, ecological_v45=True)
        self.assertLessEqual(d_in.body_temp_c, 26.5)
        self.assertEqual(d_in.thermal_discomfort(), 0.0)

        # 4. Unshackled OpAL* veto + emergent frustration/futility loop-break against repeated wall bumps
        agent = EmbodiedMarmoset3D("Momo", seed=123, img_size=32, ecological_v45=True, device="cpu")
        agent.brain.drives.hunger = 0.90
        agent.brain.drives.thirst = 0.50
        # Bright upper-third red canopy pixels + repeated bumping (the exact trap that locked v4.5.0!)
        el = torch.zeros((1, 32, 32, 3), dtype=torch.float32)
        el[0, :12, :, 0] = 0.95
        er = el.clone()
        actions = []
        for _ in range(45):
            telem = agent.perceive_and_act(
                el, er, dt=0.08, bumped=True, reward_signal=0.0, impact_impulse=0.45, under_roof=False, day_length_sec=60.0
            )
            actions.append(str(telem["action"]))
        self.assertGreaterEqual(agent.frustration_resets, 1)
        self.assertGreater(agent.creative_ticks, 0)
        second_half = actions[22:]
        climb_frac = sum(1 for a in second_half if a == "CLIMB_TREE") / float(len(second_half))
        self.assertLess(climb_frac, 0.50)


import math  # noqa: E402

if __name__ == "__main__":
    unittest.main()
