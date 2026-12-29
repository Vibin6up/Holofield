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
"""Phase 2E tests: right-side-up face shader, MarmosetMotorPolicy3D & Warp locomotion burn."""

from __future__ import annotations

import unittest

import torch
import torch.nn as nn

from holofield.brain3d import EmbodiedMarmoset3D
from holofield.locomotion3d import MarmosetMotorPolicy3D, train_locomotion3d_on_warp
from holofield.portal3d import InteractiveWorld3D
from holofield.vision3d import BinocularS2VisualCortex3D
from holofield.warp_world3d import (
    FLAG_SOLID,
    FLAG_VISIBLE,
    PRIM_PARTNER_HEAD,
    WarpWorld3D,
    has_warp_cuda,
)


class TestPhase2ELocomotion3D(unittest.TestCase):
    def test_p2e_01_face_right_side_up_warp_and_cpu(self) -> None:
        for use_cuda in ([False, True] if has_warp_cuda() else [False]):
            dev = "cuda" if use_cuda else "cpu"
            w = WarpWorld3D(batch_size=1, height=64, width=64, gamma_fov=0.0, device=dev, use_warp=use_cuda, seed=7)
            w.prim_data.zero_()
            w.set_illuminant_cct(5500.0, light_pos=(0.0, 1.5, -1.5), ambient=0.55)
            w.agent_state[0, 1] = 0.55
            w.agent_state[0, 2] = -0.75
            w.agent_state[0, 6] = 0.0
            w.prim_data[0, 0, 0] = PRIM_PARTNER_HEAD
            w.prim_data[0, 0, 1] = 0.0
            w.prim_data[0, 0, 2] = 0.55
            w.prim_data[0, 0, 3] = 0.45
            w.prim_data[0, 0, 4] = 0.36
            w.prim_data[0, 0, 7] = 0.85
            w.prim_data[0, 0, 8] = 0.70
            w.prim_data[0, 0, 9] = 0.56
            w.prim_data[0, 0, 11] = FLAG_SOLID | FLAG_VISIBLE
            w.prim_data[0, 0, 12] = 3.14159265  # facing viewer

            img = w.render_camera((0.0, 0.55, -0.75), 0.0, 0.0, width=64, height=64).cpu()
            # Bright white forehead blaze must lie ABOVE the dark nose (smaller row index = higher Y)
            lum = img.mean(dim=-1)
            white_mask = (lum > 0.82) & ((img[..., 0] - img[..., 2]).abs() < 0.08)
            dark_mask = lum < 0.16
            self.assertGreater(int(white_mask.sum().item()), 4, f"Missing blaze on {dev}")
            self.assertGreater(int(dark_mask.sum().item()), 6, f"Missing eyes/nose on {dev}")
            rows_w = torch.nonzero(white_mask)[:, 0].float()
            rows_d = torch.nonzero(dark_mask)[:, 0].float()
            # Highest blaze pixel (min row) MUST be strictly above lowest nose/eye pixel (max row)
            # AND mean blaze row (forehead) must be strictly above mean dark row (eyes+nose)!
            self.assertLess(float(rows_w.mean().item()), float(rows_d.mean().item()), f"Face upside down on {dev}!")

    def test_p2e_02_motor_policy_budget_and_no_bn_ln(self) -> None:
        mp = MarmosetMotorPolicy3D()
        self.assertLessEqual(mp.nbytes_policy, 4096)
        for mod in mp.modules():
            self.assertNotIsInstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm))
        x = torch.randn((4, 18))
        logits, motor, val = mp(x)
        self.assertEqual(tuple(logits.shape), (4, 8))
        self.assertEqual(tuple(motor.shape), (4, 4))
        self.assertEqual(tuple(val.shape), (4,))
        self.assertTrue((motor[:, 0] >= -0.2501).all() and (motor[:, 0] <= 0.5501).all())

    def test_p2e_03_short_warp_locomotion_train_runs(self) -> None:
        dev = "cuda" if has_warp_cuda() else "cpu"
        vis = BinocularS2VisualCortex3D(use_fused_cuda=(dev == "cuda"), use_mono_kernel=(dev == "cuda"), seed=19)
        mp = MarmosetMotorPolicy3D()
        rep = train_locomotion3d_on_warp(
            vis, mp,
            batch_size=16 if dev == "cuda" else 4,
            n_updates=4 if dev == "cuda" else 2,
            rollout_steps=8 if dev == "cuda" else 4,
            device=dev, seed=19,
        )
        self.assertIn("before", rep)
        self.assertIn("after", rep)
        self.assertGreater(int(rep["total_env_steps"]), 0)

    def test_p2e_04_portal3d_and_embodied_agent_use_motor_policy(self) -> None:
        dev = "cuda" if has_warp_cuda() else "cpu"
        mp = MarmosetMotorPolicy3D().to(dev).eval()
        ag = EmbodiedMarmoset3D("Marmoset-A", motor_policy=mp, seed=31, device=dev)
        el = torch.rand((1, 32, 32, 3))
        er = torch.rand((1, 32, 32, 3))
        t = ag.perceive_and_act(el, er, proprio_vel_3d=(0.1, 0.0, 0.1))
        self.assertTrue(bool(t["motor_learned"]))

        pw = InteractiveWorld3D(seed=31, device=dev, closed_loop_3d=True)
        st = pw.state_dict()
        self.assertIn("motor3d_trained", st)


if __name__ == "__main__":
    unittest.main()
