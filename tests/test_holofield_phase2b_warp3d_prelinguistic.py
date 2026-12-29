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
"""Phase 2B test suite: WarpWorld3D, ObjectFileBank, byte budget & P0-P5 battery."""

from __future__ import annotations

import unittest

import torch

from holofield.connectome import ToroidalGridAttractor
from holofield.object_files import (
    AKOrNHopfBinder,
    AffordanceWorldModel,
    LearningProgressCuriosity,
    ObjectFileBank,
    prelinguistic_state_bytes,
)
from holofield.prelinguistic_3d import (
    PRE_STAGE_ORDER,
    run_p0_agency_reafference,
    run_p1_permanence_and_voe,
    run_p2_intuitive_physics_detour_torus_vonkries,
    run_p3_anti_noisy_tv_curiosity,
    run_p4_animacy_and_3d_social_gaze,
    run_p5_prototype_handoff_and_staged_ablation,
)
from holofield.warp_world3d import (
    FLAG_SOLID,
    FLAG_VISIBLE,
    PRIM_PARTNER_HEAD,
    WarpWorld3D,
    has_warp_cuda,
    planckian_cct_rgb,
)


class TestPhase2BWarp3DPrelinguistic(unittest.TestCase):
    def test_p2b_01_warp_world_cpu_cuda_parity_and_proxy(self) -> None:
        r_w, g_w, b_w = planckian_cct_rgb(2200.0)
        r_c, g_c, b_c = planckian_cct_rgb(7500.0)
        self.assertGreater(r_w / b_w, r_c / b_c)

        w_cpu = WarpWorld3D(batch_size=2, height=32, width=32, device="cpu", use_warp=False, seed=42)
        w_cpu.prim_data[:, 3, 0] = PRIM_PARTNER_HEAD
        w_cpu.prim_data[:, 3, 1] = -0.8
        w_cpu.prim_data[:, 3, 2] = 0.55
        w_cpu.prim_data[:, 3, 3] = 0.65
        w_cpu.prim_data[:, 3, 4] = 0.24
        w_cpu.prim_data[:, 3, 7] = 0.85
        w_cpu.prim_data[:, 3, 8] = 0.72
        w_cpu.prim_data[:, 3, 9] = 0.58
        w_cpu.prim_data[:, 3, 11] = FLAG_SOLID | FLAG_VISIBLE
        w_cpu.prim_data[:, 3, 12] = 3.14

        el_cpu, er_cpu = w_cpu.render_binocular()
        self.assertEqual(tuple(el_cpu.shape), (2, 32, 32, 3))
        self.assertEqual(tuple(er_cpu.shape), (2, 32, 32, 3))
        self.assertGreater(float((el_cpu - er_cpu).abs().mean().item()), 1e-4)

        proxy = w_cpu.as_pixel_proxy()
        pel, per = proxy.render_binocular()
        self.assertEqual(tuple(pel.shape), (2, 32, 32, 3))
        self.assertEqual(tuple(per.shape), (2, 32, 32, 3))
        for forbidden in ("prim_data", "lights", "agent_state", "render_audit_depth"):
            with self.assertRaises(RuntimeError):
                getattr(proxy, forbidden)

        if has_warp_cuda():
            w_gpu = WarpWorld3D(batch_size=2, height=32, width=32, device="cuda", use_warp=True, seed=42)
            w_gpu.prim_data.copy_(w_cpu.prim_data)
            w_gpu.lights.copy_(w_cpu.lights)
            w_gpu.agent_state.copy_(w_cpu.agent_state)
            el_gpu, er_gpu = w_gpu.render_binocular()
            dl_gpu, _ = w_gpu.render_audit_depth()
            dl_cpu, _ = w_cpu.render_audit_depth()
            self.assertEqual(tuple(el_gpu.shape), (2, 32, 32, 3))
            self.assertLess(float((el_gpu.cpu() - el_cpu).abs().mean().item()), 5e-3)
            self.assertLess(float((er_gpu.cpu() - er_cpu).abs().mean().item()), 5e-3)
            self.assertLess(float((dl_gpu.cpu() - dl_cpu).abs().mean().item()), 2e-2)

            act = torch.tensor([[0.5, 0.2, 0.05, 0.0, 0.0, 0.0], [0.0, -0.4, -0.05, 0.0, 0.0, 0.0]])
            w_cpu.step(act)
            w_gpu.step(act)
            self.assertLess(float((w_gpu.agent_state.cpu() - w_cpu.agent_state).abs().max().item()), 1e-4)

    def test_p2b_02_object_files_and_byte_budget(self) -> None:
        bank = ObjectFileBank(max_slots=16)
        binder = AKOrNHopfBinder(n_slots=16)
        curiosity = LearningProgressCuriosity(n_buckets=16)
        aff = AffordanceWorldModel(feat_dim=12, n_aff=6)
        torus_3d = ToroidalGridAttractor(spatial_dim=3, moduli=(5, 7, 11))

        sizes = prelinguistic_state_bytes(bank, binder, curiosity, aff, torus_3d)
        self.assertEqual(sizes["object_files"], 2048)
        self.assertEqual(sizes["akorn_hopf"], 156)
        self.assertEqual(sizes["lp_curiosity"], 128)
        self.assertEqual(sizes["affordance_world"], 300)
        self.assertEqual(sizes["torus_3d"], 144)
        self.assertEqual(sizes["total"], 2776)
        self.assertLessEqual(sizes["total"], int(4.67 * 1024))

        # Verify AKOrN oscillator binding produces finite phases & updates order register
        feats = torch.randn((16, 8))
        phases = binder.bind_step(feats, n_iters=4)
        self.assertEqual(tuple(phases.shape), (16,))
        self.assertTrue(torch.isfinite(phases).all())
        self.assertGreaterEqual(float(binder.state[32].item()), 0.0)
        self.assertLessEqual(float(binder.state[32].item()), 1.0001)

        # Verify AffordanceWorldModel local delta rule reduces error
        x = torch.eye(4, 12)
        y = torch.tensor(
            [
                [1, 0, 0, 0, 1, 0],
                [0, 1, 0, 0, 0, 0],
                [0, 0, 1, 1, 0, 0],
                [0, 0, 0, 0, 0, 1],
            ],
            dtype=torch.float32,
        )
        e0 = aff.update(x, y, lr=0.8)
        for _ in range(120):
            ef = aff.update(x, y, lr=0.8)
        self.assertLess(ef, 0.25 * e0)

    def test_p2b_03_p0_agency_reafference(self) -> None:
        dev = "cuda" if has_warp_cuda() else "cpu"
        res = run_p0_agency_reafference(seed=202601, device=dev)
        self.assertEqual(PRE_STAGE_ORDER[0], "P0")
        self.assertTrue(
            res["passed"],
            f"P0 failed: flow_cancel={res['flow_cancel_ratio']:.4f}, "
            f"auroc_self={res['auroc_self']:.4f}, auroc_yoked={res['auroc_yoked']:.4f}",
        )

    def test_p2b_04_p1_stage6_and_voe(self) -> None:
        dev = "cuda" if has_warp_cuda() else "cpu"
        res = run_p1_permanence_and_voe(seed=202601, device=dev)
        self.assertTrue(
            res["passed"],
            f"P1 failed: acc1={res['stage6_acc1']:.4f}, "
            f"raw_l2_auroc={res['raw_l2_auroc']:.4f}, voe_auroc={res['voe_auroc']:.4f}",
        )

    def test_p2b_05_p2_physics_detour_torus_vonkries(self) -> None:
        dev = "cuda" if has_warp_cuda() else "cpu"
        res = run_p2_intuitive_physics_detour_torus_vonkries(seed=202601, device=dev)
        self.assertTrue(res["passed"], f"P2 failed: {res}")

    def test_p2b_06_p3_p4_curiosity_animacy_gaze(self) -> None:
        dev = "cuda" if has_warp_cuda() else "cpu"
        p3 = run_p3_anti_noisy_tv_curiosity(seed=202601)
        p4 = run_p4_animacy_and_3d_social_gaze(seed=202601, device=dev)
        self.assertTrue(p3["passed"], f"P3 failed: {p3}")
        self.assertTrue(p4["passed"], f"P4 failed: {p4}")

    def test_p2b_07_p5_sortals_and_staged_ablation(self) -> None:
        p5 = run_p5_prototype_handoff_and_staged_ablation(seed=202601)
        self.assertTrue(p5["passed"], f"P5 failed: {p5}")
        self.assertGreaterEqual(float(p5["prototype_nmi"]), 0.90)
        self.assertGreater(float(p5["rliable"]["poi_ci"][0]), 0.50)


if __name__ == "__main__":
    unittest.main()
