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
"""Phase 2D test suite: XOR induction cache, geodesic step, closed-loop 3D brains & trainer."""

from __future__ import annotations

import json
import math
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

import numpy as np
import torch

from holofield.brain3d import (
    ACTIONS_3D,
    EmbodiedMarmoset3D,
    generate_warp3d_vision_batch,
    train_vision3d_on_warp,
)
from holofield.induction_cache import BitwiseXORInductionCache, geodesic_sphere_step
from holofield.portal3d import InteractiveWorld3D, create_3d_portal_server
from holofield.vision3d import BinocularS2VisualCortex3D
from holofield.warp_world3d import WarpWorld3D, has_warp_cuda


class TestPhase2DClosedLoop3D(unittest.TestCase):
    def test_p2d_01_xor_induction_cache_and_ne_discount(self) -> None:
        cache = BitwiseXORInductionCache(window_size=256, n_symbols=8, key_len=7)
        self.assertEqual(cache.nbytes, 3328)
        # Teach repeating causal sequence: 1 -> 2 -> 3 -> 5
        for _ in range(3):
            for sym in (1, 2, 3, 5):
                cache.observe(sym)
        # Present prefix 1 -> 2 -> 3 and verify cache strongly predicts 5
        for sym in (1, 2, 3):
            cache.observe(sym)
        uniform = np.full((8,), 1.0 / 8.0, dtype=np.float64)
        res = cache.query(uniform, confidence=0.2)
        self.assertGreaterEqual(int(res["max_depth"]), 3)
        self.assertGreater(float(res["blend_w"]), 0.25)
        self.assertEqual(int(np.argmax(res["blended_probs"])), 5)

        # NE rule-flip spike must discount stale sequence weights
        w_before = float(cache.weights[: cache.filled].sum())
        factor = cache.apply_ne_discount(0.80)
        self.assertLess(factor, 0.20)
        w_after = float(cache.weights[: cache.filled].sum())
        self.assertLess(w_after, 0.20 * w_before)

        # Round-trip state_dict
        sd = cache.state_dict()
        c2 = BitwiseXORInductionCache(window_size=256, n_symbols=8, key_len=7)
        c2.load_state_dict(sd)
        self.assertEqual(c2.filled, cache.filled)
        self.assertEqual(c2.rolling_key, cache.rolling_key)

    def test_p2d_02_geodesic_sphere_step_norm_lock(self) -> None:
        torch.manual_seed(7)
        u = torch.randn((16, 12), dtype=torch.float32)
        u = u / u.norm(dim=-1, keepdim=True)
        target = torch.randn((16, 12), dtype=torch.float32)
        target = target / target.norm(dim=-1, keepdim=True)
        sim0 = float((u * target).sum(dim=-1).mean().item())
        for _ in range(40):
            grad = u - target
            u = geodesic_sphere_step(u, grad, lr=0.12)
        sim1 = float((u * target).sum(dim=-1).mean().item())
        max_norm_err = float((u.norm(dim=-1) - 1.0).abs().max().item())
        self.assertLess(max_norm_err, 1e-6)
        self.assertGreater(sim1, sim0 + 0.5)

    def test_p2d_03_warp3d_vision_batch_and_short_train(self) -> None:
        dev = "cuda" if has_warp_cuda() else "cpu"
        world = WarpWorld3D(batch_size=8, height=32, width=32, device=dev, use_warp=(dev == "cuda"), seed=11)
        rng = np.random.default_rng(11)
        batch = generate_warp3d_vision_batch(world, rng=rng)
        self.assertEqual(tuple(batch["eye_l"].shape), (8, 32, 32, 3))
        self.assertEqual(tuple(batch["target_present"].shape), (8, 8))
        self.assertEqual(tuple(batch["target_bearing"].shape), (8, 8, 2))
        self.assertTrue(torch.isfinite(batch["eye_l"]).all())

        model = BinocularS2VisualCortex3D(
            use_fused_cuda=(dev == "cuda"),
            use_mono_kernel=(dev == "cuda"),
            seed=23,
        )
        rep = train_vision3d_on_warp(model, steps=20 if dev == "cuda" else 6, batch_size=16 if dev == "cuda" else 4, device=dev, seed=23)
        self.assertTrue(np.isfinite(float(rep["last_loss"])))
        self.assertGreater(float(rep["val_acc"]), 0.50)
        self.assertIn("audit_blindfold", rep)
        self.assertIn("audit_chromatic_shift", rep)

    def test_p2d_04_embodied_marmoset_closed_loop_and_checkpoint(self) -> None:
        dev = "cuda" if has_warp_cuda() else "cpu"
        agent = EmbodiedMarmoset3D("Marmoset-A", seed=101, device=dev)
        el = torch.rand((1, 32, 32, 3))
        er = torch.rand((1, 32, 32, 3))
        telem = None
        for _ in range(6):
            telem = agent.perceive_and_act(el, er, proprio_vel_3d=(0.2, 0.0, 0.1), dt=0.08, prelinguistic_only=True)
        self.assertIsNotNone(telem)
        assert telem is not None
        self.assertIn(telem["action"], ACTIONS_3D)
        self.assertLess(float(telem["torus_norm_err"]), 1e-6)
        self.assertEqual(int(telem["cache_bytes"]), 3328)
        self.assertTrue(bool(telem["prelinguistic_only"]))

        with tempfile.TemporaryDirectory() as td:
            ck = Path(td) / "a.json"
            agent.save_checkpoint(ck)
            a2 = EmbodiedMarmoset3D("Marmoset-A", seed=101, device=dev)
            self.assertTrue(a2.load_checkpoint(ck))
            self.assertEqual(a2.step_count, agent.step_count)
            self.assertEqual(a2.induction_cache.filled, agent.induction_cache.filled)

    def test_p2d_05_portal3d_closed_loop_and_prelinguistic_toggle(self) -> None:
        dev = "cuda" if has_warp_cuda() else "cpu"
        with tempfile.TemporaryDirectory() as td:
            pw = InteractiveWorld3D(seed=55, device=dev, checkpoint_dir=td, closed_loop_3d=True, prelinguistic_only=False)
            self.assertTrue(pw.closed_loop_3d)
            st = pw.step(dt=0.08)
            self.assertIn("brain_3d_a", st)
            self.assertIn("brain_3d_b", st)
            self.assertIn(st["brain_3d_a"]["action"], ACTIONS_3D)  # type: ignore[index]
            sv = pw.save_checkpoint()
            self.assertTrue(sv["ok"])
            self.assertTrue((Path(td) / "brain_3d_a.json").exists())

            pw.prelinguistic_only = True
            muted = pw.human_say("hello", target="both")
            self.assertFalse(muted["ok"])
            self.assertEqual(muted["reason"], "PRELINGUISTIC_MUTED")

    def test_p2d_06_portal3d_http_toggle_prelinguistic(self) -> None:
        dev = "cuda" if has_warp_cuda() else "cpu"
        srv = create_3d_portal_server(host="127.0.0.1", port=0, seed=88, device=dev, auto_step=False)
        port = srv.server_address[1]
        csrf = srv.csrf_token  # type: ignore[attr-defined]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            base = f"http://127.0.0.1:{port}"
            req = urllib.request.Request(
                base + "/api/3d/control",
                data=json.dumps({"cmd": "toggle_prelinguistic"}).encode("utf-8"),
                headers={"Content-Type": "application/json", "X-Holofield-CSRF": csrf},
                method="POST",
            )
            res = json.loads(urllib.request.urlopen(req).read().decode("utf-8"))
            self.assertTrue(res["ok"])
            self.assertTrue(res["prelinguistic_only"])
        finally:
            srv.stop_event.set()  # type: ignore[attr-defined]
            srv.shutdown()
            srv.server_close()

    def test_p2d_07_no_wall_staring_deadlock_and_bumper_recovery(self) -> None:
        dev = "cuda" if has_warp_cuda() else "cpu"
        pw = InteractiveWorld3D(seed=55, device=dev, closed_loop_3d=True, prelinguistic_only=True)
        # Put both marmosets nose-first into walls staring down at floor (pitch=-0.55)
        pw.marm_a.pos = (-1.69, 0.0, -2.75)
        pw.marm_a.body_yaw = 3.14
        pw.marm_a.head_pitch = -0.55
        pw.marm_b.pos = (-2.75, 0.0, 2.75)
        pw.marm_b.body_yaw = -1.57
        pw.marm_b.head_pitch = -0.55
        pw._sync_avatars()
        pw._render_marmoset_eyes()
        max_ne_a = max_ne_b = 0.0
        max_esc_a = max_esc_b = 0.0
        for _ in range(80):
            st = pw.step(dt=0.08, step_brain=False)
            max_ne_a = max(max_ne_a, float(st["brain_3d_a"]["ne"]))  # type: ignore[index]
            max_ne_b = max(max_ne_b, float(st["brain_3d_b"]["ne"]))  # type: ignore[index]
            max_esc_a = max(max_esc_a, math.hypot(pw.marm_a.pos[0] + 1.69, pw.marm_a.pos[2] + 2.75))
            max_esc_b = max(max_esc_b, math.hypot(pw.marm_b.pos[0] + 2.75, pw.marm_b.pos[2] - 2.75))
        # Both must spring head back up toward horizon & turn away from wall
        self.assertGreater(pw.marm_a.head_pitch, -0.35)
        self.assertGreater(pw.marm_b.head_pitch, -0.35)
        self.assertGreater(max_esc_a, 0.25)
        self.assertGreater(max_esc_b, 0.25)
        # NE must fire autonomously when escaping empty-FOV/wall deadlock
        self.assertGreater(max_ne_a, 0.55)
        self.assertGreater(max_ne_b, 0.55)
        # Must NOT remain self-locked in APPROACH_FOVEA with cache_w >= 0.80
        self.assertLess(float(st["brain_3d_a"]["cache_w"]), 0.31)  # type: ignore[index]
        self.assertLess(float(st["brain_3d_b"]["cache_w"]), 0.31)  # type: ignore[index]

    def test_p2d_08_no_detour_spinning_loop(self) -> None:
        dev = "cuda" if has_warp_cuda() else "cpu"
        pw = InteractiveWorld3D(
            seed=101,
            device=dev,
            closed_loop_3d=True,
            prelinguistic_only=True,
        )
        detour_a = detour_b = 0
        detour_nb_a = detour_nb_b = 0
        acts_a: set[str] = set()
        acts_b: set[str] = set()
        max_cw = 0.0
        for _ in range(120):
            st = pw.step(dt=0.08, step_brain=False)
            ba, bb = st["brain_3d_a"], st["brain_3d_b"]
            act_a = str(ba["action"])  # type: ignore[index]
            act_b = str(bb["action"])  # type: ignore[index]
            acts_a.add(act_a)
            acts_b.add(act_b)
            if act_a == "DETOUR_OBSTACLE":
                detour_a += 1
                if not bool(ba["bumped"]):  # type: ignore[index]
                    detour_nb_a += 1
            if act_b == "DETOUR_OBSTACLE":
                detour_b += 1
                if not bool(bb["bumped"]):  # type: ignore[index]
                    detour_nb_b += 1
            max_cw = max(max_cw, float(ba["cache_w"]), float(bb["cache_w"]))  # type: ignore[index]
        self.assertLess(detour_nb_a / 120.0, 0.20)
        self.assertLess(detour_nb_b / 120.0, 0.20)
        self.assertGreaterEqual(len(acts_a), 2)
        self.assertGreaterEqual(len(acts_b), 2)
        self.assertLessEqual(max_cw, 0.31)
        self.assertGreater(pw.marm_a.head_pitch, -0.45)
        self.assertGreater(pw.marm_b.head_pitch, -0.45)


if __name__ == "__main__":
    unittest.main()
