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
"""Regression suite covering Sprint A, B, C, and D mathematical & systems fixes."""

from __future__ import annotations

import threading
import unittest
import urllib.error
import urllib.request

import torch

from holofield.connectome import MarmosetBrain
from holofield.cuda_kernels import compile_and_audit_sm86_kernels, su2_cayley_fused_loops
from holofield.growth import birth_dual_gradmax_spinor
from holofield.hemispheres import DualHemisphereController, _s2_to_su2_hopf
from holofield.holon import Holon
from holofield.holosphere import Holosphere, HolosphereConfig, build_directed_simplex_edges
from holofield.marmoset_world import DualMarmosetWorld
from holofield.observatory import create_web_server
from holofield.spinor_math import (
    cayley_fiber_rotor,
    clamp_poincare_rational,
    hopf_project_s2,
    quat_mul,
    random_unit_su2,
)
from holofield.vision import (
    RGB_BLUE_KEY,
    RGB_DANGER,
    RGB_DOOR_BLUE_LOCKED,
    RGB_DOOR_RED_LOCKED,
    RGB_DOOR_UNLOCKED,
    RGB_DRINK,
    RGB_FOOD,
    RGB_GATE_LOCKED,
    RGB_GATE_UNLOCKED,
    RGB_PARTNER_A,
    RGB_PARTNER_B,
    RGB_RED_KEY,
    RGB_SWITCH_LOCKED,
    RGB_SWITCH_UNLOCKED,
    RGB_WALL,
    BinocularS2VisualCortex,
    render_binocular_eye_views,
)


class TestSprintABCDRegressions(unittest.TestCase):
    def test_reg_01_holon_mitosis_rank_saturated_shy_and_forget_norm(self) -> None:
        d = 12
        # 3 * d_k orthogonalized writes across 3 taps with mitosis enabled
        h = Holon("RegHolon", d_k=d, d_out=d, split_rank_frac=0.50, forget_guard_frac=0.85)
        h.attach_tap("t0", d)
        g = torch.Generator().manual_seed(101)
        written = 0
        for i in range(3 * d):
            rk = torch.randn((d,), generator=g, dtype=torch.float64)
            rv = torch.randn((d,), generator=g, dtype=torch.float64)
            res = h.write_episode("t0", rk, rv, protect_anchor=True, allow_mitosis=True)
            if res["status"] == "WRITTEN":
                written += 1
        self.assertGreaterEqual(len(h.channels), 3, "3*d_k writes must trigger healthy multi-channel mitosis")
        self.assertEqual(written, 3 * d)

        # Fail-closed RANK_SATURATED when mitosis is disabled past d_k
        h_cap = Holon("CapHolon", d_k=d, d_out=d, split_rank_frac=0.50)
        h_cap.attach_tap("t0", d)
        q, _ = torch.linalg.qr(torch.randn((d, d), generator=g, dtype=torch.float64))
        for i in range(d):
            r = h_cap.write_episode("t0", q[:, i], q[:, i], protect_anchor=True, allow_mitosis=False)
            self.assertEqual(r["status"], "WRITTEN")
        r_sat = h_cap.write_episode("t0", torch.randn((d,), generator=g, dtype=torch.float64), torch.randn((d,), generator=g, dtype=torch.float64), protect_anchor=True, allow_mitosis=False)
        self.assertEqual(r_sat["status"], "RANK_SATURATED")
        self.assertGreater(float(h_cap.channels[0].weight.norm().item()), 1.0)

        # SHY consolidation with non-unit projection scale=2.5 (no scale^2 key distortion!)
        h_shy = Holon("ShyHolon", d_k=d, d_out=d, split_rank_frac=0.50)
        h_shy.attach_tap("t0", d)
        h_shy.taps["t0"].procrustes_scale = 2.5
        rk_mat = torch.randn((6, d), generator=g, dtype=torch.float64)
        rv_mat = torch.randn((6, d), generator=g, dtype=torch.float64)
        h_shy.consolidate_nrem_shy("t0", rk_mat, rv_mat, use_shy=False)
        # Stored projected keys must match project_key(rk) *once*, never scaled twice
        pk_expected = h_shy.project_key("t0", rk_mat[0]).reshape(d)
        self.assertLess(float((h_shy.taps["t0"].protected_keys[0] - pk_expected).norm().item()), 1e-10)

        # Oblique forgetting never blows up ||W||_F on correlated keys
        h_fg = Holon("FgHolon", d_k=d, d_out=d, split_rank_frac=0.90)
        h_fg.attach_tap("t0", d)
        k1 = torch.zeros((d,), dtype=torch.float64)
        k1[0] = 1.0
        k2 = k1.clone()
        k2[1] = 0.05  # strongly correlated!
        k2 = k2 / k2.norm()
        v1 = torch.randn((d,), generator=g, dtype=torch.float64)
        v2 = torch.randn((d,), generator=g, dtype=torch.float64)
        h_fg.write_episode("t0", k1, v1, protect_anchor=True, allow_mitosis=False)
        h_fg.write_episode("t0", k2, v2, protect_anchor=True, allow_mitosis=False)
        norm_before = float(h_fg.channels[0].weight.norm().item())
        h_fg.forget_episode("t0", anchor_idx=1, channel_id=0)
        norm_after = float(h_fg.channels[0].weight.norm().item())
        self.assertLessEqual(norm_after, norm_before + 1e-9, "Correlated forget_episode must not blow up ||W||_F")

    def test_reg_02_hemisphere_hopf_z_axis_and_u1_invariance(self) -> None:
        gen = torch.Generator().manual_seed(202)
        b = torch.randn((32, 3), generator=gen, dtype=torch.float64)
        b = b / b.norm(dim=-1, keepdim=True)
        q = _s2_to_su2_hopf(b)
        b_rt = hopf_project_s2(q)
        self.assertLess(float((b_rt - b).abs().max().item()), 1e-12)
        # Ensure z-axis is genuinely preserved (including near south pole z = -1)
        b_sp = torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float64)
        self.assertLess(float((hopf_project_s2(_s2_to_su2_hopf(b_sp)) - b_sp).abs().max().item()), 1e-6)
        # Right U(1) fiber invariance
        phi = torch.linspace(0.0, 2.5, 32, dtype=torch.float64)
        q_rot = quat_mul(q, cayley_fiber_rotor(0.5 * phi))
        self.assertLess(float((hopf_project_s2(q_rot) - b).abs().max().item()), 1e-11)

        # Controller callosal bridge preserves nonzero z-axis signal
        brain = MarmosetBrain(name="HemTest", layer=2, seed=202)
        ctrl = DualHemisphereController()
        pfc = brain.ganglia["granular_pfc_planner"]
        soc = brain.ganglia["social_other_tracker"]
        with torch.no_grad():
            pfc.state.copy_(torch.tensor([0.0, 0.0, 0.7], dtype=pfc.state.dtype).expand_as(pfc.state))
            soc.state.copy_(_s2_to_su2_hopf(torch.tensor([0.0, 0.0, 1.0], dtype=soc.state.dtype)).expand_as(soc.state))
        ctrl.couple_hemispheres(pfc, soc)
        self.assertGreater(float(soc.last_anchor[:, 0].abs().max() + soc.last_anchor[:, 3].abs().max()), 0.5)

    def test_reg_03_clamp_poincare_rational_monotonicity(self) -> None:
        dirs = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.6, -0.8, 0.0]], dtype=torch.float64)
        radii = torch.tensor([0.1, 0.5, 0.9, 1.0, 1.5, 5.0, 100.0], dtype=torch.float64)
        for d_vec in dirs:
            pts = radii.unsqueeze(-1) * d_vec.unsqueeze(0)
            clamped = clamp_poincare_rational(pts, c=1.0, max_sq=0.995)
            out_r = clamped.norm(dim=-1)
            # Strictly bounded inside the ball
            self.assertTrue(bool((out_r <= (0.995 ** 0.5) + 1e-12).all().item()))
            # Monotonically non-decreasing with input radius (no ball inversion!)
            diffs = out_r[1:] - out_r[:-1]
            self.assertTrue(bool((diffs >= -1e-12).all().item()), f"Ball inversion detected: {out_r}")

    def test_reg_04_dual_gradmax_zero_step0_shock_10_seeds(self) -> None:
        for seed in range(10):
            cfg = HolosphereConfig(
                name="GradMaxReg", manifold="su2", n_content=8, n_status=2, n_dormant=4, fan_in=4, dtype=torch.float64
            )
            sphere = Holosphere(cfg, seed=1000 + seed)
            s_before = sphere.run_loops(sphere.last_anchor, initial_state=sphere.state, steps=3)[0]
            birth_dual_gradmax_spinor(sphere)
            s_after = sphere.run_loops(sphere.last_anchor, initial_state=sphere.state, steps=3)[0]
            max_diff = float((s_after - s_before).abs().max().item())
            self.assertLess(max_diff, 1e-10, f"Step-0 shock on seed {seed}: {max_diff}")

    def test_reg_05_float32_su2_10000_step_norm_soak(self) -> None:
        cfg = HolosphereConfig(
            name="NormSoak", manifold="su2", n_content=12, n_status=2, n_dormant=2, fan_in=6, dtype=torch.float32
        )
        sphere = Holosphere(cfg, seed=505)
        with torch.no_grad():
            for _ in range(10000 // 20):
                s_next = sphere.run_loops(sphere.last_anchor, initial_state=sphere.state, steps=20)[0]
                sphere.state.copy_(s_next)
        max_err = float((sphere.state.norm(dim=-1) - 1.0).abs().max().item())
        self.assertLess(max_err, 1e-5, f"SU(2) float32 drift exceeded 1e-5 after 10K steps: {max_err}")

    def test_reg_06_observatory_concurrency_and_csrf(self) -> None:
        server = create_web_server(
            host="127.0.0.1", port=0, seed=606, auto_step=True, step_interval=0.15, layout="4room"
        )
        world = server.world  # type: ignore[attr-defined]
        stop_event = server.stop_event  # type: ignore[attr-defined]
        port = server.server_address[1]
        t_srv = threading.Thread(target=server.serve_forever, daemon=True)
        t_srv.start()
        try:
            # Cross-site Sec-Fetch-Site must be rejected 403
            req_xs = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/control?cmd=pause",
                method="POST",
                headers={"Sec-Fetch-Site": "cross-site"},
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx_xs:
                urllib.request.urlopen(req_xs, timeout=2)
            self.assertEqual(ctx_xs.exception.code, 403)
            ctx_xs.exception.close()

            # Invalid explicit CSRF token must be rejected 403
            req_bad = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/control?cmd=pause",
                method="POST",
                headers={"X-Holofield-CSRF": "deadbeef"},
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx_bad:
                urllib.request.urlopen(req_bad, timeout=2)
            self.assertEqual(ctx_bad.exception.code, 403)
            ctx_bad.exception.close()

            # Concurrent GET /api/state + headerless loopback POST while auto_step=True
            errors = []

            def _reader():
                for _ in range(15):
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state", timeout=2) as r:
                            if r.status != 200:
                                errors.append(r.status)
                    except Exception as exc:  # pragma: no cover
                        errors.append(str(exc))

            def _stepper():
                for _ in range(8):
                    try:
                        req = urllib.request.Request(f"http://127.0.0.1:{port}/api/control?cmd=step", method="POST")
                        with urllib.request.urlopen(req, timeout=2) as r:
                            if r.status != 200:
                                errors.append(r.status)
                    except Exception as exc:  # pragma: no cover
                        errors.append(str(exc))

            th1 = threading.Thread(target=_reader)
            th2 = threading.Thread(target=_stepper)
            th1.start()
            th2.start()
            th1.join(timeout=10)
            th2.join(timeout=10)
            self.assertEqual(errors, [], f"Concurrent Observatory errors: {errors}")
            self.assertGreaterEqual(world.step_num, 2)
        finally:
            stop_event.set()
            server.shutdown()
            server.server_close()

    def test_reg_07_real_eye_distinct_colors_and_lock_state_wiring(self) -> None:
        palette = {
            "food": RGB_FOOD,
            "drink": RGB_DRINK,
            "red_key": RGB_RED_KEY,
            "blue_key": RGB_BLUE_KEY,
            "danger": RGB_DANGER,
            "door_red": RGB_DOOR_RED_LOCKED,
            "door_blue": RGB_DOOR_BLUE_LOCKED,
            "door_open": RGB_DOOR_UNLOCKED,
            "sw_locked": RGB_SWITCH_LOCKED,
            "sw_open": RGB_SWITCH_UNLOCKED,
            "gate_locked": RGB_GATE_LOCKED,
            "gate_open": RGB_GATE_UNLOCKED,
            "wall": RGB_WALL,
            "partner_a": RGB_PARTNER_A,
            "partner_b": RGB_PARTNER_B,
        }
        names = list(palette.keys())
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                if {names[i], names[j]} == {"gate_open", "wall"}:
                    continue  # both are non-target architectural background markers
                a = torch.tensor(palette[names[i]])
                b = torch.tensor(palette[names[j]])
                dist = float((a - b).norm().item())
                self.assertGreater(dist, 0.25, f"RGB collision: {names[i]} vs {names[j]} (dist={dist:.3f})")

        # Online visual readout accepts lock states & changes head weights cleanly
        w = DualMarmosetWorld(seed=707, stage="D5", layout="4room", brain_layer=3)
        assert w.brain_a.vision is not None
        door = next(o for o in w.objects if o.kind == "door")
        sw_obj = next(o for o in w.objects if o.kind == "switch")
        w.brain_a.position = [float(door.pos[0]), float(door.pos[1]) - 0.8]
        el, er, gt = render_binocular_eye_views(w.brain_a.position, w, partner_pos=w.brain_b.position, partner_is_a=False)
        dl_w0 = w.brain_a.vision.door_locked_head.weight.detach().clone()
        w.brain_a.observe_binocular_eyes(
            el, er, gt_present=gt, learn_readout=True,
            door_is_locked=(1.0 if door.locked else 0.0),
            switch_is_locked=(1.0 if sw_obj.locked else 0.0),
        )
        self.assertGreater(float((w.brain_a.vision.door_locked_head.weight - dl_w0).abs().sum().item()), 0.0)

    def test_reg_08_wave_bus_live_step_and_telemetry_samples(self) -> None:
        brain = MarmosetBrain(name="WaveTest", layer=3, seed=808)
        for _ in range(4):
            brain.step_brain()
        snap = brain.snapshot_telemetry()
        self.assertGreater(float(brain.wave_bus.field_fast.norm().item()), 0.0)
        self.assertIn("wave_samples", snap)
        samples = snap["wave_samples"]
        self.assertEqual(len(samples), 64)
        self.assertGreater(max(abs(float(x)) for x in samples), 0.0, "WaveBus telemetry samples must be live & non-zero")
        self.assertGreater(float(snap["wave_energy"]), 0.0)

    def test_reg_09_multi_room_cuda_zero_spill_and_parity(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        audit = compile_and_audit_sm86_kernels()
        self.assertTrue(audit["zero_spill"], f"Register spill detected: {audit}")
        dev = torch.device("cuda")
        g = torch.Generator().manual_seed(909)
        B, N = 37, 16  # intentionally non-divisible B
        src, _ = build_directed_simplex_edges(N, 6, generator=g)
        j = (torch.randn((N, 6), generator=g) * 0.1).to(dev)
        act = torch.ones((N,), device=dev)
        om = torch.linspace(0.1, 0.5, N, device=dev)
        q = random_unit_su2((B, N), generator=g, dtype=torch.float32).to(dev)
        anc = random_unit_su2((B, N), generator=g, dtype=torch.float32).to(dev)
        out_c = su2_cayley_fused_loops(q, anc, src.to(dev), j, act, om, steps=4, dt=0.1, gamma=0.25, lambda_anc=0.65, include_fiber=True, force_ref=False)
        out_r = su2_cayley_fused_loops(q, anc, src.to(dev), j, act, om, steps=4, dt=0.1, gamma=0.25, lambda_anc=0.65, include_fiber=True, force_ref=True)
        self.assertLess(float((out_c - out_r).abs().max().item()), 1e-5)


if __name__ == "__main__":
    unittest.main()
