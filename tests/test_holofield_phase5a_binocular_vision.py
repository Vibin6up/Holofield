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
"""Phase 5A tests: 14-ganglion binocular S^2 Kadanoff visual cortex, stereo disparity,
true wall occlusion, 12->14 seamless checkpoint upgrade, live Eye UI & RSS soak.
"""

from __future__ import annotations

import base64
import math
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn

from holofield.checkpoint import load_world_checkpoint, save_world_checkpoint, verify_checkpoint
from holofield.connectome import MarmosetBrain
from holofield.marmoset_world import DualMarmosetWorld, _process_rss_mib
from holofield.observatory import _WEB_HTML
from holofield.vision import (
    VISION_CLASSES,
    BinocularS2VisualCortex,
    encode_rgb_b64,
    generate_gpu_binocular_batch,
    quantize_visual_cortex_w8a8,
    render_binocular_eye_views,
)


class TestPhase5ABinocularVision(unittest.TestCase):
    def test_p5a_01_layer3_14_ganglia_and_zero_norm_scaffolding(self) -> None:
        # Backward compatibility: Layers 0/1/2 keep exact 4/7/12 ganglia
        self.assertEqual(len(MarmosetBrain(layer=0, seed=1).ganglia), 4)
        self.assertEqual(len(MarmosetBrain(layer=1, seed=1).ganglia), 7)
        self.assertEqual(len(MarmosetBrain(layer=2, seed=1).ganglia), 12)

        # Layer 3 adds symmetric visual_v1_left + visual_v1_right -> 14 ganglia
        b3 = MarmosetBrain(layer=3, seed=51)
        self.assertEqual(len(b3.ganglia), 14)
        self.assertIn("visual_v1_left", b3.ganglia)
        self.assertIn("visual_v1_right", b3.ganglia)
        self.assertIsNotNone(b3.vision)
        assert b3.vision is not None

        # Bow-Tie connectome law: V1 periphery cannot wire directly to another periphery
        self.assertFalse(b3.allowed_direct_edge("visual_v1_left", "vocal_text_production"))
        self.assertTrue(b3.allowed_direct_edge("visual_v1_left", "trn_thalamic_gate"))
        self.assertTrue(b3.allowed_direct_edge("visual_v1_right", "parietal_numeric_compute"))

        # Zero LayerNorm / BatchNorm / RMSNorm inside the S^2 visual cortex
        for mod in b3.vision.modules():
            self.assertNotIsInstance(mod, (nn.LayerNorm, nn.BatchNorm1d, nn.BatchNorm2d, nn.GroupNorm))

    def test_p5a_02_s2_unit_sphere_norms_and_binocular_stereo_disparity(self) -> None:
        cortex = BinocularS2VisualCortex(c0=6, c1=8, k_ticks=2, seed=52)
        gen = torch.Generator().manual_seed(52)
        eye_l = torch.rand((2, 24, 24, 3), generator=gen)
        eye_r_diff = torch.roll(eye_l, shifts=2, dims=2)  # horizontal stereo parallax

        out = cortex(eye_l, eye_r_diff)
        s1_l = out["s1_l"]
        s1_r = out["s1_r"]
        disp = out["disparity"]
        self.assertLess(float((s1_l.norm(dim=2) - 1.0).abs().max().item()), 1e-5)
        self.assertLess(float((s1_r.norm(dim=2) - 1.0).abs().max().item()), 1e-5)
        self.assertGreater(float(disp.mean().item()), 0.05)

        # Outlier ceiling on S^2 is sqrt(3) ~ 1.732
        self.assertLessEqual(float(s1_l.abs().max().item()), math.sqrt(3.0) + 1e-4)

        # Glial tension is strictly positive and finite
        self.assertGreater(float(out["glial_l"]), 0.0)
        self.assertGreater(float(out["glial_r"]), 0.0)

        # Base64 eye encoding has exact 24 * 24 * 3 = 1728 raw RGB bytes
        b64 = encode_rgb_b64(eye_l[0])
        self.assertEqual(len(base64.b64decode(b64)), 24 * 24 * 3)

    def test_p5a_03_occluded_eye_renderer_hides_objects_behind_locked_walls(self) -> None:
        world = DualMarmosetWorld(seed=53, stage="D5", layout="4room")
        # Doors & gates locked: Marmoset-A in NW (2.5, 2.5) must NOT see drink in SW (2, 10) or red_key in NE (14, 4)
        el_a, er_a, gt_a = render_binocular_eye_views(
            (2.5, 2.5), world, partner_pos=(12.5, 9.5), partner_is_a=False, size=24, view_radius=4.8
        )
        self.assertEqual(el_a.shape, (24, 24, 3))
        self.assertEqual(er_a.shape, (24, 24, 3))
        # Food at (2, 1) IS in NW quadrant -> visible!
        self.assertEqual(gt_a["food"], 1.0)
        # Partner at (12.5, 9.5) and drink at (2, 10) are occluded / out of range
        self.assertEqual(gt_a["partner"], 0.0)
        self.assertEqual(gt_a["drink"], 0.0)
        # Left and Right eyes must differ (real stereo baseline offset)
        self.assertGreater(float((el_a - er_a).abs().mean().item()), 1e-3)

    def test_p5a_04_online_visual_readout_learns_without_autograd_graph(self) -> None:
        world = DualMarmosetWorld(seed=54, stage="D5", layout="4room", brain_layer=3)
        br = world.brain_a
        assert br.vision is not None

        # Train briefly on real rendered eye views with online no_grad delta rule
        for _ in range(30):
            el, er, gt = render_binocular_eye_views(br.position, world, partner_pos=world.brain_b.position)
            br.observe_binocular_eyes(el, er, gt_present=gt, learn_readout=True)

        # Zero autograd graphs retained anywhere on visual weights or anchors
        self.assertIsNone(br.vision.readout.weight.grad_fn)
        self.assertIsNone(br.ganglia["visual_v1_left"].last_anchor.grad_fn)
        self.assertIsNone(br.ganglia["visual_v1_right"].last_anchor.grad_fn)
        self.assertGreater(br.last_visual_acc, 0.70)
        self.assertEqual(len(br.last_visual_probs), len(VISION_CLASSES))

    def test_p5a_05_seamless_12_to_14_ganglion_checkpoint_upgrade_preserves_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "legacy_12g.json"
            # Build & save a legacy Layer-2 (12-ganglion) world with taught words
            w12 = DualMarmosetWorld(seed=55, stage="D5", layout="4room", brain_layer=2)
            w12.teach_d6()
            w12.human_say("hello := see you", target="both")
            for _ in range(6):
                w12.step()
            self.assertEqual(len(w12.brain_a.ganglia), 12)
            save_world_checkpoint(w12, ckpt)
            ok, msg = verify_checkpoint(ckpt)
            self.assertTrue(ok, msg)

            # Load legacy 12-ganglion checkpoint directly into new Layer-3 (14-ganglion) world!
            w14 = DualMarmosetWorld(seed=999, stage="D0", layout="4room", brain_layer=3)
            load_world_checkpoint(w14, ckpt)
            self.assertEqual(len(w14.brain_a.ganglia), 14)
            self.assertEqual(len(w14.brain_b.ganglia), 14)
            self.assertEqual(w14.step_num, w12.step_num)
            self.assertIn("hello", w14.custom_aliases)
            # First live tick must run smoothly with real eye feeds & binocular V1 firing
            f = w14.step()
            self.assertTrue(f["brain_a"]["vision"]["enabled"])
            self.assertGreater(len(f["brain_a"]["vision"]["eye_l"]), 100)
            self.assertEqual(len(f["brain_a"]["ganglia"]), 14)

            # Save upgraded 14-ganglion checkpoint and round-trip verify vision weights
            ckpt14 = Path(tmp) / "upgraded_14g.json"
            save_world_checkpoint(w14, ckpt14)
            w14b = DualMarmosetWorld(seed=1, stage="D0", layout="4room", brain_layer=3)
            load_world_checkpoint(w14b, ckpt14)
            assert w14.brain_a.vision is not None and w14b.brain_a.vision is not None
            diff = float(
                (w14.brain_a.vision.readout.weight - w14b.brain_a.vision.readout.weight).abs().max().item()
            )
            self.assertEqual(diff, 0.0)

    def test_p5a_06_observatory_eye_ui_markup_and_rss_soak(self) -> None:
        self.assertIn("eyeAL", _WEB_HTML)
        self.assertIn("eyeAR", _WEB_HTML)
        self.assertIn("eyeBL", _WEB_HTML)
        self.assertIn("eyeBR", _WEB_HTML)
        self.assertIn("L-V1 (S2)", _WEB_HTML)
        self.assertIn("R-V1 (S2)", _WEB_HTML)
        self.assertIn("Vision S² Disp:", _WEB_HTML)
        self.assertIn("toggleBrainEyes", _WEB_HTML)
        self.assertIn("toggleAllEyes", _WEB_HTML)
        self.assertIn("show-eyes", _WEB_HTML)
        self.assertIn("visTagsA", _WEB_HTML)

        world = DualMarmosetWorld(seed=56, stage="D5", layout="4room", brain_layer=3)
        world.teach_d6()
        for _ in range(20):
            world.step()
        rss_0 = _process_rss_mib()
        for _ in range(180):
            world.step()
        rss_1 = _process_rss_mib()
        self.assertLess(rss_1 - rss_0, 25.0, f"RSS leak: {rss_0:.1f} -> {rss_1:.1f} MiB")

    def test_p5a_07_pixel_only_mode_uses_zero_symbolic_coordinates(self) -> None:
        w = DualMarmosetWorld(seed=57, stage="D5", layout="4room", brain_layer=3, pixel_only=True)
        w.teach_d6()

        def _forbid(*_a, **_kw):
            raise AssertionError("Symbolic _visible_objects_for MUST NOT be called in pixel_only mode!")

        w._visible_objects_for = _forbid  # type: ignore[method-assign]
        frame = {}
        seen_disparities = []
        for _ in range(20):
            frame = w.step()
            seen_disparities.append(float(frame["learning"]["vision_disparity_a"]))
        self.assertTrue(frame["learning"]["pixel_only"])
        self.assertTrue(frame["brain_a"]["vision"]["enabled"])
        self.assertGreater(max(seen_disparities), 0.0, "Pixel-only pass must produce non-zero stereo disparity")
        self.assertEqual(len(frame["brain_a"]["vision"]["probs"]), len(VISION_CLASSES))
        self.assertIsNone(w.brain_a.vision.readout.weight.grad_fn)  # type: ignore[union-attr]
        # Verify online readout weights stay untouched (learn_readout=False in pixel_only mode)
        self.assertEqual(w.brain_a._vis_att, 0)

    def test_p5a_08_gpu_batched_stereo_renderer_and_bearing_training(self) -> None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cortex = BinocularS2VisualCortex(c0=6, c1=8, k_ticks=2, seed=58).to(dev)
        opt = torch.optim.AdamW(cortex.parameters(), lr=6e-3)
        gen = torch.Generator(device=dev).manual_seed(58)

        el, er, gt_p, gt_off, gt_db, gt_dm = generate_gpu_binocular_batch(32, dev, gen)
        self.assertEqual(el.shape, (32, 24, 24, 3))
        self.assertEqual(er.shape, (32, 24, 24, 3))
        self.assertEqual(gt_off.shape, (32, len(VISION_CLASSES), 2))

        losses = []
        for _ in range(15):
            out = cortex(el, er)
            l_det = torch.nn.functional.binary_cross_entropy_with_logits(out["logits"], gt_p)
            mask = gt_p.unsqueeze(-1)
            l_bear = (torch.nn.functional.smooth_l1_loss(out["bearing_xy"], gt_off, reduction="none") * mask).sum() / mask.sum().clamp_min(1.0)
            loss = l_det + l_bear
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        self.assertLess(losses[-1], losses[0])

        # decode_pixel_percepts produces room-clamped objects strictly from visual output
        with torch.no_grad():
            o1 = cortex(el[:1], er[:1])
            objs, _ = cortex.decode_pixel_percepts(o1, (5.0, 5.0), prob_thresh=0.0)
            self.assertGreaterEqual(len(objs), 1)
            for ob in objs:
                self.assertTrue(0 <= ob["pos"][0] <= 15)
                self.assertTrue(0 <= ob["pos"][1] <= 11)

    def test_p5a_09_visual_cortex_w8a8_int8_lossless_parity(self) -> None:
        cortex = BinocularS2VisualCortex(c0=6, c1=8, k_ticks=2, seed=59)
        gen = torch.Generator().manual_seed(59)
        el, er, gt_p, _, _, _ = generate_gpu_binocular_batch(32, torch.device("cpu"), gen)
        rep = quantize_visual_cortex_w8a8(cortex, el, er, gt_p)
        self.assertGreaterEqual(rep["compression_ratio"], 3.5)
        self.assertGreater(rep["cosine_sim"], 0.99)
        self.assertLess(abs(rep["acc_drop_pp"]), 1.0)

    def test_p5a_10_observatory_pixel_only_toggle_roundtrip(self) -> None:
        import json
        import threading
        import urllib.request
        from holofield.observatory import create_web_server

        self.assertIn("btnPixels", _WEB_HTML)
        self.assertIn("PIXEL-ONLY", _WEB_HTML)
        srv = create_web_server(host="127.0.0.1", port=0, seed=510, auto_step=False)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{port}/api/control?cmd=pixel_only", method="POST")
            with urllib.request.urlopen(req, timeout=5) as r:
                self.assertEqual(r.status, 200)
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state", timeout=5) as r:
                st = json.loads(r.read().decode("utf-8"))
            self.assertTrue(st["learning"]["pixel_only"])
        finally:
            srv.stop_event.set()
            srv.shutdown()
            srv.server_close()

    def test_p5a_11_s2v2_damping_equilibrium_k2x_and_full_w8a8(self) -> None:
        cortex = BinocularS2VisualCortex(k_ticks=2, seed=511)
        self.assertEqual(sum(p.numel() for p in cortex.parameters()), 5656)
        self.assertAlmostEqual(cortex.stage0.alpha, 2.2)
        self.assertAlmostEqual(cortex.stage1.alpha, 2.2)
        self.assertAlmostEqual(cortex.stage2.alpha, 2.2)
        for mod in cortex.modules():
            self.assertNotIsInstance(mod, (nn.LayerNorm, nn.BatchNorm1d, nn.BatchNorm2d, nn.GroupNorm))

        gen = torch.Generator().manual_seed(511)
        el, er, gt_p, _, _, _ = generate_gpu_binocular_batch(8, torch.device("cpu"), gen)
        with torch.no_grad():
            out2 = cortex(el, er)
            self.assertTrue(torch.isfinite(out2["eq_loss"]))  # type: ignore[arg-type]
            self.assertTrue(torch.isfinite(out2["fp_loss"]))  # type: ignore[arg-type]
            self.assertEqual(tuple(out2["glial_ps"].shape), (8,))  # type: ignore[union-attr]
            self.assertEqual(tuple(out2["wk_edef_ps"].shape), (8,))  # type: ignore[union-attr]
            for h in out2["hiddens"]:  # type: ignore[union-attr]
                rms = float(torch.sqrt((h * h).mean()).item())
                self.assertLessEqual(float(h.abs().max().item()) / max(rms, 1e-12), math.sqrt(3.0) + 1e-4)
                self.assertLess(float((h.norm(dim=2) - 1.0).abs().max().item()), 1e-5)

            # K=2x test-time extrapolation (k_ticks: 2 -> 4) keeps exact S^2 norms
            out4 = cortex(el, er, k_override=4)
            for h in out4["hiddens"]:  # type: ignore[union-attr]
                self.assertLess(float((h.norm(dim=2) - 1.0).abs().max().item()), 1e-5)

            # Full end-to-end PTQ W8A8 INT8 stays strictly finite
            out_q = cortex(el, er, quantize=True)
            self.assertTrue(torch.isfinite(out_q["logits"]).all())  # type: ignore[arg-type]
            rep = quantize_visual_cortex_w8a8(cortex, el, er, gt_p)
            self.assertGreaterEqual(rep["compression_ratio"], 3.5)
            self.assertGreater(rep["cosine_sim"], 0.99)

    def test_p5a_12_s2_sm86_kernel_zero_spill_parity_and_gradcheck(self) -> None:
        from holofield.s2_cuda import (
            compile_and_audit_s2_sm86_kernels,
            fused_s2_baoab_tick,
            fused_s2_wk_edef,
            s2_cuda_available,
        )
        from holofield.vision import _glial_bc3hw, _parallel_transport_s2, _project_tangent_s2, _rodrigues_s2_rotate

        rep = compile_and_audit_s2_sm86_kernels("sm_86")
        if not rep.get("available"):
            self.skipTest("nvcc unavailable")
        self.assertTrue(rep.get("compiled"), str(rep))
        self.assertTrue(rep.get("all_zero_spill"), f"Register spills found: {rep}")
        if not torch.cuda.is_available() or not s2_cuda_available():
            self.skipTest("CUDA unavailable")

        dev = torch.device("cuda")
        torch.manual_seed(512)

        # 1. Exact BC3HW WK e_def forward + replicate-boundary backward parity + finite diff
        s0 = torch.randn((2, 3, 3, 4, 5), device=dev, dtype=torch.float32)
        s0 = (s0 / s0.norm(dim=2, keepdim=True)).detach().requires_grad_(True)
        s_ref = s0.detach().clone().requires_grad_(True)
        wk_k = 0.25

        g_cu = fused_s2_wk_edef(s0, wk_k)
        s_nchw = s_ref.view(2, 9, 4, 5)
        pad = torch.nn.functional.pad(s_nchw, (1, 1, 1, 1), mode="replicate")
        n_avg = 0.25 * (pad[:, :, :-2, 1:-1] + pad[:, :, 2:, 1:-1] + pad[:, :, 1:-1, :-2] + pad[:, :, 1:-1, 2:])
        g_ref = 1.0 + wk_k * ((s_nchw - n_avg) ** 2).view(2, 3, 3, 4, 5).sum(dim=2).mean()
        self.assertLess(float((g_cu.squeeze() - g_ref).abs().item()), 1e-5)

        g_cu.backward(torch.tensor([1.73], device=dev))
        g_ref.backward(torch.tensor(1.73, device=dev))
        self.assertLess(float((s0.grad - s_ref.grad).abs().max().item()), 1e-5)

        with torch.no_grad():
            eps = 1e-3
            s_base = s0.detach().clone()
            max_fd = 0.0
            for idx in ((0, 0, 0, 0, 0), (0, 1, 1, 0, 2), (1, 2, 2, 2, 3)):
                sp = s_base.clone(); sp[idx] += eps
                sm = s_base.clone(); sm[idx] -= eps
                gp = float(fused_s2_wk_edef(sp, wk_k).item()) * 1.73
                gm = float(fused_s2_wk_edef(sm, wk_k).item()) * 1.73
                fd = (gp - gm) / (2.0 * eps)
                max_fd = max(max_fd, abs(fd - float(s0.grad[idx].item())))
            self.assertLess(max_fd, 2e-3)

        # 2. Exact BC3HW BAOAB tick forward & backward parity (v=0, v!=0, AND exact w=0/h=0 Taylor check)
        dt, mu, damp = 0.1, 6.0, math.exp(-(2.0 * 2.2 + 0.5) * 0.1)
        for v_scale, h_scale in ((0.0, 0.0), (0.0, 0.5), (0.35, 0.5)):
            raw_s = torch.randn((2, 5, 3, 3, 4), device=dev)
            s_in = (raw_s / raw_s.norm(dim=2, keepdim=True)).detach().requires_grad_(True)
            v_raw = torch.randn((2, 5, 3, 3, 4), device=dev) * v_scale
            v_in = (v_raw - (s_in.detach() * v_raw).sum(dim=2, keepdim=True) * s_in.detach()).requires_grad_(True)
            h_ext = (torch.randn((2, 5, 3, 3, 4), device=dev) * h_scale).requires_grad_(True)
            ex = (torch.randn((2, 5, 3, 3, 4), device=dev) * h_scale).requires_grad_(True)
            aniso = (torch.randn((1, 5, 3, 1, 1), device=dev) * (1.0 if h_scale > 0 else 0.0)).requires_grad_(True)
            bias = (torch.randn((1, 5, 3, 1, 1), device=dev) * (0.2 if h_scale > 0 else 0.0)).requires_grad_(True)
            g_wk = torch.tensor([1.18], device=dev, requires_grad=True)

            cu_inputs = [s_in, v_in, h_ext, ex, aniso, bias, g_wk]
            ref_inputs = [t.detach().clone().requires_grad_(True) for t in cu_inputs]

            sc, vc, hc, tc = fused_s2_baoab_tick(s_in, v_in, h_ext, ex, aniso, bias, g_wk, dt, mu, damp)

            sr, vr, her, exr, anr, bir, gr = ref_inputs
            h_raw = her + bir + anr * sr + gr * exr
            h_eff_r, tens_r = _glial_bc3hw(h_raw)
            v1 = _project_tangent_s2(sr, vr, dim=2) + (0.5 * dt * mu) * torch.linalg.cross(sr, h_eff_r, dim=2)
            smid = _rodrigues_s2_rotate(sr, (0.5 * dt) * v1, dim=2)
            v1t = _parallel_transport_s2(sr, smid, v1, dim=2)
            theta = (0.25 * dt) * (smid * h_eff_r).sum(dim=2, keepdim=True)
            v2 = damp * (torch.cos(theta) * v1t + torch.sin(theta) * torch.linalg.cross(smid, v1t, dim=2))
            s1r = _rodrigues_s2_rotate(smid, (0.5 * dt) * v2, dim=2)
            v2t = _parallel_transport_s2(smid, s1r, v2, dim=2)
            v1r = _project_tangent_s2(s1r, v2t + (0.5 * dt * mu) * torch.linalg.cross(s1r, h_eff_r, dim=2), dim=2)

            self.assertLess(float((sc - s1r).abs().max().item()), 1e-5)
            self.assertLess(float((vc - v1r).abs().max().item()), 1e-5)
            self.assertLess(float((hc - h_eff_r).abs().max().item()), 1e-5)
            self.assertLess(float((tc - tens_r).abs().max().item()), 1e-5)

            ws = torch.randn_like(sc)
            wv = torch.randn_like(vc)
            wh = torch.randn_like(hc)
            wt = torch.randn_like(tc)
            l_cu = (sc * ws).sum() + (vc * wv).sum() + (hc * wh).sum() + (tc * wt).sum()
            l_ref = (s1r * ws).sum() + (v1r * wv).sum() + (h_eff_r * wh).sum() + (tens_r * wt).sum()
            l_cu.backward()
            l_ref.backward()
            for name, a, b in zip(("s", "v", "h_ext", "ex", "aniso", "bias", "g_wk"), cu_inputs, ref_inputs):
                self.assertLess(
                    float((a.grad - b.grad).abs().max().item()),
                    1e-4,
                    f"Grad mismatch ({name}, v={v_scale}, h={h_scale}): {float((a.grad - b.grad).abs().max().item())}",
                )

            if v_scale > 0.0:
                with torch.no_grad():
                    eps = 2e-3
                    max_fd = 0.0
                    for ti, idx in ((0, (0, 1, 0, 2, 1)), (1, (1, 2, 2, 0, 1)), (2, (0, 0, 1, 2, 0)), (3, (1, 4, 2, 2, 3)), (4, (0, 2, 1, 0, 0)), (5, (0, 3, 0, 0, 0)), (6, (0,))):
                        base = [t.detach().clone() for t in cu_inputs]
                        tp = [t.clone() for t in base]; tp[ti][idx] += eps
                        tm = [t.clone() for t in base]; tm[ti][idx] -= eps
                        op = fused_s2_baoab_tick(*tp, dt, mu, damp)
                        om = fused_s2_baoab_tick(*tm, dt, mu, damp)
                        diff = (
                            ((op[0].double() - om[0].double()) * ws.double()).sum()
                            + ((op[1].double() - om[1].double()) * wv.double()).sum()
                            + ((op[2].double() - om[2].double()) * wh.double()).sum()
                            + ((op[3].double() - om[3].double()) * wt.double()).sum()
                        )
                        fd = float(diff.item()) / (2.0 * eps)
                        max_fd = max(max_fd, abs(fd - float(cu_inputs[ti].grad[idx].item())))
                    self.assertLess(max_fd, 1e-3, f"FD error too high: {max_fd}")

        # 3. Full BinocularS2VisualCortex fused vs unfused forward & backward parity
        m_cu = BinocularS2VisualCortex(k_ticks=2, use_fused_cuda=True, seed=512).to(dev)
        m_py = BinocularS2VisualCortex(k_ticks=2, use_fused_cuda=False, seed=512).to(dev)
        m_py.load_state_dict(m_cu.state_dict())
        gen = torch.Generator(device=dev).manual_seed(512)
        el, er, gt_p, _, _, _ = generate_gpu_binocular_batch(8, dev, gen)
        oc = m_cu(el, er)
        op = m_py(el, er)
        for k in ("logits", "bearing_xy", "door_color_logit", "door_locked_logit", "switch_locked_logit"):
            self.assertLess(float((oc[k] - op[k]).abs().max().item()), 1e-4)  # type: ignore[operator]
        lc = torch.nn.functional.binary_cross_entropy_with_logits(oc["logits"], gt_p) + 0.35 * oc["eq_loss"] + 0.25 * oc["fp_loss"]  # type: ignore[arg-type,operator]
        lp = torch.nn.functional.binary_cross_entropy_with_logits(op["logits"], gt_p) + 0.35 * op["eq_loss"] + 0.25 * op["fp_loss"]  # type: ignore[arg-type,operator]
        lc.backward()
        lp.backward()
        max_gdiff = 0.0
        for (nm, pc), (_, pp) in zip(m_cu.named_parameters(), m_py.named_parameters()):
            if pc.grad is not None and pp.grad is not None:
                max_gdiff = max(max_gdiff, float((pc.grad - pp.grad).abs().max().item()))
        self.assertLess(max_gdiff, 1e-4)

    def test_p5a_13_s2_mono_kernel_zero_spill_parity_and_gradcheck(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        from holofield.s2_cuda import (
            compile_and_audit_s2_sm86_kernels,
            fused_s2_stage_mono,
            s2_cuda_available,
        )
        from holofield.vision import _glial_bc3hw, _parallel_transport_s2, _project_tangent_s2, _rodrigues_s2_rotate

        self.assertTrue(s2_cuda_available())
        audit = compile_and_audit_s2_sm86_kernels()
        self.assertTrue(audit["all_zero_spill"], f"Register spill detected: {audit}")

        dev = torch.device("cuda")
        old_cudnn_tf32 = torch.backends.cudnn.allow_tf32
        old_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            self._run_p5a_13_inner(dev, fused_s2_stage_mono, _glial_bc3hw, _parallel_transport_s2, _project_tangent_s2, _rodrigues_s2_rotate)
        finally:
            torch.backends.cudnn.allow_tf32 = old_cudnn_tf32
            torch.backends.cuda.matmul.allow_tf32 = old_matmul_tf32

    def _run_p5a_13_inner(self, dev, fused_s2_stage_mono, _glial_bc3hw, _parallel_transport_s2, _project_tangent_s2, _rodrigues_s2_rotate) -> None:
        torch.manual_seed(513)

        def _ref_stage(he, w_dw, w_pw, aniso, bias, w_glob, k_ticks, dt, mu, damp, wk_kappa, use_dil, use_mf):
            B, C, _, H, W = he.shape
            D = C * 3
            s = he
            v = torch.zeros_like(s)
            s_prev = s
            h_eff = s
            tens = None
            for k in range(k_ticks):
                s_prev = s
                sn = s.view(B, D, H, W)
                pad = torch.nn.functional.pad(sn, (1, 1, 1, 1), mode="replicate")
                navg = 0.25 * (pad[:, :, :-2, 1:-1] + pad[:, :, 2:, 1:-1] + pad[:, :, 1:-1, :-2] + pad[:, :, 1:-1, 2:])
                edef_b = ((sn - navg) ** 2).view(B, C, 3, H, W).sum(dim=2).mean(dim=(1, 2, 3))
                g_wk = (1.0 + wk_kappa * edef_b).view(B, 1, 1, 1, 1)
                dil = 2 if (use_dil and (k % 2 == 1)) else 1
                ex_d = torch.nn.functional.conv2d(sn, w_dw, padding=dil, dilation=dil, groups=D)
                ex = torch.nn.functional.conv2d(ex_d, w_pw).view(B, C, 3, H, W)
                he_eff = he + w_glob * s.mean(dim=(3, 4), keepdim=True) if (use_mf and w_glob is not None) else he
                h_raw = he_eff + bias + aniso * s + g_wk * ex
                h_eff, tens = _glial_bc3hw(h_raw)
                v1 = _project_tangent_s2(s, v, dim=2) + (0.5 * dt * mu) * torch.linalg.cross(s, h_eff, dim=2)
                sm = _rodrigues_s2_rotate(s, (0.5 * dt) * v1, dim=2)
                v1t = _parallel_transport_s2(s, sm, v1, dim=2)
                th = (0.25 * dt) * (sm * h_eff).sum(dim=2, keepdim=True)
                v2 = damp * (torch.cos(th) * v1t + torch.sin(th) * torch.linalg.cross(sm, v1t, dim=2))
                s = _rodrigues_s2_rotate(sm, (0.5 * dt) * v2, dim=2)
                v2t = _parallel_transport_s2(sm, s, v2, dim=2)
                v = _project_tangent_s2(s, v2t + (0.5 * dt * mu) * torch.linalg.cross(s, h_eff, dim=2), dim=2)
            return s, s_prev, v, h_eff, tens

        for B, C, H, W, K, use_dil, use_mf in (
            (3, 4, 12, 12, 2, True, True),   # Stage 0 full dilated + mean-field
            (4, 5, 6, 6, 1, False, True),    # Stage 1/2 dt=0.18 k=1 mean-field
            (2, 5, 6, 6, 2, True, False),    # No mean-field
        ):
            D = C * 3
            he0 = torch.randn((B, C, 3, H, W), device=dev)
            he0 = he0 / he0.norm(dim=2, keepdim=True).clamp_min(1e-6)
            wdw0 = torch.randn((D, 1, 3, 3), device=dev) * 0.12
            wpw0 = torch.randn((D, D, 1, 1), device=dev) * 0.12
            an0 = torch.full((1, C, 3, 1, 1), 0.35, device=dev) + 0.05 * torch.randn((1, C, 3, 1, 1), device=dev)
            bi0 = torch.randn((1, C, 3, 1, 1), device=dev) * 0.05
            wg0 = (torch.randn((1, C, 3, 1, 1), device=dev) * 0.15) if use_mf else None
            dt, mu, damp, wk_kappa = 0.18, 6.0, math.exp(-(2.0 * 2.0 + 0.5) * 0.18), 0.25

            cu_in = [t.clone().requires_grad_(True) for t in (he0, wdw0, wpw0, an0, bi0)] + ([wg0.clone().requires_grad_(True)] if wg0 is not None else [None])
            py_in = [t.clone().requires_grad_(True) for t in (he0, wdw0, wpw0, an0, bi0)] + ([wg0.clone().requires_grad_(True)] if wg0 is not None else [None])

            oc = fused_s2_stage_mono(*cu_in, K, dt, mu, damp, wk_kappa, use_dil, use_mf)
            op = _ref_stage(*py_in, K, dt, mu, damp, wk_kappa, use_dil, use_mf)
            for idx in range(5):
                diff = float((oc[idx] - op[idx]).abs().max().item())
                self.assertLess(diff, 1e-5, f"Mono fwd mismatch cfg={(B,C,H,K,use_dil,use_mf)} out={idx}: {diff}")

            # Verify torch.no_grad() inference path (save_traj=0) matches training forward identically
            with torch.no_grad():
                oi = fused_s2_stage_mono(he0, wdw0, wpw0, an0, bi0, wg0, K, dt, mu, damp, wk_kappa, use_dil, use_mf)
                for idx in range(5):
                    self.assertLess(float((oi[idx] - oc[idx].detach()).abs().max().item()), 1e-6)

            # Analytical backward parity (includes eq_loss + fp_loss style weights on ALL 5 outputs)
            ws = [torch.randn_like(op[i]) * 0.3 for i in range(5)]
            lc = sum((oc[i] * ws[i]).sum() for i in range(5))
            lp = sum((op[i] * ws[i]).sum() for i in range(5))
            lc.backward()
            lp.backward()
            for ti, nm in enumerate(("h_ext", "w_dw", "w_pw", "aniso", "bias", "w_global")):
                if cu_in[ti] is None:
                    continue
                gdiff = float((cu_in[ti].grad - py_in[ti].grad).abs().max().item())  # type: ignore[union-attr]
                self.assertLess(gdiff, 1e-4, f"Mono bwd mismatch cfg={(B,C,H,K,use_dil,use_mf)} {nm}: {gdiff}")

            # Central finite-difference check on the (B=3, C=4, 12x12, K=2, dil, mf) case
            if B == 3 and use_mf:
                with torch.no_grad():
                    eps = 2e-3
                    max_fd = 0.0
                    for ti, idx in (
                        (0, (1, 2, 0, 5, 4)),
                        (1, (3, 0, 1, 2)),
                        (2, (2, 5, 0, 0)),
                        (3, (0, 1, 2, 0, 0)),
                        (4, (0, 0, 1, 0, 0)),
                        (5, (0, 2, 1, 0, 0)),
                    ):
                        base = [t.detach().clone() if t is not None else None for t in cu_in]
                        tp = [t.clone() if t is not None else None for t in base]
                        tm = [t.clone() if t is not None else None for t in base]
                        tp[ti][idx] += eps  # type: ignore[index]
                        tm[ti][idx] -= eps  # type: ignore[index]
                        op_p = fused_s2_stage_mono(*tp, K, dt, mu, damp, wk_kappa, use_dil, use_mf)
                        op_m = fused_s2_stage_mono(*tm, K, dt, mu, damp, wk_kappa, use_dil, use_mf)
                        dsum = sum((((op_p[i] - op_m[i]).double() * ws[i].double()).sum()) for i in range(5))
                        fd = float(dsum.item()) / (2.0 * eps)
                        ag = float(cu_in[ti].grad[idx].item())  # type: ignore[union-attr]
                        max_fd = max(max_fd, abs(fd - ag))
                    self.assertLess(max_fd, 1e-3, f"Mono FD error too high: {max_fd}")


    def test_p5a_14_zero_stack_megakernel_parity_and_gauge_folded_w8a8(self) -> None:
        """Verify 0 B stack/spills on all SM_86 kernels, megakernel parity, and clean W8A8 gauge fold."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        from holofield.s2_cuda import compile_and_audit_s2_sm86_kernels, s2_cortex_infer_mega
        from holofield.cuda_kernels import compile_and_audit_sm86_kernels

        s2_audit = compile_and_audit_s2_sm86_kernels()
        self.assertTrue(s2_audit.get("all_zero_spill"), f"S2 spills found: {s2_audit}")
        self.assertTrue(s2_audit.get("all_zero_stack"), f"S2 stack frames found: {s2_audit}")
        su2_audit = compile_and_audit_sm86_kernels()
        self.assertTrue(su2_audit.get("zero_spill"), f"SU2 spills found: {su2_audit}")
        self.assertTrue(su2_audit.get("zero_stack"), f"SU2 stack frames found: {su2_audit}")

        dev = torch.device("cuda")
        prev_c = torch.backends.cudnn.allow_tf32
        prev_m = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            gen = torch.Generator(device=dev).manual_seed(202614)
            el, er, gt_p, *_ = generate_gpu_binocular_batch(32, dev, gen)
            for mf in (False, True):
                for dil in (False, True):
                    m = BinocularS2VisualCortex(
                        c0=4, c1=5, k_ticks=2, dt=0.18, alpha=2.0,
                        use_dilated_wave=dil, use_mean_field=mf, use_mono_kernel=True, seed=1414,
                    ).to(dev).eval()
                    with torch.no_grad():
                        ref = m(el, er)
                        mega = s2_cortex_infer_mega(m, el, er)
                    for k in ("logits", "bearing_xy", "door_color_logit", "door_locked_logit", "switch_locked_logit", "disparity", "glial_ps", "wk_edef_ps"):
                        err = float((ref[k] - mega[k]).abs().max().item())
                        self.assertLess(err, 1e-4, f"Megakernel mismatch {k} (mf={mf}, dil={dil}): {err}")
            # Trained/untrained W8A8 gauge folding preserves logits identically in FP32
            m_g = BinocularS2VisualCortex(c0=4, c1=5, k_ticks=1, dt=0.18, alpha=2.0, use_mean_field=True, use_mono_kernel=True, seed=1415).to(dev).eval()
            with torch.no_grad():
                ref_before = m_g(el, er)["logits"].clone()
                m_g.fold_triplet_scale_gauge()
                ref_after = m_g(el, er)["logits"].clone()
            self.assertLess(float((ref_before - ref_after).abs().max().item()), 1e-5)
            rep = quantize_visual_cortex_w8a8(m_g, el, er, gt_p)
            self.assertLess(abs(float(rep["acc_drop_pp"])), 0.5, f"Unexpected W8A8 drop after gauge fold: {rep}")
        finally:
            torch.backends.cudnn.allow_tf32 = prev_c
            torch.backends.cuda.matmul.allow_tf32 = prev_m


if __name__ == "__main__":
    unittest.main()
