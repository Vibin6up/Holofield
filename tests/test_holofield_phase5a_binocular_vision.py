# Copyright 2026 Vibin6up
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
        self.assertLess(float((s1_l.norm(dim=-1) - 1.0).abs().max().item()), 1e-5)
        self.assertLess(float((s1_r.norm(dim=-1) - 1.0).abs().max().item()), 1e-5)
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
        for _ in range(20):
            frame = w.step()
        self.assertTrue(frame["learning"]["pixel_only"])
        self.assertTrue(frame["brain_a"]["vision"]["enabled"])
        self.assertIsNone(w.brain_a.vision.readout.weight.grad_fn)  # type: ignore[union-attr]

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
        self.assertEqual(sum(p.numel() for p in cortex.parameters()), 5797)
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
            for h in out2["hiddens"]:  # type: ignore[union-attr]
                rms = float(torch.sqrt((h * h).mean()).item())
                self.assertLessEqual(float(h.abs().max().item()) / max(rms, 1e-12), math.sqrt(3.0) + 1e-4)
                self.assertLess(float((h.norm(dim=-1) - 1.0).abs().max().item()), 1e-5)

            # K=2x test-time extrapolation (k_ticks: 2 -> 4) keeps exact S^2 norms
            out4 = cortex(el, er, k_override=4)
            for h in out4["hiddens"]:  # type: ignore[union-attr]
                self.assertLess(float((h.norm(dim=-1) - 1.0).abs().max().item()), 1e-5)

            # Full end-to-end PTQ W8A8 INT8 stays strictly finite
            out_q = cortex(el, er, quantize=True)
            self.assertTrue(torch.isfinite(out_q["logits"]).all())  # type: ignore[arg-type]
            rep = quantize_visual_cortex_w8a8(cortex, el, er, gt_p)
            self.assertGreaterEqual(rep["compression_ratio"], 3.5)
            self.assertGreater(rep["cosine_sim"], 0.99)


if __name__ == "__main__":
    unittest.main()
