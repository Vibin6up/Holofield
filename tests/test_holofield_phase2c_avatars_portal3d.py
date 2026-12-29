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
"""Phase 2C test suite: articulated marmoset/visitor avatars, MAX_PRIMS=32, 3D Portal."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import unittest
import urllib.error
import urllib.request

import torch

from holofield.avatars3d import (
    MARMOSET_PRIM_COUNT,
    VISITOR_PRIM_COUNT,
    HumanVisitorAvatar3D,
    MarmosetAvatar3D,
    encode_rgb_png,
)
from holofield.portal3d import InteractiveWorld3D, create_3d_portal_server
from holofield.warp_world3d import (
    FLAG_EMISSIVE,
    FLAG_VISIBLE,
    MAX_PRIMS,
    PRIM_SPHERE,
    WarpWorld3D,
    has_warp_cuda,
)

PNG_SIG = b"\x89PNG\r\n\x1a\n"


class TestPhase2CAvatarsPortal3D(unittest.TestCase):
    def test_p2c_01_warp_32prims_and_ignore_group(self) -> None:
        self.assertGreaterEqual(MAX_PRIMS, 32)
        dev = "cuda" if has_warp_cuda() else "cpu"
        w = WarpWorld3D(batch_size=1, height=32, width=32, device=dev, use_warp=(dev == "cuda"), seed=17)
        self.assertEqual(tuple(w.prim_data.shape), (1, MAX_PRIMS, 16))
        w.prim_data.zero_()
        w.set_illuminant_cct(5500.0)
        w.agent_state[:, 1] = 0.50
        w.agent_state[:, 2] = 0.0
        w.agent_state[:, 6] = 0.0

        # Put a bright red sphere right in front of the camera in owner_group=1
        w.prim_data[0, 0, 0] = PRIM_SPHERE
        w.prim_data[0, 0, 1] = 0.0
        w.prim_data[0, 0, 2] = 0.50
        w.prim_data[0, 0, 3] = 0.70
        w.prim_data[0, 0, 4] = 0.30
        w.prim_data[0, 0, 7] = 0.95
        w.prim_data[0, 0, 8] = 0.12
        w.prim_data[0, 0, 9] = 0.12
        w.prim_data[0, 0, 11] = FLAG_VISIBLE
        w.prim_data[0, 0, 15] = 1.0  # owner_group=1

        # And a bright green hand sphere in owner_group=0 (must remain visible even with ignore_group=1)
        w.prim_data[0, 1, 0] = PRIM_SPHERE
        w.prim_data[0, 1, 1] = 0.35
        w.prim_data[0, 1, 2] = 0.50
        w.prim_data[0, 1, 3] = 0.75
        w.prim_data[0, 1, 4] = 0.14
        w.prim_data[0, 1, 7] = 0.12
        w.prim_data[0, 1, 8] = 0.95
        w.prim_data[0, 1, 9] = 0.18
        w.prim_data[0, 1, 11] = FLAG_VISIBLE
        w.prim_data[0, 1, 15] = 0.0

        el_all, _ = w.render_binocular(ignore_group=0)
        el_all = el_all.clone()
        el_masked, _ = w.render_binocular(ignore_group=1)
        el_masked = el_masked.clone()
        # Center red sphere disappears when ignore_group=1
        red_all = float((el_all[0, 14:18, 14:18, 0] - el_all[0, 14:18, 14:18, 2]).mean().item())
        red_msk = float((el_masked[0, 14:18, 14:18, 0] - el_masked[0, 14:18, 14:18, 2]).mean().item())
        self.assertGreater(red_all, 0.30)
        self.assertLess(red_msk, 0.10)
        # Green hand (owner_group=0) stays visible
        green_excess = float((el_masked[0, :, :, 1] - el_masked[0, :, :, 0]).amax().item())
        self.assertGreater(green_excess, 0.30)

        # StrictPixelProxy must still block render_camera
        proxy = w.as_pixel_proxy()
        with self.assertRaises(RuntimeError):
            getattr(proxy, "render_camera")

        # render_camera produces expected (H, W, 3) tensor
        cam = w.render_camera((0.0, 1.0, -2.0), 0.0, -0.2, width=160, height=100, ignore_group=0)
        self.assertEqual(tuple(cam.shape), (100, 160, 3))
        self.assertTrue(torch.isfinite(cam).all())

    def test_p2c_02_marmoset_avatar_tufts_hands_and_eye_pose(self) -> None:
        pd = torch.zeros((1, MAX_PRIMS, 16), dtype=torch.float32)
        m = MarmosetAvatar3D(name="Marmoset-A", owner_group=1, pos=(0.2, 0.0, 0.5), body_yaw=0.4, head_yaw=-0.1)
        nxt = m.write_to_prim_data(pd, 0, 0)
        self.assertEqual(nxt, MARMOSET_PRIM_COUNT)
        self.assertEqual(MARMOSET_PRIM_COUNT, 7)
        # Two white ear-tufts (slots 2 & 3)
        for s in (2, 3):
            self.assertEqual(int(pd[0, s, 0].item()), PRIM_SPHERE)
            self.assertGreater(float(pd[0, s, 7:10].mean().item()), 0.90)
            self.assertEqual(int(pd[0, s, 15].item()), 1)
        # Two hands (slots 4 & 5) with owner_group=0 for P0 self-hand visibility
        for s in (4, 5):
            self.assertEqual(int(pd[0, s, 0].item()), PRIM_SPHERE)
            self.assertEqual(int(pd[0, s, 15].item()), 0)
        eye_c, wyaw, wpitch, verg = m.eye_pose()
        self.assertAlmostEqual(wyaw, 0.3, places=5)
        self.assertGreater(eye_c[1], 0.45)
        self.assertGreater(verg, 0.0)

    def test_p2c_03_visitor_avatar_visibility_and_gaze_response(self) -> None:
        pd = torch.zeros((1, MAX_PRIMS, 16), dtype=torch.float32)
        v = HumanVisitorAvatar3D(present=True, pos=(0.0, 0.88, -1.5), wave_timer=1.0)
        nxt = v.write_to_prim_data(pd, 0, 14)
        self.assertEqual(nxt - 14, VISITOR_PRIM_COUNT)
        self.assertEqual(int(pd[0, 18, 11].item()) & FLAG_EMISSIVE, FLAG_EMISSIVE)
        v.present = False
        v.write_to_prim_data(pd, 0, 14)
        self.assertEqual(float(pd[0, 14:19, 0].abs().sum().item()), 0.0)

        dev = "cuda" if has_warp_cuda() else "cpu"
        pw = InteractiveWorld3D(seed=99, device=dev, closed_loop_3d=False)
        pw.set_camera_mode("spectator")
        pw.step(step_brain=False)
        eye_no_vis = pw._eye_a_l.clone()
        pw.set_camera_mode("visitor")
        pw.visitor.pos = (-0.5, 0.88, -1.0)
        for _ in range(8):
            pw.step(dt=0.10, step_brain=False)
        eye_with_vis = pw._eye_a_l.clone()
        # Entering Visitor mode changes Marmoset-A's rendered retinal view
        self.assertGreater(float((eye_with_vis - eye_no_vis).abs().mean().item()), 5e-3)
        # Marmoset-A turns head toward visitor (negative Z direction -> |yaw| > 1.8 rad from +Z)
        a_yaw = pw.marm_a.body_yaw + pw.marm_a.head_yaw
        self.assertGreater(abs(a_yaw), 1.6)

    def test_p2c_04_camera_modes_drop_wave_cct_and_png(self) -> None:
        dev = "cuda" if has_warp_cuda() else "cpu"
        pw = InteractiveWorld3D(seed=101, device=dev)
        for mode in ("spectator", "visitor", "eye_a", "eye_b"):
            pw.set_camera_mode(mode)
            png = pw.render_view_png(width=160, height=100)
            self.assertTrue(png.startswith(PNG_SIG), f"Invalid PNG for mode {mode}")
            self.assertGreater(len(png), 500)
        eyes_png = pw.render_eyes_png()
        self.assertTrue(eyes_png.startswith(PNG_SIG))
        self.assertEqual(encode_rgb_png(torch.zeros((8, 8, 3)))[:8], PNG_SIG)

        pw.set_camera_mode("visitor")
        res = pw.drop_object("cube")
        self.assertTrue(res["ok"])
        self.assertEqual(res["kind"], "cube")
        pw.trigger_wave(2.0)
        self.assertGreater(pw.visitor.wave_timer, 0.5)
        self.assertAlmostEqual(pw.set_cct(2200.0), 2200.0)
        self.assertAlmostEqual(pw.set_cct(7500.0), 7500.0)

    def test_p2c_05_portal3d_http_endpoints_and_csrf(self) -> None:
        dev = "cuda" if has_warp_cuda() else "cpu"
        srv = create_3d_portal_server(host="127.0.0.1", port=0, seed=77, device=dev, auto_step=False)
        port = srv.server_address[1]
        csrf = srv.csrf_token  # type: ignore[attr-defined]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            base = f"http://127.0.0.1:{port}"
            html = urllib.request.urlopen(base + "/").read().decode("utf-8")
            self.assertIn("Holofield 3D Observatory Portal", html)
            st = json.loads(urllib.request.urlopen(base + "/api/3d/state").read().decode("utf-8"))
            self.assertEqual(st["camera_mode"], "spectator")
            frame = urllib.request.urlopen(base + "/api/3d/frame").read()
            self.assertTrue(frame.startswith(PNG_SIG))
            eyes = urllib.request.urlopen(base + "/api/3d/eyes").read()
            self.assertTrue(eyes.startswith(PNG_SIG))

            def _post(path: str, payload: dict, token: str | None = csrf, origin: str | None = None):
                hdrs = {"Content-Type": "application/json"}
                if token is not None:
                    hdrs["X-Holofield-CSRF"] = token
                if origin is not None:
                    hdrs["Origin"] = origin
                req = urllib.request.Request(
                    base + path,
                    data=json.dumps(payload).encode("utf-8"),
                    headers=hdrs,
                    method="POST",
                )
                return urllib.request.urlopen(req)

            # Cross-origin without valid CSRF must return 403
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                _post("/api/3d/mode", {"mode": "visitor"}, token="bad", origin="http://evil.example")
            self.assertEqual(ctx.exception.code, 403)

            r_mode = json.loads(_post("/api/3d/mode", {"mode": "visitor"}).read().decode("utf-8"))
            self.assertTrue(r_mode["ok"])
            self.assertTrue(r_mode["visitor_present"])

            r_mv = json.loads(_post("/api/3d/move", {"fwd": 0.25, "dyaw": 0.1}).read().decode("utf-8"))
            self.assertTrue(r_mv["ok"])

            r_drop = json.loads(_post("/api/3d/drop", {"kind": "drink"}).read().decode("utf-8"))
            self.assertTrue(r_drop["ok"])

            r_wave = json.loads(_post("/api/3d/wave", {}).read().decode("utf-8"))
            self.assertTrue(r_wave["waving"])

            r_cct = json.loads(_post("/api/3d/cct", {"kelvin": 2700}).read().decode("utf-8"))
            self.assertAlmostEqual(r_cct["cct_kelvin"], 2700.0)

            r_chat = json.loads(_post("/api/3d/chat", {"text": "hello", "target": "both"}).read().decode("utf-8"))
            self.assertTrue(r_chat["ok"])
        finally:
            srv.stop_event.set()  # type: ignore[attr-defined]
            srv.shutdown()
            srv.server_close()

    def test_p2c_06_observatory_cli_world_3d_help(self) -> None:
        out = subprocess.check_output(
            [sys.executable, "-m", "holofield.observatory", "--help"],
            text=True,
        )
        self.assertIn("3d", out)


if __name__ == "__main__":
    unittest.main()
