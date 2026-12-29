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
"""Stage S1 tests: SanctuaryTransport (SHM/TCP), circadian weather, thermal/pain drives, 64x64 vision & 4-troop."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from holofield.neuromodulation import HomeostaticDrives
from holofield.portal3d import InteractiveWorld3D, _PORTAL3D_HTML
from holofield.recursive_language import RecursiveGHRRCodec, ground_3d_telemetry_to_utterance
from holofield.sanctuary_transport import (
    CircadianWeatherSim,
    SanctuaryMotorPacket,
    SanctuaryObservation,
    ShmRingTransport,
    TcpSanctuaryClient,
    TcpSanctuaryServer,
)
from holofield.vision3d import BinocularS2VisualCortex3D
from holofield.warp_world3d import MAX_PRIMS


class TestPhase4S1SanctuaryBridge(unittest.TestCase):
    def test_s1_01_homeostatic_thermal_wetness_pain_circadian(self) -> None:
        d = HomeostaticDrives(hunger=0.2, thirst=0.2, sleep_pressure=0.1)
        base_cost = d.drive_cost()
        self.assertAlmostEqual(d.extended_drive_cost(), base_cost, places=6)

        # Rain outside in cold air increases wetness, chills body, raises discomfort & lowers reward
        r_cold = d.step_environment(4.0, raining=True, under_roof=False, impact_impulse=0.0, dt=1.0)
        self.assertGreater(r_cold["coat_wetness"], 0.05)
        self.assertLess(r_cold["body_temp_c"], 25.0)
        self.assertLess(r_cold["reward_delta"], 0.0)

        # Stepping inside warm hearth dries coat & relieves thermal discomfort
        for _ in range(10):
            r_warm = d.step_environment(25.5, raining=True, under_roof=True, impact_impulse=0.0, dt=1.0)
        self.assertLess(r_warm["coat_wetness"], r_cold["coat_wetness"])
        self.assertGreater(r_warm["body_temp_c"], r_cold["body_temp_c"])

        # Hard fall impulse triggers nociceptive pain spike
        r_fall = d.step_environment(25.5, under_roof=True, impact_impulse=1.5, dt=0.1)
        self.assertGreater(r_fall["pain_nociception"], 0.5)

    def test_s1_02_circadian_weather_sim_15min_cycle(self) -> None:
        sim = CircadianWeatherSim(day_length_sec=900.0, initial_phase=0.0, seed=2026)
        st_mid = sim.state_dict()
        self.assertFalse(st_mid["is_day"])
        self.assertLess(st_mid["sun_elev"], -0.9)
        self.assertGreater(st_mid["moon_elev"], 0.9)
        self.assertGreater(st_mid["star_alpha"], 0.5)

        sim.step(dt=450.0)  # advance to noon
        st_noon = sim.state_dict()
        self.assertTrue(st_noon["is_day"])
        self.assertGreater(st_noon["sun_elev"], 0.9)
        self.assertGreater(st_noon["outdoor_temp_c"], st_mid["outdoor_temp_c"])
        self.assertEqual(st_noon["star_alpha"], 0.0)

    def test_s1_03_shm_ring_lossless_64x64_4troop_roundtrip(self) -> None:
        rng = np.random.default_rng(123)
        eyes = rng.integers(0, 256, size=(4, 2, 64, 64, 3), dtype=np.uint8)
        obs = SanctuaryObservation(
            tick_id=42,
            eyes_rgb=eyes,
            sensors=[{"temp_c": 25.0, "wet": 0.0} for _ in range(4)],
            weather={"weather": "clear", "outdoor_temp_c": 18.0},
        )
        with ShmRingTransport(max_payload_bytes=512 * 1024, create=True) as writer:
            with ShmRingTransport(name=writer.name, create=False) as reader:
                writer.write(obs)
                got = reader.read_latest()
                self.assertIsNotNone(got)
                assert got is not None
                self.assertEqual(got.tick_id, 42)
                self.assertEqual(got.eyes_rgb.shape, (4, 2, 64, 64, 3))
                self.assertTrue(np.array_equal(got.eyes_rgb, eyes))
                self.assertEqual(got.weather["weather"], "clear")

    def test_s1_04_tcp_sanctuary_roundtrip(self) -> None:
        rng = np.random.default_rng(999)
        fixed_eyes = rng.integers(0, 256, size=(2, 2, 32, 32, 3), dtype=np.uint8)

        def _fake_step(pkt: SanctuaryMotorPacket) -> SanctuaryObservation:
            return SanctuaryObservation(
                tick_id=pkt.tick_id,
                eyes_rgb=fixed_eyes,
                sensors=[{"idx": i, "ok": True} for i in range(2)],
                weather={"weather": "rain"},
            )

        srv = TcpSanctuaryServer(_fake_step, host="127.0.0.1", port=0)
        try:
            with TcpSanctuaryClient(host="127.0.0.1", port=srv.port) as cli:
                obs = cli.step(SanctuaryMotorPacket(tick_id=7, commands=[{"fwd": 0.2}, {"fwd": -0.1}]))
                self.assertEqual(obs.tick_id, 7)
                self.assertTrue(np.array_equal(obs.eyes_rgb, fixed_eyes))
                self.assertEqual(obs.weather["weather"], "rain")
        finally:
            srv.close()

    def test_s1_05_vision3d_64x64_fwd_bwd_and_w8a8(self) -> None:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        m = BinocularS2VisualCortex3D(img_size=64, use_fused_cuda=(dev == "cuda"), use_mono_kernel=(dev == "cuda"), seed=11).to(dev)
        el = torch.rand((2, 64, 64, 3), device=dev)
        er = torch.rand((2, 64, 64, 3), device=dev)
        out = m(el, er, quantize=False)
        self.assertEqual(tuple(out["logits"].shape), (2, 8))
        out["logits"].sum().backward()
        with torch.no_grad():
            o8 = m(el, er, quantize=True)
            self.assertTrue(torch.isfinite(o8["logits"]).all())

    def test_s1_06_portal3d_4troop_momo_pip_kiki_luna_64px(self) -> None:
        self.assertGreaterEqual(MAX_PRIMS, 64)
        portal = InteractiveWorld3D(seed=2026, device="cpu", closed_loop_3d=True, troop_size=4, eye_size=64)
        self.assertEqual([m.name for m in portal.marmosets], ["Momo", "Pip", "Kiki", "Luna"])
        for _ in range(4):
            portal.step(dt=0.08, step_brain=True)
        st = portal.state_dict()
        self.assertEqual(st["troop_size"], 4)
        self.assertEqual(st["eye_size"], 64)
        self.assertEqual(len(st["troop"]), 4)
        self.assertEqual(len(st["gaze_overlay"]), 4)
        self.assertIn("weather", st)
        self.assertIn("outdoor_temp_c", st["weather"])

        # Selected eye switching renders PNG cleanly
        self.assertEqual(portal.select_eye(2), 2)
        eye_png = portal.render_eyes_png()
        self.assertEqual(eye_png[:8], b"\x89PNG\r\n\x1a\n")
        self.assertIn('id="eye-pills"', _PORTAL3D_HTML)
        self.assertIn('id="stat-weather"', _PORTAL3D_HTML)

    def test_s1_07_sanctuary_lexicon_and_truthful_feelings(self) -> None:
        codec = RecursiveGHRRCodec(n_blocks=512, seed=2026)
        for w in ("momo", "pip", "kiki", "luna", "warm", "cold", "wet", "rain", "snow", "inside", "outside", "fire", "hurt"):
            self.assertIn(w, codec.word_vecs)
        u_hurt = ground_3d_telemetry_to_utterance(
            {"name": "Luna", "action": "DETOUR_OBSTACLE", "top_classes": [], "pain_nociception": 0.7},
            codec,
            tick=10,
        )
        self.assertIn("hurt", str(u_hurt["text"]))
        u_cold = ground_3d_telemetry_to_utterance(
            {"name": "Kiki", "action": "EXPLORE_SCAN", "top_classes": [], "thermal_discomfort": 0.6, "body_temp_c": 12.0},
            codec,
            tick=11,
        )
        self.assertIn("cold", str(u_cold["text"]))


if __name__ == "__main__":
    unittest.main()
