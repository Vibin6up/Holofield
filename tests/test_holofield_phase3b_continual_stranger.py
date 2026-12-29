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
"""Phase 3B tests: Momo & Pip, persistent `.pbkc` MoRAM, hard-negative vision, BWT/PRI & stranger transfer."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from holofield.brain3d import (
    CLASS_DOOR,
    CLASS_DRINK,
    CLASS_FOOD,
    CLASS_PARTNER,
    CLASS_SWITCH,
    EmbodiedMarmoset3D,
    generate_warp3d_vision_batch,
)
from holofield.continual3d import (
    run_8task_continual_benchmark,
    run_stranger_partner_transfer,
)
from holofield.moram import ProductKeyMoRAM
from holofield.portal3d import InteractiveWorld3D, _PORTAL3D_HTML
from holofield.recursive_language import RecursiveGHRRCodec
from holofield.warp_world3d import WarpWorld3D


class TestPhase3BContinualStranger(unittest.TestCase):
    def test_p3b_01_momo_and_pip_names_and_spinors(self) -> None:
        codec = RecursiveGHRRCodec(n_blocks=512, seed=2026)
        self.assertIn("momo", codec.word_vecs)
        self.assertIn("pip", codec.word_vecs)
        self.assertEqual(codec.word_role_map["momo"], "WHO")
        self.assertEqual(codec.word_role_map["pip"], "WHO")

        portal = InteractiveWorld3D(seed=2026, device="cpu", closed_loop_3d=True)
        self.assertEqual(portal.marm_a.name, "Momo")
        self.assertEqual(portal.marm_b.name, "Pip")
        self.assertEqual(portal.brain_3d_a.name, "Momo")
        self.assertEqual(portal.brain_3d_b.name, "Pip")
        for label in ("Momo Eyes", "Pip Eyes", ">Momo<", ">Pip<"):
            self.assertIn(label, _PORTAL3D_HTML)

    def test_p3b_02_persistent_pbkc_and_alias_reload(self) -> None:
        rng = np.random.default_rng(17)
        moram = ProductKeyMoRAM(n_half=128, slot_dim=32, max_slots_per_bucket=4, seed=17)
        k = torch.from_numpy(rng.standard_normal(32).astype(np.float32))
        v = torch.from_numpy(rng.standard_normal(32).astype(np.float32))
        self.assertTrue(moram.write(k, v, key_id=4242, label="test_fact")["ok"])

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "moram.pbkc"
            moram.export_pbkc(p)
            loaded = ProductKeyMoRAM.load_pbkc(p)
            self.assertEqual(loaded.fact_count, 1)
            rd = loaded.read(k, key_id=4242, min_sim=0.99)
            self.assertTrue(rd["found"])
            self.assertLess(float((rd["value"] - v).abs().max().item()), 1e-4)

            # Portal save_checkpoint() persists both moram.pbkc and taught aliases
            cdir = Path(td) / "live_ck"
            portal1 = InteractiveWorld3D(seed=2026, device="cpu", checkpoint_dir=cdir, closed_loop_3d=True)
            res = portal1.human_say("berry := red food", target="both")
            self.assertTrue(res["ok"])
            sres = portal1.save_checkpoint()
            self.assertTrue(sres["ok"])
            self.assertTrue((cdir / "moram.pbkc").exists())
            self.assertTrue((cdir / "aliases_3d.json").exists())

            portal2 = InteractiveWorld3D(seed=2026, device="cpu", checkpoint_dir=cdir, closed_loop_3d=True)
            self.assertGreaterEqual(portal2.moram.fact_count, 1)
            self.assertIn("berry", portal2.state_dict()["aliases_3d"])
            self.assertIn("berry", portal2.codec_3d.word_vecs)

    def test_p3b_03_hard_negative_empty_rooms_and_dual_fur_partner(self) -> None:
        world = WarpWorld3D(batch_size=64, height=32, width=32, device="cpu", use_warp=False, seed=2026)
        rng = np.random.default_rng(12345)
        batch = generate_warp3d_vision_batch(world, rng=rng)
        active = [CLASS_FOOD, CLASS_DRINK, CLASS_DOOR, CLASS_SWITCH, CLASS_PARTNER]
        t_sum = batch["target_present"][:, active].sum(dim=1)
        empty_count = int((t_sum == 0).sum().item())
        self.assertGreaterEqual(empty_count, 4, f"Expected hard-negative empty scenes, got {empty_count}/64")

        # Verify partner slot exhibits both Momo & Pip face tones (variance across batch)
        pres = world.prim_data[:, 4, 11] > 0.5
        if int(pres.sum().item()) >= 4:
            blue_ch = world.prim_data[pres, 4, 9]
            self.assertGreater(float(blue_ch.max().item() - blue_ch.min().item()), 0.05)

    def test_p3b_04_embodied_schema_hint_live_bias(self) -> None:
        agent = EmbodiedMarmoset3D("Momo", seed=101, device="cpu")
        eye = torch.zeros((1, 32, 32, 3), dtype=torch.float32)
        t1 = agent.perceive_and_act(eye, eye, (0.0, 0.0, 0.0), dt=0.08, schema_hint="APPROACH_FOOD")
        t2 = agent.perceive_and_act(eye, eye, (0.0, 0.0, 0.0), dt=0.08, bumped=True, schema_hint="APPROACH_FOOD")
        self.assertIn("action", t1)
        self.assertTrue(bool(t2["bumped"]))
        self.assertNotEqual(t2["action"], "APPROACH_FOOD")

    def test_p3b_05_8task_continual_bwt_and_pri(self) -> None:
        res = run_8task_continual_benchmark(seed=202601, n_tasks=8)
        self.assertEqual(res["evolve_clones"], 0)
        self.assertGreaterEqual(res["bwt"], -0.03, f"BWT gate failed: {res}")
        self.assertGreaterEqual(res["pri"], 0.92, f"Dohare PRI gate failed: {res}")
        self.assertGreaterEqual(res["mean_acc"], 0.95, f"Mean acc gate failed: {res}")

    def test_p3b_06_stranger_partner_zero_shot_transfer(self) -> None:
        res = run_stranger_partner_transfer(seed=202601, n_eval=40)
        self.assertFalse(res["shared_weights"])
        self.assertLess(res["transfer_drop_pp"], 5.0, f"Stranger drop gate failed: {res}")
        self.assertGreaterEqual(res["stranger_acc"], 0.95, f"Stranger acc too low: {res}")


if __name__ == "__main__":
    unittest.main()
