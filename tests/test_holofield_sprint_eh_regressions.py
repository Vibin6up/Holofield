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
"""Sprint E-H regression suite: leaks, S^7 TRN safety, multi-channel Holon, core math, WaveBus & b64_le."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import torch

from holofield.checkpoint import _tensor_from_json, _tensor_to_json, load_world_checkpoint, save_world_checkpoint
from holofield.connectome import MarmosetBrain
from holofield.evidence_ledger import EvidenceLedger
from holofield.grounded_language import LexicalAnchorMemory, SourceReliabilityTracker
from holofield.hemispheres import DualHemisphereController
from holofield.holon import Holon
from holofield.holosphere import GenericLyapunovHalter, Holosphere, HolosphereConfig
from holofield.llm_bridge import encode_situation_key
from holofield.marmoset_world import DualMarmosetWorld
from holofield.neuromodulation import closed_form_efe
from holofield.sleep_controller import HomeostaticSleepController
from holofield.spinor_math import baoab_step_su2, cayley_fiber_rotor, poincare_mobius_step, random_unit_su2
from holofield.wave_bus import HolographicWaveBus, ghrr_bind, ghrr_similarity


class TestSprintEHRegressions(unittest.TestCase):
    def test_e01_evidence_ledger_bounded_tail_and_streaming_verify(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "ledger.jsonl"
            led = EvidenceLedger(path=p, tail_limit=24)
            for i in range(60):
                led.append_observation(step=i, payload={"i": i}, source_tag="SELF_PERCEPT")
            self.assertEqual(len(led), 60)
            self.assertEqual(len(led.records), 24)
            self.assertEqual(led.get_record(3).payload["i"], 3)
            self.assertEqual(led.get_record(59).payload["i"], 59)
            self.assertTrue(led.verify_chain_fast()[0])
            self.assertTrue(led.verify_chain()[0])
            led.close()
            # Re-open verifies entire chain in streaming mode
            led2 = EvidenceLedger(path=p, tail_limit=16)
            self.assertEqual(len(led2), 60)
            self.assertEqual(len(led2.records), 16)
            self.assertTrue(led2.verify_chain()[0])
            led2.close()

    def test_e02_s7_parietal_trn_winner_no_crash(self) -> None:
        br = MarmosetBrain(name="Test-S7", layer=2, seed=42)
        sal = {s.name: 0.1 for s in br.specs}
        sal["parietal_numeric_compute"] = 1.0  # force S^7 (8D) into top-K TRN winners
        res = br.step_brain(saliences=sal)
        self.assertIn("parietal_numeric_compute", res["winners"])

    def test_e03_multichannel_holon_centroid_routing_revise_and_registry(self) -> None:
        h = Holon(name="MultiCh", d_k=16, d_out=16, split_rank_frac=0.25)
        h.attach_tap("t", d_in=16)
        q, _ = torch.linalg.qr(torch.randn((16, 16), generator=torch.Generator().manual_seed(7), dtype=torch.float64))
        for i in range(10):
            h.write_episode("t", q[:, i], 2.0 * q[:, i], source_tag="SELF_PERCEPT", gloss=f"ep_{i}")
        self.assertGreater(len(h.channels), 1)
        # channel_id=None routes cleanly to the owning channel
        for i in range(10):
            rec = h.read("t", q[:, i], channel_id=None)
            self.assertLess(float((rec - 2.0 * q[:, i]).abs().max().item()), 1e-10)
        # revise_belief across channels finds a key on channel > 0
        rev = h.revise_belief("t", q[:, 9], -3.0 * q[:, 9], source_tag="SELF_PERCEPT", channel_id=None)
        self.assertTrue(rev["revised"])
        # certified_registry survives >512 episode_metadata entries + monotonic proposal_id
        q1 = h.write_episode("t", q[:, 11], q[:, 11], source_tag="LLM_PROPOSAL", gloss="hint:need key")
        q2 = h.write_episode("t", q[:, 12], q[:, 12], source_tag="LLM_PROPOSAL", gloss="hint:need door")
        self.assertLess(int(q1["proposal_id"]), int(q2["proposal_id"]))
        c1 = h.certify_quarantined_proposal(proposal_id=int(q1["proposal_id"]), delta_surprise=1.0)
        self.assertTrue(c1["certified"])
        for i in range(540):
            h.episode_metadata.append({"tap": "t", "channel_id": 0, "source_tag": "SELF_PERCEPT", "gloss": f"fill_{i}"})
        h.episode_metadata = h.episode_metadata[-512:]
        hints = h.list_certified_hints()
        self.assertTrue(any(e["hint"] == "need key" for e in hints))

    def test_e04_platos_key_rectangular_stiefel_gpi(self) -> None:
        h = Holon(name="PlatoGPI", d_k=16, d_out=16)
        gen = torch.Generator().manual_seed(19)
        a = torch.randn((48, 32), generator=gen, dtype=torch.float64)
        # Anisotropic scaling stresses rectangular Stiefel GPI
        a[:, :4] *= 5.0
        r_true, _ = torch.linalg.qr(torch.randn((32, 16), generator=gen, dtype=torch.float64))
        b = a @ r_true
        info = h.attach_platos_key_llm_tap("llm", a, b)
        self.assertLess(float(info["orth_err"]), 1e-11)
        self.assertGreater(float(info["alignment_cos"]), 0.999)

    def test_e05_leaky_reliability_synonym_distinctness_and_sit_key(self) -> None:
        trk = SourceReliabilityTracker(alpha=2.0, beta=1.0, max_evidence=60.0)
        for _ in range(500):
            trk.observe_outcome(True)
        self.assertLessEqual(trk.alpha + trk.beta, 60.0 + 1e-6)
        lex = LexicalAnchorMemory(d_k=64, seed=13)
        lex.teach_alias("aqua", ("blue", "drink"))
        lex.teach_alias("water", ("blue", "drink"))
        cos = float(torch.dot(lex.word_keys["aqua"], lex.word_keys["water"]).item())
        self.assertLess(cos, 0.99)
        k1 = encode_situation_key({"layout": "4room", "door_locked": False})
        k2 = encode_situation_key({"layout": "4room", "door_locked": True})
        self.assertLess(float(torch.dot(k1, k2).item()), 0.85)

    def test_e06_sleep_receipt_cap_and_b64_checkpoint_compat(self) -> None:
        h = Holon(name="SleepCap", d_k=16, d_out=16)
        h.attach_tap("t", d_in=16)
        sc = HomeostaticSleepController(h)
        for _ in range(150):
            sc.run_nrem_shy()
        self.assertLessEqual(len(sc.receipts), 128)
        t = torch.randn((3, 5), dtype=torch.float32)
        enc_b64 = _tensor_to_json(t)
        self.assertIn("b64_le", enc_b64)
        self.assertTrue(torch.equal(t, _tensor_from_json(enc_b64)))
        # Legacy "data" list backward compatibility
        enc_legacy = {"dtype": "float32", "shape": [3, 5], "data": t.reshape(-1).tolist()}
        self.assertTrue(torch.equal(t, _tensor_from_json(enc_legacy)))

    def test_f01_equatorial_roles_eliminate_haar_commutator_bias(self) -> None:
        bus = HolographicWaveBus(n_blocks=512, n_ganglia=14, dtype=torch.float64)
        roles = list(bus.make_role_codebook([f"r{i}" for i in range(16)], seed=99, equatorial=True).values())
        fillers = list(bus.make_role_codebook([f"f{i}" for i in range(16)], seed=101, equatorial=False).values())
        # Equatorial pure-quaternion Role x Haar S^3 Filler has exact E[<ab, ba>] = 0
        # (vs +0.25 for two Haar S^3 quaternions, and -1/3 for two pure quaternions).
        vals_eq = [float(ghrr_similarity(ghrr_bind(r, f), ghrr_bind(f, r)).item()) for r, f in zip(roles, fillers)]
        self.assertLess(abs(sum(vals_eq) / len(vals_eq)), 0.05)

    def test_f02_poincare_monotonic_step_and_su2_fiber_after_b2(self) -> None:
        y = torch.zeros((1, 3), dtype=torch.float64)
        v_small = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)
        v_big = torch.tensor([[50.0, 0.0, 0.0]], dtype=torch.float64)
        n_small = float(poincare_mobius_step(y, v_small, dt=0.5).norm().item())
        n_big = float(poincare_mobius_step(y, v_big, dt=0.5).norm().item())
        self.assertGreater(n_big, n_small)

        gen = torch.Generator().manual_seed(3)
        q = random_unit_su2((8,), generator=gen, dtype=torch.float64)
        v = torch.zeros((8, 3), dtype=torch.float64)
        h = q.clone()
        fib = cayley_fiber_rotor(torch.full((8,), 0.4, dtype=torch.float64))
        _, v_next, eq_res = baoab_step_su2(q, v, h, dt=0.05, fiber_rotor=fib)
        # Equilibrium state aligned with h_eff must stay at zero torque/velocity even with fiber_rotor
        self.assertLess(float(eq_res.max().item()), 1e-12)
        self.assertLess(float(v_next.abs().max().item()), 1e-12)

    def test_f03_hemisphere_depth_purity_quartic_efe_and_halter(self) -> None:
        ctrl = DualHemisphereController()
        pfc = Holosphere(HolosphereConfig(n_content=4, n_status=2, n_dormant=2, manifold="h3"))
        soc = Holosphere(HolosphereConfig(n_content=4, n_status=2, n_dormant=2, manifold="su2"))
        # Weak PFC depth vs strong PFC depth scales k_l2c_eff
        with torch.no_grad():
            pfc.state.zero_()
            pfc.state[:, 0] = 0.05
            soc.last_anchor.copy_(torch.tensor([1.0, 0.0, 0.0, 0.0]).expand_as(soc.last_anchor))
        anc_weak = soc.last_anchor.clone()
        ctrl.couple_hemispheres(pfc, soc)
        d_weak = float((soc.last_anchor - anc_weak).norm().item())
        with torch.no_grad():
            pfc.state[:, 0] = 0.80
            soc.last_anchor.copy_(anc_weak)
        ctrl.couple_hemispheres(pfc, soc)
        d_strong = float((soc.last_anchor - anc_weak).norm().item())
        self.assertGreater(d_strong, d_weak)

        # Quartic risk-sensitive EFE penalizes variance strongly (mu^4 + 6*mu^2*s^2 + 3*s^4)
        mu = torch.tensor([1.0, 0.0], dtype=torch.float64)
        pi = torch.tensor([1.0, 1.0], dtype=torch.float64)
        sm = torch.tensor([0.5, 0.0], dtype=torch.float64)
        g_q = closed_form_efe(mu, pi, sm, torch.eye(2), torch.zeros((2, 2)), risk_sensitive_quartic=True)
        expected = 0.5 * (1.0 + 6.0 * 1.0 * 0.5 + 3.0 * 0.25)
        self.assertAlmostEqual(g_q, expected, places=9)

        # Halter supports optional state_diff_sq
        halter = GenericLyapunovHalter(tol=1e-4, min_steps=2, max_steps=16)
        self.assertTrue(halter.should_halt(3, torch.tensor([1.0]), torch.tensor([0.5]), state_diff_sq=1e-5))
        self.assertFalse(halter.should_halt(3, torch.tensor([1.0]), torch.tensor([0.5]), state_diff_sq=1e-2))

    def test_h01_wave_bus_retrieve_readback_updates_anchors(self) -> None:
        br = MarmosetBrain(name="Test-WB", layer=2, seed=77)
        # Drive slow_phase into RETRIEVE half-cycle [pi, 2*pi)
        br.wave_bus.clock.slow_phase = math.pi + 0.2
        br.wave_bus.field_fast.fill_(0.0)
        br.wave_bus.field_fast[:, 0] = 0.5
        br.wave_bus.field_fast[:, 1] = 0.5
        g_soc = br.ganglia["social_other_tracker"]
        anc_before = g_soc.last_anchor.clone()
        br.step_brain()
        self.assertEqual(br.last_phase, "RETRIEVE")
        self.assertGreater(float((g_soc.last_anchor - anc_before).abs().max().item()), 1e-4)

    def test_h02_world_checkpoint_preserves_vision_cfg_and_b64_le(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            w = DualMarmosetWorld(seed=1234, layout="4room", brain_layer=3)
            ckpt = Path(tmp) / "ckpt.json"
            save_world_checkpoint(w, ckpt)
            w2 = DualMarmosetWorld(seed=1234, layout="4room", brain_layer=3)
            load_world_checkpoint(w2, ckpt)
            self.assertEqual(w2.step_num, w.step_num)
            self.assertIsNotNone(w2.brain_a.vision)


if __name__ == "__main__":
    unittest.main()
