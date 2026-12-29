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
"""Phase 6 unit tests for Holofield v4.0 QCPF Bilateral Biphasic Spinor-Soliton engine."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.bench_phase6_quantum_possibility import run_benchmark
from holofield.brain3d import EmbodiedMarmoset3D
from holofield.connectome import MarmosetBrain
from holofield.cuda_kernels import (
    compile_and_audit_sm86_kernels,
    su2_adaptive_fused_loops,
    su2_diwd_quadrature_loops,
)
from holofield.grounded_language import LexicalAnchorMemory
from holofield.holosphere import CompetingHazardHalter, Holosphere, HolosphereConfig, Resonator2QCFA
from holofield.marmoset_world import DualMarmosetWorld
from holofield.moram import ProductKeyMoRAM
from holofield.neuromodulation import NeocorticalBTSPTrace
from holofield.object_files import ObjectFileBank
from holofield.recursive_language import SequentialResonatorSpeaker
from holofield.spinor_math import cayley_fiber_rotor, quat_mul
from holofield.verify import SheafEpistemicArbitrator
from holofield.vision import BinocularS2VisualCortex, collapse_spatial_peaks
from holofield.vision3d import SchrodingerBridgeSweeper
from holofield.wave_bus import (
    ExecutiveEventBoundaryDetector,
    RNSPhaseClock,
    kalmar_accumulate_harmonics,
    mobius_strip_harmonics,
    toroidal_rns_wave_key,
)


class TestHolofieldPhase6Possibility(unittest.TestCase):
    def test_q0_b2_fiber_and_diwd_cuda_parity(self) -> None:
        audit = compile_and_audit_sm86_kernels("sm_86")
        self.assertTrue(audit["compiled"])
        self.assertTrue(audit["zero_spill"])
        self.assertTrue(audit["zero_stack"])
        self.assertTrue(audit["diwd_zero_sfu"])
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        dev = torch.device("cuda")
        torch.manual_seed(7)
        B, N, F = 4, 16, 4
        s = torch.randn(B, N, 4, device=dev)
        s = s / s.norm(dim=-1, keepdim=True)
        a = torch.randn(B, N, 4, device=dev)
        a = a / a.norm(dim=-1, keepdim=True)
        src = torch.randint(0, N, (N, F), device=dev, dtype=torch.int64)
        js = 0.2 * torch.randn(N, F, device=dev)
        act = torch.ones(N, device=dev)
        om = torch.linspace(-1.0, 1.0, N, device=dev)

        o_cu, _ = su2_adaptive_fused_loops(
            s, a, src, js, act, om, max_steps=8, dt=0.08, gamma=0.25, lambda_anc=0.65,
            use_baoab=True, use_glial=True, include_fiber=True, force_ref=False,
        )
        o_rf, _ = su2_adaptive_fused_loops(
            s, a, src, js, act, om, max_steps=8, dt=0.08, gamma=0.25, lambda_anc=0.65,
            use_baoab=True, use_glial=True, include_fiber=True, force_ref=True,
        )
        self.assertLessEqual(float((o_cu - o_rf).abs().max().item()), 1e-5)

        psi0 = s * 0.65
        d_cu = su2_diwd_quadrature_loops(
            psi0, a, src, js, act, om, steps=8, dt=0.08, gamma=0.25, lambda_anc=0.65,
            d_base=5.0 / 64.0, omega_bar=float(om.mean().item()), prime_arch_gain=0.06,
            include_fiber=True, force_ref=False,
        )
        d_rf = su2_diwd_quadrature_loops(
            psi0, a, src, js, act, om, steps=8, dt=0.08, gamma=0.25, lambda_anc=0.65,
            d_base=5.0 / 64.0, omega_bar=float(om.mean().item()), prime_arch_gain=0.06,
            include_fiber=True, force_ref=True,
        )
        self.assertLessEqual(float((d_cu - d_rf).abs().max().item()), 1e-5)

    def test_q1_2qcfa_halter_and_demodulated_jfb(self) -> None:
        res = Resonator2QCFA()
        self.assertLessEqual(res.state_bytes, 32)
        for n in (8, 13, 21, 34, 55, 89, 144):
            self.assertEqual(res.evaluate_sequence(n)["accept"], 1.0)
        for n in (10, 15, 25, 40, 65, 104, 168):
            self.assertEqual(res.evaluate_sequence(n)["accept"], 0.0)

        h = Holosphere(
            HolosphereConfig(
                name="q1", manifold="su2", n_content=8, n_status=4, n_dormant=4,
                subunit_diwd=True, use_demodulated_fiber=True, d_fork=5.0 / 64.0,
            ),
            seed=5,
        )
        anc = h.sample_initial_state()
        loss, grad = h.jfb_step(anc, torch.tensor([0.5, 0.0, 0.0, 0.0]), k_equilibrium=8, include_fiber=True)
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(grad).all())
        col = CompetingHazardHalter().evaluate(h.state, active_mask=h.active_mask)
        self.assertAlmostEqual(col["q_acc"] + col["q_rej"] + col["p_abstain"], 1.0, places=6)

    def test_q2_q3_bilateral_cat0_mobius_gauge_and_sleep(self) -> None:
        b = MarmosetBrain(name="Q23", layer=3, seed=101, bilateral_v4=True)
        self.assertEqual(len(b.ganglia), 14)
        self.assertEqual(len(b.ganglia_r), 8)
        self.assertLessEqual(b.active_core_bytes, 4_456_448)
        for _ in range(8):
            b.step_brain(saliences={s.name: 0.55 for s in b.specs})
        self.assertGreater(float(b.wave_bus.field_fast.std(dim=0).mean().item()), 1e-3)

        # CAT(0) Reshetnyak 4-cycle & 2*pi SU(2) plaquette holonomy
        sheaf = SheafEpistemicArbitrator()
        self.assertGreater(sheaf.cat0_quad_defect(1.0, 1.0, 1.0, 1.0, 4.0, 4.0), 0.0)
        qid = torch.tensor([1.0, 0.0, 0.0, 0.0])
        qneg = torch.tensor([-1.0, 0.0, 0.0, 0.0])
        self.assertAlmostEqual(sheaf.su2_plaquette_holonomy_defect(qid, qid, qid, qneg), 2.0, places=6)

        # Mobius & Kalmar exact finite resolvents
        e1 = torch.zeros(12, dtype=torch.float64)
        e1[0] = 1.0
        self.assertEqual(mobius_strip_harmonics(e1).round().tolist(), [1, -1, -1, 0, -1, 1, -1, 0, 0, 1, -1, 0])
        self.assertEqual(kalmar_accumulate_harmonics(e1).round().tolist(), [1, 1, 1, 2, 1, 3, 1, 4, 2, 3, 1, 8])

        # C^2 gauge-invariant SU(2) boundary detector
        q = torch.randn(16, 4, dtype=torch.float64)
        q = q / q.norm(dim=-1, keepdim=True)
        rf = cayley_fiber_rotor(torch.linspace(0.2, 2.0, 16, dtype=torch.float64))
        self.assertAlmostEqual(ExecutiveEventBoundaryDetector.state_similarity(-q, q, manifold="su2"), 1.0, places=10)
        self.assertAlmostEqual(ExecutiveEventBoundaryDetector.state_similarity(quat_mul(q, rf), q, manifold="su2"), 1.0, places=10)

        # Sleep glial ephaptic impedance ordering Wake > NREM > REM & SO post-peak > 4x trough
        g_w = b.sleep.astro.ephaptic_gain("WAKE", ne_level=0.7)
        g_n = b.sleep.astro.ephaptic_gain("NREM", ne_level=0.2)
        g_r = b.sleep.astro.ephaptic_gain("REM", ne_level=0.0)
        self.assertGreater(g_w, g_n)
        self.assertGreater(g_n, g_r)
        self.assertGreater(
            b.sleep.astro.nrem_so_phase_gate(0.65 * 3.14159265) / b.sleep.astro.nrem_so_phase_gate(1.5 * 3.14159265),
            4.0,
        )

    def test_q4_q5_rrns_toroidal_speaker_and_brain_first_live(self) -> None:
        clk = RNSPhaseClock()
        r8 = list(clk.rrns_encode(255254))
        r6 = [None if i in (0, 7) else r for i, r in enumerate(r8)]
        rec, bad = clk.rrns_decode(r6)
        self.assertEqual((rec, bad), (255254, -1))
        r_err = list(r8)
        r_err[3] = (r_err[3] + 2) % clk.moduli[3]
        rec2, bad2 = clk.rrns_decode(r_err)
        self.assertEqual((rec2, bad2), (255254, 3))

        # Toroidal soft MoRAM lookup
        k0 = toroidal_rns_wave_key("tile", coords=(1.0, 2.0), d_k=32)
        k1 = toroidal_rns_wave_key("tile", coords=(1.1, 2.1), d_k=32)
        moram = ProductKeyMoRAM(n_half=16, slot_dim=32)
        moram.write(k0, torch.ones(32))
        self.assertTrue(moram.read_soft_wave(k1)["found"])

        # Multi-instance ObjectFileBank (2048 B exact)
        ofb = ObjectFileBank(max_slots=16)
        self.assertEqual(ofb.nbytes, 2048)
        s0, _ = ofb.upsert_associative(0, (-1.0, 0.2, 1.5))
        s1, _ = ofb.upsert_associative(0, (1.0, 0.2, 1.5))
        self.assertNotEqual(s0, s1)

        # Live 2D bilateral_v4 world executes brain-first without error
        w2 = DualMarmosetWorld(seed=123, stage="D5", bilateral_v4=True)
        for _ in range(4):
            fr = w2.step()
        self.assertIn("step", fr)

        # Live 3D EmbodiedMarmoset3D bilateral_v4 executes SchrodingerBridge + step_brain first
        em3 = EmbodiedMarmoset3D("Momo", bilateral_v4=True, device="cpu")
        el = torch.rand(32, 32, 3)
        er = torch.rand(32, 32, 3)
        act = em3.perceive_and_act(el, er)
        self.assertIn("action", act)

        # Zero SHA-256 calls in replaced continuous/algebraic key encoders
        import inspect
        from holofield.developmental_agent import AutonomousMarmosetAgent
        from holofield.llm_bridge import encode_situation_key
        from holofield.portal3d import InteractiveWorld3D
        from holofield.schema_compiler import encode_relational_situation_key

        for fn in (
            AutonomousMarmosetAgent._tile_holon_key,
            AutonomousMarmosetAgent._word_holon_key,
            LexicalAnchorMemory._word_id_vec,
            encode_situation_key,
            encode_relational_situation_key,
        ):
            self.assertNotIn("sha256", inspect.getsource(fn), f"Found sha256 in {fn.__qualname__}")

        # Live 3D InteractiveWorld3D with bilateral_v4=True runs step(step_brain=True) cleanly
        portal = InteractiveWorld3D(seed=77, bilateral_v4=True, device="cpu")
        st_p = portal.step(step_brain=True)
        self.assertIsInstance(st_p, dict)

    def test_q7_gate_q09_chiral_dm_phi4_xaxb_nf4_and_born_pool(self) -> None:
        from holofield.quantization import pack_nf4_group32, quantize_visual_cortex_nf4, unpack_nf4_to_l2_fp16
        from holofield.verify import prng_replacement_audit
        from holofield.vision import VISION_CLASSES
        from holofield.vision3d import BinocularS2VisualCortex3D

        audit = compile_and_audit_sm86_kernels("sm_86")
        self.assertTrue(audit["compiled"])
        self.assertTrue(audit["zero_spill"])
        self.assertTrue(audit["zero_stack"])
        self.assertTrue(audit["diwd_zero_sfu"])

        if torch.cuda.is_available():
            dev = torch.device("cuda")
            torch.manual_seed(2027)
            B, N, F = 4, 16, 4
            psi0 = torch.randn(B, N, 4, device=dev)
            psi0 = psi0 / psi0.norm(dim=-1, keepdim=True) * 0.65
            anc = torch.randn(B, N, 4, device=dev)
            anc = anc / anc.norm(dim=-1, keepdim=True)
            src = torch.randint(0, N, (N, F), device=dev, dtype=torch.int64)
            js = 0.2 * torch.randn(N, F, device=dev)
            act = torch.ones(N, device=dev)
            om = torch.linspace(-1.0, 1.0, N, device=dev)
            d_cu = su2_diwd_quadrature_loops(
                psi0, anc, src, js, act, om, steps=6, dt=0.08, gamma=0.25, lambda_anc=0.65,
                d_base=5.0 / 64.0, omega_bar=float(om.mean().item()), prime_arch_gain=0.06,
                dm_gain=0.12, phi4_kappa=0.8, phi4_alpha=0.5,
                include_fiber=True, force_ref=False,
            )
            d_rf = su2_diwd_quadrature_loops(
                psi0, anc, src, js, act, om, steps=6, dt=0.08, gamma=0.25, lambda_anc=0.65,
                d_base=5.0 / 64.0, omega_bar=float(om.mean().item()), prime_arch_gain=0.06,
                dm_gain=0.12, phi4_kappa=0.8, phi4_alpha=0.5,
                include_fiber=True, force_ref=True,
            )
            self.assertLessEqual(float((d_cu - d_rf).abs().max().item()), 1e-5)

        # Default BinocularS2VisualCortex param count stays 5656 exact
        vis2d = BinocularS2VisualCortex(multi_peak_collapse=True)
        self.assertEqual(sum(p.numel() for p in vis2d.parameters()), 5656)

        # Opt-in 3D chiral DM + centered-Born value head (< 256 B)
        vis3d = BinocularS2VisualCortex3D(
            img_size=32, bilateral_v4=True, use_chiral_dm=True, dm_gain=0.08, use_centered_born=True
        )
        self.assertIsNotNone(vis3d.born_value_head)
        self.assertLess(vis3d.born_value_head.nbytes, 256)
        el = torch.rand(2, 32, 32, 3)
        er = torch.rand(2, 32, 32, 3)
        out3 = vis3d(el, er, return_intermediates=False)
        self.assertIn("born_value", out3)
        self.assertEqual(tuple(out3["born_value"].shape), (2,))

        # Opt-in ExactXAXB bilateral warm-start pool on MarmosetBrain
        bx = MarmosetBrain(name="Q7-XAXB", layer=3, seed=101, bilateral_v4=True, use_exact_xaxb_warmstart=True)
        for _ in range(4):
            bx.step_brain(saliences={s.name: 0.55 for s in bx.specs})
        self.assertLessEqual(bx.active_core_bytes, 4_456_448)

        # NF4 -> L2-Hot FP16 & Marchenko-Pastur PRNG-replacement audit
        g = torch.Generator(device="cpu").manual_seed(2026)
        w_gauss = torch.randn((4096,), generator=g, dtype=torch.float32)
        blob = pack_nf4_group32(w_gauss, group_size=32)
        w_rec = unpack_nf4_to_l2_fp16(blob).float()
        err = w_gauss - w_rec
        sqnr = 10.0 * torch.log10((w_gauss * w_gauss).sum() / (err * err).sum()).item()
        self.assertGreaterEqual(sqnr, 19.5)
        self.assertLessEqual(float(blob["nbytes"]) / float(w_gauss.numel() + 4), 0.57)

        el2 = torch.rand(16, 24, 24, 3, generator=g)
        er2 = torch.rand(16, 24, 24, 3, generator=g)
        gt2 = (torch.rand(16, len(VISION_CLASSES), generator=g) > 0.5).float()
        rep = quantize_visual_cortex_nf4(vis2d, el2, er2, gt2)
        self.assertGreaterEqual(rep["sqnr_db"], 19.5)
        self.assertLessEqual(rep["byte_ratio_vs_w8a8"], 0.60)

        q_orth, _ = torch.linalg.qr(torch.randn((64, 64), generator=g, dtype=torch.float64))
        w_u = q_orth * torch.linspace(0.7, 1.3, 64, dtype=torch.float64).unsqueeze(0)
        mp = prng_replacement_audit(q_orth, w_u, seed=2026)
        self.assertLess(mp["sv_max_diff"], 1e-10)
        self.assertLess(mp["alignment_collapse_ratio"], 0.30)

    def test_q8_gate_q10_harmonic_chords_dmn_cavity_throat_pll_and_nucleus(self) -> None:
        from holofield.holon import Holon, SourceTag, TelescopingNucleusMemory
        from holofield.wave_bus import AdaptiveVernierPLL, DefaultModeCavity

        audit = compile_and_audit_sm86_kernels("sm_86")
        self.assertTrue(audit["compiled"])
        self.assertTrue(audit["zero_spill"])
        self.assertTrue(audit["zero_stack"])
        self.assertTrue(audit["diwd_zero_sfu"])

        if torch.cuda.is_available():
            dev = torch.device("cuda")
            torch.manual_seed(2028)
            B, N, F = 4, 16, 4
            psi0 = torch.randn(B, N, 4, device=dev)
            psi0 = psi0 / psi0.norm(dim=-1, keepdim=True) * 0.96 ** 0.5
            anc = torch.randn(B, N, 4, device=dev)
            anc = anc / anc.norm(dim=-1, keepdim=True)
            src = torch.randint(0, N, (N, F), device=dev, dtype=torch.int64)
            js = 0.2 * torch.randn(N, F, device=dev)
            act = torch.ones(N, device=dev)
            om = torch.linspace(-1.0, 1.0, N, device=dev)
            d_cu = su2_diwd_quadrature_loops(
                psi0, anc, src, js, act, om, steps=8, dt=0.12, gamma=0.20, lambda_anc=0.35,
                d_base=5.0 / 64.0, omega_bar=float(om.mean().item()), prime_arch_gain=0.04,
                phi_max=0.96, gamma_ahp=1.5, post_burst=True,
                include_fiber=True, force_ref=False,
            )
            d_rf = su2_diwd_quadrature_loops(
                psi0, anc, src, js, act, om, steps=8, dt=0.12, gamma=0.20, lambda_anc=0.35,
                d_base=5.0 / 64.0, omega_bar=float(om.mean().item()), prime_arch_gain=0.04,
                phi_max=0.96, gamma_ahp=1.5, post_burst=True,
                include_fiber=True, force_ref=True,
            )
            self.assertLessEqual(float((d_cu - d_rf).abs().max().item()), 1e-5)
            phi_max_seen = float((d_cu * d_cu).sum(dim=-1).max().item())
            self.assertLessEqual(phi_max_seen, 0.96 + 1e-5)

        # Live MarmosetBrain with harmonic_cognition_v41=True inside 4.25 MiB L2 ceiling
        bh = MarmosetBrain(name="Q8-Harm", layer=3, seed=101, bilateral_v4=True, harmonic_cognition_v41=True)
        for _ in range(4):
            bh.step_brain(saliences={s.name: 0.55 for s in bh.specs})
        self.assertLessEqual(bh.active_core_bytes, 4_456_448)
        self.assertIsNotNone(bh.cavity_ledger)

        # Quiet-room DefaultModeCavity keeps V1 == 0.0 and quarantines HYPOTHESIS until echo
        hol = Holon("DMN-Unit", d_k=16, d_out=16)
        hol.attach_tap("default", d_in=16)
        cav = DefaultModeCavity(n_sites=16, dtype=torch.float64)
        cav.reset(init_field=torch.full((16,), 0.05, dtype=torch.float64))
        pid = None
        for _ in range(30):
            out = cav.step_cavity(
                torch.zeros(16, dtype=torch.float64),
                torch.ones(16, dtype=torch.float64) * 0.4,
                holon=hol,
                tap_name="default",
            )
            self.assertEqual(out["v1_max"], 0.0)
            if out["proposal_id"] is not None:
                pid = int(out["proposal_id"])
        self.assertIsNotNone(pid)
        p4 = torch.tensor([0.8, 0.6, 0.0, 0.0], dtype=torch.float64)
        self.assertFalse(hol.verify_hypothesis_with_world_echo(pid, p4, torch.zeros(4, dtype=torch.float64))["promoted"])
        self.assertTrue(hol.verify_hypothesis_with_world_echo(pid, p4, p4)["promoted"])

        # EmbodiedMarmoset3D verify_world_echo hook
        em3 = EmbodiedMarmoset3D("MomoQ8", bilateral_v4=True, device="cpu")
        h3 = em3.brain.holons["HippocampalHolon"]
        k_q = torch.eye(h3.d_k, dtype=torch.float64)[0]
        v_q = torch.eye(h3.d_out, dtype=torch.float64)[0]
        w3 = h3.write_episode("dorsal_where", k_q, v_q, source_tag=SourceTag.HYPOTHESIS, gloss="test_hyp")
        self.assertEqual(w3["status"], "QUARANTINED")
        self.assertTrue(em3.verify_world_echo(int(w3["proposal_id"]), p4, p4)["promoted"])

        # Vernier PLL & 16-level TelescopingNucleusMemory unbinding from Holon matrix weights
        clk = RNSPhaseClock()
        pll = AdaptiveVernierPLL()
        for _ in range(48):
            pll.step_pll(1.18)
        self.assertLess(abs(pll.alpha_tempo - 1.18), 1e-3)
        self.assertEqual(pll.evaluate_jitter_combs(clk, list(clk.rrns_encode(42)), sigma_t=8.0)["active_count"], 0)

        hol_n = Holon("Nuc-Unit", d_k=16, d_out=16)
        g = torch.Generator(device="cpu").manual_seed(2028)
        n0 = torch.randn(4, generator=g, dtype=torch.float64)
        n0 = n0 / n0.norm()
        tmem = TelescopingNucleusMemory(hol_n, n0=n0)
        for _ in range(16):
            ck = torch.randn(4, generator=g, dtype=torch.float64)
            tmem.promote_cycle(ck / ck.norm())
        self.assertLess(float((tmem.unbind_to_origin() - n0).norm().item()), 1e-12)

    def test_q6_all_8_falsification_gates_pass(self) -> None:
        res = run_benchmark(n_seeds=10, dequant_audit=True)
        self.assertEqual(len(res["gates"]), 10)
        self.assertTrue(res["all_pass"], f"Failed gates: {[k for k, (ok, _) in res['gates'].items() if not ok]}")


if __name__ == "__main__":
    unittest.main()
