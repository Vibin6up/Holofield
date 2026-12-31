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

import math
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

    def test_q9_gate_q11_16d_syndrome_clifford_unconfounding_and_async_callosum(self) -> None:
        import time
        import numpy as np
        from holofield.async_callosum import AsyncCallosumWaveDaemon, CallosumSeqLock, seq_lock_accept
        from holofield.developmental_agent import AutonomousMarmosetAgent
        from holofield.evidence_ledger import EpistemicQuestion, EvidenceLedger
        from holofield.hemispheres import (
            BilateralCallosalBridge,
            bilateral_16d_fold_observe,
            evaluate_bilateral_16d_syndrome,
            sedenion_mul,
            sedenion_partner,
        )
        from holofield.holon import SourceTag
        from holofield.holosphere import Holosphere, HolosphereConfig
        from holofield.locomotion3d import HeadingReversalMicroProbe3D, unconfound_drift_vs_gradient
        from holofield.sanctuary_transport import SanctuaryObservation, ShmRingTransport
        from holofield.wave_bus import CliffordTorusOrthantTracker

        # 1. 16D bilateral fold-back, syndrome & EpistemicQuestion in EvidenceLedger
        inv_s2 = 1.0 / (2.0 ** 0.5)
        a_zd = torch.zeros((16,), dtype=torch.float64)
        x_zd = torch.zeros((16,), dtype=torch.float64)
        a_zd[1], a_zd[14] = inv_s2, inv_s2
        x_zd[5], x_zd[10] = inv_s2, -inv_s2
        self.assertLess(float(sedenion_mul(a_zd, x_zd).norm().item()), 1e-14)
        self.assertGreater(float(sedenion_mul(sedenion_partner(a_zd), x_zd).norm().item()), 1.4)

        yp, yn = bilateral_16d_fold_observe(a_zd.unsqueeze(0), x_zd.unsqueeze(0))
        ledger = EvidenceLedger()
        ev_ok = evaluate_bilateral_16d_syndrome(a_zd.unsqueeze(0), yp, yn, theta_syn=0.20, ledger=ledger)
        self.assertTrue(ev_ok["committed"])
        self.assertIsNone(ev_ok["question"])

        corr = torch.zeros_like(yp)
        corr[:, :8] = a_zd[:8]
        ev_bad = evaluate_bilateral_16d_syndrome(
            a_zd.unsqueeze(0), yp + corr, yn, theta_syn=0.20, what_anchor="pair_0", step=3, ledger=ledger
        )
        self.assertFalse(ev_bad["committed"])
        self.assertIsInstance(ev_bad["question"], EpistemicQuestion)
        self.assertEqual(len(ledger), 1)
        self.assertTrue(ledger.verify_chain()[0])

        # Bridge & MarmosetBrain opt-in wiring inside 4.25 MiB L2 ceiling
        br = BilateralCallosalBridge(n_slots=16, use_16d_syndrome=True, theta_syn=0.20)
        hl = Holosphere(HolosphereConfig(manifold="su2", n_content=12, n_status=4, n_dormant=0, subunit_diwd=True, open_throat_v41=True, track_clifford_orthants=True), seed=1)
        hr = Holosphere(HolosphereConfig(manifold="su2", n_content=12, n_status=4, n_dormant=0, subunit_diwd=True, open_throat_v41=True, track_clifford_orthants=True), seed=2)
        c_res = br.couple_pair(hl, hr, dt=0.1)
        self.assertLess(c_res["sigma_bilat"], 1e-5)

        b42 = MarmosetBrain(name="Q9-v42", layer=3, seed=101, bilateral_v4=True, harmonic_cognition_v41=True, v42_callosum_syndrome=True)
        for _ in range(3):
            b42.step_brain(saliences={s.name: 0.55 for s in b42.specs})
        self.assertLessEqual(b42.active_core_bytes, 4_456_448)

        # 2. Clifford-torus {+1, -1}^4 16-orthant tracking & AHP detuning on Holosphere
        trk = CliffordTorusOrthantTracker(window=128)
        self.assertGreaterEqual(int(trk.step_torus(steps=128, mode="CREATIVE")["visited_orthants"]), 14)
        self.assertLessEqual(int(trk.step_torus(steps=128, mode="LOGIC")["visited_orthants"]), 6)
        trk.trigger_ahp_detune()
        self.assertGreaterEqual(int(trk.step_torus(steps=64)["visited_orthants"]), 14)

        hl.step_clifford_ergodicity(steps=128, mode="LOGIC")
        self.assertLessEqual(hl.clifford_tracker.visited_orthants, 6)
        hl.trigger_ahp_recirculation(active=True, detune_clifford=True)
        self.assertGreaterEqual(int(hl.step_clifford_ergodicity(steps=64)["visited_orthants"]), 14)

        # 3. Active +v / -v unconfounding micro-probe (2D agent + 3D locomotion)
        probe3 = HeadingReversalMicroProbe3D()
        probe3.start(c0=1.0, probe_speed=0.5)
        m_pos, r1 = probe3.step_motor(1.0, dt=0.2)
        self.assertIsNotNone(m_pos)
        self.assertIsNone(r1)
        m_neg, r2 = probe3.step_motor(1.32, dt=0.2)  # d_pos = +1.6
        self.assertIsNotNone(m_neg)
        self.assertIsNone(r2)
        m_end, r3 = probe3.step_motor(1.16, dt=0.2)  # d_neg = -0.8 -> dt_c=0.4, grad_c=2.4
        self.assertIsNone(m_end)
        self.assertIsNotNone(r3)
        self.assertAlmostEqual(r3["dt_c"], 0.4, places=5)
        self.assertAlmostEqual(r3["grad_c"], 2.4, places=5)
        u_sc = unconfound_drift_vs_gradient(1.6, -0.8, 0.5)
        self.assertAlmostEqual(float(u_sc["dt_c"]), 0.4, places=6)

        from holofield.grounded_language import GroundedGHRRCodec, LexicalAnchorMemory

        ag = AutonomousMarmosetAgent(b42, GroundedGHRRCodec(seed=9), LexicalAnchorMemory(), seed=9)
        hol_h = b42.holons["HippocampalHolon"]
        wp = hol_h.write_episode(
            "dorsal_where",
            torch.eye(hol_h.d_k, dtype=torch.float64)[1],
            torch.eye(hol_h.d_out, dtype=torch.float64)[1],
            source_tag=SourceTag.HYPOTHESIS,
            gloss="q9_probe",
        )
        q_dg = EpistemicQuestion(why_syndrome=0.5, what_anchor="q9_probe", where_slot=0, ambiguity_kind="DRIFT_VS_GRADIENT")
        p4 = torch.tensor([0.8, 0.6, 0.0, 0.0], dtype=torch.float64)
        self.assertFalse(ag.verify_world_echo(int(wp["proposal_id"]), p4, p4, epistemic_question=q_dg)["promoted"])
        self.assertTrue(ag.verify_world_echo(int(wp["proposal_id"]), p4, p4, epistemic_question=q_dg, d_pos=1.6, d_neg=-0.8, v_speed=0.5)["promoted"])

        # 4. Async GPU wave daemon + CallosumSeqLock + ShmRingTransport attachment
        self.assertFalse(seq_lock_accept(1, 1))
        self.assertFalse(seq_lock_accept(2, 3))
        self.assertFalse(seq_lock_accept(2, 4))
        self.assertTrue(seq_lock_accept(2, 2))
        sl = CallosumSeqLock(pin_memory=False)
        self.assertEqual(sl.nbytes, 48)

        with AsyncCallosumWaveDaemon(micro_steps_per_publish=8, seed=2029) as daemon:
            first = None
            while first is None:
                first = daemon.read_watch()
            time.sleep(0.025)
            accepted = 0
            torn = 0
            for _ in range(10500):
                sn = daemon.read_watch()
                if sn is not None:
                    accepted += 1
                    if not sn.is_valid():
                        torn += 1
            last = None
            while last is None:
                last = daemon.read_watch()
            self.assertEqual(torn, 0)
            self.assertEqual(daemon.seqlock.torn_checksum_failures, 0)
            self.assertGreater(accepted, 0)
            self.assertGreater(last.wave_ticks, first.wave_ticks)

            # Corrupt one publish cycle and confirm live syndrome > 0.5 catches it
            daemon.inject_unshared_corruption(1.0)
            daemon.step_publish_once()
            seen_dirty = False
            for _ in range(32):
                sn_d = daemon.read_watch()
                if sn_d is not None and sn_d.sigma_bilat > 0.5:
                    seen_dirty = True
                    break
                daemon.inject_unshared_corruption(1.0)
                daemon.step_publish_once()
            self.assertTrue(seen_dirty)

            # ShmRingTransport attaches watch dict cleanly
            eyes = np.zeros((1, 2, 16, 16, 3), dtype=np.uint8)
            obs = SanctuaryObservation(tick_id=9, eyes_rgb=eyes)
            with ShmRingTransport(max_payload_bytes=64 * 1024, create=True) as shm_w:
                with ShmRingTransport(name=shm_w.name, create=False) as shm_r:
                    shm_w.attach_callosum_daemon(daemon)
                    shm_w.write(obs)
                    got = shm_r.read_latest()
                    self.assertIsNotNone(got)
                    assert got is not None
                    self.assertIn("orthant_coverage", got.callosum_watch)

        # 5. Zero-SFU FMA unit polisher drift check (unit carriers only; never sub-unit DIWD!)
        from holofield.async_callosum import fma_unit_polish_quat
        from holofield.spinor_math import cayley_su2

        w_d = torch.tensor([0.09, -0.05, 0.12], dtype=torch.float32)
        r_b = cayley_su2(w_d) * 1.00005
        q_u = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32)
        q_k = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32)
        for _ in range(4096):
            q_u = quat_mul(r_b, q_u)
            q_k = fma_unit_polish_quat(quat_mul(r_b, q_k))
        self.assertGreater(abs(float(q_u.norm().item()) - 1.0), 0.20)
        self.assertLess(abs(float(q_k.norm().item()) - 1.0), 1e-4)

        clk_p = RNSPhaseClock()
        for _ in range(10000):
            clk_p.tick()
        self.assertLess(clk_p.max_norm_err, 1e-12)

        # Sub-unit DIWD envelope stays strictly sub-unit (Phi = 0.25, NOT unit-polished)
        psi_sub = torch.zeros((1, 8, 4), dtype=torch.float32)
        psi_sub[..., 0] = 0.5  # Phi = 0.25
        anc_sub = psi_sub * 2.0
        src_s = torch.stack([(torch.arange(8) + k) % 8 for k in range(1, 5)], dim=-1).long()
        out_sub = su2_diwd_quadrature_loops(
            psi_sub, anc_sub, src_s, torch.zeros((8, 4)), torch.ones((8,)), torch.zeros((8,)),
            steps=4, dt=0.05, gamma=0.0, lambda_anc=0.0, d_base=0.0, include_fiber=False, force_ref=True,
        )
        self.assertLess(float((out_sub * out_sub).sum(dim=-1).max().item()), 0.50)

    def test_q10_gate_q12_vortex_swizzle_spivak_and_dual_prime_graph(self) -> None:
        from benchmarks.bench_phase6_quantum_possibility import _eval_q12_vortex_swizzle_spivak_and_dual_prime_graph
        from holofield.developmental_agent import AutonomousMarmosetAgent
        from holofield.evidence_ledger import EpistemicQuestion
        from holofield.grounded_language import GroundedGHRRCodec, LexicalAnchorMemory
        from holofield.holon import SourceTag
        from holofield.marmoset_world import DualMarmosetWorld

        r12 = _eval_q12_vortex_swizzle_spivak_and_dual_prime_graph(seed=2026)
        self.assertEqual(r12["swz_ok"], 1.0)
        self.assertLess(r12["cayley_parity"], 1e-6)
        self.assertLess(r12["diwd_parity"], 1e-6)
        self.assertEqual(r12["widen_ok"], 1.0)
        self.assertEqual(r12["stencil_ok"], 1.0)
        self.assertEqual(r12["clean_alert"], 0.0)
        self.assertEqual(r12["biased_alert"], 1.0)
        self.assertEqual(r12["block_ok"], 1.0)

        # Default v4.3 brains & 3D retina enable Q7-Q10 automatically within 4.25 MiB L2 ceiling
        b_def = MarmosetBrain(name="Q10-Def", layer=3, seed=7)
        self.assertTrue(b_def.bilateral_v4)
        self.assertTrue(b_def.use_exact_xaxb_warmstart)
        self.assertTrue(b_def.harmonic_cognition_v41)
        self.assertTrue(b_def.v42_callosum_syndrome)
        self.assertIsNotNone(b_def.dmn_cavity)
        self.assertIsNotNone(b_def.wave_bus.clock.vernier_pll)
        self.assertLessEqual(b_def.active_core_bytes, 4_456_448)
        em_def = EmbodiedMarmoset3D("MomoDef", device="cpu")
        self.assertTrue(em_def.vision3d.use_chiral_dm)
        self.assertTrue(em_def.vision3d.use_centered_born)
        self.assertIsNotNone(em_def.vision3d.born_value_head)
        self.assertTrue(em_def.brain.use_exact_xaxb_warmstart)
        self.assertTrue(em_def.brain.harmonic_cognition_v41)
        self.assertTrue(em_def.brain.v42_callosum_syndrome)

        # Agent verify_world_echo blocks VERIFIED promotion on PRIME_SCALE_BIAS
        brain_p = MarmosetBrain(name="Q12-Agent", layer=2, seed=42, bilateral_v4=True)
        ag_p = AutonomousMarmosetAgent(brain_p, GroundedGHRRCodec(seed=42), LexicalAnchorMemory(), seed=42)
        hol_p = brain_p.holons["HippocampalHolon"]
        w_p = hol_p.write_episode(
            "dorsal_where",
            torch.eye(hol_p.d_k, dtype=torch.float64)[0],
            torch.eye(hol_p.d_out, dtype=torch.float64)[0],
            source_tag=SourceTag.HYPOTHESIS,
            gloss="prime_bias_hyp",
        )
        p4 = torch.tensor([0.8, 0.6, 0.0, 0.0], dtype=torch.float64)
        q_pb = EpistemicQuestion(why_syndrome=0.45, what_anchor="dual_prime_graph", where_slot=3, ambiguity_kind="PRIME_SCALE_BIAS")
        res_blk = ag_p.verify_world_echo(int(w_p["proposal_id"]), p4, p4, epistemic_question=q_pb)
        self.assertFalse(res_blk["promoted"])
        self.assertEqual(res_blk["reason"], "PRIME_GRAPH_CONTRADICTION")

        # Observatory / DualMarmosetWorld telemetry surfaces prime_graph_gap
        tel = brain_p.snapshot_telemetry(include_eyes=False)
        self.assertIn("prime_graph_gap", tel)
        self.assertIn("prime_bias_alert", tel)
        w2 = DualMarmosetWorld(seed=17)
        fr = w2.step()
        self.assertIn("prime_graph_gap", fr["learning"])  # type: ignore[operator]
        self.assertIn("prime_bias_alert", fr["learning"])  # type: ignore[operator]
        self.assertIn("prime_graph_gap", fr["brain_a"])  # type: ignore[operator]

    def test_q13_gate_q15_octonionic_agency_fano_nnt_debt_okham_and_aspa(self) -> None:
        from holofield.connectome import (
            MarmosetBrain,
            SharedOperatorCommunicatingGrid,
            affine_shift_stretch_commutator,
            cayley_midpoint_portrait_step,
            classify_trace_det_portrait,
        )
        from holofield.evidence_ledger import EvidenceLedger, compute_astra_epistemic_debt
        from holofield.hemispheres import (
            BilateralCallosalBridge,
            DualHemisphereController,
            fano_killing_trace_check,
            fano_reconstruct_7frame,
        )
        from holofield.neuromodulation import transverse_steering_cmi_bits
        from holofield.observatory import compute_aspa_stability_flux
        from holofield.recursive_language import J3OctQutritState
        from holofield.spinor_math import octonion_three_body_associator_cut
        from holofield.wave_bus import HolographicWaveBus, okham_d2_angular_momentum_lock

        ctrl = DualHemisphereController(alpha_logic=0.7)
        st = ctrl.steer_transverse_born(0.5)
        self.assertAlmostEqual(float(st["marginal"].item()), 0.5, places=12)
        self.assertAlmostEqual(float(st["slack"].item()), 0.5, places=12)
        self.assertGreater(transverse_steering_cmi_bits(float(st["p_y1"].item()), float(st["p_y0"].item())), 0.05)
        st_pole = ctrl.steer_transverse_born(1.0)
        self.assertEqual(float(st_pole["delta"].item()), 0.0)

        eye8 = torch.eye(8, dtype=torch.float64)
        self.assertEqual(float(octonion_three_body_associator_cut(eye8[1], eye8[2], eye8[3])["associator_norm"].item()), 0.0)
        c3 = octonion_three_body_associator_cut(eye8[1], eye8[2], eye8[4], ignition_threshold=1.0)
        self.assertAlmostEqual(float(c3["associator_norm"].item()), 2.0, places=12)
        self.assertTrue(bool(c3["gnw_ignited"].item()))

        x12 = eye8[1].clone()
        qs = J3OctQutritState(diag=torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64), x12=x12, x23=eye8[2], x13=eye8[4])
        self.assertGreater(qs.negate_rank2(2).coherence_norm_sq(), 0.5)
        self.assertEqual(qs.project_rank1(0).coherence_norm_sq(), 0.0)

        frame = fano_reconstruct_7frame(eye8[1], eye8[2], eye8[4])
        self.assertEqual(tuple(frame.shape), (7, 8))
        self.assertTrue(bool(fano_killing_trace_check(eye8[1] + eye8[3], eye8[2] + eye8[3], frame_7x8=frame)["healthy"]))
        self.assertTrue(bool(BilateralCallosalBridge().verify_fano_frame_lock()["healthy"]))

        led = EvidenceLedger()
        self.assertEqual(led.evaluate_epistemic_debt([1.0, 0.0, 0.0]), 0.0)
        self.assertAlmostEqual(led.evaluate_epistemic_debt([0.5, 0.5, 0.0]), 0.96, places=12)
        self.assertEqual(compute_astra_epistemic_debt([0.5, 0.5, 0.0], tie2=False), 0.75)

        wb = HolographicWaveBus()
        ot = wb.okham_scale_telemetry(0.5)
        self.assertLess(ot["identity_err_ref"], 1e-13)
        self.assertTrue(okham_d2_angular_momentum_lock(0.5)["balanced"])

        grid = SharedOperatorCommunicatingGrid(n_cells=64, d_cell=16, seed=11)
        self.assertGreater(grid.parameter_counts(64, 256, 256)["compression_ratio"], 20.0)
        self.assertEqual(classify_trace_det_portrait(0.0, 1.0), "CENTER")
        _, mc = cayley_midpoint_portrait_step(torch.tensor([1.0, 0.0], dtype=torch.float64), 0.0, 4.0, steps=60)
        self.assertLess(mc["energy_drift"], 1e-12)
        self.assertLess(float((affine_shift_stretch_commutator(torch.ones(4, dtype=torch.float64), 1.5, 0.4) - 0.2).abs().max().item()), 1e-12)

        brain = MarmosetBrain(name="Q13Tel", layer=3, seed=20261230, bilateral_v4=True)
        self.assertLessEqual(brain.active_core_bytes, 4_456_448)
        tel = brain.snapshot_telemetry(include_eyes=False)
        self.assertIn("aspa_ratio", tel)
        self.assertIn("portrait_regime", tel)
        aspa = compute_aspa_stability_flux(torch.ones((4, 4)), torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0]))
        self.assertGreater(aspa["aspa_ratio"], 0.5)

    def test_q14_gate_q16_ising_sheets_j_space_witness_shells_comoving_now_and_zpd(self) -> None:
        from holofield.connectome import (
            AdditiveLogCouplingRollout,
            MarmosetBrain,
            ZPDDAGCurriculumScheduler,
            anisotropic_ising_sheet_shunt,
            causal_111_sheet_propagate,
            minimax_d7_dimension_cut,
            unsold_closed_shell_torque_audit,
            verify_cuboctahedral_d3_isotropy,
        )
        from holofield.evidence_ledger import (
            EvidenceLedger,
            WitnessLeverPoint,
            steiner_witness_lever_residual,
        )
        from holofield.hemispheres import BilateralCallosalBridge
        from holofield.neuromodulation import NeuromodulatorQuadrant
        from holofield.wave_bus import HolographicWaveBus, chartres_unicursal_orbit

        led = EvidenceLedger()
        gen = torch.Generator(device="cpu").manual_seed(2026123016)
        w_u = torch.randn((32, 16), generator=gen, dtype=torch.float64)
        x_v = torch.randn((16,), generator=gen, dtype=torch.float64)
        triad = led.decompose_j_space_triad(x_v, w_unembed=w_u, k_cone=16)
        self.assertLess(float(triad["recon_err"].item()), 1e-12)
        self.assertTrue(bool((triad["cone_alpha"] >= 0.0).all().item()))

        q_v = torch.tensor([0.5, -0.5, 0.5, 0.5], dtype=torch.float64)
        xi_v = torch.tensor([0.5, 0.5, 0.0, 0.0], dtype=torch.float64)
        wl_l = led.audit_witness_norm_lock(q_v, xi_v)
        wl_n = NeuromodulatorQuadrant().witness_orthogonal_probe(q_v, xi_v)
        self.assertLess(float(wl_l["norm_lock_err"].item()), 1e-14)
        self.assertLess(float(wl_n["norm_lock_err"].item()), 1e-14)
        self.assertEqual(NeuromodulatorQuadrant().nbytes, 32)

        la = WitnessLeverPoint.from_mass_pos(1.5, [1.0, 2.0, 3.0])
        lb = WitnessLeverPoint.from_mass_pos(2.5, [-1.0, 0.5, 2.0])
        self.assertEqual(la.merge(lb), lb.merge(la))
        self.assertLess(steiner_witness_lever_residual(1.5, [1.0, 2.0, 3.0], 2.5, [-1.0, 0.5, 2.0])["identity_err"], 1e-12)

        wb = HolographicWaveBus()
        self.assertEqual(wb.fast_bus_bytes, 512 * 4 * 4)
        wb.step_comoving_now(drive_now=torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64))
        self.assertGreater(wb.now_buffer.energy(), 0.0)
        self.assertEqual(len(set(chartres_unicursal_orbit(0, 12))), 12)

        bridge = BilateralCallosalBridge()
        ly = bridge.probe_lee_yang_callosal_split(
            torch.tensor([1.4, 0.6, 1.4, 0.6], dtype=torch.float64),
            torch.tensor([1.0, 1.0, 1.0, 1.0], dtype=torch.float64),
        )
        self.assertTrue(bool(ly["bernstein_blind_oscillation"]))

        sh = anisotropic_ising_sheet_shunt(torch.ones(4, dtype=torch.float64), torch.ones(4, dtype=torch.float64), k_z=0.0)
        self.assertTrue(bool(sh["is_laminar_2d"]))
        self.assertEqual(causal_111_sheet_propagate(torch.ones((3, 3, 3), dtype=torch.float64))["num_sheets"], 7)
        self.assertTrue(bool(unsold_closed_shell_torque_audit(torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64))["closed_immune"]))
        self.assertTrue(bool(verify_cuboctahedral_d3_isotropy()["isotropic"]))
        self.assertTrue(bool(AdditiveLogCouplingRollout(1.0).compare_rollouts([0.5], [0.1])["rank_preserved"]))
        self.assertTrue(bool(minimax_d7_dimension_cut(7)["saturated"]))
        sched = ZPDDAGCurriculumScheduler({"a": set(), "b": {"a"}}, license_id="Apache-2.0")
        self.assertEqual(sched.run_to_completion(), ["a", "b"])

        brain = MarmosetBrain(name="Q14Tel", layer=3, seed=20261230, bilateral_v4=True)
        self.assertLessEqual(brain.active_core_bytes, 4_456_448)
        brain.step_brain(saliences={s.name: 0.01 for s in brain.specs})
        tel = brain.snapshot_telemetry(include_eyes=False)
        self.assertIn("dmn_unicursal_shell", tel)
        self.assertIn("now_buffer_energy", tel)
        self.assertGreaterEqual(int(tel["dmn_unicursal_shell"]), 0)

    def test_q15_gate_q17_bf16_polar_express_moose_lifts_log_prime_triality_and_prior_surprise(self) -> None:
        from holofield.connectome import MarmosetBrain
        from holofield.evidence_ledger import EvidenceLedger
        from holofield.hemispheres import BilateralCallosalBridge
        from holofield.spinor_math import (
            cayley_su2,
            galois_2i_conjugate_cancel,
            monomial_2o_step,
            oct8_triality_pairing_check,
            sym3_lift_vec,
        )
        from holofield.spinor_muon import SpinorMuon, mp2s_half_power_step, philox_stochastic_round_bf16
        from holofield.wave_bus import HolographicWaveBus, raychaudhuri_vorticity_diagnostic

        # 1. SpinorMuon polar-express & BF16 stochastic rounding option
        w_p = torch.nn.Parameter(torch.eye(4, dtype=torch.bfloat16).unsqueeze(0).repeat(1, 2, 1, 1))
        opt = SpinorMuon([w_p], lr=0.01, use_polar_express=True, stochastic_round_bf16=True)
        w_p.grad = torch.randn_like(w_p)
        opt.step()
        self.assertTrue(bool(torch.isfinite(w_p.float()).all().item()))

        w_mp = mp2s_half_power_step(
            torch.randn((8, 16), dtype=torch.bfloat16),
            torch.randn((8, 16), dtype=torch.float32),
            use_bf16_polar_express=True,
            mp_soft_floor=0.1,
            stochastic_round_bf16=True,
        )
        self.assertEqual(w_mp.dtype, torch.bfloat16)
        self.assertEqual(philox_stochastic_round_bf16(torch.zeros((4,))).dtype, torch.bfloat16)

        # 2. Lifts, 2O/2I, triality
        q = cayley_su2(torch.tensor([0.2, -0.3, 0.1], dtype=torch.float64))
        self.assertLess(float((sym3_lift_vec(-q) + sym3_lift_vec(q)).abs().max().item()), 1e-13)
        self.assertLess(float((monomial_2o_step(q, steps=4) - q).abs().max().item()), 1e-13)
        self.assertLess(galois_2i_conjugate_cancel(2.0, 1.0)["prod_drift_err"], 1e-14)
        e8 = torch.eye(8, dtype=torch.float64)
        self.assertTrue(bool(oct8_triality_pairing_check(e8[1], e8[2], e8[4])["triality_exact"]))

        # 3. Live MarmosetBrain figure-8 moose (8 B/link), WaveBus log-prime/Raychaudhuri & L2 budget
        bridge = BilateralCallosalBridge()
        self.assertEqual(bridge.snapshot()["moose_link_bytes"], 8)
        wb = HolographicWaveBus()
        self.assertEqual(wb.fast_bus_bytes, 512 * 4 * 4)
        self.assertTrue(bool(wb.log_prime_comma_telemetry(t=1.0)["lock_avoided"]))
        self.assertTrue(bool(raychaudhuri_vorticity_diagnostic(0.3, 0.2, 1.0)["vorticity_anti_collapse"]))
        rf = wb.raychaudhuri_field_diagnostic()
        self.assertIn("rate", rf)

        brain = MarmosetBrain(name="Q15Tel", layer=3, seed=20261230, bilateral_v4=True)
        self.assertLessEqual(brain.active_core_bytes, 4_456_448)
        brain.set_moose_condensate(0.0)
        self.assertEqual(brain.evaluate_figure8_moose()["energy"], 0.0)
        brain.set_moose_condensate(0.5)
        tel = brain.snapshot_telemetry(include_eyes=False)
        self.assertIn("moose_fs", tel)
        self.assertIn("moose_fig8_energy", tel)

        # 4. EvidenceLedger pre-tick log-prior retention
        led = EvidenceLedger()
        led.retain_pre_tick_log_prior("sensor", [3.0, -0.5], step=7)
        out = led.evaluate_sensory_surprise("sensor", [2.0, 1.5], record_observation=True, step=7)
        self.assertAlmostEqual(float(out["sensory_surprise"][0].item()), -1.0, places=14)
        self.assertAlmostEqual(float(out["sensory_surprise"][1].item()), 2.0, places=14)
        self.assertTrue(led.verify_chain()[0])

    def test_q16_gates_q18_q19_ozaki_gram_free_godement_hypergrid_and_pascal_gray(self) -> None:
        from holofield.connectome import (
            char2_center_collapse_vs_ternary_diagnostic,
            clamped_pl_shear_3d,
            clamped_pl_unshear_3d,
            hypergrid_2d_anchor_skeleton,
            hypergrid_canon_chain2_recover,
            pascal_lax_gray_shear,
            pascal_lax_gray_unshear,
            verify_source_positive_dag_wavefront,
        )
        from holofield.hemispheres import BilateralCallosalBridge, godement_callosal_transport
        from holofield.spinor_math import quat_mul
        from holofield.spinor_muon import (
            gram_free_lie_preconditioner_step,
            mp2s_half_power_step,
            odd_ternary_deadzone_snap,
            pack_base3_6tap_10bit,
            polar_express_step1_ozaki_bf16,
            symmetric_ozaki_bf16_gram,
            unpack_base3_6tap_10bit,
        )
        from holofield.wave_bus import (
            HolographicWaveBus,
            naturality_prism_predict,
            naturality_prism_split_defect,
            zero_bias_sparse_linear,
        )

        # Module 23 optimizer & sparse/callosal APIs
        gen = torch.Generator(device="cpu").manual_seed(20261231)
        x = torch.randn((32, 8), generator=gen, dtype=torch.float32)
        g_oz = symmetric_ozaki_bf16_gram(x)
        self.assertEqual(tuple(g_oz.shape), (8, 8))
        x_pe = polar_express_step1_ozaki_bf16(x)
        self.assertEqual(tuple(x_pe.shape), (32, 8))
        w_mp = mp2s_half_power_step(
            torch.randn((8, 16), generator=gen, dtype=torch.bfloat16),
            torch.randn((8, 16), generator=gen, dtype=torch.float32),
            use_bf16_polar_express=True,
            use_step1_ozaki=True,
        )
        self.assertEqual(w_mp.dtype, torch.bfloat16)
        p0 = torch.eye(8, dtype=torch.float32) * 0.5
        p1 = gram_free_lie_preconditioner_step(p0, x, lr=0.25)
        self.assertEqual(tuple(p1.shape), (8, 8))
        d6 = torch.randint(-1, 2, (16, 6), generator=gen, dtype=torch.int64)
        self.assertTrue(torch.equal(d6, unpack_base3_6tap_10bit(pack_base3_6tap_10bit(d6))))
        self.assertEqual(float(odd_ternary_deadzone_snap(torch.tensor(0.05), 0.25).item()), 0.0)

        bridge = BilateralCallosalBridge()
        g4 = bridge.godement_transport_check(
            torch.randn((16, 4), generator=gen, dtype=torch.float64),
            torch.randn((16, 4), generator=gen, dtype=torch.float64),
            torch.randn((16, 4), generator=gen, dtype=torch.float64),
        )
        self.assertTrue(bool(g4["barrier_free"]))
        e8 = torch.eye(8, dtype=torch.float64)
        self.assertFalse(bool(godement_callosal_transport(e8[1], e8[2], e8[4])["barrier_free"]))

        wb = HolographicWaveBus()
        self.assertEqual(wb.fast_bus_bytes, 512 * 4 * 4)
        idx, vals, shp = wb.pack_sparse_field(bus="fast")
        self.assertTrue(torch.equal(wb.unpack_sparse_field(idx, vals, shp), wb.field_fast))
        w_lin = torch.randn((4, 16), generator=gen, dtype=torch.float64)
        x_sp = torch.zeros((16,), dtype=torch.float64)
        x_sp[[1, 7, 13]] = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64)
        self.assertLess(
            float((w_lin @ x_sp - zero_bias_sparse_linear(w_lin, torch.tensor([1, 7, 13]), x_sp[[1, 7, 13]])).abs().max().item()),
            1e-12,
        )
        g_cat = torch.linalg.qr(torch.randn((4, 4), generator=gen, dtype=torch.float64)).Q
        a_br = torch.linalg.qr(torch.randn((4, 4), generator=gen, dtype=torch.float64)).Q
        f_vis = a_br.T @ g_cat @ a_br
        pr = naturality_prism_predict(g_cat, a_br, torch.randn((4,), generator=gen, dtype=torch.float64), f_vis=f_vis)
        self.assertTrue(bool(pr["commutes"]))
        self.assertTrue(bool(naturality_prism_split_defect(pr["cat_b_pred"], pr["cat_b_pred"] + 0.5, pr["cat_b_pred"] - 0.5)["requires_split"]))

        # Module 24 hypergrid / Pascal Gray / PL shear / DAG / char-2 APIs
        sk = hypergrid_2d_anchor_skeleton(256, 256)
        self.assertEqual(int(sk["n_anchors"]), 511)
        self.assertGreater(float(sk["compression_ratio"]), 128.0)
        m_t = torch.randn((8,), generator=gen, dtype=torch.float64).unsqueeze(1) + torch.randn((8,), generator=gen, dtype=torch.float64).unsqueeze(0)
        self.assertLess(float((hypergrid_canon_chain2_recover(m_t[:, 0], m_t[-1, :], m_t[-1, 0]) - m_t).abs().max().item()), 1e-12)
        g_r = torch.randn((8, 4), generator=gen, dtype=torch.float64); g_r = g_r / g_r.norm(dim=-1, keepdim=True)
        h_c = torch.randn((8, 4), generator=gen, dtype=torch.float64); h_c = h_c / h_c.norm(dim=-1, keepdim=True)
        g_tbl = quat_mul(g_r.unsqueeze(1).expand(8, 8, 4), h_c.unsqueeze(0).expand(8, 8, 4))
        self.assertLess(float((hypergrid_canon_chain2_recover(g_tbl[:, 0], g_tbl[-1, :], g_tbl[-1, 0], mode="su2") - g_tbl).abs().max().item()), 1e-12)

        zp = torch.randn((8,), generator=gen, dtype=torch.float64)
        self.assertLess(float((pascal_lax_gray_unshear(pascal_lax_gray_shear(zp)) - zp).abs().max().item()), 1e-12)
        xpl = torch.randn((64, 3), generator=gen, dtype=torch.float64) * 4.0
        self.assertLess(float((clamped_pl_unshear_3d(clamped_pl_shear_3d(xpl)) - xpl).abs().max().item()), 1e-12)
        self.assertTrue(bool(verify_source_positive_dag_wavefront([0, 1, 2, 3], [1.0, -0.5, 2.0, 0.25])["anchored_acyclic"]))
        self.assertTrue(bool(char2_center_collapse_vs_ternary_diagnostic()["ternary_center_preserved"]))

    def test_q17_gate_q20_hopf_s4_mincyc_witt_adjugate_vacuum_cubature84_and_modular_cert(self) -> None:
        from holofield.hemispheres import (
            augmentation_ideal_vacuum_guard,
            real_branch_transport_merge,
            simplex5_cubature84,
        )
        from holofield.spinor_math import (
            adjugate_route,
            poincare_mincyc_s4,
            quat_mul,
            quaternionic_hopf_s4,
            witt_double_shear,
        )
        from holofield.spinor_muon import (
            certify_modular_right_inverse,
            check_int8_int32_l1_overflow_guard,
            fp_resolvent_implicit_grad,
            fp_resolvent_solve,
            offset_balanced_unsigned_ternary_gemm,
            start_frozen_regulated_adapter_step,
        )
        from holofield.wave_bus import HolographicWaveBus

        gen = torch.Generator(device="cpu").manual_seed(20270104)
        pl = torch.randn((32, 4), generator=gen, dtype=torch.float64)
        pr = torch.randn((32, 4), generator=gen, dtype=torch.float64)
        hs = quaternionic_hopf_s4(pl, pr)
        self.assertLess(float((hs.norm(dim=-1) - 1.0).abs().max().item()), 1e-12)
        g = torch.randn((32, 4), generator=gen, dtype=torch.float64)
        g = g / g.norm(dim=-1, keepdim=True)
        self.assertLess(float((quaternionic_hopf_s4(quat_mul(g, pl), quat_mul(g, pr)) - hs).abs().max().item()), 1e-12)
        self.assertLess(float((quaternionic_hopf_s4(pl, -pr)[:, :4] + hs[:, :4]).abs().max().item()), 1e-12)

        u = torch.randn((16, 3), generator=gen, dtype=torch.float64)
        u_bdry = u / u.norm(dim=-1, keepdim=True)
        pole = torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0], dtype=torch.float64)
        self.assertLess(float((poincare_mincyc_s4(u_bdry, 2.5) - pole).abs().max().item()), 1e-12)

        x = torch.randn((16,), generator=gen, dtype=torch.float64)
        y = torch.randn((16,), generator=gen, dtype=torch.float64)
        z = torch.randn((16, 4), generator=gen, dtype=torch.float64)
        b = torch.randn((16, 4), generator=gen, dtype=torch.float64)
        xs, ys, zs = witt_double_shear(x, y, z, b)
        self.assertLess(
            float(((2.0 * xs * ys + (zs * zs).sum(dim=-1)) - (2.0 * x * y + (z * z).sum(dim=-1))).abs().max().item()),
            1e-12,
        )
        ms = torch.tensor([[3.0, 6.0], [1.0, 2.0]], dtype=torch.float64)
        ar = adjugate_route(ms, ms @ torch.tensor([2.0, -7.0], dtype=torch.float64))
        self.assertTrue(bool(torch.isfinite(ar).all().item()))
        self.assertLess(float(ar.abs().max().item()), 1e-13)

        self.assertEqual(float(augmentation_ideal_vacuum_guard(torch.ones((12,), dtype=torch.float64) * 3.0).abs().max().item()), 0.0)
        rb = real_branch_transport_merge(
            torch.tensor(-0.4, dtype=torch.float64), torch.tensor(0.0, dtype=torch.float64), torch.tensor(0.0, dtype=torch.float64),
            torch.tensor(-0.4, dtype=torch.float64), torch.tensor(0.0, dtype=torch.float64), torch.tensor(0.8, dtype=torch.float64),
            s0=-1.0,
        )
        self.assertLess(abs(float(rb["b0_right"].item()) - (-0.72)), 1e-12)
        c_val = float(simplex5_cubature84(lambda pts: pts[:, 0] ** 2 * pts[:, 1] ** 2 * pts[:, 2]).item())
        c_ref = float(math.factorial(2) * math.factorial(2) * math.factorial(1)) / float(math.factorial(10))
        self.assertLess(abs(c_val - c_ref), 1e-13)

        sf = start_frozen_regulated_adapter_step(torch.tensor([1.5]), torch.tensor([2.0]), eta=1e-6)
        self.assertLess(float((sf["regulated_update"] - sf["target_t0"]).abs().max().item()), 1e-5)
        a0 = torch.tensor([[0.0, 0.2], [0.0, 0.0]], dtype=torch.float64)
        y0 = fp_resolvent_solve(a0, cube_zero=True)
        self.assertEqual(tuple(fp_resolvent_implicit_grad(y0, torch.eye(2, dtype=torch.float64)).shape), (2, 2))
        self.assertTrue(bool(check_int8_int32_l1_overflow_guard(torch.full((2, 16384), 127, dtype=torch.int64))["safe"]))
        wt = torch.randint(-1, 2, (4, 40), generator=gen, dtype=torch.int64)
        xi = torch.randint(-10, 11, (40, 2), generator=gen, dtype=torch.int64)
        self.assertEqual(int((offset_balanced_unsigned_ternary_gemm(wt, xi) - wt @ xi).abs().max().item()), 0)
        cert = certify_modular_right_inverse([[3, 5], [2, 7]], p=257)
        self.assertTrue(bool(cert["certified"]))
        self.assertEqual(HolographicWaveBus().fast_bus_bytes, 512 * 4 * 4)

    def test_q18_gate_q21_combinator_tesseract_arbor_3d_vorticity_and_overflow_safe_cayley(self) -> None:
        import holofield
        from holofield import (
            cayley_fiber_rotor,
            cayley_rotor_batch,
            certify_productive_arbor_seed,
            combinator_tesseract_vertices,
            compute_laminar_3d_vorticity_governor,
        )

        self.assertEqual(holofield.__version__, "5.3.0")
        w_inf = torch.tensor([[1e20, 0.0, 0.0], [float("inf"), 0.0, 0.0]], dtype=torch.float64)
        self.assertTrue(bool(torch.isfinite(cayley_rotor_batch(w_inf)).all().item()))
        self.assertTrue(bool(torch.isfinite(cayley_fiber_rotor(torch.tensor([1e20, float("inf")], dtype=torch.float64))).all().item()))
        self.assertEqual(tuple(combinator_tesseract_vertices().shape), (16, 4))
        self.assertTrue(bool(certify_productive_arbor_seed(morphology="dendritic", depth=3)["certified_productive"]))
        self.assertFalse(bool(certify_productive_arbor_seed((("K", "x0"), "x1"))["certified_productive"]))
        self.assertEqual(certify_productive_arbor_seed(term_tokens=("T", ("T", "S")))["morphology"], "non_productive")
        self.assertEqual(certify_productive_arbor_seed(term_tokens=("T", "T", "S"))["morphology"], "non_productive")
        a_mid = torch.tensor([[2.0, 2.0, 0.0], [2.0, -1.0, 1.0], [0.0, 3.0, -1.0]], dtype=torch.float64)
        gov = compute_laminar_3d_vorticity_governor(a_mid, torch.tensor([1.0, 5.0, 5.0], dtype=torch.float64))
        self.assertAlmostEqual(float(gov["k_krylov"].item()), 512.0, delta=1e-9)
        self.assertTrue(bool(gov["krylov_bound_ok"]))
        self.assertTrue(bool(gov["viscous_floor_ok"]))
        self.assertLess(float(gov["lamb_ellipse_rel_err"]), 1e-12)
        gov0 = compute_laminar_3d_vorticity_governor(
            torch.zeros((1, 3), dtype=torch.float64),
            torch.tensor([[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 8.0]]], dtype=torch.float64),
            torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64),
            viscous_nu=0.5,
        )
        self.assertFalse(bool(gov0["viscous_absorption_ok"]))

    def test_q6_all_8_falsification_gates_pass(self) -> None:
        res = run_benchmark(n_seeds=10, dequant_audit=True)
        self.assertEqual(len(res["gates"]), 21)
        self.assertTrue(res["all_pass"], f"Failed gates: {[k for k, (ok, _) in res['gates'].items() if not ok]}")


if __name__ == "__main__":
    unittest.main()
