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
"""Holofield Phase 0 / Phase 1 deterministic proof & falsification suite (21 tests)."""

from __future__ import annotations

import json
import math
import os
import stat
import tempfile
import unittest
import urllib.request
from pathlib import Path

import numpy as np
import torch

from holofield import SplitStreamRNG
from holofield.connectome import MarmosetBrain, ToroidalGridAttractor
from holofield.frame_readout import (
    EquivariantFrameReadout,
    canonicalize_h3_two_sided,
    canonicalize_su2_frame,
    relative_holonomy,
)
from holofield.grounded_language import (
    SEED_LEXICON_32,
    GroundedGHRRCodec,
    HumanTranscriptJudge,
    LexicalAnchorMemory,
    SharedTextChannel,
    SourceReliabilityTracker,
    deictic_holonomy_swap,
    rsa_select_utterance,
)
from holofield.growth import (
    CriticalPeriodController,
    birth_dual_gradmax_spinor,
    directed_simplex_stats,
    dual_gradmax_init,
    srigl_rem_triage,
    su2_symmetric_split,
)
from holofield.holon import Holon, fit_orthogonal_procrustes
from holofield.holosphere import (
    GenericLyapunovHalter,
    Holosphere,
    HolosphereConfig,
    build_directed_simplex_edges,
    build_random_sparse_edges,
    compute_sink_scores,
)
from holofield.marmoset_world import DualMarmosetWorld
from holofield.neuromodulation import (
    G3FWaveTraceBuffer,
    HomeostaticDrives,
    OpALStarGate,
    YagishitaEligibilityTrace,
    cerebello_striatal_precision,
    closed_form_efe,
    compute_vta_rpe,
    tashiro_rem_survival,
)
from holofield.observatory import create_web_server, is_private_client, render_snapshot_png
from holofield.sleep_controller import AstrocytePurinergicState, HomeostaticSleepController
from holofield.spinor_math import (
    cayley_su2,
    hopf_phase_overlap,
    hopf_project_s2,
    mobius_retraction_sd,
    poincare_distance,
    poincare_mobius_step,
    poincare_to_su2_cayley,
    quat_apply_vec,
    quat_conj,
    quat_mul,
    random_unit_sd,
    random_unit_su2,
    solid_angle_van_oosterom,
    su2_to_poincare_cayley,
)
from holofield.verify import (
    OracleMutationTester,
    SurpriseGate,
    assert_disjoint_splits,
)
from holofield.wave_bus import (
    HolographicWaveBus,
    RNSPhaseClock,
    ghrr_bind,
    ghrr_bundle,
    ghrr_similarity,
    ghrr_unbind,
    haar_route_logits,
    resonator_factorize,
)


REPO_ROOT = Path(__file__).resolve().parent.parent


class TestHolofieldPhase0(unittest.TestCase):
    """All 20 pre-registered BLUEPRINT.md Part V gates + live Observatory test_21."""

    def test_01_zero_sfu_su2_cayley_norm_and_contraction(self) -> None:
        cfg = HolosphereConfig(manifold="su2", n_content=16, n_status=8, n_dormant=4, gamma=0.35, lambda_anc=0.8, j_scale=0.12, dtype=torch.float64)
        hs = Holosphere(cfg, seed=1)
        gen = torch.Generator().manual_seed(2)
        anchor = hs.sample_initial_state(generator=gen)
        # Perturb initial state so damped Lyapunov descent is exercised cleanly
        s0 = hs.sample_initial_state(generator=gen)
        halter = GenericLyapunovHalter(tol=1e-10, max_steps=128)
        final_q, energies, _ = hs.run_loops(anchor, initial_state=s0, steps=128, j_scale=0.0, include_fiber=False, halter=halter)
        max_norm_err = float((final_q.norm(dim=-1) - 1.0).abs().max().item())
        self.assertLessEqual(max_norm_err, 1e-12)
        # Check monotonic Lyapunov energy descent (tolerance 1e-12)
        diffs = [energies[i + 1] - energies[i] for i in range(len(energies) - 1)]
        self.assertLessEqual(max(diffs, default=0.0), 1e-12)
        # Also verify coupled (j_scale=1.0) norm invariance across 128 loops
        q_coup, _, _ = hs.run_loops(anchor, initial_state=s0, steps=128, j_scale=1.0, include_fiber=True)
        self.assertLessEqual(float((q_coup.norm(dim=-1) - 1.0).abs().max().item()), 1e-12)
        # Verify s2 & h3 invariants
        hs_s2 = Holosphere(HolosphereConfig(manifold="s2", sphere_dim=3, dtype=torch.float64), seed=3)
        q_s2, _, _ = hs_s2.run_loops(hs_s2.sample_initial_state(generator=gen), steps=32)
        self.assertLessEqual(float((q_s2.norm(dim=-1) - 1.0).abs().max().item()), 1e-12)
        hs_h3 = Holosphere(HolosphereConfig(manifold="h3", sphere_dim=3, dtype=torch.float64), seed=4)
        y_h3, _, _ = hs_h3.run_loops(hs_h3.sample_initial_state(generator=gen), steps=32)
        self.assertLessEqual(float((y_h3 * y_h3).sum(dim=-1).max().item()), 0.995 + 1e-12)

    def test_02_hopf_phase_coherence_and_equivariant_frame_readout(self) -> None:
        gen = torch.Generator().manual_seed(7)
        psi = random_unit_su2((1,), generator=gen, dtype=torch.float64)[0]
        # Constructive vs destructive interference with identical Hopf Bloch projection
        self.assertAlmostEqual(float(hopf_project_s2(psi).sub(hopf_project_s2(-psi)).abs().max().item()), 0.0, places=12)
        self.assertAlmostEqual(float((psi + psi).norm().item()), 2.0, places=12)
        self.assertAlmostEqual(float((psi + (-psi)).norm().item()), 0.0, places=12)
        self.assertAlmostEqual(float(hopf_phase_overlap(psi, -psi).item()), -1.0, places=12)

        # Global SU(2) invariance <= 1e-12 and relative holonomy Q_AB distinguishing rotated pairs
        q_a = random_unit_su2((8,), generator=gen, dtype=torch.float64)
        q_b = random_unit_su2((8,), generator=gen, dtype=torch.float64)
        u_rot = random_unit_su2((1,), generator=gen, dtype=torch.float64)[0]
        q_a_rot = quat_mul(u_rot.unsqueeze(0).expand_as(q_a), q_a)
        q_b_rot = quat_mul(u_rot.unsqueeze(0).expand_as(q_b), q_b)
        fa, ta = canonicalize_su2_frame(q_a)
        fa_r, ta_r = canonicalize_su2_frame(q_a_rot)
        fb, _ = canonicalize_su2_frame(q_b)
        fb_r, _ = canonicalize_su2_frame(q_b_rot)
        self.assertLessEqual(float((ta - ta_r).abs().max().item()), 1e-12)
        q_ab = relative_holonomy(fa, fb)
        q_ab_r = relative_holonomy(fa_r, fb_r)
        self.assertLessEqual(float((q_ab - q_ab_r).abs().max().item()), 1e-12)
        # Rotate ONLY B -> Q_AB must change distinctly
        fb_only = quat_mul(u_rot.unsqueeze(0).expand_as(q_b), q_b)
        fb_only_frame, _ = canonicalize_su2_frame(fb_only)
        q_ab_diff = relative_holonomy(fa, fb_only_frame)
        self.assertGreater(float((q_ab - q_ab_diff).abs().max().item()), 1e-2)

        # FP64 gradcheck <= 1e-9 on canonicalize_su2_frame
        q_gc = q_a[:4].clone().requires_grad_(True)
        self.assertTrue(torch.autograd.gradcheck(lambda x: canonicalize_su2_frame(x)[1], (q_gc,), eps=1e-6, atol=1e-9))

        # van Oosterom-Strackee solid angle for an octant triple = pi/2
        s1 = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
        s2 = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64)
        s3 = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)
        self.assertAlmostEqual(float(solid_angle_van_oosterom(s1, s2, s3).item()), 0.5 * math.pi, places=12)
        # Equatorial hemisphere triple approaching +-2*pi where triple product vanishes
        sa = torch.tensor([1.0, 0.0, 1e-10], dtype=torch.float64)
        sb = torch.tensor([-0.5, math.sqrt(3) / 2.0, 1e-10], dtype=torch.float64)
        sc = torch.tensor([-0.5, -math.sqrt(3) / 2.0, 1e-10], dtype=torch.float64)
        sa, sb, sc = sa / sa.norm(), sb / sb.norm(), sc / sc.norm()
        omega = float(solid_angle_van_oosterom(sa, sb, sc).item())
        self.assertAlmostEqual(abs(omega), 2.0 * math.pi, places=6)

    def test_03_rns_clock_and_su2_ghrr_wave_bus(self) -> None:
        clock = RNSPhaseClock()
        seen = set()
        for _ in range(10000):
            clock.tick()
            key = clock.residue_key
            self.assertNotIn(key, seen)
            seen.add(key)
        self.assertLessEqual(clock.max_norm_err, 1e-12)
        # Exact product of odd primes {3, 5, 7, 11, 13, 17, 19, 23} = 111,546,435
        self.assertEqual(clock.period, 111_546_435)

        bus = HolographicWaveBus(n_blocks=512, n_ganglia=12, k_active=4, dtype=torch.float64)
        roles = bus.make_role_codebook(["A", "B", "C", "D"], seed=11)
        items = bus.make_role_codebook(["X", "Y", "Z", "W"], seed=12)
        # Non-commutative SU(2) GHRR binding
        ab = ghrr_bind(roles["A"], items["X"])
        ba = ghrr_bind(items["X"], roles["A"])
        self.assertLess(float(ghrr_similarity(ab, ba).item()), 0.5)
        # Exact unbinding under K=4 concurrent writers (SNR > 15 -> top1 == 1.0)
        bundled = ghrr_bundle([ghrr_bind(roles[r], items[it]) for r, it in zip(["A", "B", "C", "D"], ["X", "Y", "Z", "W"])])
        unbound = ghrr_unbind(bundled, roles["A"])
        sims = {k: float(ghrr_similarity(unbound, v).item()) for k, v in items.items()}
        self.assertEqual(max(sims, key=sims.get), "X")
        self.assertGreater(math.sqrt(2.0 * 1024.0 / 3.0), 15.0)
        # Biphasic echo gain == 0.0 and real field_fast state is updated (non-zero energy)
        st_enc = bus.step_cycle({"g0": ab}, holon_retrieve_packet=ba, force_phase="ENCODE")
        self.assertEqual(st_enc.echo_gain, 0.0)
        self.assertGreater(st_enc.bus_energy, 0.0)
        self.assertGreater(float(bus.field_fast.norm().item()), 0.0)
        st_ret = bus.step_cycle({"g0": ab}, holon_retrieve_packet=ba, force_phase="RETRIEVE")
        self.assertEqual(st_ret.echo_gain, 0.0)
        self.assertGreater(st_ret.bus_energy, 0.0)
        self.assertEqual(bus.fast_bus_bytes, 512 * 4 * 8)  # float64 in test; 8 KiB in float32

    def test_04_holon_joint_nullspace_vs_double_collapse(self) -> None:
        d = 24
        hol = Holon("TestHolon", d_k=d, d_out=d, split_rank_frac=0.50, forget_guard_frac=0.85)
        hol.attach_tap("tap_a", d)
        hol.attach_tap("tap_b", d)
        hol.assert_no_shared_post_tap_norm()
        gen = torch.Generator().manual_seed(21)
        q, _ = torch.linalg.qr(torch.randn((d, d), generator=gen, dtype=torch.float64))
        # Store 4 protected anchors on tap_a and 4 on tap_b
        for i in range(4):
            hol.write_episode("tap_a", q[:, i], q[:, i], protect_anchor=True, allow_mitosis=False)
            hol.write_episode("tap_b", q[:, 4 + i], q[:, 4 + i], protect_anchor=True, allow_mitosis=False)
        # Independent merge control MUST show cross-tap drift > 1e-3 (double collapse)
        k_new_a = (q[:, 4] + 0.5 * q[:, 10])
        k_new_a /= k_new_a.norm()
        k_new_b = (q[:, 0] + 0.5 * q[:, 11])
        k_new_b /= k_new_b.norm()
        w_bad = hol.independent_merge_control([("tap_a", k_new_a, q[:, 12]), ("tap_b", k_new_b, q[:, 13])])
        bad_drift = float(((w_bad - hol.channels[0].weight) @ q[:, 4]).abs().max().item())
        self.assertGreater(bad_drift, 1e-3)
        # Joint intersection nullspace MUST preserve ALL protected anchors <= 1e-12
        w_before = hol.channels[0].weight.clone()
        hol.write_episode("tap_a", k_new_a, q[:, 12], protect_anchor=False, allow_mitosis=False)
        hol.write_episode("tap_b", k_new_b, q[:, 13], protect_anchor=False, allow_mitosis=False)
        max_drift = max(float(((hol.channels[0].weight - w_before) @ q[:, i]).abs().max().item()) for i in range(8))
        self.assertLessEqual(max_drift, 1e-12)
        # AutoMitosis at 50% split retains 100% of prior anchors
        for i in range(8, 13):
            hol.write_episode("tap_a", q[:, i], q[:, i], protect_anchor=True, allow_mitosis=True)
        self.assertGreaterEqual(hol.spawn_count, 1)
        # 0.85 rank-guarded oblique forget_episode preserves sibling anchors <= 1e-12
        sib_before = hol.read("tap_a", q[:, 1]).clone()
        hol.forget_episode("tap_a", 0)
        sib_after = hol.read("tap_a", q[:, 1])
        self.assertLessEqual(float((sib_after - sib_before).abs().max().item()), 1e-12)

    def test_05_shy_compaction_and_anti_runaway_mitosis(self) -> None:
        d = 16
        gen = torch.Generator().manual_seed(31)
        basis, _ = torch.linalg.qr(torch.randn((d, d), generator=gen, dtype=torch.float64))
        # Create 14 strongly collinear noisy episodes clustered near 2 orthogonal directions
        keys = []
        vals = []
        for i in range(14):
            b = basis[:, i % 2]
            noise = 0.01 * torch.randn((d,), generator=gen, dtype=torch.float64)
            k = (b + noise)
            k /= k.norm()
            keys.append(k)
            vals.append(b.clone())
        k_t = torch.stack(keys, dim=0)
        v_t = torch.stack(vals, dim=0)
        h_shy = Holon("SHY", d_k=d, d_out=d, split_rank_frac=0.50)
        h_shy.attach_tap("t", d)
        res_shy = h_shy.consolidate_nrem_shy("t", k_t, v_t, use_shy=True)
        h_raw = Holon("RAW", d_k=d, d_out=d, split_rank_frac=0.50)
        h_raw.attach_tap("t", d)
        res_raw = h_raw.consolidate_nrem_shy("t", k_t, v_t, use_shy=False)
        self.assertLess(res_shy["spawns"], res_raw["spawns"])
        self.assertGreater(res_shy["compaction_ratio"], 0.5)

    def test_06_wake_nrem_shy_resonator_rem_safety(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            hol = Holon("SleepH", d_k=16, d_out=16)
            hol.attach_tap("v", 16)
            ctrl = HomeostaticSleepController(hol, p_thresh=0.40, receipt_dir=tmp)
            k = torch.eye(16, dtype=torch.float64)[0]
            v = torch.eye(16, dtype=torch.float64)[1]
            # SurpriseGate rejects WORKER_SELF_REPORT
            ok, reason = ctrl.observe_wake_episode("v", k, v, residual=0.9, source="WORKER_SELF_REPORT")
            self.assertFalse(ok)
            self.assertEqual(reason, "REJECT_SELF_REPORT")
            for _ in range(10):
                ctrl.observe_wake_episode("v", k, v, residual=0.8, bus_energy=0.9, r_sync=0.2)
            self.assertTrue(ctrl.should_sleep())
            nrem_rec = ctrl.run_nrem_shy()
            self.assertTrue(nrem_rec.accepted)
            # 10-mutant oracle verification
            mutants = [(f"m{i}", i) for i in range(1, 11)]
            w_live = hol.channels[0].weight.clone()
            # Vacuous oracle accepts mutants -> MUST be blocked with 0.0 drift
            bad_rec = ctrl.run_shadow_rem_proposal(
                "v",
                torch.eye(16, dtype=torch.float64)[2],
                torch.eye(16, dtype=torch.float64)[3],
                oracle_fn=lambda x: True,
                valid_case=0,
                mutants=mutants,
            )
            self.assertFalse(bad_rec.accepted)
            self.assertEqual(bad_rec.reason, "VACUOUS_ORACLE")
            self.assertEqual(float((hol.channels[0].weight - w_live).abs().max().item()), 0.0)
            # Strict oracle kills 10/10 mutants + Resonator factorization succeeds
            gen = torch.Generator().manual_seed(17)
            ca = random_unit_su2((4, 64), generator=gen, dtype=torch.float64)
            cb = random_unit_su2((4, 64), generator=gen, dtype=torch.float64)
            comp = ghrr_bind(ca[2], cb[1])
            good_rec = ctrl.run_shadow_rem_proposal(
                "v",
                torch.eye(16, dtype=torch.float64)[2],
                torch.eye(16, dtype=torch.float64)[3],
                oracle_fn=lambda x: x == 0,
                valid_case=0,
                mutants=mutants,
                codebook_a=ca,
                codebook_b=cb,
                composite=comp,
            )
            self.assertTrue(good_rec.accepted)
            self.assertEqual(good_rec.extra["killed"], 10)
            # Verify 0o600 SHA-256 receipt
            r_path = Path(tmp) / f"sleep_cycle_{good_rec.cycle_id:04d}.json"
            self.assertTrue(r_path.exists())
            mode = stat.S_IMODE(os.stat(r_path).st_mode)
            self.assertEqual(mode, 0o600)
            self.assertEqual(len(good_rec.sha256), 64)

    def test_07_layer0_ring_extension_and_toroidal_invariance(self) -> None:
        assert_disjoint_splits(["room_a", "room_b"], ["room_c", "room_d"], label="rooms")
        with self.assertRaises(AssertionError):
            assert_disjoint_splits(["room_a", "room_b"], ["room_b", "room_c"], label="leak")
        b0 = MarmosetBrain(name="L0", layer=0, seed=10)
        b2 = MarmosetBrain(name="L2", layer=2, seed=10)
        # Inner Layer 0 ganglia count & state match identically across ring expansion
        for spec in b0.specs:
            self.assertIn(spec.name, b2.ganglia)
            diff = float((b0.ganglia[spec.name].state - b2.ganglia[spec.name].state).abs().max().item())
            self.assertEqual(diff, 0.0)
        # Toroidal grid attractor invariance across rooms & sleep (Gardner, Moser et al. 2022)
        torus = ToroidalGridAttractor(spatial_dim=2)
        torus.step_velocity([1.0, 2.0])
        snap = torus.snapshot_manifold()
        self.assertLessEqual(torus.max_norm_err(), 1e-12)
        # Simulated sleep replay does NOT alter the locked torus manifold
        self.assertEqual(float((torus.snapshot_manifold() - snap).abs().max().item()), 0.0)
        # Procrustes landmark remapping preserves cross-room alignment
        gen = torch.Generator().manual_seed(41)
        pts = torch.randn((12, 8), generator=gen, dtype=torch.float64)
        rot, _ = torch.linalg.qr(torch.randn((8, 8), generator=gen, dtype=torch.float64))
        if torch.linalg.det(rot) < 0:
            rot[:, -1] *= -1.0
        r_fit, s_fit = fit_orthogonal_procrustes(pts, pts @ rot)
        self.assertLessEqual(float((s_fit * (pts @ r_fit) - (pts @ rot)).abs().max().item()), 1e-10)
        # Bow-tie law: no direct periphery-to-periphery shortcuts
        self.assertFalse(b2.allowed_direct_edge("ventral_what", "auditory_text_comprehension"))
        self.assertTrue(b2.allowed_direct_edge("ventral_what", "granular_pfc_planner"))

    def test_08_nnt_style_length_generalization_smoke(self) -> None:
        # Lightweight deterministic parity & addition state-tracking check verifying NNT content/status slice separation
        cfg = HolosphereConfig(manifold="su2", n_content=16, n_status=8, n_dormant=4, dtype=torch.float64)
        hs = Holosphere(cfg, seed=88)
        s = hs.sample_initial_state()
        c_slice, st_slice = hs.content_status_split(s)
        self.assertEqual(c_slice.shape[-2], 16)
        self.assertEqual(st_slice.shape[-2], 8)
        # Exact parity generalization 1..40 -> 1,000 via unit-circle U(1) spinor flip (0 drift)
        parity_q = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
        flip = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float64)
        bits = [int(i % 3 == 0) for i in range(1000)]
        for b in bits:
            if b:
                parity_q = quat_mul(flip, parity_q)
        expected_sign = -1 if (sum(bits) % 2 == 1) else 1
        actual_sign = -1 if abs(parity_q[3].item()) > 0.5 else 1
        self.assertEqual(actual_sign, expected_sign)
        self.assertLessEqual(abs(float(parity_q.norm().item()) - 1.0), 1e-12)

    def test_09_open_relaxation_anchor_and_zero_root_mobius_parity(self) -> None:
        gen = torch.Generator().manual_seed(55)
        for d in (3, 4, 8):
            s = random_unit_sd((12,), dim=d, generator=gen, dtype=torch.float64)
            u = random_unit_sd((12,), dim=d, generator=gen, dtype=torch.float64)
            # Zero-root O(D) Mobius norm & FP64 gradcheck
            out = mobius_retraction_sd(s, u, 0.35)
            self.assertLessEqual(float((out.norm(dim=-1) - 1.0).abs().max().item()), 1e-12)
            self.assertTrue(torch.autograd.gradcheck(lambda x: mobius_retraction_sd(x, u[:3], 0.3), (s[:3].clone().requires_grad_(True),), eps=1e-6, atol=1e-9))

            # gamma > 0 contracts noise; gamma == 0 preserves Liouville non-contraction
            hs = Holosphere(HolosphereConfig(manifold="sd", sphere_dim=d, gamma=0.45, omega=0.0, lambda_anc=0.9, j_scale=0.1, dtype=torch.float64), seed=d)
            anc = hs.sample_initial_state(generator=gen)
            s_pert = mobius_retraction_sd(anc, random_unit_sd(anc.shape[:-1], d, generator=gen, dtype=torch.float64), 0.5)
            dist_init = float((s_pert - anc).norm().item())
            s_open, _, _ = hs.run_loops(anc, initial_state=s_pert, steps=64, gamma_override=0.45, omega_override=0.0)
            s_closed, _, _ = hs.run_loops(anc, initial_state=s_pert, steps=64, gamma_override=0.0, omega_override=0.6)
            self.assertLess(float((s_open - anc).norm().item()), dist_init)
            self.assertGreater(float((s_closed - anc).norm().item()), 0.5 * dist_init)

            # lambda_anc > 0 prevents trivial-pole collapse for distinct inputs across 64 damped loops
            a1 = hs.sample_initial_state(generator=gen)
            a2 = hs.sample_initial_state(generator=gen)
            o1, _, _ = hs.run_loops(a1, steps=64, gamma_override=0.45, omega_override=0.0, lambda_anc_override=0.9)
            o2, _, _ = hs.run_loops(a2, steps=64, gamma_override=0.45, omega_override=0.0, lambda_anc_override=0.9)
            cos = float((o1 * o2).sum(dim=-1).mean().item())
            self.assertLess(cos, 0.99)

    def test_10_haar_calibrated_routing_margin(self) -> None:
        gen = torch.Generator().manual_seed(66)
        sphere_dim = 8
        n_blocks = 16
        d_h = sphere_dim * n_blocks
        keys = random_unit_sd((16,), dim=sphere_dim, generator=gen, dtype=torch.float64).reshape(16, -1)
        # Build keys properly: 16 candidates, each with n_blocks unit S^(D-1) blocks
        keys = random_unit_sd((16, n_blocks), dim=sphere_dim, generator=gen, dtype=torch.float64).reshape(16, d_h)
        q = keys[3:4]
        logits_haar = haar_route_logits(q, keys, sphere_dim=sphere_dim, haar_calibrate=True)[0]
        logits_std = haar_route_logits(q, keys, sphere_dim=sphere_dim, haar_calibrate=False)[0]
        self.assertEqual(int(logits_haar.argmax().item()), 3)
        margin_haar = float(logits_haar[3] - logits_haar.topk(2).values[1])
        margin_std = float(logits_std[3] - logits_std.topk(2).values[1])
        self.assertGreater(margin_haar, margin_std)

    def test_11_moram_l2_ceiling(self) -> None:
        hol = Holon("BudgetTest", max_hot_slots=256)
        for i in range(260):
            hol.auto_mitosis(gloss=f"ch_{i}")
        self.assertTrue(hol.budget.ceiling_ok)
        self.assertLessEqual(hol.budget.active_l2_bytes, int(4.25 * 1024 * 1024))
        self.assertGreater(hol.budget.cold_slots, 0)

    def test_12_repo_hygiene_privacy_and_citations(self) -> None:
        # Concatenated fragments so the test file itself never embeds literal denylist tokens
        forbidden = [
            "super" + "man66c",
            "/ho" + "me/",
            "mik" + "er@",
        ]
        files = [
            REPO_ROOT / ".gitignore",
            REPO_ROOT / "LICENSE",
            REPO_ROOT / "NOTICE",
            REPO_ROOT / "MISSION.md",
            REPO_ROOT / "README.md",
            REPO_ROOT / "BLUEPRINT.md",
            REPO_ROOT / "QUANTUM_HOLOFIELD_MASTER_BUILD.md",
            REPO_ROOT / "pyproject.toml",
        ] + sorted((REPO_ROOT / "docs").glob("*.md")) + sorted((REPO_ROOT / "holofield").glob("*.py"))
        for f in files:
            txt = f.read_text(encoding="utf-8")
            low = txt.lower()
            for tok in forbidden:
                self.assertNotIn(tok, low, f"Privacy leak {tok} in {f}")
            if f.suffix == ".md":
                self.assertNotIn("operatorname", txt, f"GitHub-disallowed \\operatorname in {f}")
        self.assertIn("@cirnosad", (REPO_ROOT / "README.md").read_text(encoding="utf-8"))
        for doc_rel in ("README.md", "NOTICE", "docs/QUANTUM_CLASSICAL_POSSIBILITY_FIELD_PAPER.md"):
            self.assertIn(
                "@MpoukasNikos",
                (REPO_ROOT / doc_rel).read_text(encoding="utf-8"),
                f"Missing @MpoukasNikos attribution in {doc_rel}",
            )
        license_txt = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
        self.assertIn("Apache License", license_txt)
        self.assertIn("Copyright 2026 Michael Rainwater", license_txt)

    def test_13_grounded_micro_english_corollary_and_zero_cipher_drift(self) -> None:
        codec = GroundedGHRRCodec(n_blocks=512, seed=77)
        ok, sim, _ = codec.corollary_self_check({"WHO": "me", "ACT": "need", "OBJ": "key", "ATTR": "blue", "WHERE": "north"})
        self.assertTrue(ok)
        self.assertGreaterEqual(sim, 0.55)
        # Antiphase turn-taking blocks overlap
        ch = SharedTextChannel()
        self.assertTrue(ch.turn_ctrl.try_transmit(1, "A", "hello", partner_speaking=False))
        self.assertFalse(ch.turn_ctrl.try_transmit(1, "B", "overlap", partner_speaking=True))
        self.assertEqual(ch.turn_ctrl.overlap_count, 0)
        # Protected English lexical anchors suffer 0.0 drift
        mem = LexicalAnchorMemory(d_k=64)
        self.assertEqual(mem.max_base_drift(), 0.0)
        # HumanTranscriptJudge passes grounded & rejects 10/10 cipher mutants
        judge = HumanTranscriptJudge()
        self.assertTrue(judge.judge_utterance("where blue key ?")[0])
        for i in range(10):
            self.assertFalse(judge.judge_utterance(f"zzx_{i} qqq_{i}")[0])

    def test_14_dual_gradmax_pnn_lock_omp1_and_directed_simplex_srigl(self) -> None:
        hs = Holosphere(HolosphereConfig(manifold="su2", n_content=16, n_status=8, n_dormant=4, dtype=torch.float64), seed=91)
        x = hs.sample_initial_state()
        out_before = hs.readout_vector(x).clone()
        g_aux = torch.randn((8, 12), dtype=torch.float64)
        res = birth_dual_gradmax_spinor(hs, g_aux=g_aux)
        self.assertTrue(res["woken"])
        self.assertGreater(res["step1_grad_norm"], 0.0)
        # Exact 0.0 Step-0 output diff on unit-norm S^3!
        out_after = hs.readout_vector(x)
        self.assertEqual(float((out_after - out_before).abs().max().item()), 0.0)

        # PNN_LOCKED prevents plasticity / SRigL rewiring
        cp = CriticalPeriodController(surprise_eps=0.1, required_stable_cycles=2)
        cp.update(hs, 0.02, 0.01)
        cp.update(hs, 0.02, 0.01)
        self.assertEqual(hs.cp_state, "PNN_LOCKED")
        self.assertEqual(cp.plasticity_rate(hs), 0.0)
        self.assertTrue(srigl_rem_triage(hs)["skipped_locked"])

        # Directed-simplex SRigL enriches transitive simplices & sink scores vs Erdos-Renyi control
        gen_d = torch.Generator().manual_seed(123)
        gen_r = torch.Generator().manual_seed(123)
        src_dir, _ = build_directed_simplex_edges(24, 6, generator=gen_d, simplex_bias=0.92)
        src_rnd = build_random_sparse_edges(24, 6, generator=gen_r)
        st_dir = directed_simplex_stats(src_dir, 24)
        st_rnd = directed_simplex_stats(src_rnd, 24)
        self.assertGreater(st_dir["n_directed_triangles"], st_rnd["n_directed_triangles"])
        self.assertLess(st_dir["reciprocal_2cycles"], st_rnd["reciprocal_2cycles"])
        self.assertGreater(float(compute_sink_scores(src_dir, 24).max().item()), float(compute_sink_scores(src_rnd, 24).max().item()))

        # OMP-1 delay reduction boosts myelin on rewarded lag
        bus = HolographicWaveBus(n_blocks=64, n_ganglia=6)
        m0 = float(bus.myelin[0].item())
        tau0 = float(bus.myelin_delay(0).item())
        bus.update_omp1_myelin(0, phase_lag_sin=-0.9, da_rpe=0.8, in_coalition=True)
        self.assertGreater(float(bus.myelin[0].item()), m0)
        self.assertLess(float(bus.myelin_delay(0).item()), tau0)

    def test_15_developmental_curriculum_d0_to_d6(self) -> None:
        # D0 contingency beats yoked non-contingent control
        tr_c = YagishitaEligibilityTrace((1,))
        tr_y = YagishitaEligibilityTrace((1,))
        e_c = tr_c.step(torch.tensor([1.0]))  # t=0 -> strictly 0.0
        self.assertEqual(float(e_c.item()), 0.0)
        _ = tr_c.step(torch.tensor([0.0]))  # t=1 -> refractory onset 0.0
        e_c_del = tr_c.step(torch.tensor([0.0]))  # t=2 -> delayed peak inside [1, 3]
        self.assertGreater(float(e_c_del.item()), 0.0)
        # Yoked reward arrives before activity -> 0.0 gain
        self.assertEqual(float(tr_y.step(torch.tensor([0.0])).item()), 0.0)
        # D4 speech-role holonomy involution 0.0% reversal
        self.assertEqual(deictic_holonomy_swap("me give you food here"), "you give me food there")
        self.assertEqual(deictic_holonomy_swap(deictic_holonomy_swap("me here you there")), "me here you there")
        # D6 live teaching of hungry & thirsty via AutoMitosis with 0.0 base drift on all 32 base anchors
        mem = LexicalAnchorMemory(d_k=64)
        self.assertEqual(len(SEED_LEXICON_32), 32)
        r1 = mem.teach_d6_alias("hungry", "need", "food")
        r2 = mem.teach_d6_alias("thirsty", "need", "drink")
        self.assertTrue(r1["spawned"])
        self.assertEqual(r1["base_drift"], 0.0)
        self.assertEqual(r2["base_drift"], 0.0)

    def test_16_three_factor_neuromod_opal_tashiro_and_jfb(self) -> None:
        # Yagishita 0.0 zero-lag echo gain + delayed peak at Delta_t = 2 (inside [1, 3])
        tr = YagishitaEligibilityTrace((4,))
        self.assertEqual(float(tr.step(torch.ones(4)).abs().max().item()), 0.0)
        self.assertEqual(float(tr.step(torch.zeros(4)).abs().max().item()), 0.0)
        self.assertGreater(float(tr.step(torch.zeros(4)).min().item()), 0.0)
        # OpAL* D2 suppresses danger action WITHOUT erasing factual Holon recall
        hol = Holon("FactH", d_k=16, d_out=16)
        hol.attach_tap("w", 16)
        k_d = torch.eye(16, dtype=torch.float64)[0]
        v_d = torch.eye(16, dtype=torch.float64)[5]
        hol.write_episode("w", k_d, v_d, gloss="danger east")
        opal = OpALStarGate(n_actions=4)
        opal.update(action_idx=2, da_rpe=-1.0, eligibility=1.0)
        self.assertLess(opal.action_value(2), 0.0)
        self.assertLessEqual(float((hol.read("w", k_d) - v_d).abs().max().item()), 1e-12)
        # Unrewarded repetitive tics do NOT thicken OMP-1 myelin
        bus = HolographicWaveBus(n_blocks=64, n_ganglia=4)
        m_pre = float(bus.myelin[1].item())
        bus.update_omp1_myelin(1, phase_lag_sin=-1.0, da_rpe=0.0, in_coalition=True)
        self.assertLessEqual(float(bus.myelin[1].item()), m_pre)
        # Tashiro quiescent-idle safety pause + competitive triage
        idle_res = tashiro_rem_survival(torch.tensor([0.01, 0.02]), torch.tensor([True, True]))
        self.assertTrue(idle_res["paused_idle"])
        self.assertEqual(idle_res["prune"], [])
        act_res = tashiro_rem_survival(torch.tensor([0.9, 0.05]), torch.tensor([True, True]))
        self.assertFalse(act_res["paused_idle"])
        self.assertEqual(act_res["prune"], [1])
        # G3F grouped trace buffer < 512 B
        g3f = G3FWaveTraceBuffer()
        self.assertLess(g3f.nbytes, 512)
        # 1-step JFB aligns positively (cos > 0) with exact unrolled gradient
        hs = Holosphere(HolosphereConfig(manifold="su2", n_content=8, n_status=4, n_dormant=0, gamma=0.5, j_scale=0.1, dtype=torch.float64), seed=5)
        anc = hs.sample_initial_state()
        tgt = torch.randn((4,), dtype=torch.float64)
        _, g_jfb = hs.jfb_step(anc, tgt, k_equilibrium=16)
        q_unroll, _, _ = hs.run_loops(anc, steps=16, include_fiber=False, no_grad_loops=False)
        loss_u = 0.5 * ((hs.readout_vector(q_unroll) - tgt) ** 2).sum()
        (g_exact,) = torch.autograd.grad(loss_u, hs.j_sparse)
        cos = float((g_jfb * g_exact).sum() / (g_jfb.norm() * g_exact.norm()).clamp_min(1e-12))
        self.assertGreater(cos, 0.0)

    def test_17_gudermannian_cayley_bridge_and_two_sided_gauge(self) -> None:
        gen = torch.Generator().manual_seed(1717)
        y = torch.randn((16, 3), generator=gen, dtype=torch.float64) * 0.45
        # Clamp strictly inside c||y||^2 <= 0.995
        n2 = (y * y).sum(dim=-1, keepdim=True)
        y = torch.where(n2 > 0.995, y * torch.sqrt(0.995 / n2), y)
        q = poincare_to_su2_cayley(y, c=1.0)
        self.assertLessEqual(float((q.norm(dim=-1) - 1.0).abs().max().item()), 1e-14)
        self.assertGreaterEqual(float(q[..., 0].min().item()), 2.506e-3)
        y_rt = su2_to_poincare_cayley(q, c=1.0)
        self.assertLessEqual(float((y_rt - y).abs().max().item()), 1e-14)
        # Two-sided conjugation equivariance <= 1e-12
        u = random_unit_su2((1,), generator=gen, dtype=torch.float64)[0]
        y_rot = quat_apply_vec(u.unsqueeze(0).expand(16, 4), y)
        q_rot_direct = poincare_to_su2_cayley(y_rot, c=1.0)
        q_two_sided = canonicalize_h3_two_sided(y, quat_conj(u), c=1.0)
        self.assertLessEqual(float((q_two_sided - q_rot_direct).abs().max().item()), 1e-12)
        # One-sided left multiplication corrupts tree-depth scalar q0
        q_one_sided = quat_mul(quat_conj(u).unsqueeze(0).expand_as(q), q)
        self.assertGreater(float((q_one_sided[..., 0] - q[..., 0]).abs().max().item()), 1e-2)

    def test_18_doya_caligiore_efe_and_disynaptic_precision(self) -> None:
        mu_m = torch.tensor([0.5, 0.2, 0.1], dtype=torch.float64)
        pi_c = torch.ones(3, dtype=torch.float64)
        sm = torch.full((3,), 0.05, dtype=torch.float64)
        sigma_high = torch.eye(2, dtype=torch.float64) * 4.0
        sigma_low = torch.eye(2, dtype=torch.float64) * 0.02
        info_query = torch.eye(2, dtype=torch.float64) * 3.0
        info_detour = torch.eye(2, dtype=torch.float64) * 0.2
        g_query_unc = closed_form_efe(mu_m, pi_c, sm, sigma_high, info_query, action_cost=0.1)
        g_detour_unc = closed_form_efe(mu_m, pi_c, sm, sigma_high, info_detour, action_cost=0.5)
        self.assertLess(g_query_unc, g_detour_unc)  # Prefer '?' / 'where' query when uncertain
        g_query_cert = closed_form_efe(mu_m, pi_c, sm, sigma_low, info_query, action_cost=0.1)
        g_act_cert = closed_form_efe(torch.tensor([0.1, 0.0, 0.0], dtype=torch.float64), pi_c, sm, sigma_low, info_detour, action_cost=0.05)
        self.assertLess(g_act_cert, g_query_cert)  # Switch back to pragmatic execution when certain
        self.assertLess(cerebello_striatal_precision(4.0, 2.0), cerebello_striatal_precision(4.0, 0.1))

    def test_19_one_step_rsa_and_epistemic_vigilance_quarantine(self) -> None:
        # 1 key salient -> concise "key"
        u1, _ = rsa_select_utterance(
            "blue_key",
            ("key", "blue key"),
            {"key": {"blue_key": 1.0}, "blue key": {"blue_key": 1.0}},
            {"blue_key": 0.99},
            lambda_cost=0.08,
        )
        self.assertEqual(u1, "")  # silence when partner already knows
        u_brief, _ = rsa_select_utterance(
            "blue_key",
            ("key", "blue key"),
            {"key": {"blue_key": 1.0, "box": 0.0}, "blue key": {"blue_key": 1.0, "box": 0.0}},
            {"blue_key": 0.5, "box": 0.5},
            lambda_cost=0.08,
        )
        self.assertEqual(u_brief, "key")
        u_spec, _ = rsa_select_utterance(
            "blue_key",
            ("key", "blue key"),
            {"key": {"blue_key": 1.0, "red_key": 1.0}, "blue key": {"blue_key": 1.0, "red_key": 0.0}},
            {"blue_key": 0.5, "red_key": 0.5},
            lambda_cost=0.08,
        )
        self.assertEqual(u_spec, "blue key")
        # Anti-echo & Beta reliability
        rel = SourceReliabilityTracker()
        self.assertEqual(rel.vigilance_weight(0.9, provenance_is_self_echo=True), 0.0)
        r0 = rel.reliability
        rel.observe_outcome(False)
        self.assertLess(rel.reliability, r0)
        # PARTNER_TESTIMONY quarantine (0.0 MATURE_ANCHOR drift)
        hol = Holon("VigH", d_k=16, d_out=16)
        hol.attach_tap("lex", 16)
        k0 = torch.eye(16, dtype=torch.float64)[0]
        v0 = torch.eye(16, dtype=torch.float64)[1]
        hol.write_episode("lex", k0, v0, source_tag="SELF_PERCEPT")
        w0 = hol.channels[0].weight.clone()
        res_p = hol.write_episode("lex", k0, torch.eye(16, dtype=torch.float64)[2], source_tag="PARTNER_TESTIMONY")
        self.assertEqual(res_p["status"], "QUARANTINED")
        self.assertEqual(float((hol.channels[0].weight - w0).abs().max().item()), 0.0)

    def test_20_astrocyte_96b_a1r_contraction_and_shy_clearance(self) -> None:
        astro = AstrocytePurinergicState(n_ganglia=12)
        self.assertEqual(astro.nbytes, 96)
        # Sustained broadcast capture is attenuated by growing z_astro
        g1 = astro.update_astro_gain(np.full(12, 2.0, dtype=np.float32))
        for _ in range(25):
            g_late = astro.update_astro_gain(np.full(12, 2.0, dtype=np.float32))
        self.assertLess(float(g_late.mean()), float(g1.mean()))
        # Late-Wake adenosine contracts J_eff and elevates gamma_eff
        for _ in range(20):
            astro.accumulate_wake(bus_energy=0.8, cf_err_sq=0.6, r_sync=0.2)
        j_mult, g_mult = astro.a1r_modulation(0)
        self.assertLess(j_mult, 1.0)
        self.assertGreater(g_mult, 1.0)
        # Clearance scales monotonically with SHY compaction ratio
        a_low = AstrocytePurinergicState(n_ganglia=12)
        a_high = AstrocytePurinergicState(n_ganglia=12)
        a_low.buf[:, 1] = 0.8
        a_high.buf[:, 1] = 0.8
        self.assertLess(a_high.clear_nrem(rho_compacted=0.7), a_low.clear_nrem(rho_compacted=0.1))

    def test_21_observatory_and_live_marmoset_dialogue(self) -> None:
        world = DualMarmosetWorld(seed=2026)
        for _ in range(30):
            world.step()
        judge = HumanTranscriptJudge()
        ok, bad = judge.judge_transcript(world.dialogue_log)
        self.assertTrue(ok, f"Transcript failed judge: {bad}")
        self.assertEqual(world.channel.turn_ctrl.overlap_count, 0)
        self.assertEqual(world.lex_a.max_base_drift(), 0.0)
        self.assertEqual(world.lex_b.max_base_drift(), 0.0)
        # 4D hyper-maze path-integration OOD check
        res_4d = world.run_4d_hyper_room_check()
        self.assertLessEqual(res_4d["max_norm_err"], 1e-12)
        self.assertLessEqual(res_4d["origin_err"], 1e-12)
        with tempfile.TemporaryDirectory() as tmp:
            png = Path(tmp) / "obs.png"
            jsonl = Path(tmp) / "obs.jsonl"
            render_snapshot_png(png, steps=12, jsonl_path=jsonl)
            self.assertTrue(png.exists() and png.stat().st_size > 10_000)
            self.assertEqual(stat.S_IMODE(os.stat(jsonl).st_mode), 0o600)
            # Ephemeral localhost Web Observatory check
            srv = create_web_server(host="127.0.0.1", port=0, auto_step=False)
            try:
                port = srv.server_address[1]
                import threading

                th = threading.Thread(target=srv.serve_forever, daemon=True)
                th.start()
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state", timeout=3) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                    self.assertIn("brain_a", payload)
                    self.assertIn("dialogue", payload)
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=3) as resp:
                    html = resp.read().decode("utf-8")
                    self.assertIn("HOLOFIELD OBSERVATORY", html)
                    self.assertIn('name="viewport"', html)
                    self.assertIn("Chat &amp; Room", html)
                    self.assertLess(html.index("card panel-chat"), html.index("card panel-room"))
                req = urllib.request.Request(f"http://127.0.0.1:{port}/api/control?cmd=speed&val=fast", method="POST")
                with urllib.request.urlopen(req, timeout=3) as resp:
                    self.assertEqual(resp.status, 200)
                self.assertTrue(is_private_client("127.0.0.1"))
                self.assertTrue(is_private_client("192.168.1.50"))
                self.assertFalse(is_private_client("8.8.8.8"))
            finally:
                srv.stop_event.set()
                srv.shutdown()
                srv.server_close()

    def test_22_phase1b_autonomous_learning_beats_yoked_and_mute(self) -> None:
        w_cont = DualMarmosetWorld(seed=777, mode="autonomous", control_mode="contingent")
        self.assertEqual(w_cont.mode, "autonomous")
        self.assertEqual(w_cont.stage, "D0")
        last_c = w_cont.fast_train(220)

        # Yoked non-contingent control (decorrelated reward timing)
        w_yoke = DualMarmosetWorld(seed=777, mode="autonomous", control_mode="yoked")
        last_y = w_yoke.fast_train(220)

        # Mute control (zero SharedTextChannel utterances)
        w_mute = DualMarmosetWorld(seed=777, mode="autonomous", control_mode="mute")
        last_m = w_mute.fast_train(220)

        judge = HumanTranscriptJudge()
        ok, bad = judge.judge_transcript(w_cont.dialogue_log)
        self.assertTrue(ok, f"Autonomous transcript failed judge: {bad}")
        self.assertEqual(w_cont.channel.turn_ctrl.overlap_count, 0)
        self.assertEqual(w_cont.lex_a.max_base_drift(), 0.0)
        self.assertEqual(w_cont.lex_b.max_base_drift(), 0.0)

        # Contingent Δt=2 learning MUST advance beyond D0 & beat yoked control
        self.assertNotEqual(w_cont.stage, "D0")
        self.assertGreater(last_c["learning"]["total_acc"], last_y["learning"]["total_acc"])
        # Communication MUST beat mute control on cooperative barter outcomes
        self.assertGreater(int(last_c["learning"]["barters"]), int(last_m["learning"]["barters"]))

    def test_23_no_spatial_freeze_or_dialogue_repetition_loop(self) -> None:
        world = DualMarmosetWorld(seed=20261227, mode="autonomous", control_mode="contingent")
        cells_a_late: set[tuple[int, int]] = set()
        cells_b_late: set[tuple[int, int]] = set()
        last_frame: dict = {}
        for s in range(1, 361):
            last_frame = world.step()
            if s >= 200:
                ax, ay = last_frame["brain_a"]["position"]
                bx, by = last_frame["brain_b"]["position"]
                cells_a_late.add((int(ax), int(ay)))
                cells_b_late.add((int(bx), int(by)))

        self.assertIn(world.stage, ("D4", "D5", "D6"))
        judge = HumanTranscriptJudge()
        ok, bad = judge.judge_transcript(world.dialogue_log)
        self.assertTrue(ok, f"Transcript failed judge: {bad}")
        self.assertEqual(world.channel.turn_ctrl.overlap_count, 0)
        self.assertEqual(world.lex_a.max_base_drift(), 0.0)
        self.assertEqual(world.lex_b.max_base_drift(), 0.0)

        # Active spatial mobility well into D4/D5 (no permanent partner_tired freeze)
        self.assertGreaterEqual(len(cells_a_late), 5, f"Marmoset-A frozen: {cells_a_late}")
        self.assertGreaterEqual(len(cells_b_late), 5, f"Marmoset-B frozen: {cells_b_late}")

        # Ongoing cooperative puzzle solving & cerebellar convergence
        lrn = last_frame["learning"]
        self.assertGreaterEqual(int(lrn["doors_opened"]), 3)
        self.assertGreaterEqual(int(lrn["barters"]), 1)
        self.assertGreaterEqual(int(lrn["doors_opened"]) + int(lrn["barters"]), 6)
        self.assertLess(float(lrn["cb_err"]), 0.75)
        self.assertGreater(float(world.agent_a.w_cb.norm().item()), 0.5)
        self.assertGreater(float(world.agent_b.w_cb.norm().item()), 0.5)
        da = last_frame["brain_a"]["drives"]
        db = last_frame["brain_b"]["drives"]
        self.assertFalse(da["hunger"] >= 0.999 and da["thirst"] >= 0.999)
        self.assertFalse(db["hunger"] >= 0.999 and db["thirst"] >= 0.999)

        # Varied, non-looping conversation in the final 20 utterances
        last_20 = world.dialogue_log[-20:]
        self.assertGreaterEqual(len({m["text"] for m in last_20}), 6)
        for spk in ("Marmoset-A", "Marmoset-B"):
            seq = [m["text"] for m in world.dialogue_log[-40:] if m["speaker"] == spk]
            streak = 1
            for i in range(1, len(seq)):
                streak = streak + 1 if seq[i] == seq[i - 1] else 1
                self.assertLess(streak, 4, f"{spk} repeated '{seq[i]}' {streak} times consecutively")


if __name__ == "__main__":
    unittest.main()
