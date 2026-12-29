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
"""Phase 1 tests: 4-Neuromod Quadrant + m_astro, SF&GPI + Option Ring, EVB SWR + Tag-SHY + REM, S2-iPC-JFB."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from holofield.checkpoint import load_world_checkpoint, save_world_checkpoint, verify_checkpoint
from holofield.connectome import MarmosetBrain
from holofield.holon import Holon
from holofield.marmoset_world import DualMarmosetWorld
from holofield.neuromodulation import (
    BeliefSuccessorFeatures,
    NeuromodulatorQuadrant,
    OpALStarGate,
    OptionEligibilityRing,
    YagishitaEligibilityTrace,
    compute_vta_rpe,
)
from holofield.sleep_controller import (
    AstrocytePurinergicState,
    EpisodicTransition,
    HomeostaticSleepController,
    tag_selective_shy_downscale,
)
from holofield.vision import (
    VISION_CLASSES,
    BinocularS2VisualCortex,
    S2iPCJFBAdapter,
    generate_gpu_binocular_batch,
)
from holofield.wave_bus import HolographicWaveBus, ghrr_bind


class TestHolofieldPhase1NeuroSleepCredit(unittest.TestCase):
    def test_p1_01_neuromodulator_quadrant_88b_and_autonomous_ne_reset(self) -> None:
        # Exact +88 B state budget on 14-ganglion brain: 32 B NeuromodulatorQuadrant + 56 B m_astro
        nm = NeuromodulatorQuadrant()
        astro14 = AstrocytePurinergicState(n_ganglia=14)
        astro12 = AstrocytePurinergicState(n_ganglia=12)
        self.assertEqual(astro12.nbytes, 96)  # backward-compat invariant
        self.assertEqual(nm.nbytes, 32)
        self.assertEqual(astro14.metaplasticity_nbytes, 56)
        self.assertEqual(nm.nbytes + astro14.metaplasticity_nbytes, 88)

        # Calm baseline -> low NE; acute shock -> high NE without poisoning expected_err_ema
        calm = nm.update(pred_err=0.14, value_now=0.4, drive_cost=0.1)
        self.assertLess(calm["ne"], 0.25)
        exp_before = nm.expected_err_ema
        shock = nm.update(pred_err=1.5, value_now=-0.4, drive_cost=0.8, surprise_shock=2.0)
        self.assertGreater(shock["ne"], 0.75)
        self.assertLess(nm.expected_err_ema - exp_before, 0.05)

        # 5-HT prospective value shifts gamma_rl strictly within [0.65, 0.97]
        nm_lo = NeuromodulatorQuadrant()
        for _ in range(12):
            nm_lo.update(pred_err=0.1, value_now=-1.0, drive_cost=1.5)
        nm_hi = NeuromodulatorQuadrant()
        for _ in range(12):
            nm_hi.update(pred_err=0.1, value_now=1.5, drive_cost=0.05)
        self.assertGreaterEqual(nm_lo.gamma_rl, 0.65)
        self.assertLessEqual(nm_hi.gamma_rl, 0.97)
        self.assertGreater(nm_hi.gamma_rl, nm_lo.gamma_rl + 0.10)

        # ACh gates WaveBus ENCODE vs RETRIEVE (default 0.5 -> neutral 1.0/1.0)
        bus_lo = HolographicWaveBus(n_blocks=64, n_ganglia=4, k_active=2)
        bus_hi = HolographicWaveBus(n_blocks=64, n_ganglia=4, k_active=2)
        pkt = torch.zeros((64, 4), dtype=torch.float32)
        pkt[:, 0] = 1.0
        bus_lo.step_cycle({"g0": pkt}, force_phase="ENCODE", ach_level=0.1)
        bus_hi.step_cycle({"g0": pkt}, force_phase="ENCODE", ach_level=0.95)
        self.assertGreater(float(bus_hi.field_fast.norm().item()), float(bus_lo.field_fast.norm().item()) * 2.0)
        flushed = bus_hi.flush_slow_on_ne(1.0)
        self.assertLess(flushed, float(bus_lo.field_slow.norm().item()))

        # Astrocyte shield stabilizes LR until NE unlocks it
        for _ in range(12):
            astro14.update_metaplasticity(ganglion_idx=0, activity=1.0, da_pos=0.9, ne_level=0.0)
        lr_locked = astro14.effective_lr_scale(0, ne_level=0.0)
        lr_unlocked = astro14.effective_lr_scale(0, ne_level=1.0)
        self.assertLess(lr_locked, 0.45)
        self.assertGreater(lr_unlocked, 0.90)

        # Autonomous NE reset on rule flip flushes slow field, OpAL*, astrocyte shield, & Yagishita trace
        w = DualMarmosetWorld(seed=1101, stage="D5", enable_rule_flips=True)
        w.agent_a.observe_door_unlock(step=1, door_color="blue", key_color="blue")
        w.brain_a.wave_bus.field_slow.fill_(1.0)
        w.brain_a.sleep.astro.m_astro.fill(0.85)
        for _ in range(8):
            w.brain_a.opal.update(0, 0.9, 1.0)
        slow_before = float(w.brain_a.wave_bus.field_slow.norm().item())
        go_before = float(w.brain_a.opal.go[0].item())
        rev = w.agent_a.observe_key_mismatch(step=5, door_color="blue", tried_key_color="blue")
        self.assertTrue(rev["revised"])
        self.assertTrue(rev["boundary_fired"])
        self.assertGreater(float(rev["ne_level"]), 0.75)  # type: ignore[arg-type]
        self.assertLess(float(w.brain_a.wave_bus.field_slow.norm().item()), slow_before * 0.45)
        self.assertLess(float(w.brain_a.opal.go[0].item()), go_before)
        self.assertLess(float(w.brain_a.sleep.astro.m_astro.mean()), 0.45)

    def test_p1_02_sf_gpi_epistemic_delta_t2_and_option_ring(self) -> None:
        sf = BeliefSuccessorFeatures(d_phi=32)
        self.assertEqual(sf.nbytes, 4096)  # exact 4 KiB M_SR

        phi_q = torch.zeros(32)
        phi_q[0] = 1.0
        phi_ans = torch.zeros(32)
        phi_ans[5] = 1.0
        phi_goal = torch.zeros(32)
        phi_goal[10] = 1.0
        w_goal = torch.zeros(32)
        w_goal[10] = 1.0

        # Train SF transition chain: query -> partner answer -> door unlock goal
        for _ in range(20):
            sf.td_update(phi_ans, phi_goal, r_imm=0.0, gamma_rl=0.92, w_drive=w_goal)
            sf.td_update(phi_goal, phi_goal, r_imm=1.0, gamma_rl=0.92, w_drive=w_goal)
        v_q = sf.value(phi_q, w_goal)
        v_ans = sf.value(phi_ans, w_goal)
        self.assertGreater(v_ans, v_q + 0.5)

        # Epistemic partner answer fires positive TD dopamine right at Delta_t = 2 Yagishita peak
        trace = YagishitaEligibilityTrace((4,), alpha_rise=0.25, alpha_slow=0.72)
        imp = torch.tensor([1.0, 0.0, 0.0, 0.0])
        e0 = float(trace.step(imp)[0].item())
        e1 = float(trace.step(torch.zeros(4))[0].item())
        e2 = float(trace.step(torch.zeros(4))[0].item())
        e3 = float(trace.step(torch.zeros(4))[0].item())
        self.assertEqual(e0, 0.0)
        self.assertAlmostEqual(e2, max(e1, e2, e3), places=3)
        self.assertGreater(e2, 0.40)  # hits ~0.46–0.47 peak
        td_ep = compute_vta_rpe(0.0, 0.0, v_curr=v_q, v_next=v_ans, gamma_rl=0.92)
        self.assertGreater(td_ep * e2, 0.15)

        # GPI selects highest-value belief branch
        best_k, best_v = sf.gpi_select({"unknown": phi_q, "known_key": phi_ans}, w_goal)
        self.assertEqual(best_k, "known_key")
        self.assertGreater(best_v, 0.5)

        # 4-slot OptionEligibilityRing (< 1 KiB) protects delayed command across non-option ticks
        ring = OptionEligibilityRing(max_slots=4, feat_dim=24, max_age=36)
        self.assertLess(ring.nbytes, 1024)
        ctx_cmd = torch.ones(24) * 0.25
        ring.open_option("DOOR_UNLOCK", step=10, ctx_feat=ctx_cmd, word_indices=[3, 7])
        ring.open_option("COOP_BARTER", step=11, ctx_feat=ctx_cmd, word_indices=[1])
        # Unrelated boundary leaves DOOR_UNLOCK protected
        self.assertEqual(len(ring.release_on_boundary("EPISTEMIC_ANSWER", step=15, da_rpe=0.8)), 0)
        self.assertEqual(ring.active_count(), 2)
        # Matching boundary releases discounted credit
        rel = ring.release_on_boundary("DOOR_UNLOCK", step=20, da_rpe=1.0, gamma_rl=0.92)
        self.assertEqual(len(rel), 1)
        self.assertEqual(rel[0]["dt"], 10)
        self.assertAlmostEqual(float(rel[0]["credit"]), 0.92 ** 10, places=5)
        self.assertEqual(ring.active_count(), 1)

    def test_p1_03_evb_bidirectional_swr_and_tag_selective_shy(self) -> None:
        holon = Holon(name="TestH", d_k=32, d_out=32)
        holon.attach_tap("dorsal_where", 32)
        sleep = HomeostaticSleepController(holon=holon, n_ganglia=12)

        # Tag-selective SHY leaves protected entries strictly bit-exact (<= 1e-12 drift)
        w = torch.randn((16, 16), dtype=torch.float64)
        mask = torch.zeros_like(w, dtype=torch.bool)
        mask[:4, :4] = True
        w_scaled, drift = tag_selective_shy_downscale(w, protected_mask=mask, m_astro_val=0.0, gamma_down=0.08)
        self.assertLessEqual(drift, 1e-12)
        self.assertLess(float(w_scaled[8:, 8:].norm().item()), float(w[8:, 8:].norm().item()))

        # High-gain reward transition -> REVERSE_SWR
        phi0, phi1, phi2 = torch.zeros(32), torch.zeros(32), torch.zeros(32)
        phi0[0], phi1[1], phi2[2] = 1.0, 1.0, 1.0
        w_goal = torch.zeros(32)
        w_goal[2] = 1.0
        sleep.record_transition(EpisodicTransition(1, "dorsal_where", phi0, 0, 0.0, phi1, 0.05))
        sleep.record_transition(EpisodicTransition(2, "dorsal_where", phi1, 0, 0.0, phi2, 0.15))
        sleep.record_transition(EpisodicTransition(3, "dorsal_where", phi2, 0, 1.0, phi2, 0.95))
        rec_rev = sleep.run_nrem_evb_replay(current_phi=phi0, w_drive=w_goal, max_sweeps=8, gamma_rl=0.90)
        self.assertTrue(rec_rev.accepted)
        self.assertEqual(rec_rev.extra["direction"], "REVERSE_SWR")
        self.assertLess(float(rec_rev.extra["td_err_after"]), float(rec_rev.extra["td_err_before"]))  # type: ignore[arg-type]

        # Low-gain exploratory ring -> FORWARD_SWR
        sleep.episodic_ring.clear()
        sleep.record_transition(EpisodicTransition(10, "dorsal_where", phi0, 1, 0.0, phi1, 0.02))
        sleep.record_transition(EpisodicTransition(11, "dorsal_where", phi1, 2, 0.0, phi2, 0.01))
        rec_fwd = sleep.run_nrem_evb_replay(current_phi=phi0, w_drive=w_goal, max_sweeps=8, gamma_rl=0.90)
        self.assertTrue(rec_fwd.accepted)
        self.assertEqual(rec_fwd.extra["direction"], "FORWARD_SWR")

    def test_p1_04_active_counterfactual_rem_four_guards(self) -> None:
        holon = Holon(name="RemH", d_k=32, d_out=32)
        holon.attach_tap("dorsal_where", 32)
        eye = torch.eye(32, dtype=torch.float64)
        holon.write_episode("dorsal_where", eye[0], eye[1], source_tag="SELF_PERCEPT", protect_anchor=True)
        sleep = HomeostaticSleepController(holon=holon, n_ganglia=12)

        gen = torch.Generator().manual_seed(77)
        # Valid normalized GHRR codebooks (32 blocks x 4 SU(2))
        cb_a = torch.randn((4, 32, 4), generator=gen, dtype=torch.float64)
        cb_a = cb_a / cb_a.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        cb_b = torch.randn((4, 32, 4), generator=gen, dtype=torch.float64)
        cb_b = cb_b / cb_b.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        good_comp = ghrr_bind(cb_a[1], cb_b[2])
        bad_comp = torch.randn((32, 4), generator=gen, dtype=torch.float64)
        bad_comp = bad_comp / bad_comp.norm(dim=-1, keepdim=True).clamp_min(1e-12)

        p_self_1 = EpisodicTransition(1, "dorsal_where", torch.zeros(32), 0, 0.2, torch.zeros(32), 0.2, source_tag="SELF_PERCEPT")
        p_self_2 = EpisodicTransition(2, "dorsal_where", torch.zeros(32), 1, 0.3, torch.zeros(32), 0.3, source_tag="SELF_PERCEPT")
        p_dream = EpisodicTransition(3, "dorsal_where", torch.zeros(32), 0, 0.0, torch.zeros(32), 0.0, source_tag="DREAM_SYNTHETIC")

        # Guard 1: reject non-SELF_PERCEPT parent (no dream-of-dream recursion)
        r1 = sleep.run_active_counterfactual_rem(
            "dorsal_where", p_dream, p_self_2, eye[4], eye[5], cb_a, cb_b, good_comp, glial_tension=0.10, ne_level=0.0
        )
        self.assertFalse(r1.accepted)
        self.assertEqual(r1.reason, "UNGROUNDED_PARENT_REJECTED")

        # Guard 2: reject when NE > 0
        r2 = sleep.run_active_counterfactual_rem(
            "dorsal_where", p_self_1, p_self_2, eye[4], eye[5], cb_a, cb_b, good_comp, glial_tension=0.10, ne_level=0.30
        )
        self.assertFalse(r2.accepted)
        self.assertEqual(r2.reason, "REM_REQUIRES_ZERO_NE")

        # Guard 3a: reject low Resonator cycle consistency
        r3a = sleep.run_active_counterfactual_rem(
            "dorsal_where", p_self_1, p_self_2, eye[4], eye[5], cb_a, cb_b, bad_comp, glial_tension=0.10, ne_level=0.0
        )
        self.assertFalse(r3a.accepted)
        self.assertEqual(r3a.reason, "CYCLE_CONSISTENCY_FAILED")

        # Guard 3b: reject high glial plausibility tension
        r3b = sleep.run_active_counterfactual_rem(
            "dorsal_where", p_self_1, p_self_2, eye[4], eye[5], cb_a, cb_b, good_comp, glial_tension=0.90, ne_level=0.0
        )
        self.assertFalse(r3b.accepted)
        self.assertEqual(r3b.reason, "GLIAL_IMPLAUSIBLE_CHIMERA")

        # Valid 1-hop counterfactual -> quarantined strictly as DREAM_SYNTHETIC, 0.0 anchor drift
        r_ok = sleep.run_active_counterfactual_rem(
            "dorsal_where", p_self_1, p_self_2, eye[4], eye[5], cb_a, cb_b, good_comp, glial_tension=0.12, ne_level=0.0
        )
        self.assertTrue(r_ok.accepted)
        self.assertEqual(r_ok.extra["source_tag"], "DREAM_SYNTHETIC")
        self.assertEqual(r_ok.extra["quarantine_status"], "QUARANTINED")
        self.assertEqual(r_ok.extra["max_anchor_drift"], 0.0)
        self.assertEqual(holon.quarantine_episodes[-1]["source_tag"], "DREAM_SYNTHETIC")

        # Guard 4: Pythagorean drift poisoning (repeated collinear deltas) rejected
        rejected_poison = False
        for k in range(10):
            rk = sleep.run_active_counterfactual_rem(
                "dorsal_where", p_self_1, p_self_2, eye[6 + k], eye[15], cb_a, cb_b, good_comp, glial_tension=0.10, ne_level=0.0
            )
            if not rk.accepted and rk.reason == "PYTHAGOREAN_DRIFT_POISON":
                rejected_poison = True
                break
        self.assertTrue(rejected_poison)

    def test_p1_05_s2_ipc_jfb_beats_frozen_backbone_and_shuffled_controls(self) -> None:
        # Default model param count & adapter FP16 footprint (~1.85 KiB)
        base_default = BinocularS2VisualCortex(use_fused_cuda=False, seed=41)
        self.assertIsNone(base_default.ipc_adapter)
        self.assertEqual(sum(p.numel() for p in base_default.parameters()), 5656)
        adapter = S2iPCJFBAdapter(d0=12, d1=15)
        self.assertLess(adapter.fp16_bytes, 2048)

        # Deterministic shifted-visual online adaptation benchmark (non-zero readout avoids Step-0 dead gradient)
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gen_data = torch.Generator(device=dev).manual_seed(2026)
        n_batches = 500 if dev.type == "cuda" else 120
        bs = 64 if dev.type == "cuda" else 24
        # Apply a fixed chromatic channel permutation shift so frozen features are stressed
        batches = []
        for _ in range(n_batches):
            el, er, gt, _, _, _ = generate_gpu_binocular_batch(
                bs, device=dev, generator=gen_data, size=24
            )
            el_s = el[..., [2, 0, 1]].contiguous()
            er_s = er[..., [2, 0, 1]].contiguous()
            batches.append((el_s, er_s, gt))

        eval_gen = torch.Generator(device=dev).manual_seed(9090)
        el_ev, er_ev, gt_ev, _, _, _ = generate_gpu_binocular_batch(
            512 if dev.type == "cuda" else 128, device=dev, generator=eval_gen, size=24
        )
        el_ev = el_ev[..., [2, 0, 1]].contiguous()
        er_ev = er_ev[..., [2, 0, 1]].contiguous()

        m_ipc = BinocularS2VisualCortex(use_fused_cuda=False, enable_ipc_jfb=True, seed=101).to(dev)
        with torch.no_grad():
            m_ipc.readout.weight.normal_(0.0, 0.08)
        m_frozen = BinocularS2VisualCortex(use_fused_cuda=False, enable_ipc_jfb=False, seed=101).to(dev)
        m_shuf = BinocularS2VisualCortex(use_fused_cuda=False, enable_ipc_jfb=True, seed=101).to(dev)
        m_frozen.load_state_dict({k: v for k, v in m_ipc.state_dict().items() if not k.startswith("ipc_adapter.")}, strict=True)
        m_shuf.load_state_dict(copy.deepcopy(m_ipc.state_dict()), strict=True)
        opt_frz = torch.optim.Adam(m_frozen.readout.parameters(), lr=4e-3)

        g_shuf = torch.Generator(device=dev).manual_seed(333)
        for el_b, er_b, gt_b in batches:
            m_ipc.online_ipc_jfb_step(el_b, er_b, gt_b, lr=0.40, lr_pred=0.05, beta_pc=0.01, ach_level=0.7)
            m_shuf.online_ipc_jfb_step(
                el_b, er_b, gt_b, lr=0.40, lr_pred=0.05, beta_pc=0.01, ach_level=0.7, shuffle_trace=True, generator=g_shuf
            )
            # FrozenBackboneReadoutOnly control with Adam readout (stronger than matched SGD)
            opt_frz.zero_grad()
            with torch.no_grad():
                feat_f = m_frozen(el_b, er_b)["feat"]
            loss_f = F.binary_cross_entropy_with_logits(m_frozen.readout(feat_f), gt_b)  # type: ignore[arg-type]
            loss_f.backward()
            opt_frz.step()

        def _eval_bce_acc(m: BinocularS2VisualCortex) -> tuple[float, float]:
            with torch.no_grad():
                lg = m(el_ev, er_ev)["logits"]
                bce = float(F.binary_cross_entropy_with_logits(lg, gt_ev).item())  # type: ignore[arg-type]
                acc = float(((torch.sigmoid(lg) >= 0.5).float() == (gt_ev >= 0.5).float()).float().mean().item())  # type: ignore[arg-type]
                return bce, acc

        bce_ipc, acc_ipc = _eval_bce_acc(m_ipc)
        bce_frz, acc_frz = _eval_bce_acc(m_frozen)
        bce_shf, acc_shf = _eval_bce_acc(m_shuf)
        print(
            f"[S2-iPC-JFB] ipc=({bce_ipc:.4f}, {acc_ipc*100:.2f}%) "
            f"frz_adam=({bce_frz:.4f}, {acc_frz*100:.2f}%) "
            f"shuf=({bce_shf:.4f}, {acc_shf*100:.2f}%)"
        )
        self.assertLess(bce_ipc, bce_frz, f"S2-iPC-JFB ({bce_ipc:.4f}) must beat FrozenBackbone+Adam ({bce_frz:.4f})")
        self.assertLess(bce_ipc, bce_shf, f"S2-iPC-JFB ({bce_ipc:.4f}) must beat TimeShuffledTrace ({bce_shf:.4f})")
        self.assertGreater(acc_ipc, acc_frz, f"S2-iPC-JFB acc ({acc_ipc:.4f}) must beat FrozenBackbone+Adam ({acc_frz:.4f})")
        self.assertGreater(acc_ipc, acc_shf, f"S2-iPC-JFB acc ({acc_ipc:.4f}) must beat TimeShuffledTrace ({acc_shf:.4f})")

    def test_p1_06_checkpoint_compat_and_world_integration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "checkpoint.json"
            w1 = DualMarmosetWorld(seed=1106, mode="autonomous", layout="4room", enable_rule_flips=True)
            w1.fast_train(24)
            w1.brain_a.neuromod.update(pred_err=0.6, value_now=0.8, drive_cost=0.2)
            w1.brain_a.sleep.astro.m_astro[0] = 0.72
            save_world_checkpoint(w1, ckpt_path)
            self.assertTrue(verify_checkpoint(ckpt_path)[0])

            w2 = DualMarmosetWorld(seed=1106, mode="autonomous", layout="4room", enable_rule_flips=True)
            load_world_checkpoint(w2, ckpt_path)
            self.assertAlmostEqual(w2.brain_a.neuromod.ach, w1.brain_a.neuromod.ach, places=5)
            self.assertAlmostEqual(float(w2.brain_a.sleep.astro.m_astro[0]), 0.72, places=5)

            # Backward-compatibility: strip neuromod & m_astro (simulating v2.9.0 checkpoint)
            env = json.loads(ckpt_path.read_text(encoding="utf-8"))
            env["payload"]["brain_a"].pop("neuromod", None)
            env["payload"]["brain_a"]["sleep"].pop("m_astro", None)
            from holofield.checkpoint import _canonical_sha256

            env["sha256"] = _canonical_sha256(env["payload"])
            legacy_path = Path(tmp) / "legacy.json"
            legacy_path.write_text(json.dumps(env), encoding="utf-8")
            w3 = DualMarmosetWorld(seed=1106, mode="autonomous", layout="4room", enable_rule_flips=True)
            load_world_checkpoint(w3, legacy_path)
            self.assertIn("neuromod", w3.brain_a.snapshot_telemetry())


if __name__ == "__main__":
    unittest.main()
