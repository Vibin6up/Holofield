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
"""Phase 3D tests: all 6 SpinorFlow physics, kernel, quantization & plasticity upgrades."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import torch

from holofield.checkpoint import load_world_checkpoint, save_world_checkpoint, verify_checkpoint
from holofield.connectome import MarmosetBrain
from holofield.cuda_kernels import (
    StaticCUDAGraphPhysicsRunner,
    compile_and_audit_sm86_kernels,
    su2_adaptive_fused_loops,
)
from holofield.growth import (
    apply_graduated_plasticity_step,
    birth_dual_gradmax_spinor,
    graduate_or_prune_immature_spinors,
)
from holofield.holosphere import SLOT_MATURE, Holosphere, HolosphereConfig
from holofield.marmoset_world import DualMarmosetWorld
from holofield.quantization import (
    activation_outlier_ratio,
    quantize_holosphere_w8a8,
    verify_agent_w8a8_parity,
)
from holofield.spinor_math import (
    glial_unit_ball_project,
    random_unit_sd,
    random_unit_su2,
    wk_stiffening_factor,
)


def _auroc(scores: list[float], labels: list[int]) -> float:
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / float(max(1, len(pos) * len(neg)))


class TestHolofieldPhase3DSpinorFlow(unittest.TestCase):
    def test_p3d_01_baoab_norm_tangent_orthogonality_and_k2x_extrapolation(self) -> None:
        for manifold, dim, ceil in (("s2", 3, math.sqrt(3.0)), ("su2", 4, 2.0)):
            cfg = HolosphereConfig(
                manifold=manifold,
                n_content=16,
                n_status=8,
                n_dormant=4,
                sphere_dim=dim,
                fan_in=6,
                dt=0.1,
                gamma=0.25,
                lambda_anc=0.85,
                j_scale=0.18,
                integrator="baoab",
                baoab_mu=6.0,
                baoab_alpha=2.2,
                baoab_coriolis=0.25,
                use_glial_projection=True,
                wk_kappa=0.12,
                dtype=torch.float32,
            )
            hs = Holosphere(cfg, seed=17)
            gen = torch.Generator().manual_seed(17)
            anc = hs.sample_initial_state(batch_shape=(4,), generator=gen)
            s = hs.sample_initial_state(batch_shape=(4,), generator=gen)
            v = torch.zeros((*s.shape[:-1], 3), dtype=s.dtype)

            eq_hist: list[float] = []
            fp_hist: list[float] = []
            # Run K=8 and then extrapolate to K=2x (16..24) checking decay & sphere invariants
            for k in range(24):
                s, v, _, eq_t, fp_t = hs.step_baoab(s, v, anc, include_fiber=False)
                norm_err = float((s.norm(dim=-1) - 1.0).abs().max().item())
                self.assertLess(norm_err, 1e-5, f"{manifold} tick {k}: norm_err={norm_err}")
                if manifold == "s2":
                    orth_err = float((s * v).sum(dim=-1).abs().max().item())
                    self.assertLess(orth_err, 1e-5, f"S^2 tick {k}: |s.v|={orth_err}")
                self.assertLessEqual(activation_outlier_ratio(s), ceil + 1e-4)
                eq_hist.append(float(eq_t.item()))
                fp_hist.append(float(fp_t.item()))

            # Depth extrapolation (K=2x): doubling physics ticks decays both fp_loss and eq_loss
            self.assertLess(fp_hist[15], fp_hist[7], f"{manifold} fp_loss did not decay from K=8 to K=16")
            self.assertLess(eq_hist[15], eq_hist[7], f"{manifold} eq_loss did not decay from K=8 to K=16")
            self.assertLess(fp_hist[23], fp_hist[15])
            self.assertLess(eq_hist[23], eq_hist[15])

    def test_p3d_02_baoab_lyapunov_kick_contraction_and_determinism(self) -> None:
        cfg = HolosphereConfig(
            manifold="su2",
            n_content=16,
            n_status=8,
            n_dormant=0,
            dt=0.1,
            lambda_anc=0.90,
            j_scale=0.15,
            integrator="baoab",
            baoab_mu=6.0,
            baoab_alpha=2.2,
            use_glial_projection=True,
            wk_kappa=0.12,
            dtype=torch.float32,
        )
        hs = Holosphere(cfg, seed=29)
        gen = torch.Generator().manual_seed(29)
        anc = hs.sample_initial_state(batch_shape=(2,), generator=gen)

        s_ref, _, _ = hs.run_loops(anc, steps=16, include_fiber=False, no_grad_loops=True)
        # Determinism check: 0.0 variance across repeated inference
        s_det, _, _ = hs.run_loops(anc, steps=16, include_fiber=False, no_grad_loops=True)
        self.assertEqual(float((s_ref - s_det).abs().max().item()), 0.0)

        # Perturb settled spins by sigma = 0.25 and verify negative Lyapunov exponent (kick recovery)
        noise = torch.randn(s_ref.shape, generator=gen, dtype=s_ref.dtype) * 0.25
        s_kick = s_ref + noise
        s_kick = s_kick / s_kick.norm(dim=-1, keepdim=True)
        d0 = float((s_kick - s_ref).norm(dim=-1).mean().item())
        self.assertGreater(d0, 0.15)

        extra = 12
        s_rec, _, _ = hs.run_loops(anc, initial_state=s_kick, steps=extra, include_fiber=False, no_grad_loops=True)
        d1 = float((s_rec - s_ref).norm(dim=-1).mean().item())
        lam_l = math.log(max(d1, 1e-12) / max(d0, 1e-12)) / float(extra)
        self.assertLess(d1, d0)
        self.assertLess(lam_l, 0.0)

    def test_p3d_03_glial_unit_ball_and_ood_contradiction_sensor(self) -> None:
        # Extreme raw field must project strictly inside the open unit ball with zero LayerNorm
        h_big = torch.tensor([[1e4, -2e4, 5e3], [0.0, 0.0, 0.0]], dtype=torch.float32)
        h_eff, tension = glial_unit_ball_project(h_big)
        self.assertLess(float(h_eff.norm(dim=-1).max().item()), 1.0)
        self.assertGreater(float(tension.item()), 1e3)

        # Two-sided Glial Tension OOD separation on clean vs contradictory anchors
        cfg = HolosphereConfig(
            manifold="s2",
            n_content=16,
            n_status=8,
            n_dormant=0,
            use_glial_projection=True,
            wk_kappa=0.12,
            integrator="baoab",
            dtype=torch.float32,
        )
        hs = Holosphere(cfg, seed=31)
        gen = torch.Generator().manual_seed(31)
        clean_tens: list[float] = []
        ood_tens: list[float] = []
        for i in range(24):
            anc_clean = random_unit_sd((24,), dim=3, generator=gen, dtype=torch.float32)
            hs.step(hs.state, anc_clean)
            clean_tens.append(hs.last_glial_tension)

            anc_ood = anc_clean * (5.0 if i % 2 == 0 else 0.05)
            hs.step(hs.state, anc_ood)
            ood_tens.append(hs.last_glial_tension)

        mu_clean = sum(clean_tens) / len(clean_tens)
        scores = [abs(t - mu_clean) for t in clean_tens + ood_tens]
        labels = [0] * len(clean_tens) + [1] * len(ood_tens)
        self.assertGreaterEqual(_auroc(scores, labels), 0.95)

        # MarmosetBrain exposes live glial_ood_score and DualHemisphereController reacts to OOD spikes
        br = MarmosetBrain(name="GlialCheck", layer=2, seed=7)
        self.assertEqual(br.integrator, "baoab")
        self.assertTrue(br.use_glial)
        br.step_brain()
        self.assertGreater(br.mean_glial_tension, 0.0)
        snap = br.snapshot_telemetry()
        self.assertIn("mean_glial_tension", snap)
        self.assertIn("glial_ood_score", snap)
        self.assertIn("glial_tension", snap["ganglia"][0])

        pfc_s = br.ganglia["granular_pfc_planner"].state
        soc_s = br.ganglia["social_other_tracker"].state
        from holofield.hemispheres import DualHemisphereController

        h_clean = DualHemisphereController()
        h_ood = DualHemisphereController()
        r_clean = h_clean.step_callosal_bridge(pfc_s, soc_s, cb_err=0.1, mean_uncertainty=0.2, glial_ood_score=0.0)
        r_ood = h_ood.step_callosal_bridge(pfc_s, soc_s, cb_err=0.1, mean_uncertainty=0.2, glial_ood_score=1.2)
        self.assertLess(r_ood["alpha_logic"], r_clean["alpha_logic"])

    def test_p3d_04_wk_nonlinear_stiffening_zero_params(self) -> None:
        cfg_off = HolosphereConfig(manifold="su2", n_content=12, n_status=4, n_dormant=0, wk_kappa=0.0, dtype=torch.float32)
        cfg_on = HolosphereConfig(manifold="su2", n_content=12, n_status=4, n_dormant=0, wk_kappa=0.12, dtype=torch.float32)
        hs_off = Holosphere(cfg_off, seed=41)
        hs_on = Holosphere(cfg_on, seed=41)
        p_off = sum(p.numel() for p in hs_off.parameters())
        p_on = sum(p.numel() for p in hs_on.parameters())
        self.assertEqual(p_off, p_on)

        # Uniform aligned spins have E_def = 0 -> g_wk = 1.0
        q_uni = torch.zeros((16, 4), dtype=torch.float32)
        q_uni[:, 0] = 1.0
        g_uni, e_uni = wk_stiffening_factor(q_uni, hs_on.src_idx, active_mask=hs_on.active_mask, kappa=0.12)
        self.assertAlmostEqual(float(e_uni.item()), 0.0, places=6)
        self.assertAlmostEqual(float(g_uni.item()), 1.0, places=6)

        # Random deformed spins have E_def > 0 -> g_wk > 1.0
        gen = torch.Generator().manual_seed(42)
        q_def = random_unit_su2((16,), generator=gen, dtype=torch.float32)
        g_def, e_def = wk_stiffening_factor(q_def, hs_on.src_idx, active_mask=hs_on.active_mask, kappa=0.12)
        self.assertGreater(float(e_def.item()), 0.5)
        self.assertGreater(float(g_def.item()), 1.05)

        q_next, _ = hs_on.step(q_def, q_uni, include_fiber=False)
        self.assertLess(float((q_next.norm(dim=-1) - 1.0).abs().max().item()), 1e-5)
        self.assertGreater(hs_on.last_wk_gain, 1.05)

    def test_p3d_05_sm86_zero_spill_adaptive_k_and_cuda_graph(self) -> None:
        audit = compile_and_audit_sm86_kernels("sm_86")
        if audit.get("available"):
            self.assertTrue(audit.get("compiled"), f"SM_86 compile failed: {audit.get('reason')}")
            self.assertTrue(audit.get("zero_spill"), f"Register spill detected: {audit.get('kernels')}")
            for kname in (
                "su2_cayley_holosphere_fused_kernel",
                "su2_ghrr_bind_decay_kernel",
                "su2_adaptive_clear_flags_kernel",
                "su2_adaptive_tick_kernel",
                "su2_adaptive_fused_loops_kernel",
            ):
                self.assertIn(kname, audit["kernels"])
                self.assertEqual(audit["kernels"][kname]["spill_stores_bytes"], 0)
                self.assertEqual(audit["kernels"][kname]["spill_loads_bytes"], 0)

        cfg = HolosphereConfig(manifold="su2", n_content=16, n_status=8, n_dormant=4, fan_in=6, dtype=torch.float32)
        hs = Holosphere(cfg, seed=55)
        gen = torch.Generator().manual_seed(55)
        b_sz = 16
        anc = random_unit_su2((b_sz, hs.cfg.n_max), generator=gen, dtype=torch.float32)
        # Half batch starts already converged (should halt early), half perturbed (runs more ticks)
        noise = torch.randn(anc.shape, generator=gen, dtype=torch.float32) * 0.45
        state_in = anc.clone()
        state_in[b_sz // 2 :] = state_in[b_sz // 2 :] + noise[b_sz // 2 :]
        state_in = state_in / state_in.norm(dim=-1, keepdim=True)

        # Pure-PyTorch reference Adaptive K check (always runs on CPU or GPU)
        out_ref, steps_ref = su2_adaptive_fused_loops(
            state_in, anc, hs.src_idx, hs.j_sparse.detach(), hs.active_mask, hs.omega_vec[:, 2],
            max_steps=16, dt=0.1, gamma=0.25, lambda_anc=0.85, j_scale=0.18,
            wk_kappa=0.12, fp_tol=1e-4, use_glial=True, use_baoab=True, include_fiber=False, force_ref=True,
        )
        self.assertLess(int(steps_ref[: b_sz // 2].max().item()), 16)
        self.assertLess(float((out_ref.norm(dim=-1) - 1.0).abs().max().item()), 1e-5)

        if torch.cuda.is_available():
            dev = torch.device("cuda")
            out_cuda, steps_cuda = su2_adaptive_fused_loops(
                state_in.to(dev), anc.to(dev), hs.src_idx.to(dev), hs.j_sparse.detach().to(dev),
                hs.active_mask.to(dev), hs.omega_vec[:, 2].to(dev),
                max_steps=16, dt=0.1, gamma=0.25, lambda_anc=0.85, j_scale=0.18,
                wk_kappa=0.12, fp_tol=1e-4, use_glial=True, use_baoab=True, include_fiber=False,
            )
            diff_fused = float((out_cuda.cpu() - out_ref).abs().max().item())
            self.assertLess(diff_fused, 1e-4, f"CUDA fused vs ref diff={diff_fused}")
            self.assertEqual(steps_cuda.cpu().tolist(), steps_ref.tolist())

            runner = StaticCUDAGraphPhysicsRunner(
                batch_size=b_sz,
                src_idx=hs.src_idx,
                j_sparse=hs.j_sparse.detach(),
                active_mask=hs.active_mask,
                omega_z=hs.omega_vec[:, 2],
                max_steps=16,
                dt=0.1,
                gamma=0.25,
                lambda_anc=0.85,
                j_scale=0.18,
                wk_kappa=0.12,
                fp_tol=1e-4,
                use_glial=True,
                use_baoab=True,
                include_fiber=False,
                device="cuda",
            )
            self.assertTrue(runner.graphed)
            out_g, steps_g = runner.run(state_in, anc)
            diff_graph = float((out_g.cpu() - out_ref).abs().max().item())
            self.assertLess(diff_graph, 1e-4, f"CUDA Graph vs ref diff={diff_graph}")
            self.assertEqual(steps_g.cpu().tolist(), steps_ref.tolist())

    def test_p3d_06_w8a8_int8_lossless_quantization(self) -> None:
        for manifold, dim in (("s2", 3), ("su2", 4)):
            cfg = HolosphereConfig(
                manifold=manifold,
                n_content=20,
                n_status=8,
                n_dormant=4,
                sphere_dim=dim,
                integrator="baoab",
                use_glial_projection=True,
                wk_kappa=0.12,
                dtype=torch.float32,
            )
            hs = Holosphere(cfg, seed=71)
            gen = torch.Generator().manual_seed(71)
            anc = hs.sample_initial_state(batch_shape=(8,), generator=gen)
            settled, _, _ = hs.run_loops(anc, steps=10, include_fiber=False, no_grad_loops=True)
            rep = quantize_holosphere_w8a8(hs, settled)
            self.assertLess(rep["mean_abs_err"], 0.01)
            self.assertLess(rep["max_abs_err"], 0.02)
            self.assertGreater(rep["cosine_sim"], 0.9995)
            self.assertLessEqual(rep["outlier_ratio"], rep["theoretical_ceiling"] + 1e-4)
            self.assertGreater(rep["compression_ratio"], 3.5)

        world = DualMarmosetWorld(seed=73)
        for _ in range(10):
            world.step()
        gen_c = torch.Generator().manual_seed(74)
        ctxs = [torch.randn((24,), generator=gen_c, dtype=torch.float32) * 0.4 for _ in range(256)]
        nfs = [torch.randn((16,), generator=gen_c, dtype=torch.float32) * 0.4 for _ in range(256)]
        # Make sure agent has non-zero grounded weights so Top-1 test is meaningful
        world.agent_a.w_vocal = torch.randn_like(world.agent_a.w_vocal, generator=gen_c) * 1.2
        parity = verify_agent_w8a8_parity(world.agent_a, ctxs, nfs)
        self.assertLess(parity["top1_drift_pp"], 0.5, f"W8A8 vocal drift too high: {parity}")

    def test_p3d_07_trap5_graduated_spinor_fresh_peak_plasticity_and_checkpoint(self) -> None:
        cfg = HolosphereConfig(manifold="su2", n_content=12, n_status=4, n_dormant=4, dtype=torch.float32)
        hs = Holosphere(cfg, seed=81)
        bytes_before = hs.core_bytes

        birth = birth_dual_gradmax_spinor(hs)
        self.assertTrue(birth["woken"])
        slot = int(birth["slot"])
        with torch.no_grad():
            hs.slot_age[slot] = 5.0
            hs.nmda_survival[slot] = 0.90
        grad_res = graduate_or_prune_immature_spinors(hs, da_credit=0.0, peak_boost=1.5)
        self.assertIn(slot, grad_res["graduated"])
        self.assertEqual(int(hs.slot_state[slot].item()), SLOT_MATURE)
        self.assertAlmostEqual(float(hs.grad_plasticity_boost[slot].item()), 1.5, places=5)
        self.assertEqual(hs.core_bytes, bytes_before)

        # Newly graduated slot must update >= 2.0x faster than mature baseline slots on step 1
        j_before = hs.j_sparse.detach().clone()
        grad_j = torch.ones_like(hs.j_sparse) * 0.1
        stats = apply_graduated_plasticity_step(hs, grad_j, base_eta=0.05, decay=0.80)
        delta_new = float((hs.j_sparse[slot] - j_before[slot]).abs().mean().item())
        delta_old = float((hs.j_sparse[0] - j_before[0]).abs().mean().item())
        self.assertGreaterEqual(delta_new / max(1e-12, delta_old), 2.4)
        self.assertLess(stats["mean_boost"], 1.5 / hs.cfg.n_max + 1e-6)
        # Boost decays smoothly toward zero
        boost_after_1 = float(hs.grad_plasticity_boost[slot].item())
        apply_graduated_plasticity_step(hs, grad_j, base_eta=0.05, decay=0.80)
        self.assertLess(float(hs.grad_plasticity_boost[slot].item()), boost_after_1)

        # Checkpoint round-trip preserves velocity & grad_plasticity_boost AND loads legacy checkpoints
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "ckpt.json"
            world = DualMarmosetWorld(seed=82)
            world.step()
            pfc = world.brain_a.ganglia["granular_pfc_planner"]
            pfc.grad_plasticity_boost[0] = 1.25
            world.brain_a.ganglia["vocal_text_production"].velocity[0, 1] = 0.37
            save_world_checkpoint(world, ckpt)
            ok, msg = verify_checkpoint(ckpt)
            self.assertTrue(ok, msg)

            world2 = DualMarmosetWorld(seed=99)
            load_world_checkpoint(world2, ckpt)
            self.assertAlmostEqual(
                float(world2.brain_a.ganglia["granular_pfc_planner"].grad_plasticity_boost[0].item()),
                1.25,
                places=5,
            )
            self.assertAlmostEqual(
                float(world2.brain_a.ganglia["vocal_text_production"].velocity[0, 1].item()),
                0.37,
                places=5,
            )

            # Simulate legacy pre-3D checkpoint missing velocity & grad_plasticity_boost keys
            env = json.loads(ckpt.read_text(encoding="utf-8"))
            for gdata in env["payload"]["brain_a"]["ganglia"].values():
                gdata.pop("velocity", None)
                gdata.pop("grad_plasticity_boost", None)
            import hashlib

            canonical = json.dumps(env["payload"], sort_keys=True, separators=(",", ":")).encode("utf-8")
            env["sha256"] = hashlib.sha256(canonical).hexdigest()
            legacy_ckpt = Path(tmp) / "legacy.json"
            legacy_ckpt.write_text(json.dumps(env), encoding="utf-8")
            world3 = DualMarmosetWorld(seed=100)
            load_world_checkpoint(world3, legacy_ckpt)
            self.assertEqual(
                float(world3.brain_a.ganglia["vocal_text_production"].velocity.abs().max().item()),
                0.0,
            )

    def test_p3d_08_parallel_vs_sequential_o1_equivalence(self) -> None:
        for manifold, dim in (("s2", 3), ("su2", 4)):
            cfg = HolosphereConfig(
                manifold=manifold,
                n_content=16,
                n_status=8,
                n_dormant=4,
                sphere_dim=dim,
                integrator="baoab",
                use_glial_projection=True,
                wk_kappa=0.12,
                dtype=torch.float32,
            )
            hs = Holosphere(cfg, seed=93)
            gen = torch.Generator().manual_seed(93)
            seq_len = 64
            anchors = torch.stack(
                [hs.sample_initial_state(batch_shape=(), generator=gen) for _ in range(seq_len)],
                dim=0,
            )  # (T, N, D)

            states_par, ro_par = hs.run_sequence_parallel(anchors, k_inner=4, streaming_beta=0.15, include_fiber=True)
            s_seq = None
            states_seq_list = []
            ro_seq_list = []
            for t in range(seq_len):
                s_seq, r_t = hs.step_sequence_o1(anchors[t], prev_state=s_seq, k_inner=4, streaming_beta=0.15, include_fiber=True)
                states_seq_list.append(s_seq)
                ro_seq_list.append(r_t)
            states_seq = torch.stack(states_seq_list, dim=0)
            ro_seq = torch.stack(ro_seq_list, dim=0)

            self.assertLess(float((states_par - states_seq).abs().max().item()), 1e-5)
            self.assertLess(float((ro_par - ro_seq).abs().max().item()), 1e-4)

            if torch.cuda.is_available():
                hs_cuda = Holosphere(cfg, seed=93).to("cuda")
                st_c, ro_c = hs_cuda.run_sequence_parallel(anchors.to("cuda"), k_inner=4, streaming_beta=0.15, include_fiber=True)
                self.assertLess(float((st_c.cpu() - states_seq).abs().max().item()), 1e-4)
                self.assertLess(float((ro_c.cpu() - ro_seq).abs().max().item()), 1e-4)

    def test_p3d_09_live_world_zero_autograd_graph_leak_and_bounded_history(self) -> None:
        from holofield.marmoset_world import _process_rss_mib

        world = DualMarmosetWorld(seed=3409, layout="4room")
        for _ in range(100):
            world.step()
        rss_100 = _process_rss_mib()
        for _ in range(300):
            world.step()
        rss_400 = _process_rss_mib()

        for br in (world.brain_a, world.brain_b):
            for gname, g in br.ganglia.items():
                self.assertFalse(g.state.requires_grad, f"{br.name}.{gname}.state retained grad")
                self.assertFalse(g.velocity.requires_grad, f"{br.name}.{gname}.velocity retained grad")
        for ag in (world.agent_a, world.agent_b):
            self.assertFalse(ag.w_vocal.requires_grad)
            self.assertFalse(ag.w_neural_vocal.requires_grad)
            self.assertFalse(ag.w_cb.requires_grad)
            self.assertFalse(ag.last_neural_feat.requires_grad)

        self.assertLessEqual(len(world.history), 256)
        self.assertLessEqual(len(world.dialogue_log), 1000)
        self.assertLessEqual(len(world.channel.transcript), 1000)
        self.assertLessEqual(len(world.channel.turn_ctrl.history), 1000)
        self.assertLess(rss_400 - rss_100, 25.0, f"RSS grew too fast: {rss_100:.1f} -> {rss_400:.1f} MiB")


if __name__ == "__main__":
    unittest.main()
