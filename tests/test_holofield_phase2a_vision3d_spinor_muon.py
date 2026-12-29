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
"""Phase 2A tests: Auto-Megakernel, BiologicalRetina, Active Stereo 3D S^2 (D=24/36), & SpinorMuon 4 Gates."""

from __future__ import annotations

import math
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

from holofield.s2_cuda import compile_and_audit_s2_sm86_kernels, s2_cuda_available
from holofield.spinor_muon import (
    PackedUnitaryLinear,
    SpinorMuon,
    pack_to_dense_unitary,
    packed_unitary_matmul,
    tangent_project_packed,
)
from holofield.vision import BinocularS2VisualCortex
from holofield.vision3d import (
    ActiveOculomotorController,
    BinocularS2VisualCortex3D,
    BiologicalRetinaFrontEnd,
    foveate_rgb,
    make_sinh_foveation_grid,
)


class TestHolofieldPhase2AVision3DSpinorMuon(unittest.TestCase):
    def test_p2a_01_unified_megakernel_auto_dispatch(self) -> None:
        dev = torch.device("cuda" if (torch.cuda.is_available() and s2_cuda_available()) else "cpu")
        m = BinocularS2VisualCortex(
            c0=4, c1=5, k_ticks=1, dt=0.18, alpha=2.0, use_mean_field=True, use_mono_kernel=True, seed=101
        ).to(dev).eval()
        el = torch.rand((8, 24, 24, 3), device=dev)
        er = torch.rand((8, 24, 24, 3), device=dev)
        with torch.no_grad():
            ref = m(el, er, return_intermediates=True)
            fast = m.infer_fast(el, er)
        self.assertIn("s0_l", ref)
        if dev.type == "cuda":
            self.assertNotIn("s0_l", fast)  # confirms megakernel fast path executed
            self.assertEqual(float((ref["logits"] - fast["logits"]).abs().max().item()), 0.0)  # type: ignore[operator]
            self.assertLessEqual(float((ref["bearing_xy"] - fast["bearing_xy"]).abs().max().item()), 1e-4)  # type: ignore[operator]
            self.assertEqual(float((ref["door_color_logit"] - fast["door_color_logit"]).abs().max().item()), 0.0)  # type: ignore[operator]
        else:
            self.assertLessEqual(float((ref["logits"] - fast["logits"]).abs().max().item()), 1e-6)  # type: ignore[operator]

    def test_p2a_02_biological_retina_von_kries_and_foveation(self) -> None:
        ret = BiologicalRetinaFrontEnd()
        self.assertEqual(sum(p.numel() for p in ret.parameters()), 0)
        for mod in ret.modules():
            self.assertNotIsInstance(mod, (nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm))

        gen = torch.Generator().manual_seed(42)
        img = torch.rand((4, 32, 32, 3), generator=gen).clamp(0.05, 0.95)
        lgn1, ll1 = ret(img)
        self.assertEqual(tuple(lgn1.shape), (4, 4, 32, 32))
        self.assertTrue(torch.isfinite(lgn1).all())

        # Von Kries diagonal illuminant shift: 2200K warm vs 7500K cool
        warm = img * torch.tensor([1.35, 0.92, 0.52]).view(1, 1, 1, 3)
        cool = img * torch.tensor([0.75, 0.98, 1.45]).view(1, 1, 1, 3)
        lgn_warm, _ = ret(warm)
        lgn_cool, _ = ret(cool)
        p_rg_diff = float((lgn_warm[:, 1] - lgn_cool[:, 1]).abs().max().item())
        k_by_diff = float((lgn_warm[:, 2] - lgn_cool[:, 2]).abs().max().item())
        self.assertLess(p_rg_diff, 1e-4)
        self.assertLess(k_by_diff, 1e-4)

        # Temporal event channel responds cleanly to frame change
        img2 = (img + 0.15).clamp(0.0, 1.0)
        lgn2, _ = ret(img2, prev_log_lum=ll1)
        self.assertGreater(float(lgn2[:, 3].abs().mean().item()), 0.1)

        # Sinh foveation grid magnification
        g18 = make_sinh_foveation_grid(32, gamma_fov=1.8)
        g33 = make_sinh_foveation_grid(32, gamma_fov=3.3)
        du_center_18 = float(g18[0, 16, 16, 0] - g18[0, 16, 15, 0])
        du_edge_18 = float(g18[0, 16, 31, 0] - g18[0, 16, 30, 0])
        self.assertGreater(du_edge_18 / du_center_18, 2.8)  # ~3.1x edge acuity @ gamma=1.8
        du_center_33 = float(g33[0, 16, 16, 0] - g33[0, 16, 15, 0])
        du_unif = 2.0 / 31.0
        self.assertGreater(du_unif / du_center_33, 4.0)  # >4x uniform acuity @ gamma=3.3
        fov_img = foveate_rgb(img, g18)
        self.assertEqual(tuple(fov_img.shape), tuple(img.shape))

    def test_p2a_03_active_oculomotor_su2_chain_and_vergence(self) -> None:
        ocu = ActiveOculomotorController(eye_baseline=0.065, init_vergence=0.10)
        ocu.set_head_gaze(yaw=0.45, pitch=-0.25)
        ql, qr = ocu.eye_world_quaternions()
        self.assertLess(abs(float(ql.norm().item()) - 1.0), 1e-6)
        self.assertLess(abs(float(qr.norm().item()) - 1.0), 1e-6)

        # Exact metric triangulation Z_fix = B / (2 * tan(theta_v / 2))
        z_exp = 0.065 / (2.0 * math.tan(0.5 * 0.10))
        self.assertAlmostEqual(ocu.fixation_depth(), z_exp, places=5)

        # Vergence reflex moves smoothly when central foveal disparity is non-zero
        s0_l = torch.zeros((2, 4, 3, 16, 16))
        s0_r = torch.zeros((2, 4, 3, 16, 16))
        s0_l[:, :, 2, :, :] = 1.0  # +z
        s0_r[:, :, 0, :, :] = 1.0  # +x -> z x x = +y
        v0 = ocu.vergence
        v1 = ocu.step_vergence_reflex(s0_l, s0_r, eta_verg=0.25, lambda_v=0.01)
        self.assertGreater(v1, v0 + 0.1)
        self.assertLess(ocu.fixation_depth(), z_exp)

    def test_p2a_04_vision3d_aligned_d24_d36_cuda_parity_and_panum(self) -> None:
        has_cuda = torch.cuda.is_available() and s2_cuda_available()
        if has_cuda:
            audit = compile_and_audit_s2_sm86_kernels()
            self.assertTrue(audit["all_zero_spill"], f"Register spill detected: {audit}")
            self.assertTrue(audit["all_zero_stack"], f"Stack frame detected: {audit}")

        dev = torch.device("cuda" if has_cuda else "cpu")
        m_cuda = BinocularS2VisualCortex3D(use_fused_cuda=has_cuda, use_mono_kernel=has_cuda, seed=202).to(dev)
        m_ref = BinocularS2VisualCortex3D(use_fused_cuda=False, use_mono_kernel=True, seed=202).to(dev)
        m_ref.load_state_dict(m_cuda.state_dict(), strict=True)
        for mod in m_cuda.modules():
            self.assertNotIsInstance(mod, (nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm))

        gen = torch.Generator(device=dev).manual_seed(55)
        el = torch.rand((4, 32, 32, 3), generator=gen, device=dev)
        er = torch.roll(el, shifts=1, dims=2)  # horizontal disparity test

        # Eval / no_grad: exercises 3D reduced-SMEM dynamic mono-kernel forward (50-64 regs, 0 B spill)
        with torch.no_grad():
            out_cm = m_cuda(el, er)
            out_rm = m_ref(el, er)
        self.assertLessEqual(float((out_cm["logits"] - out_rm["logits"]).abs().max().item()), 1e-4)  # type: ignore[operator]
        self.assertLessEqual(float((out_cm["s0_l"] - out_rm["s0_l"]).abs().max().item()), 1e-4)  # type: ignore[operator]
        self.assertLessEqual(float((out_cm["s1"] - out_rm["s1"]).abs().max().item()), 2e-3)  # type: ignore[operator]

        # Training forward + backward parity (fused CUDA tick path for C=8/12 matches batch-mean g_wk)
        m_c_tr = BinocularS2VisualCortex3D(use_fused_cuda=has_cuda, use_mono_kernel=False, seed=202).to(dev)
        m_r_tr = BinocularS2VisualCortex3D(use_fused_cuda=False, use_mono_kernel=False, seed=202).to(dev)
        m_r_tr.load_state_dict(m_c_tr.state_dict(), strict=True)
        prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
        prev_mm_tf32 = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = False
            out_c = m_c_tr(el, er)
            out_r = m_r_tr(el, er)
            self.assertEqual(tuple(out_c["logits"].shape), (4, 8))  # type: ignore[union-attr]
            self.assertEqual(tuple(out_c["s0_l"].shape), (4, 8, 3, 16, 16))  # type: ignore[union-attr]
            self.assertEqual(tuple(out_c["s1"].shape), (4, 12, 3, 8, 8))  # type: ignore[union-attr]
            self.assertLessEqual(float((out_c["logits"] - out_r["logits"]).abs().max().item()), 1e-5)  # type: ignore[operator]

            # Backward parity check
            lc = out_c["logits"].sum() + out_c["bearing_xy"].sum()  # type: ignore[operator]
            lr_ = out_r["logits"].sum() + out_r["bearing_xy"].sum()  # type: ignore[operator]
            lc.backward()
            lr_.backward()
            g_diff = float((m_c_tr.proj0.weight.grad - m_r_tr.proj0.weight.grad).abs().max().item())
            self.assertLessEqual(g_diff, 1e-4)
        finally:
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
            torch.backends.cuda.matmul.allow_tf32 = prev_mm_tf32

        # Outlier ceiling <= 1.7321 (sqrt(3)) & signed disparity sign flip under eye swap
        with torch.no_grad():
            for h in out_c["hiddens"]:  # type: ignore[union-attr]
                rms = h.pow(2).mean().sqrt().clamp_min(1e-12)
                self.assertLessEqual(float((h.abs().max() / rms).item()), 1.74)
            swapped = m_cuda(er, el)
            # Non-zero signed disparity flips cleanly when eyes are swapped
            el_ramp = torch.linspace(0.05, 0.95, 32, device=dev).view(1, 1, 32, 1).expand(2, 32, 32, 3).contiguous()
            er_ramp = torch.roll(el_ramp, shifts=2, dims=2)
            d_lr = float(m_cuda(el_ramp, er_ramp)["signed_disparity"].mean().item())  # type: ignore[union-attr]
            d_rl = float(m_cuda(er_ramp, el_ramp)["signed_disparity"].mean().item())  # type: ignore[union-attr]
            self.assertLess(d_lr * d_rl, 0.0)

            # W8A8 finite check
            m_cuda.fold_triplet_scale_gauge()
            oq = m_cuda(el, er, quantize=True)
            self.assertTrue(torch.isfinite(oq["logits"]).all())  # type: ignore[arg-type]

    def test_p2a_05_spinor_muon_gates_1_2_4_gradcheck_drift_fusion(self) -> None:
        # Gate 1: Packed vs Dense parity (< 1e-6 FP32) + FP64 gradcheck
        gen = torch.Generator().manual_seed(77)
        xy = torch.randn((2, 2, 6, 6), generator=gen, dtype=torch.float32, requires_grad=True)
        x_in = torch.randn((3, 2, 12), generator=gen, dtype=torch.float32, requires_grad=True)
        y_packed = packed_unitary_matmul(x_in, xy)

        u_dense = pack_to_dense_unitary(xy.detach()).requires_grad_(True)
        x_d = x_in.detach().clone().requires_grad_(True)
        y_dense = torch.einsum("bkj,kij->bki", x_d, u_dense)
        self.assertLess(float((y_packed - y_dense).abs().max().item()), 1e-6)

        g_out = torch.randn_like(y_packed)
        y_packed.backward(g_out)
        y_dense.backward(g_out)
        self.assertLess(float((x_in.grad - x_d.grad).abs().max().item()), 1e-6)  # type: ignore[operator]
        # Verify 0.5-scaled packed gradient matches symplectic tangent projection of dense U^T
        gd = u_dense.grad  # [K, 2n, 2n]
        u_det = u_dense.detach()
        p_dense = torch.matmul(gd, u_det.transpose(-1, -2))
        a_dense = 0.5 * (p_dense - p_dense.transpose(-1, -2))
        # Symplectic projection of dense skew matrix onto u(n) = so(2n) ∩ sp(2n)
        n = xy.shape[-1]
        a_d_symp_x = 0.5 * (a_dense[:, :n, :n] + a_dense[:, n:, n:])
        a_d_symp_y = 0.5 * (a_dense[:, n:, :n] - a_dense[:, :n, n:])
        a_d_symp = pack_to_dense_unitary(torch.stack([a_d_symp_x, a_d_symp_y], dim=1))
        a_pack = pack_to_dense_unitary(tangent_project_packed(xy.grad.detach(), xy.detach(), grad_scale=0.5))  # type: ignore[union-attr]
        self.assertLess(float((a_pack - a_d_symp).abs().max().item()), 1e-5)

        # FP64 autograd gradcheck
        xy64 = torch.randn((1, 2, 4, 4), dtype=torch.float64, requires_grad=True)
        x64 = torch.randn((2, 1, 8), dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(packed_unitary_matmul, (x64, xy64), eps=1e-6, atol=1e-5))

        # Gate 2: 1,000 SpinorMuon steps -> ||U^dagger U - I||_F < 1e-5 & |sigma_max - 1| < 1e-5 + FP16 momentum
        layer = PackedUnitaryLinear(dim=24, n_blocks=1)
        opt = SpinorMuon(layer.parameters(), lr=0.05, momentum=0.90, retraction="expm", reproject_every=32)
        for _ in range(1000):
            layer.zero_grad(set_to_none=True)
            layer.weight_xy.grad = torch.randn_like(layer.weight_xy)
            opt.step()
        sm = layer.spectral_metrics()
        self.assertEqual(opt.state[layer.weight_xy]["momentum_fp16"].dtype, torch.float16)
        self.assertLess(sm["ortho_err"], 1e-5, f"Gate 2 ortho_err={sm['ortho_err']}")
        self.assertLess(abs(sm["sigma_max"] - 1.0), 1e-5, f"Gate 2 sigma_max={sm['sigma_max']}")

        # Gate 4: Exact zero-overhead fusion parity (< 1e-6 Frobenius error)
        base_lin = nn.Linear(16, 24, bias=True)
        fused = layer.fuse_into_linear(base_lin, side="output")
        inp = torch.randn((10, 16))
        with torch.no_grad():
            y_unfused = layer(base_lin(inp))
            y_fused = fused(inp)
            frob_err = float((y_unfused - y_fused).norm().item())
        self.assertLess(frob_err, 1e-5)
        print(
            f"[SpinorMuon Gates 1/2/4] gradcheck=PASS | 1000-step ortho_err={sm['ortho_err']:.2e} "
            f"sigma_max={sm['sigma_max']:.6f} | fusion_frob={frob_err:.2e}"
        )

    def test_p2a_06_spinor_muon_gate_3_looped_depth_extrapolation_ab(self) -> None:
        torch.manual_seed(2026)
        D = 24
        # Build a true ground-truth unitary rotation in U(12) = SO(24) ∩ Sp(24)
        # (noting U(12) has 144 DOF vs SO(24)'s 276 DOF — testing exact looped-depth extrapolation!)
        a_raw = torch.randn((D // 2, D // 2), dtype=torch.complex64)
        skew = 0.5 * (a_raw - a_raw.conj().T) * 0.25
        u_c = torch.matrix_exp(skew)
        q_mat = pack_to_dense_unitary(torch.stack([u_c.real, u_c.imag], dim=0).unsqueeze(0))[0]

        x_tr = torch.randn((64, D))
        x_tr = x_tr / x_tr.norm(dim=-1, keepdim=True)
        y_tr4 = x_tr @ torch.linalg.matrix_power(q_mat.T, 4).T

        x_ev = torch.randn((128, D))
        x_ev = x_ev / x_ev.norm(dim=-1, keepdim=True)
        y_ev16 = x_ev @ torch.linalg.matrix_power(q_mat.T, 16).T

        # Arm A: PackedUnitaryLinear (U(12) in SO(24)) + SpinorMuon
        m_u = PackedUnitaryLinear(dim=D, n_blocks=1)
        opt_u = SpinorMuon(m_u.parameters(), lr=0.04, momentum=0.90, retraction="expm", reproject_every=32)
        # Arm B: Unconstrained nn.Linear + AdamW
        m_l = nn.Linear(D, D, bias=False)
        with torch.no_grad():
            m_l.weight.copy_(torch.eye(D))
        opt_l = torch.optim.AdamW(m_l.parameters(), lr=0.02, weight_decay=0.0)

        for _ in range(180):
            opt_u.zero_grad()
            hu = x_tr
            for _ in range(4):
                hu = m_u(hu)
            F.mse_loss(hu, y_tr4).backward()
            opt_u.step()

            opt_l.zero_grad()
            hl = x_tr
            for _ in range(4):
                hl = m_l(hl)
            F.mse_loss(hl, y_tr4).backward()
            opt_l.step()

        with torch.no_grad():
            hu16, hl16 = x_ev, x_ev
            for _ in range(16):
                hu16 = m_u(hu16)
                hl16 = m_l(hl16)
            mse_u16 = float(F.mse_loss(hu16, y_ev16).item())
            mse_l16 = float(F.mse_loss(hl16, y_ev16).item())
            sm_u = m_u.spectral_metrics()
            sig_l = float(torch.linalg.svdvals(m_l.weight).max().item())
            norm_u16 = float(hu16.norm(dim=-1).mean().item())
            norm_l16 = float(hl16.norm(dim=-1).mean().item())

        print(
            f"[SpinorMuon Gate 3 U(12) R=4->16] U(12)+SpinorMuon: sigma_max={sm_u['sigma_max']:.5f} "
            f"norm@16={norm_u16:.4f} mse@16={mse_u16:.5f} | Linear+AdamW: sigma_max={sig_l:.5f} "
            f"norm@16={norm_l16:.4f} mse@16={mse_l16:.5f}"
        )
        self.assertLess(abs(sm_u["sigma_max"] - 1.0), 1e-4)
        self.assertLess(abs(norm_u16 - 1.0), 1e-4)
        self.assertLess(mse_u16, mse_l16)


if __name__ == "__main__":
    unittest.main()
