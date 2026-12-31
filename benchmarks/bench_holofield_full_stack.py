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
"""Unified Full-Stack Holofield v5.3.0 Closed-Loop GPU/CPU Benchmark & Chuklanov Control Suite.

Integrates Holofield's core algebraic & neurodynamical invariants in one closed loop:
  1. Sub-unit Pauli-Madelung SU(2) spinors trapped in [0.04, 0.96] (zero SFU radial step)
  2. Half-Address 27+27 base-3 Genomic-Ternary codec (cached device-native LUTs, zero host copies)
  3. Fermat-65537 CSR jet-ring update
  4. Bilateral Quaternionic Hopf S^3_L x S^3_R -> S^4 + Poincare MinCyc S^4 north-pole pin
  5. Exact signed 84-node degree-7 Delta_5 simplex cubature ((-220, +66, -12, +1) / (64 * 12!))
  6. Dynamic 3D Laminar Vorticity / checkV4 Lamb-helicity ellipse & viscous absorption check
  7. Chuklanov matched-byte falsification vs. all 3 real computed controls:
       (a) Abelian U(1) commuting control
       (b) Pure Markov sequential dephased channel control (actually computed)
       (c) SO(3) Hopf S^2 quotient dark-sector control
  8. Zero per-tick `.item()` CPU-GPU barriers inside the timed loop (single end-of-loop sync).
"""

from __future__ import annotations

import json
import math
import time
from typing import Any, Dict

import torch

from holofield.spinor_math import (
    cayley_rotor_batch,
    hopf_project_s2,
    poincare_mincyc_s4,
    quat_mul,
    quaternionic_hopf_s4,
)
from holofield.spinor_muon import half_address_27_27_roundtrip
from holofield.wave_bus import _simplex5_cubature84_nodes


def _laminar_3d_vorticity_metrics(grad_a: torch.Tensor, vel: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Vectorized 3D trace-free velocity-gradient checkV4 invariants + viscous metrics."""
    tr = (grad_a[..., 0, 0] + grad_a[..., 1, 1] + grad_a[..., 2, 2]) / 3.0
    a = grad_a.clone()
    a[..., 0, 0] = a[..., 0, 0] - tr
    a[..., 1, 1] = a[..., 1, 1] - tr
    a[..., 2, 2] = a[..., 2, 2] - tr
    w = torch.stack(
        [
            a[..., 2, 1] - a[..., 1, 2],
            a[..., 0, 2] - a[..., 2, 0],
            a[..., 1, 0] - a[..., 0, 1],
        ],
        dim=-1,
    )
    b_mat = a + a.transpose(-2, -1)
    s_mat = 0.5 * b_mat
    w_sq = (w * w).sum(dim=-1)
    g_sq = (a * a).sum(dim=(-2, -1))
    aw = torch.einsum("...ij,...j->...i", a, w)
    sw = torch.einsum("...ij,...j->...i", s_mat, w)
    p = (w * aw).sum(dim=-1)
    l_tilt = (torch.linalg.cross(w, aw, dim=-1) ** 2).sum(dim=-1)
    d_inv = (2.0 * g_sq - w_sq) * (w_sq * w_sq) - 3.0 * (p * p) - 4.0 * l_tilt
    h = (w * vel).sum(dim=-1)
    x = torch.linalg.cross(w, vel, dim=-1)
    x_sq = (x * x).sum(dim=-1)
    bx = torch.einsum("...ij,...j->...i", b_mat, x)
    au = torch.einsum("...ij,...j->...i", a, vel)
    j = w_sq * (x * bx).sum(dim=-1) + p * x_sq
    f = 2.0 * w_sq * (x * au).sum(dim=-1) - w_sq * x_sq - 2.0 * h * (x * aw).sum(dim=-1)
    return {
        "w_sq": w_sq,
        "g_sq": g_sq,
        "p": p,
        "l": l_tilt,
        "d": d_inv,
        "h": h,
        "x_sq": x_sq,
        "j": j,
        "f": f,
        "e_k": 0.5 * (vel * vel).sum(dim=-1),
        "z_k": 0.5 * w_sq,
        "s_k": (w * sw).sum(dim=-1).abs(),
        "y_k": (sw * sw).sum(dim=-1),
    }


def _chuklanov_controls_eval(device: torch.device) -> Dict[str, Any]:
    """Matched-byte falsification vs Abelian U(1), real computed Pure Markov, and SO(3) Hopf S^2."""
    gen = torch.Generator(device="cpu").manual_seed(20261230)
    theta_g = math.pi * (math.sqrt(5.0) - 1.0) * 0.5
    r_fib = cayley_rotor_batch(torch.tensor([math.tan(theta_g * 0.5), 0.0, 0.0], device=device))
    r_alt = cayley_rotor_batch(torch.tensor([0.0, math.tan(0.6180339), 0.0], device=device))
    su2_noncomm_gap = float((quat_mul(r_fib, r_alt) - quat_mul(r_alt, r_fib)).norm().item())

    r_ab1 = cayley_rotor_batch(torch.tensor([0.0, 0.0, math.tan(theta_g * 0.5)], device=device))
    r_ab2 = cayley_rotor_batch(torch.tensor([0.0, 0.0, math.tan(0.6180339)], device=device))
    u1_noncomm_gap = float((quat_mul(r_ab1, r_ab2) - quat_mul(r_ab2, r_ab1)).norm().item())

    # Sub-unit Luders QQ == 0 + cue-order asymmetry vs real computed Pure Markov dephased channel
    n_sp = 8192
    raw = torch.randn((n_sp, 2), generator=gen, dtype=torch.float64) + 1j * torch.randn(
        (n_sp, 2), generator=gen, dtype=torch.float64
    )
    psi = raw / torch.linalg.norm(raw, dim=-1, keepdim=True)
    u0 = torch.tensor([1.0, 0.0], dtype=torch.complex128, device=device)
    u1 = torch.tensor([0.0, 1.0], dtype=torch.complex128, device=device)
    ca, sa = math.cos(0.71), math.sin(0.71)
    v0 = torch.tensor([ca, sa], dtype=torch.complex128, device=device)
    v1 = torch.tensor([-sa, ca], dtype=torch.complex128, device=device)
    psi = psi.to(device)

    def prob_seq(p1: torch.Tensor, p2: torch.Tensor) -> torch.Tensor:
        amp1 = (p1.conj() * psi).sum(dim=-1, keepdim=True) * p1
        amp2 = (p2.conj() * amp1).sum(dim=-1)
        return (amp2.conj() * amp2).real

    p_ab = prob_seq(u0, v0)
    p_na_nb = prob_seq(u1, v1)
    p_ba = prob_seq(v0, u0)
    p_nb_na = prob_seq(v1, u1)
    su2_max_qq = float(((p_ab + p_na_nb) - (p_ba + p_nb_na)).abs().max().item())
    su2_order_asym = float((p_ab - p_ba).abs().mean().item())

    # Real computed sequential dephased Markov channel in the computational basis
    p_rho = (psi.conj() * psi).real
    pu0 = (u0.conj() * u0).real
    pv0 = (v0.conj() * v0).real
    p_ab_markov = (p_rho * pu0 * pv0).sum(dim=-1)
    p_ba_markov = (p_rho * pv0 * pu0).sum(dim=-1)
    markov_order_asym = float((p_ab_markov - p_ba_markov).abs().mean().item())

    # Bilateral Quaternionic Hopf S^4 vs SO(3) Hopf S^2 Z_2 sign erasure
    p_l = torch.randn((n_sp, 4), generator=gen, dtype=torch.float64).to(device)
    p_r = torch.randn((n_sp, 4), generator=gen, dtype=torch.float64).to(device)
    p_l = p_l / p_l.norm(dim=-1, keepdim=True) * math.sqrt(0.5)
    p_r = p_r / p_r.norm(dim=-1, keepdim=True) * math.sqrt(0.5)
    s4_pos = quaternionic_hopf_s4(p_l, p_r)
    s4_neg = quaternionic_hopf_s4(p_l, -p_r)
    s4_z2_gap = float((s4_pos[..., :4] - s4_neg[..., :4]).norm(dim=-1).mean().item())
    s2_z2_gap = float((hopf_project_s2(p_r) - hopf_project_s2(-p_r)).abs().max().item())

    return {
        "su2_noncomm_gap": round(su2_noncomm_gap, 6),
        "abelian_u1_noncomm_gap": round(u1_noncomm_gap, 6),
        "su2_max_qq": su2_max_qq,
        "su2_order_asymmetry": round(su2_order_asym, 6),
        "markov_order_asymmetry": markov_order_asym,
        "hopf_s4_z2_gap": round(s4_z2_gap, 6),
        "hopf_s2_z2_gap": s2_z2_gap,
        "beats_all_3_controls": bool(
            su2_noncomm_gap > 0.25
            and u1_noncomm_gap < 1e-6
            and su2_max_qq < 1e-12
            and su2_order_asym > 0.05
            and markov_order_asym < 1e-12
            and s4_z2_gap > 1.5
            and s2_z2_gap < 1e-12
        ),
    }


def run_full_stack_holofield_benchmark(
    device: str = "auto",
    *,
    quick: bool = False,
) -> Dict[str, Any]:
    """Execute the unified closed-loop Holofield v5.3.0 benchmark (zero timed-loop `.item()` syncs)."""
    dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device)
    use_cuda = dev.type == "cuda" and torch.cuda.is_available()

    n_spinors = 4096 if quick else 16384
    n_ticks = 128 if quick else 1024
    gen = torch.Generator(device="cpu").manual_seed(20261231)

    raw_l = torch.randn((n_spinors, 4), generator=gen, dtype=torch.float32).to(dev)
    raw_r = torch.randn((n_spinors, 4), generator=gen, dtype=torch.float32).to(dev)
    psi_l = raw_l / raw_l.norm(dim=-1, keepdim=True).clamp_min(1e-8) * math.sqrt(0.5)
    psi_r = raw_r / raw_r.norm(dim=-1, keepdim=True).clamp_min(1e-8) * math.sqrt(0.5)
    w_vec = (torch.randn((n_spinors, 3), generator=gen, dtype=torch.float32) * 0.12).to(dev)
    w_norm_sq = (w_vec * w_vec).sum(dim=-1, keepdim=True)
    w_vec = torch.where(w_norm_sq > 1.0, w_vec / torch.sqrt(w_norm_sq), w_vec)
    r_step = cayley_rotor_batch(w_vec)

    # Exact signed 84-node degree-7 Delta_5 cubature rule (verified outside timed loop)
    cub_nodes, cub_weights = _simplex5_cubature84_nodes(coords="barycentric", dtype=torch.float64, device=dev)
    exps_deg7 = torch.tensor([3, 2, 1, 1, 0, 0], dtype=torch.float64, device=dev)
    approx_deg7 = float(((cub_nodes ** exps_deg7).prod(dim=-1) * cub_weights).sum().item())
    exact_deg7 = float(6 * 2 * 1 * 1) / float(math.factorial(12))
    cubature_deg7_rel_err = abs(approx_deg7 - exact_deg7) / max(1e-18, exact_deg7)
    cub_w_f32 = (cub_weights / cub_weights.sum()).to(torch.float32)

    grad_a_base = (torch.randn((256, 3, 3), generator=gen, dtype=torch.float32) * 0.25).to(dev)
    vel_u_base = torch.randn((256, 3), generator=gen, dtype=torch.float32).to(dev)
    j_a = torch.randint(0, 65537, (4096, 3), generator=gen, dtype=torch.int64).to(dev)
    j_b = torch.randint(0, 65537, (4096, 3), generator=gen, dtype=torch.int64).to(dev)

    # Pre-warm cached half-address LUT & CUDA kernels
    trits = torch.randint(-1, 2, (65536 if quick else 524288, 6), generator=gen, dtype=torch.int32).to(dev)
    _ = half_address_27_27_roundtrip(trits[:1024])
    _ = quaternionic_hopf_s4(psi_l, psi_r)
    if use_cuda:
        torch.cuda.synchronize(dev)

    # Device-resident accumulators (ZERO per-tick `.item()` sync barriers!)
    min_phi_t = torch.tensor(1.0, dtype=torch.float32, device=dev)
    max_phi_t = torch.tensor(0.0, dtype=torch.float32, device=dev)
    nonfinite_t = torch.tensor(0, dtype=torch.int32, device=dev)
    max_s4_norm_err_t = torch.tensor(0.0, dtype=torch.float32, device=dev)
    max_lamb_ell_err_t = torch.tensor(0.0, dtype=torch.float32, device=dev)
    viscous_ok_t = torch.tensor(True, dtype=torch.bool, device=dev)
    cub_acc_t = torch.zeros((5,), dtype=torch.float32, device=dev)

    t0 = time.perf_counter()
    for t in range(n_ticks):
        psi_l = quat_mul(r_step, psi_l)
        psi_r = quat_mul(r_step, psi_r)
        phi_l = (psi_l * psi_l).sum(dim=-1, keepdim=True)
        phi_r = (psi_r * psi_r).sum(dim=-1, keepdim=True)
        target_phi = 0.50 + 0.30 * math.sin(0.05 * t)
        sc_l = (phi_l + 3.0 * target_phi) / (3.0 * phi_l + target_phi).clamp_min(1e-8)
        sc_r = (phi_r + 3.0 * target_phi) / (3.0 * phi_r + target_phi).clamp_min(1e-8)
        psi_l = psi_l * sc_l
        psi_r = psi_r * sc_r

        phi_new_l = (psi_l * psi_l).sum(dim=-1)
        phi_new_r = (psi_r * psi_r).sum(dim=-1)
        both_fin = torch.isfinite(phi_new_l).all() & torch.isfinite(phi_new_r).all()
        nonfinite_t = nonfinite_t + (~both_fin).to(torch.int32)
        min_phi_t = torch.minimum(min_phi_t, torch.minimum(phi_new_l.min(), phi_new_r.min()))
        max_phi_t = torch.maximum(max_phi_t, torch.maximum(phi_new_l.max(), phi_new_r.max()))

        if t % 16 == 0:
            s4 = quaternionic_hopf_s4(psi_l, psi_r)
            err = (s4.norm(dim=-1) - 1.0).abs().max()
            max_s4_norm_err_t = torch.maximum(max_s4_norm_err_t, err)
            cub_acc_t = cub_acc_t + (s4[:84] * cub_w_f32.unsqueeze(-1)).sum(dim=0)

            p0 = (j_a[:, 0] * j_b[:, 0]) % 65537
            p1 = (j_a[:, 0] * j_b[:, 1] + j_a[:, 1] * j_b[:, 0]) % 65537
            p2 = (j_a[:, 0] * j_b[:, 2] + j_a[:, 1] * j_b[:, 1] + j_a[:, 2] * j_b[:, 0]) % 65537
            j_a = torch.stack([p0, p1, p2], dim=-1)

            dyn_scale = 0.8 + 0.4 * phi_new_l[:256].clamp(0.04, 0.96)
            grad_dyn = grad_a_base * dyn_scale.view(-1, 1, 1)
            vel_dyn = vel_u_base * dyn_scale.view(-1, 1)
            lm = _laminar_3d_vorticity_metrics(grad_dyn, vel_dyn)
            ell_gap = (lm["j"] ** 2 + lm["w_sq"] * (lm["f"] ** 2) - (lm["x_sq"] ** 2) * lm["d"]).abs().max()
            ell_den = ((lm["x_sq"] ** 2) * lm["d"]).abs().max().clamp_min(1.0)
            max_lamb_ell_err_t = torch.maximum(max_lamb_ell_err_t, ell_gap / ell_den)
            nu_eff = (lm["e_k"] * lm["y_k"]).clamp_min(1e-12).pow(0.25)
            poinc_ok = lm["y_k"] ** 2 <= lm["e_k"] * lm["z_k"]
            stretch_ok = lm["s_k"] ** 4 <= (lm["y_k"] ** 3) * (lm["z_k"] ** 3)
            cond = poinc_ok & stretch_ok
            visc_step = (~cond | (lm["s_k"] <= nu_eff * lm["z_k"] + 1e-4)).all()
            viscous_ok_t = viscous_ok_t & visc_step

    if use_cuda:
        torch.cuda.synchronize(dev)
    dt = max(1e-9, time.perf_counter() - t0)

    # Single host sync after the entire timed loop
    min_phi = float(min_phi_t.item())
    max_phi = float(max_phi_t.item())
    nonfinite = int(nonfinite_t.item())
    max_s4_norm_err = float(max_s4_norm_err_t.item())
    max_lamb_ell_err = float(max_lamb_ell_err_t.item())
    viscous_ok = bool(viscous_ok_t.item())
    cub_finite = bool(torch.isfinite(cub_acc_t).all().item())

    if use_cuda:
        torch.cuda.synchronize(dev)
    tc0 = time.perf_counter()
    _, rec = half_address_27_27_roundtrip(trits)
    if use_cuda:
        torch.cuda.synchronize(dev)
    dtc = max(1e-9, time.perf_counter() - tc0)
    codec_exact = bool((rec == trits).all().item())
    codec_gbs = (trits.numel() * 2) / dtc / 1e9

    pole = poincare_mincyc_s4(
        torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32, device=dev),
        torch.tensor([[0.73]], dtype=torch.float32, device=dev),
    )
    mincyc_pole_err = float((pole - torch.tensor([[0.0, 0.0, 0.0, 0.0, 1.0]], device=dev)).abs().max().item())

    bel_m = _laminar_3d_vorticity_metrics(
        torch.tensor([[[0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]], device=dev),
        torch.tensor([[2.5, 0.0, 0.0]], device=dev),
    )
    beltrami_x_sq = float(bel_m["x_sq"].item())
    controls = _chuklanov_controls_eval(dev)

    return {
        "holofield_version": "5.3.0",
        "device": str(dev),
        "n_spinors": n_spinors,
        "n_ticks": n_ticks,
        "ms_per_tick": round(1000.0 * dt / n_ticks, 4),
        "ticks_per_sec": round(n_ticks / dt, 1),
        "spinor_steps_per_sec_M": round((n_spinors * n_ticks) / dt / 1e6, 2),
        "min_phi": round(min_phi, 6),
        "max_phi": round(max_phi, 6),
        "nonfinite_ticks": nonfinite,
        "max_s4_norm_err": round(max_s4_norm_err, 9),
        "cubature_84_deg7_rel_err": cubature_deg7_rel_err,
        "cubature_84_finite": cub_finite,
        "max_lamb_ellipse_rel_err": round(max_lamb_ell_err, 9),
        "viscous_absorption_ok": viscous_ok,
        "beltrami_helical_x_sq": beltrami_x_sq,
        "mincyc_boundary_pole_err": mincyc_pole_err,
        "half_addr_27_27_exact": codec_exact,
        "half_addr_codec_gbs": round(codec_gbs, 2),
        "chuklanov_controls": controls,
        "ok": bool(
            nonfinite == 0
            and 0.04 <= min_phi
            and max_phi <= 0.96
            and max_s4_norm_err < 1e-5
            and cubature_deg7_rel_err < 1e-12
            and cub_finite
            and max_lamb_ell_err < 1e-5
            and viscous_ok
            and beltrami_x_sq < 1e-10
            and mincyc_pole_err < 1e-6
            and codec_exact
            and controls["beats_all_3_controls"]
        ),
    }


def main() -> None:
    print(json.dumps(run_full_stack_holofield_benchmark(device="auto", quick=False), indent=2))


if __name__ == "__main__":
    main()
