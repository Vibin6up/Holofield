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
"""Phase 3C Dual-Hemisphere Cortical Controller (Logic h3 <-> Creative SU(2) Callosal Bridge).

Splits executive control across two complementary hemispheric styles linked through
our zero-SFU Gudermannian-Cayley bridge (poincare_to_su2_cayley):
  - Logic / Rule Hemisphere (high alpha_logic): tight precision, low exploration noise,
    strict rule verification anchored in granular_pfc_planner (h3) & Holon nullspace.
  - Creative / Associative Hemisphere (low alpha_logic): broader epistemic information
    gain (-0.5 log det), higher vocal recombination temperature, and divergent search
    under surprise or high uncertainty.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, Literal, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from holofield.evidence_ledger import EpistemicQuestion, EvidenceLedger
from holofield.neuromodulation import transverse_born_steer, transverse_steering_cmi_bits
from holofield.wave_bus import (
    augmentation_ideal_vacuum_guard,
    naturality_prism_predict,
    naturality_prism_split_defect,
    pack_maybe_spinor_sparse,
    real_branch_transport_merge,
    simplex5_cubature84,
    transport_branch_to_base_b0,
    unpack_maybe_spinor_sparse,
)
from holofield.spinor_math import (
    cayley_fiber_rotor,
    cayley_su2,
    clamp_poincare_rational,
    hopf_project_s2,
    octonion_associator,
    octonion_conj,
    octonion_cross7,
    octonion_mul,
    octonion_three_body_associator_cut,
    poincare_to_su2_cayley,
    quat_conj,
    quat_mul,
    quaternionic_hopf_s4,
    su2_to_poincare_cayley,
)

if TYPE_CHECKING:
    from holofield.holosphere import Holosphere

HemisphereMode = Literal["LOGIC", "CREATIVE", "BALANCED"]


def fano_reconstruct_7frame(e1: Tensor, e2: Tensor, e4: Tensor) -> Tensor:
    """Deterministically reconstruct all 7 signed imaginary 8D axes from 3 orthogonal seeds.

    Uses octonion_cross7: e3 = e1 x e2, e5 = e1 x e4, e6 = e2 x e4, e7 = (e1 x e2) x e4,
    achieving 480x discrete hyperoctahedral reduction (645,120 -> 1,344).
    """
    e3 = octonion_cross7(e1, e2)
    e5 = octonion_cross7(e1, e4)
    e6 = octonion_cross7(e2, e4)
    e7 = octonion_cross7(e3, e4)
    return torch.stack((e1, e2, e3, e4, e5, e6, e7), dim=-2)


def fano_killing_trace_check(
    u: Tensor,
    v: Tensor,
    frame_7x8: Optional[Tensor] = None,
    *,
    tol: float = 1e-9,
) -> Dict[str, object]:
    """Verify 7D Lagrange identity, frame orthonormality & Killing trace -(1/6)Tr(C_u C_v) = <u, v>."""
    u_d = u.to(dtype=torch.float64)
    v_d = v.to(dtype=torch.float64)
    if frame_7x8 is None:
        eye8 = torch.eye(8, dtype=torch.float64, device=u_d.device)
        frame = fano_reconstruct_7frame(eye8[1], eye8[2], eye8[4])
    else:
        frame = frame_7x8.to(dtype=torch.float64, device=u_d.device)
    gram = frame @ frame.T
    eye7 = torch.eye(7, dtype=torch.float64, device=u_d.device)
    ortho_err = float((gram - eye7).abs().max().item())

    ip = float((u_d * v_d).sum().item())
    uv_cross = octonion_cross7(u_d, v_d)
    lag_lhs = float((uv_cross * uv_cross).sum().item()) + ip * ip
    lag_rhs = float((u_d * u_d).sum().item()) * float((v_d * v_d).sum().item())
    lagrange_err = abs(lag_lhs - lag_rhs)

    k_sum = 0.0
    for k in range(7):
        ek = frame[k]
        k_sum += float((ek * octonion_cross7(u_d, octonion_cross7(v_d, ek))).sum().item())
    k_trace = -(1.0 / 6.0) * k_sum
    killing_err = abs(k_trace - ip)
    healthy = ortho_err <= float(tol) and lagrange_err <= float(tol) and killing_err <= float(tol)
    return {
        "healthy": healthy,
        "killing_trace": k_trace,
        "inner_product": ip,
        "killing_err": killing_err,
        "lagrange_err": lagrange_err,
        "ortho_err": ortho_err,
        "reduction_factor": 480,
    }


def sedenion_partner(a: Tensor) -> Tensor:
    """Complementary balanced-sign observer partner (a_L, -a_R) on 16D fibers."""
    return torch.cat([a[..., :8], -a[..., 8:]], dim=-1)


def sedenion_mul(a: Tensor, x: Tensor) -> Tensor:
    """16D Cayley-Dickson sedenion product combining left/right 8D hemisphere fibers."""
    al, ar = a[..., :8], a[..., 8:]
    xl, xr = x[..., :8], x[..., 8:]
    left = octonion_mul(al, xl) - octonion_mul(octonion_conj(xr), ar)
    right = octonion_mul(xr, al) + octonion_mul(ar, octonion_conj(xl))
    return torch.cat([left, right], dim=-1)


def bilateral_16d_fold_observe(a: Tensor, x: Tensor) -> Tuple[Tensor, Tensor]:
    """Observe a 16D state through orthogonal sign views (a_L, +a_R) and (a_L, -a_R)."""
    return sedenion_mul(a, x), sedenion_mul(sedenion_partner(a), x)


def decode_bilateral_left(a: Tensor, y_pos: Tensor, y_neg: Tensor, eps: float = 1e-12) -> Tensor:
    """Exact two-view fold-back recovery through the left 8D octonion block."""
    al = a[..., :8]
    s_l = y_pos[..., :8] + y_neg[..., :8]
    s_r = y_pos[..., 8:] + y_neg[..., 8:]
    denom = (2.0 * (al * al).sum(dim=-1, keepdim=True)).clamp_min(float(eps))
    return torch.cat([octonion_mul(octonion_conj(al), s_l), octonion_mul(s_r, octonion_conj(al))], dim=-1) / denom


def decode_bilateral_right(a: Tensor, y_pos: Tensor, y_neg: Tensor, eps: float = 1e-12) -> Tensor:
    """Exact two-view fold-back recovery through the right 8D octonion block."""
    ar = a[..., 8:]
    d_r = y_pos[..., 8:] - y_neg[..., 8:]
    d_l = y_neg[..., :8] - y_pos[..., :8]
    denom = (2.0 * (ar * ar).sum(dim=-1, keepdim=True)).clamp_min(float(eps))
    return (
        torch.cat(
            [
                octonion_conj(octonion_mul(octonion_conj(ar), d_r)),
                octonion_conj(octonion_mul(d_l, octonion_conj(ar))),
            ],
            dim=-1,
        )
        / denom
    )


def evaluate_bilateral_16d_syndrome(
    a: Tensor,
    y_pos: Tensor,
    y_neg: Tensor,
    *,
    theta_syn: float = 0.20,
    p_l: float | None = None,
    p_r: float | None = None,
    what_anchor: str = "callosal_16d",
    step: int = 0,
    ambiguity_kind: str = "BILATERAL_SYNDROME",
    ledger: EvidenceLedger | None = None,
) -> Dict[str, object]:
    """Compute ground-truth-free Sigma_bilat = ||X_hat_L - X_hat_R||_2 and abstain on contradiction."""
    x_hat_l = decode_bilateral_left(a, y_pos, y_neg)
    x_hat_r = decode_bilateral_right(a, y_pos, y_neg)
    sigma_vec = (x_hat_l - x_hat_r).norm(dim=-1)
    sigma_bilat = float(sigma_vec.max().item()) if sigma_vec.numel() > 0 else 0.0
    where_slot = int(sigma_vec.reshape(-1).argmax().item()) if sigma_vec.numel() > 0 else 0
    has_probs = (p_l is not None) and (p_r is not None)
    p_abstain = max(0.0, 1.0 - float(p_l) - float(p_r)) if has_probs else 0.0  # type: ignore[arg-type]
    abstain_dom = has_probs and (p_abstain > max(float(p_l), float(p_r)))  # type: ignore[arg-type]

    if sigma_bilat > float(theta_syn) or abstain_dom:
        q = EpistemicQuestion(
            why_syndrome=sigma_bilat,
            what_anchor=what_anchor,
            where_slot=where_slot,
            ambiguity_kind=ambiguity_kind,
            p_abstain=p_abstain,
            step=int(step),
        )
        if ledger is not None:
            ledger.append_epistemic_question(step=int(step), question=q)
        return {
            "x_hat_l": x_hat_l,
            "x_hat_r": x_hat_r,
            "sigma_vec": sigma_vec,
            "sigma_bilat": sigma_bilat,
            "p_abstain": p_abstain,
            "committed": False,
            "committed_state": None,
            "question": q,
        }
    return {
        "x_hat_l": x_hat_l,
        "x_hat_r": x_hat_r,
        "sigma_vec": sigma_vec,
        "sigma_bilat": sigma_bilat,
        "p_abstain": p_abstain,
        "committed": True,
        "committed_state": 0.5 * (x_hat_l + x_hat_r),
        "question": None,
    }


def _strip_hopf_fiber(q: Tensor) -> Tensor:
    """Remove right U(1) Hopf fiber phase while preserving hopf_project_s2(q) identically."""
    r0z = torch.sqrt((q[..., 0] * q[..., 0] + q[..., 3] * q[..., 3]).clamp_min(1e-12))
    valid = r0z > 1e-6
    c = torch.where(valid, q[..., 0] / r0z, torch.ones_like(r0z))
    s = torch.where(valid, q[..., 3] / r0z, torch.zeros_like(r0z))
    zeros = torch.zeros_like(c)
    inv_fib = torch.stack((c, zeros, zeros, -s), dim=-1)
    return quat_mul(q, inv_fib)


def _s2_to_su2_hopf(b: Tensor) -> Tensor:
    """Exact singularity-free Hopf section S^2 -> S^3 satisfying hopf_project_s2(q) == b."""
    b_unit = b / b.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    bx, by, bz = b_unit.unbind(dim=-1)
    # North chart (z >= 0)
    dn = torch.sqrt((2.0 * (1.0 + bz)).clamp_min(1e-12))
    qn = torch.stack((0.5 * dn, -by / dn, bx / dn, torch.zeros_like(bz)), dim=-1)
    # South chart (z < 0): exact inverse of hopf_project_s2(q) = q k q*
    ds = torch.sqrt((2.0 * (1.0 - bz)).clamp_min(1e-12))
    qs = torch.stack((-by / ds, 0.5 * ds, torch.zeros_like(bz), bx / ds), dim=-1)
    return torch.where((bz >= 0.0).unsqueeze(-1), qn, qs)


@dataclass
class DualHemisphereController:
    """Dynamic corpus-callosum arbiter balancing Logic (h3) and Creative (SU(2)) modes."""

    alpha_logic: float = 0.65
    alpha_bias: float = 0.0
    callosal_coherence: float = 0.70
    dominant: HemisphereMode = "LOGIC"
    creative_breakthroughs: int = 0
    logic_verifications: int = 0
    curvature_c: float = 1.0
    last_k_l2c: float = 0.0
    last_k_c2l: float = 0.0

    def steer_transverse_born(
        self,
        p_born: Tensor | float,
        prior_bias: Optional[float] = None,
    ) -> Dict[str, Tensor]:
        """Marginal-preserving transverse Y-steering using executive alpha_logic prior."""
        bias = (2.0 * float(self.alpha_logic) - 1.0) if prior_bias is None else float(prior_bias)
        return transverse_born_steer(p_born, bias)

    def probe_lee_yang_callosal_split(
        self,
        phase_measure: Optional[Tensor] = None,
        compare_measure: Optional[Tensor] = None,
    ) -> Dict[str, object]:
        """Lee-Yang S^1 zero-mode commitment split vs. alternating parity probe."""
        mu = (
            torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
            if phase_measure is None
            else phase_measure
        )
        return lee_yang_zero_mode_commitment_split(mu, compare_measure=compare_measure)

    def _clamp_alpha(self, val: float) -> float:
        return max(0.25, min(0.85, float(val)))

    def _update_mode(self) -> None:
        if self.alpha_logic >= 0.56:
            self.dominant = "LOGIC"
        elif self.alpha_logic <= 0.44:
            self.dominant = "CREATIVE"
        else:
            self.dominant = "BALANCED"

    def step_callosal_bridge(
        self,
        pfc_h3_state: Tensor,
        social_su2_state: Tensor,
        cb_err: float,
        mean_uncertainty: float,
        surprise_spike: bool = False,
        glial_ood_score: float = 0.0,
    ) -> Dict[str, float]:
        """Compute fiber-invariant 3D coherence (H^3 <-> SU(2)) preserving all (x, y, z) axes."""
        with torch.no_grad():
            pfc_f = clamp_poincare_rational(
                pfc_h3_state.to(dtype=torch.float32),
                c=self.curvature_c,
                max_sq=0.95,
            )
            # Use Poincaré ball mean directly on S^2 so z-axis (y_3) is never collapsed
            b_logic = pfc_f.mean(dim=0)
            b_logic = b_logic / b_logic.norm().clamp_min(1e-6)

            soc_f = social_su2_state.to(dtype=torch.float32)
            soc_unit = soc_f / soc_f.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            # Project each slot to S^2 BEFORE averaging so right U(1) fiber phase cancels identically
            b_creat = hopf_project_s2(soc_unit).mean(dim=0)
            b_creat = b_creat / b_creat.norm().clamp_min(1e-6)

            cos_bloch = float((b_logic * b_creat).sum().clamp(-1.0, 1.0).item())
            coh = 0.5 * (1.0 + cos_bloch)
            self.callosal_coherence = max(0.0, min(1.0, 0.70 * self.callosal_coherence + 0.30 * coh))

        alpha_target = self._clamp_alpha(
            0.78
            - 0.55 * float(cb_err)
            - 0.12 * min(2.0, max(0.0, float(mean_uncertainty)))
            - 0.18 * min(1.5, max(0.0, float(glial_ood_score)))
            - (0.22 if surprise_spike else 0.0)
            + float(self.alpha_bias)
        )
        self.alpha_logic = self._clamp_alpha(0.75 * self.alpha_logic + 0.25 * alpha_target)
        self._update_mode()

        beta_mult = 0.72 + 0.63 * self.alpha_logic
        epistemic_mult = 1.45 - 0.55 * self.alpha_logic
        noise_mult = 1.12 - 0.20 * self.alpha_logic
        vocal_temp_mult = 1.18 - 0.28 * self.alpha_logic
        return {
            "alpha_logic": round(self.alpha_logic, 4),
            "callosal_coherence": round(self.callosal_coherence, 4),
            "beta_mult": round(beta_mult, 4),
            "epistemic_mult": round(epistemic_mult, 4),
            "noise_mult": round(noise_mult, 4),
            "vocal_temp_mult": round(vocal_temp_mult, 4),
        }

    def couple_hemispheres(
        self,
        pfc_h3_sphere: Holosphere,
        social_su2_sphere: Holosphere,
        base_gain: float = 0.24,
    ) -> Dict[str, float]:
        """Apply mode-dependent bidirectional anchor coupling across H^3 <-> SU(2).

        Tighter Logic->Creative pull during calm LOGIC verification; looser overall
        coupling with stronger Creative->Logic pull during CREATIVE exploration.
        """
        k_total = float(base_gain) * (0.35 + 0.95 * self.alpha_logic)
        k_l2c = k_total * self.alpha_logic
        k_c2l = k_total * (1.0 - self.alpha_logic)

        with torch.no_grad():
            pfc_act = pfc_h3_sphere.active_mask.to(dtype=torch.float32)
            soc_act = social_su2_sphere.active_mask.to(dtype=torch.float32)

            pfc_state = pfc_h3_sphere.state.to(dtype=torch.float32)
            soc_state = social_su2_sphere.state.to(dtype=torch.float32)

            # Logic -> Creative (H^3 -> SU(2)): exact Hopf section preserves all 3 axes (x, y, z)
            # weighted by Gudermannian hyperbolic commitment tau = 2*sqrt(c)*||y||/(1+c||y||^2)
            if social_su2_sphere.cp_state != "PNN_LOCKED" and k_l2c > 0.0:
                y_mean = (pfc_state * pfc_act.unsqueeze(-1)).sum(dim=0) / pfc_act.sum().clamp_min(1.0)
                y_sq = float((y_mean * y_mean).sum().item())
                sc = self.curvature_c ** 0.5
                tau_commit = (2.0 * sc * (y_sq ** 0.5)) / (1.0 + self.curvature_c * y_sq)
                k_l2c_eff = k_l2c * max(0.08, min(1.0, tau_commit))
                q_logic = _s2_to_su2_hopf(y_mean)
                q_logic = q_logic / q_logic.norm().clamp_min(1e-6)

                anc = social_su2_sphere.last_anchor.to(dtype=torch.float32)
                sgn = torch.where((anc * q_logic.unsqueeze(0)).sum(dim=-1, keepdim=True) >= 0.0, 1.0, -1.0)
                new_anc = (1.0 - k_l2c_eff) * anc + k_l2c_eff * (sgn * q_logic.unsqueeze(0))
                new_anc = new_anc / new_anc.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                mask_s = soc_act.unsqueeze(-1)
                blended_s = torch.where(mask_s > 0.0, new_anc, anc)
                social_su2_sphere.last_anchor.copy_(blended_s.to(dtype=social_su2_sphere.last_anchor.dtype))

            # Creative -> Logic (SU(2) -> H^3): Hopf S^2 projection preserves all 3 axes (x, y, z)
            # and Bloch purity R = ||mean(pi(q))|| sets radial Poincaré depth (strictly right-U(1) invariant)
            if pfc_h3_sphere.cp_state != "PNN_LOCKED" and k_c2l > 0.0:
                soc_unit = soc_state / soc_state.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                b_slots = hopf_project_s2(soc_unit)
                b_creat = (b_slots * soc_act.unsqueeze(-1)).sum(dim=0) / soc_act.sum().clamp_min(1.0)
                b_norm = b_creat.norm().clamp_min(1e-6)
                r_purity = float(b_norm.clamp(0.0, 1.0).item())
                r_depth = 0.85 * r_purity
                y_creat = clamp_poincare_rational(
                    (r_depth / (self.curvature_c ** 0.5)) * (b_creat / b_norm),
                    c=self.curvature_c,
                    max_sq=0.75,
                )
                pfc_anc = pfc_h3_sphere.last_anchor.to(dtype=torch.float32)
                new_pfc = clamp_poincare_rational(
                    (1.0 - k_c2l) * pfc_anc + k_c2l * y_creat.unsqueeze(0),
                    c=self.curvature_c,
                    max_sq=0.95,
                )
                mask_p = pfc_act.unsqueeze(-1)
                blended_p = torch.where(mask_p > 0.0, new_pfc, pfc_anc)
                pfc_h3_sphere.last_anchor.copy_(blended_p.to(dtype=pfc_h3_sphere.last_anchor.dtype))

        self.last_k_l2c = k_l2c
        self.last_k_c2l = k_c2l
        return {"k_l2c": round(k_l2c, 4), "k_c2l": round(k_c2l, 4)}

    def record_breakthrough(self) -> None:
        if self.alpha_logic < 0.50:
            self.creative_breakthroughs += 1
        else:
            self.logic_verifications += 1

    def snapshot(self) -> Dict[str, object]:
        return {
            "alpha_logic": round(self.alpha_logic, 3),
            "alpha_bias": round(self.alpha_bias, 3),
            "callosal_coherence": round(self.callosal_coherence, 3),
            "callosal_pull_strength": round(self.last_k_l2c + self.last_k_c2l, 4),
            "dominant": self.dominant,
            "creative_breakthroughs": int(self.creative_breakthroughs),
            "logic_verifications": int(self.logic_verifications),
        }


class BilateralCallosalBridge(nn.Module):
    """Sparse odd-degree Cayley-expander SU(2) sheaf bridge (ZERO hopf_project_s2 erasure!).

    Couples bilateral twin ganglia H_R (d_R=0, 2-8 Hz) and H_L (d_L=5/64, 25-50 Hz) via:
      - Phase-preserving two-sided SU(2) sheaf rotors U_ba^call weighted by 1/tau_ab
        and demodulated fiber propagation cay(0.5 * d_omega * tau_ab * e_z).
      - Fast PV+ GABA_A coincidence / antiphase gate G_PV = ReLU(rho_ba - theta_PV).
      - Slow L1 GABA_B apical fork-shunt updating d_R_eff / d_L_eff silently without rotating q.
    """

    def __init__(
        self,
        n_slots: int = 34,
        degree: int = 3,
        theta_pv: float = 0.15,
        gaba_b_rate: float = 0.08,
        gaba_b_max: float = 2.0,
        use_harmonic_chords: bool = False,
        chord_weights: Tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
        use_16d_syndrome: bool = False,
        theta_syn: float = 0.20,
        moose_fs: float = 0.25,
        seed: int = 2026,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.n_slots = int(n_slots)
        self.degree = int(degree) if (int(degree) % 2 == 1) else (int(degree) + 1)
        self.theta_pv = float(theta_pv)
        self.gaba_b_rate = float(gaba_b_rate)
        self.gaba_b_max = float(gaba_b_max)
        self.use_harmonic_chords = bool(use_harmonic_chords)
        self.chord_weights: Tuple[float, float, float, float] = tuple(float(w) for w in chord_weights)  # type: ignore[assignment]
        self.use_16d_syndrome = bool(use_16d_syndrome)
        self.theta_syn = float(theta_syn)
        self.dtype = dtype

        gen = torch.Generator(device="cpu").manual_seed(seed)
        raw_offsets = [0, 1, -1, 3, -3, 5, -5]
        self.offsets: Tuple[int, ...] = tuple(raw_offsets[: max(1, min(self.degree, len(raw_offsets)))])
        d = len(self.offsets)
        w_rl = torch.randn((d, 3), generator=gen, dtype=torch.float32) * 0.12
        w_lr = torch.randn((d, 3), generator=gen, dtype=torch.float32) * 0.12
        self.register_buffer("u_call_rl", cayley_su2(w_rl).to(dtype=dtype))
        self.register_buffer("u_call_lr", cayley_su2(w_lr).to(dtype=dtype))
        taus = torch.tensor([1.0 + 0.45 * abs(o) for o in self.offsets], dtype=dtype)
        self.register_buffer("tau_ab", taus)
        self.register_buffer("inv_tau", (1.0 / taus) / (1.0 / taus).sum().clamp(min=1e-6))

        self.gaba_b_shunt_r: float = 0.0
        self.gaba_b_shunt_l: float = 0.0
        self.alpha_logic: float = 0.50
        self.alpha_bias: float = 0.0
        self.dominant: HemisphereMode = "BALANCED"
        self.callosal_coherence: float = 0.50
        self.creative_breakthroughs: int = 0
        self.logic_verifications: int = 0
        self.last_pv_gate_rl: float = 0.0
        self.last_pv_gate_lr: float = 0.0
        self.last_e_consonance: float = 0.0
        self.last_e_dissonance: float = 0.0
        self.last_best_harmonic: int = 1
        self.last_sigma_bilat: float = 0.0
        self.last_epistemic_question: Optional[EpistemicQuestion] = None
        self.moose = Figure8SU2Moose(f_s=moose_fs, seed=seed + 17)

    def evaluate_figure8_moose(
        self,
        w: Tensor,
        l1: Tensor,
        l2: Tensor,
        r1: Tensor,
        r2: Tensor,
        *,
        f_s: Optional[float] = None,
        use_links: bool = False,
    ) -> Dict[str, float]:
        """Evaluate hep-th/0104005 figure-8 bilateral SU(2) moose Laplacian energy."""
        eff_fs = self.moose.f_s if f_s is None else float(f_s)
        en = float(self.moose.figure8_energy(w, l1, l2, r1, r2, f_s=eff_fs, use_links=use_links).mean().item())
        return {
            "f_s": eff_fs,
            "energy": en,
            "link_bytes": float(self.moose.bytes_per_link),
            "total_bytes": float(self.moose.nbytes),
        }

    def check_ganglia_16d_syndrome(
        self,
        psi_l: Tensor,
        psi_r: Tensor,
        *,
        anc_l: Tensor | None = None,
        anc_r: Tensor | None = None,
        corrupt_pos: Tensor | None = None,
        what_anchor: str = "callosal_pair",
        step: int = 0,
        ledger: EvidenceLedger | None = None,
    ) -> Dict[str, object]:
        """Group paired 4D spinors into balanced 16D sedenions and evaluate Sigma_bilat."""
        n_pairs = min(psi_l.shape[0], psi_r.shape[0]) // 2
        if n_pairs <= 0:
            return {"sigma_bilat": 0.0, "committed": True, "question": None}
        n_use = n_pairs * 2
        xl = psi_l[:n_use].reshape(n_pairs, 8).to(dtype=torch.float64)
        xr = psi_r[:n_use].reshape(n_pairs, 8).to(dtype=torch.float64)
        x_state = torch.cat([xl, xr], dim=-1)

        if anc_l is None:
            al_raw = xl
        else:
            al_raw = anc_l[:n_use].reshape(n_pairs, 8).to(dtype=torch.float64)
        if anc_r is None:
            ar_raw = xr
        else:
            ar_raw = anc_r[:n_use].reshape(n_pairs, 8).to(dtype=torch.float64)
        # 1/2-balance orthogonality: ||a_L||^2 == ||a_R||^2 == 0.5
        inv_s2 = 1.0 / (2.0 ** 0.5)
        al_n = al_raw / al_raw.norm(dim=-1, keepdim=True).clamp_min(1e-12) * inv_s2
        ar_n = ar_raw / ar_raw.norm(dim=-1, keepdim=True).clamp_min(1e-12) * inv_s2
        a_obs = torch.cat([al_n, ar_n], dim=-1)

        y_pos, y_neg = bilateral_16d_fold_observe(a_obs, x_state)
        if corrupt_pos is not None:
            y_pos = y_pos + corrupt_pos.to(device=y_pos.device, dtype=y_pos.dtype)
        res = evaluate_bilateral_16d_syndrome(
            a_obs,
            y_pos,
            y_neg,
            theta_syn=self.theta_syn,
            what_anchor=what_anchor,
            step=step,
            ledger=ledger,
        )
        self.last_sigma_bilat = float(res["sigma_bilat"])  # type: ignore[arg-type]
        self.last_epistemic_question = res["question"]  # type: ignore[assignment]
        return res

    def verify_fano_frame_lock(
        self,
        e1: Optional[Tensor] = None,
        e2: Optional[Tensor] = None,
        e4: Optional[Tensor] = None,
        *,
        tol: float = 1e-9,
    ) -> Dict[str, object]:
        """Verify 3->7 Fano callosal frame reconstruction & Killing-trace metric health."""
        eye8 = torch.eye(8, dtype=torch.float64)
        s1 = eye8[1] if e1 is None else e1.to(dtype=torch.float64, device=eye8.device)
        s2 = eye8[2] if e2 is None else e2.to(dtype=torch.float64, device=eye8.device)
        s4 = eye8[4] if e4 is None else e4.to(dtype=torch.float64, device=eye8.device)
        frame = fano_reconstruct_7frame(s1, s2, s4)
        u = (frame[0] + 0.5 * frame[2] - 0.3 * frame[5]).to(dtype=torch.float64)
        v = (0.4 * frame[1] + frame[3] + 0.7 * frame[6]).to(dtype=torch.float64)
        return fano_killing_trace_check(u, v, frame_7x8=frame, tol=tol)

    def probe_lee_yang_callosal_split(
        self,
        phase_measure: Optional[Tensor] = None,
        compare_measure: Optional[Tensor] = None,
    ) -> Dict[str, object]:
        """Lee-Yang S^1 zero-mode commitment split vs. alternating parity probe."""
        mu = (
            torch.tensor([self.alpha_logic, 1.0 - self.alpha_logic, 0.0, 0.0], dtype=torch.float64)
            if phase_measure is None
            else phase_measure
        )
        return lee_yang_zero_mode_commitment_split(mu, compare_measure=compare_measure)

    @property
    def nbytes(self) -> int:
        total = 0
        for b in self.buffers():
            total += int(b.numel() * b.element_size())
        return total

    def transport_su2(
        self,
        psi_src: Tensor,
        delta_omega_src: Tensor,
        direction: Literal["r2l", "l2r"] = "r2l",
        dt: float = 0.1,
    ) -> Tensor:
        """Two-sided phase-preserving SU(2) callosal sheaf transport (ZERO hopf_project_s2!)."""
        u_rotors = self.u_call_rl if direction == "r2l" else self.u_call_lr
        out = torch.zeros_like(psi_src)
        for k, offset in enumerate(self.offsets):
            src_shift = torch.roll(psi_src, shifts=-offset, dims=-2)
            om_shift = torch.roll(delta_omega_src, shifts=-offset, dims=-1)
            tau_k = float(self.tau_ab[k].item())
            w_k = float(self.inv_tau[k].item())
            u_k = u_rotors[k].to(device=psi_src.device, dtype=psi_src.dtype)
            fib_r = cayley_fiber_rotor(0.5 * om_shift * (tau_k * dt))
            transported = quat_mul(quat_mul(u_k, src_shift), fib_r)
            out = out + w_k * transported
        return out

    def couple_pair(
        self,
        ganglion_l: nn.Module,
        ganglion_r: nn.Module,
        dt: float = 0.1,
        strength: float = 0.12,
        sc_alert: float = 0.0,
        allow_r2l_anchor: bool = True,
    ) -> Dict[str, float]:
        """Couple one bilateral twin pair (H_L, H_R) via PV+ GABA_A & L1 GABA_B shunt."""
        if getattr(ganglion_l.cfg, "manifold", "") != "su2" or getattr(ganglion_r.cfg, "manifold", "") != "su2":
            return {"pv_r2l": 0.0, "pv_l2r": 0.0, "rho": 0.0}
        with torch.no_grad():
            psi_l = ganglion_l.state.to(dtype=torch.float32)
            psi_r = ganglion_r.state.to(dtype=torch.float32)
            n = min(psi_l.shape[0], psi_r.shape[0])
            pl = psi_l[:n]
            pr = psi_r[:n]
            act_l = ganglion_l.active_mask[:n].to(dtype=torch.float32)
            act_r = ganglion_r.active_mask[:n].to(dtype=torch.float32)
            om_l = ganglion_l.omega_vec[:n, 2].to(dtype=torch.float32)
            om_r = ganglion_r.omega_vec[:n, 2].to(dtype=torch.float32)
            om_bar_l = (om_l * act_l).sum() / act_l.sum().clamp(min=1.0)
            om_bar_r = (om_r * act_r).sum() / act_r.sum().clamp(min=1.0)

            msg_r2l = self.transport_su2(pr, om_r - om_bar_r, direction="r2l", dt=dt)
            msg_l2r = self.transport_su2(pl, om_l - om_bar_l, direction="l2r", dt=dt)

            if self.use_harmonic_chords:
                from holofield.spinor_math import polyphonic_chord_lock

                ch_r2l = polyphonic_chord_lock(pl, msg_r2l, weights=self.chord_weights)
                ch_l2r = polyphonic_chord_lock(pr, msg_l2r, weights=self.chord_weights)
                rho_r2l = ch_r2l["rho_chord"]
                rho_l2r = ch_l2r["rho_chord"]
                tgt_l = ch_r2l["matched_harmonic"]
                tgt_r = ch_l2r["matched_harmonic"]
                self.last_e_consonance = float(0.5 * (ch_r2l["e_consonance"].mean().item() + ch_l2r["e_consonance"].mean().item()))
                self.last_e_dissonance = float(0.5 * (ch_r2l["e_dissonance"].mean().item() + ch_l2r["e_dissonance"].mean().item()))
                self.last_best_harmonic = int(ch_r2l["best_harmonic"].float().median().round().item())
            else:
                norm_l = (pl * pl).sum(dim=-1).clamp(min=1e-6).sqrt()
                norm_r = (pr * pr).sum(dim=-1).clamp(min=1e-6).sqrt()
                norm_m_r2l = (msg_r2l * msg_r2l).sum(dim=-1).clamp(min=1e-6).sqrt()
                norm_m_l2r = (msg_l2r * msg_l2r).sum(dim=-1).clamp(min=1e-6).sqrt()
                rho_r2l = (pl * msg_r2l).sum(dim=-1) / (norm_l * norm_m_r2l + 1e-6)
                rho_l2r = (pr * msg_l2r).sum(dim=-1) / (norm_r * norm_m_l2r + 1e-6)
                tgt_l = msg_r2l
                tgt_r = msg_l2r

            g_pv_r2l = torch.relu(rho_r2l - self.theta_pv)
            g_pv_l2r = torch.relu(rho_l2r - self.theta_pv)

            abstain_commit = False
            if self.use_16d_syndrome:
                syn_res = self.check_ganglia_16d_syndrome(
                    pl,
                    pr,
                    anc_l=ganglion_l.last_anchor[:n],
                    anc_r=ganglion_r.last_anchor[:n],
                    what_anchor=f"{getattr(ganglion_l.cfg, 'name', 'H_L')}<->{getattr(ganglion_r.cfg, 'name', 'H_R')}",
                )
                abstain_commit = not bool(syn_res["committed"])

            if allow_r2l_anchor and (not abstain_commit) and ganglion_l.cp_state != "PNN_LOCKED":
                step_l = (strength * g_pv_r2l * act_l).unsqueeze(-1) * (tgt_l - pl)
                anc_l = ganglion_l.last_anchor[:n].to(dtype=torch.float32) + 0.35 * step_l
                phi_al_raw = (anc_l * anc_l).sum(dim=-1, keepdim=True).clamp_min(1e-8)
                if ganglion_l.cfg.subunit_diwd:
                    phi_cap_l = 0.96 if ganglion_l.cfg.open_throat_v41 else 1.0
                    anc_l = torch.where(
                        phi_al_raw > phi_cap_l,
                        anc_l * ((phi_cap_l / phi_al_raw).sqrt()),
                        torch.where(phi_al_raw < 0.04, anc_l * ((0.04 / phi_al_raw).sqrt()), anc_l),
                    )
                else:
                    anc_l = anc_l / phi_al_raw.sqrt()
                ganglion_l.last_anchor[:n].copy_(anc_l.to(dtype=ganglion_l.last_anchor.dtype))

            if (not abstain_commit) and ganglion_r.cp_state != "PNN_LOCKED":
                step_r = (strength * g_pv_l2r * act_r).unsqueeze(-1) * (tgt_r - pr)
                anc_r = ganglion_r.last_anchor[:n].to(dtype=torch.float32) + 0.35 * step_r
                phi_ar_raw = (anc_r * anc_r).sum(dim=-1, keepdim=True).clamp_min(1e-8)
                if ganglion_r.cfg.subunit_diwd:
                    phi_cap_r = 0.96 if ganglion_r.cfg.open_throat_v41 else 1.0
                    anc_r = torch.where(
                        phi_ar_raw > phi_cap_r,
                        anc_r * ((phi_cap_r / phi_ar_raw).sqrt()),
                        torch.where(phi_ar_raw < 0.04, anc_r * ((0.04 / phi_ar_raw).sqrt()), anc_r),
                    )
                else:
                    anc_r = anc_r / phi_ar_raw.sqrt()
                ganglion_r.last_anchor[:n].copy_(anc_r.to(dtype=ganglion_r.last_anchor.dtype))

            mean_rho = float(0.5 * (rho_r2l.mean().item() + rho_l2r.mean().item()))
            pv_r2l_m = float(g_pv_r2l.mean().item())
            pv_l2r_m = float(g_pv_l2r.mean().item())
            self.last_pv_gate_rl = pv_r2l_m
            self.last_pv_gate_lr = pv_l2r_m
            self.callosal_coherence = max(0.0, min(1.0, 0.5 * (mean_rho + 1.0)))

            incoh = max(0.0, 1.0 - self.callosal_coherence)
            target_shunt_l = min(self.gaba_b_max, incoh * 0.8 + 1.2 * max(0.0, sc_alert))
            target_shunt_r = min(self.gaba_b_max, incoh * 0.4)
            self.gaba_b_shunt_l = (1.0 - self.gaba_b_rate) * self.gaba_b_shunt_l + self.gaba_b_rate * target_shunt_l
            self.gaba_b_shunt_r = (1.0 - self.gaba_b_rate) * self.gaba_b_shunt_r + self.gaba_b_rate * target_shunt_r
            ganglion_l.gaba_b_shunt = self.gaba_b_shunt_l
            ganglion_r.gaba_b_shunt = self.gaba_b_shunt_r

            phi_l_m = float((pl * pl).sum(dim=-1).mean().item())
            phi_r_m = float((pr * pr).sum(dim=-1).mean().item())
            self.alpha_logic = max(0.05, min(0.95, phi_l_m / max(1e-6, phi_l_m + phi_r_m) + 0.15 * (1.0 - sc_alert) - 0.25 * sc_alert))
            if self.alpha_logic >= 0.60:
                self.dominant = "LOGIC"
            elif self.alpha_logic <= 0.40:
                self.dominant = "CREATIVE"
            else:
                self.dominant = "BALANCED"

            return {
                "pv_r2l": pv_r2l_m,
                "pv_l2r": pv_l2r_m,
                "rho": mean_rho,
                "gaba_b_l": self.gaba_b_shunt_l,
                "gaba_b_r": self.gaba_b_shunt_r,
                "e_consonance": self.last_e_consonance,
                "e_dissonance": self.last_e_dissonance,
                "best_harmonic": float(self.last_best_harmonic),
                "sigma_bilat": self.last_sigma_bilat,
            }

    def _update_mode(self) -> None:
        if self.alpha_logic >= 0.56:
            self.dominant = "LOGIC"
        elif self.alpha_logic <= 0.44:
            self.dominant = "CREATIVE"
        else:
            self.dominant = "BALANCED"

    def couple_hemispheres(
        self,
        pfc_h3_sphere: Holosphere,
        social_su2_sphere: Holosphere,
        base_gain: float = 0.24,
    ) -> Dict[str, float]:
        """Compatibility hook returning mode-weighted callosal coupling gains."""
        return {
            "k_l2c": round(float(base_gain) * self.alpha_logic, 4),
            "k_c2l": round(float(base_gain) * (1.0 - self.alpha_logic), 4),
        }

    def step_callosal_bridge(
        self,
        pfc_h3_state: Tensor,
        social_su2_state: Tensor,
        cb_err: float,
        mean_uncertainty: float,
        surprise_spike: bool = False,
        glial_ood_score: float = 0.0,
    ) -> Dict[str, float]:
        """Compatibility modulator exposing DualHemisphereController keys for agent perceive()."""
        alpha_target = max(
            0.25,
            min(
                0.85,
                0.78
                - 0.55 * float(cb_err)
                - 0.12 * min(2.0, max(0.0, float(mean_uncertainty)))
                - 0.18 * min(1.5, max(0.0, float(glial_ood_score)))
                - (0.22 if surprise_spike else 0.0)
                + float(self.alpha_bias),
            ),
        )
        self.alpha_logic = max(0.25, min(0.85, 0.75 * self.alpha_logic + 0.25 * alpha_target))
        if self.alpha_logic >= 0.56:
            self.dominant = "LOGIC"
        elif self.alpha_logic <= 0.44:
            self.dominant = "CREATIVE"
        else:
            self.dominant = "BALANCED"
        return {
            "alpha_logic": round(self.alpha_logic, 4),
            "callosal_coherence": round(self.callosal_coherence, 4),
            "beta_mult": round(0.72 + 0.63 * self.alpha_logic, 4),
            "epistemic_mult": round(1.45 - 0.55 * self.alpha_logic, 4),
            "noise_mult": round(1.12 - 0.20 * self.alpha_logic, 4),
            "vocal_temp_mult": round(1.18 - 0.28 * self.alpha_logic, 4),
        }

    def record_breakthrough(self) -> None:
        if self.alpha_logic < 0.50:
            self.creative_breakthroughs += 1
        else:
            self.logic_verifications += 1

    def godement_transport_check(
        self,
        u_left: Tensor,
        psi: Tensor,
        r_right: Tensor,
        *,
        tol: float = 1e-12,
    ) -> Dict[str, object]:
        """Verify barrier-free 4D SU(2) Godement interchange vs. 8D octonion async tear."""
        return godement_callosal_transport(u_left, psi, r_right, tol=tol)

    def snapshot(self) -> Dict[str, object]:
        return {
            "alpha_logic": round(self.alpha_logic, 3),
            "callosal_coherence": round(self.callosal_coherence, 3),
            "dominant": self.dominant,
            "gaba_b_shunt_l": round(self.gaba_b_shunt_l, 4),
            "gaba_b_shunt_r": round(self.gaba_b_shunt_r, 4),
            "pv_gate_rl": round(self.last_pv_gate_rl, 4),
            "pv_gate_lr": round(self.last_pv_gate_lr, 4),
            "e_consonance": round(self.last_e_consonance, 4),
            "e_dissonance": round(self.last_e_dissonance, 4),
            "best_harmonic": int(self.last_best_harmonic),
            "sigma_bilat": round(self.last_sigma_bilat, 6),
            "epistemic_question": (
                self.last_epistemic_question.to_dict() if self.last_epistemic_question is not None else None
            ),
            "bridge_bytes": self.nbytes,
            "moose_fs": round(float(self.moose.f_s), 4),
            "moose_link_bytes": int(self.moose.bytes_per_link),
            "creative_breakthroughs": int(self.creative_breakthroughs),
            "logic_verifications": int(self.logic_verifications),
        }


class CoupledExactXAXBPool:
    """Block-lower-triangular bilateral warm-start pool (Eq. 2.15, ExactXAXB).

    Persists coupled (s_v1, psi_l, psi_r) states across continuous ticks and iterates:
        T(X_L, X_R; u) = (F_L(X_L, u), F_R(X_R, F_L(X_L, u)))
    with ZERO cross-feed X_R -> X_L shock. Cold starts run k_cold sweeps; continuous
    ticks run k_warm = (2, 2) warm iterations.
    """

    def __init__(self) -> None:
        self._pool: Dict[str, Tuple[Tensor, Tensor, Tensor]] = {}

    def verify_fano_frame_lock(
        self,
        e1: Optional[Tensor] = None,
        e2: Optional[Tensor] = None,
        e4: Optional[Tensor] = None,
        *,
        tol: float = 1e-9,
    ) -> Dict[str, object]:
        """Verify 3->7 Fano callosal frame reconstruction & Killing-trace metric health."""
        eye8 = torch.eye(8, dtype=torch.float64)
        s1 = eye8[1] if e1 is None else e1.to(dtype=torch.float64, device=eye8.device)
        s2 = eye8[2] if e2 is None else e2.to(dtype=torch.float64, device=eye8.device)
        s4 = eye8[4] if e4 is None else e4.to(dtype=torch.float64, device=eye8.device)
        frame = fano_reconstruct_7frame(s1, s2, s4)
        u = (frame[0] + 0.5 * frame[2] - 0.3 * frame[5]).to(dtype=torch.float64)
        v = (0.4 * frame[1] + frame[3] + 0.7 * frame[6]).to(dtype=torch.float64)
        return fano_killing_trace_check(u, v, frame_7x8=frame, tol=tol)

    def probe_lee_yang_callosal_split(
        self,
        phase_measure: Optional[Tensor] = None,
        compare_measure: Optional[Tensor] = None,
    ) -> Dict[str, object]:
        """Lee-Yang S^1 zero-mode commitment split vs. alternating parity probe."""
        mu = (
            torch.tensor([self.alpha_logic, 1.0 - self.alpha_logic, 0.0, 0.0], dtype=torch.float64)
            if phase_measure is None
            else phase_measure
        )
        return lee_yang_zero_mode_commitment_split(mu, compare_measure=compare_measure)

    @property
    def nbytes(self) -> int:
        total = 0
        for s_v1, psi_l, psi_r in self._pool.values():
            total += s_v1.numel() * s_v1.element_size()
            total += psi_l.numel() * psi_l.element_size()
            total += psi_r.numel() * psi_r.element_size()
        return total

    def reset(self, key: str | None = None) -> None:
        if key is None:
            self._pool.clear()
        else:
            self._pool.pop(key, None)

    def step_functional(
        self,
        key: str,
        u: Tensor,
        f_l,
        f_r,
        *,
        is_reset: bool = False,
        k_cold: int = 16,
        k_warm: tuple[int, int] = (2, 2),
    ) -> Tuple[Tensor, Tensor, int]:
        """Run block-lower-triangular ExactXAXB update with persistent (u, x_l, x_r) state."""
        cold = bool(is_reset) or (key not in self._pool)
        if cold:
            x_l = torch.zeros_like(u)
            x_r = torch.zeros_like(u)
            iters = int(k_cold)
            for _ in range(iters):
                x_l = f_l(x_l, u)
                x_r = f_r(x_r, x_l)
            used = iters
        else:
            _, prev_l, prev_r = self._pool[key]
            x_l = prev_l.to(device=u.device, dtype=u.dtype)
            x_r = prev_r.to(device=u.device, dtype=u.dtype)
            kl, kr = int(k_warm[0]), int(k_warm[1])
            for _ in range(kl):
                x_l = f_l(x_l, u)
            for _ in range(kr):
                x_r = f_r(x_r, x_l)
            used = kl + kr
        self._pool[key] = (u.detach().clone(), x_l.detach().clone(), x_r.detach().clone())
        return x_l, x_r, used

    def step_coupled_ganglia(
        self,
        key: str,
        ganglion_l: Holosphere,
        ganglion_r: Holosphere,
        *,
        bridge: BilateralCallosalBridge | None = None,
        gamma_l: float | None = None,
        gamma_r: float | None = None,
        j_mult: float = 1.0,
        sc_alert: float = 0.0,
        sc_popout: bool = False,
        is_reset: bool = False,
        k_cold: int = 8,
        k_warm: tuple[int, int] = (2, 2),
    ) -> int:
        """Advance bilateral (H_L, H_R) twins via ExactXAXB without H_R -> H_L shock."""
        cold = bool(is_reset) or (key not in self._pool)
        kl, kr = (int(k_cold), int(k_cold)) if cold else (int(k_warm[0]), int(k_warm[1]))
        with torch.no_grad():
            s_v1 = ganglion_l.last_anchor.detach().clone()
            g_l = ganglion_l.cfg.gamma if gamma_l is None else float(gamma_l)
            g_r = ganglion_r.cfg.gamma if gamma_r is None else float(gamma_r)

            # Block-lower-triangular: advance H_L independently of H_R (0 cross-stage shock)
            if ganglion_l.cp_state != "PNN_LOCKED":
                psi_l = ganglion_l.state
                for _ in range(kl):
                    psi_l, _ = ganglion_l.step(
                        state=psi_l,
                        anchor=ganglion_l.last_anchor,
                        gamma_override=g_l,
                        j_scale=j_mult,
                        sc_popout=sc_popout,
                    )
                ganglion_l.state.copy_(psi_l.detach())
            else:
                psi_l = ganglion_l.state

            # Unidirectional H_L -> H_R coupling via phase-preserving callosal sheaf transport
            anc_r = ganglion_r.last_anchor
            if bridge is not None and ganglion_l.cfg.manifold == "su2" and ganglion_r.cfg.manifold == "su2":
                n_s = min(psi_l.shape[0], anc_r.shape[0])
                act_l = ganglion_l.active_mask[:n_s].to(dtype=torch.float32)
                om_l = ganglion_l.omega_vec[:n_s, 2].to(dtype=torch.float32)
                om_bar_l = (om_l * act_l).sum() / act_l.sum().clamp(min=1.0)
                msg_l2r = bridge.transport_su2(
                    psi_l[:n_s].to(dtype=torch.float32),
                    om_l - om_bar_l,
                    direction="l2r",
                    dt=ganglion_l.cfg.dt,
                )
                anc_r = anc_r.clone()
                if sc_alert > 0.0:
                    anc_r[:n_s] = (1.0 - 0.15 * sc_alert) * anc_r[:n_s] + (0.15 * sc_alert) * msg_l2r.to(dtype=anc_r.dtype)
                else:
                    anc_r[:n_s] = 0.90 * anc_r[:n_s] + 0.10 * msg_l2r.to(dtype=anc_r.dtype)

            if ganglion_r.cp_state != "PNN_LOCKED":
                psi_r = ganglion_r.state
                for _ in range(kr):
                    psi_r, _ = ganglion_r.step(
                        state=psi_r,
                        anchor=anc_r,
                        gamma_override=g_r,
                        j_scale=j_mult,
                    )
                ganglion_r.state.copy_(psi_r.detach())
            else:
                psi_r = ganglion_r.state

            if bridge is not None:
                bridge.couple_pair(
                    ganglion_l,
                    ganglion_r,
                    dt=ganglion_l.cfg.dt,
                    sc_alert=sc_alert,
                    allow_r2l_anchor=False,
                )
            self._pool[key] = (s_v1, psi_l.detach().clone(), psi_r.detach().clone())
        return kl + kr


__all__ = [
    "HemisphereMode",
    "octonion_conj",
    "octonion_mul",
    "octonion_cross7",
    "octonion_associator",
    "octonion_three_body_associator_cut",
    "fano_reconstruct_7frame",
    "fano_killing_trace_check",
    "transverse_born_steer",
    "transverse_steering_cmi_bits",
    "lee_yang_zero_mode_commitment_split",
    "sedenion_partner",
    "sedenion_mul",
    "bilateral_16d_fold_observe",
    "decode_bilateral_left",
    "decode_bilateral_right",
    "evaluate_bilateral_16d_syndrome",
    "DualHemisphereController",
    "BilateralCallosalBridge",
    "CoupledExactXAXBPool",
    "bifundamental_moose_gauge_transform",
    "moose_kaluza_klein_spectrum",
    "Figure8SU2Moose",
    "godement_callosal_transport",
    "pack_maybe_spinor_sparse",
    "unpack_maybe_spinor_sparse",
    "naturality_prism_predict",
    "naturality_prism_split_defect",
    "augmentation_ideal_vacuum_guard",
    "transport_branch_to_base_b0",
    "real_branch_transport_merge",
    "simplex5_cubature84",
    "quaternionic_hopf_s4",
]


def godement_callosal_transport(
    u_left: Tensor,
    psi: Tensor,
    r_right: Tensor,
    *,
    tol: float = 1e-12,
) -> Dict[str, object]:
    """4D associative SU(2) Godement callosal interchange vs. 8D octonion async tear diagnostic.

    When trailing dim is 4: verifies (u * psi) * r == u * (psi * r) (barrier-free async updates).
    When trailing dim is 8: measures non-associative octonion tear ||(u*psi)*r - u*(psi*r)||.
    """
    dim = int(psi.shape[-1])
    ud = u_left.to(dtype=torch.float64)
    pd = psi.to(dtype=torch.float64)
    rd = r_right.to(dtype=torch.float64)
    if dim == 4:
        lhs = quat_mul(quat_mul(ud, pd), rd)
        rhs = quat_mul(ud, quat_mul(pd, rd))
    elif dim == 8:
        lhs = octonion_mul(octonion_mul(ud, pd), rd)
        rhs = octonion_mul(ud, octonion_mul(pd, rd))
    else:
        raise ValueError(f"Expected trailing dimension 4 (SU(2)) or 8 (Oct8), got {dim}")
    diff = lhs - rhs
    max_err = float(diff.abs().max().item())
    tear_norm = float(torch.linalg.norm(diff, dim=-1).max().item())
    return {
        "dim": dim,
        "lhs": lhs,
        "rhs": rhs,
        "max_err": max_err,
        "tear_norm": tear_norm,
        "barrier_free": max_err <= float(tol),
    }


def bifundamental_moose_gauge_transform(u_link: Tensor, g1: Tensor, g2: Tensor) -> Tensor:
    """Bi-fundamental SU(2) link gauge transform U' = g_1 U g_2* (hep-th/0104005)."""
    return quat_mul(quat_mul(g1, u_link), quat_conj(g2))


def moose_kaluza_klein_spectrum(n_sites: int = 8, f_s: float = 1.0) -> Dict[str, object]:
    """Compute N-site deconstructed 5D moose ring Laplacian eigenvalues vs. 4 f_s^2 sin^2(pi k / N)."""
    import math

    n = max(2, int(n_sites))
    fs2 = float(f_s) * float(f_s)
    eye = torch.eye(n, dtype=torch.float64)
    lap = fs2 * (2.0 * eye - torch.roll(eye, 1, 0) - torch.roll(eye, -1, 0))
    eigs = torch.linalg.eigvalsh(lap).sort().values
    expected = torch.tensor(
        sorted(4.0 * fs2 * (math.sin(math.pi * k / float(n)) ** 2) for k in range(n)),
        dtype=torch.float64,
    )
    return {
        "eigenvalues": eigs,
        "expected": expected,
        "max_err": float((eigs - expected).abs().max().item()),
        "n_sites": n,
        "f_s": float(f_s),
    }


class Figure8SU2Moose(nn.Module):
    """5-site figure-8 bilateral SU(2) moose with 8 B (4 x FP16) bi-fundamental links.

    Sites: W (central Witness/callosum hub), L1, L2 (left loop), R1, R2 (right loop).
    Directed edges (6 links x 8 B = 48 B total):
      0: (W, L1), 1: (L1, L2), 2: (L2, W),
      3: (W, R1), 4: (R1, R2), 5: (R2, W).
    """

    EDGES: Tuple[Tuple[int, int], ...] = (
        (0, 1),
        (1, 2),
        (2, 0),
        (0, 3),
        (3, 4),
        (4, 0),
    )

    def __init__(self, f_s: float = 0.25, seed: int = 2026) -> None:
        super().__init__()
        self.f_s: float = float(f_s)
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        w_init = torch.randn((len(self.EDGES), 3), generator=gen, dtype=torch.float32) * 0.08
        u_init = cayley_su2(w_init).to(dtype=torch.float16)
        self.register_buffer("links_fp16", u_init)

    @property
    def bytes_per_link(self) -> int:
        return int(4 * self.links_fp16.element_size())

    @property
    def nbytes(self) -> int:
        return int(self.links_fp16.numel() * self.links_fp16.element_size())

    def set_condensate_fs(self, f_s: float) -> float:
        self.f_s = max(0.0, float(f_s))
        return self.f_s

    def unit_links(self, dtype: torch.dtype = torch.float64) -> Tensor:
        u = self.links_fp16.to(dtype=dtype)
        return u / u.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    def covariant_transport(self, link_idx: int, q_src: Tensor) -> Tensor:
        u = self.unit_links(dtype=q_src.dtype).to(device=q_src.device)[int(link_idx) % len(self.EDGES)]
        return quat_mul(u, q_src)

    def figure8_energy(
        self,
        w: Tensor,
        l1: Tensor,
        l2: Tensor,
        r1: Tensor,
        r2: Tensor,
        *,
        f_s: Optional[float] = None,
        use_links: bool = False,
    ) -> Tensor:
        eff_fs = self.f_s if f_s is None else float(f_s)
        if eff_fs == 0.0:
            return torch.zeros(w.shape[:-1], dtype=torch.float64, device=w.device)
        sites = [t.to(dtype=torch.float64) for t in (w, l1, l2, r1, r2)]
        links = self.unit_links(dtype=torch.float64).to(device=w.device) if use_links else None
        acc = torch.zeros(w.shape[:-1], dtype=torch.float64, device=w.device)
        for idx, (a, b) in enumerate(self.EDGES):
            qb = quat_mul(links[idx], sites[b]) if links is not None else sites[b]
            diff = sites[a] - qb
            acc = acc + (diff * diff).sum(dim=-1)
        return (eff_fs * eff_fs) * acc

    def step_consensus(
        self,
        w: Tensor,
        l1: Tensor,
        l2: Tensor,
        r1: Tensor,
        r2: Tensor,
        *,
        dt: float = 0.05,
        f_s: Optional[float] = None,
        use_links: bool = False,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        eff_fs = self.f_s if f_s is None else float(f_s)
        if eff_fs == 0.0:
            return w, l1, l2, r1, r2
        orig_dtype = w.dtype
        sites = [t.to(dtype=torch.float64) for t in (w, l1, l2, r1, r2)]
        grads = [torch.zeros_like(s) for s in sites]
        links = self.unit_links(dtype=torch.float64).to(device=w.device) if use_links else None
        for idx, (a, b) in enumerate(self.EDGES):
            if links is not None:
                u = links[idx]
                qb = quat_mul(u, sites[b])
                diff = sites[a] - qb
                grads[a] = grads[a] + diff
                grads[b] = grads[b] - quat_mul(quat_conj(u), diff)
            else:
                diff = sites[a] - sites[b]
                grads[a] = grads[a] + diff
                grads[b] = grads[b] - diff
        step_k = float(dt) * (eff_fs * eff_fs)
        out = tuple((s - step_k * g).to(dtype=orig_dtype) for s, g in zip(sites, grads))
        return out  # type: ignore[return-value]


def lee_yang_zero_mode_commitment_split(
    phase_measure: Tensor,
    *,
    compare_measure: Optional[Tensor] = None,
    parity_tol: float = 1e-9,
) -> Dict[str, object]:
    """Lee-Yang S^1 zero-mode commitment split vs. Bernstein averaging blindness.

    Recovers macroscopic spontaneous commitment M from total mass sum(mu) (canceling
    zero-mean oscillatory background nu) while exposing alternating parity structure
    hidden under equal-mean Bernstein/Cesaro averages.
    """
    mu = phase_measure.to(dtype=torch.float64)
    n_pts = int(mu.shape[-1])
    zero_mode_mass = mu.sum(dim=-1)
    mean_value = mu.mean(dim=-1)
    alt = (-1.0) ** torch.arange(n_pts, dtype=torch.float64, device=mu.device)
    alternating_parity = (mu * alt).sum(dim=-1)
    oscillatory_detected = bool((alternating_parity.abs() > float(parity_tol)).any().item())

    mean_diff = torch.zeros_like(mean_value)
    parity_diff = torch.zeros_like(alternating_parity)
    bernstein_blind = False
    if compare_measure is not None:
        cmp_mu = compare_measure.to(device=mu.device, dtype=torch.float64)
        mean_diff = (mean_value - cmp_mu.mean(dim=-1)).abs()
        cmp_parity = (cmp_mu * alt).sum(dim=-1)
        parity_diff = (alternating_parity - cmp_parity).abs()
        bernstein_blind = bool(
            (mean_diff <= float(parity_tol)).all().item()
            and (parity_diff > float(parity_tol)).any().item()
        )

    return {
        "zero_mode_mass": zero_mode_mass,
        "mean_value": mean_value,
        "alternating_parity": alternating_parity,
        "oscillatory_detected": oscillatory_detected,
        "mean_diff": mean_diff,
        "parity_diff": parity_diff,
        "bernstein_blind_oscillation": bernstein_blind,
    }
