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
from typing import TYPE_CHECKING, Dict, Literal

import torch
from torch import Tensor

from holofield.spinor_math import (
    clamp_poincare_rational,
    hopf_project_s2,
    poincare_to_su2_cayley,
    quat_mul,
    su2_to_poincare_cayley,
)

if TYPE_CHECKING:
    from holofield.holosphere import Holosphere

HemisphereMode = Literal["LOGIC", "CREATIVE", "BALANCED"]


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


__all__ = ["HemisphereMode", "DualHemisphereController"]
