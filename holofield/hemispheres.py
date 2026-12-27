# Copyright 2026 Vibin6up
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
from typing import Dict, Literal

import torch
from torch import Tensor

from holofield.spinor_math import poincare_to_su2_cayley

HemisphereMode = Literal["LOGIC", "CREATIVE", "BALANCED"]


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
        """Bridge Logic h3 -> SU(2) and compute callosal coherence + modulation factors."""
        with torch.no_grad():
            h3_mean = pfc_h3_state.to(dtype=torch.float32).mean(dim=0, keepdim=True)
            h3_sq = float((h3_mean * h3_mean).sum().item())
            if self.curvature_c * h3_sq > 0.99:
                h3_mean = h3_mean * (0.95 / max(1e-6, (self.curvature_c * h3_sq) ** 0.5))
            q_logic = poincare_to_su2_cayley(h3_mean, c=self.curvature_c).squeeze(0)
            q_logic = q_logic / q_logic.norm().clamp_min(1e-6)

            q_creat = social_su2_state.to(dtype=torch.float32).mean(dim=0)
            q_creat = q_creat / q_creat.norm().clamp_min(1e-6)

            coh = float((q_logic * q_creat).sum().abs().item())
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
            "dominant": self.dominant,
            "creative_breakthroughs": int(self.creative_breakthroughs),
            "logic_verifications": int(self.logic_verifications),
        }


__all__ = ["HemisphereMode", "DualHemisphereController"]
