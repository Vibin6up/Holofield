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
"""Three-factor neuromodulation, OpAL* D1/D2 gating, Tashiro survival, EFE & zero-BPTT credit.

Implements:
  - Yagishita (2014) delayed band-pass eligibility trace (0.0 gain at Delta_t == 0).
  - Keramati & Gutkin (2014) convex multi-drive Homeostatic RL + PVN-OXT->VTA prosocial gate.
  - Jaskir & Frank (2023) OpAL* D1 Go / D2 No-Go opponent actor + Beta meta-critic.
  - Tashiro (2006) cohort-competitive NMDA survival with quiescent-idle safety pause.
  - G3F grouped-eigenvalue wave-bus trace buffer (< 512 B) + RFLO/e-prop online credit.
  - Doya-Caligiore closed-form continuous Expected Free Energy (EFE) & disynaptic precision.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import torch
from torch import Tensor


class YagishitaEligibilityTrace:
    """Strict causal difference-of-exponentials trace (0.0 gain at Delta_t == 0).

    e_rise(t) = alpha_r * e_rise(t-1) + F(t)
    e_slow(t) = alpha_d * e_slow(t-1) + F(t)
    e_tilde(t) = max(0, e_slow(t-1) - e_rise(t-1))  [peak at Delta_t in [1, 3]]
    """

    def __init__(self, shape: Tuple[int, ...], alpha_rise: float = 0.25, alpha_slow: float = 0.72) -> None:
        self.alpha_rise = alpha_rise
        self.alpha_slow = alpha_slow
        self.e_rise = torch.zeros(shape, dtype=torch.float32)
        self.e_slow = torch.zeros(shape, dtype=torch.float32)

    def reset(self) -> None:
        self.e_rise.zero_()
        self.e_slow.zero_()

    def step(self, activity: Tensor) -> Tensor:
        """Return causal eligibility evaluated at t-1 (strictly 0.0 on first impulse step)."""
        elig = torch.clamp(self.e_slow - self.e_rise, min=0.0).clone()
        act = activity.to(dtype=self.e_rise.dtype)
        self.e_rise = self.alpha_rise * self.e_rise + act
        self.e_slow = self.alpha_slow * self.e_slow + act
        return elig


@dataclass
class HomeostaticDrives:
    """Three separate interoceptive meters: Hunger, Thirst, and Sleep Pressure (A / P_sleep)."""

    hunger: float = 0.25
    thirst: float = 0.25
    sleep_pressure: float = 0.10
    setpoint: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    weights: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    n_exp: float = 4.0
    m_exp: float = 2.0

    def as_vector(self) -> List[float]:
        return [self.hunger, self.thirst, self.sleep_pressure]

    def drive_cost(self) -> float:
        """Keramati & Gutkin (2014) convex multi-drive potential D(H) = m * (sum w_i |h_i - h_i*|^n)^(1/m)."""
        vals = self.as_vector()
        acc = 0.0
        for h, hs, w in zip(vals, self.setpoint, self.weights):
            acc += w * (abs(h - hs) ** self.n_exp)
        return self.m_exp * (acc ** (1.0 / self.m_exp))

    def step_metabolism(self, dh: float = 0.02, dt: float = 0.025) -> None:
        self.hunger = min(1.0, self.hunger + dh)
        self.thirst = min(1.0, self.thirst + dt)


def compute_vta_rpe(
    self_drive_prev: float,
    self_drive_curr: float,
    partner_drive_prev: float = 0.0,
    partner_drive_curr: float = 0.0,
    cerebellar_err_drop: float = 0.0,
    in_contingent_social_window: bool = False,
    danger_present: bool = False,
    w_prosocial: float = 0.5,
    kappa_prog: float = 0.2,
    v_curr: float = 0.0,
    v_next: float = 0.0,
    gamma_rl: float = 0.9,
) -> float:
    """Unified VTA dopamine RPE = self HRL + oxytocin-gated partner relief + predictive mastery."""
    r_self = self_drive_prev - self_drive_curr
    g_oxt = w_prosocial * (1.0 if in_contingent_social_window else 0.0) * (0.0 if danger_present else 1.0)
    r_soc = g_oxt * (partner_drive_prev - partner_drive_curr)
    r_prog = kappa_prog * cerebellar_err_drop
    r_total = r_self + r_soc + r_prog
    return r_total + gamma_rl * v_next - v_curr


class OpALStarGate:
    """Striatal D1 (Go) / D2 (No-Go) opponent actor with leaky Beta meta-critic (+16 B state).

    Negative RPE (e.g. danger) amplifies D2 No-Go suppression WITHOUT erasing factual Holon recall.
    """

    def __init__(
        self,
        n_actions: int = 8,
        alpha_g: float = 0.25,
        alpha_n: float = 0.30,
        beta_base: float = 1.0,
        richness_s: float = 1.2,
        zeta: float = 0.92,
        sigma_conf: float = 0.28,
        g_max: float = 6.0,
        eps: float = 0.05,
    ) -> None:
        self.n_actions = n_actions
        self.alpha_g = alpha_g
        self.alpha_n = alpha_n
        self.beta_base = beta_base
        self.richness_s = richness_s
        self.zeta = zeta
        self.sigma_conf = sigma_conf
        self.g_max = g_max
        self.eps = eps
        self.go = torch.ones((n_actions,), dtype=torch.float32)
        self.nogo = torch.ones((n_actions,), dtype=torch.float32)
        # +16 B leaky Beta meta-critic counts
        self.eta_pos: float = 2.0
        self.eta_neg: float = 2.0

    @property
    def rho(self) -> float:
        tot = self.eta_pos + self.eta_neg
        mu = self.eta_pos / tot
        var = (self.eta_pos * self.eta_neg) / (tot * tot * (tot + 1.0))
        if math.sqrt(max(0.0, var)) >= self.sigma_conf:
            return 0.0
        return self.richness_s * (mu - 0.5)

    def update(self, action_idx: int, da_rpe: float, eligibility: float = 1.0) -> None:
        if eligibility <= 0.0:
            return
        g_val = float(self.go[action_idx].item())
        n_val = float(self.nogo[action_idx].item())
        g_next = g_val + self.alpha_g * g_val * da_rpe * eligibility
        n_next = n_val + self.alpha_n * n_val * (-da_rpe) * eligibility
        self.go[action_idx] = max(self.eps, min(self.g_max, g_next))
        self.nogo[action_idx] = max(self.eps, min(self.g_max, n_next))
        self.eta_pos = self.zeta * self.eta_pos + (1.0 if da_rpe > 0.0 else 0.0)
        self.eta_neg = self.zeta * self.eta_neg + (1.0 if da_rpe <= 0.0 else 0.0)

    def action_value(self, action_idx: int) -> float:
        r = self.rho
        beta_g = self.beta_base * max(0.0, 1.0 + r)
        beta_n = self.beta_base * max(0.0, 1.0 - r)
        return beta_g * float(self.go[action_idx].item()) - beta_n * float(self.nogo[action_idx].item())

    def pag_gate(self, action_idx: int, pvmn_drive: float, corollary_cos: float, theta_pag: float = 0.0, tau_self: float = 0.75) -> bool:
        return self.action_value(action_idx) > theta_pag and pvmn_drive > 0.0 and corollary_cos >= tau_self


def tashiro_rem_survival(
    survival_credits: Tensor,
    immature_mask: Tensor,
    theta_surv: float = 0.5,
    eps_idle: float = 0.05,
) -> Dict[str, object]:
    """Tashiro (2006) cohort-competitive NMDA survival with quiescent-period safety.

    If cohort mean < eps_idle, pauses apoptosis so valid nursery units are never killed
    simply because the environment was quiet.
    """
    idx = immature_mask.nonzero(as_tuple=False).flatten()
    if idx.numel() == 0:
        return {"paused_idle": False, "survive": [], "prune": [], "cohort_mean": 0.0}
    cohort = survival_credits[idx]
    cohort_mean = float(cohort.mean().item())
    if cohort_mean < eps_idle:
        return {
            "paused_idle": True,
            "survive": [int(i.item()) for i in idx],
            "prune": [],
            "cohort_mean": cohort_mean,
        }
    thresh = theta_surv * cohort_mean
    survive: List[int] = []
    prune: List[int] = []
    for i in idx:
        ii = int(i.item())
        if float(survival_credits[ii].item()) >= thresh:
            survive.append(ii)
        else:
            prune.append(ii)
    return {"paused_idle": False, "survive": survive, "prune": prune, "cohort_mean": cohort_mean}


class G3FWaveTraceBuffer:
    """Grouped-eigenvalue wave-bus eligibility traces (< 512 B total, Aslanoglu 2026).

    Reuses L=8 RNS frequencies + 2 DIWD decay bands = 10 complex slots per tap.
    """

    def __init__(self, n_groups: int = 10, n_taps: int = 4) -> None:
        self.n_groups = n_groups
        self.n_taps = n_taps
        # 10 * 4 * 2 (re, im) * 4 bytes = 320 bytes < 512 B
        self.re = torch.zeros((n_taps, n_groups), dtype=torch.float32)
        self.im = torch.zeros((n_taps, n_groups), dtype=torch.float32)

    @property
    def nbytes(self) -> int:
        return (self.re.numel() + self.im.numel()) * self.re.element_size()

    def step(self, tap_idx: int, drive_re: Tensor, decay: float = 0.85, angle: float = 0.4) -> None:
        c = math.cos(angle) * decay
        s = math.sin(angle) * decay
        r = self.re[tap_idx]
        i = self.im[tap_idx]
        self.re[tap_idx] = r * c - i * s + drive_re
        self.im[tap_idx] = r * s + i * c


def closed_form_efe(
    mu_meters: Tensor,
    pi_c_diag: Tensor,
    sigma_meters_diag: Tensor,
    sigma_state: Tensor,
    obs_info_matrix: Tensor,
    action_cost: float = 0.0,
    risk_sensitive_quartic: bool = False,
) -> float:
    """Zero-Monte-Carlo continuous Expected Free Energy (Friston / Parr et al. 2022).

    G_tau = 0.5 * (mu^T Pi_C mu + Tr(Pi_C Sigma_m))
          - 0.5 * log det(I + Sigma_s @ J_o^T Sigma_o^{-1} J_o)
          + action_cost
    When risk_sensitive_quartic=True, uses the exact Gaussian 4th-moment potential
    E[x^4] = mu^4 + 6*mu^2*sigma^2 + 3*sigma^4 matching Keramati & Gutkin (2014).
    Lower G_tau is better. Unifies physical detours and '?' / 'where' queries.
    """
    m64 = mu_meters.to(dtype=torch.float64)
    p64 = pi_c_diag.to(dtype=torch.float64)
    sm64 = sigma_meters_diag.to(dtype=torch.float64)
    if risk_sensitive_quartic:
        m2 = m64 * m64
        quartic = m2 * m2 + 6.0 * m2 * sm64 + 3.0 * sm64 * sm64
        pragmatic = 0.5 * float((quartic * p64).sum().item())
    else:
        pragmatic = 0.5 * float(((m64 * m64 + sm64) * p64).sum().item())

    ss64 = sigma_state.to(dtype=torch.float64)
    io64 = obs_info_matrix.to(dtype=torch.float64)
    d = ss64.shape[0]
    if d == 2:
        # Fast closed-form 2x2 det(I + Sigma_s @ I_o) without LAPACK slogdet overhead
        m00 = 1.0 + float(ss64[0, 0] * io64[0, 0] + ss64[0, 1] * io64[1, 0])
        m01 = float(ss64[0, 0] * io64[0, 1] + ss64[0, 1] * io64[1, 1])
        m10 = float(ss64[1, 0] * io64[0, 0] + ss64[1, 1] * io64[1, 0])
        m11 = 1.0 + float(ss64[1, 0] * io64[0, 1] + ss64[1, 1] * io64[1, 1])
        det2 = max(1e-18, abs(m00 * m11 - m01 * m10))
        epistemic_gain = 0.5 * math.log(det2)
    else:
        eye = torch.eye(d, dtype=torch.float64, device=ss64.device)
        mat = eye + ss64 @ io64
        _, logdet = torch.linalg.slogdet(mat)
        epistemic_gain = 0.5 * float(logdet.item())
    return pragmatic - epistemic_gain + action_cost


def cerebello_striatal_precision(beta_0: float, cerebellar_err_norm: float) -> float:
    """Disynaptic cerebello-striatal precision shortcut (Caligiore et al., 2017)."""
    return beta_0 / (1.0 + cerebellar_err_norm * cerebellar_err_norm)


__all__ = [
    "YagishitaEligibilityTrace",
    "HomeostaticDrives",
    "compute_vta_rpe",
    "OpALStarGate",
    "tashiro_rem_survival",
    "G3FWaveTraceBuffer",
    "closed_form_efe",
    "cerebello_striatal_precision",
]
