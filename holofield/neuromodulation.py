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
from typing import Dict, List, Sequence, Tuple

import numpy as np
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
    """Interoceptive meters: Hunger, Thirst, Sleep Pressure, Thermal Comfort, Wetness & Pain."""

    hunger: float = 0.25
    thirst: float = 0.25
    sleep_pressure: float = 0.10
    setpoint: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    weights: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    n_exp: float = 4.0
    m_exp: float = 2.0
    # Stage S1 Sanctuary interoceptive state (defaults thermoneutral, dry, pain-free)
    body_temp_c: float = 25.0
    temp_target_c: float = 25.0
    coat_wetness: float = 0.0
    pain_nociception: float = 0.0
    circadian_phase: float = 0.25  # 0=midnight, 0.25=dawn, 0.5=noon, 0.75=dusk

    def as_vector(self) -> List[float]:
        return [self.hunger, self.thirst, self.sleep_pressure]

    def thermal_discomfort(self) -> float:
        """0.0 inside [target-3C, target+3C], scaling linearly to 1.0 over 15C beyond band."""
        dev = abs(float(self.body_temp_c) - float(self.temp_target_c))
        if dev <= 3.0:
            return 0.0
        return min(1.0, (dev - 3.0) / 15.0)

    def drive_cost(self) -> float:
        """Keramati & Gutkin (2014) convex multi-drive potential D(H) = m * (sum w_i |h_i - h_i*|^n)^(1/m)."""
        vals = self.as_vector()
        acc = 0.0
        for h, hs, w in zip(vals, self.setpoint, self.weights):
            acc += w * (abs(h - hs) ** self.n_exp)
        return self.m_exp * (acc ** (1.0 / self.m_exp))

    def extended_drive_cost(self) -> float:
        """Homeostatic cost including thermal discomfort, coat wetness & fall/impact pain."""
        return (
            self.drive_cost()
            + 0.85 * self.thermal_discomfort()
            + 0.55 * max(0.0, min(1.0, float(self.coat_wetness)))
            + 1.40 * max(0.0, min(1.0, float(self.pain_nociception)))
        )

    def step_metabolism(self, dh: float = 0.02, dt: float = 0.025) -> None:
        self.hunger = min(1.0, self.hunger + dh)
        self.thirst = min(1.0, self.thirst + dt)

    def step_ecological_metabolism(
        self,
        *,
        dt: float,
        day_length_sec: float,
        exertion: float = 0.0,
        resting: bool = False,
    ) -> None:
        """Day-normalized metabolism: each marmoset burns ~0.80 hunger/day (needs ~1 fruit/day)."""
        d_phase = max(1e-5, float(dt)) / max(10.0, float(day_length_sec))
        shiver = self.thermal_discomfort()
        ex = max(0.0, min(1.5, float(exertion)))
        rest_mult_h = 0.45 if resting else 1.0
        rest_mult_t = 0.50 if resting else 1.0
        self.hunger = min(1.0, float(self.hunger) + (0.78 + 0.18 * ex + 0.22 * shiver) * rest_mult_h * d_phase)
        self.thirst = min(1.0, float(self.thirst) + (0.92 + 0.15 * ex) * rest_mult_t * d_phase)

    def stamina_speed_factor(self) -> float:
        """Stamina multiplier in [0.45, 1.0] penalizing starvation, thirst, fatigue & cold."""
        pen_h = 0.22 * max(0.0, (float(self.hunger) - 0.78) / 0.22)
        pen_t = 0.18 * max(0.0, (float(self.thirst) - 0.82) / 0.18)
        pen_s = 0.22 * max(0.0, (float(self.sleep_pressure) - 0.80) / 0.20)
        pen_c = 0.15 * self.thermal_discomfort()
        return max(0.45, min(1.0, 1.0 - pen_h - pen_t - pen_s - pen_c))

    def step_environment(
        self,
        ambient_temp_c: float,
        *,
        raining: bool = False,
        snowing: bool = False,
        under_roof: bool = True,
        impact_impulse: float = 0.0,
        dt: float = 0.08,
        day_length_sec: float = 900.0,
        huddle_neighbors: int = 0,
        exertion: float = 0.0,
        resting: bool = False,
        ecological_v45: bool = False,
    ) -> Dict[str, float]:
        """Advance physical thermal, wetness, fall-pain, fatigue & circadian interoception."""
        dt_f = max(1e-4, float(dt))
        cost_prev = self.extended_drive_cost()
        d_phase = dt_f / max(10.0, float(day_length_sec))
        self.circadian_phase = (float(self.circadian_phase) + d_phase) % 1.0
        sun_elev = -math.cos(2.0 * math.pi * self.circadian_phase)

        # Wetness rises in open rain/snow and dries fastest under a warm roof (hearth)
        if (raining or snowing) and not under_roof:
            wet_rate = 0.09 if raining else 0.05
            self.coat_wetness = min(1.0, float(self.coat_wetness) + wet_rate * dt_f)
        else:
            dry_base = 0.06 if (under_roof and float(ambient_temp_c) >= 22.0) else (0.03 if under_roof else 0.015)
            self.coat_wetness = max(0.0, float(self.coat_wetness) - dry_base * dt_f)

        if ecological_v45:
            # Stronger wet-chill, faster outdoor loss/gain & Callithrix social huddling warmth capped near comfort
            raw_amb = float(ambient_temp_c) - 7.5 * float(self.coat_wetness)
            huddle_bonus = 2.8 * min(3, max(0, int(huddle_neighbors)))
            eff_temp = min(max(raw_amb, float(self.temp_target_c) + 1.0), raw_amb + huddle_bonus)
            relax = 1.0 - math.exp(-0.22 * dt_f)
            self.body_temp_c = float(self.body_temp_c) + relax * (eff_temp - float(self.body_temp_c))
            imp = max(0.0, float(impact_impulse))
            pain_decay = math.exp((-1.1 if resting else -0.5) * dt_f)
            self.pain_nociception = float(self.pain_nociception) * pain_decay
            if imp > 0.35:
                self.pain_nociception = min(1.0, self.pain_nociception + min(1.0, (imp - 0.35) * 0.72))
            if resting:
                clear_rate = 3.4 if under_roof else 2.3
                self.sleep_pressure = max(0.0, float(self.sleep_pressure) - clear_rate * d_phase)
            else:
                ex = max(0.0, min(1.5, float(exertion)))
                night_add = 0.38 if sun_elev < 0.0 else 0.0
                gain_rate = 0.68 + 0.30 * ex + 0.22 * self.thermal_discomfort() + night_add
                self.sleep_pressure = min(1.0, float(self.sleep_pressure) + gain_rate * d_phase)
        else:
            # Legacy v4.4 physics preserved identically for backward compatibility
            eff_temp = float(ambient_temp_c) - 5.0 * float(self.coat_wetness)
            relax = 1.0 - math.exp(-0.08 * dt_f)
            self.body_temp_c = float(self.body_temp_c) + relax * (eff_temp - float(self.body_temp_c))

            imp = max(0.0, float(impact_impulse))
            self.pain_nociception = float(self.pain_nociception) * math.exp(-0.5 * dt_f)
            if imp > 0.35:
                self.pain_nociception = min(1.0, self.pain_nociception + min(1.0, (imp - 0.35) * 0.65))

            if sun_elev < 0.0:
                self.sleep_pressure = min(1.0, float(self.sleep_pressure) + 0.0008 * dt_f)

        cost_curr = self.extended_drive_cost()
        return {
            "cost_prev": float(cost_prev),
            "cost_curr": float(cost_curr),
            "reward_delta": float(cost_prev - cost_curr),
            "thermal_discomfort": float(self.thermal_discomfort()),
            "coat_wetness": float(self.coat_wetness),
            "pain_nociception": float(self.pain_nociception),
            "body_temp_c": float(self.body_temp_c),
            "circadian_phase": float(self.circadian_phase),
            "sun_elev": float(sun_elev),
        }

    def as_sanctuary_dict(self) -> Dict[str, float]:
        return {
            "hunger": round(float(self.hunger), 4),
            "thirst": round(float(self.thirst), 4),
            "sleep_pressure": round(float(self.sleep_pressure), 4),
            "body_temp_c": round(float(self.body_temp_c), 2),
            "thermal_discomfort": round(float(self.thermal_discomfort()), 4),
            "coat_wetness": round(float(self.coat_wetness), 4),
            "pain_nociception": round(float(self.pain_nociception), 4),
            "circadian_phase": round(float(self.circadian_phase), 4),
        }


def convex_homeostatic_rpe(cost_prev: float, cost_curr: float, scale: float = 1.6) -> float:
    """Convex homeostatic relief reward: scale * (cost_prev^2 - cost_curr^2)."""
    cp = max(0.0, float(cost_prev))
    cc = max(0.0, float(cost_curr))
    return float(scale) * (cp * cp - cc * cc)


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

    def update(
        self,
        action_idx: int,
        da_rpe: float,
        eligibility: float = 1.0,
        zeta_override: float | None = None,
    ) -> None:
        if eligibility <= 0.0:
            return
        g_val = float(self.go[action_idx].item())
        n_val = float(self.nogo[action_idx].item())
        g_next = g_val + self.alpha_g * g_val * da_rpe * eligibility
        n_next = n_val + self.alpha_n * n_val * (-da_rpe) * eligibility
        self.go[action_idx] = max(self.eps, min(self.g_max, g_next))
        self.nogo[action_idx] = max(self.eps, min(self.g_max, n_next))
        z = self.zeta if zeta_override is None else max(0.05, min(1.0, float(zeta_override)))
        self.eta_pos = z * self.eta_pos + (1.0 if da_rpe > 0.0 else 0.0)
        self.eta_neg = z * self.eta_neg + (1.0 if da_rpe <= 0.0 else 0.0)

    def relax_toward_baseline(self, rate: float = 0.002) -> None:
        """Gentle homeostatic elasticity decaying extreme Go/No-Go scars back toward 1.0."""
        r = max(0.0, min(1.0, float(rate)))
        if r <= 0.0:
            return
        self.go.mul_(1.0 - r).add_(r * 1.0)
        self.nogo.mul_(1.0 - r).add_(r * 1.0)
        self.eta_pos = (1.0 - r) * self.eta_pos + r * 2.0
        self.eta_neg = (1.0 - r) * self.eta_neg + r * 2.0

    def apply_ne_reset(self, ne_level: float) -> None:
        """Contract Beta meta-critic & Go/No-Go inertia toward neutral prior on NE spike."""
        ne = max(0.0, min(1.0, float(ne_level)))
        if ne <= 0.0:
            return
        k_meta = 0.75 * ne
        self.eta_pos = (1.0 - k_meta) * self.eta_pos + k_meta * 2.0
        self.eta_neg = (1.0 - k_meta) * self.eta_neg + k_meta * 2.0
        k_act = 0.45 * ne
        self.go.mul_(1.0 - k_act).add_(k_act * 1.0)
        self.nogo.mul_(1.0 - k_act).add_(k_act * 1.0)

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


class NeocorticalBTSPTrace:
    """Single-shot L5 plateau neocortical BTSP trace clocked by intrinsic delta_tau_cog.

    Decays strictly by exp(-delta_tau_cog / tau_et) so blank-wall idle ticks
    (V_diamond == 0 -> delta_tau_cog == 0) preserve working-memory eligibility traces
    while fixed wall-clock decay washes out.
    """

    def __init__(
        self,
        n_pre: int = 32,
        tau_et: float = 6.0,
        tau_is: float = 3.5,
    ) -> None:
        self.n_pre = int(n_pre)
        self.tau_et = float(tau_et)
        self.tau_is = float(tau_is)
        self.e_trace = torch.zeros((self.n_pre,), dtype=torch.float32)
        self.is_trace: float = 0.0
        self.plateau_events: int = 0

    @property
    def nbytes(self) -> int:
        return int(self.e_trace.numel() * self.e_trace.element_size() + 4)

    def reset(self) -> None:
        self.e_trace.zero_()
        self.is_trace = 0.0

    def step(self, pre_act: Tensor | None = None, delta_tau_cog: float = 0.0) -> Tensor:
        """Advance eligibility decay strictly in intrinsic causal-diamond proper time."""
        dt = max(0.0, float(delta_tau_cog))
        if dt > 0.0:
            self.e_trace.mul_(math.exp(-dt / max(1e-6, self.tau_et)))
            self.is_trace *= math.exp(-dt / max(1e-6, self.tau_is))
        if pre_act is not None:
            pa = pre_act.detach().to(dtype=torch.float32, device="cpu").reshape(-1)
            n = min(self.n_pre, pa.numel())
            self.e_trace[:n] = torch.clamp(self.e_trace[:n] + pa[:n], -2.0, 2.0)
        return self.e_trace

    def trigger_plateau(
        self,
        post_soliton: Tensor,
        weight_mat: Tensor,
        lr: float = 0.18,
    ) -> float:
        """Collapse a single-shot rank-1 BTSP synaptic update upon L5 BAC plateau ignition."""
        self.plateau_events += 1
        self.is_trace = 1.0
        post = post_soliton.detach().to(dtype=weight_mat.dtype, device=weight_mat.device).reshape(-1)
        pre = self.e_trace.to(dtype=weight_mat.dtype, device=weight_mat.device)
        m_r = min(weight_mat.shape[0], post.numel())
        m_c = min(weight_mat.shape[1], pre.numel())
        delta = float(lr) * torch.outer(post[:m_r], pre[:m_c])
        with torch.no_grad():
            weight_mat[:m_r, :m_c].add_(delta)
        return float(delta.norm().item())


def closed_form_efe(
    mu_meters: Tensor,
    pi_c_diag: Tensor,
    sigma_meters_diag: Tensor,
    sigma_state: Tensor,
    obs_info_matrix: Tensor,
    action_cost: float = 0.0,
    risk_sensitive_quartic: bool = False,
    born_value_bonus: float = 0.0,
    dissonance_drive: float = 0.0,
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
    epistemic_eff = epistemic_gain * (1.0 + max(0.0, float(dissonance_drive)))
    return pragmatic - epistemic_eff + action_cost - float(born_value_bonus)


def cerebello_striatal_precision(beta_0: float, cerebellar_err_norm: float) -> float:
    """Disynaptic cerebello-striatal precision shortcut (Caligiore et al., 2017)."""
    return beta_0 / (1.0 + cerebellar_err_norm * cerebellar_err_norm)


class NeuromodulatorQuadrant:
    """Exact 32-byte packed 4-neuromodulator quadrant state (Yu & Dayan 2005; Harkin et al. Nature 2025).

    Packed FP32[8] layout (32 B; combined with 56 B m_astro on 14-ganglion brains = 88 B total):
      [0] ach               — expected uncertainty, gates WaveBus ENCODE vs RETRIEVE
      [1] ne                — unexpected uncertainty (hazard ratio), triggers autonomous resets
      [2] serotonin         — prospective value tonic level (Harkin Nature 2025)
      [3] expected_err_ema  — slow baseline prediction error (damped during NE spikes)
      [4] hazard_ema        — smoothed Bayesian surprise hazard ratio
      [5] value_ema         — slow baseline state value
      [6] gamma_rl          — 5-HT-modulated temporal discount in [0.65, 0.97]
      [7] beta_n_scale      — 5-HT-modulated patience/No-Go scale in [0.80, 1.20]
    """

    def __init__(self) -> None:
        self.buf = np.zeros((8,), dtype=np.float32)
        self.reset()

    def reset(self) -> None:
        self.buf[0] = 0.50  # ach
        self.buf[1] = 0.00  # ne
        self.buf[2] = 0.50  # serotonin
        self.buf[3] = 0.15  # expected_err_ema
        self.buf[4] = 0.00  # hazard_ema
        self.buf[5] = 0.00  # value_ema
        self.buf[6] = 0.90  # gamma_rl
        self.buf[7] = 1.00  # beta_n_scale

    @property
    def nbytes(self) -> int:
        return int(self.buf.nbytes)

    @property
    def ach(self) -> float:
        return float(self.buf[0])

    @property
    def ne(self) -> float:
        return float(self.buf[1])

    @property
    def serotonin(self) -> float:
        return float(self.buf[2])

    @property
    def expected_err_ema(self) -> float:
        return float(self.buf[3])

    @property
    def hazard_ema(self) -> float:
        return float(self.buf[4])

    @property
    def value_ema(self) -> float:
        return float(self.buf[5])

    @property
    def gamma_rl(self) -> float:
        return float(self.buf[6])

    @property
    def beta_n_scale(self) -> float:
        return float(self.buf[7])

    def update(
        self,
        pred_err: float,
        value_now: float = 0.0,
        drive_cost: float = 0.0,
        surprise_shock: float = 0.0,
        alpha_exp: float = 0.08,
        alpha_val: float = 0.10,
    ) -> Dict[str, float]:
        """Update ACh, NE, and 5-HT from current prediction error, shock, value, and drive cost."""
        abs_err = abs(float(pred_err))
        denom = max(0.08, float(self.buf[3]))
        hazard = (abs_err + max(0.0, float(surprise_shock))) / denom
        ne = max(0.0, min(1.0, 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, 1.8 * (hazard - 2.2)))))))
        # Suppress slow expected-uncertainty baseline poisoning during acute NE spikes
        lr_exp = alpha_exp * (1.0 - 0.85 * ne)
        exp_new = max(0.04, (1.0 - lr_exp) * float(self.buf[3]) + lr_exp * abs_err)
        ach = max(0.10, min(0.95, 0.25 + 0.70 * (exp_new / (exp_new + 0.35))))
        haz_ema = 0.75 * float(self.buf[4]) + 0.25 * hazard

        # Harkin et al. (Nature 2025): prospective value coding drives 5-HT -> gamma_rl
        v_now = float(value_now)
        v_ema_new = (1.0 - alpha_val) * float(self.buf[5]) + alpha_val * v_now
        prospective = v_ema_new + 0.60 * (v_now - v_ema_new) - 0.50 * max(0.0, float(drive_cost))
        serotonin = 1.0 / (1.0 + math.exp(-max(-12.0, min(12.0, 1.5 * prospective))))
        gamma_rl = 0.65 + 0.32 * serotonin
        beta_n_scale = 0.80 + 0.40 * serotonin

        self.buf[0] = np.float32(ach)
        self.buf[1] = np.float32(ne)
        self.buf[2] = np.float32(serotonin)
        self.buf[3] = np.float32(exp_new)
        self.buf[4] = np.float32(haz_ema)
        self.buf[5] = np.float32(v_ema_new)
        self.buf[6] = np.float32(gamma_rl)
        self.buf[7] = np.float32(beta_n_scale)
        return {
            "ach": ach,
            "ne": ne,
            "serotonin": serotonin,
            "gamma_rl": gamma_rl,
            "beta_n_scale": beta_n_scale,
            "hazard": hazard,
        }

    def state_dict(self) -> Dict[str, object]:
        return {"buf": self.buf.tolist()}

    def load_state_dict(self, data: Dict[str, object]) -> None:
        raw = data.get("buf")
        if isinstance(raw, list) and len(raw) == 8:
            self.buf[:] = np.array([float(x) for x in raw], dtype=np.float32)

    def witness_orthogonal_probe(
        self,
        q: Tensor,
        reward_vec: Tensor,
        collinear_eta: float = 0.25,
    ) -> Dict[str, Tensor]:
        """Project reward/evaluative perturbation orthogonal to C2 Witness q (zero buf bytes)."""
        return reward_orthogonal_witness_lock(
            q,
            reward_vec,
            project_orthogonal=True,
            collinear_eta=collinear_eta,
        )


class BeliefSuccessorFeatures:
    """Belief-space Successor Features & GPI (Barreto et al., NeurIPS 2017; exact 4 KiB M_SR)."""

    def __init__(
        self,
        d_phi: int = 32,
        alpha_sr: float = 0.15,
        alpha_w: float = 0.10,
    ) -> None:
        self.d_phi = int(d_phi)
        self.alpha_sr = float(alpha_sr)
        self.alpha_w = float(alpha_w)
        self.M_sr = torch.eye(self.d_phi, dtype=torch.float32)  # 32*32*4 = 4,096 B exact
        self.w_reward = torch.zeros((self.d_phi,), dtype=torch.float32)

    @property
    def nbytes(self) -> int:
        return int(self.M_sr.numel() * self.M_sr.element_size())

    def reset(self) -> None:
        self.M_sr.copy_(torch.eye(self.d_phi, dtype=torch.float32))
        self.w_reward.zero_()

    def _fit_phi(self, phi: Tensor) -> Tensor:
        p = phi.detach().to(dtype=torch.float32, device=self.M_sr.device).reshape(-1)
        if p.numel() == self.d_phi:
            return p
        out = torch.zeros((self.d_phi,), dtype=torch.float32, device=self.M_sr.device)
        n = min(self.d_phi, int(p.numel()))
        out[:n] = p[:n]
        return out

    def predict_psi(self, phi: Tensor) -> Tensor:
        """Predict discounted expected future features psi(s) = M_SR @ phi(s)."""
        return self.M_sr @ self._fit_phi(phi)

    def value(self, phi: Tensor, w_drive: Tensor | None = None) -> float:
        """Evaluate linear belief value V(s) = <M_SR @ phi(s), w_drive>."""
        w = self.w_reward if w_drive is None else self._fit_phi(w_drive)
        return float(torch.dot(self.predict_psi(phi), w).item())

    def td_update(
        self,
        phi_curr: Tensor,
        phi_next: Tensor,
        r_imm: float,
        gamma_rl: float = 0.90,
        w_drive: Tensor | None = None,
    ) -> Dict[str, float]:
        """Local TD(0) update to M_SR (and w_reward) with zero BPTT."""
        with torch.no_grad():
            p_c = self._fit_phi(phi_curr)
            p_n = self._fit_phi(phi_next)
            w = self.w_reward if w_drive is None else self._fit_phi(w_drive)
            psi_c = self.M_sr @ p_c
            psi_n = self.M_sr @ p_n
            v_curr = float(torch.dot(psi_c, w).item())
            v_next = float(torch.dot(psi_n, w).item())
            g = max(0.0, min(0.99, float(gamma_rl)))
            td_err = float(r_imm) + g * v_next - v_curr

            denom = max(1.0, float((p_c * p_c).sum().item()))
            sr_delta = p_c + g * psi_n - psi_c
            self.M_sr.add_((self.alpha_sr / denom) * torch.outer(sr_delta, p_c))
            self.M_sr.clamp_(-8.0, 8.0)

            if w_drive is None:
                r_err = float(r_imm) - float(torch.dot(p_c, self.w_reward).item())
                if abs(float(r_imm)) > 1e-8 or abs(r_err) > 1e-6:
                    self.w_reward.add_((self.alpha_w / denom) * r_err * p_c)
                    self.w_reward.clamp_(-4.0, 4.0)

            return {
                "v_curr": v_curr,
                "v_next": v_next,
                "td_err": td_err,
                "sr_err_norm": float(sr_delta.norm().item()),
            }

    def gpi_select(self, candidate_phis: Dict[str, Tensor], w_drive: Tensor) -> Tuple[str, float]:
        """Generalized Policy Improvement selection maximizing <psi(phi), w_drive>."""
        best_key = ""
        best_val = -1e18
        for k, phi in candidate_phis.items():
            v = self.value(phi, w_drive)
            if v > best_val:
                best_val = v
                best_key = k
        return best_key, best_val


class OptionEligibilityRing:
    """Write-protected 4-slot event-gated semi-MDP option eligibility ring (< 1 KiB)."""

    def __init__(self, max_slots: int = 4, feat_dim: int = 32, max_age: int = 36) -> None:
        self.max_slots = int(max(1, max_slots))
        self.feat_dim = int(max(1, feat_dim))
        self.max_age = int(max(1, max_age))
        # Pre-allocated fixed tensor buffers: 4 * feat_dim * 4 + 4 * 4 * 4 bytes (< 1 KiB)
        self.ctx_buf = torch.zeros((self.max_slots, self.feat_dim), dtype=torch.float32)
        # meta columns: [active_flag, start_step, last_step, count]
        self.meta = torch.zeros((self.max_slots, 4), dtype=torch.float32)
        self._tags: List[str] = [""] * self.max_slots
        self._word_indices: List[List[int]] = [[] for _ in range(self.max_slots)]

    @property
    def nbytes(self) -> int:
        return int(self.ctx_buf.numel() * self.ctx_buf.element_size() + self.meta.numel() * self.meta.element_size())

    def reset(self) -> None:
        self.ctx_buf.zero_()
        self.meta.zero_()
        self._tags = [""] * self.max_slots
        self._word_indices = [[] for _ in range(self.max_slots)]

    def active_count(self) -> int:
        return int((self.meta[:, 0] > 0.5).sum().item())

    def open_option(
        self,
        tag: str,
        step: int,
        ctx_feat: Tensor,
        word_indices: Sequence[int],
    ) -> int:
        """Open a write-protected option slot (never evicted by ordinary non-option ticks)."""
        self.expire_old(step)
        slot = -1
        for i in range(self.max_slots):
            if float(self.meta[i, 0].item()) < 0.5:
                slot = i
                break
        if slot < 0:
            # Recycle oldest active slot only when all 4 protected slots are occupied
            slot = int(torch.argmin(self.meta[:, 1]).item())
        vec = ctx_feat.detach().to(dtype=torch.float32, device="cpu").reshape(-1)
        self.ctx_buf[slot].zero_()
        n = min(self.feat_dim, int(vec.numel()))
        self.ctx_buf[slot, :n] = vec[:n]
        self.meta[slot, 0] = 1.0
        self.meta[slot, 1] = float(step)
        self.meta[slot, 2] = float(step)
        self.meta[slot, 3] = float(len(word_indices))
        self._tags[slot] = str(tag)
        self._word_indices[slot] = [int(w) for w in word_indices]
        return slot

    def expire_old(self, step: int) -> int:
        """Release expired slots older than max_age."""
        expired = 0
        for i in range(self.max_slots):
            if float(self.meta[i, 0].item()) > 0.5 and (int(step) - int(self.meta[i, 1].item())) > self.max_age:
                self.meta[i].zero_()
                self.ctx_buf[i].zero_()
                self._tags[i] = ""
                self._word_indices[i] = []
                expired += 1
        return expired

    def release_on_boundary(
        self,
        tag: str,
        step: int,
        da_rpe: float,
        gamma_rl: float = 0.92,
    ) -> List[Dict[str, object]]:
        """Release matching option slots when event boundary fires and return discounted credits."""
        self.expire_old(step)
        out: List[Dict[str, object]] = []
        g = max(0.0, min(0.99, float(gamma_rl)))
        for i in range(self.max_slots):
            if float(self.meta[i, 0].item()) < 0.5:
                continue
            slot_tag = self._tags[i]
            if tag != "ANY" and slot_tag != tag:
                continue
            start_step = int(self.meta[i, 1].item())
            dt = max(1, int(step) - start_step)
            credit = float(da_rpe) * (g ** dt)
            out.append(
                {
                    "slot": i,
                    "tag": slot_tag,
                    "ctx": self.ctx_buf[i].clone(),
                    "word_indices": list(self._word_indices[i]),
                    "credit": credit,
                    "dt": dt,
                }
            )
            self.meta[i].zero_()
            self.ctx_buf[i].zero_()
            self._tags[i] = ""
            self._word_indices[i] = []
        return out


__all__ = [
    "YagishitaEligibilityTrace",
    "HomeostaticDrives",
    "convex_homeostatic_rpe",
    "compute_vta_rpe",
    "OpALStarGate",
    "tashiro_rem_survival",
    "G3FWaveTraceBuffer",
    "closed_form_efe",
    "cerebello_striatal_precision",
    "NeuromodulatorQuadrant",
    "BeliefSuccessorFeatures",
    "OptionEligibilityRing",
    "branchial_cluster_efe_select",
    "transverse_born_steer",
    "transverse_steering_cmi_bits",
    "mean_centered_unembed_project",
    "dehaene_j_space_cone_triad",
    "reward_orthogonal_witness_lock",
]


def mean_centered_unembed_project(w_unembed: Tensor, x: Tensor) -> Dict[str, Tensor]:
    """Row-mean-centered unembedding projection (W_U - mean) x.

    Cancels every uniform carrier shift w_u -> w_u + c^T identically before
    projecting residual stream state x onto centered readout logits.
    """
    w = w_unembed
    xv = x.to(device=w.device, dtype=w.dtype)
    row_mean = w.mean(dim=0, keepdim=True)
    w_centered = w - row_mean
    logits = xv @ w_centered.T
    return {
        "row_mean": row_mean,
        "w_centered": w_centered,
        "logits": logits,
    }


def dehaene_j_space_cone_triad(
    x: Tensor,
    w_unembed: Optional[Tensor] = None,
    cone_basis: Optional[Tensor] = None,
    g_axis: Optional[Tensor] = None,
    k_cone: int = 16,
) -> Dict[str, Tensor]:
    """Centered Dehaene J'-space non-negative K-cone triad (J'_content + G_generic + R_automatic).

    Splits activation vector x (..., D) into exact sum j_prime_content + g_generic + r_automatic
    with non-negative cone weights cone_alpha >= 0, dual residual dual_grad >= 0, and
    KKT complementarity cone_alpha * dual_grad == 0 (for orthonormal K <= D cone frames).
    """
    eps = 1e-12
    dev = x.device
    dt = x.dtype
    d_dim = int(x.shape[-1])
    k = max(1, int(k_cone))

    # Generic broadcast carrier direction u_gen
    if g_axis is not None:
        u_raw = g_axis.to(device=dev, dtype=dt).reshape(d_dim)
        u_norm = u_raw.norm().clamp_min(eps)
        u_gen = u_raw / u_norm
    elif w_unembed is not None:
        w_m = w_unembed.to(device=dev, dtype=dt).mean(dim=0)
        if float(w_m.norm().item()) > eps:
            u_gen = w_m / w_m.norm().clamp_min(eps)
        else:
            u_gen = torch.full((d_dim,), 1.0 / math.sqrt(float(d_dim)), dtype=dt, device=dev)
    else:
        u_gen = torch.full((d_dim,), 1.0 / math.sqrt(float(d_dim)), dtype=dt, device=dev)

    g_amp = torch.relu((x * u_gen).sum(dim=-1, keepdim=True))
    g_generic = g_amp * u_gen
    x_perp = x - g_generic

    # Centered unembedding logits when W_U is supplied
    logits_centered: Optional[Tensor] = None
    w_centered: Optional[Tensor] = None
    if w_unembed is not None:
        mc = mean_centered_unembed_project(w_unembed.to(device=dev, dtype=dt), x)
        logits_centered = mc["logits"]
        w_centered = mc["w_centered"]

    # Build or normalize K x D content cone basis
    if cone_basis is not None:
        c_mat = cone_basis.to(device=dev, dtype=dt)
        k = int(c_mat.shape[0])
        gram = c_mat @ c_mat.T
        eye_k = torch.eye(k, dtype=dt, device=dev)
        is_ortho = (k <= d_dim) and (float((gram - eye_k).abs().max().item()) <= 1e-6)
    elif d_dim >= k:
        is_ortho = True
        if w_centered is not None and int(w_centered.shape[0]) >= k:
            q_mat, _ = torch.linalg.qr(w_centered[:k].T, mode="reduced")
            c_mat = q_mat.T.contiguous()
        else:
            gen = torch.Generator(device="cpu").manual_seed(2026123016)
            raw = torch.randn((d_dim, k), generator=gen, dtype=torch.float64)
            q_mat, _ = torch.linalg.qr(raw, mode="reduced")
            c_mat = q_mat.T.to(device=dev, dtype=dt).contiguous()
    else:
        is_ortho = False
        gen = torch.Generator(device="cpu").manual_seed(2026123016)
        raw = torch.randn((k, d_dim), generator=gen, dtype=torch.float64)
        raw = raw / raw.norm(dim=-1, keepdim=True).clamp_min(eps)
        c_mat = raw.to(device=dev, dtype=dt).contiguous()

    if is_ortho:
        z = x_perp @ c_mat.T
        cone_alpha = torch.relu(z)
        dual_grad = torch.relu(-z)
    else:
        # Non-negative least-squares KKT projected gradient solver: min_{a >= 0} 0.5 ||a C - x_perp||^2
        gram = c_mat @ c_mat.T
        lip = float(torch.linalg.norm(gram, ord=2).item())
        step_lr = 1.0 / max(lip, eps)
        rhs = x_perp @ c_mat.T
        cone_alpha = torch.zeros_like(rhs)
        for _ in range(256):
            grad = cone_alpha @ gram - rhs
            cone_alpha = torch.relu(cone_alpha - step_lr * grad)
        dual_grad = torch.relu(cone_alpha @ gram - rhs)

    j_prime_content = cone_alpha @ c_mat
    r_automatic = x - j_prime_content - g_generic
    recon_err = (j_prime_content + g_generic + r_automatic - x).abs().max()
    kkt_comp_err = (cone_alpha * dual_grad).abs().max()

    out: Dict[str, Tensor] = {
        "j_prime_content": j_prime_content,
        "g_generic": g_generic,
        "r_automatic": r_automatic,
        "cone_alpha": cone_alpha,
        "dual_grad": dual_grad,
        "g_amp": g_amp,
        "cone_basis": c_mat,
        "recon_err": recon_err,
        "kkt_comp_err": kkt_comp_err,
    }
    if logits_centered is not None:
        out["logits_centered"] = logits_centered
    return out


def reward_orthogonal_witness_lock(
    q: Tensor,
    xi_perturbation: Tensor,
    *,
    project_orthogonal: bool = True,
    collinear_eta: float = 0.25,
    eps: float = 1e-12,
) -> Dict[str, Tensor]:
    """Reward-orthogonal C2 Witness norm lock: <q, q + xi_orth> == ||q||^2.

    Contrasts an orthogonal Witness probe (<q, xi_orth> == 0) against collinear
    evaluative bias eta * q (eta > 0, q != 0), which strictly inflates readout.
    """
    q_t = q
    xi_t = xi_perturbation.to(device=q_t.device, dtype=q_t.dtype)
    q_norm_sq = (q_t * q_t).sum(dim=-1)
    if project_orthogonal:
        coeff = (q_t * xi_t).sum(dim=-1, keepdim=True) / q_norm_sq.unsqueeze(-1).clamp_min(float(eps))
        xi_orth = xi_t - coeff * q_t
    else:
        xi_orth = xi_t
    q_xi_dot = (q_t * xi_orth).sum(dim=-1)
    witness_readout = (q_t * (q_t + xi_orth)).sum(dim=-1)
    norm_lock_err = (witness_readout - q_norm_sq).abs()
    collinear_inflated = (q_t * (q_t + float(collinear_eta) * q_t)).sum(dim=-1)
    return {
        "xi_orth": xi_orth,
        "q_norm_sq": q_norm_sq,
        "q_xi_dot": q_xi_dot,
        "witness_readout": witness_readout,
        "norm_lock_err": norm_lock_err,
        "collinear_inflated": collinear_inflated,
    }


def transverse_born_steer(
    p_born: Tensor | float,
    steer_bias: Tensor | float,
) -> Dict[str, Tensor]:
    """Born-marginal-preserving transverse Y-steering with equator slack peak at p = 0.5.

    Biases conditional outcomes P(X=1 | S, Y) = p +/- delta subject to
    |delta| <= min(p, 1 - p), preserving exact unconditioned marginal p and
    locking reflex poles p in {0, 1} to delta == 0.
    """
    if isinstance(p_born, Tensor):
        p = p_born.clamp(0.0, 1.0)
    else:
        p = torch.tensor(float(p_born), dtype=torch.float64).clamp(0.0, 1.0)
    slack = torch.minimum(p, 1.0 - p)
    bias = torch.clamp(torch.as_tensor(steer_bias, dtype=p.dtype, device=p.device), -1.0, 1.0)
    delta = bias * slack
    p_y1 = p + delta
    p_y0 = p - delta
    return {
        "p_born": p,
        "slack": slack,
        "delta": delta,
        "p_y1": p_y1,
        "p_y0": p_y0,
        "marginal": 0.5 * (p_y1 + p_y0),
    }


def transverse_steering_cmi_bits(p_y1: float, p_y0: float) -> float:
    """Binary conditional mutual information I(X : Y | S) in bits under uniform prior Y."""
    a = max(0.0, min(1.0, float(p_y1)))
    b = max(0.0, min(1.0, float(p_y0)))
    if a == b:
        return 0.0
    px1 = 0.5 * (a + b)
    px0 = 1.0 - px1
    terms = [
        (0.5 * a, a / px1 if px1 > 0.0 else 0.0),
        (0.5 * (1.0 - a), (1.0 - a) / px0 if px0 > 0.0 else 0.0),
        (0.5 * b, b / px1 if px1 > 0.0 else 0.0),
        (0.5 * (1.0 - b), (1.0 - b) / px0 if px0 > 0.0 else 0.0),
    ]
    return float(sum(p * math.log2(r) for p, r in terms if p > 0.0 and r > 0.0))


def branchial_cluster_efe_select(
    branch_spinors: Tensor,
    branch_scores: Tensor,
    *,
    overlap_thresh: float = 0.85,
) -> Dict[str, object]:
    """Clone-invariant branchial overlap clustering (k <= 8, <= 256 B overlap matrix).

    Clusters redundant clones satisfying |<psi_a, psi_b>|^2 >= overlap_thresh via
    connected components so duplicate clones cannot inflate weak branch scores.
    Returns selected branch index, cluster count, and per-cluster pooled weights.
    """
    psi = branch_spinors.detach().to(dtype=torch.float64)
    if psi.dim() == 1:
        psi = psi.unsqueeze(0)
    k_n = int(psi.shape[0])
    sc = branch_scores.detach().to(dtype=torch.float64).reshape(-1)
    if k_n == 0 or int(sc.numel()) != k_n:
        raise ValueError("branch_spinors and branch_scores must be non-empty and match along dim 0")
    norms = psi.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    psi_u = psi / norms
    overlap = (psi_u @ psi_u.T) ** 2
    adj = overlap >= float(overlap_thresh)

    visited = [False] * k_n
    clusters: List[List[int]] = []
    for i in range(k_n):
        if visited[i]:
            continue
        stack = [i]
        visited[i] = True
        comp: List[int] = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in range(k_n):
                if not visited[v] and bool(adj[u, v].item()):
                    visited[v] = True
                    stack.append(v)
        clusters.append(sorted(comp))

    cluster_weights = [float(sc[c].mean().item()) for c in clusters]
    best_cid = int(max(range(len(clusters)), key=lambda idx: cluster_weights[idx]))
    best_idx = clusters[best_cid][0]
    return {
        "best_idx": best_idx,
        "best_cluster": clusters[best_cid],
        "n_clusters": len(clusters),
        "clusters": clusters,
        "cluster_weights": cluster_weights,
        "overlap_matrix": overlap,
    }
