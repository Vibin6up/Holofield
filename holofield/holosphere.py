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
"""Holosphere: compact open-spinor microcircuit supporting SU(2), S^2, S^(D-1), and H^3.

Implements:
  - Explicit open-spinor parameter triple (omega, gamma, lambda_anc) with graded
    intrinsic timescales (Murray et al., 2014; Hasson et al., 2008) and bounded
    task-adaptive dynamic timescale stretching gamma(t) (Gao et al., 2020).
  - Zero-SFU SU(2) Cayley-Kuramoto-Lohe update with right U(1) fiber precession.
  - Zero-root O(D) conformal Mobius retraction for D=3 (S^2), D=4 (S^3), D=8 (S^7).
  - Poincare-ball H^3 gyrovector dynamics with rational clamp c||y||^2 <= 0.995.
  - Content vs. status spinor slice partition (Liang et al., 2026).
  - O(1) streaming anchor-decay input residual (InfiLoop / NNT re-injection).
  - Fixed-envelope slot pool (mature / immature / dormant) & constant-fan-in SRigL
    directed acyclic k-simplex wiring (Reimann et al., 2017) with sink scores.
  - GenericLyapunovHalter (critically damped monotonic energy stopping).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Literal, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from holofield.frame_readout import EquivariantFrameReadout, FramePacket
from holofield.spinor_math import (
    baoab_step_s2,
    baoab_step_su2,
    cayley_fiber_rotor,
    cayley_su2,
    diwd_quadrature_step_su2,
    glial_unit_ball_project,
    mobius_retraction_sd,
    poincare_mobius_step,
    quat_conj,
    quat_im,
    quat_mul,
    random_unit_sd,
    random_unit_su2,
    tangent_project_sd,
    wk_stiffening_factor,
)

ManifoldKind = Literal["su2", "s2", "sd", "h3"]

SLOT_DORMANT = 0
SLOT_IMMATURE = 1
SLOT_MATURE = 2


@dataclass
class HolosphereConfig:
    """Configuration for a single compact Holosphere ganglion."""

    name: str = "core"
    manifold: ManifoldKind = "su2"
    n_content: int = 24
    n_status: int = 8
    n_dormant: int = 8
    sphere_dim: int = 4  # 4 for su2, 3 for s2/h3, arbitrary D (e.g. 8) for sd
    fan_in: int = 6
    omega: float = 0.35
    gamma: float = 0.25
    gamma_min: float = 0.04
    gamma_max: float = 0.90
    lambda_anc: float = 0.65
    dt: float = 0.1
    curvature_c: float = 1.0
    j_scale: float = 0.25
    simplex_bias: float = 0.85
    hierarchy_h: float = 0.5
    role_tier: str = "periphery"
    integrator: Literal["cayley", "baoab"] = "cayley"
    baoab_mu: float = 6.0
    baoab_alpha: float = 2.0
    baoab_coriolis: float = 0.25
    use_glial_projection: bool = False
    wk_kappa: float = 0.0
    # Holofield v4.0 opt-in QCPF flags (defaults preserve exact v3.2.0 unit-norm behavior)
    subunit_diwd: bool = False
    use_demodulated_fiber: bool = False
    d_fork: float = 0.0
    prime_arch_gain: float = 0.0
    g_winfree: float = 0.0
    g_bac: float = 0.0
    # Sprint Q7 opt-in chiral DM / rational Phi_4^log stabilizer flags
    dm_gain: float = 0.0
    phi4_kappa: float = 0.0
    phi4_alpha: float = 1.0
    # Sprint Q8 opt-in open toroidal throat [0.04, 0.96] & post-collapse AHP recirculation
    open_throat_v41: bool = False
    gamma_ahp: float = 1.5
    # Sprint Q9 opt-in live {+1,-1}^4 Clifford-torus 16-orthant tracking
    track_clifford_orthants: bool = False
    dtype: torch.dtype = torch.float32

    @property
    def n_active_init(self) -> int:
        return self.n_content + self.n_status

    @property
    def n_max(self) -> int:
        return self.n_content + self.n_status + self.n_dormant

    @property
    def state_dim(self) -> int:
        if self.manifold == "su2":
            return 4
        if self.manifold in ("s2", "h3"):
            return 3
        return self.sphere_dim


class GenericLyapunovHalter:
    """Energy-monotonic stopping monitor requiring zero learned halting network."""

    def __init__(self, tol: float = 1e-6, max_steps: int = 64, min_steps: int = 2) -> None:
        self.tol = tol
        self.max_steps = max_steps
        self.min_steps = min_steps

    @staticmethod
    def energy(state: Tensor, anchor: Tensor, coupling_field: Tensor, lambda_anc: float) -> Tensor:
        """Quadratic spherical/ambient Lyapunov energy E(s) = -0.5 <s, J s> - lambda_anc <s, u>."""
        e_coup = -0.5 * (state * coupling_field).sum(dim=(-2, -1))
        e_anc = -lambda_anc * (state * anchor).sum(dim=(-2, -1))
        return e_coup + e_anc

    def should_halt(
        self,
        step: int,
        prev_e: Tensor,
        curr_e: Tensor,
        state_diff_sq: float | None = None,
    ) -> bool:
        if step + 1 < self.min_steps:
            return False
        if step + 1 >= self.max_steps:
            return True
        if state_diff_sq is not None:
            return float(state_diff_sq) < self.tol
        delta = (prev_e - curr_e).abs().max().item()
        return delta < self.tol


def weil_measure_subunit(psi: Tensor) -> Tensor:
    """Zero-SFU sub-unit Weil-Measure kernel W_Weil(Psi) = Phi / ((1 - psi_w)^2 + |psi_v|^2)."""
    phi = (psi * psi).sum(dim=-1)
    denom = (1.0 - psi[..., 0]).pow(2) + (psi[..., 1:] * psi[..., 1:]).sum(dim=-1)
    return phi / denom.clamp(min=1e-12)


def rational_cubic_survival(x: Tensor | float) -> Tensor:
    """8-fold range-halved zero-SFU rational cubic survival S(x) ~= exp(-x) on [0, inf)."""
    xt = torch.as_tensor(x, dtype=torch.float64 if not isinstance(x, Tensor) else x.dtype)
    u = xt.clamp(min=0.0) * 0.125
    s1 = 6.0 / (6.0 + u * (6.0 + u * (3.0 + u)))
    s2 = s1 * s1
    s4 = s2 * s2
    return s4 * s4


class Resonator2QCFA(nn.Module):
    """Single 16 B golden-ratio spinor 2QCFA temporal resonator (<= 32 B total active state).

    Uses a rational-form Cayley rotation R(pi * (phi - 2)) (zero O(log n) counter),
    zero-SFU WeilMeasure readout, and 3-channel competing-hazard collapse to recognize
    non-context-free Fibonacci / quasi-periodic sequences in O(1) registers.
    """

    def __init__(
        self,
        kappa_a: float = 0.5,
        kappa_b: float = 0.2,
        gamma_0: float = 1e-4,
        sub_r: float = 0.96,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.kappa_a = float(kappa_a)
        self.kappa_b = float(kappa_b)
        self.gamma_0 = float(gamma_0)
        self.sub_r = float(sub_r)
        phi_gold = 0.5 * (1.0 + math.sqrt(5.0))
        theta_step = math.pi * (phi_gold - 2.0)
        t_half = math.tan(0.5 * theta_step)
        inv_d = 1.0 / (1.0 + t_half * t_half)
        self.r_re: float = (1.0 - t_half * t_half) * inv_d
        self.r_im: float = (2.0 * t_half) * inv_d
        # Primary 16 B float4 spinor: (psi_w, psi_x, psi_y, psi_z)
        self.register_buffer("psi", torch.tensor([self.sub_r, 0.0, 0.0, 0.0], dtype=dtype))
        # Auxiliary rhythmic state (no integer counter!) stored as 2 float32 scalars (8 B -> 24 B total <= 32 B)
        self._amp_acc: float = 0.5
        self._horizon_accum: float = 1.0

    @property
    def state_bytes(self) -> int:
        # 16 B primary float4 spinor + 8 B auxiliary scalar buffers = 24 B <= 32 B
        return int(self.psi.numel() * self.psi.element_size() + 8)

    def reset(self) -> None:
        with torch.no_grad():
            self.psi.zero_()
            self.psi[0] = self.sub_r
        self._amp_acc = 0.5
        self._horizon_accum = 1.0

    def step_symbol(self, active: bool = True, serotonin_5ht: float = 0.0) -> Dict[str, float]:
        """Advance Fabry-Perot golden-ratio resonator by one non-counting rhythmic symbol."""
        if active:
            re = float(self.psi[0].item())
            im = float(self.psi[3].item())
            # Unitary golden-ratio rotation in (psi_w, psi_z) plane
            nre = re * self.r_re - im * self.r_im
            nim = re * self.r_im + im * self.r_re
            with torch.no_grad():
                self.psi[0] = nre
                self.psi[3] = nim
            # Soft non-counting geometric amplitude decay mirrors 1/n^2 envelope via Fabry-Perot leak
            self._amp_acc = max(1e-8, self._amp_acc * 0.985)
            self._horizon_accum = min(25.0 / max(self.kappa_a, 1e-6), self._horizon_accum + 1.0)
        return self.readout(serotonin_5ht=serotonin_5ht)

    def readout(self, serotonin_5ht: float = 0.0) -> Dict[str, float]:
        """Zero-SFU double-angle WeilMeasure + 3-channel competing-hazard readout."""
        re = float(self.psi[0].item()) / max(self.sub_r, 1e-6)
        im = float(self.psi[3].item()) / max(self.sub_r, 1e-6)
        # Double-angle projection aligns Fibonacci resonances (|theta_n| ~= 0 mod pi) near +1
        c2_re = re * re - im * im
        c2_im = 2.0 * re * im
        psi_d = torch.tensor(
            [self.sub_r * c2_re, 0.0, 0.0, self.sub_r * c2_im],
            dtype=torch.float64,
        )
        w_weil = float(weil_measure_subunit(psi_d).item())
        a_acc = max(1e-8, self.kappa_a * self._amp_acc)
        b_rej = self.kappa_b * (im * im)
        g0 = max(1e-8, self.gamma_0 * (1.0 + 4.0 * max(0.0, float(serotonin_5ht))))
        lam = a_acc + b_rej + g0
        surv = float(rational_cubic_survival(min(25.0, lam * self._horizon_accum)).item())
        q_acc = (a_acc / lam) * (1.0 - surv)
        q_rej = (b_rej / lam) * (1.0 - surv)
        p_abs = max(0.0, 1.0 - q_acc - q_rej)
        return {
            "q_acc": q_acc,
            "q_rej": q_rej,
            "p_abstain": p_abs,
            "w_weil": w_weil,
            "state_bytes": float(self.state_bytes),
        }

    def evaluate_sequence(
        self,
        length: int,
        serotonin_5ht: float = 0.0,
        tempo_scale: float = 1.0,
        jitter_sigma: float = 0.0,
    ) -> Dict[str, float]:
        """Evaluate a unary / quasi-periodic sequence of length `n` in exact O(1) registers."""
        n = max(1, int(length))
        ts = max(0.25, float(tempo_scale))
        if abs(ts - 1.0) < 1e-12:
            r_re, r_im = self.r_re, self.r_im
        else:
            # Zero-SFU Cayley tempo-scaled step rotor
            t_s = self.t_half / ts
            inv_d = 1.0 / (1.0 + t_s * t_s)
            r_re = (1.0 - t_s * t_s) * inv_d
            r_im = (2.0 * t_s) * inv_d
        z_re, z_im = 1.0, 0.0
        for _ in range(n):
            z_re, z_im = (
                z_re * r_re - z_im * r_im,
                z_re * r_im + z_im * r_re,
            )
        with torch.no_grad():
            self.psi.zero_()
            self.psi[0] = self.sub_r * z_re
            self.psi[3] = self.sub_r * z_im
        c2_re = z_re * z_re - z_im * z_im
        c2_im = 2.0 * z_re * z_im
        psi_d = torch.tensor(
            [self.sub_r * c2_re, 0.0, 0.0, self.sub_r * c2_im],
            dtype=torch.float64,
        )
        w_weil = float(weil_measure_subunit(psi_d).item())
        # Debye-Waller jitter honesty via zero-SFU rational cubic survival
        j_coh = (
            float(rational_cubic_survival(min(25.0, 2.0 * (math.pi ** 2) * (float(jitter_sigma) ** 2) / 9.0)).item())
            if float(jitter_sigma) > 0.0
            else 1.0
        )
        a_acc = (self.kappa_a / float(n * n)) * j_coh
        b_rej = self.kappa_b * (z_im * z_im) * j_coh
        g0 = max(1e-8, self.gamma_0 * (1.0 + 4.0 * max(0.0, float(serotonin_5ht))) + (1.0 - j_coh))
        lam = a_acc + b_rej + g0
        u_arg = min(25.0, lam * 4.0 * float(n * n))
        surv = float(rational_cubic_survival(u_arg).item())
        q_acc = (a_acc / lam) * (1.0 - surv)
        q_rej = (b_rej / lam) * (1.0 - surv)
        p_abs = max(0.0, 1.0 - q_acc - q_rej)
        return {
            "q_acc": q_acc,
            "q_rej": q_rej,
            "p_abstain": p_abs,
            "w_weil": w_weil,
            "jitter_coherence": j_coh,
            "accept": 1.0 if (j_coh > 0.35 and q_acc > q_rej and w_weil > 2.5) else 0.0,
            "state_bytes": float(self.state_bytes),
        }


class CompetingHazardHalter:
    """Loop-PNN order parameter + Anselmi dead-zone + Warburg s^{-1/2} + 3-channel GKSL collapse."""

    def __init__(
        self,
        kappa_a: float = 1.2,
        kappa_b: float = 1.2,
        gamma_0: float = 0.12,
        horizon_t: float = 1.5,
        r_sync_tol: float = 0.85,
        anselmi_eps: float = 0.06,
    ) -> None:
        self.kappa_a = float(kappa_a)
        self.kappa_b = float(kappa_b)
        self.gamma_0 = float(gamma_0)
        self.horizon_t = float(horizon_t)
        self.r_sync_tol = float(r_sync_tol)
        self.anselmi_eps = float(anselmi_eps)
        # 4-tap Warburg s^{-1/2} (-45 deg) Grunwald-Letnikov fractional FIR weights
        self._warburg_taps: Tuple[float, float, float, float] = (1.0, -0.5, -0.125, -0.0625)

    def warburg_prewhiten(self, hist: Tensor) -> Tensor:
        """Apply causal 4-tap Warburg s^{-1/2} (-45 deg) inverse FIR pre-whitening along dim=0."""
        if hist.shape[0] < 4:
            return hist[-1]
        w = self._warburg_taps
        return w[0] * hist[-1] + w[1] * hist[-2] + w[2] * hist[-3] + w[3] * hist[-4]

    @staticmethod
    def cayley_schur_passivity_defect(psi: Tensor, k_gain: float = 0.35) -> float:
        """Monitor ||Psi||^2 - ||S*Psi||^2 >= 0 for passive Cayley-Schur operator S = (I-K)(I+K)^{-1}."""
        # For scalar dissipative conductance K = k_gain * I > 0: S = (1-k)/(1+k) with |S| < 1
        s_val = (1.0 - max(0.0, float(k_gain))) / (1.0 + max(0.0, float(k_gain)))
        phi = float((psi * psi).sum(dim=-1).mean().item())
        return max(0.0, phi * (1.0 - s_val * s_val))

    @staticmethod
    def evaluate_phase_loop_gate(
        q_loop: Tensor,
        q_acc: float,
        q_rej: float,
        p_abstain: float,
        *,
        v_loop_max: float = 1.5,
        ledger: object | None = None,
    ) -> Dict[str, object]:
        """Nonsingular SU(2) phase-loop holonomy collapse gate.

        Permits collapse near resonant +I_2 closure (V_loop <= v_loop_max) and vetoes
        premature collapse into p_abstain on frustrated -I_2 Mobius/Klein half-twists.
        """
        from holofield.spinor_math import su2_phase_loop_holonomy_potential

        v_val = float(su2_phase_loop_holonomy_potential(q_loop).mean().item())
        allowed = v_val <= float(v_loop_max)
        if not allowed:
            return {
                "allowed": False,
                "v_loop": v_val,
                "q_acc": 0.0,
                "q_rej": 0.0,
                "p_abstain": 1.0,
            }
        w_col = max(0.0, float(q_acc) + float(q_rej)) * 0.05
        if ledger is not None and hasattr(ledger, "book_collapse_work"):
            ledger.book_collapse_work(w_col)  # type: ignore[attr-defined]
        return {
            "allowed": True,
            "v_loop": v_val,
            "q_acc": float(q_acc),
            "q_rej": float(q_rej),
            "p_abstain": float(p_abstain),
            "collapse_work": w_col,
        }

    def evaluate(
        self,
        psi: Tensor,
        active_mask: Tensor | None = None,
        serotonin_5ht: float = 0.0,
        horizon_t: float | None = None,
    ) -> Dict[str, float]:
        """Compute Loop-PNN r(t), E_WK(t), Anselmi dead-zone & 3-channel (q_acc, q_rej, p_abstain)."""
        p = psi.detach().float()
        if p.dim() == 3:
            p = p[0]
        if active_mask is not None:
            m = active_mask.detach().to(device=p.device, dtype=torch.bool)
            if bool(m.any().item()):
                p = p[m]
        phi = (p * p).sum(dim=-1).clamp(min=0.04, max=1.0)
        e_wk = float((phi * (1.0 - phi)).mean().item())
        phi_win = float(phi.max().item())
        phi_mean = float(phi.mean().item())

        # Loop-PNN Kuramoto-Lohe order parameter on normalized spinors
        inv_norm = torch.rsqrt(phi).unsqueeze(-1) if p.is_cuda else (1.0 / torch.sqrt(phi)).unsqueeze(-1)
        u = p * inv_norm
        r_sync = float(u.mean(dim=0).norm().item())

        # Anselmi midpoint dead-zone flag (unstable saddle around Phi ~= 0.5)
        anselmi_deadzone = 1.0 if abs(phi_mean - 0.5) < self.anselmi_eps else 0.0

        # Regularized 3-channel competing-hazard collapse (exact simplex conservation, 0 SFUs)
        d_n = 0.5 * (2.0 * phi_win - 1.0)  # in [-0.5, +0.5]
        # Boost acceptance/rejection polarization when order parameter is strong; keep gamma_0 > 0
        pol = r_sync * (0.5 + d_n)
        opp = r_sync * (0.5 - d_n)
        a_n = max(1e-8, self.kappa_a * pol)
        b_n = max(1e-8, self.kappa_b * opp)
        g0 = max(1e-6, self.gamma_0 * (1.0 + 2.5 * max(0.0, float(serotonin_5ht))))
        lam = a_n + b_n + g0
        t_eff = self.horizon_t if horizon_t is None else float(horizon_t)
        surv = float(rational_cubic_survival(min(25.0, lam * t_eff)).item())
        q_acc = (a_n / lam) * (1.0 - surv)
        q_rej = (b_n / lam) * (1.0 - surv)
        p_abs = max(0.0, 1.0 - q_acc - q_rej)
        passivity_defect = self.cayley_schur_passivity_defect(p)
        should_halt = (r_sync >= self.r_sync_tol) and (anselmi_deadzone == 0.0)
        return {
            "q_acc": q_acc,
            "q_rej": q_rej,
            "p_abstain": p_abs,
            "r_sync": r_sync,
            "e_wk": e_wk,
            "phi_win": phi_win,
            "phi_mean": phi_mean,
            "anselmi_deadzone": anselmi_deadzone,
            "passivity_defect": passivity_defect,
            "should_halt": 1.0 if should_halt else 0.0,
        }


def build_directed_simplex_edges(
    n_max: int,
    fan_in: int,
    generator: torch.Generator | None = None,
    simplex_bias: float = 0.85,
) -> Tuple[Tensor, Tensor]:
    """Build constant-fan-in SRigL adjacency biased toward directed acyclic k-simplices.

    Prefers edges j -> i with j < i (natural N_content -> N_status ordering), penalizing
    reciprocal 2-cycles i <-> j, and favoring transitive closure j -> k -> i => j -> i.
    Returns (src_idx[n_max, fan_in], sink_scores[n_max]).
    """
    f = min(fan_in, max(1, n_max - 1))
    src_idx = torch.zeros((n_max, f), dtype=torch.long)
    adj = torch.zeros((n_max, n_max), dtype=torch.bool)
    for i in range(n_max):
        candidates = [j for j in range(n_max) if j != i]
        scores = []
        for j in candidates:
            # Transitive acyclic bias: favor j < i and already-present 2-hop paths
            fwd = 2.0 if j < i else -1.5
            rand_noise = float(torch.rand((), generator=generator).item())
            score = simplex_bias * fwd + (1.0 - simplex_bias) * rand_noise + 0.15 * rand_noise
            scores.append((score, j))
        scores.sort(key=lambda x: x[0], reverse=True)
        chosen = [j for _, j in scores[:f]]
        for k, j in enumerate(chosen):
            src_idx[i, k] = j
            adj[j, i] = True
    # Re-pass to reinforce transitive closure on late (status / sink) nodes without changing F
    if simplex_bias > 0.0 and n_max >= 4:
        for i in range(2, n_max):
            # Keep existing in-edges, prefer edges closing directed triangles j->m->i
            current = set(src_idx[i].tolist())
            in_scores = []
            for j in range(n_max):
                if j == i:
                    continue
                if adj[i, j]:  # penalize reciprocal 2-cycle
                    pen = -2.0
                else:
                    pen = 0.0
                two_hop = int((adj[j] & adj[:, i]).sum().item())
                fwd = 1.0 if j < i else -0.8
                keep = 0.5 if j in current else 0.0
                rand_tie = 0.05 * float(torch.rand((), generator=generator).item())
                in_scores.append((simplex_bias * (fwd + 0.6 * two_hop + pen) + keep + rand_tie, j))
            in_scores.sort(key=lambda x: x[0], reverse=True)
            chosen = [j for _, j in in_scores[:f]]
            # Clear old incoming edges for i, install new ones
            adj[:, i] = False
            for k, j in enumerate(chosen):
                src_idx[i, k] = j
                adj[j, i] = True
    sink_scores = compute_sink_scores(src_idx, n_max)
    return src_idx, sink_scores


def compute_sink_scores(src_idx: Tensor, n_max: int) -> Tensor:
    """Estimate directed-simplex sink centrality s_i = in_triangles(i) + acyclic_in(i) - out_deg(i)."""
    adj = torch.zeros((n_max, n_max), dtype=torch.float32, device=src_idx.device)
    rows = torch.arange(n_max, device=src_idx.device).unsqueeze(1).expand_as(src_idx)
    adj[src_idx, rows] = 1.0
    # Number of directed triangles where i is the sink (j->m, j->i, m->i)
    two_paths = adj @ adj
    in_triangles = (two_paths * adj).sum(dim=0)
    in_deg = adj.sum(dim=0)
    out_deg = adj.sum(dim=1)
    # Reciprocal penalty
    recip = (adj * adj.T).sum(dim=0)
    return in_triangles + 0.5 * in_deg - 0.35 * out_deg - 0.5 * recip


def build_random_sparse_edges(
    n_max: int,
    fan_in: int,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Erdos-Renyi constant-fan-in control graph for test_14 ablation."""
    f = min(fan_in, max(1, n_max - 1))
    src_idx = torch.zeros((n_max, f), dtype=torch.long)
    for i in range(n_max):
        perm = torch.randperm(n_max, generator=generator)
        chosen = [int(j.item()) for j in perm if int(j.item()) != i][:f]
        src_idx[i] = torch.tensor(chosen, dtype=torch.long)
    return src_idx


class Holosphere(nn.Module):
    """Compact open-spinor microcircuit with fixed-envelope morphogenesis & frame readout."""

    def __init__(
        self,
        config: HolosphereConfig | None = None,
        seed: int = 1337,
    ) -> None:
        super().__init__()
        self.cfg = config or HolosphereConfig()
        gen = torch.Generator(device="cpu").manual_seed(seed)
        dt = self.cfg.dtype
        n_max = self.cfg.n_max
        d = self.cfg.state_dim
        f = min(self.cfg.fan_in, max(1, n_max - 1))
        self.fan_in = f

        # Pre-allocated constant-envelope spinor pool (mature / immature / dormant)
        slot_state = torch.full((n_max,), SLOT_DORMANT, dtype=torch.int8)
        slot_state[: self.cfg.n_active_init] = SLOT_MATURE
        self.register_buffer("slot_state", slot_state)
        self.register_buffer("slot_age", torch.zeros((n_max,), dtype=torch.float16))
        self.register_buffer("nmda_survival", torch.zeros((n_max,), dtype=dt))

        # Critical-period developmental state
        self.maturity: float = 0.0
        self.cp_state: Literal["PRE", "OPEN", "PNN_LOCKED"] = "OPEN"

        # Constant-fan-in SRigL directed acyclic k-simplex wiring
        src_idx, sink_scores = build_directed_simplex_edges(
            n_max=n_max,
            fan_in=f,
            generator=gen,
            simplex_bias=self.cfg.simplex_bias,
        )
        self.register_buffer("src_idx", src_idx)
        self.register_buffer("sink_scores", sink_scores.to(dtype=dt))

        # Sparse edge couplings J_sparse[n_max, fan_in] scaled for Wake hemispherical contraction
        raw_j = torch.randn((n_max, f), generator=gen, dtype=torch.float64) * (
            self.cfg.j_scale / math.sqrt(float(f))
        )
        # Dormant slots have strictly zero outgoing/readout weight (Dual GradMax invariant)
        j_mat = raw_j.to(dtype=dt)
        j_mat[src_idx >= self.cfg.n_active_init] = 0.0
        self.j_sparse = nn.Parameter(j_mat)

        # Dual GradMax projection weights (W_out strictly 0 for dormant slots -> 0.0 Step-0 diff)
        w_out = torch.randn((n_max, d), generator=gen, dtype=torch.float64) * (1.0 / math.sqrt(float(n_max)))
        w_out[self.cfg.n_active_init :] = 0.0
        self.w_out = nn.Parameter(w_out.to(dtype=dt))

        # Intrinsic skew-symmetric precession frequencies (keeps live Hopf fiber clock)
        if self.cfg.manifold == "su2":
            omega_base = torch.zeros((n_max, 3), dtype=torch.float64)
            omega_base[:, 2] = self.cfg.omega * (0.5 + torch.rand((n_max,), generator=gen, dtype=torch.float64))
            self.register_buffer("omega_vec", omega_base.to(dtype=dt))
        else:
            omega_freq = self.cfg.omega * (0.5 + torch.rand((n_max,), generator=gen, dtype=torch.float64))
            self.register_buffer("omega_vec", omega_freq.to(dtype=dt))

        # Default live state + fixed-envelope BAOAB velocity & Trap-5 plasticity boost buffers
        init_state = self.sample_initial_state(batch_shape=(), generator=gen)
        self.register_buffer("state", init_state)
        self.register_buffer("last_anchor", init_state.clone())
        self.register_buffer("last_energy", torch.zeros((), dtype=dt))
        self.register_buffer("velocity", torch.zeros((n_max, 3), dtype=dt))
        self.register_buffer("grad_plasticity_boost", torch.zeros((n_max,), dtype=dt))

        # Unsupervised physics telemetry (Glial Tension, WK gain, D'Alembert eq & fixed-point residuals)
        self.last_glial_tension: float = 0.0
        self.last_wk_gain: float = 1.0
        self.last_eq_loss: float = 0.0
        self.last_fp_loss: float = 0.0
        self._last_step_velocity: Tensor | None = None
        # Holofield v4.0 QCPF state
        self.gaba_b_shunt: float = 0.0
        self.post_burst_ahp: bool = False
        self.hazard_halter = CompetingHazardHalter()
        from holofield.wave_bus import CliffordTorusOrthantTracker

        self.clifford_tracker: CliffordTorusOrthantTracker | None = (
            CliffordTorusOrthantTracker(window=64) if self.cfg.manifold == "su2" else None
        )
        self.last_collapse: Dict[str, float] = {
            "q_acc": 0.0,
            "q_rej": 0.0,
            "p_abstain": 1.0,
            "r_sync": 0.0,
            "e_wk": 0.0,
            "phi_win": 1.0,
            "phi_mean": 1.0,
            "anselmi_deadzone": 0.0,
            "passivity_defect": 0.0,
            "should_halt": 0.0,
        }
        self._winning_mask: Tensor | None = None

        # Equivariant frame readout sourced from sink spinors
        self.frame_readout = EquivariantFrameReadout(
            n_channels=n_max,
            sink_weights=torch.softmax(sink_scores, dim=-1),
            dtype=dt,
        )

    def sample_initial_state(
        self,
        batch_shape: Tuple[int, ...] = (),
        generator: torch.Generator | None = None,
    ) -> Tensor:
        n_max = self.cfg.n_max
        d = self.cfg.state_dim
        if self.cfg.manifold == "su2":
            return random_unit_su2((*batch_shape, n_max), generator=generator, dtype=self.cfg.dtype, device=self.j_sparse.device)
        if self.cfg.manifold == "h3":
            y = torch.randn((*batch_shape, n_max, 3), generator=generator, dtype=torch.float64) * 0.15
            return y.to(device=self.j_sparse.device, dtype=self.cfg.dtype)
        return random_unit_sd((*batch_shape, n_max), dim=d, generator=generator, dtype=self.cfg.dtype, device=self.j_sparse.device)

    @property
    def active_mask(self) -> Tensor:
        return (self.slot_state != SLOT_DORMANT).to(dtype=self.j_sparse.dtype)

    @property
    def core_bytes(self) -> int:
        """Exact byte footprint of the Holosphere's packed core buffers & parameters."""
        total = 0
        for p in self.parameters():
            total += p.numel() * p.element_size()
        for b in self.buffers():
            total += b.numel() * b.element_size()
        return total

    def _gather_field(self, x: Tensor, j_scale: float = 1.0) -> Tensor:
        """Compute local recurrent field h_rec[i] = sum_{k} J_{i,k} * active[j_k] * x[j_k]."""
        # x shape: (..., N_max, D)
        active = self.active_mask
        j_eff = (self.j_sparse * j_scale) * active[self.src_idx]
        # Gather neighbor states: (..., N_max, F, D)
        gathered = x[..., self.src_idx, :]
        return (gathered * j_eff.unsqueeze(-1)).sum(dim=-2)

    def _streaming_anchor(self, anchor_0: Tensor, dynamic_drive: Tensor | None, beta_k: float) -> Tensor:
        """O(1) streaming anchor-decay input residual (InfiLoop / NNT bottom re-injection)."""
        if dynamic_drive is None:
            return anchor_0
        return (1.0 - beta_k) * anchor_0 + beta_k * dynamic_drive

    def dynamic_gamma(
        self,
        hold_signal: Tensor | float,
        a1r_gamma_mult: float = 1.0,
    ) -> Tensor:
        """Bounded task-adaptive relaxation rate gamma(t) in [gamma_min, gamma_max] (Gao et al., 2020).

        High hold_signal -> low gamma (longer working-memory persistence).
        Low/negative hold_signal -> high gamma (rapid reset/flush once goal resolves).
        Strictly positive gamma_min > 0 preserves anti-Liouville-lock contraction.
        """
        h_sig = torch.as_tensor(hold_signal, dtype=self.j_sparse.dtype, device=self.j_sparse.device)
        gate = torch.sigmoid(h_sig)
        gamma_task = self.cfg.gamma_min + (self.cfg.gamma_max - self.cfg.gamma_min) * (1.0 - gate)
        return torch.clamp(
            gamma_task * float(a1r_gamma_mult),
            min=self.cfg.gamma_min,
            max=self.cfg.gamma_max,
        )

    def trigger_ahp_recirculation(self, active: bool = True, detune_clifford: bool = True) -> None:
        """Toggle post-burst refractory AHP recirculation back toward Phi = 0.5 equator."""
        self.post_burst_ahp = bool(active)
        if active and detune_clifford and self.clifford_tracker is not None:
            self.clifford_tracker.trigger_ahp_detune()

    def step_clifford_ergodicity(
        self,
        steps: int = 1,
        mode: Literal["CREATIVE", "LOGIC"] | None = None,
    ) -> Dict[str, object]:
        """Advance live SU(2) Clifford-torus {+1,-1}^4 orthant tracking."""
        if self.clifford_tracker is None:
            return {"visited_orthants": 0, "mask_u16": 0, "mode": "NONE", "norm_err": 0.0}
        return self.clifford_tracker.step_torus(steps=steps, mode=mode, dtype=torch.float64)

    def step(
        self,
        state: Tensor,
        anchor: Tensor,
        gamma_override: float | Tensor | None = None,
        j_scale: float = 1.0,
        omega_override: float | None = None,
        lambda_anc_override: float | None = None,
        dynamic_drive: Tensor | None = None,
        beta_k: float = 0.0,
        include_fiber: bool = True,
        velocity: Tensor | None = None,
        wk_kappa_override: float | None = None,
        use_glial_override: bool | None = None,
        compute_energy: bool = True,
        bus_apical: Tensor | None = None,
        eta_bus: Tensor | None = None,
        sc_popout: bool = False,
    ) -> Tuple[Tensor, Tensor]:
        """Execute one geometric update step (Cayley, BAOAB, or v4.0 DIWD quadrature)."""
        dt = self.cfg.dt
        gamma: float | Tensor = self.cfg.gamma if gamma_override is None else gamma_override
        gamma_is_zero = (not isinstance(gamma, Tensor)) and (gamma == 0.0)
        lam = self.cfg.lambda_anc if lambda_anc_override is None else lambda_anc_override
        eff_anc = self._streaming_anchor(anchor, dynamic_drive, beta_k)

        if self.cfg.subunit_diwd and self.cfg.manifold == "su2":
            om_z = self.omega_vec[..., 2]
            if self.cfg.use_demodulated_fiber:
                act = self.active_mask
                denom = act.sum().clamp(min=1.0)
                omega_bar = float(((om_z * act).sum() / denom).item())
            else:
                omega_bar = 0.0
            gamma_f = float(gamma.mean().item()) if isinstance(gamma, Tensor) else float(gamma)
            kappa_eff = self.cfg.wk_kappa if wk_kappa_override is None else float(wk_kappa_override)
            next_psi = diwd_quadrature_step_su2(
                psi=state,
                anchor=eff_anc,
                src_idx=self.src_idx,
                j_sparse=self.j_sparse,
                active_mask=self.active_mask,
                omega_z=om_z,
                bus_apical=bus_apical,
                eta_bus=eta_bus,
                dt=dt,
                gamma=gamma_f,
                lambda_anc=float(lam),
                j_scale=float(j_scale),
                g_winfree=self.cfg.g_winfree,
                g_bac=self.cfg.g_bac,
                d_base=self.cfg.d_fork,
                wk_kappa=kappa_eff,
                gaba_b_shunt=self.gaba_b_shunt,
                omega_bar=omega_bar,
                prime_arch_gain=self.cfg.prime_arch_gain,
                dm_gain=self.cfg.dm_gain,
                phi4_kappa=self.cfg.phi4_kappa,
                phi4_alpha=self.cfg.phi4_alpha,
                phi_max=0.96 if self.cfg.open_throat_v41 else 1.0,
                gamma_ahp=self.cfg.gamma_ahp if self.cfg.open_throat_v41 else 0.0,
                post_burst=self.post_burst_ahp if self.cfg.open_throat_v41 else False,
                include_fiber=include_fiber,
                sc_popout=sc_popout,
            )
            if self.cfg.track_clifford_orthants and self.clifford_tracker is not None:
                self.clifford_tracker.observe_spinors(next_psi)
            self.last_fp_loss = float(((next_psi - state) ** 2).sum(dim=-1).detach().mean().item())
            h_rec = self._gather_field(state, j_scale=j_scale)
            _, glial_tens = glial_unit_ball_project(h_rec + lam * eff_anc)
            self.last_glial_tension = float(glial_tens.detach().mean().item())
            energy = (
                GenericLyapunovHalter.energy(state, eff_anc, h_rec, lam)
                if compute_energy
                else torch.zeros(state.shape[:-2], dtype=state.dtype, device=state.device)
            )
            return next_psi, energy

        h_rec = self._gather_field(state, j_scale=j_scale)

        kappa_eff = self.cfg.wk_kappa if wk_kappa_override is None else float(wk_kappa_override)
        if kappa_eff > 0.0:
            g_wk, _ = wk_stiffening_factor(state, self.src_idx, active_mask=self.active_mask, kappa=kappa_eff)
            h_rec = h_rec * g_wk.unsqueeze(-1).unsqueeze(-1)
            self.last_wk_gain = float(g_wk.detach().mean().item())
        else:
            self.last_wk_gain = 1.0

        h_raw = h_rec + lam * eff_anc
        if self.cfg.phi4_kappa > 0.0:
            from holofield.spinor_math import rational_phi4_stabilizer

            h_raw = h_raw + rational_phi4_stabilizer(state, kappa=self.cfg.phi4_kappa, alpha=self.cfg.phi4_alpha)
        h_eff_proj, glial_tens = glial_unit_ball_project(h_raw)
        self.last_glial_tension = float(glial_tens.detach().mean().item())
        use_glial = self.cfg.use_glial_projection if use_glial_override is None else bool(use_glial_override)
        h_tot = h_eff_proj if use_glial else h_raw

        energy = (
            GenericLyapunovHalter.energy(state, eff_anc, h_rec, lam)
            if compute_energy
            else torch.zeros(state.shape[:-2], dtype=state.dtype, device=state.device)
        )

        if self.cfg.integrator == "baoab" and self.cfg.manifold in ("s2", "su2"):
            v_in = (
                torch.zeros((*state.shape[:-1], 3), dtype=state.dtype, device=state.device)
                if velocity is None
                else velocity
            )
            alpha_scale = (gamma / max(1e-6, self.cfg.gamma))
            alpha_eff = (
                torch.clamp(self.cfg.baoab_alpha * alpha_scale, min=0.25)
                if isinstance(alpha_scale, Tensor)
                else max(0.25, self.cfg.baoab_alpha * float(alpha_scale))
            )
            if self.cfg.manifold == "su2":
                om_z = self.omega_vec[..., 2:3]
                if self.cfg.use_demodulated_fiber:
                    act = self.active_mask.unsqueeze(-1)
                    om_bar = (om_z * act).sum() / act.sum().clamp(min=1.0)
                    om_z = om_z - om_bar
                fib_r = (
                    cayley_fiber_rotor(((0.5 * dt) * om_z).squeeze(-1))
                    if include_fiber
                    else None
                )
                next_s, next_v, eq_res = baoab_step_su2(
                    state,
                    v_in,
                    h_tot,
                    dt=dt,
                    mu=self.cfg.baoab_mu,
                    alpha_c=alpha_eff,
                    gamma_c=self.cfg.baoab_coriolis,
                    fiber_rotor=fib_r,
                )
            else:
                next_s, next_v, eq_res = baoab_step_s2(
                    state,
                    v_in,
                    h_tot,
                    dt=dt,
                    mu=self.cfg.baoab_mu,
                    alpha_c=alpha_eff,
                    gamma_c=self.cfg.baoab_coriolis,
                )
            self._last_step_velocity = next_v
            self.last_eq_loss = float(eq_res.detach().mean().item())
            self.last_fp_loss = float(((next_s - state) ** 2).sum(dim=-1).detach().mean().item())
            return next_s, energy

        if self.cfg.manifold == "su2":
            # Lie-algebra torque driving state toward h_tot without leaving S^3
            # For unit q and target h: Im(h * q*) vanishes when q aligns with h
            torque = quat_im(quat_mul(h_tot, quat_conj(state)))
            w = (0.5 * dt * gamma) * torque
            if omega_override is not None:
                # Left global precession (nonzero only when caller requests it)
                w = w + (0.5 * dt * omega_override) * torch.tensor(
                    [0.0, 0.0, 1.0], dtype=state.dtype, device=state.device
                )
            rotor_left = cayley_su2(w)
            next_q = quat_mul(rotor_left, state)
            if include_fiber:
                # Right U(1) Hopf fiber precession preserves Bloch projection & left SU(2) equivariance
                om_z = self.omega_vec[..., 2:3]
                if self.cfg.use_demodulated_fiber:
                    act = self.active_mask.unsqueeze(-1)
                    om_bar = (om_z * act).sum() / act.sum().clamp(min=1.0)
                    om_z = om_z - om_bar
                fib_ang = (0.5 * dt) * om_z
                if omega_override is not None:
                    fib_ang = fib_ang + (0.5 * dt * omega_override)
                next_q = quat_mul(next_q, cayley_fiber_rotor(fib_ang.squeeze(-1)))
            self.last_fp_loss = float(((next_q - state) ** 2).sum(dim=-1).detach().mean().item())
            return next_q, energy

        if self.cfg.manifold == "h3":
            # Damped attraction toward h_tot inside Poincare ball B^3_c
            v = gamma * (h_tot - state)
            if omega_override is not None and omega_override != 0.0:
                # Skew rotation in (x, y) breaks Vainberg reciprocity when gamma==0
                rot = torch.stack((-state[..., 1], state[..., 0], torch.zeros_like(state[..., 2])), dim=-1)
                v = v + omega_override * rot
            next_y = poincare_mobius_step(state, v, c=self.cfg.curvature_c, dt=dt, max_sq=0.995)
            self.last_fp_loss = float(((next_y - state) ** 2).sum(dim=-1).detach().mean().item())
            return next_y, energy

        # Generalized S^(D-1) (covers "s2" D=3 and "sd" D=8 / arbitrary D)
        h_tan = tangent_project_sd(state, h_tot)
        omega_val = self.cfg.omega if omega_override is None else omega_override
        if omega_val != 0.0:
            # Skew-symmetric adjacent-pair rotation preserves ||s|| == 1 identically (Liouville when gamma==0)
            s_even = state[..., 0::2]
            s_odd = state[..., 1::2]
            skew = torch.zeros_like(state)
            n_pairs = min(s_even.shape[-1], s_odd.shape[-1])
            skew[..., 0 : 2 * n_pairs : 2] = -s_odd[..., :n_pairs]
            skew[..., 1 : 2 * n_pairs : 2] = s_even[..., :n_pairs]
            # Scale step direction: gamma governs dissipative attraction, omega_val governs unitary rotation
            if gamma_is_zero:
                next_s = mobius_retraction_sd(state, skew, omega_val * dt)
            else:
                h_eff = gamma * h_tan + omega_val * skew
                next_s = mobius_retraction_sd(state, h_eff, dt)
        else:
            next_s = mobius_retraction_sd(state, h_tan, gamma * dt)
        self.last_fp_loss = float(((next_s - state) ** 2).sum(dim=-1).detach().mean().item())
        return next_s, energy

    def step_baoab(
        self,
        state: Tensor,
        velocity: Tensor,
        anchor: Tensor,
        gamma_override: float | Tensor | None = None,
        j_scale: float = 1.0,
        lambda_anc_override: float | None = None,
        include_fiber: bool = True,
        wk_kappa_override: float | None = None,
        use_glial_override: bool | None = None,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Explicit second-order BAOAB step returning (next_s, next_v, energy, eq_loss, fp_loss)."""
        prev_int = self.cfg.integrator
        self.cfg.integrator = "baoab"
        try:
            next_s, energy = self.step(
                state=state,
                anchor=anchor,
                gamma_override=gamma_override,
                j_scale=j_scale,
                lambda_anc_override=lambda_anc_override,
                include_fiber=include_fiber,
                velocity=velocity,
                wk_kappa_override=wk_kappa_override,
                use_glial_override=use_glial_override,
            )
            next_v = (
                self._last_step_velocity
                if self._last_step_velocity is not None
                else torch.zeros((*state.shape[:-1], 3), dtype=state.dtype, device=state.device)
            )
            eq_t = torch.tensor(self.last_eq_loss, dtype=state.dtype, device=state.device)
            fp_t = ((next_s - state) ** 2).sum(dim=-1).mean()
            return next_s, next_v, energy, eq_t, fp_t
        finally:
            self.cfg.integrator = prev_int

    def run_loops(
        self,
        anchor: Tensor,
        initial_state: Tensor | None = None,
        steps: int = 32,
        gamma_override: float | None = None,
        j_scale: float = 1.0,
        omega_override: float | None = None,
        lambda_anc_override: float | None = None,
        include_fiber: bool = True,
        halter: GenericLyapunovHalter | None = None,
        no_grad_loops: bool = True,
        streaming_beta_max: float = 0.0,
    ) -> Tuple[Tensor, list[float], int]:
        """Run K damped open-spinor loops; returns (final_state, energies, executed_steps)."""
        s = anchor.clone() if initial_state is None else initial_state.clone()
        v: Tensor | None = (
            torch.zeros((*s.shape[:-1], 3), dtype=s.dtype, device=s.device)
            if (self.cfg.integrator == "baoab" and self.cfg.manifold in ("s2", "su2"))
            else None
        )
        energies: list[float] = []
        prev_e: Tensor | None = None
        ctx = torch.no_grad() if no_grad_loops else torch.enable_grad()
        executed = 0
        with ctx:
            for k in range(steps):
                beta_k = streaming_beta_max * (1.0 - math.exp(-0.1 * k)) if streaming_beta_max > 0.0 else 0.0
                s, e = self.step(
                    state=s,
                    anchor=anchor,
                    gamma_override=gamma_override,
                    j_scale=j_scale,
                    omega_override=omega_override,
                    lambda_anc_override=lambda_anc_override,
                    dynamic_drive=s if beta_k > 0.0 else None,
                    beta_k=beta_k,
                    include_fiber=include_fiber,
                    velocity=v,
                )
                if v is not None and self._last_step_velocity is not None:
                    v = self._last_step_velocity
                if self.cfg.manifold in ("su2", "s2") and (k + 1) % 64 == 0 and not self.cfg.subunit_diwd:
                    # Zero-SFU Newton-Raphson renormalization curbs float32 unit-sphere drift
                    s = s * (1.5 - 0.5 * (s * s).sum(dim=-1, keepdim=True))
                energies.append(float(e.mean().item()))
                executed = k + 1
                if halter is not None and prev_e is not None and halter.should_halt(k, prev_e, e):
                    break
                prev_e = e
            if self.cfg.manifold in ("su2", "s2") and not self.cfg.subunit_diwd:
                # Always anchor unit norm at block exit (zero-SFU Newton-Raphson, curbs short-loop drift)
                s = s * (1.5 - 0.5 * (s * s).sum(dim=-1, keepdim=True))
        if self.cfg.subunit_diwd and self.cfg.manifold == "su2":
            self.last_collapse = self.hazard_halter.evaluate(s, active_mask=self.active_mask)
            phi_s = (s.detach() * s.detach()).sum(dim=-1)
            if phi_s.dim() == 2:
                phi_s = phi_s.mean(dim=0)
            self._winning_mask = (phi_s >= 0.55) & (self.slot_state != SLOT_DORMANT)
        return s, energies, executed

    def step_sequence_o1(
        self,
        anchor_t: Tensor,
        prev_state: Tensor | None = None,
        k_inner: int = 4,
        streaming_beta: float = 0.0,
        include_fiber: bool = True,
    ) -> Tuple[Tensor, Tensor]:
        """Single-token O(1) persistent-state step (resets BAOAB velocity at block entry)."""
        init_s = anchor_t if prev_state is None else prev_state
        v: Tensor | None = (
            torch.zeros((*init_s.shape[:-1], 3), dtype=init_s.dtype, device=init_s.device)
            if (self.cfg.integrator == "baoab" and self.cfg.manifold in ("s2", "su2"))
            else None
        )
        s = init_s.clone()
        for k in range(k_inner):
            beta_k = streaming_beta * (1.0 - math.exp(-0.1 * k)) if streaming_beta > 0.0 else 0.0
            s, _ = self.step(
                state=s,
                anchor=anchor_t,
                dynamic_drive=s if beta_k > 0.0 else None,
                beta_k=beta_k,
                include_fiber=include_fiber,
                velocity=v,
            )
            if v is not None and self._last_step_velocity is not None:
                v = self._last_step_velocity
        readout = self.readout_vector(s)
        return s, readout

    def run_sequence_parallel(
        self,
        anchors_seq: Tensor,
        initial_state: Tensor | None = None,
        k_inner: int = 4,
        streaming_beta: float = 0.0,
        include_fiber: bool = True,
    ) -> Tuple[Tensor, Tensor]:
        """Run full sequence (..., T, N_max, D) returning (states_seq, readouts_seq).

        Matches sequential step_sequence_o1() calls identically (< 1e-5 float32 / < 1e-12 float64).
        """
        if anchors_seq.dim() == 3:
            # (T, N_max, D)
            t_len = int(anchors_seq.shape[0])
            s_prev = initial_state
            states = []
            readouts = []
            for t in range(t_len):
                s_prev, r_t = self.step_sequence_o1(
                    anchors_seq[t],
                    prev_state=s_prev,
                    k_inner=k_inner,
                    streaming_beta=streaming_beta,
                    include_fiber=include_fiber,
                )
                states.append(s_prev)
                readouts.append(r_t)
            return torch.stack(states, dim=0), torch.stack(readouts, dim=0)
        if anchors_seq.dim() == 4:
            # (B, T, N_max, D)
            t_len = int(anchors_seq.shape[1])
            s_prev = initial_state
            states = []
            readouts = []
            for t in range(t_len):
                s_prev, r_t = self.step_sequence_o1(
                    anchors_seq[:, t],
                    prev_state=s_prev,
                    k_inner=k_inner,
                    streaming_beta=streaming_beta,
                    include_fiber=include_fiber,
                )
                states.append(s_prev)
                readouts.append(r_t)
            return torch.stack(states, dim=1), torch.stack(readouts, dim=1)
        raise ValueError(f"Expected anchors_seq shape (T, N, D) or (B, T, N, D), got {tuple(anchors_seq.shape)}")

    def slot_plasticity_multipliers(self, base_eta: float = 1.0) -> Tensor:
        """Per-slot plasticity multipliers honoring Trap-5 fresh peak boost for graduated spinors."""
        return (base_eta * (1.0 + self.grad_plasticity_boost)) * self.active_mask

    def decay_graduated_plasticity(self, decay: float = 0.85, floor: float = 1e-3) -> None:
        """Smoothly anneal Trap-5 graduated spinor plasticity boost back to baseline."""
        with torch.no_grad():
            self.grad_plasticity_boost.mul_(float(decay))
            self.grad_plasticity_boost[self.grad_plasticity_boost < float(floor)] = 0.0

    def readout_vector(self, state: Tensor) -> Tensor:
        """Linear readout honoring Dual GradMax invariant (dormant slots contribute exactly 0.0)."""
        w_masked = self.w_out * self.active_mask.unsqueeze(-1)
        return (state * w_masked).sum(dim=-2)

    def content_status_split(self, state: Tensor) -> Tuple[Tensor, Tensor]:
        """Return explicit (N_content, N_status) slices preventing horizon overwrites."""
        nc = self.cfg.n_content
        ns = self.cfg.n_status
        return state[..., :nc, :], state[..., nc : nc + ns, :]

    def frame_packet(self, state: Tensor | None = None) -> FramePacket:
        s = self.state if state is None else state
        if self.cfg.manifold == "su2":
            return self.frame_readout(s)
        raise ValueError(f"frame_packet expects su2 manifold, got {self.cfg.manifold}")

    def jfb_step(
        self,
        anchor: Tensor,
        target_vec: Tensor,
        k_equilibrium: int = 32,
        gamma_override: float | None = None,
        include_fiber: bool | None = None,
    ) -> Tuple[Tensor, Tensor]:
        """Zero-BPTT 1-step Jacobian-Free Backpropagation (Fung et al., AAAI 2022).

        Runs K loops inside no_grad() to q*, then executes exactly 1 differentiable step.
        Returns (loss, grad_j_sparse) in O(1) loop memory.
        """
        use_fib = self.cfg.use_demodulated_fiber if include_fiber is None else bool(include_fiber)
        q_star, _, _ = self.run_loops(
            anchor=anchor,
            steps=k_equilibrium,
            gamma_override=gamma_override,
            include_fiber=use_fib,
            no_grad_loops=True,
        )
        q_star = q_star.detach()
        q_hat, _ = self.step(
            state=q_star,
            anchor=anchor,
            gamma_override=gamma_override,
            include_fiber=use_fib,
        )
        pred = self.readout_vector(q_hat)
        loss = 0.5 * ((pred - target_vec) ** 2).sum()
        (grad_j,) = torch.autograd.grad(loss, self.j_sparse, allow_unused=True)
        if grad_j is None:
            grad_j = torch.zeros_like(self.j_sparse)
        return loss.detach(), grad_j.detach()


__all__ = [
    "ManifoldKind",
    "SLOT_DORMANT",
    "SLOT_IMMATURE",
    "SLOT_MATURE",
    "HolosphereConfig",
    "GenericLyapunovHalter",
    "weil_measure_subunit",
    "rational_cubic_survival",
    "Resonator2QCFA",
    "CompetingHazardHalter",
    "build_directed_simplex_edges",
    "build_random_sparse_edges",
    "compute_sink_scores",
    "Holosphere",
]
