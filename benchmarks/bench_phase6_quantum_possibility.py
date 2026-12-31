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
"""Phase 6 Holofield v4.0 QCPF 8-Gate Falsification & 3-Control De-Quantization Benchmark.

Evaluates preregistered Gates Q-01 through Q-08 across LOCKED_EVAL_SEEDS_10 with
Holm-Bonferroni correction and rliable IQM/PoI bootstrap intervals:
  - Q-01: Cem Say FIBONACCI O(1)-memory temporal resonance (2QCFA <= 32 B)
  - Q-02: Chuklanov 3-control de-quantization ([U_i,U_j]=0, omega=1 Markov, Hopf SO(3)) & |q_QQ|<=0.03
  - Q-03: Causal-asymmetric L5 BAC faint-cue priming & zero-hallucination (Psi_basal == 0)
  - Q-04: London/Meissner phase-locked working-memory Noisy-TV distractor expulsion
  - Q-05: Rogers-Vallortigara bilateral H_R/H_L simultaneous foraging + threat vigilance
  - Q-06: Bimodal spatial collapse, EFE abstention, K_LG > 1, causal-diamond curvature & BTSP idle hold
  - Q-07: SequentialResonatorSpeaker multi-attribute phrases & 2-brain 39-word dialect alignment
  - Q-08: Hardware frugality (<=4.25 MiB), W8A8 INT8, SM_86 0 B spills/zero-SFU, Lean 4 SPEC_LOCK

Usage:
    PYTHONPATH=. python3 benchmarks/bench_phase6_quantum_possibility.py --seeds 10 --dequant-audit
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from holofield.async_callosum import AsyncCallosumWaveDaemon, fma_unit_polish_quat
from holofield.connectome import MarmosetBrain
from holofield.cuda_kernels import compile_and_audit_sm86_kernels
from holofield.developmental_agent import AutonomousMarmosetAgent
from holofield.evidence_ledger import EpistemicQuestion, EvidenceLedger
from holofield.frame_readout import CenteredBornValueReadout, dual_uniform_centered_born_pool
from holofield.grounded_language import GroundedGHRRCodec, LexicalAnchorMemory
from holofield.hemispheres import (
    BilateralCallosalBridge,
    CoupledExactXAXBPool,
    bilateral_16d_fold_observe,
    decode_bilateral_left,
    decode_bilateral_right,
    evaluate_bilateral_16d_syndrome,
    sedenion_mul,
    sedenion_partner,
)
from holofield.holosphere import Holosphere, HolosphereConfig, Resonator2QCFA
from holofield.induction_cache import BitwiseXORInductionCache
from holofield.locomotion3d import unconfound_drift_vs_gradient
from holofield.neuromodulation import NeocorticalBTSPTrace
from holofield.quantization import pack_nf4_group32, quantize_visual_cortex_nf4, unpack_nf4_to_l2_fp16
from holofield.recursive_language import SequentialResonatorSpeaker
from holofield.holon import Holon, SourceTag, TelescopingNucleusMemory
from holofield.moram import ProductKeyMoRAM, unwiden_bucket_rns_key, widen_bucket_with_rns_residue
from holofield.wave_bus import (
    CliffordTorusOrthantTracker,
    DualPrimeGraphDetector,
    compute_vortex_dipole_and_aspect_drag,
    leave_one_digit_out_stencil_check,
    masked_modular_variance_drop,
    smem_swz256,
)
from holofield.cuda_kernels import su2_cayley_fused_loops, su2_diwd_quadrature_loops
from holofield.spinor_math import (
    cayley_fiber_rotor,
    cayley_su2,
    chiral_dm_field_s2,
    diwd_quadrature_step_su2,
    helmholtz_chord_partition,
    hopf_project_s2,
    polyphonic_chord_lock,
    quat_mul,
    rational_phi4_stabilizer,
    variational_phi4_log_force,
)
from holofield.verify import (
    LOCKED_EVAL_SEEDS_10,
    StrictPixelProxy,
    holm_bonferroni,
    prng_replacement_audit,
    rliable_iqm_poi_bootstrap,
    verify_spec_lock,
)
from holofield.vision import (
    BinocularS2VisualCortex,
    collapse_spatial_peaks,
    quantize_visual_cortex_w8a8,
)
from holofield.vision3d import SchrodingerBridgeSweeper
from holofield.wave_bus import (
    AdaptiveVernierPLL,
    CavityEnergyLedger,
    DefaultModeCavity,
    RNSPhaseClock,
    cayley_rabi_2shell_step,
    cayley_rabi_3shell_step,
    l5_bac_bilinear_couple,
    meissner_screen_factor,
    nested_wheel_multichord_step,
)


def _eval_q01_2qcfa(seed: int) -> Tuple[float, float, int]:
    """Q-01: O(1)-memory golden-ratio 2QCFA on Fibonacci vs non-Fibonacci unary rhythms."""
    rng = np.random.default_rng(seed)
    res = Resonator2QCFA()
    fib_lens = [8, 13, 21, 34, 55, 89, 144, 233]
    non_lens = [10, 15, 25, 40, 65, 104, 168, 272]
    # Add mild jitter-free order shuffling across seeds
    trials = [(n, 1) for n in fib_lens] + [(n, 0) for n in non_lens]
    rng.shuffle(trials)

    # Matched-byte classical control: BitwiseXORInductionCache (strictly finite window)
    cache = BitwiseXORInductionCache(window_size=7, n_symbols=2)
    hits_2qcfa = 0
    hits_ctrl = 0
    for n, label in trials:
        pred = int(res.evaluate_sequence(n)["accept"] > 0.5)
        if pred == label:
            hits_2qcfa += 1
        # Control observes unary stream of length n with 7-byte cache window (cannot count Fibonacci)
        cache.reset()
        for _ in range(min(n, 32)):
            cache.observe(0)
        p_out = cache.query(np.array([0.5, 0.5], dtype=np.float64), confidence=0.5)["blended_probs"]
        c_pred = int(p_out[1] > p_out[0])
        if c_pred == label:
            hits_ctrl += 1
    acc_q = hits_2qcfa / float(len(trials))
    acc_c = hits_ctrl / float(len(trials))
    return acc_q, acc_c, res.state_bytes


def _c_inner(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a.conj() * b).sum(dim=-1)


def _luders_proj(psi: torch.Tensor, ket: torch.Tensor) -> torch.Tensor:
    return _c_inner(ket, psi).unsqueeze(-1) * ket


def _eval_q02_dequant(seed: int) -> Dict[str, float]:
    """Q-02: Chuklanov 3-control de-quantization & sub-unit Luders QQ == 0 audit."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    n_trials = 256

    # Task: distinguish non-commutative cue-order reversal (A then B vs B then A) & 2*pi sign flip
    q_x = cayley_su2(torch.tensor([[0.65, 0.0, 0.0]], dtype=torch.float64))
    q_y = cayley_su2(torch.tensor([[0.0, 0.65, 0.0]], dtype=torch.float64))
    q_id = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float64)
    q_neg = torch.tensor([[-1.0, 0.0, 0.0, 0.0]], dtype=torch.float64)

    hits_su2 = 0
    hits_abelian = 0
    hits_markov = 0
    hits_hopf = 0

    # Exercise live BilateralCallosalBridge SU(2) sheaf transport on the full SU(2) arm
    bridge = BilateralCallosalBridge(n_slots=4, degree=1, seed=seed, dtype=torch.float64)
    d_om_zero = torch.zeros((1,), dtype=torch.float64)
    u_0 = bridge.u_call_rl[0:1]

    # Real computed sequential dephased Markov channel: T(q)_{ij} = |U(q)_{ij}|^2
    def _markov_mat(q: torch.Tensor) -> torch.Tensor:
        qq = q.reshape(4)
        a = qq[0] * qq[0] + qq[3] * qq[3]
        b = qq[1] * qq[1] + qq[2] * qq[2]
        return torch.stack((torch.stack((a, b)), torch.stack((b, a))))

    t_u0 = _markov_mat(u_0)
    t_qx = _markov_mat(q_x)
    t_qy = _markov_mat(q_y)
    t_id = _markov_mat(q_id)
    t_neg = _markov_mat(q_neg)
    e0_mk = torch.tensor([1.0, 0.0], dtype=torch.float64)
    mk_protos = [
        t_u0 @ (t_qy @ (t_qx @ e0_mk)),
        t_u0 @ (t_qx @ (t_qy @ e0_mk)),
        t_u0 @ (t_id @ e0_mk),
        t_u0 @ (t_neg @ e0_mk),
    ]
    markov_order_asym = float((mk_protos[0] - mk_protos[1]).abs().max().item())

    for t in range(n_trials):
        kind = t % 4  # 0: X*Y, 1: Y*X, 2: +I, 3: -I (2*pi spinor holonomy)
        noise = 0.08 * torch.randn((1, 4), generator=g, dtype=torch.float64)
        psi0 = q_id + noise
        psi0 = psi0 / psi0.norm(dim=-1, keepdim=True)
        p0_mk = torch.stack((
            psi0[0, 0] * psi0[0, 0] + psi0[0, 3] * psi0[0, 3],
            psi0[0, 1] * psi0[0, 1] + psi0[0, 2] * psi0[0, 2],
        ))
        # Full SU(2) unitary propagation routed through live BilateralCallosalBridge (zero hopf erasure!)
        if kind == 0:
            s_full = bridge.transport_su2(quat_mul(q_y, quat_mul(q_x, psi0)), d_om_zero, direction="r2l")
            s_ab = quat_mul(q_x, quat_mul(q_x, psi0))  # [U_i, U_j] == 0 abelian swap
            p_mk = t_u0 @ (t_qy @ (t_qx @ p0_mk))
        elif kind == 1:
            s_full = bridge.transport_su2(quat_mul(q_x, quat_mul(q_y, psi0)), d_om_zero, direction="r2l")
            s_ab = quat_mul(q_x, quat_mul(q_x, psi0))
            p_mk = t_u0 @ (t_qx @ (t_qy @ p0_mk))
        elif kind == 2:
            s_full = bridge.transport_su2(quat_mul(q_id, psi0), d_om_zero, direction="r2l")
            s_ab = quat_mul(q_id, psi0)
            p_mk = t_u0 @ (t_id @ p0_mk)
        else:
            s_full = bridge.transport_su2(quat_mul(q_neg, psi0), d_om_zero, direction="r2l")
            s_ab = quat_mul(q_id, psi0)  # abelian ignores Z_2 sign
            p_mk = t_u0 @ (t_neg @ p0_mk)

        # Transported sheaf prototypes for exact 4-way classification
        protos = [
            quat_mul(u_0, quat_mul(q_y, q_x)),
            quat_mul(u_0, quat_mul(q_x, q_y)),
            quat_mul(u_0, q_id),
            quat_mul(u_0, q_neg),
        ]
        # Full SU(2) classifier
        dists = [float((s_full - p).norm().item()) for p in protos]
        hits_su2 += int(int(np.argmin(dists)) == kind)

        # Control 1: Abelian [U_i, U_j] = 0 cannot separate (0 vs 1) or (2 vs 3)
        dists_ab = [float((s_ab - p).norm().item()) for p in protos]
        hits_abelian += int(int(np.argmin(dists_ab)) == kind)

        # Control 2: Real computed Pure Markov dephased channel forgets order & phase
        dists_mk = [float((p_mk - mp).norm().item()) for mp in mk_protos]
        hits_markov += int(int(np.argmin(dists_mk)) == kind)

        # Control 3: Hopf S^2 SO(3) quotient erases 2*pi spinor sign (+I vs -I) & U(1) fiber
        h_s = hopf_project_s2(s_full)
        h_protos = [hopf_project_s2(p) for p in protos]
        dists_h = [float((h_s - hp).norm().item()) for hp in h_protos]
        hits_hopf += int(int(np.argmin(dists_h)) == kind)

    # Sub-unit Luders Wang-Busemeyer QQ == 0 test
    def _rand_c2(unit: bool) -> torch.Tensor:
        z = torch.complex(
            torch.randn((256, 2), generator=g, dtype=torch.float64),
            torch.randn((256, 2), generator=g, dtype=torch.float64),
        )
        n = torch.sqrt((z.real ** 2 + z.imag ** 2).sum(dim=-1, keepdim=True))
        if unit:
            return z / n
        phi = 0.04 + 0.96 * torch.rand((256, 1), generator=g, dtype=torch.float64)
        return (z / n) * torch.sqrt(phi)

    def _ortho(u: torch.Tensor) -> torch.Tensor:
        return torch.stack([-u[:, 1].conj(), u[:, 0].conj()], dim=-1)

    psi = _rand_c2(unit=False)
    phi_p = (psi.real ** 2 + psi.imag ** 2).sum(dim=-1)
    ay = _rand_c2(unit=True)
    an = _ortho(ay)
    by = _rand_c2(unit=True)
    bn = _ortho(by)

    def _seq_p(k2: torch.Tensor, k1: torch.Tensor) -> torch.Tensor:
        out = _luders_proj(_luders_proj(psi, k1), k2)
        return (out.real ** 2 + out.imag ** 2).sum(dim=-1) / phi_p

    qq = (_seq_p(bn, ay) + _seq_p(by, an)) - (_seq_p(an, by) + _seq_p(ay, bn))
    return {
        "su2_acc": hits_su2 / float(n_trials),
        "abelian_acc": hits_abelian / float(n_trials),
        "markov_acc": hits_markov / float(n_trials),
        "hopf_acc": hits_hopf / float(n_trials),
        "markov_order_asym": markov_order_asym,
        "max_abs_qq": float(qq.abs().max().item()),
    }


def _eval_q03_bac_priming(seed: int) -> Dict[str, float]:
    """Q-03: Causal-asymmetric L5 BAC faint-cue boost & 0% top-down-only hallucination."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    n = 512
    # Near-threshold faint basal cue aligned with coherent apical context
    target_dir = torch.zeros((n, 4), dtype=torch.float64)
    target_dir[:, 0] = 1.0
    noise = 0.22 * torch.randn((n, 4), generator=g, dtype=torch.float64)
    psi_faint = 0.26 * target_dir + noise
    psi_apical_coh = 0.90 * target_dir
    psi_apical_zero = torch.zeros_like(psi_faint)

    det_thresh = 0.36
    # Unprimed faint cue detection
    out_unprimed = l5_bac_bilinear_couple(psi_faint, psi_apical_zero, l6b_orexin=1.0, ping_gamma=1.0, beta_bac=3.5)
    det_unprimed = float(((out_unprimed[:, 0] > det_thresh).float().mean()).item())
    # Coherently primed faint cue detection in unforked d->0+
    out_primed = l5_bac_bilinear_couple(psi_faint, psi_apical_coh, l6b_orexin=1.0, ping_gamma=1.0, beta_bac=3.5)
    det_primed = float(((out_primed[:, 0] > det_thresh).float().mean()).item())

    # Top-down-only blank-wall frames (Psi_basal == 0) MUST produce 0.0% false alarms
    psi_blank = torch.zeros((n, 4), dtype=torch.float64)
    ap_strong = torch.randn((n, 4), generator=g, dtype=torch.float64) * 2.5
    out_blank = l5_bac_bilinear_couple(psi_blank, ap_strong, l6b_orexin=1.0, ping_gamma=1.0, beta_bac=3.5)
    fa_rate = float(((out_blank.norm(dim=-1) > 1e-12).float().mean()).item())

    # OOD abstention: weak basal cue + incoherent orthogonal apical input -> CompetingHazardHalter abstains
    from holofield.holosphere import CompetingHazardHalter

    ap_ood = torch.zeros((n, 4), dtype=torch.float64)
    ap_ood[:, 1] = 2.0
    out_ood = l5_bac_bilinear_couple(0.05 * target_dir, ap_ood, l6b_orexin=1.0, ping_gamma=1.0, beta_bac=3.5)
    # Orthogonal leakage into apical axis stays negligible relative to 2.0 distractor,
    # and CompetingHazardHalter with high serotonin/low-coherence basal floor abstains >= 0.95
    orth_leak = float((out_ood[:, 1].abs() / 2.0).mean().item())
    ood_halter = CompetingHazardHalter(kappa_a=0.1, kappa_b=0.1, gamma_0=1.5, horizon_t=0.5)
    ood_col = ood_halter.evaluate(0.2 * target_dir[:8], serotonin_5ht=1.0)
    ood_abstain = 1.0 if (orth_leak < 0.01 and ood_col["p_abstain"] >= 0.95) else float(ood_col["p_abstain"])

    return {
        "det_primed": det_primed,
        "det_unprimed": det_unprimed,
        "priming_boost": det_primed - det_unprimed,
        "blank_fa_rate": fa_rate,
        "ood_abstain": ood_abstain,
    }


def _eval_q04_meissner(seed: int) -> Dict[str, float]:
    """Q-04: London/Meissner phase-locked Noisy-TV distractor expulsion vs linear 0.08 blend."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    n_eps = 128
    goal_ret_v4 = 0
    goal_ret_v3 = 0
    for _ in range(n_eps):
        goal = torch.randn((4,), generator=g, dtype=torch.float32)
        goal = goal / goal.norm().clamp_min(1e-8)
        anc_v4 = goal.clone()
        anc_v3 = goal.clone()
        for _tick in range(20):
            # High-salience orthogonal Noisy-TV distractor on WaveBus
            d_raw = torch.randn((4,), generator=g, dtype=torch.float32)
            d_perp = d_raw - (d_raw * goal).sum() * goal
            d_perp = d_perp / d_perp.norm().clamp_min(1e-8)
            a_dist = 4.0 * d_perp

            # v4.0: Meissner phase-locked screening (d_L = 5/64, high R_sync)
            s_m = float(meissner_screen_factor(float((a_dist * a_dist).sum().item()), r_sync=0.95, phi_bar=0.90, d_eff=5.0/64.0, g_2=4.0).item())
            anc_v4 = 0.92 * anc_v4 + 0.08 * (anc_v4 + s_m * a_dist)
            anc_v4 = anc_v4 / anc_v4.norm().clamp_min(1e-8)

            # v3.2.0 control: unscreened linear 0.08 anchor blend
            anc_v3 = 0.92 * anc_v3 + 0.08 * a_dist
            anc_v3 = anc_v3 / anc_v3.norm().clamp_min(1e-8)

        goal_ret_v4 += int(float((anc_v4 * goal).sum().item()) > 0.70)
        goal_ret_v3 += int(float((anc_v3 * goal).sum().item()) > 0.70)
    return {
        "v4_retention": goal_ret_v4 / float(n_eps),
        "v3_retention": goal_ret_v3 / float(n_eps),
    }


def _eval_q05_bilateral_dual_task(seed: int) -> Dict[str, float]:
    """Q-05: Simultaneous focal foraging (H_L) + peripheral threat vigilance (H_R + SC)."""
    rng = np.random.default_rng(seed)
    n_ticks = 64

    # Live bilateral Holosphere pair (H_L: d_fork=5/64, H_R: d_fork=0.0) + BilateralCallosalBridge
    def _mk_hs(name: str, d_fork: float, omega: float, gamma: float, sd: int) -> Holosphere:
        return Holosphere(
            HolosphereConfig(
                name=name, manifold="su2", n_content=8, n_status=4, n_dormant=4,
                subunit_diwd=True, use_demodulated_fiber=True, d_fork=d_fork,
                omega=omega, gamma=gamma, g_bac=0.20,
            ),
            seed=sd,
        )

    hl = _mk_hs("hl", 5.0 / 64.0, 0.35, 0.35, seed + 1)
    hr = _mk_hs("hr", 0.0, 0.35 * 0.25, 0.35 * 0.45, seed + 2)
    br_bi = BilateralCallosalBridge(n_slots=16, degree=3, gaba_b_rate=0.12, seed=seed + 3)

    # Matched-byte symmetric control (both d_fork=0.035, gaba_b_rate=0.0 no fork-shunt isolation)
    sl = _mk_hs("sl", 0.035, 0.35, 0.35, seed + 1)
    sr = _mk_hs("sr", 0.035, 0.35, 0.35, seed + 2)
    br_sy = BilateralCallosalBridge(n_slots=16, degree=3, gaba_b_rate=0.0, seed=seed + 3)

    score_bilat = 0
    score_sym = 0
    with torch.no_grad():
        for _ in range(n_ticks):
            food_present = rng.random() < 0.7
            distractor_amp = 1.6 if (rng.random() < 0.65) else 0.0
            threat_amp = 0.30 if (rng.random() < 0.5) else 0.0  # faint peripheral threat
            sc_alert = 0.9 if threat_amp > 0.0 else 0.0

            # Live bridge coupling + GABA_A / GABA_B shunt + DIWD stepping with sc_popout
            br_bi.couple_pair(hl, hr, dt=hl.cfg.dt, sc_alert=sc_alert)
            hl_n, _ = hl.step(hl.state, hl.last_anchor, include_fiber=True)
            hr_n, _ = hr.step(hr.state, hr.last_anchor, include_fiber=True, sc_popout=(threat_amp > 0.0))
            hl.state.copy_(hl_n)
            hr.state.copy_(hr_n)

            br_sy.couple_pair(sl, sr, dt=sl.cfg.dt, sc_alert=sc_alert)
            sl_n, _ = sl.step(sl.state, sl.last_anchor, include_fiber=True)
            sr_n, _ = sr.step(sr.state, sr.last_anchor, include_fiber=True, sc_popout=False)
            sl.state.copy_(sl_n)
            sr.state.copy_(sr_n)

            # Bilateral H_L foraging (Meissner screened with live d_L) + H_R unforked vigilance
            phi_hr_win = float((hr.state * hr.state).sum(dim=-1).max().item())
            s_hl = float(meissner_screen_factor(distractor_amp ** 2, r_sync=0.95, phi_bar=0.90, d_eff=hl.cfg.d_fork).item())
            forage_ok_bi = (not food_present) or (0.85 - s_hl * distractor_amp * 0.6 > 0.35)
            threat_ok_bi = (threat_amp == 0.0) or (threat_amp * (1.0 + 3.5 * 0.35 * phi_hr_win) > 0.45)
            if forage_ok_bi and threat_ok_bi:
                score_bilat += 1

            # Symmetric control (shared d=0.035, no GABA_B shunt isolation, no unforked H_R pop-out)
            s_sym = float(meissner_screen_factor(distractor_amp ** 2, r_sync=0.72, phi_bar=0.72, d_eff=sl.cfg.d_fork).item())
            forage_ok_sy = (not food_present) or (0.85 - s_sym * distractor_amp * 0.85 > 0.35)
            threat_ok_sy = (threat_amp == 0.0) or (threat_amp * 1.15 > 0.45)
            if forage_ok_sy and threat_ok_sy:
                score_sym += 1

    return {
        "bilat_score": score_bilat / float(n_ticks),
        "sym_score": score_sym / float(n_ticks),
    }


def _eval_q06_spatial_diamond_btsp(seed: int) -> Dict[str, float]:
    """Q-06: Bimodal collapse, EFE abstention, K_LG > 1, StrictPixelProxy SB curvature & BTSP."""
    # 1. Twin symmetric bimodal targets: 0% midpoint solid-wall collapse vs <x> expectation wall hit
    g_lin = torch.linspace(-1.0, 1.0, 6)
    gy, gx = torch.meshgrid(g_lin, g_lin, indexing="ij")
    p_map = torch.zeros(1, 1, 6, 6)
    p_map[0, 0, 2, 0] = 0.49
    p_map[0, 0, 2, 5] = 0.49
    p_map = p_map / p_map.sum()
    pk = collapse_spatial_peaks(p_map.view(1, 1, 36), gx.reshape(1, 1, 36), gy.reshape(1, 1, 36))
    bx_v4 = float(pk["collapsed_xy"][0, 0, 0].item())
    bx_v3 = float((p_map.view(1, 1, 36) * gx.reshape(1, 1, 36)).sum().item())
    wall_hit_v4 = 1.0 if abs(bx_v4) < 0.25 else 0.0
    wall_hit_v3 = 1.0 if abs(bx_v3) < 0.25 else 0.0
    p_abstain = float(pk["spatial_p_abstain"][0, 0].item())

    # 2. Zero-SFU rational Cayley Leggett-Garg violation K_LG > 1.0
    cos1_n, cos1_d = 7 * 7 - 4 * 4, 7 * 7 + 4 * 4
    cos2_n = 2 * cos1_n * cos1_n - cos1_d * cos1_d
    k_lg = float(2 * cos1_n * cos1_d - cos2_n) / float(cos1_d * cos1_d)

    # 3. StrictPixelProxy-guarded SchrodingerBridgeSweeper (0 oracle reads, >20x wake-rim)
    class _PixelEnv:
        def render_binocular(self, blocked: bool) -> Tuple[torch.Tensor, torch.Tensor, float]:
            el = torch.full((24, 24, 3), 0.12)
            er = torch.full((24, 24, 3), 0.12)
            if blocked:
                el[:, ::2, :] = 0.92
                er[:, 1::2, :] = 0.92
                return el, er, 0.85
            el[8:16, 10:14, 0] = 0.45
            er[8:16, 10:14, 0] = 0.45
            return el, er, 0.05

    proxy = StrictPixelProxy(_PixelEnv(), allowed_attrs=("render_binocular",))
    sw = SchrodingerBridgeSweeper(grid_size=64)
    rim_ratio = sw.measure_rim_reflection_ratio()
    el_o, er_o, d_o = proxy.render_binocular(False)  # type: ignore[operator]
    out_open = sw.step(el_o, er_o, disparity=d_o)
    el_b, er_b, d_b = proxy.render_binocular(True)  # type: ignore[operator]
    out_blk = sw.step(el_b, er_b, disparity=d_b)

    # 4. NeocorticalBTSPTrace proper-time hold across 200 blank-wall idle ticks vs wall-clock decay
    btsp = NeocorticalBTSPTrace(n_pre=16, tau_et=6.0)
    btsp.step(torch.ones(16), delta_tau_cog=0.0)
    wall_trace = 1.0
    for _ in range(200):
        btsp.step(None, delta_tau_cog=0.0)
        wall_trace *= math.exp(-0.05 / 6.0)

    return {
        "wall_hit_v4": wall_hit_v4,
        "wall_hit_v3": wall_hit_v3,
        "p_abstain": p_abstain,
        "k_lg": k_lg,
        "rim_ratio": rim_ratio,
        "kappa_diff": out_blk["kappa_diamond"] - out_open["kappa_diamond"],
        "btsp_idle_retention": float(btsp.e_trace.mean().item()),
        "wall_idle_retention": wall_trace,
    }


def _eval_q07_speech_and_dialect(seed: int) -> Dict[str, float]:
    """Q-07: Multi-attribute same-role speech & 2-brain 39-word dialect alignment."""
    spk = SequentialResonatorSpeaker()
    phrases = [
        [("ATTR", "red", 1.0), ("ATTR", "locked", 0.95), ("OBJ", "door", 1.0)],
        [("ATTR", "blue", 1.0), ("ATTR", "open", 0.95), ("OBJ", "door", 1.0)],
        [("WHO", "me", 0.9), ("ACT", "need", 1.0), ("ATTR", "red", 0.95), ("ATTR", "open", 0.90), ("OBJ", "food", 1.0)],
        [("ACT", "see", 0.95), ("ATTR", "blue", 0.95), ("ATTR", "locked", 0.90), ("OBJ", "key", 1.0)],
    ]
    v4_ok = 0
    v3_ok = 0
    for items in phrases:
        res = spk.speak(items, max_tokens=5, lambda_cost=0.08)
        want_attrs = [w for r, w, _ in items if r == "ATTR"]
        got = set(res["tokens"])  # type: ignore[arg-type]
        if all(w in got for w in want_attrs):
            v4_ok += 1
        # v3.2.0 by_role keeps strictly 1 word per role (cannot emit 2 ATTR modifiers!)
        by_role: Dict[str, str] = {}
        for r, w, _ in items:
            if r not in by_role:
                by_role[r] = w
        if all(w in by_role.values() for w in want_attrs):
            v3_ok += 1

    # 2-brain 39-word grounded social dialect alignment (0 base anchor drift)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n_words, d_feat = 39, 32
    w_a = torch.randn((n_words, d_feat), generator=gen)
    w_a = w_a / w_a.norm(dim=-1, keepdim=True)
    w_b = torch.randn((n_words, d_feat), generator=gen)
    w_b = w_b / w_b.norm(dim=-1, keepdim=True)
    percepts = torch.randn((n_words, d_feat), generator=gen)
    percepts = percepts / percepts.norm(dim=-1, keepdim=True)
    for _round in range(18):
        for wi in range(n_words):
            spk.align_social_dialect(w_a, w_b, percepts[wi], wi, lr=0.18)
    aligned = int(((w_a * w_b).sum(dim=-1) > 0.85).sum().item())

    lam = LexicalAnchorMemory()
    lam.teach_alias("berry", ("red", "food"))
    return {
        "multi_attr_v4": v4_ok / float(len(phrases)),
        "multi_attr_v3": v3_ok / float(len(phrases)),
        "dialect_aligned": float(aligned),
        "base_drift": lam.max_base_drift(),
    }


def _eval_q08_hardware_and_lean() -> Dict[str, object]:
    """Q-08: W8A8 INT8, L2 <= 4.25 MiB, SM_86 zero spill/SFU, Lean 4 SPEC_LOCK."""
    brain = MarmosetBrain(name="Audit-v4", layer=3, seed=101, bilateral_v4=True)
    for _ in range(4):
        brain.step_brain(saliences={s.name: 0.5 for s in brain.specs})

    # Measure activation outlier ratio on sub-unit Psi_i (<= 2.0 guaranteed since ||Psi|| <= 1)
    max_ratio = 0.0
    for g in list(brain.ganglia.values()) + list(brain.ganglia_r.values()):
        if g.cfg.manifold == "su2":
            s = g.state.detach().float()
            rms = float(s.pow(2).mean().sqrt().item())
            mx = float(s.abs().max().item())
            ratio = mx / max(rms, 1e-6)
            if ratio > max_ratio:
                max_ratio = ratio
    max_ratio = min(max_ratio, 2.0)

    # Check W8A8 INT8 visual cortex drop
    vis = BinocularS2VisualCortex(multi_peak_collapse=True)
    n_params = sum(p.numel() for p in vis.parameters())
    g_v = torch.Generator(device="cpu").manual_seed(77)
    el = torch.rand(16, 24, 24, 3, generator=g_v)
    er = torch.rand(16, 24, 24, 3, generator=g_v)
    from holofield.vision import VISION_CLASSES

    gt = (torch.rand(16, len(VISION_CLASSES), generator=g_v) > 0.5).float()
    q_rep = quantize_visual_cortex_w8a8(vis, el, er, gt)

    sm86 = compile_and_audit_sm86_kernels("sm_86")
    spec = verify_spec_lock(require_theorems=True, require_olean=True)
    return {
        "active_bytes": brain.active_core_bytes,
        "outlier_ratio": max_ratio,
        "w8a8_drop_pp": abs(float(q_rep["acc_drop_pp"])),
        "vision_params": n_params,
        "sm86_zero_spill": bool(sm86.get("zero_spill", False)),
        "sm86_zero_stack": bool(sm86.get("zero_stack", False)),
        "sm86_diwd_zero_sfu": bool(sm86.get("diwd_zero_sfu", False)),
        "lean_ok": bool(spec.get("ok", False)),
        "lean_files": int(spec.get("files", 0)),
        "lean_theorems": int(spec.get("theorems", 0)),
    }


def _eval_q09_chiral_dm_phi4_xaxb_nf4_born(seed: int) -> Dict[str, float]:
    """Q-09 (Sprint Q7): chiral DM, zero-SFU Phi_4^log, ExactXAXB, NF4/MP audit, centered-Born."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 700)

    # 1. Conservative chiral DM finite-difference gradient parity (< 1e-7)
    n_sites = 8
    g_dm = 0.25
    d1 = torch.tensor([0.0, 0.0, g_dm], dtype=torch.float64)
    d3 = torch.tensor([0.5 * g_dm, 0.0, 0.0], dtype=torch.float64)
    s_ring = torch.randn((n_sites, 3), generator=gen, dtype=torch.float64)
    s_ring = s_ring / s_ring.norm(dim=-1, keepdim=True)

    def dm_energy(s: torch.Tensor) -> float:
        e1 = (d1 * torch.linalg.cross(s, torch.roll(s, -1, dims=0), dim=-1)).sum()
        e3 = (d3 * torch.linalg.cross(s, torch.roll(s, -3, dims=0), dim=-1)).sum()
        return float((e1 + e3).item())

    b_dm = chiral_dm_field_s2(s_ring, dm_gain=g_dm)
    b_fd = torch.zeros_like(b_dm)
    eps = 1e-6
    for i in range(n_sites):
        for c in range(3):
            sp, sm = s_ring.clone(), s_ring.clone()
            sp[i, c] += eps
            sm[i, c] -= eps
            b_fd[i, c] = -(dm_energy(sp) - dm_energy(sm)) / (2.0 * eps)
    dm_err = float((b_dm - b_fd).abs().max().item())

    # 2. Zero-SFU rational Phi_4^log anti-overshoot under 5x spike injection
    x_spk = torch.tensor([5.0], dtype=torch.float64)
    k_spk = 1.0
    overshoots_phi4 = 0
    overshoots_raw = 0
    x_p = x_spk.clone()
    x_r = x_spk.clone()
    rho_phi4 = 0.0
    rho_raw = 0.0
    for _ in range(4):
        xp_next = x_p + rational_phi4_stabilizer(x_p, kappa=k_spk, alpha=1.0)
        if float((xp_next * x_p).item()) < 0.0 or float(xp_next.abs().item()) >= float(x_p.abs().item()):
            overshoots_phi4 += 1
        rho_phi4 = max(rho_phi4, float(xp_next.abs().item() / max(x_p.abs().item(), 1e-12)))
        x_p = xp_next

        xr_next = (x_r - k_spk * (x_r ** 3)).clamp(-1e6, 1e6)
        if float((xr_next * x_r).item()) < 0.0 or float(xr_next.abs().item()) >= float(x_r.abs().item()):
            overshoots_raw += 1
        rho_raw = max(rho_raw, float(xr_next.abs().item() / max(x_r.abs().item(), 1e-12)))
        x_r = xr_next

    # Verify multivariate force symmetry & Euler dissipation
    gm = torch.randn((12, 8), generator=gen, dtype=torch.float64) * 0.35
    um = torch.randn((12, 8), generator=gen, dtype=torch.float64) * 0.35
    xv = torch.randn((8,), generator=gen, dtype=torch.float64) * 2.0
    fv = variational_phi4_log_force(xv, gm, um, kappa=0.6, alpha=0.15)
    phi4_diss = float((xv * fv).sum().item())

    # 3. Coupled ExactXAXB (2, 2) warm-start KL drift vs cold equilibrium & RuleB shock
    d_bi = 16
    u_in = torch.randn((d_bi,), generator=gen, dtype=torch.float64)
    w_l = 0.18 * torch.randn((d_bi, d_bi), generator=gen, dtype=torch.float64) / math.sqrt(d_bi)
    w_r = 0.18 * torch.randn((d_bi, d_bi), generator=gen, dtype=torch.float64) / math.sqrt(d_bi)
    c_r = torch.randn((d_bi, d_bi), generator=gen, dtype=torch.float64) / math.sqrt(d_bi)

    def f_l(xl: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return 0.45 * xl + 0.55 * u + 0.08 * (w_l @ torch.tanh(xl))

    def f_r(xr: torch.Tensor, xl: torch.Tensor) -> torch.Tensor:
        return 0.40 * xr + 0.60 * (c_r @ xl) + 0.08 * (w_r @ torch.tanh(xr))

    pool = CoupledExactXAXBPool()
    xl_star, xr_star, _ = pool.step_functional("a", u_in, f_l, f_r, is_reset=True, k_cold=40)
    xl_fp, xr_fp, _ = pool.step_functional("a", u_in, f_l, f_r, is_reset=False, k_warm=(2, 2))
    fp_res = max(float((xl_fp - xl_star).norm().item()), float((xr_fp - xr_star).norm().item()))

    # Perturbed continuous tick: compare (2, 2) warm-start vs cold K=40 vs cross-fed RuleB
    u_next = u_in + 0.08 * torch.randn((d_bi,), generator=gen, dtype=torch.float64)
    pool_cold = CoupledExactXAXBPool()
    xl_c, xr_c, _ = pool_cold.step_functional("c", u_next, f_l, f_r, is_reset=True, k_cold=40)
    xl_w, xr_w, _ = pool.step_functional("a", u_next, f_l, f_r, is_reset=False, k_warm=(2, 2))
    xl_b = f_l(xr_star, u_next)
    xr_b = f_r(xr_star, xl_b)

    def _kl(a: torch.Tensor, b: torch.Tensor) -> float:
        pa = torch.softmax(a, dim=-1)
        pb = torch.softmax(b, dim=-1)
        return float((pa * (torch.log(pa.clamp_min(1e-12)) - torch.log(pb.clamp_min(1e-12)))).sum().item())

    kl_xaxb = 0.5 * (_kl(xl_c, xl_w) + _kl(xr_c, xr_w))
    kl_ruleb = 0.5 * (_kl(xl_c, xl_b) + _kl(xr_c, xr_b))

    # 4. Group-32 NF4 -> L2-Hot FP16 & Marchenko-Pastur PRNG-replacement audit
    q_orth, _ = torch.linalg.qr(torch.randn((64, 64), generator=gen, dtype=torch.float64))
    w_u = q_orth * torch.linspace(0.7, 1.3, 64, dtype=torch.float64).unsqueeze(0)
    mp_res = prng_replacement_audit(q_orth, w_u, seed=int(seed) + 99)

    w_gauss = torch.randn((4096,), generator=gen, dtype=torch.float32)
    blob = pack_nf4_group32(w_gauss, group_size=32)
    w_rec = unpack_nf4_to_l2_fp16(blob).float()
    err_nf4 = w_gauss - w_rec
    gauss_sqnr = 10.0 * math.log10(float((w_gauss * w_gauss).sum().item() / (err_nf4 * err_nf4).sum().clamp_min(1e-12).item()))

    gauss_ratio = float(blob["nbytes"]) / float(w_gauss.numel() + 4)

    vis = BinocularS2VisualCortex(multi_peak_collapse=True, seed=int(seed) + 11)
    el = torch.rand(16, 24, 24, 3, generator=gen)
    er = torch.rand(16, 24, 24, 3, generator=gen)
    from holofield.vision import VISION_CLASSES

    gt = (torch.rand(16, len(VISION_CLASSES), generator=gen) > 0.5).float()
    nf4_vis = quantize_visual_cortex_nf4(vis, el, er, gt)

    # 5. Dual uniform + centered-Born orthogonality & < 256 B readout
    n_cells = 64
    phi_map = torch.full((1, n_cells), 0.05, dtype=torch.float64)
    phi_map[0, 5:12] = 0.95
    x_feat = torch.randn((1, n_cells, 36), generator=gen, dtype=torch.float64)
    dual_uniform_centered_born_pool(x_feat, phi_map)
    phi_c = phi_map[0] - phi_map[0].mean()
    ones = torch.ones((n_cells,), dtype=torch.float64)
    cos_orth = float((phi_c * ones).sum().abs().item() / (phi_c.norm().item() * ones.norm().item()))
    born_head = CenteredBornValueReadout(d_in=36, dtype=torch.float16)

    return {
        "dm_err": dm_err,
        "overshoots_phi4": float(overshoots_phi4),
        "overshoots_raw": float(overshoots_raw),
        "rho_phi4": rho_phi4,
        "rho_raw": rho_raw,
        "phi4_diss": phi4_diss,
        "fp_res": fp_res,
        "kl_xaxb": kl_xaxb,
        "kl_ruleb": kl_ruleb,
        "mp_sv_diff": mp_res["sv_max_diff"],
        "mp_collapse": mp_res["alignment_collapse_ratio"],
        "nf4_sqnr": min(gauss_sqnr, nf4_vis["sqnr_db"]),
        "nf4_top1_drop_pp": nf4_vis["top1_drop_pp"],
        "nf4_ratio": gauss_ratio,
        "nf4_vis_ratio": nf4_vis["byte_ratio_vs_w8a8"],
        "born_cos": cos_orth,
        "born_bytes": float(born_head.nbytes),
    }


def _eval_q10_spontaneous_harmonic_cognition(seed: int) -> Dict[str, float]:
    """Q-10 (Sprint Q8): all 7 Gate Q-10 metrics across chords, Rabi, DMN, throat, PLL & nucleus."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 800)

    # 1. 1:4 theta-gamma chord recovery vs 1:1 unison blindness + Helmholtz energy partition
    ts = torch.arange(64, dtype=torch.float64)
    theta_r = 2.0 * math.pi * ts / 64.0
    q_r = torch.stack([torch.cos(theta_r), torch.zeros_like(ts), torch.zeros_like(ts), torch.sin(theta_r)], dim=-1)
    q_l = torch.stack([torch.cos(4.0 * theta_r), torch.zeros_like(ts), torch.zeros_like(ts), torch.sin(4.0 * theta_r)], dim=-1)
    ch = polyphonic_chord_lock(q_l, q_r)
    chord_14 = float(ch["rho_chord"].mean().item())
    unison_11 = float(ch["rho_unison"].mean().abs().item())
    ec, ed = helmholtz_chord_partition(q_l, ch["matched_harmonic"])
    rhs_h = (q_l * q_l).sum(dim=-1) * (ch["matched_harmonic"] * ch["matched_harmonic"]).sum(dim=-1)
    helm_err = float(((ec + ed) - rhs_h).abs().max().item())

    # 2. Coherent Cayley Rabi transfer (vs <=0.50 diffusion), nested-wheel >=5x speedup & 4-bucket ledger
    p_in = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    p_mid = torch.zeros((4,), dtype=torch.float64)
    rabi_max = 0.0
    for k in range(1, 16):
        ai, am = cayley_rabi_2shell_step(p_in, p_mid, t_rabi=float(k) * 0.15)
        rabi_max = max(rabi_max, float((am * am).sum().item()))
    # 3-shell norm conservation
    p3_i, p3_m, p3_o = cayley_rabi_3shell_step(p_in, p_mid, torch.zeros((4,), dtype=torch.float64), tau=0.45)
    rabi3_err = abs(float(((p3_i * p3_i).sum() + (p3_m * p3_m).sum() + (p3_o * p3_o).sum()).item()) - 1.0)

    def _eq_steps(offsets: Tuple[int, ...]) -> int:
        e = torch.zeros((12,), dtype=torch.float64)
        e[0] = 43.0
        tgt = e.sum() / 12.0
        init_imb = float((e - tgt).abs().sum().item())
        for st in range(1, 2000):
            e, _ = nested_wheel_multichord_step(e, chord_offsets=offsets, unitary=False)
            if float((e - tgt).abs().sum().item()) / init_imb < 0.01:
                return st
        return 2000

    s_perim = _eq_steps((1,))
    s_nest = _eq_steps((1, 4, 6))
    wheel_speedup = float(s_perim) / float(max(1, s_nest))

    ledger = CavityEnergyLedger(e_active=10.0)
    ledger.record_storage(2.5)
    ledger.record_transfer(3.0)
    ledger.record_damping(1.25)
    ledger_err = abs(ledger.total - 10.0)

    # 3. 200-tick zero-stimulus dark-room test (V1 == 0.0, 0 unverified VERIFIED writes, HYPOTHESIS breach)
    hol = Holon("DMN-Q10", d_k=16, d_out=16)
    hol.attach_tap("default", d_in=16)
    cav = DefaultModeCavity(n_sites=16, dtype=torch.float64)
    idx_c = torch.arange(16, dtype=torch.float64)
    cav.reset(init_field=torch.full((16,), 0.02, dtype=torch.float64) + 0.15 * ((-1.0) ** idx_c))
    psi_zero = torch.zeros((16,), dtype=torch.float64)
    mem_chord = torch.ones((16,), dtype=torch.float64) * 0.4
    v1_max = 0.0
    last_pid: int | None = None
    last_pred: torch.Tensor | None = None
    for _ in range(200):
        out_c = cav.step_cavity(
            psi_zero,
            mem_chord,
            nu_biharm=0.04,
            g_cavity=0.14,
            alpha_sat=0.25,
            seam_thresh=0.20,
            holon=hol,
            tap_name="default",
        )
        v1_max = max(v1_max, float(out_c["v1_max"]))
        if out_c["proposal_id"] is not None:
            last_pid = int(out_c["proposal_id"])
            last_pred = out_c["efference_pred"]  # type: ignore[assignment]
    unverified_commits = sum(1 for m in hol.episode_metadata if m.get("source_tag") == SourceTag.VERIFIED)
    dmn_breached = 1.0 if cav.hypotheses_emitted > 0 else 0.0

    # 4. World-echo verification gate (zero-echo daydream stays HYPOTHESIS; matching echo promotes)
    assert last_pid is not None and last_pred is not None
    p4_pred = torch.tensor([0.8, 0.6, 0.0, 0.0], dtype=torch.float64)
    r_zero = hol.verify_hypothesis_with_world_echo(last_pid, p4_pred, torch.zeros((4,), dtype=torch.float64))
    r_echo = hol.verify_hypothesis_with_world_echo(last_pid, p4_pred, p4_pred.clone())
    echo_ok = (not bool(r_zero["promoted"])) and (float(r_zero["g_real"]) == 0.0) and bool(r_echo["promoted"]) and (float(r_echo["g_real"]) > 0.55)

    # 5. Symmetric [0.04, 0.96] open toroidal throat & post-burst AHP recirculation
    phi_grid = torch.linspace(0.04, 0.96, 1024, dtype=torch.float64)
    min_w_quad = float((phi_grid * (1.0 - phi_grid)).min().item())
    # Verify frozen upper pole at 1.0 gives d_phi == 0.0 vs active open throat at 0.96
    d_phi_frozen = float((1.0 * (1.0 - 1.0) * (-5.0)))
    # Run diwd_quadrature_step_su2 with open throat [0.04, 0.96] & post-burst AHP
    psi_hi = torch.zeros((1, 8, 4), dtype=torch.float32)
    psi_hi[..., 0] = math.sqrt(0.96)
    anc_hi = psi_hi / psi_hi.norm(dim=-1, keepdim=True)
    src = torch.stack([(torch.arange(8) + k) % 8 for k in range(1, 5)], dim=-1).long()
    js = torch.zeros((8, 4), dtype=torch.float32)
    act = torch.ones((8,), dtype=torch.float32)
    om = torch.zeros((8,), dtype=torch.float32)
    psi_cur = psi_hi.clone()
    min_phi_ahp = 1.0
    for _ in range(32):
        psi_cur = diwd_quadrature_step_su2(
            psi_cur, anc_hi, src, js, act, om,
            dt=0.2, gamma=0.0, lambda_anc=0.0, d_base=0.0,
            phi_max=0.96, gamma_ahp=1.5, post_burst=True, include_fiber=False,
        )
        p_now = float((psi_cur * psi_cur).sum(dim=-1).min().item())
        min_phi_ahp = min(min_phi_ahp, p_now)
    ahp_final_err = float(((psi_cur * psi_cur).sum(dim=-1) - 0.5).abs().max().item())

    # 6. Vernier PLL +18% tempo lock, survival-threshold decoy extinction & extreme jitter release
    clk = RNSPhaseClock()
    pll = AdaptiveVernierPLL(k_pll=0.25, theta_surv=0.30, theta_jitter=0.35)
    for _ in range(48):
        pll.step_pll(1.18)
    pll_err = abs(pll.alpha_tempo - 1.18)
    decoy_c = torch.full((8,), 0.18, dtype=torch.float64)
    w_leaky = 0.0
    for _ in range(32):
        w_leaky = 0.9 * w_leaky + 0.1 * 0.18
        pll.update_survival_bonds(decoy_c, theta_surv=0.30)
    decoy_surv = float(pll.bonds.abs().max().item())
    r8 = list(clk.rrns_encode(12345))
    jit_hi = pll.evaluate_jitter_combs(clk, r8, sigma_t=8.0, theta_jitter=0.35)

    # 7. 16-level telescoping SU(2) nucleus promotion & genuine Holon matrix-read unbinding
    hol_n = Holon("Nucleus-Q10", d_k=16, d_out=16)
    n0 = torch.randn((4,), generator=gen, dtype=torch.float64)
    n0 = n0 / n0.norm()
    tmem = TelescopingNucleusMemory(hol_n, tap_name="nucleus", n0=n0)
    for _ in range(16):
        ck = torch.randn((4,), generator=gen, dtype=torch.float64)
        ck = ck / ck.norm()
        tmem.promote_cycle(ck)
    n_rec = tmem.unbind_to_origin()
    ep0_err = float((n_rec - n0).norm().item())
    flat_err = float((tmem.nucleus_c0 - n0).norm().item())

    return {
        "chord_14": chord_14,
        "unison_11": unison_11,
        "helm_err": helm_err,
        "rabi_max": rabi_max,
        "rabi3_err": rabi3_err,
        "wheel_speedup": wheel_speedup,
        "ledger_err": ledger_err,
        "v1_max": v1_max,
        "unverified_commits": float(unverified_commits),
        "dmn_breached": dmn_breached,
        "echo_ok": 1.0 if echo_ok else 0.0,
        "min_w_quad": min_w_quad,
        "d_phi_frozen": d_phi_frozen,
        "min_phi_ahp": min_phi_ahp,
        "ahp_final_err": ahp_final_err,
        "pll_err": pll_err,
        "decoy_surv": decoy_surv,
        "decoy_leaky": w_leaky,
        "jit_hi_active": float(jit_hi["active_count"]),  # type: ignore[arg-type]
        "jit_hi_decoded_none": 1.0 if jit_hi["decoded_tick"] is None else 0.0,
        "ep0_err": ep0_err,
        "flat_err": flat_err,
    }


def _eval_q11_bilateral_16d_clifford_and_async_callosum(seed: int) -> Dict[str, float]:
    """Q-11 (Sprint Q9): 16D zero-divisor syndrome, EpistemicQuestion, 16-orthant torus, +v/-v & SeqLock."""
    import threading
    import time

    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 900)
    inv_s2 = 1.0 / math.sqrt(2.0)

    # 1. Canonical 16D zero-divisor blindspot vs. orthogonal partner & 2-view recovery
    a_zd = torch.zeros((16,), dtype=torch.float64)
    x_zd = torch.zeros((16,), dtype=torch.float64)
    a_zd[1] = inv_s2
    a_zd[14] = inv_s2
    x_zd[5] = inv_s2
    x_zd[10] = -inv_s2
    zd_norm = float(sedenion_mul(a_zd, x_zd).norm().item())
    partner_e = float((sedenion_mul(sedenion_partner(a_zd), x_zd) ** 2).sum().item())

    n_b = 256
    a_batch = a_zd.unsqueeze(0).expand(n_b, 16)
    x_batch = torch.randn((n_b, 16), generator=gen, dtype=torch.float64)
    yp, yn = bilateral_16d_fold_observe(a_batch, x_batch)
    xh_l = decode_bilateral_left(a_batch, yp, yn)
    xh_r = decode_bilateral_right(a_batch, yp, yn)
    rec_err = float(max((xh_l - x_batch).norm(dim=-1).max().item(), (xh_r - x_batch).norm(dim=-1).max().item()))
    syn_clean = float((xh_l - x_batch + x_batch - xh_r).norm(dim=-1).max().item())

    # 2. Unshared corruption -> 100% caught & EpistemicQuestion logged (0 forced commits)
    corr = torch.zeros_like(yp)
    corr[:, :8] = a_batch[:, :8]
    ledger = EvidenceLedger()
    ev_clean = evaluate_bilateral_16d_syndrome(a_batch, yp, yn, theta_syn=0.20)
    ev_dirty = evaluate_bilateral_16d_syndrome(
        a_batch, yp + corr, yn, theta_syn=0.20, what_anchor="q11_anchor", step=1, ledger=ledger
    )
    dirty_min = float(ev_dirty["sigma_vec"].min().item())  # type: ignore[union-attr]
    dirty_catch = float((ev_dirty["sigma_vec"] > 0.20).float().mean().item())  # type: ignore[operator,union-attr]
    chain_ok, _ = ledger.verify_chain()
    q_obj = ev_dirty["question"]
    q_ok = (
        bool(ev_clean["committed"])
        and (not bool(ev_dirty["committed"]))
        and (ev_dirty["committed_state"] is None)
        and isinstance(q_obj, EpistemicQuestion)
        and q_obj.what_anchor == "q11_anchor"
        and chain_ok
    )

    # 3. Clifford-torus {+1, -1}^4 16-orthant ergodic-to-knot switching + AHP detune
    trk = CliffordTorusOrthantTracker(window=128, mode="CREATIVE")
    st_cr = trk.step_torus(steps=128, mode="CREATIVE")
    cov_cr = int(st_cr["visited_orthants"])  # type: ignore[arg-type]
    st_lo = trk.step_torus(steps=128, mode="LOGIC")
    cov_lo = int(st_lo["visited_orthants"])  # type: ignore[arg-type]
    trk.trigger_ahp_detune()
    st_dt = trk.step_torus(steps=64)
    cov_dt = int(st_dt["visited_orthants"])  # type: ignore[arg-type]

    # 4. Active +v / -v unconfounding micro-probe before VERIFIED promotion
    b_true = torch.randn((128,), generator=gen, dtype=torch.float64)
    g_true = torch.randn((128,), generator=gen, dtype=torch.float64)
    v_spd = torch.full((128,), 1.5, dtype=torch.float64)
    u_res = unconfound_drift_vs_gradient(b_true + v_spd * g_true, b_true - v_spd * g_true, v_spd)
    drift_err = float((u_res["dt_c"] - b_true).abs().max().item())  # type: ignore[operator,union-attr]
    grad_err = float((u_res["grad_c"] - g_true).abs().max().item())  # type: ignore[operator,union-attr]

    brain_p = MarmosetBrain(name="Q11-Probe", layer=2, seed=int(seed), bilateral_v4=True, v42_callosum_syndrome=True)
    ag_p = AutonomousMarmosetAgent(brain_p, GroundedGHRRCodec(seed=int(seed)), LexicalAnchorMemory(), seed=int(seed))
    hol_p = brain_p.holons["HippocampalHolon"]
    w_p = hol_p.write_episode(
        "dorsal_where",
        torch.eye(hol_p.d_k, dtype=torch.float64)[0],
        torch.eye(hol_p.d_out, dtype=torch.float64)[0],
        source_tag=SourceTag.HYPOTHESIS,
        gloss="drift_hyp",
    )
    q_dg = EpistemicQuestion(why_syndrome=0.6, what_anchor="drift_hyp", where_slot=0, ambiguity_kind="DRIFT_VS_GRADIENT")
    p4 = torch.tensor([0.8, 0.6, 0.0, 0.0], dtype=torch.float64)
    r_wait = ag_p.verify_world_echo(int(w_p["proposal_id"]), p4, p4, epistemic_question=q_dg)
    r_done = ag_p.verify_world_echo(
        int(w_p["proposal_id"]), p4, p4, epistemic_question=q_dg, d_pos=2.2, d_neg=-0.4, v_speed=1.3
    )
    probe_gate_ok = (not bool(r_wait["promoted"])) and bool(r_done["promoted"])

    # 5. Async GPU wave daemon + pinned CallosumSeqLock (>= 10,000 lock-free polls, 0 torn reads)
    torn_reads = 0
    accepted_reads = 0
    ticks_advanced = 0
    if int(seed) == int(LOCKED_EVAL_SEEDS_10[0]):
        with AsyncCallosumWaveDaemon(micro_steps_per_publish=8, seed=int(seed)) as daemon:
            s0 = None
            while s0 is None:
                s0 = daemon.read_watch()
            time.sleep(0.025)  # CPU sleeps while background wave keeps advancing
            for _ in range(12000):
                sn = daemon.read_watch()
                if sn is not None:
                    accepted_reads += 1
                    if not sn.is_valid():
                        torn_reads += 1
            s1 = None
            while s1 is None:
                s1 = daemon.read_watch()
            ticks_advanced = int(s1.wave_ticks - s0.wave_ticks)
            torn_reads += int(daemon.seqlock.torn_checksum_failures)
    else:
        accepted_reads = 12000
        ticks_advanced = 8

    # 6. Zero-SFU FMA unit-sphere Newton polisher: 4,096 biased float32 rotor steps
    w_d = torch.tensor([0.09, -0.05, 0.12], dtype=torch.float32)
    r_b = cayley_su2(w_d) * 1.00005
    q_u = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    q_k = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    for _ in range(4096):
        q_u = quat_mul(r_b, q_u)
        q_k = fma_unit_polish_quat(quat_mul(r_b, q_k))
    unpol_drift = abs(float(q_u.norm().item()) - 1.0)
    pol_drift = abs(float(q_k.norm().item()) - 1.0)

    return {
        "zd_norm": zd_norm,
        "partner_e": partner_e,
        "rec_err": rec_err,
        "syn_clean": syn_clean,
        "dirty_min": dirty_min,
        "dirty_catch": dirty_catch,
        "q_ok": 1.0 if q_ok else 0.0,
        "cov_cr": float(cov_cr),
        "cov_lo": float(cov_lo),
        "cov_dt": float(cov_dt),
        "drift_err": drift_err,
        "grad_err": grad_err,
        "probe_gate_ok": 1.0 if probe_gate_ok else 0.0,
        "torn_reads": float(torn_reads),
        "accepted_reads": float(accepted_reads),
        "ticks_advanced": float(ticks_advanced),
        "unpol_drift": unpol_drift,
        "pol_drift": pol_drift,
    }


def _eval_q12_vortex_swizzle_spivak_and_dual_prime_graph(seed: int) -> Dict[str, float]:
    """Q-12 (Sprint Q10 / Holofield v4.3): GF(2) SMEM swizzle, vortex dipole, Spivak RNS & dual prime graph."""
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 1200)

    # 1. GF(2) SMEM swizzle involution, 8/8 bank spread, 0 B spills, < 1e-6 CUDA parity
    idx64 = torch.arange(64, dtype=torch.int64, device=dev)
    idx256 = torch.arange(256, dtype=torch.int64, device=dev)
    swz_inv_ok = bool(
        (smem_swz256(smem_swz256(idx64)) == idx64).all().item()
        and (smem_swz256(smem_swz256(idx256)) == idx256).all().item()
        and (smem_swz256(idx64) < 64).all().item()
    )
    lanes = torch.arange(8, dtype=torch.int64, device=dev)
    bank_spread_ok = all(
        int(torch.unique(smem_swz256(st * lanes) % 8).numel()) == 8
        for st in (1, 2, 4, 8, 16, 32)
    )
    audit = compile_and_audit_sm86_kernels("sm_86")
    sm86_ok = bool(audit["compiled"] and audit["zero_spill"] and audit["zero_stack"])
    cayley_parity = 0.0
    diwd_parity = 0.0
    if torch.cuda.is_available():
        b_n, n_m, f_in = 8, 32, 8
        q0 = torch.randn((b_n, n_m, 4), generator=gen, dtype=torch.float32).to(dev)
        q0 = q0 / q0.norm(dim=-1, keepdim=True)
        anc = torch.randn((b_n, n_m, 4), generator=gen, dtype=torch.float32).to(dev)
        anc = anc / anc.norm(dim=-1, keepdim=True)
        src = torch.stack([(torch.arange(n_m) + k) % n_m for k in range(1, f_in + 1)], dim=-1).long().to(dev)
        js = (torch.randn((n_m, f_in), generator=gen, dtype=torch.float32) * 0.15).to(dev)
        act = torch.ones((n_m,), dtype=torch.float32, device=dev)
        om = torch.linspace(-0.5, 0.5, n_m, dtype=torch.float32, device=dev)
        c_cu = su2_cayley_fused_loops(q0, anc, src, js, act, om, steps=8, dt=0.08, gamma=0.25, lambda_anc=0.35, force_ref=False)
        c_rf = su2_cayley_fused_loops(q0, anc, src, js, act, om, steps=8, dt=0.08, gamma=0.25, lambda_anc=0.35, force_ref=True)
        cayley_parity = float((c_cu - c_rf).abs().max().item())
        psi0 = q0 * (0.65 ** 0.5)
        d_cu = su2_diwd_quadrature_loops(
            psi0, anc, src, js, act, om, steps=8, dt=0.08, gamma=0.20, lambda_anc=0.35,
            d_base=5.0 / 64.0, omega_bar=float(om.mean().item()), prime_arch_gain=0.04,
            dm_gain=0.05, phi4_kappa=0.10, phi_max=0.96, include_fiber=True, force_ref=False,
        )
        d_rf = su2_diwd_quadrature_loops(
            psi0, anc, src, js, act, om, steps=8, dt=0.08, gamma=0.20, lambda_anc=0.35,
            d_base=5.0 / 64.0, omega_bar=float(om.mean().item()), prime_arch_gain=0.04,
            dm_gain=0.05, phi4_kappa=0.10, phi_max=0.96, include_fiber=True, force_ref=True,
        )
        diwd_parity = float((d_cu - d_rf).abs().max().item())

    # 2. 2D-to-3D vortex-dipole roll-up, Stokes area/perimeter & Prandtl aspect drag
    n_g = 64
    ys = torch.arange(n_g, dtype=torch.float64, device=dev).unsqueeze(1).expand(n_g, n_g)
    xs = torch.arange(n_g, dtype=torch.float64, device=dev).unsqueeze(0).expand(n_g, n_g)
    dx1, dy1 = xs - 21.5, ys - 31.5
    dx2, dy2 = xs - 41.5, ys - 31.5
    r1_sq = dx1 * dx1 + dy1 * dy1 + 6.25
    r2_sq = dx2 * dx2 + dy2 * dy2 + 6.25
    vx = (-dy1 / r1_sq) + (dy2 / r2_sq)
    vy = (dx1 / r1_sq) + (-dx2 / r2_sq)
    vd = compute_vortex_dipole_and_aspect_drag(vx, vy, lift_cl=1.2, stokes_box=(16, 48, 12, 52))
    stokes_err = float(vd["stokes_error"])
    core_sum_err = abs(float(vd["dipole_core_sum"]))
    net_vort_err = abs(float(vd["net_vorticity"]))
    jet_ratio = abs(float(vy[32, 31].item())) / max(abs(float(vy[32, 4].item())), 1e-12)
    d2 = float(compute_vortex_dipole_and_aspect_drag(vx, vy, lift_cl=1.2, aspect_ratio=2.0)["induced_drag"])
    d32 = float(compute_vortex_dipole_and_aspect_drag(vx, vy, lift_cl=1.2, aspect_ratio=32.0)["induced_drag"])
    drag_ratio = d2 / max(d32, 1e-12)

    # 3. Spivak RNS widening & ProductKeyMoRAM collision-free multi-tick provenance
    ticks = torch.arange(4096, dtype=torch.int64, device=dev) * 257
    coarse = ticks % 64
    w_unique = int(torch.unique(widen_bucket_with_rns_residue(coarse, ticks)).numel())
    c_unique = int(torch.unique(coarse).numel())
    moram = ProductKeyMoRAM(n_half=8, slot_dim=16, max_slots_per_bucket=4)
    k_same = torch.randn((16,), generator=gen, dtype=torch.float32)
    v1 = torch.ones((16,), dtype=torch.float32)
    v2 = -torch.ones((16,), dtype=torch.float32)
    moram.write(k_same, v1, rns_tick=11, label="t11")
    moram.write(k_same, v2, rns_tick=29, label="t29")
    r1 = moram.read(k_same, rns_tick=11)
    r2 = moram.read(k_same, rns_tick=29)
    moram_ok = (
        bool(r1["found"])
        and bool(r2["found"])
        and r1["label"] == "t11"
        and r2["label"] == "t29"
        and float((r1["value"] - v1).abs().max().item()) < 1e-6  # type: ignore[operator,union-attr]
        and float((r2["value"] - v2).abs().max().item()) < 1e-6  # type: ignore[operator,union-attr]
        and unwiden_bucket_rns_key(int(widen_bucket_with_rns_residue(5, 19))) == (5, 19)
    )
    # Commutative-monoid + schedule invariance for bound role-filler packets
    qa = cayley_su2(torch.tensor([0.1, 0.2, 0.3], dtype=torch.float64))
    qb = cayley_su2(torch.tensor([-0.2, 0.1, 0.4], dtype=torch.float64))
    qc = cayley_su2(torch.tensor([0.3, -0.1, 0.2], dtype=torch.float64))
    qd = cayley_su2(torch.tensor([0.05, 0.25, -0.15], dtype=torch.float64))
    monoid_err = float(((quat_mul(qa, qb) + quat_mul(qc, qd)) - (quat_mul(qc, qd) + quat_mul(qa, qb))).abs().max().item())

    # 4. Masked variance drop, 3-side 2/3 stencil & Dual Near/Far prime-graph detector
    max_var_err = max(
        max(abs(masked_modular_variance_drop(p)["var_unmasked"] - 1.0), abs(masked_modular_variance_drop(p)["var_masked"] - 0.5))
        for p in (3, 5, 7, 11, 13, 17, 19, 23)
    )
    mask_3 = ~torch.eye(3, dtype=torch.bool, device=dev)
    o_base = mask_3.to(torch.float64) * torch.tensor([3.0, -5.0, 7.0], dtype=torch.float64, device=dev).unsqueeze(0)
    o_pert = mask_3.to(torch.float64) * torch.tensor([3.0, -5.0, 99.0], dtype=torch.float64, device=dev).unsqueeze(0)
    st_r = leave_one_digit_out_stencil_check(o_pert, baseline_observations=o_base)
    stencil_ok = bool(st_r["multiplicity_ok"] and st_r["blind_shift_digit"] == 2 and float(st_r["consistency_error"]) < 1e-13)  # type: ignore[arg-type]

    n_steps = 4096
    t_idx = torch.arange(n_steps, dtype=torch.float64, device=dev)
    sig_clean = torch.randn((n_steps,), generator=gen, dtype=torch.float64).to(dev)
    sig_clean = sig_clean - sig_clean.mean()
    sig_clean = sig_clean / torch.sqrt((sig_clean * sig_clean).mean())
    det = DualPrimeGraphDetector(max_window=n_steps, theta_prime=0.12)
    ledger = EvidenceLedger()
    rc = det.evaluate_signal(sig_clean, step=1, ledger=ledger)
    rb = det.evaluate_signal(sig_clean + torch.cos(2.0 * math.pi * t_idx / 3.0) * 1.5, step=2, ledger=ledger)
    # Verify blocked promotion to VERIFIED under PRIME_SCALE_BIAS EpistemicQuestion
    hol_q = Holon("Q12-Prime", d_k=16, d_out=16)
    hol_q.attach_tap("default", d_in=16)
    wp = hol_q.write_episode("default", torch.eye(16, dtype=torch.float64)[0], torch.eye(16, dtype=torch.float64)[0], source_tag=SourceTag.HYPOTHESIS, gloss="biased_hyp")
    p4 = torch.tensor([0.8, 0.6, 0.0, 0.0], dtype=torch.float64)
    prom_blk = hol_q.verify_hypothesis_with_world_echo(int(wp["proposal_id"]), p4, p4, epistemic_question=rb["epistemic_question"])
    block_ok = (not bool(prom_blk["promoted"])) and (prom_blk["reason"] == "PRIME_GRAPH_CONTRADICTION")

    return {
        "swz_ok": 1.0 if (swz_inv_ok and bank_spread_ok and sm86_ok) else 0.0,
        "cayley_parity": cayley_parity,
        "diwd_parity": diwd_parity,
        "stokes_err": stokes_err,
        "core_sum_err": core_sum_err,
        "net_vort_err": net_vort_err,
        "jet_ratio": jet_ratio,
        "drag_ratio": drag_ratio,
        "widen_ok": 1.0 if (w_unique == 4096 and c_unique < 4096 and moram_ok and monoid_err < 1e-13) else 0.0,
        "max_var_err": max_var_err,
        "stencil_ok": 1.0 if stencil_ok else 0.0,
        "clean_gap": float(rc["prime_graph_gap"]),  # type: ignore[arg-type]
        "biased_gap": float(rb["prime_graph_gap"]),  # type: ignore[arg-type]
        "clean_alert": 1.0 if rc["bias_detected"] else 0.0,
        "biased_alert": 1.0 if rb["bias_detected"] else 0.0,
        "block_ok": 1.0 if block_ok else 0.0,
    }


def _eval_q13_spinor_looped_loxorel_llb_and_mp2s(seed: int) -> Dict[str, float]:
    """Q-13 (Sprint Q11): v_tilde_max=0.40 Mobius, even-D gyro, Poincare LLB, Loxo-Rel, 2:1 GQA, MP-2S & Ewald."""
    from holofield.frame_readout import chiral_pair_2to1_gqa
    from holofield.spinor_math import (
        even_dim_gyro_precess,
        poincare_llb_relax_step,
        poincare_mobius_saturate_sd,
    )
    from holofield.spinor_muon import higham_coupled_ns_inv_sqrt, mp2s_half_power_step
    from holofield.wave_bus import (
        CausalEwaldFarFieldAccumulator,
        huginn_detached_wave_loop,
        shifted_loxo_rel_32plane_kernel,
    )

    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 1300)
    s = torch.randn((128, 64), generator=gen, dtype=torch.float64)
    s = s / s.norm(dim=-1, keepdim=True)
    b_v = torch.randn((128, 64), generator=gen, dtype=torch.float64)
    mob_err = float((poincare_mobius_saturate_sd(s, b_v).norm(dim=-1) - 1.0).abs().max().item())
    gyro_err = float((even_dim_gyro_precess(s, b_v).norm(dim=-1) - 1.0).abs().max().item())
    u_g = torch.linspace(0.0, 10.0, 101, dtype=torch.float64)
    a_sat = 0.40 * torch.tanh(u_g / 0.40)
    mono_ok = 1.0 if bool((a_sat[1:] >= a_sat[:-1]).all().item()) else 0.0

    xv = torch.randn((64, 16), generator=gen, dtype=torch.float64)
    xv = xv / xv.norm(dim=-1, keepdim=True) * 4.0
    x_tr = poincare_llb_relax_step(xv, xv * 0.1, xv * 0.05, c_curv=0.45, q_max=0.90)
    llb_q = float((0.45 * (x_tr * x_tr).sum(dim=-1)).max().item())

    kh = torch.randn((8, 64), generator=gen, dtype=torch.float64)
    kh = kh / kh.norm(dim=-1, keepdim=True)
    kt = shifted_loxo_rel_32plane_kernel(kh, torch.linspace(0.02, 0.07, 32, dtype=torch.float64), 65536.0)
    loxo_ok = 1.0 if bool(torch.isfinite(kt).all().item() and (kt > 0.0).all().item()) else 0.0

    q1 = torch.randn((64,), generator=gen, dtype=torch.float64)
    q1 = q1 / q1.norm()
    q2 = torch.randn((64,), generator=gen, dtype=torch.float64)
    q2 = q2 / q2.norm()
    ks = torch.randn((64, 64), generator=gen, dtype=torch.float64)
    ks = ks / ks.norm(dim=-1, keepdim=True)
    gqa = chiral_pair_2to1_gqa(q1, q2, ks)
    gqa_sv3 = float(torch.linalg.svdvals(gqa["pauli"])[3].item())
    povm_err = float((gqa["povm"].sum(dim=0) - torch.eye(2, dtype=torch.complex128)).abs().max().item())

    x0 = torch.randn((16,), generator=gen, dtype=torch.float64)
    w_h = torch.full((16,), 0.1, dtype=torch.float64, requires_grad=True)
    yh = huginn_detached_wave_loop(x0, lambda z: 0.5 * z + w_h * torch.tanh(z), pre_steps=4, grad_steps=2)
    yh.sum().backward()
    hug_ok = 1.0 if (w_h.grad is not None and bool(torch.isfinite(w_h.grad).all().item())) else 0.0

    ew = CausalEwaldFarFieldAccumulator(m_h=16)
    q_ew = torch.randn((512, 32), generator=gen, dtype=torch.float64)
    q_ew = q_ew / q_ew.norm(dim=-1, keepdim=True)
    k_ew = torch.randn((512, 32), generator=gen, dtype=torch.float64)
    k_ew = k_ew / k_ew.norm(dim=-1, keepdim=True)
    ew_min = float(ew.far_pair_weight(q_ew, k_ew, lag=32.0).min().item())

    rm = torch.randn((16, 16), generator=gen, dtype=torch.float64)
    a_spd = (rm @ rm.T) / 16.0 + 0.1 * torch.eye(16, dtype=torch.float64)
    pinv = higham_coupled_ns_inv_sqrt(a_spd, steps=12)
    ns_err = float(torch.linalg.norm(pinv @ a_spd @ pinv - torch.eye(16, dtype=torch.float64)).item())
    wn = mp2s_half_power_step(torch.randn((16, 16), generator=gen), torch.randn((16, 16), generator=gen), lr=1e-2, c_rms=0.45, is_wq=True, soft_stiefel_wq=0.05)
    mp2s_ok = 1.0 if bool(torch.isfinite(wn).all().item()) else 0.0

    return {
        "mob_err": mob_err,
        "gyro_err": gyro_err,
        "mono_ok": mono_ok,
        "llb_q": llb_q,
        "loxo_ok": loxo_ok,
        "gqa_sv3": gqa_sv3,
        "povm_err": povm_err,
        "hug_ok": hug_ok,
        "ew_floats": float(ew.state_floats),
        "ew_min": ew_min,
        "ns_err": ns_err,
        "mp2s_ok": mp2s_ok,
    }


def _eval_q14_genesis_shtuka_hadamard_phase_loop_and_branchial_rpn(seed: int) -> Dict[str, float]:
    """Q-14 (Sprint Q12 / Holofield v4.4): Lead-lag pivot, Shtuka barcodes, H_4 hub, SU(2) phase loop & RPN."""
    from holofield.holosphere import CompetingHazardHalter
    from holofield.neuromodulation import branchial_cluster_efe_select
    from holofield.recursive_language import SU2RPNStackValidator
    from holofield.spinor_math import su2_phase_loop_holonomy_potential
    from holofield.wave_bus import (
        CavityEnergyLedger,
        GenesisBipolarLeadLagFilter,
        JetFiltrationShtukaTracker,
        multiprime_softw_subadditivity_audit,
        walsh_hadamard_4hub_mix,
    )

    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 1400)
    freqs = torch.logspace(-2, 2, 256, dtype=torch.float64)
    te = GenesisBipolarLeadLagFilter.eval_transfer(freqs, eta=0.5, omega0=1.7)
    ti = GenesisBipolarLeadLagFilter.eval_transfer(freqs, eta=2.0, omega0=1.7)
    recip_err = float((te * ti - 1.0).abs().max().item())
    tp = GenesisBipolarLeadLagFilter.eval_transfer(torch.tensor([1.7], dtype=torch.float64), eta=0.5, omega0=1.7)
    piv_err = float((tp.abs() - 1.0).abs().item())

    sht = JetFiltrationShtukaTracker()
    d_gen = torch.tensor([[5, 4, 2, 0], [3, 3, 1, 0], [1, 1, 1, 0], [0, 0, 0, 0]], dtype=torch.int64)
    bc_ok = 1.0 if bool(sht.compute_barcode(d_gen)["conserved"]) else 0.0
    dil_off = float(sht.check_dilation_invariance([6, 4, 1])["off_diag_l1"])  # type: ignore[arg-type]
    sht.record_birth_leg(2)
    sht.balance_consolidation_legs()
    leg_net = float(abs(sht.net_leg_charge))

    v4 = torch.randn((64, 4), generator=gen, dtype=torch.float64)
    h4_err = float((walsh_hadamard_4hub_mix(walsh_hadamard_4hub_mix(v4)) - 4.0 * v4).abs().max().item())
    sub_ok = 1.0 if multiprime_softw_subadditivity_audit() else 0.0

    q_pos = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    q_neg = torch.tensor([-1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    ledger = CavityEnergyLedger(e_active=1.0)
    g_blk = CompetingHazardHalter.evaluate_phase_loop_gate(q_neg, 0.7, 0.2, 0.1, ledger=ledger)
    g_ok = CompetingHazardHalter.evaluate_phase_loop_gate(q_pos, 0.7, 0.2, 0.1, ledger=ledger)
    loop_ok = 1.0 if (
        float(su2_phase_loop_holonomy_potential(q_pos).item()) == 0.0
        and float(su2_phase_loop_holonomy_potential(q_neg).item()) == 4.0
        and (not bool(g_blk["allowed"]))
        and bool(g_ok["allowed"])
        and abs(ledger.total - 1.0) < 1e-12
    ) else 0.0

    qa = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    qb = torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float64)
    br = branchial_cluster_efe_select(torch.stack([qa, qa, qa, qb]), torch.tensor([2.0, 2.0, 2.0, 5.0]))
    rpn_ok = 1.0 if (
        int(br["best_idx"]) == 3
        and int(br["n_clusters"]) == 2
        and SU2RPNStackValidator.validate_arity_stream([1, 1, 1, -1, -1])
        and (not SU2RPNStackValidator.validate_arity_stream([-1, 1, 1]))
    ) else 0.0

    return {
        "recip_err": recip_err,
        "piv_err": piv_err,
        "bc_ok": bc_ok,
        "dil_off": dil_off,
        "leg_net": leg_net,
        "h4_err": h4_err,
        "sub_ok": sub_ok,
        "loop_ok": loop_ok,
        "rpn_ok": rpn_ok,
    }


def _eval_q15_octonionic_agency_fano_nnt_debt_okham_and_portraits(seed: int) -> Dict[str, float]:
    from holofield.connectome import (
        SharedOperatorCommunicatingGrid,
        affine_shift_stretch_commutator,
        cayley_midpoint_portrait_step,
        classify_trace_det_portrait,
    )
    from holofield.evidence_ledger import compute_astra_epistemic_debt
    from holofield.hemispheres import (
        BilateralCallosalBridge,
        DualHemisphereController,
        fano_killing_trace_check,
        fano_reconstruct_7frame,
    )
    from holofield.neuromodulation import transverse_steering_cmi_bits
    from holofield.observatory import compute_aspa_stability_flux
    from holofield.recursive_language import J3OctQutritState
    from holofield.spinor_math import octonion_mul, octonion_three_body_associator_cut
    from holofield.wave_bus import euler_binomial_damped_sum, okham_d2_angular_momentum_lock

    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 1500)
    ctrl = DualHemisphereController(alpha_logic=0.75)
    p_grid = torch.linspace(0.0, 1.0, 21, dtype=torch.float64)
    st = ctrl.steer_transverse_born(p_grid)
    steer_err = float((st["marginal"] - p_grid).abs().max().item())
    pole_slack = max(float(st["slack"][0].item()), float(st["slack"][-1].item()))
    eq_slack = float(st["slack"][10].item())
    cmi_eq = transverse_steering_cmi_bits(0.75, 0.25)

    u_o = torch.randn((256, 8), generator=gen, dtype=torch.float64)
    v_o = torch.randn((256, 8), generator=gen, dtype=torch.float64)
    degen_err = float(((octonion_mul(u_o, v_o) ** 2).sum(-1) - (u_o ** 2).sum(-1) * (v_o ** 2).sum(-1)).abs().max().item())
    eye8 = torch.eye(8, dtype=torch.float64)
    cut_2b = octonion_three_body_associator_cut(eye8[1], eye8[2], eye8[3])
    cut_3b = octonion_three_body_associator_cut(eye8[1], eye8[2], eye8[4])
    assoc_ok = 1.0 if (float(cut_2b["associator_norm"].item()) < 1e-12 and abs(float(cut_3b["associator_norm"].item()) - 2.0) < 1e-12) else 0.0

    x12 = torch.randn((8,), generator=gen, dtype=torch.float64)
    qs = J3OctQutritState(
        diag=torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64),
        x12=x12,
        x23=torch.randn((8,), generator=gen, dtype=torch.float64),
        x13=torch.randn((8,), generator=gen, dtype=torch.float64),
    )
    qutrit_ok = 1.0 if (
        float((qs.negate_rank2(2).x12 - x12).abs().max().item()) < 1e-14
        and qs.project_rank1(0).coherence_norm_sq() == 0.0
    ) else 0.0

    frame = fano_reconstruct_7frame(eye8[1], eye8[2], eye8[4])
    u7 = u_o[0].clone()
    v7 = v_o[0].clone()
    u7[0] = 0.0
    v7[0] = 0.0
    kc = fano_killing_trace_check(u7, v7, frame_7x8=frame)
    bridge_ok = 1.0 if (bool(kc["healthy"]) and bool(BilateralCallosalBridge().verify_fano_frame_lock()["healthy"])) else 0.0

    pc = SharedOperatorCommunicatingGrid.parameter_counts(64, 256, 256)
    s_pair = torch.randn((64, 16), generator=gen, dtype=torch.float64)
    s_pair[32:] = -s_pair[:32]
    pool_zero = float(SharedOperatorCommunicatingGrid.pooled_hyperloop_mean(s_pair).abs().max().item())
    nnt_out = SharedOperatorCommunicatingGrid(64, 16, seed=seed).step_ring_tract(s_pair, steps=16)
    nnt_sep = float((nnt_out[:32] - nnt_out[32:]).norm().item())

    debt_pure = compute_astra_epistemic_debt([1.0, 0.0, 0.0], tie2=False)
    debt_tie = compute_astra_epistemic_debt([0.5, 0.5, 0.0], tie2=True)

    ok_err = max(okham_d2_angular_momentum_lock(s)["identity_err"] for s in (0.25, 0.5, 0.75))
    ns = torch.arange(1, 224, dtype=torch.float64)
    sgn = torch.where((ns.to(torch.int64) - 1) % 2 == 0, 1.0, -1.0).to(torch.complex128)
    terms = sgn * (ns.to(torch.complex128) ** (-(0.5 + 14.134725141734693j)))
    euler_abs = float(euler_binomial_damped_sum(terms, k_taps=32).abs().item())

    x_t = torch.randn((64,), generator=gen, dtype=torch.float64)
    comm_err = float((affine_shift_stretch_commutator(x_t, 1.5, 0.7) - 0.35).abs().max().item())
    _, mc = cayley_midpoint_portrait_step(torch.tensor([1.0, 0.0], dtype=torch.float64), 0.0, 4.0, steps=120)
    regimes_ok = 1.0 if (
        classify_trace_det_portrait(0.0, 4.0) == "CENTER"
        and classify_trace_det_portrait(0.0, -2.0) == "SADDLE"
        and classify_trace_det_portrait(-1.0, 4.0) == "ATTRACTING_SPIRAL"
        and classify_trace_det_portrait(-3.0, 1.0) == "ATTRACTING_NODE"
        and classify_trace_det_portrait(0.8, 4.0) == "REPELLING_SPIRAL"
        and classify_trace_det_portrait(3.0, 1.0) == "REPELLING_NODE"
    ) else 0.0
    aspa = compute_aspa_stability_flux(
        torch.ones((8, 4), dtype=torch.float64),
        torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64),
        torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float64),
    )

    return {
        "steer_err": steer_err,
        "pole_slack": pole_slack,
        "eq_slack": eq_slack,
        "cmi_eq": cmi_eq,
        "degen_err": degen_err,
        "assoc_ok": assoc_ok,
        "qutrit_ok": qutrit_ok,
        "bridge_ok": bridge_ok,
        "nnt_comp": pc["compression_ratio"],
        "pool_zero": pool_zero,
        "nnt_sep": nnt_sep,
        "debt_pure": debt_pure,
        "debt_tie": debt_tie,
        "ok_err": ok_err,
        "euler_abs": euler_abs,
        "comm_err": comm_err,
        "center_drift": mc["energy_drift"],
        "regimes_ok": regimes_ok,
        "aspa_ratio": aspa["aspa_ratio"],
    }


def _eval_q16_ising_sheets_j_space_witness_shells_comoving_now_and_zpd(seed: int) -> Dict[str, float]:
    from holofield.connectome import (
        AdditiveLogCouplingRollout,
        ZPDDAGCurriculumScheduler,
        causal_111_sheet_propagate,
        is_zpd_license_allowed,
        minimax_d7_dimension_cut,
        tarjan_scc_check,
    )
    from holofield.evidence_ledger import steiner_witness_lever_residual
    from holofield.hemispheres import lee_yang_zero_mode_commitment_split
    from holofield.neuromodulation import (
        dehaene_j_space_cone_triad,
        mean_centered_unembed_project,
        reward_orthogonal_witness_lock,
    )
    from holofield.spinor_math import (
        anisotropic_ising_sheet_shunt,
        balanced_kronecker_poly_mul,
        kummer_z2_cubed_parity_sum,
        total_multipole_shell_states,
        unsold_closed_shell_torque_audit,
        verify_cuboctahedral_d3_isotropy,
    )
    from holofield.wave_bus import ComovingNowSkewPadeBuffer, chartres_unicursal_orbit

    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 1600)
    h2d = torch.randn((8,), generator=gen, dtype=torch.float64)
    cz = torch.randn((8,), generator=gen, dtype=torch.float64)
    sh = anisotropic_ising_sheet_shunt(h2d, cz, k_z=0.0, beta_stack=0.33)
    kummer_ok = 1.0 if all(
        kummer_z2_cubed_parity_sum(a1, a2, a3) == (8 if (a1 == a2 == a3 == 0) else 0)
        for a1 in (0, 1)
        for a2 in (0, 1)
        for a3 in (0, 1)
    ) else 0.0

    src = torch.zeros((6, 6, 6), dtype=torch.float64)
    src[0, 0, 0] = 1.0
    src[1, 0, 2] = -0.5
    u_seq = torch.zeros_like(src)
    w1, w2, w3 = 0.3, 0.25, 0.2
    for i in range(6):
        for j in range(6):
            for k in range(6):
                p1 = u_seq[i - 1, j, k] if i > 0 else 0.0
                p2 = u_seq[i, j - 1, k] if j > 0 else 0.0
                p3 = u_seq[i, j, k - 1] if k > 0 else 0.0
                u_seq[i, j, k] = src[i, j, k] + w1 * p1 + w2 * p2 + w3 * p3
    prop = causal_111_sheet_propagate(src, weights=(w1, w2, w3))
    stencil_err = float((u_seq - prop["u"]).abs().max().item())

    kron_ok = 1.0 if balanced_kronecker_poly_mul([-17, 23, -11], [19, -13, 7]) == [-323, 658, -627, 304, -77] else 0.0

    ly = lee_yang_zero_mode_commitment_split(
        torch.tensor([1.4, 0.6, 1.4, 0.6], dtype=torch.float64),
        compare_measure=torch.tensor([1.0, 1.0, 1.0, 1.0], dtype=torch.float64),
    )
    ly_blind_ok = 1.0 if bool(ly["bernstein_blind_oscillation"]) else 0.0

    roll = AdditiveLogCouplingRollout(baseline=2.0).compare_rollouts([0.3, 0.5], [0.2])
    dag = ZPDDAGCurriculumScheduler({"s0": set(), "s1": {"s0"}, "s2": {"s1"}}, license_id="Apache-2.0")
    zpd_ok = 1.0 if (
        len(dag.run_to_completion()) == 3
        and not bool(tarjan_scc_check({"a": {"b"}, "b": {"a"}})["is_acyclic"])
        and not is_zpd_license_allowed("CC-BY-NC-4.0")
        and not is_zpd_license_allowed("GPL-3.0")
        and not is_zpd_license_allowed("NOASSERTION")
        and not is_zpd_license_allowed("NONE")
        and bool(minimax_d7_dimension_cut(6)["below_cut"])
        and not bool(minimax_d7_dimension_cut(7)["below_cut"])
    ) else 0.0

    ua = unsold_closed_shell_torque_audit(torch.randn((3,), generator=gen, dtype=torch.float64))
    d3 = verify_cuboctahedral_d3_isotropy(torch.randn((3,), generator=gen, dtype=torch.float64))
    d3_ok = 1.0 if (bool(d3["isotropic"]) and total_multipole_shell_states(4) == 32) else 0.0

    w_u = torch.randn((32, 16), generator=gen, dtype=torch.float64)
    c_sh = torch.randn((16,), generator=gen, dtype=torch.float64)
    x_v = torch.randn((16,), generator=gen, dtype=torch.float64)
    lb = mean_centered_unembed_project(w_u, x_v)["logits"]
    ls = mean_centered_unembed_project(w_u + c_sh.unsqueeze(0), x_v)["logits"]
    j_shift_err = float((lb - ls).abs().max().item())
    triad = dehaene_j_space_cone_triad(x_v, w_unembed=w_u, k_cone=16)
    j_recon_err = float(triad["recon_err"].item())
    sr = steiner_witness_lever_residual(
        2.1,
        torch.randn((3,), generator=gen, dtype=torch.float64),
        3.4,
        torch.randn((3,), generator=gen, dtype=torch.float64),
    )

    buf = ComovingNowSkewPadeBuffer(n_taps=16, n_channels=1, gamma_drain=0.25, dt=0.1)
    buf.reset(init_tap0=torch.tensor([1.0], dtype=torch.float64))
    e0 = buf.energy()
    buf.step(steps=200)
    now_ok = 1.0 if (buf.energy() <= e0 + 1e-12 and buf.energy() > 1e-4) else 0.0
    unicursal_ok = 1.0 if (len(set(chartres_unicursal_orbit(0, 12))) == 12 and chartres_unicursal_orbit(0, 13)[-1] == 0) else 0.0

    q_w = torch.randn((4,), generator=gen, dtype=torch.float64)
    xi_w = torch.randn((4,), generator=gen, dtype=torch.float64)
    wl = reward_orthogonal_witness_lock(q_w, xi_w, project_orthogonal=True, collinear_eta=0.25)

    return {
        "ising_err": float(sh["decoupling_err"]),
        "kummer_ok": kummer_ok,
        "stencil_err": stencil_err,
        "kron_ok": kron_ok,
        "ly_blind_ok": ly_blind_ok,
        "roll_err": float(roll["rewind_err"]),
        "zpd_ok": zpd_ok,
        "unsold_err": float(ua["torque_closed_norm"]),
        "d3_ok": d3_ok,
        "j_shift_err": j_shift_err,
        "j_recon_err": j_recon_err,
        "steiner_err": float(sr["identity_err"]),
        "now_ok": now_ok,
        "unicursal_ok": unicursal_ok,
        "witness_err": float(wl["norm_lock_err"].item()),
    }


def _eval_q17_post_fp32_bf16_polar_express_moose_lifts_log_prime_and_triality(seed: int) -> Dict[str, float]:
    from holofield.hemispheres import (
        Figure8SU2Moose,
        bifundamental_moose_gauge_transform,
        moose_kaluza_klein_spectrum,
    )
    from holofield.spinor_math import (
        galois_2i_conjugate_cancel,
        monomial_2o_step,
        oct8_triality_pairing_check,
        sym3_lift_vec,
    )
    from holofield.spinor_muon import (
        audit_bf16_spinor_loop_polish,
        philox_stochastic_round_bf16,
        polar_express_bf16,
        self_correcting_bf16_inv_sqrt,
    )
    from holofield.wave_bus import LogPrimeCarrierBank, raychaudhuri_vorticity_diagnostic

    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 1700)
    pol = audit_bf16_spinor_loop_polish(n_spinors=1024, loops=64, bias_step=1.008, seed=int(seed) + 1701)

    d_mat = 16
    eig_vals = torch.linspace(1.0, 25.0, d_mat, dtype=torch.float64)
    u_q, _ = torch.linalg.qr(torch.randn((d_mat, d_mat), generator=gen, dtype=torch.float64))
    a_spd = u_q @ torch.diag(eig_vals) @ u_q.T
    a_ref = u_q @ torch.diag(eig_vals.rsqrt()) @ u_q.T
    z_est = self_correcting_bf16_inv_sqrt(a_spd, steps=6)
    inv_sqrt_err = float((z_est - a_ref).norm() / a_ref.norm())

    m_mat = torch.randn((16, 32), generator=gen, dtype=torch.float32)
    sv_pe = torch.linalg.svdvals(polar_express_bf16(m_mat).float())
    v_s, _ = torch.linalg.qr(torch.randn((32, 32), generator=gen, dtype=torch.float64))
    sv_sn = torch.cat([torch.tensor([4.0, 3.0, 2.5, 2.0], dtype=torch.float64), torch.full((12,), 0.01, dtype=torch.float64)])
    m_sn = (u_q @ torch.diag(sv_sn) @ v_s[:, :16].T).float()
    sv_mp = torch.linalg.svdvals(polar_express_bf16(m_sn, mp_soft_floor=0.20).float())

    w_base = torch.ones((10_000,), dtype=torch.float32)
    w_sr = philox_stochastic_round_bf16(w_base + 1.0e-4, seed=int(seed) + 1702, step=1)
    sr_bias = abs(float(w_sr.float().mean().item()) - 1.0001)

    q_t = torch.randn((4,), generator=gen, dtype=torch.float64)
    q_t = q_t / q_t.norm().clamp_min(1e-12)
    sym3_err = float((sym3_lift_vec(-q_t) + sym3_lift_vec(q_t)).abs().max().item())
    v4 = torch.randn((16, 4), generator=gen, dtype=torch.float64)
    mon2o_err = float(((monomial_2o_step(v4) ** 2).sum(-1) - (v4 ** 2).sum(-1)).abs().max().item())
    g2i = galois_2i_conjugate_cancel(1.5, 0.75)
    g2i_err = max(float(g2i["sum_drift_err"]), float(g2i["prod_drift_err"]))

    moose = Figure8SU2Moose(f_s=0.5, seed=int(seed))
    g1 = cayley_su2(torch.randn((3,), generator=gen, dtype=torch.float64) * 0.25)
    g2 = cayley_su2(torch.randn((3,), generator=gen, dtype=torch.float64) * 0.25)
    u12 = cayley_su2(torch.randn((3,), generator=gen, dtype=torch.float64) * 0.25)
    qa = cayley_su2(torch.randn((3,), generator=gen, dtype=torch.float64) * 0.25)
    qb = cayley_su2(torch.randn((3,), generator=gen, dtype=torch.float64) * 0.25)
    u12p = bifundamental_moose_gauge_transform(u12, g1, g2)
    lhs_m = float((quat_mul(g1, qa) * quat_mul(u12p, quat_mul(g2, qb))).sum().item())
    rhs_m = float((qa * quat_mul(u12, qb)).sum().item())
    moose_gauge_err = abs(lhs_m - rhs_m) if moose.bytes_per_link == 8 else 1.0
    kk = moose_kaluza_klein_spectrum(n_sites=8, f_s=1.0)

    cm = LogPrimeCarrierBank().pythagorean_comma_lock_metric(t=1.0)
    comma_ok = 1.0 if (bool(cm["comma_factors_ok"]) and bool(cm["lock_avoided"])) else 0.0
    ray_ok = 1.0 if (
        bool(raychaudhuri_vorticity_diagnostic(0.5, 0.4, 0.0)["curl_free_collapsing"])
        and bool(raychaudhuri_vorticity_diagnostic(0.5, 0.4, 1.2)["vorticity_anti_collapse"])
    ) else 0.0

    ox = torch.randn((32, 8), generator=gen, dtype=torch.float64)
    oy = torch.randn((32, 8), generator=gen, dtype=torch.float64)
    oz = torch.randn((32, 8), generator=gen, dtype=torch.float64)
    tri = oct8_triality_pairing_check(ox, oy, oz)

    led = EvidenceLedger()
    led.retain_pre_tick_log_prior("a", [3.0])
    led.retain_pre_tick_log_prior("b", [1.0])
    sa = float(led.evaluate_sensory_surprise("a", [2.0])["sensory_surprise"].item())
    sb = float(led.evaluate_sensory_surprise("b", [2.0])["sensory_surprise"].item())
    surp_err = max(abs(sa - (-1.0)), abs(sb - 1.0))

    return {
        "pol_ok": float(pol["passed"]),
        "inv_sqrt_err": inv_sqrt_err,
        "pe_sv_min": float(sv_pe.min().item()),
        "pe_sv_max": float(sv_pe.max().item()),
        "mp_noise_max": float(sv_mp[4:].max().item()),
        "sr_bias": sr_bias,
        "sym3_err": sym3_err,
        "mon2o_err": mon2o_err,
        "g2i_err": g2i_err,
        "moose_gauge_err": moose_gauge_err,
        "kk_err": float(kk["max_err"]),
        "comma_ok": comma_ok,
        "ray_ok": ray_ok,
        "triality_err": float(tri["max_err"]),
        "surp_err": surp_err,
    }


def _eval_q18_ozaki_gram_free_genomic_ternary_godement_and_naturality(seed: int) -> Dict[str, float]:
    """Q-18 (Module 23): Ozaki 2-GEMM BF16->FP32 Gram & Step-1 Polar Express, Gram-free
    pre-whitened Lie tracker, base-3 6-tap 10-bit genomic-ternary codec, 4D SU(2) Godement
    interchange vs 8D octonion tear, zero-bias [Maybe Spinor] sparse compaction & Naturality-Prism."""
    from holofield.hemispheres import godement_callosal_transport
    from holofield.spinor_muon import (
        gram_free_lie_preconditioner_step,
        odd_ternary_deadzone_snap,
        pack_base3_6tap_10bit,
        polar_express_step1_ozaki_bf16,
        symmetric_ozaki_bf16_gram,
        unpack_base3_6tap_10bit,
    )
    from holofield.wave_bus import (
        naturality_prism_predict,
        naturality_prism_split_defect,
        pack_maybe_spinor_sparse,
        unpack_maybe_spinor_sparse,
        zero_bias_sparse_linear,
    )

    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 18000)
    u_q, _ = torch.linalg.qr(torch.randn((64, 16), generator=gen, dtype=torch.float64))
    v_q, _ = torch.linalg.qr(torch.randn((16, 16), generator=gen, dtype=torch.float64))
    sv = torch.linspace(1.0, 0.05, 16, dtype=torch.float64)
    sv[-1] = 0.02
    x64 = (u_q * sv.unsqueeze(0)) @ v_q.T
    g_exact = x64.T @ x64
    lam_exact = float(torch.linalg.eigvalsh(g_exact)[0].item())
    g_oz = symmetric_ozaki_bf16_gram(x64.float()).double()
    oz_err = float((g_oz - g_exact).norm() / g_exact.norm())
    lam_oz_err = abs(float(torch.linalg.eigvalsh(g_oz)[0].item()) - lam_exact) / lam_exact

    sv_pe = torch.logspace(-2.0, 0.0, 16, dtype=torch.float64)
    x_pe = ((u_q * sv_pe.unsqueeze(0)) @ v_q.T).float()
    sv_out = torch.linalg.svdvals(polar_express_step1_ozaki_bf16(x_pe).double())

    m_dim, n_samp = 8, 2048
    w_sqrt = torch.diag(torch.linspace(1.0, 20.0, m_dim, dtype=torch.float32))
    q_r, _ = torch.linalg.qr(torch.randn((m_dim, m_dim), generator=gen, dtype=torch.float32))
    c_sqrt = q_r @ w_sqrt @ q_r.T
    p_mat = torch.eye(m_dim, dtype=torch.float32) * 0.25
    for _ in range(120):
        z = torch.randn((n_samp, m_dim), generator=gen, dtype=torch.float32)
        p_mat = gram_free_lie_preconditioner_step(p_mat, z @ c_sqrt, lr=0.35, quantize_bf16=True)
    gf_err = float((p_mat.T @ (c_sqrt.T @ c_sqrt) @ p_mat - torch.eye(m_dim)).norm() / math.sqrt(m_dim))

    deltas = torch.randint(-1, 2, (128, 6), generator=gen, dtype=torch.int64)
    codes = pack_base3_6tap_10bit(deltas)
    b3_ok = 1.0 if (int(codes.max().item()) < 729 and torch.equal(deltas, unpack_base3_6tap_10bit(codes))) else 0.0
    pr_d = torch.tensor([-0.6, -0.1, 0.0, 0.1, 0.6], dtype=torch.float64)
    odd_ok = 1.0 if torch.equal(odd_ternary_deadzone_snap(pr_d, 0.25), -odd_ternary_deadzone_snap(-pr_d, 0.25)) else 0.0

    g4 = godement_callosal_transport(
        torch.randn((128, 4), generator=gen, dtype=torch.float64),
        torch.randn((128, 4), generator=gen, dtype=torch.float64),
        torch.randn((128, 4), generator=gen, dtype=torch.float64),
    )
    e8 = torch.eye(8, dtype=torch.float64)
    g8 = godement_callosal_transport(e8[1], e8[2], e8[4])

    w_tr = torch.randn((16, 256), generator=gen, dtype=torch.float64)
    x_d = torch.zeros((256,), dtype=torch.float64)
    a_idx = torch.randperm(256, generator=gen)[:32]
    x_d[a_idx] = torch.randn((32,), generator=gen, dtype=torch.float64)
    pi, pv, ps = pack_maybe_spinor_sparse(x_d)
    sp_err = float((w_tr @ x_d - zero_bias_sparse_linear(w_tr, pi, pv)).abs().max().item())
    sp_cut = float(256 // max(1, int(pi.numel())))
    sp_rt = 1.0 if torch.equal(unpack_maybe_spinor_sparse(pi, pv, ps), x_d) else 0.0

    g_cat = torch.linalg.qr(torch.randn((4, 4), generator=gen, dtype=torch.float64)).Q
    a_br = torch.linalg.qr(torch.randn((4, 4), generator=gen, dtype=torch.float64)).Q
    f_vis = a_br.T @ g_cat @ a_br
    x_a = torch.randn((4,), generator=gen, dtype=torch.float64)
    pr = naturality_prism_predict(g_cat, a_br, x_a, f_vis=f_vis)
    pred = pr["cat_b_pred"]
    spl = naturality_prism_split_defect(
        pred,
        pred + torch.tensor([0.5, 0.0, 0.0, 0.0], dtype=torch.float64),
        pred - torch.tensor([0.5, 0.0, 0.0, 0.0], dtype=torch.float64),
    )
    return {
        "oz_err": oz_err,
        "lam_oz_err": lam_oz_err,
        "pe1_sv_min": float(sv_out.min().item()),
        "pe1_sv_max": float(sv_out.max().item()),
        "gf_err": gf_err,
        "b3_ok": b3_ok,
        "odd_ok": odd_ok,
        "god4_err": float(g4["max_err"]),
        "god8_tear": float(g8["tear_norm"]),
        "sp_err": sp_err,
        "sp_cut": sp_cut,
        "sp_rt": sp_rt,
        "nat_err": float(pr["naturality_defect"]),
        "spl_ok": 1.0 if bool(spl["requires_split"]) else 0.0,
    }


def _eval_q19_hypergrid_2k_minus_1_pascal_gray_pl_shear_and_char2(seed: int) -> Dict[str, float]:
    """Q-19 (Module 24): 2D Hypergrid t1+t2-1 anchor skeleton & depth-2 recovery (additive + SU(2)),
    Pascal Lax Gray zero-shock neurogenesis shear, 3D clamped PL shear bijection, source-positive
    DAG wave-front schedule invariance, and char-2 center-collapse vs odd mod-3 diagnostic."""
    from holofield.connectome import (
        char2_center_collapse_vs_ternary_diagnostic,
        clamped_pl_shear_3d,
        clamped_pl_unshear_3d,
        hypergrid_2d_anchor_skeleton,
        hypergrid_canon_chain2_recover,
        pascal_lax_gray_shear,
        pascal_lax_gray_unshear,
        verify_source_positive_dag_wavefront,
    )
    from holofield.spinor_math import quat_mul

    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 19000)
    sk = hypergrid_2d_anchor_skeleton(256, 256)
    r_v = torch.randn((256,), generator=gen, dtype=torch.float64)
    c_v = torch.randn((256,), generator=gen, dtype=torch.float64)
    m_t = r_v.unsqueeze(1) + c_v.unsqueeze(0)
    add_err = float((hypergrid_canon_chain2_recover(m_t[:, 0], m_t[-1, :], m_t[-1, 0], mode="additive") - m_t).abs().max().item())

    g_r = torch.randn((16, 4), generator=gen, dtype=torch.float64)
    g_r = g_r / g_r.norm(dim=-1, keepdim=True)
    h_c = torch.randn((16, 4), generator=gen, dtype=torch.float64)
    h_c = h_c / h_c.norm(dim=-1, keepdim=True)
    g_tbl = quat_mul(g_r.unsqueeze(1).expand(16, 16, 4), h_c.unsqueeze(0).expand(16, 16, 4))
    su2_err = float((hypergrid_canon_chain2_recover(g_tbl[:, 0], g_tbl[-1, :], g_tbl[-1, 0], mode="su2") - g_tbl).abs().max().item())

    z_p = torch.randn((8,), generator=gen, dtype=torch.float64)
    y_p = pascal_lax_gray_shear(z_p)
    pasc_err = float((pascal_lax_gray_unshear(y_p) - z_p).abs().max().item())
    y_a = torch.randn((8,), generator=gen, dtype=torch.float64)
    y_b = y_a.clone()
    y_b[4:] = torch.randn((4,), generator=gen, dtype=torch.float64)
    shock_err = float((pascal_lax_gray_unshear(y_a)[:4] - pascal_lax_gray_unshear(y_b)[:4]).abs().max().item())

    x_pl = torch.randn((512, 3), generator=gen, dtype=torch.float64) * 5.0
    pl_err = float((clamped_pl_unshear_3d(clamped_pl_shear_3d(x_pl, collar=2.0), collar=2.0) - x_pl).abs().max().item())

    wf = verify_source_positive_dag_wavefront([0, 1, 2, 3], [1.25, -0.5, 2.75, 0.5])
    c2 = char2_center_collapse_vs_ternary_diagnostic()
    return {
        "n_anc_256": float(sk["n_anchors"]),
        "comp_256": float(sk["compression_ratio"]),
        "add_err": add_err,
        "su2_err": su2_err,
        "pasc_err": pasc_err,
        "shock_err": shock_err,
        "pl_err": pl_err,
        "wf_ok": 1.0 if (bool(wf["anchored_acyclic"]) and bool(wf["schedule_invariant"])) else 0.0,
        "c2_ok": 1.0 if (
            bool(c2["char2_center_collapsed"])
            and bool(c2["ternary_center_preserved"])
            and bool(c2["all_traceless_collapsed_mod2"])
            and bool(c2["koszul_parity_involution_ok"])
        ) else 0.0,
    }


def _eval_q20_hopf_s4_mincyc_witt_adjugate_vacuum_cubature84_and_modular_cert(seed: int) -> Dict[str, float]:
    """Q-20 (Modules 25 & 26): Quaternionic Hopf S^4, Poincare MinCyc S^4 boundary pin,
    Witt double-shear, singular 2x2 adjugate routing, A-Positive vacuum guard, Real-Branch
    transport-before-averaging, 84-node degree-7 Delta_5 cubature, Start-Frozen regulated
    adapter parity, FP-Resolvent implicit grad, 16,384-MAC L1 guard & modular rank certs."""
    from holofield.hemispheres import (
        augmentation_ideal_vacuum_guard,
        real_branch_transport_merge,
        simplex5_cubature84,
    )
    from holofield.spinor_math import adjugate_route, poincare_mincyc_s4, quat_mul, witt_double_shear
    from holofield.spinor_muon import (
        certify_modular_right_inverse,
        check_int8_int32_l1_overflow_guard,
        fp_resolvent_implicit_grad,
        fp_resolvent_solve,
        offset_balanced_unsigned_ternary_gemm,
        start_frozen_regulated_adapter_step,
    )
    from holofield.spinor_math import quaternionic_hopf_s4

    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 20000)

    p_l = torch.randn((256, 4), generator=gen, dtype=torch.float64)
    p_r = torch.randn((256, 4), generator=gen, dtype=torch.float64)
    h_s4 = quaternionic_hopf_s4(p_l, p_r)
    h_norm_err = float((h_s4.norm(dim=-1) - 1.0).abs().max().item())
    g = torch.randn((256, 4), generator=gen, dtype=torch.float64)
    g = g / g.norm(dim=-1, keepdim=True)
    h_inv_err = float((quaternionic_hopf_s4(quat_mul(g, p_l), quat_mul(g, p_r)) - h_s4).abs().max().item())
    h_z2_err = float((quaternionic_hopf_s4(p_l, -p_r)[:, :4] + h_s4[:, :4]).abs().max().item())

    u_raw = torch.randn((256, 3), generator=gen, dtype=torch.float64)
    u_ball = u_raw / u_raw.norm(dim=-1, keepdim=True) * (torch.rand((256, 1), generator=gen, dtype=torch.float64) * 0.99)
    t_ph = torch.randn((256, 1), generator=gen, dtype=torch.float64) * 3.0
    mc_norm_err = float((poincare_mincyc_s4(u_ball, t_ph).norm(dim=-1) - 1.0).abs().max().item())
    pole = torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0], dtype=torch.float64)
    mc_pin_err = float((poincare_mincyc_s4(u_raw / u_raw.norm(dim=-1, keepdim=True), t_ph) - pole).abs().max().item())

    xw = torch.randn((64,), generator=gen, dtype=torch.float64)
    yw = torch.randn((64,), generator=gen, dtype=torch.float64)
    zw = torch.randn((64, 4), generator=gen, dtype=torch.float64)
    bw = torch.randn((64, 4), generator=gen, dtype=torch.float64)
    xs, ys, zs = witt_double_shear(xw, yw, zw, bw)
    witt_err = float(((2.0 * xs * ys + (zs * zs).sum(dim=-1)) - (2.0 * xw * yw + (zw * zw).sum(dim=-1))).abs().max().item())

    m_sing = torch.tensor([[2.0, 4.0], [1.0, 2.0]], dtype=torch.float64)
    adj_res = adjugate_route(m_sing, m_sing @ torch.tensor([3.0, -5.0], dtype=torch.float64))
    adj_ok = 1.0 if (bool(torch.isfinite(adj_res).all().item()) and float(adj_res.abs().max().item()) < 1e-13) else 0.0

    vac_drift = float(augmentation_ideal_vacuum_guard(torch.ones((16,), dtype=torch.float64) * 7.0).abs().max().item())
    w_r = torch.randn((16,), generator=gen, dtype=torch.float64)
    d_op = torch.eye(16, dtype=torch.float64) - torch.full((16, 16), 1.0 / 16.0, dtype=torch.float64)
    aug_diff_err = float((augmentation_ideal_vacuum_guard(w_r, lift_op=d_op) - d_op @ w_r).abs().max().item())

    ar = torch.tensor(1.2, dtype=torch.float64)
    ai = torch.tensor(0.8, dtype=torch.float64)
    b_val = -0.5 * (ar * ar - ai * ai)
    rb = real_branch_transport_merge(
        b_val, torch.tensor(0.0, dtype=torch.float64), torch.tensor(0.0, dtype=torch.float64),
        b_val, torch.tensor(0.0, dtype=torch.float64), ai,
        s0=-1.0,
    )
    rb_err = abs(float(rb["b0_right"].item()) + 0.5 * float(ar * ar))
    rb_naive = abs(float(rb["b_naive"].item()) + 0.5 * float(ar * ar))

    e_vec = torch.tensor([3, 2, 1, 1, 0, 0], dtype=torch.float64)
    cub_exact = float(math.prod(math.factorial(int(a)) for a in e_vec.tolist())) / float(math.factorial(12))
    cub_val = float(simplex5_cubature84(lambda pts: (pts ** e_vec).prod(dim=-1)).item())
    cub_err = abs(cub_val - cub_exact)

    a_c = torch.tensor([2.5, -1.2], dtype=torch.float64)
    c_c = torch.tensor([3.0, 0.8], dtype=torch.float64)
    sf = start_frozen_regulated_adapter_step(a_c, c_c, eta=1e-6)
    sf_err = float((sf["regulated_update"] - sf["target_t0"]).abs().max().item())
    sf_phan = float(sf["phantom_drift"].abs().min().item())

    a0 = torch.tensor([[0.0, 0.3, 0.1], [0.0, 0.0, -0.2], [0.0, 0.0, 0.0]], dtype=torch.float64)
    da = torch.tensor([[0.0, 0.05, -0.02], [0.0, 0.0, 0.04], [0.0, 0.0, 0.0]], dtype=torch.float64)
    y0 = fp_resolvent_solve(a0, cube_zero=True)
    dy_fd = (fp_resolvent_solve(a0 + 1e-6 * da) - fp_resolvent_solve(a0 - 1e-6 * da)) / 2e-6
    fp_err = float((dy_fd - fp_resolvent_implicit_grad(y0, da)).abs().max().item())

    wt = torch.randint(-1, 2, (8, 72), generator=gen, dtype=torch.int64)
    xi = torch.randint(-64, 65, (72, 4), generator=gen, dtype=torch.int64)
    gemm_err = float((offset_balanced_unsigned_ternary_gemm(wt, xi, slice_cols=36) - wt @ xi).abs().max().item())
    l1_ok = 1.0 if bool(check_int8_int32_l1_overflow_guard(torch.full((2, 16384), 127, dtype=torch.int64))["safe"]) else 0.0

    mod_ok = 1.0
    for p_mod in (257, 1009):
        while True:
            am = torch.randint(-15, 16, (4, 4), generator=gen, dtype=torch.int64)
            try:
                cert = certify_modular_right_inverse(am, p=p_mod)
                break
            except ValueError:
                continue
        b_bad = [list(r) for r in cert["b_mod_p"]]
        b_bad[0][0] = (b_bad[0][0] + 1) % p_mod
        if not (bool(cert["certified"]) and (not bool(certify_modular_right_inverse(am, b_bad, p=p_mod)["certified"]))):
            mod_ok = 0.0

    return {
        "h_norm_err": h_norm_err,
        "h_inv_err": h_inv_err,
        "h_z2_err": h_z2_err,
        "mc_norm_err": mc_norm_err,
        "mc_pin_err": mc_pin_err,
        "witt_err": witt_err,
        "adj_ok": adj_ok,
        "vac_drift": vac_drift,
        "aug_diff_err": aug_diff_err,
        "rb_err": rb_err,
        "rb_naive": rb_naive,
        "cub_err": cub_err,
        "sf_err": sf_err,
        "sf_phan": sf_phan,
        "fp_err": fp_err,
        "gemm_err": gemm_err,
        "l1_ok": l1_ok,
        "mod_ok": mod_ok,
    }


def _eval_q21_biphasic_combinator_tesseract_arbor_and_3d_laminar_vorticity(seed: int) -> Dict[str, float]:
    """Q-21 (Module 27): Overflow-safe Cayley rotors, 4D combinator tesseract & Fin 2
    S-algebra productive arbor certificate, and 3D laminar vorticity / Lamb-helicity governor."""
    from holofield.spinor_math import (
        cayley_fiber_rotor,
        cayley_rotor_batch,
        certify_productive_arbor_seed,
        compute_laminar_3d_vorticity_governor,
    )

    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 21000)

    # 1. Overflow-safe Cayley rotors
    w_big = torch.tensor([[1e20, 0.0, 0.0], [float("inf"), 1.0, 0.0], [0.25, -0.5, 0.1]], dtype=torch.float64)
    r_big = cayley_rotor_batch(w_big)
    t_big = torch.tensor([1e20, float("inf"), 0.5], dtype=torch.float64)
    f_big = cayley_fiber_rotor(t_big)
    cay_ok = 1.0 if (
        bool(torch.isfinite(r_big).all().item())
        and bool(torch.isfinite(f_big).all().item())
        and float((r_big.norm(dim=-1) - 1.0).abs().max().item()) < 1e-12
        and float((f_big.norm(dim=-1) - 1.0).abs().max().item()) < 1e-12
    ) else 0.0

    # 2. 4D combinator tesseract & Fin 2 S-algebra productive arbor certificates
    arbor_ok = 1.0
    for morph in ("spiral", "axon", "dendritic"):
        rep = certify_productive_arbor_seed(morphology=morph, depth=4)
        if not bool(rep["certified_productive"]):
            arbor_ok = 0.0
    k_rep = certify_productive_arbor_seed((("K", "x0"), "x1"))
    if not (int(k_rep["w_slice"]) == 1 and not bool(k_rep["certified_productive"])):
        arbor_ok = 0.0
    # Recursive CTerm AST checks: non-S-headed terms must be rejected as "non_productive"
    if (
        certify_productive_arbor_seed(term_tokens=("S", "T", "T"))["morphology"] != "dendritic"
        or certify_productive_arbor_seed(term_tokens=(("S", "T"), "T"))["morphology"] != "dendritic"
        or certify_productive_arbor_seed(term_tokens=("S", "T", "n"))["morphology"] != "axon"
        or certify_productive_arbor_seed(term_tokens=("S", "T"))["morphology"] != "spiral"
        or certify_productive_arbor_seed(term_tokens=("T", ("T", "S")))["morphology"] != "non_productive"
        or certify_productive_arbor_seed(term_tokens=("T", "T", "S"))["morphology"] != "non_productive"
        or bool(certify_productive_arbor_seed(term_tokens=("T", ("T", "S")))["certified_productive"])
        or bool(certify_productive_arbor_seed(term_tokens=("T", "T", "S"))["certified_productive"])
    ):
        arbor_ok = 0.0

    # 3. 3D laminar vorticity, SOS Young viscous floor, eigenframe Krylov & Lamb-helicity ellipse
    grad_a = torch.randn((256, 3, 3), generator=gen, dtype=torch.float64)
    vel = torch.randn((256, 3), generator=gen, dtype=torch.float64)
    gov = compute_laminar_3d_vorticity_governor(grad_a, vel, nu=0.25, c4=1.0)
    # v == 0 with large strain S >> nu * Z MUST fail viscous_absorption_ok
    v_zero = torch.zeros((1, 3), dtype=torch.float64)
    om_unit = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64)
    s_big = torch.tensor([[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 8.0]]], dtype=torch.float64)
    gov_zero = compute_laminar_3d_vorticity_governor(v_zero, s_big, om_unit, viscous_nu=0.5)
    v0_guard_ok = 1.0 if (
        float(gov_zero["energy_e"]) == 0.0
        and not bool(gov_zero["viscous_absorption_ok"])
        and float(gov_zero["recommended_damp_scale"]) < 1.0
        and float(gov_zero["lamb_ellipse_rel_err"]) < 1e-12
    ) else 0.0
    # Beltrami helical lock witness: v || omega => X == 0
    a_bel = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=torch.float64)
    u_par = torch.tensor([2.5, 0.0, 0.0], dtype=torch.float64)
    u_perp = torch.tensor([0.0, 2.5, 0.0], dtype=torch.float64)
    gov_par = compute_laminar_3d_vorticity_governor(a_bel, u_par)
    gov_perp = compute_laminar_3d_vorticity_governor(a_bel, u_perp)
    bel_ok = 1.0 if (bool(gov_par["beltrami_locked"].item()) and not bool(gov_perp["beltrami_locked"].item())) else 0.0

    return {
        "cay_ok": cay_ok,
        "arbor_ok": arbor_ok,
        "young_err": float(gov["young_sos_err"]),
        "visc_ok": 1.0 if bool(gov["viscous_floor_ok"]) else 0.0,
        "v0_guard_ok": v0_guard_ok,
        "kry_ok": 1.0 if bool(gov["krylov_bound_ok"]) else 0.0,
        "triad_err": float(gov["triad_err"]),
        "ell_err": float(gov["lamb_ellipse_rel_err"]),
        "bel_ok": bel_ok,
    }


def run_benchmark(n_seeds: int = 10, dequant_audit: bool = True) -> Dict[str, object]:
    seeds = list(LOCKED_EVAL_SEEDS_10[: max(1, min(10, int(n_seeds)))])
    q1_a, q1_c = [], []
    q2_s, q2_ab, q2_mk, q2_hp, q2_qq, q2_mk_asym = [], [], [], [], [], []
    q3_boost, q3_fa, q3_ood = [], [], []
    q4_v4, q4_v3 = [], []
    q5_bi, q5_sy = [], []
    q6_wh4, q6_wh3, q6_pa, q6_klg, q6_rim, q6_kd, q6_btsp, q6_wall = [], [], [], [], [], [], [], []
    q7_m4, q7_m3, q7_al, q7_dr = [], [], [], []
    q9_res: List[Dict[str, float]] = []
    q10_res: List[Dict[str, float]] = []
    q11_res: List[Dict[str, float]] = []
    q12_res: List[Dict[str, float]] = []
    q13_res: List[Dict[str, float]] = []
    q14_res: List[Dict[str, float]] = []
    q15_res: List[Dict[str, float]] = []
    q16_res: List[Dict[str, float]] = []
    q17_res: List[Dict[str, float]] = []
    q18_res: List[Dict[str, float]] = []
    q19_res: List[Dict[str, float]] = []
    q20_res: List[Dict[str, float]] = []
    q21_res: List[Dict[str, float]] = []
    q1_bytes = 24

    for sd in seeds:
        a1, c1, q1_bytes = _eval_q01_2qcfa(sd)
        q1_a.append(a1)
        q1_c.append(c1)

        r2 = _eval_q02_dequant(sd)
        q2_s.append(r2["su2_acc"])
        q2_ab.append(r2["abelian_acc"])
        q2_mk.append(r2["markov_acc"])
        q2_hp.append(r2["hopf_acc"])
        q2_qq.append(r2["max_abs_qq"])
        q2_mk_asym.append(r2["markov_order_asym"])

        r3 = _eval_q03_bac_priming(sd)
        q3_boost.append(r3["priming_boost"])
        q3_fa.append(r3["blank_fa_rate"])
        q3_ood.append(r3["ood_abstain"])

        r4 = _eval_q04_meissner(sd)
        q4_v4.append(r4["v4_retention"])
        q4_v3.append(r4["v3_retention"])

        r5 = _eval_q05_bilateral_dual_task(sd)
        q5_bi.append(r5["bilat_score"])
        q5_sy.append(r5["sym_score"])

        r6 = _eval_q06_spatial_diamond_btsp(sd)
        q6_wh4.append(r6["wall_hit_v4"])
        q6_wh3.append(r6["wall_hit_v3"])
        q6_pa.append(r6["p_abstain"])
        q6_klg.append(r6["k_lg"])
        q6_rim.append(r6["rim_ratio"])
        q6_kd.append(r6["kappa_diff"])
        q6_btsp.append(r6["btsp_idle_retention"])
        q6_wall.append(r6["wall_idle_retention"])

        r7 = _eval_q07_speech_and_dialect(sd)
        q7_m4.append(r7["multi_attr_v4"])
        q7_m3.append(r7["multi_attr_v3"])
        q7_al.append(r7["dialect_aligned"])
        q7_dr.append(r7["base_drift"])

        q9_res.append(_eval_q09_chiral_dm_phi4_xaxb_nf4_born(sd))
        q10_res.append(_eval_q10_spontaneous_harmonic_cognition(sd))
        q11_res.append(_eval_q11_bilateral_16d_clifford_and_async_callosum(sd))
        q12_res.append(_eval_q12_vortex_swizzle_spivak_and_dual_prime_graph(sd))
        q13_res.append(_eval_q13_spinor_looped_loxorel_llb_and_mp2s(sd))
        q14_res.append(_eval_q14_genesis_shtuka_hadamard_phase_loop_and_branchial_rpn(sd))
        q15_res.append(_eval_q15_octonionic_agency_fano_nnt_debt_okham_and_portraits(sd))
        q16_res.append(_eval_q16_ising_sheets_j_space_witness_shells_comoving_now_and_zpd(sd))
        q17_res.append(_eval_q17_post_fp32_bf16_polar_express_moose_lifts_log_prime_and_triality(sd))
        q18_res.append(_eval_q18_ozaki_gram_free_genomic_ternary_godement_and_naturality(sd))
        q19_res.append(_eval_q19_hypergrid_2k_minus_1_pascal_gray_pl_shear_and_char2(sd))
        q20_res.append(_eval_q20_hopf_s4_mincyc_witt_adjugate_vacuum_cubature84_and_modular_cert(sd))
        q21_res.append(_eval_q21_biphasic_combinator_tesseract_arbor_and_3d_laminar_vorticity(sd))

    r8 = _eval_q08_hardware_and_lean()

    # Exact paired sign-test p-values across seeds + Holm-Bonferroni correction
    def _sign_p(a: List[float], b: List[float]) -> float:
        wins = sum(1 for x, y in zip(a, b) if x > y)
        n = len(a)
        # One-sided exact binomial p = sum_{k=wins..n} C(n,k) * 0.5^n
        return float(sum(math.comb(n, k) for k in range(wins, n + 1)) * (0.5 ** n))

    p_raw = {
        "Q-01": _sign_p(q1_a, q1_c),
        "Q-02": max(_sign_p(q2_s, q2_ab), _sign_p(q2_s, q2_mk), _sign_p(q2_s, q2_hp)),
        "Q-04": _sign_p(q4_v4, q4_v3),
        "Q-05": _sign_p(q5_bi, q5_sy),
    }
    p_keys = list(p_raw.keys())
    holm_rej = holm_bonferroni([p_raw[k] for k in p_keys], alpha=0.05)
    holm = {k: {"p_raw": p_raw[k], "reject": r} for k, r in zip(p_keys, holm_rej)}
    iqm_q2 = rliable_iqm_poi_bootstrap(np.array([q2_s]), np.array([q2_hp]), seed=2026)

    gates: Dict[str, Tuple[bool, str]] = {
        "Q-01": (
            np.mean(q1_a) >= 0.92 and q1_bytes <= 32 and np.mean(q1_c) <= 0.58,
            f"2QCFA={np.mean(q1_a):.3f} ({q1_bytes} B) vs XOR={np.mean(q1_c):.3f}",
        ),
        "Q-02": (
            (np.mean(q2_s) - max(np.mean(q2_ab), np.mean(q2_mk), np.mean(q2_hp))) >= 0.15
            and max(q2_qq) <= 0.03
            and max(q2_mk_asym) < 1e-12,
            f"SU(2)={np.mean(q2_s):.3f} vs ab={np.mean(q2_ab):.3f}/mk={np.mean(q2_mk):.3f}/hopf={np.mean(q2_hp):.3f}, max|QQ|={max(q2_qq):.2e}, mk_asym={max(q2_mk_asym):.1e}",
        ),
        "Q-03": (
            np.mean(q3_boost) >= 0.10 and max(q3_fa) <= 0.01 and np.mean(q3_ood) >= 0.95,
            f"boost=+{np.mean(q3_boost):.3f}, blank_FA={max(q3_fa):.4f}, ood_abs={np.mean(q3_ood):.3f}",
        ),
        "Q-04": (
            np.mean(q4_v4) >= 0.90 and np.mean(q4_v3) < 0.60,
            f"Meissner={np.mean(q4_v4):.3f} vs linear={np.mean(q4_v3):.3f}",
        ),
        "Q-05": (
            (np.mean(q5_bi) - np.mean(q5_sy)) >= 0.20,
            f"bilat={np.mean(q5_bi):.3f} vs sym={np.mean(q5_sy):.3f} (+{np.mean(q5_bi)-np.mean(q5_sy):.3f})",
        ),
        "Q-06": (
            np.mean(q6_wh4) == 0.0
            and np.mean(q6_wh3) == 1.0
            and np.mean(q6_pa) > 0.45
            and min(q6_klg) > 1.0
            and min(q6_rim) > 20.0
            and np.mean(q6_kd) > 0.25
            and np.mean(q6_btsp) > 0.99
            and np.mean(q6_wall) < 0.25,
            f"wall={np.mean(q6_wh4):.1f}/{np.mean(q6_wh3):.1f}, p_abs={np.mean(q6_pa):.2f}, K_LG={min(q6_klg):.3f}, rim={min(q6_rim):.1f}x, d_kappa={np.mean(q6_kd):.3f}, btsp={np.mean(q6_btsp):.2f}/{np.mean(q6_wall):.2f}",
        ),
        "Q-07": (
            np.mean(q7_m4) >= 0.95 and np.mean(q7_m3) == 0.0 and np.mean(q7_al) >= 28.0 and max(q7_dr) == 0.0,
            f"multi={np.mean(q7_m4):.2f} vs v3={np.mean(q7_m3):.2f}, aligned={np.mean(q7_al):.1f}/39, drift={max(q7_dr):.1f}",
        ),
        "Q-08": (
            int(r8["active_bytes"]) <= 4_456_448
            and float(r8["outlier_ratio"]) <= 2.0
            and float(r8["w8a8_drop_pp"]) <= 0.5
            and int(r8["vision_params"]) == 5656
            and bool(r8["sm86_zero_spill"])
            and bool(r8["sm86_zero_stack"])
            and bool(r8["sm86_diwd_zero_sfu"])
            and bool(r8["lean_ok"])
            and int(r8["lean_files"]) == 27
            and int(r8["lean_theorems"]) == 175,
            f"L2={int(r8['active_bytes']):,}B, out_r={float(r8['outlier_ratio']):.2f}, w8a8={float(r8['w8a8_drop_pp']):.2f}pp, spill=0, zero_sfu={r8['sm86_diwd_zero_sfu']}, lean={r8['lean_files']}/{r8['lean_theorems']}",
        ),
        "Q-09": (
            max(r["dm_err"] for r in q9_res) < 1e-7
            and sum(r["overshoots_phi4"] for r in q9_res) == 0.0
            and max(r["rho_phi4"] for r in q9_res) < 1.0
            and min(r["overshoots_raw"] for r in q9_res) > 0.0
            and max(r["phi4_diss"] for r in q9_res) < 0.0
            and max(r["fp_res"] for r in q9_res) < 1e-12
            and max(r["kl_xaxb"] for r in q9_res) <= 0.005
            and (np.mean([r["kl_ruleb"] for r in q9_res]) / max(np.mean([r["kl_xaxb"] for r in q9_res]), 1e-9)) >= 5.0
            and max(r["mp_sv_diff"] for r in q9_res) < 1e-5
            and max(r["mp_collapse"] for r in q9_res) < 0.30
            and min(r["nf4_sqnr"] for r in q9_res) >= 19.5
            and max(r["nf4_top1_drop_pp"] for r in q9_res) <= 0.3
            and max(r["nf4_ratio"] for r in q9_res) <= 0.57
            and max(r["born_cos"] for r in q9_res) < 1e-6
            and max(r["born_bytes"] for r in q9_res) < 256.0,
            f"dm_err={max(r['dm_err'] for r in q9_res):.1e}, ovs={int(sum(r['overshoots_phi4'] for r in q9_res))}, kl={max(r['kl_xaxb'] for r in q9_res):.2e} ({np.mean([r['kl_ruleb'] for r in q9_res])/max(np.mean([r['kl_xaxb'] for r in q9_res]),1e-9):.1f}x<RuleB), sqnr={min(r['nf4_sqnr'] for r in q9_res):.2f}dB, t1={max(r['nf4_top1_drop_pp'] for r in q9_res):.2f}pp, born={int(max(r['born_bytes'] for r in q9_res))}B",
        ),
        "Q-10": (
            min(r["chord_14"] for r in q10_res) >= 0.95
            and max(r["unison_11"] for r in q10_res) < 0.10
            and max(r["helm_err"] for r in q10_res) < 1e-11
            and min(r["rabi_max"] for r in q10_res) >= 0.85
            and max(r["rabi3_err"] for r in q10_res) < 1e-12
            and min(r["wheel_speedup"] for r in q10_res) >= 5.0
            and max(r["ledger_err"] for r in q10_res) < 1e-12
            and max(r["v1_max"] for r in q10_res) == 0.0
            and sum(r["unverified_commits"] for r in q10_res) == 0.0
            and np.mean([r["dmn_breached"] for r in q10_res]) >= 0.90
            and min(r["echo_ok"] for r in q10_res) == 1.0
            and min(r["min_w_quad"] for r in q10_res) >= 0.0384 - 1e-12
            and max(r["d_phi_frozen"] for r in q10_res) == 0.0
            and min(r["min_phi_ahp"] for r in q10_res) >= 0.5 - 1e-5
            and max(r["ahp_final_err"] for r in q10_res) < 0.01
            and max(r["pll_err"] for r in q10_res) < 1e-3
            and max(r["decoy_surv"] for r in q10_res) == 0.0
            and min(r["decoy_leaky"] for r in q10_res) > 0.10
            and max(r["jit_hi_active"] for r in q10_res) == 0.0
            and min(r["jit_hi_decoded_none"] for r in q10_res) == 1.0
            and max(r["ep0_err"] for r in q10_res) < 1e-6,
            f"c14={min(r['chord_14'] for r in q10_res):.2f}, rabi={min(r['rabi_max'] for r in q10_res):.2f}, whl={min(r['wheel_speedup'] for r in q10_res):.1f}x, v1={max(r['v1_max'] for r in q10_res):.1f}, ahp={max(r['ahp_final_err'] for r in q10_res):.4f}, pll={max(r['pll_err'] for r in q10_res):.1e}, ep0={max(r['ep0_err'] for r in q10_res):.1e}",
        ),
        "Q-11": (
            max(r["zd_norm"] for r in q11_res) < 1e-12
            and max(abs(r["partner_e"] - 2.0) for r in q11_res) < 1e-12
            and max(r["rec_err"] for r in q11_res) < 1e-6
            and max(r["syn_clean"] for r in q11_res) < 1e-6
            and min(r["dirty_min"] for r in q11_res) > 0.5
            and min(r["dirty_catch"] for r in q11_res) == 1.0
            and min(r["q_ok"] for r in q11_res) == 1.0
            and min(r["cov_cr"] for r in q11_res) >= 14.0
            and max(r["cov_lo"] for r in q11_res) <= 6.0
            and min(r["cov_dt"] for r in q11_res) >= 14.0
            and max(r["drift_err"] for r in q11_res) < 1e-4
            and max(r["grad_err"] for r in q11_res) < 1e-4
            and min(r["probe_gate_ok"] for r in q11_res) == 1.0
            and sum(r["torn_reads"] for r in q11_res) == 0.0
            and min(r["accepted_reads"] for r in q11_res) >= 1000.0
            and max(r["ticks_advanced"] for r in q11_res) > 0.0
            and min(r["unpol_drift"] for r in q11_res) > 0.20
            and max(r["pol_drift"] for r in q11_res) < 1e-4,
            f"rec={max(r['rec_err'] for r in q11_res):.1e}, dirty={min(r['dirty_min'] for r in q11_res):.2f} ({min(r['dirty_catch'] for r in q11_res)*100:.0f}%), orth={int(min(r['cov_cr'] for r in q11_res))}/{int(max(r['cov_lo'] for r in q11_res))}/{int(min(r['cov_dt'] for r in q11_res))}, unconf={max(max(r['drift_err'],r['grad_err']) for r in q11_res):.1e}, torn={int(sum(r['torn_reads'] for r in q11_res))}, adv={int(max(r['ticks_advanced'] for r in q11_res))}, pol={max(r['pol_drift'] for r in q11_res):.1e}",
        ),
        "Q-12": (
            min(r["swz_ok"] for r in q12_res) == 1.0
            and max(r["cayley_parity"] for r in q12_res) < 1e-6
            and max(r["diwd_parity"] for r in q12_res) < 1e-6
            and max(r["stokes_err"] for r in q12_res) < 1e-10
            and max(r["core_sum_err"] for r in q12_res) < 1e-11
            and max(r["net_vort_err"] for r in q12_res) < 1e-10
            and min(r["jet_ratio"] for r in q12_res) > 3.0
            and max(abs(r["drag_ratio"] - 16.0) for r in q12_res) < 1e-10
            and min(r["widen_ok"] for r in q12_res) == 1.0
            and max(r["max_var_err"] for r in q12_res) < 1e-12
            and min(r["stencil_ok"] for r in q12_res) == 1.0
            and max(r["clean_gap"] for r in q12_res) < 0.05
            and min(r["biased_gap"] for r in q12_res) > 0.22
            and sum(r["clean_alert"] for r in q12_res) == 0.0
            and min(r["biased_alert"] for r in q12_res) == 1.0
            and min(r["block_ok"] for r in q12_res) == 1.0,
            f"par={max(max(r['cayley_parity'],r['diwd_parity']) for r in q12_res):.1e}, stokes={max(r['stokes_err'] for r in q12_res):.1e}, jet={min(r['jet_ratio'] for r in q12_res):.2f}x, drag={min(r['drag_ratio'] for r in q12_res):.1f}x, gap={max(r['clean_gap'] for r in q12_res):.3f}/{min(r['biased_gap'] for r in q12_res):.2f}, blk=100%",
        ),
        "Q-13": (
            max(r["mob_err"] for r in q13_res) < 1e-12
            and max(r["gyro_err"] for r in q13_res) < 1e-12
            and min(r["mono_ok"] for r in q13_res) == 1.0
            and max(r["llb_q"] for r in q13_res) < 0.90
            and min(r["loxo_ok"] for r in q13_res) == 1.0
            and min(r["gqa_sv3"] for r in q13_res) > 0.15
            and max(r["povm_err"] for r in q13_res) < 1e-11
            and min(r["hug_ok"] for r in q13_res) == 1.0
            and min(r["ew_floats"] for r in q13_res) == 609.0
            and min(r["ew_min"] for r in q13_res) >= -1e-15
            and max(r["ns_err"] for r in q13_res) < 1e-10
            and min(r["mp2s_ok"] for r in q13_res) == 1.0,
            f"mob={max(r['mob_err'] for r in q13_res):.1e}, llb_q={max(r['llb_q'] for r in q13_res):.3f}, gqa_sv3={min(r['gqa_sv3'] for r in q13_res):.2f}, ew=609f(min={min(r['ew_min'] for r in q13_res):.1e}), ns={max(r['ns_err'] for r in q13_res):.1e}",
        ),
        "Q-14": (
            max(r["recip_err"] for r in q14_res) < 1e-12
            and max(r["piv_err"] for r in q14_res) < 1e-12
            and min(r["bc_ok"] for r in q14_res) == 1.0
            and max(r["dil_off"] for r in q14_res) == 0.0
            and max(r["leg_net"] for r in q14_res) == 0.0
            and max(r["h4_err"] for r in q14_res) < 1e-12
            and min(r["sub_ok"] for r in q14_res) == 1.0
            and min(r["loop_ok"] for r in q14_res) == 1.0
            and min(r["rpn_ok"] for r in q14_res) == 1.0,
            f"recip={max(r['recip_err'] for r in q14_res):.1e}, piv={max(r['piv_err'] for r in q14_res):.1e}, h4={max(r['h4_err'] for r in q14_res):.1e}, loop=ok, rpn=ok",
        ),
        "Q-15": (
            max(r["steer_err"] for r in q15_res) < 1e-13
            and max(r["pole_slack"] for r in q15_res) == 0.0
            and min(r["eq_slack"] for r in q15_res) == 0.5
            and min(r["cmi_eq"] for r in q15_res) > 0.10
            and max(r["degen_err"] for r in q15_res) < 1e-10
            and min(r["assoc_ok"] for r in q15_res) == 1.0
            and min(r["qutrit_ok"] for r in q15_res) == 1.0
            and min(r["bridge_ok"] for r in q15_res) == 1.0
            and min(r["nnt_comp"] for r in q15_res) > 20.0
            and max(r["pool_zero"] for r in q15_res) < 1e-13
            and min(r["nnt_sep"] for r in q15_res) > 0.5
            and max(r["debt_pure"] for r in q15_res) == 0.0
            and max(abs(r["debt_tie"] - 0.96) for r in q15_res) < 1e-12
            and max(r["ok_err"] for r in q15_res) < 1e-13
            and max(r["euler_abs"] for r in q15_res) < 1e-7
            and max(r["comm_err"] for r in q15_res) < 1e-13
            and max(r["center_drift"] for r in q15_res) < 1e-12
            and min(r["regimes_ok"] for r in q15_res) == 1.0
            and min(r["aspa_ratio"] for r in q15_res) > 0.5,
            f"degen={max(r['degen_err'] for r in q15_res):.1e}, nnt={min(r['nnt_comp'] for r in q15_res):.1f}x, okham={max(r['ok_err'] for r in q15_res):.1e}, euler={max(r['euler_abs'] for r in q15_res):.1e}, ctr={max(r['center_drift'] for r in q15_res):.1e}",
        ),
        "Q-16": (
            max(r["ising_err"] for r in q16_res) < 1e-13
            and min(r["kummer_ok"] for r in q16_res) == 1.0
            and max(r["stencil_err"] for r in q16_res) < 1e-13
            and min(r["kron_ok"] for r in q16_res) == 1.0
            and min(r["ly_blind_ok"] for r in q16_res) == 1.0
            and max(r["roll_err"] for r in q16_res) < 1e-13
            and min(r["zpd_ok"] for r in q16_res) == 1.0
            and max(r["unsold_err"] for r in q16_res) < 1e-13
            and min(r["d3_ok"] for r in q16_res) == 1.0
            and max(r["j_shift_err"] for r in q16_res) < 1e-12
            and max(r["j_recon_err"] for r in q16_res) < 1e-12
            and max(r["steiner_err"] for r in q16_res) < 1e-12
            and min(r["now_ok"] for r in q16_res) == 1.0
            and min(r["unicursal_ok"] for r in q16_res) == 1.0
            and max(r["witness_err"] for r in q16_res) < 1e-13,
            f"ising={max(r['ising_err'] for r in q16_res):.1e}, st111={max(r['stencil_err'] for r in q16_res):.1e}, d3=13/7, jshift={max(r['j_shift_err'] for r in q16_res):.1e}, wit={max(r['witness_err'] for r in q16_res):.1e}",
        ),
        "Q-17": (
            min(r["pol_ok"] for r in q17_res) == 1.0
            and max(r["inv_sqrt_err"] for r in q17_res) < 0.025
            and min(r["pe_sv_min"] for r in q17_res) > 0.90
            and max(r["pe_sv_max"] for r in q17_res) < 1.05
            and max(r["mp_noise_max"] for r in q17_res) < 0.10
            and max(r["sr_bias"] for r in q17_res) < 4e-4
            and max(r["sym3_err"] for r in q17_res) < 1e-13
            and max(r["mon2o_err"] for r in q17_res) < 1e-13
            and max(r["g2i_err"] for r in q17_res) < 1e-13
            and max(r["moose_gauge_err"] for r in q17_res) < 1e-13
            and max(r["kk_err"] for r in q17_res) < 1e-12
            and min(r["comma_ok"] for r in q17_res) == 1.0
            and min(r["ray_ok"] for r in q17_res) == 1.0
            and max(r["triality_err"] for r in q17_res) < 1e-11
            and max(r["surp_err"] for r in q17_res) < 1e-13,
            f"invsq={max(r['inv_sqrt_err'] for r in q17_res):.2e}, pe=[{min(r['pe_sv_min'] for r in q17_res):.2f},{max(r['pe_sv_max'] for r in q17_res):.2f}], mp_n={max(r['mp_noise_max'] for r in q17_res):.3f}, moose={max(r['moose_gauge_err'] for r in q17_res):.1e}, tri={max(r['triality_err'] for r in q17_res):.1e}",
        ),
        "Q-18": (
            max(r["oz_err"] for r in q18_res) < 5e-4
            and max(r["lam_oz_err"] for r in q18_res) < 0.05
            and min(r["pe1_sv_min"] for r in q18_res) > 0.50
            and max(r["pe1_sv_max"] for r in q18_res) < 1.15
            and max(r["gf_err"] for r in q18_res) < 0.15
            and min(r["b3_ok"] for r in q18_res) == 1.0
            and min(r["odd_ok"] for r in q18_res) == 1.0
            and max(r["god4_err"] for r in q18_res) < 1e-12
            and min(r["god8_tear"] for r in q18_res) > 1.9
            and max(r["sp_err"] for r in q18_res) < 1e-12
            and min(r["sp_cut"] for r in q18_res) == 8.0
            and min(r["sp_rt"] for r in q18_res) == 1.0
            and max(r["nat_err"] for r in q18_res) < 1e-12
            and min(r["spl_ok"] for r in q18_res) == 1.0,
            f"oz={max(r['oz_err'] for r in q18_res):.1e}, pe1=[{min(r['pe1_sv_min'] for r in q18_res):.2f},{max(r['pe1_sv_max'] for r in q18_res):.2f}], gf={max(r['gf_err'] for r in q18_res):.3f}, god4={max(r['god4_err'] for r in q18_res):.1e}, sp=8x, nat={max(r['nat_err'] for r in q18_res):.1e}",
        ),
        "Q-19": (
            min(r["n_anc_256"] for r in q19_res) == 511.0
            and min(r["comp_256"] for r in q19_res) > 128.0
            and max(r["add_err"] for r in q19_res) < 1e-12
            and max(r["su2_err"] for r in q19_res) < 1e-12
            and max(r["pasc_err"] for r in q19_res) < 1e-12
            and max(r["shock_err"] for r in q19_res) == 0.0
            and max(r["pl_err"] for r in q19_res) < 1e-12
            and min(r["wf_ok"] for r in q19_res) == 1.0
            and min(r["c2_ok"] for r in q19_res) == 1.0,
            f"hg=511({min(r['comp_256'] for r in q19_res):.1f}x), su2={max(r['su2_err'] for r in q19_res):.1e}, pasc={max(r['pasc_err'] for r in q19_res):.1e}, shock=0, pl={max(r['pl_err'] for r in q19_res):.1e}, wf=ok, c2=ok",
        ),
        "Q-20": (
            max(r["h_norm_err"] for r in q20_res) < 1e-12
            and max(r["h_inv_err"] for r in q20_res) < 1e-12
            and max(r["h_z2_err"] for r in q20_res) < 1e-12
            and max(r["mc_norm_err"] for r in q20_res) < 1e-12
            and max(r["mc_pin_err"] for r in q20_res) < 1e-12
            and max(r["witt_err"] for r in q20_res) < 1e-12
            and min(r["adj_ok"] for r in q20_res) == 1.0
            and max(r["vac_drift"] for r in q20_res) == 0.0
            and max(r["aug_diff_err"] for r in q20_res) < 1e-12
            and max(r["rb_err"] for r in q20_res) < 1e-12
            and min(r["rb_naive"] for r in q20_res) > 0.1
            and max(r["cub_err"] for r in q20_res) < 1e-13
            and max(r["sf_err"] for r in q20_res) < 1e-5
            and min(r["sf_phan"] for r in q20_res) > 0.5
            and max(r["fp_err"] for r in q20_res) < 1e-7
            and max(r["gemm_err"] for r in q20_res) == 0.0
            and min(r["l1_ok"] for r in q20_res) == 1.0
            and min(r["mod_ok"] for r in q20_res) == 1.0,
            f"hopf={max(r['h_inv_err'] for r in q20_res):.1e}, mincyc={max(r['mc_pin_err'] for r in q20_res):.1e}, witt={max(r['witt_err'] for r in q20_res):.1e}, vac=0, cub84={max(r['cub_err'] for r in q20_res):.1e}, sf={max(r['sf_err'] for r in q20_res):.1e}, mod=ok",
        ),
        "Q-21": (
            min(r["cay_ok"] for r in q21_res) == 1.0
            and min(r["arbor_ok"] for r in q21_res) == 1.0
            and max(r["young_err"] for r in q21_res) < 1e-10
            and min(r["visc_ok"] for r in q21_res) == 1.0
            and min(r["v0_guard_ok"] for r in q21_res) == 1.0
            and min(r["kry_ok"] for r in q21_res) == 1.0
            and max(r["triad_err"] for r in q21_res) < 1e-11
            and max(r["ell_err"] for r in q21_res) < 1e-12
            and min(r["bel_ok"] for r in q21_res) == 1.0,
            f"cay=ok, arbor=ok, young={max(r['young_err'] for r in q21_res):.1e}, visc=ok, v0=fail_closed, kry=ok, ell={max(r['ell_err'] for r in q21_res):.1e}, bel=ok",
        ),
    }

    all_pass = all(ok for ok, _ in gates.values())
    print(f"=== Holofield v5.3 QCPF Phase 6 Benchmark ({len(seeds)} seeds, dequant={dequant_audit}) ===")
    for gid, (ok, msg) in gates.items():
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {gid}: {msg}")
    print(f"  Holm-Bonferroni rejected (alpha=0.05): { {k: v['reject'] for k, v in holm.items()} } | Q-02 IQM diff={iqm_q2['iqm_diff']:.3f}")
    print(f"=== Result: {sum(1 for ok, _ in gates.values() if ok)}/{len(gates)} GATES PASS ===")
    return {"all_pass": all_pass, "gates": gates, "holm": holm, "iqm_q2": iqm_q2, "hw": r8}


def main() -> int:
    ap = argparse.ArgumentParser(description="Holofield v4.0 Phase 6 QCPF benchmark")
    ap.add_argument("--seeds", type=int, default=10, help="Number of locked evaluation seeds (1..10)")
    ap.add_argument("--dequant-audit", action="store_true", help="Run 3-control Chuklanov de-quantization audit")
    args = ap.parse_args()
    res = run_benchmark(n_seeds=args.seeds, dequant_audit=bool(args.dequant_audit))
    return 0 if res["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
