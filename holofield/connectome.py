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
"""Declarative Common Marmoset (Callithrix jacchus) ConnectomeSpec & 4-layer chassis.

Implements:
  - 4-layer phylogenetic ring wrapping (Cisek, 2019):
      Layer 0: SubcorticalCore (4 ganglia + SubcorticalHolon)
      Layer 1: EmbodiedMammal (+3 -> 7 ganglia + HippocampalHolon)
      Layer 2: CommunicatingMarmoset (+5 -> 12 ganglia + LexicalSemanticHolon)
      Layer 3: CorticalColumnScaling (horizontal extension metadata)
  - Murray-Chaudhuri intrinsic timescale & spine-count law from hierarchy_h in [0, 1].
  - Bow-tie core-periphery routing (zero dense O(G^2) periphery shortcuts).
  - Wake/Sleep-invariant T^(D*L) toroidal grid-cell attractor (Gardner, Moser et al., 2022)
    supporting D=2 default rooms and D=4 occluded hyper-mazes (Aflalo & Graziano, 2008).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Literal, Mapping, Optional, Sequence, Set, Tuple

import torch
from torch import Tensor

from holofield.evidence_ledger import EvidenceLedger
from holofield.frame_readout import canonicalize_h3_two_sided
from holofield.hemispheres import (
    BilateralCallosalBridge,
    CoupledExactXAXBPool,
    DualHemisphereController,
    Figure8SU2Moose,
    bifundamental_moose_gauge_transform,
    moose_kaluza_klein_spectrum,
)
from holofield.holon import Holon
from holofield.holosphere import Holosphere, HolosphereConfig, ManifoldKind, Resonator2QCFA
from holofield.neuromodulation import (
    G3FWaveTraceBuffer,
    HomeostaticDrives,
    NeocorticalBTSPTrace,
    NeuromodulatorQuadrant,
    OpALStarGate,
)
from holofield.sleep_controller import HomeostaticSleepController
from holofield.spinor_math import (
    ONSAGER_BETA_C_2D,
    ONSAGER_BETA_C_3D,
    anisotropic_ising_sheet_shunt,
    char2_center_collapse_vs_ternary_diagnostic,
    clamped_pl_shear_3d,
    clamped_pl_unshear_3d,
    cuboctahedral_d3_shell13,
    jia_clamp_cayley_vec,
    kummer_z2_cubed_parity_sum,
    pascal_lax_gray_matrix,
    pascal_lax_gray_shear,
    pascal_lax_gray_unshear,
    poincare_to_su2_cayley,
    quat_conj,
    quat_mul,
    spin_multipole_shell_capacity,
    su2_to_poincare_cayley,
    tangent_project_sd,
    total_multipole_shell_states,
    unsold_closed_shell_torque_audit,
    verify_cuboctahedral_d3_isotropy,
)
from holofield.vision import VISION_CLASSES, BinocularS2VisualCortex, encode_rgb_b64
from holofield.wave_bus import (
    AdaptiveVernierPLL,
    CavityEnergyLedger,
    DefaultModeCavity,
    EventBoundaryStamp,
    ExecutiveEventBoundaryDetector,
    GenesisBipolarLeadLagFilter,
    HolographicWaveBus,
    JetFiltrationShtukaTracker,
    abrikosov_vortex_core,
    cayley_rabi_3shell_step,
    hypergrid_2d_anchor_skeleton,
    hypergrid_canon_chain2_recover,
    l5_bac_bilinear_couple,
    meissner_screen_factor,
    mobius_strip_harmonics,
    sln_weight,
    verify_source_positive_dag_wavefront,
)

RoleTier = Literal["subcortical_gate", "periphery", "rich_club_core"]


@dataclass(frozen=True)
class GanglionSpec:
    """Anatomical & geometric spec for one marmoset ganglion."""

    layer: int
    name: str
    homolog: str
    manifold: ManifoldKind
    sphere_dim: int
    hierarchy_h: float
    role_tier: RoleTier
    n_content: int = 20
    n_status: int = 8
    n_dormant: int = 6
    x_pos: float = 0.5
    y_pos: float = 0.5


MARMOSET_GANGLIA: Tuple[GanglionSpec, ...] = (
    # Layer 0 — SubcorticalCore (4 ganglia)
    GanglionSpec(0, "sensory_colliculus", "SC / Brainstem", "su2", 4, 0.05, "subcortical_gate", 16, 8, 6, 0.14, 0.72),
    GanglionSpec(0, "trn_thalamic_gate", "MD / Pulvinar / TRN", "s2", 3, 0.50, "subcortical_gate", 16, 8, 6, 0.50, 0.54),
    GanglionSpec(0, "basal_action_gate", "Striatum / PAG", "su2", 4, 0.45, "subcortical_gate", 16, 8, 6, 0.40, 0.76),
    GanglionSpec(0, "interoceptive_drive", "Hypothalamus", "s2", 3, 0.90, "subcortical_gate", 12, 6, 4, 0.62, 0.80),
    # Layer 1 — EmbodiedMammal (+3 -> 7 ganglia)
    GanglionSpec(1, "cerebellar_predictor", "Cerebellum", "su2", 4, 0.15, "periphery", 16, 8, 6, 0.24, 0.86),
    GanglionSpec(1, "ventral_what", "V1-V4 / TE / STS", "su2", 4, 0.25, "periphery", 20, 8, 6, 0.14, 0.44),
    GanglionSpec(1, "dorsal_where", "MT / LIP / RSC", "su2", 4, 0.35, "periphery", 20, 8, 6, 0.28, 0.26),
    # Layer 2 — CommunicatingMarmoset (+5 -> 12 ganglia)
    GanglionSpec(2, "auditory_text_comprehension", "A1 / Belt / Parabelt", "su2", 4, 0.30, "periphery", 20, 8, 6, 0.22, 0.58),
    GanglionSpec(2, "vocal_text_production", "vlPFC A45 / A6V", "su2", 4, 0.60, "periphery", 20, 8, 6, 0.74, 0.62),
    GanglionSpec(2, "parietal_numeric_compute", "LIP / MIP / PCC", "sd", 8, 0.70, "rich_club_core", 16, 8, 6, 0.50, 0.20),
    GanglionSpec(2, "granular_pfc_planner", "DLPFC A46 / A10", "h3", 3, 0.88, "rich_club_core", 16, 8, 6, 0.78, 0.28),
    GanglionSpec(2, "social_other_tracker", "mPFC / ACCg / TPJ", "su2", 4, 1.00, "rich_club_core", 20, 8, 6, 0.86, 0.46),
    # Layer 3 — Binocular Visual Cortex (+2 -> 14 ganglia, S^2 Kadanoff L/R eyes)
    GanglionSpec(3, "visual_v1_left", "L-V1 / LGN (S2)", "s2", 3, 0.10, "periphery", 16, 8, 4, 0.08, 0.30),
    GanglionSpec(3, "visual_v1_right", "R-V1 / LGN (S2)", "s2", 3, 0.10, "periphery", 16, 8, 4, 0.92, 0.30),
)


def murray_chaudhuri_params(
    hierarchy_h: float,
    gamma_max: float = 0.65,
    gamma_min: float = 0.10,
    j0: float = 0.18,
    eta_spine: float = 0.65,
) -> Tuple[float, float]:
    """Derive open relaxation gamma_g (~6.5x span) and coupling scale J_g from hierarchy_h."""
    h = max(0.0, min(1.0, hierarchy_h))
    gamma_g = gamma_max * ((gamma_min / gamma_max) ** h)
    j_g = j0 * (1.0 + eta_spine * h)
    return gamma_g, j_g


class ToroidalGridAttractor:
    """Wake/Sleep-invariant T^(D*L) velocity-driven co-prime grid-cell torus (Gardner et al. 2022).

    Dimension-agnostic (D=2 default, supports D=4 for Aflalo-Ambinder 4D hyper-room OOD test).
    Executes exact unit-norm U(1) rotor updates under complete visual occlusion.
    """

    def __init__(
        self,
        spatial_dim: int = 2,
        moduli: Tuple[int, ...] = (5, 7, 11),
        dtype: torch.dtype = torch.float64,
    ) -> None:
        self.spatial_dim = spatial_dim
        self.moduli = moduli
        self.dtype = dtype
        self.n_mod = len(moduli)
        # Complex unit phasors stored as (spatial_dim, n_mod, 2) for (cos, sin)
        self.state = torch.zeros((spatial_dim, self.n_mod, 2), dtype=dtype)
        self.state[..., 0] = 1.0
        self.locked: bool = True  # PNN_LOCKED manifold invariant across rooms & sleep
        self.coords = [0.0] * spatial_dim

    def reset(self) -> None:
        self.state.zero_()
        self.state[..., 0] = 1.0
        self.coords = [0.0] * self.spatial_dim

    def step_velocity(self, delta: List[float] | Tuple[float, ...]) -> Tensor:
        """Exact U(1) rotation along each orthogonal axis (zero norm drift under occlusion)."""
        for d in range(min(self.spatial_dim, len(delta))):
            dx = float(delta[d])
            self.coords[d] += dx
            for m_idx, mod in enumerate(self.moduli):
                ang = (2.0 * math.pi / float(mod)) * dx
                c, s = math.cos(ang), math.sin(ang)
                re = self.state[d, m_idx, 0].item()
                im = self.state[d, m_idx, 1].item()
                self.state[d, m_idx, 0] = re * c - im * s
                self.state[d, m_idx, 1] = re * s + im * c
        return self.state

    def signature(self) -> Tensor:
        return self.state.reshape(-1)

    def max_norm_err(self) -> float:
        norms = torch.sqrt((self.state * self.state).sum(dim=-1))
        return float((norms - 1.0).abs().max().item())

    def snapshot_manifold(self) -> Tensor:
        return self.state.clone()

    def origin_vector(self) -> List[float]:
        """Return displacement vector pointing back toward occluded origin."""
        return [-c for c in self.coords]


BILATERAL_TWIN_NAMES: Tuple[str, ...] = (
    "cerebellar_predictor",
    "ventral_what",
    "dorsal_where",
    "auditory_text_comprehension",
    "vocal_text_production",
    "parietal_numeric_compute",
    "granular_pfc_planner",
    "social_other_tracker",
)


class MarmosetBrain:
    """Cumulative layered mammalian/marmoset brain chassis (Layer 0, 1, 2, or 3)."""

    def __init__(
        self,
        name: str = "Marmoset-A",
        layer: int = 2,
        seed: int = 101,
        spatial_dim: int = 2,
        d_holon: int = 32,
        integrator: Literal["cayley", "baoab"] = "baoab",
        use_glial: bool = True,
        wk_kappa: float = 0.12,
        bilateral_v4: bool = True,
        use_exact_xaxb_warmstart: bool = True,
        harmonic_cognition_v41: bool = True,
        v42_callosum_syndrome: bool = True,
        v44_shtuka_phase_loop: bool = True,
        cortical_scale: float = 1.0,
        n_actions: int = 8,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.name = name
        self.layer = layer
        self.seed = seed
        self.d_holon = d_holon
        self.integrator = integrator
        self.use_glial = use_glial
        self.wk_kappa = float(wk_kappa)
        self.bilateral_v4 = bool(bilateral_v4)
        self.use_exact_xaxb_warmstart = bool(use_exact_xaxb_warmstart) and self.bilateral_v4
        self.harmonic_cognition_v41 = bool(harmonic_cognition_v41) and self.bilateral_v4
        self.v42_callosum_syndrome = bool(v42_callosum_syndrome) and self.bilateral_v4
        self.v44_shtuka_phase_loop = bool(v44_shtuka_phase_loop) and self.bilateral_v4
        self.cortical_scale = max(1.0, float(cortical_scale))
        self.n_actions = int(n_actions)
        self.dtype = dtype

        self.specs: List[GanglionSpec] = [g for g in MARMOSET_GANGLIA if g.layer <= layer]
        self.ganglia: Dict[str, Holosphere] = {}
        self.ganglia_r: Dict[str, Holosphere] = {}
        self.ganglia_l: Dict[str, Holosphere] = {}
        self.spec_map: Dict[str, GanglionSpec] = {}
        self.ganglion_index: Dict[str, int] = {}

        for idx, spec in enumerate(self.specs):
            gamma_g, j_g = murray_chaudhuri_params(spec.hierarchy_h)
            is_bilat = self.bilateral_v4 and (spec.name in BILATERAL_TWIN_NAMES)
            is_v4_su2 = self.bilateral_v4 and (spec.manifold == "su2")
            g_integrator: Literal["cayley", "baoab"] = (
                "cayley" if is_v4_su2 else (integrator if spec.manifold in ("su2", "s2") else "cayley")
            )
            if self.cortical_scale > 1.0:
                # Compact neonatal active core (~454 bilateral spinors) + scaled dormant progenitor pool for mitotic doubling
                n_c = spec.n_content
                n_s = spec.n_status
                target_tot = min(64, int(round((spec.n_content + spec.n_status + spec.n_dormant) * self.cortical_scale)))
                n_d = min(64 - n_c - n_s, max(spec.n_dormant + 8, target_tot - n_c - n_s))
            else:
                n_c, n_s, n_d = spec.n_content, spec.n_status, spec.n_dormant
            cfg = HolosphereConfig(
                name=spec.name,
                manifold=spec.manifold,
                n_content=n_c,
                n_status=n_s,
                n_dormant=n_d,
                sphere_dim=spec.sphere_dim,
                fan_in=6,
                omega=0.35,
                gamma=gamma_g,
                lambda_anc=0.65,
                j_scale=j_g,
                hierarchy_h=spec.hierarchy_h,
                role_tier=spec.role_tier,
                integrator=g_integrator,
                use_glial_projection=use_glial,
                wk_kappa=float(wk_kappa),
                subunit_diwd=is_v4_su2,
                use_demodulated_fiber=is_v4_su2,
                d_fork=(5.0 / 64.0) if (is_bilat and spec.manifold == "su2") else 0.0,
                prime_arch_gain=0.06 if (is_bilat and spec.manifold == "su2") else 0.0,
                g_winfree=0.04 if (is_bilat and spec.manifold == "su2") else 0.0,
                g_bac=0.18 if (is_bilat and spec.manifold == "su2") else 0.0,
                dm_gain=0.04 if is_v4_su2 else 0.0,
                phi4_kappa=0.15 if is_v4_su2 else 0.0,
                open_throat_v41=(self.harmonic_cognition_v41 and is_v4_su2),
                track_clifford_orthants=(self.v42_callosum_syndrome and is_v4_su2),
                dtype=dtype,
            )
            g_main = Holosphere(config=cfg, seed=seed * 31 + idx)
            self.ganglia[spec.name] = g_main
            self.spec_map[spec.name] = spec
            self.ganglion_index[spec.name] = idx

            if is_bilat:
                # Left hemisphere H_L aliases self.ganglia[name] (preserves len(self.ganglia) == 4/7/12/14)
                self.ganglia_l[spec.name] = g_main
                # Right hemisphere H_R twin: unforked possibility gauge (d_R=0.0, 2-8 Hz theta)
                cfg_r = HolosphereConfig(
                    name=f"{spec.name}_r",
                    manifold=spec.manifold,
                    n_content=n_c,
                    n_status=n_s,
                    n_dormant=n_d,
                    sphere_dim=spec.sphere_dim,
                    fan_in=6,
                    omega=0.35 * 0.25,
                    gamma=gamma_g * 0.45,
                    lambda_anc=0.65,
                    j_scale=j_g,
                    hierarchy_h=spec.hierarchy_h,
                    role_tier=spec.role_tier,
                    integrator=g_integrator,
                    use_glial_projection=use_glial,
                    wk_kappa=float(wk_kappa),
                    subunit_diwd=is_v4_su2,
                    use_demodulated_fiber=is_v4_su2,
                    d_fork=0.0,
                    prime_arch_gain=0.06 if spec.manifold == "su2" else 0.0,
                    g_winfree=0.04 if spec.manifold == "su2" else 0.0,
                    g_bac=0.22 if spec.manifold == "su2" else 0.0,
                    dm_gain=0.04 if is_v4_su2 else 0.0,
                    phi4_kappa=0.15 if is_v4_su2 else 0.0,
                    open_throat_v41=(self.harmonic_cognition_v41 and is_v4_su2),
                    track_clifford_orthants=(self.v42_callosum_syndrome and is_v4_su2),
                    dtype=dtype,
                )
                self.ganglia_r[spec.name] = Holosphere(config=cfg_r, seed=seed * 97 + idx + 19)

        self.wave_bus = HolographicWaveBus(n_blocks=512, n_ganglia=len(self.specs), k_active=4, dtype=dtype)
        self._wave_roles: Dict[str, Tensor] = self.wave_bus.make_role_codebook(
            [s.name for s in self.specs], seed=seed + 71
        )
        self.last_wave_samples: List[float] = [0.0] * 64
        self.last_wave_energy: float = 0.0
        self.drives = HomeostaticDrives()
        self.neuromod = NeuromodulatorQuadrant()
        self.opal = OpALStarGate(n_actions=self.n_actions)
        self.torus = ToroidalGridAttractor(spatial_dim=spatial_dim)

        # Cumulative Holon hubs (one per ring layer)
        self.holons: Dict[str, Holon] = {}
        sub_h = Holon(name="SubcorticalHolon", d_k=d_holon, d_out=d_holon, use_flint_context=self.bilateral_v4)
        sub_h.attach_tap("sensory_colliculus", d_holon)
        sub_h.attach_tap("basal_action_gate", d_holon)
        self.holons["SubcorticalHolon"] = sub_h

        if layer >= 1:
            hip_h = Holon(name="HippocampalHolon", d_k=d_holon, d_out=d_holon, use_flint_context=self.bilateral_v4)
            hip_h.attach_tap("ventral_what", d_holon)
            hip_h.attach_tap("dorsal_where", d_holon)
            if layer >= 3:
                hip_h.attach_tap("visual_v1_binocular", d_holon)
            self.holons["HippocampalHolon"] = hip_h

        self.vision: BinocularS2VisualCortex | None = (
            BinocularS2VisualCortex(seed=seed * 37, multi_peak_collapse=self.bilateral_v4)
            if layer >= 3
            else None
        )
        self.last_visual_disparity: float = 0.0
        self.last_visual_glial_l: float = 0.0
        self.last_visual_glial_r: float = 0.0
        self.last_visual_acc: float = 0.0
        self.last_eye_l_b64: str = ""
        self.last_eye_r_b64: str = ""
        self._last_eye_l_t: Tensor | None = None
        self._last_eye_r_t: Tensor | None = None
        self.last_visual_probs: Dict[str, float] = {}
        self._vis_hits: int = 0
        self._vis_att: int = 0

        if layer >= 2:
            lex_h = Holon(name="LexicalSemanticHolon", d_k=d_holon, d_out=d_holon, use_flint_context=self.bilateral_v4)
            lex_h.attach_tap("auditory_text_comprehension", d_holon)
            lex_h.attach_tap("vocal_text_production", d_holon)
            lex_h.attach_tap("social_other_tracker", d_holon)
            self.holons["LexicalSemanticHolon"] = lex_h

        primary_holon = self.holons.get("LexicalSemanticHolon") or self.holons.get("HippocampalHolon") or sub_h
        self.sleep = HomeostaticSleepController(holon=primary_holon, p_thresh=0.65, n_ganglia=len(self.specs))

        # Temporal seating: executive event-boundary detector & immutable EvidenceLedger (0 B L2 overhead)
        self.boundary_detector = ExecutiveEventBoundaryDetector(tau_boundary=0.86, delta_drop=0.12)
        self.evidence_ledger = EvidenceLedger()
        self.last_boundary_stamp: EventBoundaryStamp | None = None

        # Live telemetry trackers for Observatory
        self.last_firing: Dict[str, float] = {s.name: 0.1 for s in self.specs}
        self.last_trn_winners: List[str] = []
        self.last_da_rpe: float = 0.0
        self.last_speech: str = ""
        self.last_phase: str = "ENCODE"
        self.last_order_r: float = 0.5
        self.last_vigilance: float = 1.0
        self.last_src_tag: str = "SELF_PERCEPT"
        self.partner_reliability: float = 0.85
        self.human_reliability: float = 0.80
        self.mean_glial_tension: float = 0.0
        self.glial_baseline: float = 0.0
        self.glial_mad: float = 0.015
        self.glial_ood_score: float = 0.0
        self.glial_spike_active: bool = False
        self.glial_emergency_bypasses: int = 0
        self._mild_ood_streak: int = 0
        self._glial_init: bool = False
        self.last_sheaf_energy: float = 0.0
        self.last_sheaf_outlier: str = "NONE"
        self.last_sheaf_temp_scale: float = 1.0
        self.hemispheres: DualHemisphereController | BilateralCallosalBridge = (
            BilateralCallosalBridge(
                n_slots=34,
                degree=3,
                use_harmonic_chords=self.harmonic_cognition_v41,
                use_16d_syndrome=self.v42_callosum_syndrome,
                seed=seed + 2026,
                dtype=dtype,
            )
            if self.bilateral_v4
            else DualHemisphereController()
        )
        self.cavity_ledger: CavityEnergyLedger | None = (
            CavityEnergyLedger(e_active=1.0) if self.harmonic_cognition_v41 else None
        )
        self.dmn_cavity: DefaultModeCavity | None = (
            DefaultModeCavity(n_sites=16, dtype=torch.float64) if self.harmonic_cognition_v41 else None
        )
        if self.harmonic_cognition_v41:
            self.wave_bus.clock.vernier_pll = AdaptiveVernierPLL()
        self.callosal_bridge: BilateralCallosalBridge | None = (
            self.hemispheres if isinstance(self.hemispheres, BilateralCallosalBridge) else None
        )
        self.xaxb_pool: CoupledExactXAXBPool | None = (
            CoupledExactXAXBPool() if self.use_exact_xaxb_warmstart else None
        )
        self.resonator_2qcfa = Resonator2QCFA(dtype=dtype) if self.bilateral_v4 else None
        self.g3f_trace = G3FWaveTraceBuffer() if self.bilateral_v4 else None
        self.btsp_trace = NeocorticalBTSPTrace(n_pre=d_holon) if self.bilateral_v4 else None
        self.genesis_filter_r: GenesisBipolarLeadLagFilter | None = (
            GenesisBipolarLeadLagFilter(n_channels=16, eta=0.5, omega0=1.0, dt=0.1, dtype=dtype)
            if self.v44_shtuka_phase_loop
            else None
        )
        self.genesis_filter_l: GenesisBipolarLeadLagFilter | None = (
            GenesisBipolarLeadLagFilter(n_channels=16, eta=2.0, omega0=1.0, dt=0.1, dtype=dtype)
            if self.v44_shtuka_phase_loop
            else None
        )
        self.shtuka_tracker: JetFiltrationShtukaTracker | None = (
            JetFiltrationShtukaTracker(max_depth=3) if self.v44_shtuka_phase_loop else None
        )
        self.last_md_context: Tensor = torch.zeros((16,), dtype=dtype)
        self.last_p_abstain: float = 0.0
        self.last_sc_popout: bool = False

        # Layer-0 verification convenience
        self.position: List[float] = [0.0] * spatial_dim

    @property
    def active_core_bytes(self) -> int:
        total = (
            self.wave_bus.fast_bus_bytes
            + self.sleep.astro.nbytes
            + self.sleep.astro.metaplasticity_nbytes
            + self.neuromod.nbytes
        )
        for g in self.ganglia.values():
            total += g.core_bytes
        for g_r in self.ganglia_r.values():
            total += g_r.core_bytes
        if self.callosal_bridge is not None:
            total += self.callosal_bridge.nbytes
        if self.xaxb_pool is not None:
            total += self.xaxb_pool.nbytes
        if self.resonator_2qcfa is not None:
            total += self.resonator_2qcfa.state_bytes
        if self.g3f_trace is not None:
            total += self.g3f_trace.nbytes
        if self.btsp_trace is not None:
            total += self.btsp_trace.nbytes
        if self.genesis_filter_r is not None:
            total += self.genesis_filter_r.nbytes
        if self.genesis_filter_l is not None:
            total += self.genesis_filter_l.nbytes
        if self.shtuka_tracker is not None:
            total += self.shtuka_tracker.nbytes
        for h in self.holons.values():
            for ch in h.channels:
                total += ch.weight.numel() * 2  # packed FP16 active footprint estimate
        if self.vision is not None:
            total += self.vision.core_bytes
        return total

    def observe_binocular_eyes(
        self,
        eye_l: Tensor,
        eye_r: Tensor,
        gt_present: Dict[str, float] | None = None,
        learn_readout: bool = True,
        gt_offsets: Dict[str, Tuple[float, float]] | None = None,
        door_is_blue: float | None = None,
        door_is_locked: float | None = None,
        switch_is_locked: float | None = None,
        width: float = 16.0,
        height: float = 12.0,
    ) -> Dict[str, object]:
        """Process Left & Right 24x24 RGB eyes through binocular S^2 Kadanoff V1 cortex."""
        if self.vision is None:
            return {
                "disparity": 0.0,
                "v1_l_sal": 0.0,
                "v1_r_sal": 0.0,
                "ventral_sal": 0.0,
                "dorsal_sal": 0.0,
                "vis_acc": 0.0,
                "pixel_vis_objs": [],
                "pixel_partner_pos": None,
            }
        with torch.no_grad():
            out = self.vision(eye_l.unsqueeze(0), eye_r.unsqueeze(0))
            s1_l: Tensor = out["s1_l"]  # type: ignore[assignment]
            s1_r: Tensor = out["s1_r"]  # type: ignore[assignment]
            disp = float(out["disparity"].mean().item())  # type: ignore[union-attr]
            gl = float(out["glial_l"].item()) if isinstance(out["glial_l"], Tensor) else float(out["glial_l"])  # type: ignore[arg-type]
            gr = float(out["glial_r"].item()) if isinstance(out["glial_r"], Tensor) else float(out["glial_r"])  # type: ignore[arg-type]
            feat: Tensor = out["feat"]  # type: ignore[assignment]
            dorsal_xy_feat: Tensor = out["dorsal_xy_feat"]  # type: ignore[assignment]
            probs = torch.sigmoid(out["logits"].reshape(-1))  # type: ignore[union-attr]

            # Anchor visual_v1_left & visual_v1_right directly onto pooled S^2 eye spins
            for g_name, s_eye in (("visual_v1_left", s1_l), ("visual_v1_right", s1_r)):
                g = self.ganglia.get(g_name)
                if g is not None:
                    # s_eye is BC3HW (B, C, 3, H, W) -> average over channels C -> (3, H, W) -> (H*W, 3)
                    flat_s = s_eye[0].mean(dim=0).permute(1, 2, 0).reshape(-1, 3).to(dtype=g.last_anchor.dtype)
                    n_tot = g.last_anchor.shape[0]
                    reps = (n_tot + flat_s.shape[0] - 1) // flat_s.shape[0]
                    tiled = flat_s.repeat(reps, 1)[:n_tot]
                    tiled = tiled / tiled.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                    g.last_anchor.copy_(tiled.detach())

            pixel_objs, pixel_partner = self.vision.decode_pixel_percepts(
                out,
                self.position,
                width=width,
                height=height,
            )
            self.last_visual_disparity = disp
            self.last_visual_glial_l = gl
            self.last_visual_glial_r = gr
            self._last_eye_l_t = eye_l.detach()
            self._last_eye_r_t = eye_r.detach()
            self.last_eye_l_b64 = ""
            self.last_eye_r_b64 = ""
            self.last_visual_probs = {
                cls: round(float(probs[i].item()), 3) for i, cls in enumerate(VISION_CLASSES)
            }

            if gt_present is not None:
                gt_vec = torch.tensor([float(gt_present.get(c, 0.0)) for c in VISION_CLASSES], dtype=probs.dtype)
                pred_bin = (probs >= 0.5).to(dtype=probs.dtype)
                step_acc = float((pred_bin == (gt_vec >= 0.5).to(dtype=probs.dtype)).float().mean().item())
                self._vis_hits += int((pred_bin == (gt_vec >= 0.5).to(dtype=probs.dtype)).sum().item())
                self._vis_att += len(VISION_CLASSES)
                self.last_visual_acc = (0.90 * self.last_visual_acc + 0.10 * step_acc) if self._vis_att > len(VISION_CLASSES) else step_acc
                if learn_readout:
                    self.vision.online_visual_update(
                        feat,
                        gt_vec,
                        lr=0.06,
                        dorsal_xy_feat=dorsal_xy_feat,
                        gt_offsets=gt_offsets,
                        door_is_blue=door_is_blue,
                        door_is_locked=door_is_locked,
                        switch_is_locked=switch_is_locked,
                    )

            max_p = float(probs.max().item())
            return {
                "disparity": disp,
                "v1_l_sal": max(0.20, min(0.98, 0.35 + 0.45 * gl)),
                "v1_r_sal": max(0.20, min(0.98, 0.35 + 0.45 * gr)),
                "ventral_sal": max(0.25, min(0.98, 0.35 + 0.55 * max_p)),
                "dorsal_sal": max(0.25, min(0.98, 0.35 + 0.90 * disp)),
                "vis_acc": self.last_visual_acc,
                "pixel_vis_objs": pixel_objs,
                "pixel_partner_pos": pixel_partner,
            }

    def _get_eye_b64(self, side: str) -> str:
        if side == "l":
            if not self.last_eye_l_b64 and self._last_eye_l_t is not None:
                self.last_eye_l_b64 = encode_rgb_b64(self._last_eye_l_t)
            return self.last_eye_l_b64
        if not self.last_eye_r_b64 and self._last_eye_r_t is not None:
            self.last_eye_r_b64 = encode_rgb_b64(self._last_eye_r_t)
        return self.last_eye_r_b64

    def allowed_direct_edge(self, src_name: str, dst_name: str) -> bool:
        """Bow-Tie connectome law: zero dense O(G^2) periphery-to-periphery shortcuts."""
        s = self.spec_map[src_name]
        d = self.spec_map[dst_name]
        if s.role_tier == "periphery" and d.role_tier == "periphery":
            return False
        return True

    def update_glial_sensor(self, mean_tens: float) -> float:
        """Stateless emergency override on calm Glial EMA baseline (zero post-trap hangover).

        Extreme OOD spikes bypass baseline/MAD updates completely so subsequent calm ticks
        immediately register near-zero OOD score instead of dragging a poisoned baseline.
        """
        val = float(mean_tens)
        self.mean_glial_tension = val
        if not self._glial_init:
            self.glial_baseline = val
            self.glial_mad = 0.015
            self.glial_ood_score = 0.0
            self.glial_spike_active = False
            self._mild_ood_streak = 0
            self._glial_init = True
            return 0.0
        dev = abs(val - self.glial_baseline)
        spike_thresh = max(0.075, 3.5 * max(0.008, self.glial_mad))
        mild_thresh = max(0.030, 1.75 * max(0.008, self.glial_mad))
        if dev > spike_thresh:
            # Stateless bypass: keep calm baseline & MAD strictly untouched
            self.glial_spike_active = True
            self.glial_emergency_bypasses += 1
            self.glial_ood_score = dev
        else:
            self.glial_spike_active = False
            self.glial_baseline = 0.95 * self.glial_baseline + 0.05 * val
            self.glial_mad = 0.95 * self.glial_mad + 0.05 * dev
            if dev > mild_thresh:
                self._mild_ood_streak += 1
                self.glial_ood_score = dev if self._mild_ood_streak >= 2 else 0.5 * dev
            else:
                self._mild_ood_streak = 0
                self.glial_ood_score = dev
        return self.glial_ood_score

    def sln_between(self, src_name: str, dst_name: str) -> float:
        return sln_weight(self.spec_map[src_name].hierarchy_h, self.spec_map[dst_name].hierarchy_h)

    def step_brain(
        self,
        saliences: Dict[str, float] | None = None,
        velocity: List[float] | None = None,
        wm_hold: float | None = None,
    ) -> Dict[str, object]:
        """Advance all ganglia, toroidal grid, wave bus, and A1R adenosine coupling by 1 tick."""
        if velocity is not None:
            self.torus.step_velocity(velocity)
            for i in range(min(len(self.position), len(velocity))):
                self.position[i] += float(velocity[i])

        sal = saliences or {s.name: 0.25 for s in self.specs}
        winners, gains = self.wave_bus.trn_gate(sal)
        self.last_trn_winners = winners

        # Real bidirectional corpus-callosum anchor coupling
        use_xaxb = self.use_exact_xaxb_warmstart and (self.xaxb_pool is not None) and bool(self.ganglia_r)
        sc_alert_now = float(max(0.0, min(1.0, sal.get("sensory_colliculus", 0.0) - 0.5)))
        if (not use_xaxb) and self.callosal_bridge is not None and self.ganglia_r:
            for twin_name, g_r in self.ganglia_r.items():
                g_l = self.ganglia_l.get(twin_name)
                if g_l is not None:
                    self.callosal_bridge.couple_pair(g_l, g_r, dt=g_l.cfg.dt, sc_alert=sc_alert_now)
        elif (not use_xaxb) and "granular_pfc_planner" in self.ganglia and "social_other_tracker" in self.ganglia:
            self.hemispheres.couple_hemispheres(
                self.ganglia["granular_pfc_planner"],
                self.ganglia["social_other_tracker"],
            )

        # Run lightweight single damped update per ganglion modulated by late-Wake A1R adenosine
        # and optional Gao (2020) task-adaptive timescale stretching on rich_club_core ganglia
        # Strictly torch.no_grad(): live closed-loop stepping must NEVER chain autograd graphs.
        ne_now = self.neuromod.ne
        ach_now = self.neuromod.ach
        if ne_now > 0.55:
            self.wave_bus.flush_slow_on_ne(ne_now)
        prev_was_b = bool(self.last_boundary_stamp and self.last_boundary_stamp.is_boundary)
        tens_acc = 0.0
        with torch.no_grad():
            for idx, spec in enumerate(self.specs):
                g = self.ganglia[spec.name]
                j_mult, gamma_mult = self.sleep.astro.a1r_modulation(idx)
                if spec.name == "granular_pfc_planner" and ne_now > 0.55:
                    gamma_mult *= (1.0 + 1.25 * ne_now)
                s_val = float(sal.get(spec.name, 0.15))
                if use_xaxb and spec.name in self.ganglia_r and self.xaxb_pool is not None:
                    gr_twin = self.ganglia_r[spec.name]
                    g_l_val = (
                        float(g.dynamic_gamma(wm_hold, a1r_gamma_mult=gamma_mult).item())
                        if (wm_hold is not None and spec.role_tier == "rich_club_core")
                        else (g.cfg.gamma * gamma_mult)
                    )
                    self.xaxb_pool.step_coupled_ganglia(
                        spec.name,
                        g,
                        gr_twin,
                        bridge=self.callosal_bridge,
                        gamma_l=g_l_val,
                        gamma_r=gr_twin.cfg.gamma * gamma_mult,
                        j_mult=j_mult,
                        sc_alert=sc_alert_now,
                        sc_popout=(self.last_sc_popout and spec.name == "sensory_colliculus"),
                        is_reset=(ne_now > 0.55 or prev_was_b),
                    )
                    if gr_twin.cfg.subunit_diwd and gr_twin.cfg.manifold == "su2":
                        gr_twin.last_collapse = gr_twin.hazard_halter.evaluate(
                            gr_twin.state, active_mask=gr_twin.active_mask, serotonin_5ht=self.neuromod.serotonin
                        )
                else:
                    if g.cp_state != "PNN_LOCKED":
                        if wm_hold is not None and spec.role_tier == "rich_club_core":
                            gamma_val: float = float(g.dynamic_gamma(wm_hold, a1r_gamma_mult=gamma_mult).item())
                        else:
                            gamma_val = g.cfg.gamma * gamma_mult
                        v_in = g.velocity if (g.cfg.integrator == "baoab" and g.cfg.manifold in ("su2", "s2")) else None
                        next_s, _ = g.step(
                            state=g.state,
                            anchor=g.last_anchor,
                            gamma_override=gamma_val,
                            j_scale=j_mult,
                            velocity=v_in,
                            sc_popout=(self.last_sc_popout and spec.name == "sensory_colliculus"),
                        )
                        g.state.copy_(next_s.detach())
                        if v_in is not None and g._last_step_velocity is not None:
                            g._last_step_velocity = g._last_step_velocity.detach()
                            g.velocity.copy_(g._last_step_velocity)
                    if self.bilateral_v4 and spec.name in self.ganglia_r:
                        gr_twin = self.ganglia_r[spec.name]
                        if gr_twin.cp_state != "PNN_LOCKED":
                            gr_next, _ = gr_twin.step(
                                state=gr_twin.state,
                                anchor=gr_twin.last_anchor,
                                gamma_override=gr_twin.cfg.gamma * gamma_mult,
                                j_scale=j_mult,
                            )
                            gr_twin.state.copy_(gr_next.detach())
                            if gr_twin.cfg.subunit_diwd and gr_twin.cfg.manifold == "su2":
                                gr_twin.last_collapse = gr_twin.hazard_halter.evaluate(
                                    gr_twin.state, active_mask=gr_twin.active_mask, serotonin_5ht=self.neuromod.serotonin
                                )
                if self.bilateral_v4 and g.cfg.subunit_diwd and g.cfg.manifold == "su2":
                    g.last_collapse = g.hazard_halter.evaluate(
                        g.state, active_mask=g.active_mask, serotonin_5ht=self.neuromod.serotonin
                    )
                tens_acc += g.last_glial_tension
                # Combine TRN winner gain + salience for visual firing intensity in [0.05, 1.0]
                boost = 0.45 if spec.name in winners else 0.0
                fire = max(0.05, min(1.0, 0.25 + 0.55 * s_val + boost * min(1.0, gains.get(spec.name, 0.5))))
                self.last_firing[spec.name] = fire

            # Two-sided Glial Tension OOD/contradiction sensor with stateless spike bypass
            mean_tens = tens_acc / float(max(1, len(self.specs)))
            if self.harmonic_cognition_v41 and self.callosal_bridge is not None:
                mean_tens += 0.25 * self.callosal_bridge.last_e_dissonance
            self.update_glial_sensor(mean_tens)

            # Sprint Q8: Concentric nested-shell coherent Cayley Rabi coupling + AHP recirculation
            if self.harmonic_cognition_v41:
                g_in = self.ganglia.get("basal_action_gate")
                g_mid = self.ganglia.get("ventral_what")
                g_out = self.ganglia.get("social_other_tracker")
                if g_in is not None and g_mid is not None and g_out is not None:
                    n_s = min(g_in.state.shape[0], g_mid.state.shape[0], g_out.state.shape[0])
                    pi_n, pm_n, po_n = cayley_rabi_3shell_step(
                        g_in.state[:n_s], g_mid.state[:n_s], g_out.state[:n_s], tau=0.08
                    )
                    e_pre = float(((pi_n * pi_n).sum() + (pm_n * pm_n).sum() + (po_n * po_n).sum()).item())
                    phi_cap = 0.96 if self.harmonic_cognition_v41 else 1.0

                    def _cap_throat_zero_sfu(p_t: Tensor) -> Tensor:
                        for _ in range(2):
                            r2 = (p_t * p_t).sum(dim=-1, keepdim=True).clamp_min(1e-6)
                            sc = torch.where(
                                r2 > phi_cap,
                                (r2 + 3.0 * phi_cap) / (3.0 * r2 + phi_cap),
                                torch.ones_like(r2),
                            )
                            p_t = p_t * sc
                        return p_t

                    pi_n = _cap_throat_zero_sfu(pi_n)
                    pm_n = _cap_throat_zero_sfu(pm_n)
                    po_n = _cap_throat_zero_sfu(po_n)
                    e_post = float(((pi_n * pi_n).sum() + (pm_n * pm_n).sum() + (po_n * po_n).sum()).item())
                    g_in.state[:n_s].copy_(pi_n.detach())
                    g_mid.state[:n_s].copy_(pm_n.detach())
                    g_out.state[:n_s].copy_(po_n.detach())
                    if self.cavity_ledger is not None:
                        self.cavity_ledger.e_active = e_post
                        self.cavity_ledger.e_damped += max(0.0, e_pre - e_post)
                for g_ahp in self.ganglia.values():
                    if g_ahp.cfg.open_throat_v41 and g_ahp.cfg.manifold == "su2":
                        g_ahp.trigger_ahp_recirculation(bool(g_ahp.last_collapse.get("q_acc", 0.0) > 0.75))
                if self.dmn_cavity is not None and max(sal.values(), default=0.0) <= 0.05:
                    self.sleep.step_quiet_default_mode(
                        self.dmn_cavity,
                        torch.zeros(16, dtype=torch.float64),
                        torch.full((16,), 0.25, dtype=torch.float64),
                        tap_name="dorsal_where",
                    )

            # Sprint Q9: live {+1,-1}^4 Clifford-torus occupancy tracking
            if self.v42_callosum_syndrome:
                dom_mode = "LOGIC" if getattr(self.hemispheres, "dominant", "BALANCED") == "LOGIC" else "CREATIVE"
                self.wave_bus.clifford_tracker.step_torus(steps=1, mode=dom_mode)

            # Baldassano (2017) executive event-boundary monitoring stamped with RNS wave phase
            exec_name = "granular_pfc_planner" if "granular_pfc_planner" in self.ganglia else "trn_thalamic_gate"
            exec_g = self.ganglia[exec_name]
            self.last_boundary_stamp = self.boundary_detector.observe(
                exec_g.state,
                self.wave_bus.clock,
                manifold=exec_g.cfg.manifold,
                curvature_c=exec_g.cfg.curvature_c,
            )
            if self.bilateral_v4:
                is_b = bool(self.last_boundary_stamp and self.last_boundary_stamp.is_boundary)
                cue_v = exec_g.state.detach().reshape(-1)
                for h_obj in self.holons.values():
                    h_obj.on_event_boundary(is_b, cue_vec=cue_v if is_b else None)
                if self.g3f_trace is not None:
                    drv = self.wave_bus.field_fast.detach()[:10, 0].to(dtype=torch.float32, device="cpu")
                    self.g3f_trace.step(0, drv)
                if is_b and self.shtuka_tracker is not None:
                    self.shtuka_tracker.record_birth_leg(1)

            # Advance real SU(2)^(M/2) GHRR HolographicWaveBus cycle (ENCODE winners / RETRIEVE Holon)
            encode_packets: Dict[str, Tensor] = {}
            for w_name in winners:
                g_w = self.ganglia.get(w_name)
                if g_w is None:
                    continue
                role = self._wave_roles[w_name].to(device=g_w.state.device, dtype=self.dtype)
                fire_w = float(max(0.05, min(1.0, self.last_firing.get(w_name, 0.25))))
                if self.bilateral_v4 and g_w.cfg.manifold == "su2":
                    # FramePacket spectral routing across ALL 512 SU(2) blocks (zero single-vector collapse!)
                    fp = g_w.frame_readout(g_w.state.detach().to(dtype=self.dtype))
                    canon = fp.canonical_states  # (N_c, 4) preserving sub-unit Phi_i & chirality
                    n_c = canon.shape[0]
                    spec_idx = (torch.arange(self.wave_bus.n_blocks, device=canon.device) * 7) % n_c
                    q_spec = canon[spec_idx]
                    pkt = quat_mul(role, q_spec)
                    encode_packets[w_name] = pkt * fire_w
                elif self.bilateral_v4 and g_w.cfg.manifold == "h3":
                    st_h = g_w.state.detach().to(dtype=self.dtype)
                    q_frame = poincare_to_su2_cayley(st_h.mean(dim=0), c=g_w.cfg.curvature_c)
                    canon_h = canonicalize_h3_two_sided(st_h, q_frame=q_frame, c=g_w.cfg.curvature_c)
                    n_c = canon_h.shape[0]
                    spec_idx = (torch.arange(self.wave_bus.n_blocks, device=canon_h.device) * 7) % n_c
                    q_spec = canon_h[spec_idx]
                    pkt = quat_mul(role, q_spec)
                    encode_packets[w_name] = pkt * fire_w
                else:
                    st_mean = g_w.state.detach().to(dtype=self.dtype).mean(dim=0)
                    if g_w.cfg.manifold == "h3":
                        q_val = poincare_to_su2_cayley(st_mean, c=g_w.cfg.curvature_c)
                    elif g_w.cfg.manifold == "s2":
                        q_val = torch.cat([st_mean.new_zeros(1), st_mean], dim=-1)
                    elif st_mean.shape[-1] == 8:
                        # Parietal S^7 (8D) -> fold pair of unit quaternions into SU(2) (4D)
                        q_val = quat_mul(st_mean[:4], st_mean[4:8])
                    else:
                        q_val = st_mean[:4] if st_mean.shape[-1] >= 4 else torch.nn.functional.pad(st_mean, (0, 4 - st_mean.shape[-1]))
                    q_unit = q_val / q_val.norm().clamp_min(1e-8)
                    # Bind mean ganglion state with its unitary role basis across all M/2=512 blocks
                    pkt = quat_mul(role, q_unit.unsqueeze(0).expand_as(role))
                    encode_packets[w_name] = pkt * fire_w

            holon_pkt: Tensor | None = None
            primary_h = self.holons.get("LexicalSemanticHolon") or self.holons.get("HippocampalHolon") or self.holons.get("SubcorticalHolon")
            if primary_h is not None and primary_h.channels:
                w0 = primary_h.channels[0].weight.detach().to(dtype=self.dtype)
                w_norm = float(w0.norm().item())
                if w_norm > 1e-6:
                    flat = w0.reshape(-1)
                    n_need = self.wave_bus.n_blocks * 4
                    reps = (n_need + flat.numel() - 1) // flat.numel()
                    raw_h = flat.repeat(reps)[:n_need].view(self.wave_bus.n_blocks, 4)
                    holon_pkt = (raw_h / raw_h.norm(dim=-1, keepdim=True).clamp_min(1e-8)) * min(0.5, 0.08 * w_norm)

            wb_stats = self.wave_bus.step_cycle(
                encode_packets=encode_packets,
                holon_retrieve_packet=holon_pkt,
                saliences=sal,
                ganglion_indices=self.ganglion_index,
                precomputed_winners=(winners, gains),
                ach_level=ach_now,
            )
            prev_wave_energy = self.last_wave_energy
            self.last_phase = wb_stats.phase
            self.last_order_r = wb_stats.order_parameter_r
            self.last_wave_energy = wb_stats.bus_energy
            self.wave_bus.prime_detector.observe_score(
                float(self.last_wave_energy) - float(prev_wave_energy),
                step=int(self.wave_bus.clock.step_count),
                eval_every=16,
            )
            # Real WaveBus RETRIEVE read-back: unbind field_fast into active ganglion anchors
            if self.last_phase == "RETRIEVE" and self.last_wave_energy > 1e-6:
                ff = self.wave_bus.field_fast.detach().to(dtype=self.dtype)
                if self.bilateral_v4:
                    # MD 16-D context bottleneck from TRN + interoceptive drives (0 MLPs/LayerNorm)
                    trn_g = self.ganglia.get("trn_thalamic_gate")
                    if trn_g is not None:
                        flat_trn = trn_g.state.detach().to(dtype=self.dtype).reshape(-1)
                        n_t = min(16, flat_trn.numel())
                        self.last_md_context.zero_()
                        self.last_md_context[:n_t] = flat_trn[:n_t]
                    l6b_orexin = 1.0 if self.sleep.mode == "WAKE" else (0.0 if self.sleep.mode == "NREM" else 0.35)
                    if self.sleep.mode == "NREM" and self.shtuka_tracker is not None:
                        self.shtuka_tracker.balance_consolidation_legs()
                    ping_gamma = 0.5 + 0.5 * max(0.0, min(1.0, self.last_order_r))
                    g_eph = self.sleep.astro.ephaptic_gain(self.sleep.mode, ne_now)
                    r_core = abrikosov_vortex_core(self.wave_bus.clock.slow_phase, n_blocks=self.wave_bus.n_blocks)
                    # Strip harmonic overtones across 8 frequency bands via exact Mobius resolvent (I + T_div)^{-1}
                    band_norms = ff.view(8, -1, 4).norm(dim=-1).mean(dim=-1)
                    stripped = mobius_strip_harmonics(band_norms)
                    band_scale = (stripped.abs() / band_norms.clamp_min(1e-6)).clamp(0.25, 2.0)
                    ff_mod = (ff.view(8, -1, 4) * band_scale.view(8, 1, 1)).reshape_as(ff)
                    p_abs_vals: List[float] = []
                    for g_name, g_r in self.ganglia.items():
                        if g_r.cp_state == "PNN_LOCKED" or g_name in ("visual_v1_left", "visual_v1_right"):
                            continue
                        role_r = self._wave_roles.get(g_name)
                        if role_r is None:
                            continue
                        unbound_all = quat_mul(quat_conj(role_r.to(device=ff_mod.device, dtype=self.dtype)), ff_mod)
                        # Sample away from vortex core r_0 for London/Meissner screened field
                        end_idx = (r_core + 64) % self.wave_bus.n_blocks
                        if r_core < end_idx:
                            apical_q = unbound_all[r_core:end_idx].mean(dim=0)
                        else:
                            apical_q = torch.cat([unbound_all[r_core:], unbound_all[:end_idx]], dim=0).mean(dim=0)
                        if g_r.cfg.manifold == "su2":
                            anc = g_r.last_anchor
                            basal_e = (anc * anc).sum(dim=-1, keepdim=True)
                            ap_t = apical_q.unsqueeze(0).expand_as(anc).to(device=anc.device, dtype=anc.dtype)
                            # Orthogonal distractor component screened by London/Meissner factor
                            proj_coeff = (ap_t * anc).sum(dim=-1, keepdim=True) / basal_e.clamp_min(1e-6)
                            ap_perp = ap_t - proj_coeff * anc
                            perp_sq = (ap_perp * ap_perp).sum(dim=-1, keepdim=True)
                            s_meiss = meissner_screen_factor(
                                perp_sq,
                                r_sync=g_r.last_collapse.get("r_sync", self.last_order_r),
                                phi_bar=g_r.last_collapse.get("phi_mean", 1.0),
                                d_eff=g_r.cfg.d_fork / (1.0 + g_r.gaba_b_shunt),
                            )
                            ap_screened = proj_coeff * anc + s_meiss * ap_perp
                            bac_delta = l5_bac_bilinear_couple(
                                anc, ap_screened, l6b_orexin=l6b_orexin, ping_gamma=ping_gamma * g_eph
                            )
                            # Depth-2 semidirect Lie clamping (theta_max <= pi/2 < pi)
                            bac_vec = jia_clamp_cayley_vec(bac_delta[..., 1:4])
                            bac_eff = torch.cat([bac_delta[..., :1], bac_vec], dim=-1)
                            new_anc = 0.92 * anc + 0.08 * (anc + 0.15 * bac_eff)
                            phi_na_raw = (new_anc * new_anc).sum(dim=-1, keepdim=True).clamp_min(1e-8)
                            if g_r.cfg.subunit_diwd:
                                phi_cap_a = 0.96 if g_r.cfg.open_throat_v41 else 1.0
                                new_anc = torch.where(
                                    phi_na_raw > phi_cap_a,
                                    new_anc * ((phi_cap_a / phi_na_raw).sqrt()),
                                    torch.where(phi_na_raw < 0.04, new_anc * ((0.04 / phi_na_raw).sqrt()), new_anc),
                                )
                            else:
                                new_anc = new_anc / phi_na_raw.sqrt()
                            g_r.last_anchor.copy_(new_anc.detach())
                            p_abs_vals.append(float(g_r.last_collapse.get("p_abstain", 0.0)))
                        elif g_r.cfg.manifold == "s2":
                            vec_r = apical_q[1:]
                            v_norm = float(vec_r.norm().item())
                            if v_norm > 1e-6:
                                u_vec = (vec_r / v_norm).to(device=g_r.last_anchor.device, dtype=g_r.last_anchor.dtype)
                                blended = 0.94 * g_r.last_anchor + 0.06 * u_vec.unsqueeze(0)
                                g_r.last_anchor.copy_((blended / blended.norm(dim=-1, keepdim=True).clamp_min(1e-8)).detach())
                        elif g_r.cfg.manifold == "sd" and g_r.cfg.state_dim == 8:
                            # Parietal S^7 read-back using quaternion pair projection + tangent retraction
                            ap_8 = torch.cat([apical_q, quat_conj(apical_q)], dim=-1).to(
                                device=g_r.last_anchor.device, dtype=g_r.last_anchor.dtype
                            )
                            ap_8 = ap_8 / ap_8.norm().clamp_min(1e-6)
                            tan_d = tangent_project_sd(g_r.last_anchor, ap_8.unsqueeze(0).expand_as(g_r.last_anchor))
                            upd = g_r.last_anchor + 0.06 * l6b_orexin * tan_d
                            g_r.last_anchor.copy_((upd / upd.norm(dim=-1, keepdim=True).clamp_min(1e-8)).detach())
                        elif g_r.cfg.manifold == "h3":
                            # PFC H^3 Poincare-ball read-back via su2_to_poincare_cayley + rational clamp
                            y_ap = su2_to_poincare_cayley(apical_q.unsqueeze(0), c=g_r.cfg.curvature_c).to(
                                device=g_r.last_anchor.device, dtype=g_r.last_anchor.dtype
                            )
                            y_cur = g_r.last_anchor
                            y_new = y_cur + 0.06 * l6b_orexin * (y_ap - y_cur)
                            y_sq = (y_new * y_new).sum(dim=-1, keepdim=True)
                            lim = 0.92 / max(1e-6, g_r.cfg.curvature_c)
                            y_new = torch.where(y_sq > lim, y_new * (lim / y_sq.clamp_min(1e-6)).sqrt(), y_new)
                            g_r.last_anchor.copy_(y_new.detach())
                    if p_abs_vals:
                        self.last_p_abstain = float(sum(p_abs_vals) / len(p_abs_vals))
                else:
                    for g_name, g_r in self.ganglia.items():
                        if (
                            g_r.cp_state == "PNN_LOCKED"
                            or g_name in ("visual_v1_left", "visual_v1_right")
                            or g_r.cfg.manifold not in ("su2", "s2")
                        ):
                            continue
                        role_r = self._wave_roles.get(g_name)
                        if role_r is None:
                            continue
                        unbound_q = quat_mul(quat_conj(role_r.to(device=ff.device, dtype=self.dtype)), ff).mean(dim=0)
                        vec_r = unbound_q[1:] if g_r.cfg.manifold == "s2" else unbound_q
                        v_norm = float(vec_r.norm().item())
                        if v_norm > 1e-6:
                            u_vec = (vec_r / v_norm).to(device=g_r.last_anchor.device, dtype=g_r.last_anchor.dtype)
                            anc = g_r.last_anchor
                            blended = 0.92 * anc + 0.08 * u_vec.unsqueeze(0)
                            blended = blended / blended.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                            g_r.last_anchor.copy_(blended.detach())
            # Downsample real field_fast scalar band (512 -> 64 samples) for Observatory canvas
            wave_vec = self.wave_bus.field_fast.detach()[:, 0]
            self.last_wave_samples = [
                round(float(v), 4) for v in wave_vec[:: max(1, wave_vec.numel() // 64)][:64].tolist()
            ]

        # Update drives & adenosine smoothly
        self.drives.sleep_pressure = self.sleep.astro.mean_adenosine
        return {
            "name": self.name,
            "layer": self.layer,
            "phase": self.last_phase,
            "winners": winners,
            "active_bytes": self.active_core_bytes,
            "adenosine": self.sleep.astro.mean_adenosine,
            "event_boundary": bool(self.last_boundary_stamp and self.last_boundary_stamp.is_boundary),
        }

    def set_moose_condensate(self, f_s: float) -> float:
        """Set the hep-th/0104005 figure-8 SU(2) moose condensate coupling f_s."""
        if self.callosal_bridge is None:
            return 0.0
        return self.callosal_bridge.moose.set_condensate_fs(f_s)

    def evaluate_figure8_moose(self, f_s: Optional[float] = None) -> Dict[str, float]:
        """Evaluate figure-8 bilateral SU(2) moose energy across live Witness & H_L/H_R sites."""
        if self.callosal_bridge is None:
            return {"f_s": 0.0, "energy": 0.0, "link_bytes": 8.0, "total_bytes": 0.0}

        def _mean_q(g: Optional[Holosphere]) -> Tensor:
            if g is None or g.cfg.manifold != "su2":
                return torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
            q = g.state.detach().to(dtype=torch.float64).mean(dim=0)
            return q / q.norm().clamp_min(1e-12)

        w_q = _mean_q(self.ganglia.get("sensory_colliculus") or self.ganglia.get("basal_action_gate"))
        l1_q = _mean_q(self.ganglia.get("ventral_what"))
        l2_q = _mean_q(self.ganglia.get("vocal_text_production") or self.ganglia.get("dorsal_where"))
        r1_q = _mean_q(self.ganglia_r.get("ventral_what"))
        r2_q = _mean_q(self.ganglia_r.get("vocal_text_production") or self.ganglia_r.get("dorsal_where"))
        return self.callosal_bridge.evaluate_figure8_moose(w_q, l1_q, l2_q, r1_q, r2_q, f_s=f_s)

    def _compute_aspa_ratio_fast(self) -> float:
        """Compute lightweight ASPA axial-core stability vs. H_L/H_R polar flux readout."""
        core = self.wave_bus.field_fast.detach().to(dtype=torch.float32)
        c_norms = core.norm(dim=-1)
        ax_var = float(c_norms.var(unbiased=False).item()) if c_norms.numel() > 1 else 0.0
        axial_stab = 1.0 / (1.0 + ax_var)
        g_l = self.ganglia.get("ventral_what")
        if g_l is None:
            return 0.0
        p_n = g_l.state.detach().to(dtype=torch.float32).reshape(-1)
        g_r = self.ganglia_r.get("ventral_what")
        if g_r is not None:
            p_s = g_r.state.detach().to(dtype=torch.float32).reshape(-1)
        else:
            p_s = g_l.last_anchor.detach().to(dtype=torch.float32).reshape(-1)
        n_m = min(p_n.numel(), p_s.numel())
        pn, ps = p_n[:n_m], p_s[:n_m]
        p_flux = float((pn - ps).norm().item() / (pn.norm().item() + ps.norm().item() + 1e-8))
        return axial_stab * p_flux

    def snapshot_telemetry(self, include_eyes: bool = True) -> Dict[str, object]:
        """Compact JSON-serializable state snapshot for Observatory TUI/Web/PNG."""
        ganglia_out = []
        for idx, spec in enumerate(self.specs):
            g = self.ganglia[spec.name]
            dormant_n = int((g.slot_state == 0).sum().item())
            immature_n = int((g.slot_state == 1).sum().item())
            mature_n = int((g.slot_state == 2).sum().item())
            ganglia_out.append(
                {
                    "name": spec.name,
                    "homolog": spec.homolog,
                    "manifold": spec.manifold,
                    "role_tier": spec.role_tier,
                    "hierarchy_h": spec.hierarchy_h,
                    "x": spec.x_pos,
                    "y": spec.y_pos,
                    "firing": round(float(self.last_firing.get(spec.name, 0.1)), 3),
                    "trn_winner": spec.name in self.last_trn_winners,
                    "myelin": round(float(self.wave_bus.myelin[idx].item()), 3),
                    "cp_state": g.cp_state,
                    "mature": mature_n,
                    "immature": immature_n,
                    "dormant": dormant_n,
                    "glial_tension": round(float(g.last_glial_tension), 3),
                }
            )
        holon_out = {
            h_name: {
                "channels": len(h.channels),
                "spawns": h.spawn_count,
                "prunes": h.prune_count,
                "protected_rank": h.protected_rank(),
                "quarantined": len(h.quarantine_episodes),
            }
            for h_name, h in self.holons.items()
        }
        return {
            "name": self.name,
            "layer": self.layer,
            "position": [round(float(v), 2) for v in self.position],
            "sleep_mode": self.sleep.mode,
            "phase": self.last_phase,
            "order_r": round(self.last_order_r, 3),
            "wave_energy": round(self.last_wave_energy, 4),
            "wave_samples": list(self.last_wave_samples),
            "da_rpe": round(self.last_da_rpe, 3),
            "neuromod": {
                "ach": round(self.neuromod.ach, 3),
                "ne": round(self.neuromod.ne, 3),
                "serotonin": round(self.neuromod.serotonin, 3),
                "gamma_rl": round(self.neuromod.gamma_rl, 3),
            },
            "drives": {
                "hunger": round(self.drives.hunger, 3),
                "thirst": round(self.drives.thirst, 3),
                "adenosine": round(self.sleep.astro.mean_adenosine, 3),
            },
            "last_speech": self.last_speech,
            "last_src_tag": self.last_src_tag,
            "last_vigilance": round(self.last_vigilance, 3),
            "partner_reliability": round(self.partner_reliability, 3),
            "human_reliability": round(self.human_reliability, 3),
            "mean_glial_tension": round(self.mean_glial_tension, 3),
            "glial_ood_score": round(self.glial_ood_score, 3),
            "glial_spike_active": self.glial_spike_active,
            "glial_bypasses": self.glial_emergency_bypasses,
            "sheaf_energy": round(self.last_sheaf_energy, 3),
            "sheaf_outlier": self.last_sheaf_outlier,
            "prime_graph_gap": round(float(self.wave_bus.prime_detector.last_gap), 6),
            "prime_bias_alert": bool(self.wave_bus.prime_detector.bias_alert_active),
            "e_consonance": round(float(getattr(self.callosal_bridge, "last_e_consonance", 0.0)), 4),
            "e_dissonance": round(float(getattr(self.callosal_bridge, "last_e_dissonance", 0.0)), 4),
            "sigma_bilat": round(float(getattr(self.callosal_bridge, "last_sigma_bilat", 0.0)), 6),
            "orthant_coverage": int(self.wave_bus.clifford_tracker.visited_orthants),
            "shtuka_net_charge": int(self.shtuka_tracker.net_leg_charge) if self.shtuka_tracker is not None else 0,
            "dmn_unicursal_shell": int(self.sleep.dmn_unicursal_shell),
            "now_buffer_energy": round(float(self.wave_bus.now_buffer.energy()), 6),
            "moose_fs": round(float(self.callosal_bridge.moose.f_s), 4) if self.callosal_bridge is not None else 0.0,
            "moose_fig8_energy": round(float(self.evaluate_figure8_moose()["energy"]), 6),
            "aspa_ratio": round(
                float(
                    self._compute_aspa_ratio_fast()
                ),
                6,
            ),
            "portrait_regime": classify_trace_det_portrait(
                float(-max(0.05, self.neuromod.ne)),
                float(max(0.1, self.last_order_r * self.last_order_r + 0.25)),
            ),
            "sleep_kappa": round(self.sleep.drift_tracker.last_kappa, 3),
            "vision": (
                {
                    "enabled": True,
                    "size": 24,
                    "disparity": round(self.last_visual_disparity, 3),
                    "glial_l": round(self.last_visual_glial_l, 3),
                    "glial_r": round(self.last_visual_glial_r, 3),
                    "acc": round(self.last_visual_acc, 3),
                    "eye_l": (
                        self._get_eye_b64("l") if include_eyes else ""
                    ),
                    "eye_r": (
                        self._get_eye_b64("r") if include_eyes else ""
                    ),
                    "probs": dict(self.last_visual_probs),
                }
                if self.vision is not None
                else {"enabled": False}
            ),
            "hemispheres": self.hemispheres.snapshot(),
            "active_bytes": self.active_core_bytes,
            "ganglia": ganglia_out,
            "holons": holon_out,
        }


__all__ = [
    "RoleTier",
    "GanglionSpec",
    "MARMOSET_GANGLIA",
    "murray_chaudhuri_params",
    "ToroidalGridAttractor",
    "MarmosetBrain",
    "SharedOperatorCommunicatingGrid",
    "classify_trace_det_portrait",
    "cayley_midpoint_portrait_step",
    "affine_shift_stretch_commutator",
    "ONSAGER_BETA_C_3D",
    "ONSAGER_BETA_C_2D",
    "kummer_z2_cubed_parity_sum",
    "anisotropic_ising_sheet_shunt",
    "spin_multipole_shell_capacity",
    "total_multipole_shell_states",
    "unsold_closed_shell_torque_audit",
    "cuboctahedral_d3_shell13",
    "verify_cuboctahedral_d3_isotropy",
    "simplex_111_sheet_count",
    "causal_111_sheet_propagate",
    "unsold_valence_mobility_mask",
    "minimax_d7_dimension_cut",
    "AdditiveLogCouplingRollout",
    "DENIED_ZPD_LICENSE_PREFIXES",
    "DENIED_ZPD_LICENSE_EXACT",
    "is_zpd_license_allowed",
    "validate_zpd_dataset_license",
    "tarjan_scc_check",
    "ZPDDAGCurriculumScheduler",
    "Figure8SU2Moose",
    "bifundamental_moose_gauge_transform",
    "moose_kaluza_klein_spectrum",
    "hypergrid_2d_anchor_skeleton",
    "hypergrid_canon_chain2_recover",
    "verify_source_positive_dag_wavefront",
    "pascal_lax_gray_matrix",
    "pascal_lax_gray_shear",
    "pascal_lax_gray_unshear",
    "clamped_pl_shear_3d",
    "clamped_pl_unshear_3d",
    "char2_center_collapse_vs_ternary_diagnostic",
]


class SharedOperatorCommunicatingGrid(torch.nn.Module):
    """Shared-operator communicating-cell grid linked by fixed rank-1 white-matter tracts.

    Shares one d_cell x d_cell core operator across n_cells persistent cell states linked
    by scalar self-retention + rank-1 tracts (u_{ba} v_{ba}^T), yielding >20x parameter
    compression vs. separate blocks while preserving antisymmetric (x, -x) registers
    that pooled Hyperloop averaging annihilates identically.
    """

    def __init__(
        self,
        n_cells: int = 64,
        d_cell: int = 16,
        n_tracts: int = 256,
        keep: float = 0.90,
        gain: float = 0.08,
        dtype: torch.dtype = torch.float64,
        seed: int = 20261230,
    ) -> None:
        super().__init__()
        self.n_cells = int(n_cells)
        self.d_cell = int(d_cell)
        self.n_tracts = int(n_tracts)
        self.keep = float(keep)
        self.gain = float(gain)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        self.shared_core = torch.nn.Parameter(torch.eye(self.d_cell, dtype=dtype))
        u_raw = torch.randn((self.d_cell,), generator=gen, dtype=dtype)
        v_raw = torch.randn((self.d_cell,), generator=gen, dtype=dtype)
        self.register_buffer("tract_u", u_raw / u_raw.norm().clamp_min(1e-12))
        self.register_buffer("tract_v", v_raw / v_raw.norm().clamp_min(1e-12))

    @staticmethod
    def parameter_counts(n_cells: int = 64, d_cell: int = 256, n_tracts: int = 256) -> Dict[str, float]:
        shared_params = float(d_cell * d_cell + n_tracts * (2 * d_cell + 1))
        separate_params = float(n_cells * d_cell * d_cell)
        return {
            "shared_params": shared_params,
            "separate_params": separate_params,
            "compression_ratio": separate_params / max(shared_params, 1.0),
        }

    @staticmethod
    def pooled_hyperloop_mean(states: Tensor) -> Tensor:
        return states.mean(dim=0)

    def step_ring_tract(
        self,
        states: Tensor,
        *,
        u_vec: Tensor | None = None,
        v_vec: Tensor | None = None,
        keep: float | None = None,
        gain: float | None = None,
        steps: int = 1,
    ) -> Tensor:
        """Advance persistent cell states via scalar retention + shifted rank-1 tract message."""
        u_r = self.tract_u.to(device=states.device, dtype=states.dtype) if u_vec is None else u_vec
        v_r = self.tract_v.to(device=states.device, dtype=states.dtype) if v_vec is None else v_vec
        u_r = u_r / u_r.norm().clamp_min(1e-12)
        v_r = v_r / v_r.norm().clamp_min(1e-12)
        k_s = self.keep if keep is None else float(keep)
        g_s = self.gain if gain is None else float(gain)
        cur = states
        for _ in range(max(1, int(steps))):
            msg = (cur @ v_r).unsqueeze(-1) * u_r
            cur = k_s * cur + g_s * torch.roll(msg, shifts=1, dims=0)
        return cur


def classify_trace_det_portrait(tr: float, det: float, eps: float = 1e-9) -> str:
    """Classify a 2-float (tr, det) neuromodulatory switch into the 6 canonical linear regimes."""
    t = float(tr)
    d = float(det)
    e = float(eps)
    if d < -e:
        return "SADDLE"
    if abs(t) <= e and d > e:
        return "CENTER"
    disc = t * t - 4.0 * d
    if t < -e:
        return "ATTRACTING_SPIRAL" if disc < -e else "ATTRACTING_NODE"
    if t > e:
        return "REPELLING_SPIRAL" if disc < -e else "REPELLING_NODE"
    return "CENTER"


def cayley_midpoint_portrait_step(
    x2: Tensor,
    tr: float,
    det: float,
    *,
    dt: float = 0.05,
    steps: int = 1,
    nonlinear_cap: bool = False,
) -> Tuple[Tensor, Dict[str, float]]:
    """Step companion system A=[[0,1],[-det,tr]] via exact 2x2 Cayley midpoint.

    Conserves Center energy |det|*x_0^2 + x_1^2 exactly when tr == 0 and det > 0.
    """
    t = float(tr)
    d = float(det)
    h = 0.5 * float(dt)
    # Closed-form (I - h A)^{-1} (I + h A) for A = [[0, 1], [-d, t]]
    denom = 1.0 - h * t + h * h * d
    if abs(denom) < 1e-12:
        raise ValueError("Singular Cayley midpoint step for given (tr, det, dt)")
    # I - h A = [[1, -h], [h*d, 1 - h*t]]; inv = [[1-h*t, h], [-h*d, 1]] / denom
    # I + h A = [[1,  h], [-h*d, 1 + h*t]]
    c00 = ((1.0 - h * t) * 1.0 + h * (-h * d)) / denom
    c01 = ((1.0 - h * t) * h + h * (1.0 + h * t)) / denom
    c10 = ((-h * d) * 1.0 + 1.0 * (-h * d)) / denom
    c11 = ((-h * d) * h + 1.0 * (1.0 + h * t)) / denom
    cay = torch.tensor([[c00, c01], [c10, c11]], dtype=x2.dtype, device=x2.device)

    xv = x2.clone()
    e0 = float((abs(d) * xv[..., 0] ** 2 + xv[..., 1] ** 2).mean().item())
    sign_flips = 0
    prev_s = float(xv[..., 0].reshape(-1)[0].item())
    for _ in range(max(1, int(steps))):
        xv = xv @ cay.T
        if nonlinear_cap:
            r2 = (xv * xv).sum(dim=-1, keepdim=True)
            xv = xv / (1.0 + 0.5 * r2)
        cur_s = float(xv[..., 0].reshape(-1)[0].item())
        if cur_s * prev_s < 0.0:
            sign_flips += 1
        if cur_s != 0.0:
            prev_s = cur_s
    e_end = float((abs(d) * xv[..., 0] ** 2 + xv[..., 1] ** 2).mean().item())
    return xv, {
        "regime": classify_trace_det_portrait(t, d),  # type: ignore[dict-item]
        "energy_start": e0,
        "energy_end": e_end,
        "energy_drift": abs(e_end - e0),
        "sign_flips": float(sign_flips),
    }


def affine_shift_stretch_commutator(
    x: Tensor,
    stretch_p: float,
    shift_b: float | Tensor,
) -> Tensor:
    """Affine ax+b shift-stretch plasticity commutator: p*(x + b) - (p*x + b) = (p - 1)*b."""
    p = float(stretch_p)
    return p * (x + shift_b) - (p * x + shift_b)


def simplex_111_sheet_count(t: int) -> int:
    """Non-negative simplex slice cardinality S(t) = (t+1)(t+2)/2 for [1,1,1] sheet t."""
    tv = int(t)
    if tv < 0:
        raise ValueError(f"sheet level t must be >= 0, got {tv}")
    return (tv + 1) * (tv + 2) // 2


def causal_111_sheet_propagate(
    source_3d: Tensor,
    weights: Tuple[float, float, float] = (0.30, 0.25, 0.20),
) -> Dict[str, object]:
    """Body-diagonal [1,1,1] 3-parent causal sheet stencil (zero intra-sheet data race).

    Updates all lattice sites on hyperplane i + j + k == t strictly from sheet t - 1.
    """
    if source_3d.dim() != 3:
        raise ValueError(f"Expected 3D source tensor, got shape {tuple(source_3d.shape)}")
    nx, ny, nz = (int(d) for d in source_3d.shape)
    w1, w2, w3 = (float(weights[0]), float(weights[1]), float(weights[2]))
    src = source_3d.to(dtype=torch.float64)
    u_par = torch.zeros_like(src)
    n_sheets = nx + ny + nz - 2
    grid_i, grid_j, grid_k = torch.meshgrid(
        torch.arange(nx, device=src.device),
        torch.arange(ny, device=src.device),
        torch.arange(nz, device=src.device),
        indexing="ij",
    )
    levels = grid_i + grid_j + grid_k
    for t in range(max(0, n_sheets)):
        mask = levels == t
        coords = mask.nonzero(as_tuple=False)
        if coords.numel() == 0:
            continue
        ci, cj, ck = coords[:, 0], coords[:, 1], coords[:, 2]
        p1 = torch.where(ci > 0, u_par[(ci - 1).clamp_min(0), cj, ck], torch.zeros_like(src[ci, cj, ck]))
        p2 = torch.where(cj > 0, u_par[ci, (cj - 1).clamp_min(0), ck], torch.zeros_like(src[ci, cj, ck]))
        p3 = torch.where(ck > 0, u_par[ci, cj, (ck - 1).clamp_min(0)], torch.zeros_like(src[ci, cj, ck]))
        u_par[ci, cj, ck] = src[ci, cj, ck] + w1 * p1 + w2 * p2 + w3 * p3
    return {
        "u": u_par,
        "num_sheets": max(0, n_sheets),
        "weights": (w1, w2, w3),
        "weight_sum": w1 + w2 + w3,
    }


def unsold_valence_mobility_mask(
    total_slots: int = 34,
    closed_shells_l: int = 4,
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> Tensor:
    """Mask marking closed-shell core slots (e.g. 32 warp states) immune (0) vs valence (1)."""
    n_tot = max(0, int(total_slots))
    n_core = min(n_tot, total_multipole_shell_states(closed_shells_l))
    mask = torch.ones((n_tot,), dtype=dtype, device=device)
    if n_core > 0:
        mask[:n_core] = 0.0
    return mask


def minimax_d7_dimension_cut(dim: int) -> Dict[str, object]:
    """Zhou-Liu-Suzuki (arXiv:2612.39689v1) d >= 7 minimax cut at beta=1: min(d-1, 6)."""
    d_val = int(dim)
    exponent = min(max(0, d_val - 1), 6)
    return {
        "dim": d_val,
        "exponent": exponent,
        "below_cut": exponent < 6,
        "saturated": d_val >= 7,
    }


class AdditiveLogCouplingRollout:
    """Clean-room additive log-coupling rollout-and-rewind helper (zero premature lock)."""

    def __init__(self, baseline: float = 0.0) -> None:
        self.baseline = float(baseline)
        self.value = float(baseline)
        self._stack: List[float] = []

    def rollout(self, deltas: Sequence[float]) -> float:
        for d in deltas:
            df = float(d)
            self.value += df
            self._stack.append(df)
        return self.value

    def rewind(self) -> float:
        while self._stack:
            self.value -= self._stack.pop()
        return self.value

    def compare_rollouts(self, path_a: Sequence[float], path_b: Sequence[float]) -> Dict[str, object]:
        base = self.value
        val_a = self.rollout(path_a)
        rew_a = self.rewind()
        val_b = self.rollout(path_b)
        rew_b = self.rewind()
        return {
            "baseline": base,
            "score_a": val_a,
            "score_b": val_b,
            "delta_sum_a": sum(float(x) for x in path_a),
            "delta_sum_b": sum(float(x) for x in path_b),
            "rank_preserved": ((val_a > val_b) == (sum(float(x) for x in path_a) > sum(float(x) for x in path_b))),
            "rewind_err": max(abs(rew_a - base), abs(rew_b - base)),
        }


DENIED_ZPD_LICENSE_PREFIXES: Tuple[str, ...] = (
    "CC-BY-NC",
    "CC BY-NC",
    "GPL",
    "AGPL",
    "LGPL",
)
DENIED_ZPD_LICENSE_EXACT: frozenset[str] = frozenset(
    {"", "NONE", "NOASSERTION", "UNKNOWN", "PROPRIETARY", "ALL-RIGHTS-RESERVED"}
)


def is_zpd_license_allowed(license_id: Optional[str]) -> bool:
    """Return False for None, empty, NONE, NOASSERTION, CC-BY-NC*, or any *GPL* license."""
    if license_id is None:
        return False
    norm = " ".join(str(license_id).strip().upper().split())
    if norm in DENIED_ZPD_LICENSE_EXACT:
        return False
    for pref in DENIED_ZPD_LICENSE_PREFIXES:
        if norm.startswith(pref):
            return False
    if "GPL" in norm:
        return False
    return True


def validate_zpd_dataset_license(license_id: Optional[str]) -> str:
    """Validate SPDX/label license against clean-room ZPD denylist; raise ValueError if denied."""
    if not is_zpd_license_allowed(license_id):
        raise ValueError(
            f"Denied ZPD dataset license {license_id!r}: rejects CC-BY-NC*, GPL*, NOASSERTION, and NONE."
        )
    return str(license_id).strip()


def tarjan_scc_check(prereqs: Mapping[str, Iterable[str]]) -> Dict[str, object]:
    """Iterative Tarjan SCC acyclicity check over prerequisite graph prereqs[node] -> deps."""
    graph: Dict[str, List[str]] = {}
    for node, deps in prereqs.items():
        n_key = str(node)
        d_list = sorted({str(d) for d in deps})
        graph[n_key] = d_list
    for node, d_list in graph.items():
        for dep in d_list:
            if dep not in graph:
                raise ValueError(f"Dangling ZPD prerequisite {dep!r} referenced by {node!r}")

    index_counter = 0
    indices: Dict[str, int] = {}
    lowlinks: Dict[str, int] = {}
    on_stack: Set[str] = set()
    tarjan_stack: List[str] = []
    sccs: List[List[str]] = []

    for root in sorted(graph.keys()):
        if root in indices:
            continue
        indices[root] = index_counter
        lowlinks[root] = index_counter
        index_counter += 1
        tarjan_stack.append(root)
        on_stack.add(root)
        call_stack: List[Tuple[str, int]] = [(root, 0)]

        while call_stack:
            v, nb_idx = call_stack[-1]
            nbs = graph[v]
            if nb_idx < len(nbs):
                call_stack[-1] = (v, nb_idx + 1)
                w = nbs[nb_idx]
                if w not in indices:
                    indices[w] = index_counter
                    lowlinks[w] = index_counter
                    index_counter += 1
                    tarjan_stack.append(w)
                    on_stack.add(w)
                    call_stack.append((w, 0))
                elif w in on_stack:
                    if indices[w] < lowlinks[v]:
                        lowlinks[v] = indices[w]
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlinks[v] < lowlinks[parent]:
                        lowlinks[parent] = lowlinks[v]
                if lowlinks[v] == indices[v]:
                    comp: List[str] = []
                    while True:
                        w = tarjan_stack.pop()
                        on_stack.discard(w)
                        comp.append(w)
                        if w == v:
                            break
                    sccs.append(sorted(comp))

    cycle_nodes: List[str] = []
    for comp in sccs:
        if len(comp) > 1:
            cycle_nodes.extend(comp)
        elif len(comp) == 1 and comp[0] in graph[comp[0]]:
            cycle_nodes.append(comp[0])
    cycle_nodes = sorted(set(cycle_nodes))
    return {
        "is_acyclic": len(cycle_nodes) == 0,
        "sccs": sccs,
        "cycle_nodes": cycle_nodes,
        "num_nodes": len(graph),
    }


class ZPDDAGCurriculumScheduler:
    """Clean-room monotone finite ZPD DAG frontier helper (Tarjan SCC + license denylist)."""

    def __init__(
        self,
        prereqs: Mapping[str, Iterable[str]],
        *,
        license_id: str = "Apache-2.0",
        dataset_name: str = "clean_room_zpd",
    ) -> None:
        self.license_id = validate_zpd_dataset_license(license_id)
        self.dataset_name = str(dataset_name)
        self.prereqs: Dict[str, frozenset[str]] = {
            str(k): frozenset(str(d) for d in v) for k, v in prereqs.items()
        }
        scc_rep = tarjan_scc_check(self.prereqs)
        if not bool(scc_rep["is_acyclic"]):
            raise ValueError(
                f"ZPD curriculum graph {self.dataset_name!r} contains cycle(s): {scc_rep['cycle_nodes']}"
            )
        self.scc_report: Dict[str, object] = scc_rep
        self.mastered: Set[str] = set()
        self.history: List[str] = []

    def remaining_count(self) -> int:
        return len(self.prereqs) - len(self.mastered)

    def frontier(self) -> List[str]:
        return sorted(
            node
            for node, reqs in self.prereqs.items()
            if node not in self.mastered and reqs <= self.mastered
        )

    def acquire(self, skills: str | Iterable[str]) -> Dict[str, object]:
        if isinstance(skills, str):
            batch = [skills]
        else:
            batch = [str(s) for s in skills]
        batch_u = sorted(set(batch))
        if not batch_u:
            raise ValueError("acquire() requires at least 1 unlocked ZPD frontier skill")
        avail = set(self.frontier())
        locked = [s for s in batch_u if s not in avail]
        if locked:
            raise ValueError(f"Skill(s) not on current ZPD frontier: {locked}")
        before = self.remaining_count()
        for s in batch_u:
            self.mastered.add(s)
            self.history.append(s)
        after = self.remaining_count()
        assert after < before, "Monotone ZPD invariant violated: remaining count did not decrease"
        return {
            "acquired": batch_u,
            "remaining_before": before,
            "remaining_after": after,
            "strictly_decreased": after < before,
            "next_frontier": self.frontier(),
        }

    def run_to_completion(self) -> List[str]:
        while self.remaining_count() > 0:
            fr = self.frontier()
            if not fr:
                raise RuntimeError("ZPD frontier stalled unexpectedly on acyclic DAG")
            self.acquire(fr[0])
        return list(self.history)
