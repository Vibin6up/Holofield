# Common Marmoset (*Callithrix jacchus*) Connectome & Circuit Specification

**Status:** Engineering Design Specification (`v1.4.1`, December 27, 2026)  
**Target Module:** `holofield/connectome.py` (coupled with `holofield/holosphere.py`, `holofield/wave_bus.py`, and `holofield/grounded_language.py`)  
**Parent Spec:** [`../BLUEPRINT.md`](../BLUEPRINT.md) §3.5 · **License:** Apache License, Version 2.0 (`Copyright 2026 Michael Rainwater`)

> **Epistemic Framing:** Biological citations below establish verified *Callithrix jacchus* anatomy and functional principles. Mapping those principles onto `Holosphere` manifolds, `HolographicWaveBus` bands, and `Holon` nullspaces represents a set of **testable computational priors**—not claims of literal biological simulation or consciousness.

---

## 1. Cellular & Geometric Baseline (*Callithrix jacchus*)

| Property | Verified Biological Value | Architectural Consequence for `Holofield` |
| :--- | :--- | :--- |
| **Total brain / cortical neurons** | `~636M` whole-brain / `~245M` cortical (`~3.78 g`/hemisphere; Herculano-Houzel et al., 2007) | Compact primate chassis preserving linear primate cellular scaling (`>130x` smaller than human). |
| **Cortical geometry** | Near-lissencephalic (smooth), Gyrification Index $\mathrm{GI} \approx 1.12\text{--}1.18$, `116` cytoarchitectural areas/hemisphere (Paxinos et al., 2012) | True granular prefrontal cortex (absent in rodents) inside a clean flat sheet suitable for modular ganglion mapping. |
| **Posterior-to-anterior density gradient** | `>150,000 neurons/mm^3` (V1) dropping `>3x` to `~50,000–75,000 neurons/mm^3` (rostral PFC/ACC/motor; Atapour et al., 2019) | Inversely mirrors dendritic tree complexity & Layer-3 spine load; drives the `Murray–Chaudhuri` intrinsic timescale hierarchy (§3.2). |
| **Macro-connectivity graph** | `~62%` edge density across directed `55 x 55` matrix; log-normal `FLN` spanning 5 orders of magnitude; exponential distance rule (`EDR`; Theodoni et al., 2022) | Bow-tie **rich-club associative core** + segregated sensory/motor **periphery streams**; forbids dense $O(G^2)$ periphery-to-periphery shortcuts. |
| **PFC projection modes** | **Focal columnar** (`300–600 um`) + **diffuse integrative** terminations (Watakabe et al., 2023) | Periphery writes focal Haar-calibrated `SU(2)` packets; Rich-Club Core additionally emits diffuse `Rank2CayleyContextSpinor` gain. |

---

## 2. Declarative `GanglionSpec` Table (All 12 Ganglia Across Layers 0–2)

Every ganglion in `holofield/connectome.py` carries explicit neuroanatomical metadata: `manifold` (`"su2"`, `"s2"`, `"sd"` with `D=8` on $S^7$, or `"h3"` Poincaré ball), **`hierarchy_h in [0.0, 1.0]`** (cytoarchitectural / spine-count position), and **`role_tier in {"subcortical_gate", "periphery", "rich_club_core"}`**:

| Layer | Ganglion Name | Verified Marmoset Homologs (Atlas / Brain/MINDS) | Manifold | `hierarchy_h` | `role_tier` | Functional Role in `Holofield` |
| :--- | :--- | :--- | :--- | :---: | :--- | :--- |
| **L0** | `sensory_colliculus` | Superior colliculus / early brainstem orienting | `su2` | `0.05` | `subcortical_gate` | Fast salience vector & reflex orienting onto incoming sensory cues. |
| **L0** | `trn_thalamic_gate` | Mediodorsal (`MD`) / Pulvinar thalamus + `TRN` shell | `s2` | `0.50` | `subcortical_gate` | Non-content contextual gain & winner-take-most top-$K_{\text{active}}$ inhibitory mask. |
| **L0** | `basal_action_gate` | Striatum (caudate/putamen) + Periaqueductal Gray (`PAG`) | `su2` | `0.45` | `subcortical_gate` | Action selection & obligatory dual-pathway **`PAG` vocal emission gate**. |
| **L0** | `interoceptive_drive` | Hypothalamus / autonomic nuclei (`~0.1 Hz` Mayer wave) | `s2` | `0.90` | `subcortical_gate` | Separate **Hunger**, **Thirst**, & **Sleep-Pressure ($P_{\text{sleep}}$)** homeostatic meters. |
| **L1** | `cerebellar_predictor` | Cerebellar cortex & deep nuclei (efference forward model) | `su2` | `0.15` | `periphery` | Predicts next sensory transition; residual error feeds `SurpriseGate` & `P_sleep`. |
| **L1** | `ventral_what` | Visual `V1 -> V2 -> V4 -> TEO/TE1-3` & STS face patches | `su2` | `0.25` | `periphery` | Object identity & chromatic/state invariants (`food`, `drink`, `key`, `door`, `red`, `blue`). |
| **L1** | `dorsal_where` | `MT/MST -> LIP/MIP` + Retrosplenial (`A29/A30`) | `su2` + RNS-FHRR | `0.35` | `periphery` | Allocentric compass map (`north/south/east/west`) & occluded spatial persistence. |
| **L2** | `auditory_text_comprehension` | Auditory Core (`A1/R/RT`) -> Belt -> Parabelt (`CPB/RPB`) | `su2` | `0.30` | `periphery` | Text-Ear decoding, GHRR Resonator unbinding, & **corollary-discharge error monitoring**. |
| **L2** | `vocal_text_production` | `vlPFC` (`A45/A47L/O`) + Ventral Premotor (`A6Va/6Vb`) | `su2` | `0.60` | `periphery` | Text-Voice GHRR assembly, antiphase turn-taking oscillator, & rapid collision abort. |
| **L2** | `parietal_numeric_compute` | Posterior parietal (`LIP/MIP/PGM`) + `PCC` (`A23/A31`) | `sd` (`D=8`, $S^7$) | `0.70` | `rich_club_core` | Relational/spatial/quantity computation & NNT-style algorithmic state tracking. |
| **L2** | `granular_pfc_planner` | Granular `DLPFC` (`A8aD/A46D`) + Frontopolar (`A10`) | `h3` (Poincaré) | `0.88` | `rich_club_core` | Hierarchical subgoal trees, prerequisite tracking, & epistemic-gap evaluation. |
| **L2** | `social_other_tracker` | `mPFC/ACCg` (`A24/A32`) + `TPO`/STS (TPJ) + `BLA` | `su2` + `Rank2Cayley` | `1.00` | `rich_club_core` | Partner belief/location state, prosocial joint payoff, & epistemic delta $\Delta_{\text{partner}}$. |

**Active Core Footprints (`MoRAM` L2-aligned):**
- Layer 0 (`SubcorticalCore`): `4` ganglia + `SubcorticalHolon` $\approx$ **`160 KiB`**
- Layer 1 (`EmbodiedMammal`): `7` ganglia + `HippocampalHolon` $\approx$ **`310 KiB`**
- Layer 2 (`CommunicatingMarmoset`): `12` ganglia + `LexicalSemanticHolon` $\approx$ **`560 KiB` / brain** (**`~1.12 MiB`** for a pair of independent communicating brains—`< 20%` of RTX 3090's `6 MiB` L2 cache)

---

## 3. Four Connectome-Constrained Mathematical Laws

### 3.1 Bow-Tie Core-Periphery Routing & Dual PFC Termination Modes
Grounded in Theodoni et al. (2022) and Watakabe et al. (2023):
1. **No dense $O(G^2)$ periphery shortcuts:** Periphery ganglia do not wire all-to-all. Instead, they emit **focal columnar packets** (Haar-calibrated temperature $\beta_h = D / \sqrt{d_h}$ on unit-$S^{D-1}$ blocks, gated by `trn_thalamic_gate` top-$K_{\text{active}}$) onto the shared `HolographicWaveBus` and `Rich-Club Core`.
2. **Diffuse integrative gain:** `Rich-Club Core` hubs (`A10`, `A24`, `A32`, `A23`) additionally broadcast low-rank **diffuse contextual gain** onto `Holon` taps via `Rank2CayleyContextSpinor` (`|m_t> in S^{D-1}`, `18 us/turn`), modulating retrieval without overwriting focal sensory content.

### 3.2 `Murray–Chaudhuri` Intrinsic Timescale & Spine-Count Law
Grounded in Murray et al. (2014), Chaudhuri et al. (2015), and Theodoni et al. (2022), every ganglion's open relaxation rate $\gamma_g$ (`BLUEPRINT.md` §3.1) and intra-ganglion recurrent coupling scale $\|\mathbf{J}_g\|_{\text{op}}$ derive directly from `hierarchy_h` rather than arbitrary per-module tuning:
$$\gamma_g = \gamma_{\max}\!\left(\frac{\gamma_{\min}}{\gamma_{\max}}\right)^{h_g} \quad \left(\frac{\gamma_{\max}}{\gamma_{\min}} \approx 6.5 \implies \tau_g \propto \gamma_g^{-1} \text{ spans } \sim 50\text{ ms to } \sim 325\text{ ms}\right),$$
$$\|\mathbf{J}_g\|_{\text{op}} = J_0\,(1 + \eta_{\text{spine}}\, h_g) < \min_i \|c_{g,i}\|_2 \quad (\text{preserving Wake hemispherical contraction}).$$
- **Effect:** Sensory periphery (`h <= 0.35`, high $\gamma_g$, low spine gain) clears stale tokens rapidly; `granular_pfc_planner` and `social_other_tracker` (`h >= 0.88`, low $\gamma_g$, high spine gain + `lambda_anc > 0`) naturally sustain multi-turn context across conversational pauses.

### 3.3 Spectrolaminar (`SLN`) Frequency-Asymmetric Wave Routing
Grounded in Bastos et al. (2015) and Mendoza-Halliday et al. (2024, *Nat. Neurosci.* — validated directly in common marmosets), define anatomical directionality:
$$\mathrm{SLN}_{A \to B} = \sigma\!\left(\kappa (h_B - h_A)\right) \in (0, 1).$$
Align `HolographicWaveBus`'s biphasic split (`BLUEPRINT.md` §3.2) to the ubiquitous primate spectrolaminar motif:
- **Phase I — Supragranular (`L2/3`) Feedforward Gamma/Theta Half-Cycle ($\phi_{\text{slow}} \in [0, \pi)$):** Weight outgoing writes by $\mathrm{SLN}_{A \to B}$ from **`N_content` spinor slices** on the fast-dissipating carrier ($\omega_{\text{fast}}, \gamma_{\text{fast}}$), propagating sensory evidence and prediction errors upward to the Rich-Club Core and `Holon` encoders.
- **Phase II — Infragranular (`L5/6`) Feedback Alpha/Beta Half-Cycle ($\phi_{\text{slow}} \in [\pi, 2\pi)$):** Weight top-down `Holon` retrievals and Rich-Club Core predictions by $(1 - \mathrm{SLN}_{B \to A})$ from **`N_status` spinor slices** + relative gauge frames $Q_{BA}$ on the slow-dissipating carrier ($\omega_{\text{slow}}, \gamma_{\text{slow}} \ll \gamma_{\text{fast}}$), serving as an inhibitory predictive stencil gating `trn_thalamic_gate` for the next cycle.

### 3.4 Dual-Pathway `PVMN + VAMN` `PAG` Vocal Gate & Active Pre-Vocal Corollary Subtraction
Grounded in Jürgens (2009), Hage & Nieder (2016), Eliades & Wang (2008), Eliades & Tsunada (2018), Pomberger et al. (2018), Takahashi et al. (2013), Oren et al. (2024), and Meisner et al. (2025):

1. **Dual-Input `PAG` Emission Gate (`basal_action_gate.pag_vocal_gate`):**
   Emission onto `SharedTextChannel` requires multiplicative threshold convergence between:
   - **`PVMN` (Limbic / Homeostatic Drive):** `interoceptive_drive` (`~0.1 Hz` slow autonomic oscillation tracking Hunger, Thirst, and Sleep Pressure) + `social_other_tracker` (`ACC` `A24/A32` partner epistemic urgency $\Delta_{\text{partner}}$ & prosocial joint-payoff gain $w_{\text{prosocial}}$).
   - **`VAMN` (Volitional Prefrontal Plan):** `granular_pfc_planner` (`h3` subgoal) $\to$ `vocal_text_production` (`su2` GHRR thematic bundle including explicit **`WHO` receiver vocal label** per Oren et al., 2024), supporting **single-cycle rapid abort** whenever partner text arrives first (Pomberger et al., 2018).
2. **Active Pre-Vocal Corollary Suppression + Error-Gain Correction:**
   One fast step *before* `PAG` gate release, `vocal_text_production` sends an efference copy $\hat{\mathbf{u}}_{\text{utt}}$ to `auditory_text_comprehension`, suppressing baseline self-activation (`0.25x` carrier baseline) while amplifying the **residual semantic error**:
   $$\Delta \mathbf{e}_{\text{self}} = \mathrm{Decode}\!\left(\mathrm{Encode}\!\left(\hat{\mathbf{u}}_{\text{utt}}\right)\right) - \hat{\mathbf{u}}_{\text{utt}}.$$
   Feed $\Delta \mathbf{e}_{\text{self}}$ back into `vocal_text_production` for `1` corrective Cayley step prior to evaluating the `>= tau_self` self-comprehension release gate (active feedback control rather than passive rejection).

### 3.5 Wake/Sleep-Invariant $\mathbb{T}^{D \cdot L}$ Toroidal Grid-Cell Attractor (`dorsal_where`) & 4D Spatial Generalization
1. **Rigid Multi-Scale Torus Across Environments & Sleep (Gardner et al., *Nature* 2022):**
   `dorsal_where` maintains an explicit velocity-driven co-prime modular torus $(\boldsymbol{\theta}_1, \dots, \boldsymbol{\theta}_D) \in \mathbb{T}^{D \cdot L} = (\mathrm{U}(1))^{D \cdot L}$ (`D = 2` default for 2D rooms, dimension-agnostic up to `D = 4`), executing zero-drift $\mathrm{U}(1)$ rotor path integration per movement step even under complete visual occlusion. Because biological grid-cell modules preserve their intrinsic toroidal topology ($\beta_0 = 1, \beta_1 = 2, \beta_2 = 1$ per 2D module) across distinct rooms and across Wake, NREM, and REM sleep, this toroidal manifold locks early (`PNN_LOCKED`) and stays unchanged during NREM replay and Shadow-REM rollouts—**only `HippocampalHolon`'s *Plato's Key* Procrustes landmark taps remap across rooms**.
2. **Dimension-General 4D Spatial OOD Benchmark (Aflalo & Graziano, 2008; Ambinder et al., 2009):**
   Both human 4D maze path-integration (Aflalo & Graziano, 2008) and feedback-free 3D-slice integration via active motion along an orthogonal `w` axis (Ambinder et al., 2009) indicate that mammalian spatial circuits apply **dimension-general geometric operators** rather than hardcoded 3D maps. Coupling lower-dimensional perceptual slices (`ventral_what`) with active motor efference (`basal_action_gate` + `cerebellar_predictor`) supports an optional Phase 1/2 **4D occluded hyper-maze / 3D-slice path-integration OOD benchmark** in `marmoset_world.py` (e.g., bypassing a locked 3D barrier along a 4th axis `w` and pointing back to the occluded origin) with zero changes to `Holosphere` or `Holon` math.

---

## 4. Verified Primary References

- Aflalo, T. N., & Graziano, M. S. A. (2008). Four-dimensional spatial reasoning in humans. *J. Exp. Psychol. Hum. Percept. Perform.*, 34(5), 1066–1077. DOI: `10.1037/0096-1523.34.5.1066`.
- Ambinder, M. S., Wang, R. F., Crowell, J. A., Francis, G. K., & Brinkmann, P. (2009). Human four-dimensional spatial intuition in virtual reality. *Psychonomic Bulletin & Review*, 16(5), 818–823. DOI: `10.3758/PBR.16.5.818`.
- Atapour, N., Majka, P., Wolkowicz, I. H., et al. (2019). *Cerebral Cortex*, 29(9), 3836–3863. DOI: `10.1093/cercor/bhy263`.
- Bastos, A. M., Vezoli, J., Bosman, C. A., et al. (2015). *Neuron*, 85(2), 390–401. DOI: `10.1016/j.neuron.2014.12.018`.
- Borjon, J. I., Takahashi, D. Y., Cervantes, D. C., & Ghazanfar, A. A. (2016). *J. Neurophysiol.*, 116(2), 753–764. DOI: `10.1152/jn.00136.2016`.
- Chaudhuri, R., Knoblauch, K., Gariel, M.-A., Kennedy, H., & Wang, X.-J. (2015). *Neuron*, 88(2), 419–431. DOI: `10.1016/j.neuron.2015.09.008`.
- Cléry, J. C., Hori, Y., Schaeffer, D. J., Menon, R. S., & Everling, S. (2021). *eLife*, 10, e65012. DOI: `10.7554/eLife.65012`.
- Eliades, S. J., & Wang, X. (2008). *Nature*, 453(7198), 1102–1106. DOI: `10.1038/nature06910`.
- Eliades, S. J., & Tsunada, J. (2018). *Nature Communications*, 9, 2540. DOI: `10.1038/s41467-018-04961-8`.
- Gardner, R. J., Hermansen, E., Pachitariu, M., Burak, Y., Baas, N. A., Dunn, B. A., Moser, M.-B., & Moser, E. I. (2022). Toroidal topology of population activity in grid cells. *Nature*, 602(7895), 123–128. DOI: `10.1038/s41586-021-04268-7` (PMID `35022611`).
- Gong, R., Ichinohe, N., Abe, H., et al. (2026). Brain/MINDS Marmoset Brain Atlas 2.0. *Scientific Data*, 13. DOI: `10.1038/s41597-026-06601-z`.
- Hage, S. R., & Nieder, A. (2016). *Trends in Neurosciences*, 39(12), 813–829. DOI: `10.1016/j.tins.2016.10.006`.
- Herculano-Houzel, S., Collins, C. E., Wong, P., & Kaas, J. H. (2007). *PNAS*, 104(9), 3562–3567. DOI: `10.1073/pnas.0611396104`.
- Hung, C.-C., Yen, C. C., Ciuchta, J. L., et al. (2015). *J. Neurosci.*, 35(3), 1160–1172. DOI: `10.1523/JNEUROSCI.2659-14.2015`.
- Jovanovic, V., Fishbein, A. R., de la Mothe, L., Lee, K.-F., & Miller, C. T. (2022). *Neuron*, 110(8), 1318–1326.e4. DOI: `10.1016/j.neuron.2022.01.020`.
- Jürgens, U. (2009). *Journal of Voice*, 23(1), 1–10. DOI: `10.1016/j.jvoice.2007.07.005`.
- Liu, C., Ye, F. Q., Newman, J. D., et al. (2020). *Nature Neuroscience*, 23(2), 271–280. DOI: `10.1038/s41593-019-0575-0`.
- Majka, P., Chaplin, T. A., Yu, H.-H., et al. (2016). *J. Comp. Neurol.*, 524(11), 2161–2181. DOI: `10.1002/cne.24023`.
- Majka, P., Bai, S., Bakola, S., et al. (2020). *Nature Communications*, 11, 1171. DOI: `10.1038/s41467-020-14858-0`.
- Meisner, O. C., Dal Monte, O., Fagan, N., Nandy, A. S., & Chang, S. W. C. (2025). *J. Neurosci.*, 45. DOI: `10.1523/JNEUROSCI.2416-24.2025`.
- Mendoza-Halliday, D., Major, A. J., Lee, N., et al. (2024). *Nature Neuroscience*, 27(3), 547–560. DOI: `10.1038/s41593-023-01554-7`.
- Murray, J. D., Bernacchia, A., Freedman, D. J., et al. (2014). *Nature Neuroscience*, 17(12), 1661–1663. DOI: `10.1038/nn.3862`.
- Mustoe, A. C., Cavanaugh, J., Harnisch, A. M., Thompson, B. E., & French, J. A. (2015). *Hormones and Behavior*, 71, 83–90. DOI: `10.1016/j.yhbeh.2015.04.015`.
- Oren, G., Shapira, A., Lifshitz, R., et al. (2024). *Science*, 385(6712), 996–1003. DOI: `10.1126/science.adp3757`.
- Paxinos, G., Watson, C., Petrides, M., Rosa, M. G. P., & Tokuno, H. (2012). *The Marmoset Brain in Stereotaxic Coordinates*. Academic Press.
- Pomberger, T., Risueno-Segovia, C., Löschner, J., & Hage, S. R. (2018). *Current Biology*, 28(5), 788–794. DOI: `10.1016/j.cub.2018.01.070`.
- Skibbe, H., Rachmadi, M. F., Nakae, K., et al. (2023). *PLOS Biology*, 21(6), e3002158. DOI: `10.1371/journal.pbio.3002158`.
- Takahashi, D. Y., Narayanan, D. Z., & Ghazanfar, A. A. (2013). *Current Biology*, 23(21), 2162–2168. DOI: `10.1016/j.cub.2013.09.005`.
- Theodoni, P., Majka, P., Reser, D. H., et al. (2022). *Cerebral Cortex*, 32(1), 15–28. DOI: `10.1093/cercor/bhab191`.
- Tian, X., Chen, Y., Majka, P., et al. (2022). *Nature Communications*, 13, 7416. DOI: `10.1038/s41467-022-35197-2`.
- Watakabe, A., Skibbe, H., Nakae, K., et al. (2023). *Neuron*, 111(14), 2258–2273. DOI: `10.1016/j.neuron.2023.04.028`.
- Woodward, A., Hashikawa, T., Maeda, M., et al. (2018). *Scientific Data*, 5, 180009. DOI: `10.1038/sdata.2018.9`.
