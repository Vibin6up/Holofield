# Lifetime Neural Growth, Myelination & Bounded Morphogenesis Specification

**Status:** Engineering Design Specification (`v1.4.1`, December 27, 2026)  
**Target Module:** `holofield/growth.py` (integrating with `holosphere.py`, `wave_bus.py`, `holon.py`, `sleep_controller.py`, and `connectome.py`)  
**Parent Spec:** [`../BLUEPRINT.md`](../BLUEPRINT.md) §3.6 · **License:** Apache License, Version 2.0 (`Copyright 2026 Michael Rainwater`)

All four mechanisms below simulate biological brain maturation and structural growth over time while strictly respecting `Holofield`'s non-negotiable invariants: **fixed `32–48 KiB` `Holosphere` cores**, **`~8.1 KiB` `HolographicWaveBus`**, **`<= 4.25 MiB` active GPU L2 working set (`test_11`)**, **`0.0` Step-0 morphogenesis shock**, and **`<= 1e-12` joint-nullspace anchor drift (`test_04`)**.

---

## Mechanism 1 — Hierarchical Critical-Period Cascading & `PNN` Closure

Grounded in Hensch (2005), Sydnor et al. (*Neuron* 2021), Achille et al. (ICLR 2019), and **Kubik, Jarvis, & Mei (Dec 2026, `arXiv:2612.36985`)**—which proves simultaneous high plasticity across coupled areas induces destructive interference whereas hierarchical staggering yields stable reference charts:

- Each `Holosphere` $g$ maintains a compact developmental state (`+8 B`/ganglion): `(maturity: float, cp_state: Literal["PRE", "OPEN", "PNN_LOCKED"])`.
- **Sequential Opening Along `ConnectomeSpec`:**
  `Layer 0 SubcorticalCore -> Layer 1 EmbodiedMammal -> Layer 2 CommunicatingMarmoset -> Layer 3 CorticalColumnScaling`.
- **$PV^+$ Inhibitory Maturation (`PRE -> OPEN`):** Ramp Lie-algebra dissipative relaxation $\gamma_g(t) \in [\gamma_{\min}, \gamma_{\text{CP}}]$ and engage Haar-calibrated TRN sharpening ($\beta_h = D / \sqrt{d_h}$), suppressing internal noise relative to stimulus-driven excitation while opening peak plasticity $\eta_g$.
- **Perineuronal Net Closure (`OPEN -> PNN_LOCKED`):** Once EMA prediction-error surprise and the ganglion's *Plato's Key* orthogonal Procrustes tap residual stay below $\varepsilon_{\text{CP}}$ across $W$ consecutive NREM cycles, lock the core chart and baseline couplings ($\eta_g \leftarrow 0$) and promote its anchor keys $\mathbf{K}_g$ into `Holon`'s protected joint-nullspace set—guaranteeing **`0.0` inner-ring regression (`test_07`)**.

---

## Mechanism 2 — Fixed-Envelope Zero-Shock Spinor Morphogenesis, Immature Hyper-Excitability & `SRigL` Spine Triage

To grow, split, and prune spinors inside each `Holosphere` **without dynamic tensor reallocations or L1/SMEM cache spills**:

### 2.1 Pre-Allocated Constant-Envelope Pool
Reserve $N_{\max} = N_{\text{mature}} + N_{\text{immature}} + N_{\text{dormant}}$ `float4`-aligned spinor slots (`32–48 KiB` fixed), plus a compact `128–256 B` metadata block holding per-spinor `age_i` (FP16) and constant fan-in `SRigL` neighbor indices ($F$ active incoming edges per spinor). Dormant slots have $\mathbf{W}_{\text{out}, i} \equiv \mathbf{0}$.

### 2.2 Mandatory **Dual `GradMax`** on Unit-Norm Spinor Manifolds ($S^3 / S^{D-1}$)
Given auxiliary gradient-activation cross-covariance $\mathbf{G}_{\text{aux}} = \mathbb{E}[\frac{\partial \mathcal{L}}{\partial \mathbf{z}_{\ell+1}} \mathbf{h}_{\ell-1}^\top] = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$:
- **Why published Primal `GradMax` (Evci et al., ICLR 2022) fails on unit spinors:** Primal `GradMax` sets $\mathbf{W}_{\text{in}}^{\text{new}} = \mathbf{0}$ and relies on $f(\mathbf{0}) = \mathbf{0}$ for zero Step-0 shock. Because every `Holosphere` spinor satisfies $\|q_i\|_2 \equiv 1$, **a unit spinor can never output $\mathbf{0}$**—so nonzero $\mathbf{W}_{\text{out}}^{\text{new}}$ injects $O(1)$ Step-0 perturbation!
- **Exact Dual `GradMax` Solution:** Set **outgoing weights $\mathbf{W}_{\text{out}}^{\text{new}} \equiv \mathbf{0}$** (guaranteeing exact **`step_0_output_diff == 0.0` on any manifold**: $S^3, S^2, S^7, \mathbb{H}^3$), and initialize **incoming weights** to the top-$k$ **right singular vectors** $\mathbf{W}_{\text{in}}^{\text{new}} = \frac{c}{\sqrt{k}}\mathbf{V}_{:k}^\top$ maximizing $\|\nabla_{\mathbf{W}_{\text{out}}^{\text{new}}}\mathcal{L}\|_F^2 = \|\mathbf{G}_{\text{aux}} (\mathbf{W}_{\text{in}}^{\text{new}})^\top\|_F^2$!

### 2.3 Symmetric $\mathfrak{su}(2)$ Splitting Matrix (`Splitting Steepest Descent` / `Firefly`)
Grounded in Wu, Wang, & Liu (NeurIPS 2019, 2020): when an existing spinor $i^*$ is overloaded (negative minimum eigenvalue $\lambda_{\min}(\mathbf{S}_{i^*}) < -\tau_{\text{split}}$ of the second-order splitting matrix $\mathbf{S}_{i^*}$), split $i^* \to (i^*, i_{\text{new}})$ with halved outgoing weights ($\tfrac{1}{2}\mathbf{w}_{\text{out}, i^*}$) and symmetric tangent perturbations:
$$q_{\pm}^{(0)} = \mathrm{cay}_{\mathrm{SU}(2)}\!\left(\pm \epsilon\,\mathbf{v}_{\min}\right)\, q_{i^*}^{(0)},$$
preserving exact output as $\epsilon \to 0^+$ while achieving optimal $O(\epsilon^2)$ saddle escape.

### 2.4 Immature Hyper-Excitability & Constant-Fan-In `SRigL` REM Spine Pruning
- Newly woken spinors (`age_i < tau_mat`) carry an excitability bonus $(1 + \kappa_{\text{exc}} e^{-\text{age}_i/\tau_{\text{mat}}})$ and elevated plasticity $\eta_i = \eta_0 e^{-\text{age}_i/\tau_{\text{mat}}}$ (Aimone, Deng, & Gage, *Neuron* 2011; `NICE`, CVPR 2024), preferentially capturing novel residuals while mature spinors stay frozen.
- During REM sleep, constant-fan-in **`SRigL`** (Lasby et al., ICLR 2024) + **Li et al. (*Nat. Neurosci.* 2017)** bimodal spine triage prunes the bottom-$k$ unlocked weak edges (`|J_ij|`) and regrows $k$ inactive edges at top gradient directions initialized to `0.0` (exact Step-0 invariance). Dead immature spinors recycle back to `dormant` (Dohare et al., *Nature* 2024; Kong & Sutton, Aug 2026 `arXiv:2608.01475`), keeping `Holosphere` memory strictly constant.

### 2.5 Directed Acyclic Simplex Motif Bias, Sink-Spinor Readout Taps & $\chi_3$ Telemetry (`+0 B`, Reimann et al., 2017)
Grounded in **Reimann, Hess, Markram, et al. (*Front. Comput. Neurosci.* 2017)** (Blue Brain algebraic topology of neocortical microcircuits), bias constant-fan-in `SRigL` initialization and REM spine regrowth toward **transitive directed acyclic $k$-simplices** without increasing state bytes:
- **Motif & cavity rule:** Prefer directed transitive closure ($a \to b,\; b \to c \implies a \to c$, ordered `N_content -> N_status` / `L2/3 -> L5/6`) while penalizing reciprocal 2-cycles ($a \leftrightarrow b$). This breaks Vainberg reciprocity ($J \neq J^\top$) directly in the sparse graph topology and maintains homological cavities ($\beta_1, \beta_2 > 0$) between cliques—supporting non-trivial phase-winding loops during Wake `K`-step deliberation before `GenericLyapunovHalter` settles.
- **Sink-spinor readout placement:** Designate the highest-dimension directed-simplex **sink spinors ($v_k$)** as the anchor inputs ($\mathbf{a}_1, \mathbf{a}_2, \mathbf{a}_3$) for `EquivariantFrameReadout` and wave-bus taps, matching Reimann et al.'s finding that neural pair correlation rises monotonically with simplex dimension and proximity to the sink $v_k$.
- **Compute guard (no hot-loop persistent homology):** Never compute high-order persistent homology ($\beta_5 \dots \beta_{11}$, which explodes combinatorially) inside forward loops. Instead, track lightweight $O(N_c F^2)$ directed triangle/tetrahedron counts via the truncated directed Euler characteristic $\chi_3 = |V| - |E| + |\Delta^2| - |\Delta^3|$ strictly inside offline tests (`test_14`) and REM `SRigL` audits.

---

## Mechanism 3 — `< 256 B` Activity-Dependent Wave-Bus Myelination (`OMP-1`)

Grounded in Pajevic, Basser, & Fields (2014), Fields (*Nat. Rev. Neurosci.* 2015), and **Pajevic, Plenz, Basser, & Fields (*eLife* 2023, `OMP-1`)**: in oscillatory networks, a small conduction-delay mismatch shifts phase by $\Delta\phi = \omega\tau \approx \pi$, turning constructive interference into destructive annihilation.

- Assign each ganglion tract $g$ one learnable myelin thickness scalar $M_g \in [0, 1]$ (`< 256 B` total state):
  $$\tau_g(M_g) = \frac{L_g}{v_{\min} + (v_{\max} - v_{\min})\,M_g}, \qquad R_{g,m}(M_g) = \mathrm{cay}_{\mathrm{SU}(2)}\!\left(-\frac{\omega_m \tau_g(M_g)}{2}\,\mathbf{e}_3\right) \in \mathrm{SU}(2),$$
  applied in-register (zero SFU, 1 scalar div) across the `512` `SU(2)` GHRR blocks of `HolographicWaveBus`.
- **Local `OMP-1` Phase-Synchronization Update (Zero BPTT):** During Encode half-cycles ($\phi_{\text{slow}} \in [0, \pi)$), if ganglion $g$ participates in the TRN-gated active coalition $\mathcal{K}_{\text{active}}$ and arrives phase-lagged ($\Delta\phi_g < 0$) relative to the pooled coalition wave:
  $$M_g \leftarrow \mathrm{clip}_{[0,1]}\!\left(M_g + \eta_{\text{myelin}}\,\mathbb{I}[g \in \mathcal{K}_{\text{active}}]\,\max(0, -\sin\Delta\phi_g) - \lambda_R(M_g - M_0)\right).$$
  Correlated lagging pathways myelinate automatically ($M_g \uparrow \implies \tau_g \downarrow$), locking phase coherence without BPTT while leaving uncorrelated tracts untouched.
  *(**v1.3 Three-Factor Upgrade:** see [`NEUROMODULATION_AND_LOCAL_CREDIT.md`](NEUROMODULATION_AND_LOCAL_CREDIT.md) §4.1 — `OMP-1` thickening is gated by Yagishita-delayed $\max(0, \delta_t^{\mathrm{DA}})$ (`6 B/tract` = `72 B` across 12 ganglia) so unrewarded repetitive tics never thicken myelin.)*

---

## Mechanism 4 — Dual-Signal `NORACL` `Holon` `AutoMitosis` (`IMMATURE_NURSERY -> MATURE_ANCHOR`)

Grounded in **Raghunathan et al. (Apr 2026, `NORACL`, `arXiv:2604.27031`)**, `FedAlphaEdit` (`arXiv:2610.11033`), Dual `GradMax`, and Li et al. (2017):

1. **Dual Saturation Trigger (Post-SHY Only):** Spawn a daughter `Holon` channel during NREM *only* after SHY SVD compaction **and** only when *both* fire simultaneously:
   - *Plasticity saturation:* $\mathrm{rank}(\mathbf{K}_{\text{joint}}) / d_k \ge 0.50$ (or `>= 0.85` pre-delete guard).
   - *Representational saturation:* verified `SurpriseGate` conformal residual exceeds $\tau_{\text{ACI}}$.
2. **Zero-Shock Joint-Nullspace `IMMATURE_NURSERY` Initialization:** New channel starts with $\Delta\mathbf{W}_{\text{out}}^{(0)} = \mathbf{0}$ (`0.0` Step-0 diff) and incoming subspace basis aligned to top right singular vectors of $\mathbf{G}_{\text{surprise}}\,\mathbf{P}_{\text{joint}}$, carrying a transient routing bonus $+\Delta\beta_{\text{nursery}} e^{-\text{age}/\tau_{\text{mat}}}$.
3. **Bimodal REM Triage & Hard `4.00 MiB` `MoRAM` L2 Ceiling:**
   - *Prune:* Unverified/contradictory nursery traces failing the 4-stage REM commit gate (`test_06`) are deleted in place via `0.85` rank-guarded oblique `forget_episode()`, recycling empty slots.
   - *Stabilize & Lock:* Verified traces graduate to frozen `MATURE_ANCHOR` keys ($\mathbf{K}_\tau \leftarrow [\mathbf{K}_\tau, \mathbf{k}_{\text{verified}}]$) bound to a readable Micro-English gloss (`test_13`).
   - *(**v1.3 Survival Upgrade:** see [`NEUROMODULATION_AND_LOCAL_CREDIT.md`](NEUROMODULATION_AND_LOCAL_CREDIT.md) §4.2 — newborn spinors and `IMMATURE_NURSERY` channels accumulate Yagishita-delayed NMDA coincidence credit $S_u(t)$ and undergo **Tashiro (2006) cohort-competitive REM triage** with quiescent-period idle protection.)*
   - *Hard Memory Guarantee:* Active GPU L2 memory remains strictly capped at **`128 KiB` centroids + `<= 256 x 16 KiB` LRU hot channels = `~4.14 MiB <= 4.25 MiB`**, spilling cold mature channels to `0o600` NVMe storage.

---

## Verified Bibliography

- Achille, A., Rovere, M., & Soatto, S. (2019). Critical Learning Periods in Deep Networks. *ICLR 2019*, `arXiv:1711.08856`.
- Aimone, J. B., Deng, W., & Gage, F. H. (2011). *Neuron*, 70(4), 589–596.
- Chen, T., Goodfellow, I., & Shlens, J. (2016). Net2Net. *ICLR 2016*, `arXiv:1511.05641`.
- Dohare, S., Hernandez-Garcia, J. F., Lan, Q., et al. (2024). Loss of plasticity in deep continual learning. *Nature*, 632, 768–774.
- Evci, U., Gale, T., Menick, J., Castro, P. S., & Elsen, E. (2020). RigL. *ICML 2020*, `arXiv:1911.11134`.
- Evci, U., van Merriënboer, B., Unterthiner, T., Pedregosa, F., & Vladymyrov, M. (2022). GradMax. *ICLR 2022*, `arXiv:2201.05125`.
- Fields, R. D. (2015). A new mechanism of nervous system plasticity: activity-dependent myelination. *Nat. Rev. Neurosci.*, 16(12), 756–767.
- Gurbuz, M. B., Moorman, J. M., & Dovrolis, C. (2024). NICE. *CVPR 2024*, pp. 27285–27295.
- Hammouamri, I., Khalfaoui-Hassani, I., & Masquelier, T. (2024). DCLS learnable delays. *ICLR 2024*, `arXiv:2306.17670`.
- Han, B., Zhao, F., Sun, Y., Pan, W., & Zeng, Y. (2025). `arXiv:2504.05621`.
- Hensch, T. K. (2005). Critical period plasticity in local cortical circuits. *Nat. Rev. Neurosci.*, 6(11), 877–888.
- Huttenlocher, P. R., & Dabholkar, A. S. (1997). *J. Comp. Neurol.*, 387(2), 167–178.
- Kong, J. M., & Sutton, R. S. (2026). Plasticity of Growing and Elastic Neural Networks in Online Continual Learning. `arXiv:2608.01475`.
- Kubik, J., Jarvis, D., & Mei, J. (2026). Critical Period Order Shapes Representational Learning in Connected Sensory Pathways. `arXiv:2612.36985`.
- Lasby, M., Golubeva, A., Evci, U., Nica, M., & Ioannou, Y. (2024). SRigL. *ICLR 2024*, `arXiv:2307.02260`.
- Li, W., Ma, L., Yang, G., & Gan, W.-B. (2017). REM sleep selectively prunes and maintains new synapses. *Nat. Neurosci.*, 20(3), 427–437.
- Pajevic, S., Basser, P. J., & Fields, R. D. (2014). *Neuroscience*, 276, 135–147.
- Pajevic, S., Plenz, D., Basser, P. J., & Fields, R. D. (2023). OMP-1 oligodendrocyte myelin plasticity. *eLife*, 12, e81982.
- Raghunathan, K. C., Metzner, C., Kriener, L., & Payvand, M. (2026). NORACL. `arXiv:2604.27031`.
- Reimann, M. W., Nolte, M., Scolamiero, M., Turner, K., Perin, R., Chindemi, G., Dłotko, P., Levi, R., Hess, K., & Markram, H. (2017). Cliques of Neurons Bound into Cavities Provide a Missing Link between Structure and Function. *Front. Comput. Neurosci.*, 11, 48. DOI: `10.3389/fncom.2017.00048`.
- Sydnor, V. J., Larsen, B., Bassett, D. S., et al. (2021). *Neuron*, 109(18), 2820–2846.
- Tononi, G., & Cirelli, C. (2014). *Neuron*, 81(1), 12–34.
- Wu, L., Wang, D., & Liu, Q. (2019). Splitting Steepest Descent. *NeurIPS 2019*, `arXiv:1910.02366`.
- Wu, L., Liu, B., Stone, P., & Liu, Q. (2020). Firefly Neural Architecture Descent. *NeurIPS 2020*, `arXiv:2102.08574`.
- Yildirim, M. O., Gok Yildirim, E. C., Sokar, G., Mocanu, D. C., & Vanschoren, J. (2024). *CPAL 2024*, `arXiv:2308.14831`.
