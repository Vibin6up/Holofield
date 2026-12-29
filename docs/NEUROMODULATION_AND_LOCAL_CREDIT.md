# Three-Factor Neuromodulatory Reward, `OpAL*` Gating & Zero-BPTT Local Credit Specification

**Status:** Engineering Design Specification (`v1.3`, December 27, 2026)  
**Target Module:** `holofield/neuromodulation.py` (integrating with `holosphere.py`, `wave_bus.py`, `growth.py`, `holon.py`, and `connectome.py`)  
**Parent Spec:** [`../BLUEPRINT.md`](../BLUEPRINT.md) §3.7 · **License:** Apache License, Version 2.0 (`Copyright 2026 Michael Rainwater`)

> **Epistemic Framing:** Dopamine, norepinephrine, acetylcholine, oxytocin, and striatal D1/D2 pathways below are modeled strictly as **testable computational priors** for local, zero-BPTT credit assignment inside consumer cache budgets (`< 2.5 KiB` total neuromodulatory state)—not claims of subjective emotion or literal biochemistry.

---

## 1. Four-Factor Division of Labor (`< 2.5 KiB` Total State)

Separating **genesis**, **tagging**, **signed verdict**, and **global mode switching** prevents two classic pathologies: (a) unsigned surprise alone cannot distinguish *food* from *danger*, and (b) pure Hebbian repetition without reward gating myelinates and locks useless motor tics.

| Modulator Signal | `Holofield` Source | Primary Role | State Footprint |
| :--- | :--- | :--- | :--- |
| **`NE` (Genesis / Arousal)** | Conformal `SurpriseGate` + `cerebellar_predictor` shock | Wakes dormant `immature` spinors (`Dual GradMax`) & opens `NORACL` `IMMATURE_NURSERY` slots *before* reward verdict arrives. | Reuses existing `SurpriseGate` |
| **Eligibility Trace ($\tilde{e}_{ij}$)** | Synapse-/tract-local Yagishita band-pass filter | Tags recently active pathways as *"awaiting verdict"* over a strict causal delay (`Δt ∈ [1, 3]` steps, zero gain at `Δt = 0`). | `2` FP16 scalars/tract (`OMP-1`) + `SRigL` active edges |
| **`DA` (Signed RPE, $\delta_t^{\mathrm{DA}}$)** | `interoceptive_drive` + `basal_action_gate` (VTA/Striatum) | Reinforces `D1 Go`, strengthens `D2 No-Go` avoidance on harm (keeping factual `Holon` recall intact), gates `OMP-1` myelination, and stamps Tashiro survival credit. | `< 64 B` (`V` critic + `OpAL*` Beta meta-critic) |
| **`ACh` (Mode Gate)** | `HomeostaticSleepController` | High-`ACh` Wake external encoding vs. low-`ACh` NREM-SHY replay vs. high-`ACh`/zero-`NE` REM shadow recombination & pruning. | Reuses `sleep_controller` |

### Yagishita Delayed Band-Pass Eligibility Trace (`0.3–2.0 s` Biological Window)
Grounded in Frémaux & Gerstner (2016), Gerstner et al. (2018), and **Yagishita et al. (*Science* 2014)**—which proved dopamine triggers structural spine enlargement *strictly* when arriving `0.3–2.0 s` *after* pre/post pairing (peak `~0.6 s`, failing at $\Delta t \le 0$):
$$e_{ij}^{\mathrm{rise}}(t) = \alpha_r e_{ij}^{\mathrm{rise}}(t-1) + F_{ij}(t), \qquad e_{ij}^{\mathrm{slow}}(t) = \alpha_d e_{ij}^{\mathrm{slow}}(t-1) + F_{ij}(t),$$
$$\tilde{e}_{ij}(t) = \max\!\left(0,\, e_{ij}^{\mathrm{slow}}(t-1) - e_{ij}^{\mathrm{rise}}(t-1)\right), \qquad \Delta w_{ij}(t) = \eta\,\tilde{e}_{ij}(t)\,M^{\mathrm{3rd}}(t).$$
- **Strict causal lag invariant:** Evaluating at `t-1` guarantees **zero gain at $\Delta t = 0$**, preventing zero-lag self-reinforcement echoes and locking cleanly to Stage `D0`'s contingent social feedback window (`Δt ∈ [1, 3]` steps). When $M^{\mathrm{3rd}}(t) = 0$ (unrewarded tic or yoked non-contingent playback), $\Delta w_{ij}(t) \equiv 0$.

---

## 2. Multi-Drive Homeostatic RL + Oxytocin-VTA Prosocial Gating

Grounded in **Keramati & Gutkin (*eLife* 2014)**, **Yoshida et al. (*PNAS Nexus* 2024; *Curr. Opin. Behav. Sci.* 2025 `arXiv:2507.04998`)**, and **Hung et al. (*Science* 2017 — PVN oxytocin gating VTA dopamine for prosocial reward)**:

Given `interoceptive_drive` physiological vector $\mathbf{H}_t = [\mathrm{Hunger}_t,\, \mathrm{Thirst}_t,\, P_{\mathrm{sleep},t}]^\top$ with setpoints $\mathbf{H}^*$ and convex drive exponent parameters $n > m \ge 1$ (default `n = 4, m = 2`):
$$D(\mathbf{H}_t) = m\!\left(\sum_{i=1}^{3} w_i \left|h_{i,t} - h_i^*\right|^n\right)^{\!\frac{1}{m}}.$$
Because $n > m$, marginal relief grows superlinearly with deficit—automatically prioritizing whichever drive is most urgent and producing positive barter surplus when trading low-deficit `food` for high-deficit `drink`.

The unified grounded VTA reward signal combines **self homeostatic relief**, **oxytocin-gated partner relief**, and **cerebellar predictive mastery** (learning progress, not raw noise):
$$r_t^{\mathrm{VTA}} = \underbrace{\left[D(\mathbf{H}_{t-1}^{\mathrm{self}}) - D(\mathbf{H}_t^{\mathrm{self}})\right]}_{\text{self HRL}} + \underbrace{g_{\mathrm{OXT}}(t)\left[\hat{D}(\hat{\mathbf{H}}_{t-1}^{\mathrm{partner}}) - \hat{D}(\hat{\mathbf{H}}_t^{\mathrm{partner}})\right]}_{\text{PVN-OXT}\to\text{VTA social\_other\_tracker}} + \underbrace{\kappa_{\mathrm{prog}}\,\Delta\mathcal{E}_{\mathrm{CB}}(t)}_{\text{predictive mastery}},$$
where $g_{\mathrm{OXT}}(t) = w_{\mathrm{prosocial}} \cdot \sigma(\mathrm{contingency}_{\Delta t \in [1,3]}) \cdot (1 - \mathbb{I}[\mathrm{danger}])$ opens strictly during contingent non-threat social interaction, and $\delta_t^{\mathrm{DA}} = r_t^{\mathrm{VTA}} + \gamma_{\mathrm{RL}} V(\mathbf{s}_{t+1}) - V(\mathbf{s}_t)$ updates the critic $V(\mathbf{s}_t) \leftarrow V(\mathbf{s}_t) + \alpha_c \delta_t^{\mathrm{DA}}$.

---

## 3. Striatal `OpAL*` D1 (`Go`) / D2 (`No-Go`) Opponent Gate

Grounded in Frank, Seeberger, & O'Reilly (*Science* 2004), Collins & Frank (*Psychol. Rev.* 2014), and **Jaskir & Frank (*eLife* 2023, `OpAL*`)**:

1. **Three-Factor Self-Multiplicative Opponent Updates** (initialized $G_0 = N_0 = 1$):
   $$G_{t+1}(s,a) = \mathrm{clip}_{[\epsilon, G_{\max}]}\!\left(G_t(s,a) + \alpha_G\,G_t(s,a)\,\delta_t^{\mathrm{DA}}\,\tilde{e}_t(s,a)\right),$$
   $$N_{t+1}(s,a) = \mathrm{clip}_{[\epsilon, N_{\max}]}\!\left(N_t(s,a) + \alpha_N\,N_t(s,a)\,(-\delta_t^{\mathrm{DA}})\,\tilde{e}_t(s,a)\right).$$
   - **Fact-Preserving Avoidance:** When $\delta_t^{\mathrm{DA}} < 0$ (e.g., walking into `danger` or interrupting a partner), `D2 No-Go` ($N_t$) suppresses the motor/vocal policy **without erasing factual memory** stored in `Holon` (*"`danger east` hurts"* stays `100%` recallable).
2. **`OpAL*` Beta Meta-Critic & Dynamic Tonic Richness (`+16 B` State):**
   Maintain leaky Beta counts $(\eta_t^+, \eta_t^-)$ of outcome signs ($\eta_{t+1}^+ = \zeta\eta_t^+ + \mathbb{I}[\delta_t^{\mathrm{DA}} > 0]$, $\eta_{t+1}^- = \zeta\eta_t^- + \mathbb{I}[\delta_t^{\mathrm{DA}} \le 0]$) with mean $\hat{\mu}_t = \frac{\eta_t^+}{\eta_t^+ + \eta_t^-}$ and variance $\hat{\sigma}_t^2$:
   $$\rho_t = \mathbb{I}[\hat{\sigma}_t < \sigma_{\mathrm{conf}}]\,S\,(\hat{\mu}_t - 0.5), \qquad \beta_g(\rho_t) = \beta\max(0, 1 + \rho_t), \qquad \beta_n(\rho_t) = \beta\max(0, 1 - \rho_t),$$
   $$\mathrm{Act}_t(s,a) = \beta_g(\rho_t)G_t(s,a) - \beta_n(\rho_t)N_t(s,a).$$
3. **`basal_action_gate.pag_vocal_gate` Integration:**
   $$\mathrm{Gate}_{\mathrm{PAG}}(u) = \mathbb{I}\!\left[\mathrm{Act}_t(s,u) > \theta_{\mathrm{PAG}}\right] \cdot \mathrm{PVMN}_t \cdot \mathbb{I}\!\left[\cos_{\mathrm{corollary}}(\hat{\mathbf{u}}) \ge \tau_{\mathrm{self}}\right].$$
   Under yoked non-contingent control (`D0`), $\delta_t^{\mathrm{DA}}$ misses the Yagishita trace window $\implies \rho_t < 0 \implies \beta_n > \beta_g$, automatically suppressing ungrounded babble.

---

## 4. Three-Factor `OMP-1` Myelination & Tashiro Cohort-Competitive NMDA Survival

### 4.1 Dopamine-Gated `OMP-1` Myelination (`6 B/tract` = `72 B` Across 12 Ganglia)
Upgrades two-factor `OMP-1` ([`NEURAL_GROWTH_AND_MORPHOGENESIS.md`](NEURAL_GROWTH_AND_MORPHOGENESIS.md) §3) so repetitive unrewarded tics never thicken myelin:
$$e_g^{\mathrm{myelin}}(t) = \alpha_d e_g^{\mathrm{myelin}}(t-1) + \mathbb{I}[g \in \mathcal{K}_{\mathrm{active}}(t)]\max(0, -\sin\Delta\phi_g(t)),$$
$$M_g \leftarrow \mathrm{clip}_{[0,1]}\!\left(M_g + \eta_{\mathrm{myelin}}\,\max(0, \delta_t^{\mathrm{DA}})\,\tilde{e}_g^{\mathrm{myelin}}(t) - \lambda_R(M_g - M_0)\right).$$
Only coalitions whose phase-lagged broadcast *causally precedes* homeostatic or prosocial reward within the Yagishita window thicken myelin ($M_g \uparrow \implies \tau_g \downarrow$).

### 4.2 Tashiro (2006) Cohort-Competitive NMDA Survival Credit
For newborn `immature` spinors (`Holosphere`) and `IMMATURE_NURSERY` channels (`Holon` `AutoMitosis`), accumulate NMDA coincidence survival credit $S_u(t)$ during $\mathrm{age}_u \in [T_{\mathrm{open}}, T_{\mathrm{mat}}]$:
$$\Phi_{\mathrm{NMDA}}(u,t) = |\langle \mathbf{q}_{\mathrm{pre}}(t), \mathbf{q}_u(t) \rangle| \cdot \mathbb{I}[|\langle \mathbf{q}_{\mathrm{pre}}(t), \mathbf{q}_u(t) \rangle| > \theta_{\mathrm{Mg}^{2+}}],$$
$$S_u(t) = (1 - \lambda_S)S_u(t-1) + \tilde{\Phi}_{\mathrm{NMDA}}(u,t)\cdot \max\!\left(0,\,\delta_t^{\mathrm{DA}} + \kappa_{\mathrm{surp}}\,\mathcal{I}_{\mathrm{ACI}}(t)\right).$$
During REM sleep, evaluate $S_u$ against the maturing cohort mean $\bar{S}_{\mathrm{cohort}}$:
- **Quiescent-Period Safety (Tashiro global-blockade invariant):** If $\bar{S}_{\mathrm{cohort}} < \varepsilon_{\mathrm{idle}}$, pause apoptosis timers so valid nursery units are never killed simply because the environment was quiet.
- **Competitive Apoptosis vs. Anchor Graduation:** When $\bar{S}_{\mathrm{cohort}} \ge \varepsilon_{\mathrm{idle}}$, units with $S_u < \theta_{\mathrm{surv}}\bar{S}_{\mathrm{cohort}}$ or failing the 4-stage REM gate are recycled (`dormant` with $\mathbf{W}_{\mathrm{out}} \equiv \mathbf{0}$ or oblique `forget_episode()`), while high-$S_u$ verified units graduate to `MATURE_ANCHOR` (`0.0` drift).

---

## 5. Zero-BPTT Local Credit Assignment ($O(1)$ Loop Memory)

### 5.1 Intra-Step Equilibrium: 1-Step Tangent-Cayley `JFB` / Phantom Gradient
Grounded in **Fung et al. (AAAI 2022, `arXiv:2103.12803`)** and **Geng et al. (NeurIPS 2021, `arXiv:2111.05177`)**:
- Run all $K = 64\text{--}128$ damped Cayley-Kuramoto-Lohe loops inside `no_grad()` until `GenericLyapunovHalter` converges to $q_g^\star = \mathrm{stop\_grad}(q_g^{(K)})$ (`0` stored loop activations inside the `32–48 KiB` core).
- Evaluate **1** differentiable Cayley step $\hat{q}_g = T_\Theta(q_g^\star; c_g)$ to obtain the local sensitivity $p_\Theta^{\mathrm{JFB}} = (\partial T_\Theta / \partial \Theta)^\top \nabla_{\hat{q}}\mathcal{L}$.
- **Strict descent guarantee (Theorem 3.1, Fung et al. 2022):** Under contraction $\|J_T(q^\star)\|_{\mathrm{op}} \le \kappa < 1$, $\langle p_\Theta^{\mathrm{JFB}}, \nabla_\Theta^{\mathrm{IFT}}\mathcal{L} \rangle \ge \frac{1-\kappa}{(1+\kappa)^2}\|p_\Theta^{\mathrm{JFB}}\|_2^2 > 0$ with `0` Jacobian inversions.

### 5.2 Inter-Step Temporal Credit: `RFLO`/`e-prop` + `G3F` Grouped-Eigenvalue Wave-Bus Traces
Grounded in **Murray (*eLife* 2019 `RFLO`)**, **Bellec, Scherr, et al. (*Nat. Commun.* 2020 `e-prop`)**, **Zucchet et al. (NeurIPS 2023)**, and **Aslanoğlu (Dec 2026, `G3F`)**:
- On each `Holosphere`'s constant-fan-in `SRigL` active edges, propagate the 1-step JFB sensitivity forward at the ganglion's `Murray–Chaudhuri` rate $\gamma_g = \gamma_{\max}(\gamma_{\min}/\gamma_{\max})^{h_g}$:
  $$\mathbf{E}_{ij}^{(g)}(t) = (1 - \gamma_g)\mathbf{E}_{ij}^{(g)}(t-1) + \gamma_g\boldsymbol{\psi}_{ij}^{(g)}(t), \qquad \Delta J_{ij}^{(g)}(t) = \mathbb{I}[\mathrm{cp\_state}_g = \mathrm{OPEN}]\,\eta_g\,\mathbf{L}_{g,i}(t)\cdot \tilde{\mathbf{E}}_{ij}^{(g)}(t),$$
  where $\mathbf{L}_{g,i}(t)$ combines Phase-II `SLN` top-down predictive error with $\delta_t^{\mathrm{DA}}$.
- On `HolographicWaveBus`, because all $M = 1024$ modes share `L = 8` RNS frequencies and `2` DIWD decay bands, **`G3F` grouped-eigenvalue trace collapse** needs only **`8–10` trace slots per tap (`< 512 B` total)** for exact zero-BPTT wave-bus eligibility.

---

## Verified Bibliography

- Aslanoğlu, G. (2026). Training Complex Linear Recurrent Units Online with Grouped Eigenvalues (`G3F`). Dec 2026 preprint.
- Bellec, G., Scherr, F., Subramoney, A., Hajek, E., Salaj, D., Legenstein, R., & Maass, W. (2020). `e-prop`. *Nature Communications*, 11, 3625. DOI: `10.1038/s41467-020-17236-y`.
- Collins, A. G. E., & Frank, M. J. (2014). Opponent Actor Learning (`OpAL`). *Psychological Review*, 121(3), 337–366. DOI: `10.1037/a0037015`.
- Frank, M. J., Seeberger, L. C., & O'Reilly, R. C. (2004). *Science*, 306(5703), 1940–1943. DOI: `10.1126/science.1102941`.
- Frémaux, N., & Gerstner, W. (2016). *Front. Neural Circuits*, 9, 85. DOI: `10.3389/fncir.2015.00085`.
- Fung, S. W., Heaton, H., Li, Q., McKenzie, D., Osher, S., & Yin, W. (2022). `JFB`: Jacobian-Free Backpropagation. *AAAI-22*, 36(6), 6648–6656 (`arXiv:2103.12803`). DOI: `10.1609/aaai.v36i6.20619`.
- Geng, Z., Zhang, X.-Y., Bai, S., Wang, Y., & Lin, Z. (2021). On Training Implicit Models (Phantom Gradients). *NeurIPS 2021*, 34, 24247–24260 (`arXiv:2111.05177`).
- Gerstner, W., Lehmann, M., Liakoni, V., Corneil, D., & Brea, J. (2018). *Front. Neural Circuits*, 12, 53. DOI: `10.3389/fncir.2018.00053`.
- Hung, L. W., Neuner, S., Polepalli, J. S., et al. (2017). Oxytocin in VTA gates social reward. *Science*, 357(6358), 1406–1411. DOI: `10.1126/science.aan4994`.
- Jaskir, A., & Frank, M. J. (2023). `OpAL*`. *eLife*, 12, e85107. DOI: `10.7554/eLife.85107`.
- Keramati, M., & Gutkin, B. (2014). Homeostatic reinforcement learning. *eLife*, 3, e04811. DOI: `10.7554/eLife.04811`.
- Liu, B., Wang, R., Wu, L., Feng, Y., Stone, P., & Liu, Q. (2025). `Longhorn`. *ICLR 2025*, `arXiv:2407.14207`.
- Murray, J. M. (2019). `RFLO`. *eLife*, 8, e43299. DOI: `10.7554/eLife.43299`.
- Pinchetti, L., et al. (2025). `PCX`. *ICLR 2025*, `arXiv:2407.01163`.
- Potter, T., & Rhodes, O. (2026). `tPC-RTRL`. `arXiv:2602.18131`.
- Tashiro, A., Sandler, V. M., Toni, N., Zhao, C., & Gage, F. H. (2006). *Nature*, 442(7105), 929–933. DOI: `10.1038/nature05028`.
- Yagishita, S., Hayashi-Takagi, A., Ellis-Davies, G. C. R., et al. (2014). *Science*, 345(6204), 1616–1620. DOI: `10.1126/science.1255514`.
- Yoshida, N., Arikawa, E., Kanazawa, H., & Kuniyoshi, Y. (2024). *PNAS Nexus*, 3(12), pgae540. DOI: `10.1093/pnasnexus/pgae540`.
- Yoshida, N., Sprekeler, H., & Gutkin, B. (2025). *Curr. Opin. Behav. Sci.*, 66, 101611 (`arXiv:2507.04998`).
- Zucchet, N., Meier, R., Schug, S., Mujika, A., & Sacramento, J. (2023). *NeurIPS 2023*, 36 (`arXiv:2305.15947`).

---

## 6. Phase 1 Upgrades (`v2.10.0`): Neuromodulator Quadrant, `SF&GPI`, Active Sleep & `S2-iPC-JFB`

1. **4-Neuromodulator Quadrant + Astrocytic Metaplasticity (`+88 B` @ 14 ganglia):**
   - `NeuromodulatorQuadrant` (`32 B`, FP32[8]) in `holofield/neuromodulation.py` tracks `ACh` (expected uncertainty gating `HolographicWaveBus` `g_encode = 0.5 + ACh`, `g_retrieve = 1.5 - ACh`; neutral `1.0/1.0` at default `0.5`), `NE` (Bayesian hazard ratio driving `flush_slow_on_ne()`, `OpALStarGate.apply_ne_reset()`, `astro.unlock_on_ne()`, `Yagishita` trace reset, and autonomous rule-flip resets in `observe_key_mismatch()` with zero hardcoded rule shift vectors), and `5-HT` (Harkin et al., *Nature* 2025 prospective value modulating `gamma_rl ∈ [0.65, 0.97]` and `beta_n_scale`).
   - `AstrocytePurinergicState.m_astro` (`56 B` @ 14 ganglia; existing `buf` stays strictly `96 B` @ 12 ganglia) stabilizes rewarded tracts until unlocked by `NE`.
2. **Belief-Space `SF&GPI` (`4 KiB`) + 4-Slot Event-Gated Option Ring (`448 B < 1 KiB`):**
   - `BeliefSuccessorFeatures(d_phi=32)` (`M_SR`: `32×32` FP32 = `4,096 B`) supplies `v_curr, v_next` to `compute_vta_rpe()` so epistemic partner answers fire positive TD dopamine at the `Δt = 2` Yagishita peak (`> 0.40`).
   - `OptionEligibilityRing(max_slots=4, feat_dim=24)` protects delayed communicative intents (`EPISTEMIC_ANSWER`, `DOOR_UNLOCK`, `COOP_BARTER`) from eviction until their matching event boundary releases discounted `γ^(t-t0)` credit.
3. **Active Bidirectional NREM-SWR + Tag-Selective SHY + 1-Hop Counterfactual REM:**
   - `HomeostaticSleepController` records detached FP32 CPU transitions in a bounded `256`-entry `episodic_ring`, executes `EVB = Gain × Need` prioritized `REVERSE_SWR` / `FORWARD_SWR` replay (`run_nrem_evb_replay()`), applies `tag_selective_shy_downscale()` with `<= 1e-12` protected drift, and runs 1-hop GHRR Resonator counterfactual REM (`run_active_counterfactual_rem()`) under all **4 hard guards**:
     1. Depth-1 Grounded Parent Rule (`source_tag == "SELF_PERCEPT"` only),
     2. `NE == 0` & strict `DREAM_SYNTHETIC` quarantine in `Holon.quarantine_episodes`,
     3. Resonator cycle-consistency `>= 0.85` + glial plausibility rejector,
     4. `PythagoreanDriftTracker` (`κ_T <= 2.2`) + `<= 1e-12` anchor non-regression.
4. **Single-Phase `S2-iPC-JFB` Online Wake Plasticity (`~1.85 KiB` FP16):**
   - `S2iPCJFBAdapter` (`pred_2to1` `1×1` conv + `pred_1to0` `2×2` deconv; `default` `BinocularS2VisualCortex` stays untouched at `5,656` params) + `online_ipc_jfb_step()` executes a detached `K-1` forward prefix followed by 1 differentiable tangent-Cayley JFB step with spherical midpoint anchor blending and top-down vMF tangent errors (`beta_pc = 0.02` default).
   - **Verified Shifted-Visual Control (`500` batches, `bs=64`, CUDA, non-zero readout warm-start, `beta_pc=0.01`):**
     - `S2-iPC-JFB`: **`BCE = 0.4975`, `acc = 75.56%`**
     - `FrozenBackbone + Adam` (`lr=4e-3`): `BCE = 0.5304`, `acc = 74.32%` (`-0.0329` BCE, **`+1.24 pp`**)
     - `TimeShuffledTrace`: `BCE = 0.5710`, `acc = 74.29%` (`-0.0735` BCE, **`+1.27 pp`**)
