# Frontier Geometric Bridges, Active Inference, Pragmatics & Astrocytic Safeguards

**Status:** Locked Pre-Implementation Specification (`v1.4`, December 27, 2026)  
**Target Modules:** `holofield/spinor_math.py`, `holofield/frame_readout.py`, `holofield/basal_action_gate` (`connectome.py` / `neuromodulation.py`), `holofield/grounded_language.py`, `holofield/holon.py`, `holofield/verify.py`, `holofield/wave_bus.py`, and `holofield/sleep_controller.py`  
**Parent Spec:** [`../BLUEPRINT.md`](../BLUEPRINT.md) §3.8 · **License:** Apache License, Version 2.0 (`Copyright 2026 Michael Rainwater`)

> **Epistemic Framing:** These four mechanisms close the remaining geometric, decision-theoretic, multi-agent epistemic, and glial-homeostatic seams across `Holofield` `v1.4`. Every equation below is a **testable computational prior** mapped into strict `SM_86` / CPU low-RAM budgets (`96 B` glial state, `0` Monte Carlo rollouts, `0` shared post-tap `Holon` norms, `0` BPTT)—not a claim of consciousness or literal biological biochemistry.

---

## 1. Mixed-Curvature Product Manifolds & Zero-SFU Gudermannian–Cayley Bridge (`h3 <-> SU(2)`)

Grounded in Gu, Sala, Gunel, & Ré (*ICLR 2019*), Skopek, Ganea, & Bécigneul (*ICLR 2020*), Bachmann, Bécigneul, & Ganea (*ICML 2020*), Cho et al. (*ICML TAG-ML 2023/2024*), Bdeir, Schwethelm, & Landwehr (*ICLR 2024*), Woodward et al. (`arXiv:2412.07033`), and Fu, He, & Chen (`arXiv:2511.16828`).

### 1.1 Global Brain Product Manifold
`Holofield`'s Layer 2 `CommunicatingMarmoset` spans a mixed-curvature Riemannian product manifold:
$$\mathcal{M}_{\mathrm{brain}} = (\mathrm{SU}(2))^{N_{\mathrm{su2}}} \times (S^2)^{N_{\mathrm{s2}}} \times (S^7)^{N_{\mathrm{s7}}} \times (\mathbb{B}^3_c)^{N_{\mathrm{h3}}}, \qquad g_{\mathcal{M}} = \bigoplus_g g_g, \qquad d_{\mathcal{M}}^2(x, y) = \sum_g d_g^2(x_g, y_g),$$
with unified $\kappa$-stereographic conformal factor $\lambda_{\mathbf{x}}^{\kappa} = \frac{2}{1 + \kappa \|\mathbf{x}\|_2^2}$ ($\kappa = -c$ on the Poincaré ball $\mathbb{B}^3_c$ in `granular_pfc_planner`, $\kappa = +1$ on stereographic $S^3$).

### 1.2 Why Naive Radial Projection Fails
For $\mathbf{y} \in \mathbb{B}^3_c$ ($c\|\mathbf{y}\|_2^2 \le 0.995 < 1$), direction $\hat{\mathbf{u}} = \mathbf{y}/\|\mathbf{y}\|_2 \in S^2$ (2 DOF) encodes **goal branch identity**, while hyperbolic radius $\rho = \sqrt{c}\|\mathbf{y}\|_2 = \tanh\!\big(\frac{\sqrt{c}}{2} d_{\mathbb{H}}(\mathbf{0}, \mathbf{y})\big)$ (1 DOF) encodes **hierarchical tree depth** $d_{\mathbb{H}}(\mathbf{0}, \mathbf{y}) = \frac{2}{\sqrt{c}}\mathrm{artanh}(\rho)$. Projecting $\mathbf{y} \mapsto \mathbf{y}/\|\mathbf{y}\|_2 \in S^2$ annihilates tree depth and introduces a $0/0$ singularity at the root $\mathbf{y} = \mathbf{0}$. Because $\dim(\mathbb{B}^3_c) = 3 = \dim(S^3)$, the extra polar angle $\alpha \in [0, \pi/2)$ of $S^3_+ \subset \mathrm{SU}(2)$ stores $\rho$ bijectively with zero information loss.

### 1.3 Primary Fast Path: Gudermannian–Cayley Conformal Diffeomorphism (`poincare_to_su2_cayley` / `su2_to_poincare_cayley`)
$$\Phi_{\mathrm{GC}}(\mathbf{y}) = \left(\underbrace{\frac{1 - c\|\mathbf{y}\|_2^2}{1 + c\|\mathbf{y}\|_2^2}}_{q_0 \in (0, 1]},\; \underbrace{\frac{2\sqrt{c}\,\mathbf{y}}{1 + c\|\mathbf{y}\|_2^2}}_{\mathbf{q}_{\mathrm{vec}} \in \mathbb{R}^3}\right) \in S^3_+ \subset \mathrm{SU}(2), \qquad \Phi_{\mathrm{GC}}^{-1}(q_0, \mathbf{q}_{\mathrm{vec}}) = \frac{\mathbf{q}_{\mathrm{vec}}}{\sqrt{c}\,(1 + q_0)} \in \mathbb{B}^3_c.$$

**Five Verified Properties (`test_17`):**
1. **Zero-SFU exact unit norm:** $q_0^2 + \|\mathbf{q}_{\mathrm{vec}}\|_2^2 = \frac{(1 - \rho^2)^2 + 4\rho^2}{(1 + \rho^2)^2} \equiv 1$ (`1` scalar div, `0` `sqrt`/`artanh`/`tanh`/`sin`/`cos`; round-trip error `<= 1e-14` in `float64`; root $\mathbf{y} = \mathbf{0} \mapsto (1, \mathbf{0})$ smoothly).
2. **Strict open-hemisphere image (zero $\pm q$ quotient collision):** Under `c||y||_2^2 <= 0.995`, $q_0 \ge \frac{0.005}{1.995} \approx 2.506 \times 10^{-3} > 0$, mapping $\mathbb{B}^3_c$ injectively onto $S^3_+$.
3. **Exact Gudermannian tree-depth encoding:** With $\alpha = \mathrm{gd}\!\big(\sqrt{c}\, d_{\mathbb{H}}(\mathbf{0}, \mathbf{y})\big) \in [0, \pi/2)$,
   $$q_0 = \cos\alpha = \mathrm{sech}\!\big(\sqrt{c}\, d_{\mathbb{H}}(\mathbf{0}, \mathbf{y})\big), \qquad \|\mathbf{q}_{\mathrm{vec}}\|_2 = \sin\alpha = \tanh\!\big(\sqrt{c}\, d_{\mathbb{H}}(\mathbf{0}, \mathbf{y})\big).$$
4. **Exact conformal metric pullback (zero angular distortion):** $\Phi_{\mathrm{GC}}^* g_{S^3} = c\, q_0^2\, g_{\mathbb{B}^3_c}$.
5. **Exact $\mathrm{Ad}(\mathrm{SU}(2))$ conjugation equivariance:** For any rotor $U \in \mathrm{SU}(2)$ with $R = \mathrm{Ad}(U) \in \mathrm{SO}(3)$, $\Phi_{\mathrm{GC}}(R\mathbf{y}) = U\, \Phi_{\mathrm{GC}}(\mathbf{y})\, \bar{U}$.

**Optional Deep-Leaf Radial-Isometric Variant ($\Phi_{\mathrm{iso}}$):**
For deep trees ($\sqrt{c}\, d_{\mathbb{H}} \gg 3$) where $\mathrm{sech}(\sqrt{c}\, d_{\mathbb{H}})$ compresses near $0^+$ in FP16/FP32, expose an opt-in normal-coordinate bridge ($\eta_d = (\pi/2 - \epsilon)/d_{\max}$, $d_{\max} = \frac{2}{\sqrt{c}}\mathrm{artanh}(\sqrt{0.995})$):
$$\Phi_{\mathrm{iso}}(\mathbf{y}) = \exp_{\mathbf{1}}^{\mathrm{SU}(2)}\!\left(\eta_d \log_{\mathbf{0}}^{\mathbb{B}^3_c}(\mathbf{y})\right) = \cos\!\big(\eta_d d_{\mathbb{H}}(\mathbf{0}, \mathbf{y})\big) + \frac{\mathbf{y}}{\|\mathbf{y}\|_2}\sin\!\big(\eta_d d_{\mathbb{H}}(\mathbf{0}, \mathbf{y})\big) \in S^3_+.$$

### 1.4 Mandatory Two-Sided Conjugation Gauge Rule (`holofield/frame_readout.py`)
> [!IMPORTANT]
> Native spin-$1/2$ `"su2"` channels canonicalize by **left multiplication**: $\tilde{q}_i = \bar{Q}_A q_i$.  
> Lifted `"h3"` channels $\Phi_{\mathrm{GC}}(\mathbf{y}_i)$ live in $\mathbf{1} \oplus \mathrm{Ad}(\mathrm{SU}(2))$ and **MUST** canonicalize by **two-sided conjugation**:
> $$\tilde{q}(\mathbf{y}_i) = \bar{Q}_A\, \Phi_{\mathrm{GC}}(\mathbf{y}_i)\, Q_A \equiv \Phi_{\mathrm{GC}}(F_A^\top \mathbf{y}_i).$$
> One-sided left multiplication mixes spatial goal axes into scalar $q_0$ and corrupts the frame-invariant hyperbolic tree depth $q_0 = \mathrm{sech}(\sqrt{c}\, d_{\mathbb{H}})$.

---

## 2. Doya–Caligiore Tripartite Super-Learning & Active Inference `EFE`

Grounded in Doya (1999 *Neural Networks*; 2000 *Curr. Opin. Neurobiol.*; 2002 *Neural Networks*), Caligiore et al. (2017 *Cerebellum*; 2019 *Neurosci. Biobehav. Rev.*), Friston et al. (2015, 2017, Dec 2025 `arXiv:2512.21129`), Vasil et al. (2020), Parr, Pezzulo, & Friston (2022 MIT Press), and Hashash et al. (June 2026 `arXiv:2606.22813`).

### 2.1 Tripartite Super-Learning Coupling
1. **Cerebellum (`cerebellar_predictor`) — Signed Vector-Error Forward/Inverse Model:**
   $$\hat{\mathbf{o}}_{t+1} = f_{\mathrm{CB}}(\mathbf{s}_t, \mathbf{a}_t; \boldsymbol{\Theta}_{\mathrm{CB}}), \qquad \mathbf{e}_{\mathrm{CF}, t+1} = \mathbf{o}_{t+1} \ominus \hat{\mathbf{o}}_{t+1} \in \mathfrak{su}(2)^{N_c} \text{ (or } \mathbb{R}^{d_o}\text{)}, \qquad \Delta \boldsymbol{\Theta}_{\mathrm{CB}} = \eta_{\mathrm{CB}} \left(\frac{\partial f_{\mathrm{CB}}}{\partial \boldsymbol{\Theta}_{\mathrm{CB}}}\right)^\top \mathbf{e}_{\mathrm{CF}, t+1}.$$
   Climbing-fiber vector errors carry $O(d_o)$ directional bits/step (vs. 1 scalar bit in RL), enabling fast 1-step rollouts for `EFE` and feeding $\|\mathbf{e}_{\mathrm{CF}}\|_2$ disynaptically into `SurpriseGate` and basal-ganglia policy precision.
2. **Basal Ganglia (`basal_action_gate` + `interoceptive_drive`) — Scalar TD Dopamine & `EFE` Policy Selection:**
   $$Q(\pi) = \mathrm{softmax}\!\Big(-\beta_\pi\, G(\pi) - \mathbf{F}(\pi) + \ln E(\pi)\Big), \qquad \beta_\pi = \frac{\beta_0}{1 + \|\mathbf{e}_{\mathrm{CF}}\|_2^2},$$
   where $E(\pi)$ is the habitual striatal prior (`OpAL*` policy cache) and the disynaptic cerebello-striatal shortcut (Caligiore et al. 2017) automatically lowers $\beta_\pi$ from habitual execution to deliberative `h3` PFC `EFE` search whenever cerebellar surprise spikes.
3. **Cortex + Hippocampus (`Holosphere` + `Holon`) — Perceptual VFE & Bayesian Model Reduction:**
   Wake minimizes Variational Free Energy $F[Q(\mathbf{s}_t), \mathbf{o}_t] = D_{\mathrm{KL}}[Q(\mathbf{s}_t) \parallel P(\mathbf{s}_t)] - \mathbb{E}_Q[\ln P(\mathbf{o}_t \mid \mathbf{s}_t)]$; NREM/REM perform Bayesian Model Reduction (Friston et al. `2512.21129`) via SHY singular-value compaction + joint-nullspace `AlphaEdit`.

### 2.2 Closed-Form Continuous Expected Free Energy (`0` Monte Carlo Samples)
Unifies physical foraging/detours (`go north`, `press`) and epistemic communication queries (`where blue key ?`, `you where ?`) on one single objective—eliminating heuristic "reward-for-talking" bonuses (`DEVELOPMENTAL_LANGUAGE_CURRICULUM.md` Law 5):

$$G(\pi) = \sum_{\tau=t+1}^{T} G_\tau(\pi),$$
$$G_\tau(\pi) = \underbrace{\frac{1}{2}\!\left(\boldsymbol{\mu}_{m,\tau}(\pi)^\top \boldsymbol{\Pi}_C \boldsymbol{\mu}_{m,\tau}(\pi) + \mathrm{Tr}\!\big(\boldsymbol{\Pi}_C \boldsymbol{\Sigma}_{m,\tau}(\pi)\big)\right)}_{\text{Homeostatic Pragmatic Cost (Hunger, Thirst, } P_{\mathrm{sleep}}\text{)}} \;-\; \underbrace{\frac{1}{2}\ln\det\!\left(\mathbf{I} + \boldsymbol{\Sigma}_{s|\pi}\, \mathbf{J}_{o,a_\tau}^\top \boldsymbol{\Sigma}_{o,a_\tau}^{-1} \mathbf{J}_{o,a_\tau}\right)}_{\text{Closed-Form Shannon Information Gain}} + c_{\mathrm{act}}(a_\tau).$$

- **Discrete POMDP Companion Form** (for exact discrete-state checks):
  $$G_\tau^{\mathrm{disc}}(\pi) = \mathbf{o}_{\pi,\tau}^\top(\ln \mathbf{o}_{\pi,\tau} - \mathbf{c}) + \mathbf{h}^\top \mathbf{s}_{\pi,\tau} - \mathbb{E}_{\tilde{Q}}\!\left[D_{\mathrm{KL}}\!\left[\mathrm{Dir}(\mathbf{A} \mid o_\tau, s_\tau) \parallel \mathrm{Dir}(\mathbf{A})\right]\right].$$
- **Unified Behavior (`test_18`):** When `dorsal_where` uncertainty $\sigma_{\mathrm{loc}}^2$ is high and partner precision $\pi_{\mathrm{partner}} \gg \pi_{\mathrm{self}}$, asking `"where blue key ?"` produces epistemic gain $-\frac{1}{2}\ln(1 + \sigma_{\mathrm{loc}}^2 \pi_{\mathrm{partner}})$ at low cost $c_{\mathrm{utter}} \ll c_{\mathrm{detour}}$, firing the `PAG` vocal gate automatically. Once $\sigma_{\mathrm{loc}}^2 \to 0$, `EFE` switches cleanly back to pragmatic execution (`go east`, `give you drink`).

---

## 3. 1-Step Neural `RSA` Pragmatics & Dual-Gate Epistemic Vigilance

Grounded in Frank & Goodman (*Science* 2012), Goodman & Frank (*Trends Cogn. Sci.* 2016), Andreas & Klein (*EMNLP 2016*), Monroe et al. (*TACL 2017*), Estienne et al. (*EMNLP 2025*, `arXiv:2507.14063`), Sperber et al. (*Mind & Language* 2010), Johnson, Hashtroudi, & Lindsay (*Psychol. Bull.* 1993), and Lin et al. (Aug 2026, `arXiv:2608.19701`).

### 3.1 1-Step Corollary `RSA` Speaker/Listener (`< 5 us`, Zero Beam Search)
Reuse the speaker's existing pre-vocal corollary pass through `auditory_text_comprehension`, weighted by `social_other_tracker`'s partner belief prior $P_{\mathrm{partner}}(w)$ over `1–3` candidate arity expansions (`Holophrase` vs. `ATTR+OBJ` vs. `ATTR+OBJ+WHERE`):

$$P_{L_0}(w \mid u;\, b_{\mathrm{partner}}) = \frac{\exp\!\big(\beta_h \langle \mathrm{Decode}_{\mathrm{GHRR}}(u), \boldsymbol{\phi}(w) \rangle\big)\, P_{\mathrm{partner}}(w)}{\sum_{w' \in \mathcal{W}_{\mathrm{cand}}} \exp\!\big(\beta_h \langle \mathrm{Decode}_{\mathrm{GHRR}}(u), \boldsymbol{\phi}(w') \rangle\big)\, P_{\mathrm{partner}}(w')},$$
$$U_{S_1}(u;\, w^*,\, b_{\mathrm{partner}}) = \underbrace{\ln P_{L_0}(w^* \mid u;\, b_{\mathrm{partner}}) - \ln P_{\mathrm{partner}}(w^*)}_{\text{Partner Epistemic Gain } \Delta I_{\mathrm{partner}}(u)} - \lambda_{\mathrm{cost}}\,|u|, \qquad P_{S_1}(u \mid w^*) \propto \exp\!\big(\alpha_{\mathrm{RSA}}\, U_{S_1}(u;\, w^*,\, b_{\mathrm{partner}})\big).$$

- **Emergent Gricean brevity & silence:** Emits `"key"` when one key is salient; upgrades to `"blue key"` when a red-key distractor splits $P_{L_0}$; chooses **silence** ($u = \varnothing$, $U_{S_1} = 0$) whenever $\Delta I_{\mathrm{partner}}(u) < \lambda_{\mathrm{cost}}|u|$.
- **Pragmatic listener $L_1$ (Stage `D2` fast mapping):** $P_{L_1}(w \mid u_{\mathrm{in}}) \propto P_{S_1}(u_{\mathrm{in}} \mid w)\, P_{\mathrm{self}}(w)$.

### 3.2 Sperber Dual-Gate Epistemic Vigilance & Non-Commutative Source Tagging
To stop false, stale, or echoed peer testimony from corrupting verified long-term memory (*Memory Correlation Bias*, Lin et al. `arXiv:2608.19701`):

1. **Beta-Bernoulli Source Reliability in `social_other_tracker`:**
   $$R_{\mathrm{src}}(B) = \frac{\alpha_B}{\alpha_B + \beta_B},$$
   incrementing $\alpha_B$ on direct `SELF_PERCEPT` confirmation and $\beta_B$ on direct falsification.
2. **Dual-Gate Vigilance Weight (Source $\times$ Content Coherence $\times$ Anti-Echo $\times$ Decay):**
   $$w_{\mathrm{vig}}(c) = R_{\mathrm{src}}(B) \cdot \sigma\!\left(\kappa_{\mathrm{coh}}\big[\langle \boldsymbol{\phi}_{\mathrm{self}}, \boldsymbol{\phi}(c)\rangle - \tau_{\mathrm{conflict}}\big]\right) \cdot \big(1 - \mathbb{I}[\mathrm{prov}(c) = A]\big) \cdot e^{-\lambda_{\mathrm{stale}}(t - t_{\mathrm{emit}})}.$$
3. **Non-Commutative GHRR Source-Tag Binding & Quarantine Rule:**
   $$\mathbf{U}_{\mathrm{episode}} = \mathbf{U}_{\mathrm{SRC}, s} \cdot \mathbf{U}_{\mathrm{TIME}, t} \cdot \mathbf{U}_{\mathrm{utt}} \in \mathrm{SU}(2)^{M/2}, \qquad s \in \{\texttt{SELF\_PERCEPT},\; \texttt{PARTNER\_TESTIMONY},\; \texttt{HUMAN\_TEACHER}\}.$$
   - **`PARTNER_TESTIMONY` quarantine (`test_19`):** Incoming peer claims modulate working beliefs weighted by $w_{\mathrm{vig}}(c)$ and are quarantined inside `IMMATURE_NURSERY` / `AWAITING_ANCHOR`—**never** promoted to protected `MATURE_ANCHOR` keys $\mathbf{K}_{\mathrm{protected}}$ until corroborated by direct `SELF_PERCEPT` (or certified `HUMAN_TEACHER` in Stage `D6`). Contradicted claims are cleanly excised via oblique `forget_episode()` with **`0.0` anchor drift**.

---

## 4. `96 B` Astrocytic $\mathrm{Ca}^{2+}$ Gain Normalization & Purinergic Adenosine (`A1R`) Sleep Pressure

Grounded in Araque et al. (*Trends Neurosci.* 1999), Halassa, Fellin, & Haydon (*Trends Mol. Med.* 2007), Halassa et al. (*Neuron* 2009), Halassa, Fellin, & Haydon (*Neuropharmacology* 2009), Peng et al. (*Science* 2020), Oliveira & Araque (*Glia* 2022), and Kozachkov, Kastanenka, & Krotov (*PNAS* 2023) / Kozachkov, Slotine, & Krotov (*PNAS* 2025).

### 4.1 `AstrocytePurinergicState` Footprint (`96 Bytes` Exact)
Store `2` FP32 scalars $[z_{\mathrm{astro}, g},\, A_g]$ per ganglion $\times 12$ ganglia = **`96 B`** total across `wave_bus.py` and `sleep_controller.py` (zero shared post-tap `Holon` normalization; preserves `test_04` nullspace isolation).

### 4.2 Slow Astrocytic $\mathrm{Ca}^{2+}$ Temporal-Softmax Normalization (`Kozachkov et al. 2023, 2025`)
$$z_{\mathrm{astro}}(t+1) = (1 - \eta_{\mathrm{astro}})\, z_{\mathrm{astro}}(t) + \eta_{\mathrm{astro}} \sum_{g=1}^{G} \exp\!\big(\beta_h S_g(t)\big), \qquad w_g^{\mathrm{TRN}}(t) = \frac{\exp\!\big(\beta_h S_g(t)\big)}{z_{\mathrm{astro}}(t) + \epsilon}, \qquad \eta_{\mathrm{astro}} = \frac{\Delta t}{\tau_{\mathrm{astro}}} \ll 1.$$
Tracking a slow exponential temporal envelope rather than an instantaneous sum highlights novel bursts while automatically attenuating sustained high-power chatter—blocking Schneider & Vinck (2021) broadcast capture.

### 4.3 Saturating Adenosine (`A1R`) Accumulation, Late-Wake Contraction & SHY-Coupled Clearance
Replace passive linear sleep counters with active purinergic homeostasis (`A(t) \equiv P_{\mathrm{sleep}}(t) \in [0, 1]`):

1. **Wake Saturating Accumulation:**
   $$A(t+1) = A(t) + \frac{\Delta t}{\tau_{\mathrm{wake}}}\,\big(1 - A(t)\big)\,\Big(\alpha_{\mathrm{met}}\bar{E}_{\mathrm{bus}}(t) + \alpha_{\mathrm{surp}}\|\mathbf{e}_{\mathrm{CF}}(t)\|_2^2 + \alpha_{\mathrm{desync}}\big(1 - R_{\mathrm{sync}}(t)\big)\Big).$$
2. **Active Late-Wake $A_1\mathrm{R}$ Presynaptic Inhibition:**
   $$\mathbf{J}_g^{\mathrm{eff}}(A) = \frac{\mathbf{J}_g}{1 + \kappa_{A_1} A(t)}, \qquad \gamma_g^{\mathrm{eff}}(A) = \gamma_g\,\big(1 + \kappa_\gamma A(t)\big).$$
   Smoothly contracts recurrent excitation even under uncompacted Wake surprise while driving `interoceptive_drive`'s third meter $m_{\mathrm{sleep}}(t) = A(t)$ so `EFE` naturally emits `"me tired"` right before NREM entry.
3. **NREM-SHY + REM Exponential Clearance:**
   $$A_{\mathrm{post-sleep}} = A_{\mathrm{pre-sleep}}\, \exp\!\left(-\frac{\Delta t_{\mathrm{NREM}}}{\tau_{\mathrm{clear}}} - \eta_{\mathrm{SHY}}\,\rho_{\mathrm{compacted}}\right),$$
   tying adenosine recovery directly to verified SHY singular-value rank compaction $\rho_{\mathrm{compacted}}$ (`test_20`).

---

## Verified Bibliography

- Andreas, J., & Klein, D. (2016). Reasoning about Pragmatics with Neural Listeners and Speakers. *EMNLP 2016*, 1173–1182 (`arXiv:1604.00562`). DOI: `10.18653/v1/D16-1125`.
- Araque, A., Parpura, V., Sanzgiri, R. P., & Haydon, P. G. (1999). Tripartite synapses: glia, the unacknowledged partner. *Trends in Neurosciences*, 22(5), 208–215. DOI: `10.1016/S0166-2236(98)01349-6`.
- Bachmann, G., Bécigneul, G., & Ganea, O.-E. (2020). Constant Curvature Graph Convolutional Networks. *ICML 2020*, PMLR 119, 486–496 (`arXiv:1911.05076`).
- Bdeir, A., Schwethelm, K., & Landwehr, N. (2024). Fully Hyperbolic Convolutional Neural Networks for Computer Vision. *ICLR 2024* (`arXiv:2303.15919`).
- Caligiore, D., Pezzulo, G., Baldassarre, G., Bostan, A. C., Strick, P. L., Doya, K., et al. (2017). Consensus Paper: Towards a Systems-Level View of Cerebellar Function. *The Cerebellum*, 16(1), 203–229. DOI: `10.1007/s12311-016-0763-3`.
- Caligiore, D., Arbib, M. A., Miall, C. R., & Baldassarre, G. (2019). The super-learning hypothesis: Integrating learning processes across cortex, cerebellum and basal ganglia. *Neuroscience & Biobehavioral Reviews*, 100, 19–34. DOI: `10.1016/j.neubiorev.2019.02.008`.
- Cho, S., Cho, S., Park, S., Lee, H., Lee, H., & Lee, M. (2023/2024). Curve Your Attention: Mixed-Curvature Transformers for Graph Representation Learning. *ICML TAG-ML* (`arXiv:2309.04082`).
- Doya, K. (1999). What are the computations of the cerebellum, the basal ganglia and the cerebral cortex? *Neural Networks*, 12(7–8), 961–974. DOI: `10.1016/S0893-6080(99)00046-5`.
- Doya, K. (2000). Complementary roles of basal ganglia and cerebellum in learning and motor control. *Current Opinion in Neurobiology*, 10(6), 732–739. DOI: `10.1016/S0959-4388(00)00153-7`.
- Doya, K. (2002). Metalearning and neuromodulation. *Neural Networks*, 15(4–6), 495–506. DOI: `10.1016/S0893-6080(02)00044-8`.
- Estienne, L., Ben Zenou, G., Naderi, N., Cheung, J. C. K., & Piantanida, P. (2025). Collaborative Rational Speech Act: Pragmatic Reasoning for Multi-Turn Dialog. *EMNLP 2025* (`arXiv:2507.14063`).
- Frank, M. C., & Goodman, N. D. (2012). Predicting pragmatic reasoning in language games. *Science*, 336(6084), 998. DOI: `10.1126/science.1218633`.
- Friston, K., Rigoli, F., Ognibene, D., Mathys, C., FitzGerald, T., & Pezzulo, G. (2015). Active inference and epistemic value. *Cognitive Neuroscience*, 6(4), 187–214. DOI: `10.1080/17588928.2015.1020053`.
- Friston, K., FitzGerald, T., Rigoli, F., Schwartenbeck, P., & Pezzulo, G. (2017). Active inference: A process theory. *Neural Computation*, 29(1), 1–49. DOI: `10.1162/NECO_a_00912`.
- Friston, K., Da Costa, L., Tschantz, A., Heins, C., Buckley, C., Verbelen, T., & Parr, T. (2025). Active inference and artificial reasoning. `arXiv:2512.21129`.
- Fu, Y., He, L., & Chen, Q. (2025). ManifoldFormer: Geometric Deep Learning for Neural Dynamics on Riemannian Manifolds. `arXiv:2511.16828`.
- Goodman, N. D., & Frank, M. C. (2016). Pragmatic language interpretation as probabilistic inference. *Trends in Cognitive Sciences*, 20(11), 818–829. DOI: `10.1016/j.tics.2016.08.005`.
- Gu, A., Sala, F., Gunel, B., & Ré, C. (2019). Learning Mixed-Curvature Representations in Product Spaces. *ICLR 2019* (OpenReview: `HJxeWnCcF7`).
- Halassa, M. M., Fellin, T., & Haydon, P. G. (2007). The tripartite synapse: roles for gliotransmission in health and disease. *Trends in Molecular Medicine*, 13(2), 54–63. DOI: `10.1016/j.molmed.2006.12.005`.
- Halassa, M. M., Florian, C., Fellin, T., Munoz, J. R., Lee, S.-Y., Abel, T., Haydon, P. G., & Frank, M. G. (2009). Astrocytic modulation of sleep homeostasis and cognitive consequences of sleep loss. *Neuron*, 61(2), 213–219. DOI: `10.1016/j.neuron.2008.11.024`.
- Halassa, M. M., Fellin, T., & Haydon, P. G. (2009). Tripartite synapses: roles for astrocytic purines in the control of synaptic physiology and behavior. *Neuropharmacology*, 57(4), 343–346. DOI: `10.1016/j.neuropharm.2009.06.031`.
- Hashash, O., Thomas, C. K., Saad, W., Debbah, M., Friston, K., & Razi, A. (2026). Active Inference as the Test-Time Scaling Law for Physical AI Agents. `arXiv:2606.22813`.
- Johnson, M. K., Hashtroudi, S., & Lindsay, D. S. (1993). Source monitoring. *Psychological Bulletin*, 114(1), 3–28. DOI: `10.1037/0033-2909.114.1.3`.
- Kozachkov, L., Kastanenka, K. V., & Krotov, D. (2023). Building transformers from neurons and astrocytes. *PNAS*, 120(34), e2219150120. DOI: `10.1073/pnas.2219150120`.
- Kozachkov, L., Slotine, J.-J., & Krotov, D. (2025). Neuron–astrocyte associative memory. *PNAS*, 122(21), e2417788122. DOI: `10.1073/pnas.2417788122`.
- Lin, C., Yuan, W., Wang, X., & Ngai, E. C. H. (2026). Beyond Memory Majority: Latent-Source Reasoning for Multi-Agent Memory Arbitration. `arXiv:2608.19701`.
- Monroe, W., Hawkins, R. X. D., Goodman, N. D., & Potts, C. (2017). Colors in Context: A Pragmatic Neural Model for Grounded Language Understanding. *TACL*, 5, 325–338 (`arXiv:1703.10186`). DOI: `10.1162/tacl_a_00064`.
- Oliveira, J. F., & Araque, A. (2022). Astrocyte regulation of neural circuit activity and network states. *Glia*, 70(8), 1455–1466. DOI: `10.1002/glia.24178`.
- Parr, T., Pezzulo, G., & Friston, K. J. (2022). *Active Inference: The Free Energy Principle in Mind, Brain, and Behavior*. MIT Press. DOI: `10.7551/mitpress/12441.001.0001`.
- Peng, W., Wu, Z., Song, K., Zhang, S., Li, Y., & Xu, M. (2020). Regulation of sleep homeostasis mediator adenosine by basal forebrain glutamatergic neurons. *Science*, 369(6508), eabb0556. DOI: `10.1126/science.abb0556`.
- Skopek, O., Ganea, O.-E., & Bécigneul, G. (2020). Mixed-curvature Variational Autoencoders. *ICLR 2020* (`arXiv:1911.08411`).
- Sperber, D., Clément, F., Heintz, C., Mascaro, O., Mercier, H., Origgi, G., & Wilson, D. (2010). Epistemic Vigilance. *Mind & Language*, 25(4), 359–393. DOI: `10.1111/j.1468-0017.2010.01394.x`.
- Vasil, J., Badcock, P. B., Constant, A., Friston, K., & Ramstead, M. J. D. (2020). A World Unto Itself: Human Communication as Active Inference. *Frontiers in Psychology*, 11, 417. DOI: `10.3389/fpsyg.2020.00417`.
- Woodward, N. S., Park, S. E., Grosso, G., Krupa, J., & Harris, P. (2024). Product Manifold Machine Learning for Physics. `arXiv:2412.07033`.
