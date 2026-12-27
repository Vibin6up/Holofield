# Holofield — Architectural Review & v1.0 Engineering Blueprint

**Status:** Pre-Implementation Architectural Specification (`v1.0`, December 27, 2026)  
**Ecosystem:** [`Vibin6up/LocalRSI`](https://github.com/Vibin6up/LocalRSI) · Upstream Foundations: [`Vibin6up/Solis`](https://github.com/Vibin6up/Solis) (`v1.0.1`, Apache-2.0) & [`Vibin6up/Helion`](https://github.com/Vibin6up/Helion) (`SM_86`, Apache-2.0)  
**License:** Apache License, Version 2.0 (`Copyright 2026 Vibin6up`)

> **Scope & Epistemic Hygiene:** Quantitative metrics explicitly attributed to `Solis` or `Helion` are verified upstream receipts. **No `Holofield` code has been executed yet**; every `Holofield` throughput, accuracy, retention, and invariance threshold in Part V is a **pre-registered falsification gate**, not a claimed result. All mathematical analogies (spinors, Cayley-LLG, traveling waves, Wake/NREM/REM) are strictly **testable computational priors**—never claims of consciousness or literal magnetic physics inside biological brains.

---

## Part I — Multi-Disciplinary Audit of the Phase 0 Starting Design

The initial Phase 0 concept (`Holosphere` + `Holon` + two-band `HolographicWaveBus` + `HomeostaticSleepController` + 4-Holosphere `FruitFlyNetwork`) establishes a strong core instinct: **separate fast, compact local microcircuits in L1/SMEM from orthogonal, zero-forgetting associative memory hubs in L2, and couple them through bounded multi-timescale waves and oracle-gated consolidation.**

However, a cross-disciplinary review spanning differential geometry / spinor algebra, systems neuroscience / VSA capacity theory, late-2026 neural architecture research, and `SM_86` hardware engineering identified **12 concrete flaws and omissions** that should be corrected *before* writing Phase 0 code.

### Summary Diagnostic Matrix

| # | Area | Starting Draft Assumption | Concrete Flaw / Risk | Blueprint v1.0 Fix |
| :--- | :--- | :--- | :--- | :--- |
| **1** | Spinor Math | `||s_i|| = 1` in $S^2$ called "unit-norm spinors"; `s_i . (s_j x s_k)` called "solid angle" | $S^2 \cong \mathbb{CP}^1$ is a spin-1 Bloch vector (2 DOF), not a spin-1/2 spinor ($S^3 \cong \mathrm{SU}(2)$); drops $\mathrm{U}(1)$ Hopf fiber phase ($c_1 = \pm 1$), coherent interference, and Lie-group binding. Triple product is $6\times$ Euclidean tetrahedron volume (vanishes on equators where solid angle is $\pm 2\pi$). | Upgrade primary state to **`float4`-aligned $\mathrm{SU}(2) \cong S^3$ quaternionic Cayley spinors** (with `s2`/`h3` opt-ins); compute true van Oosterom–Strackee solid angle / Bargmann phase when needed. |
| **2** | Dynamics | `K = 3–4` damped fixed-point contraction + Euclidean `eq_lam` + Larmor phase-locking | Euclidean convex damping leaves $S^2$ and needs SFU `rsqrt`. Overdamping to a fixed point yields $\dot{\mathbf{s}} = \mathbf{0}$ and **kills Larmor precession**, leaving no phase to lock. | Damp inside the Lie algebra $\mathfrak{su}(2)$ (zero-SFU). Use $S^3$ Kuramoto–Lohe dynamics so fast base $S^2$ alignment contracts while intrinsic $\Omega_i$ keeps a live fiber carrier phase. |
| **3** | Readout Symmetry | Pooled `SO3InvariantReadout` "augmenting" raw $(s_x, s_y, s_z)$ before hub writes | (a) Raw coords break `SO(3)` invariance (`O(1)` error); (b) Pooled moments violate Weyl's FFT/SFT (losing indexing, cancelling chirality, zero-gradient saddles when coplanar); (c) Per-module invariance imposes $\mathrm{SO}(3)^G$, **destroying relative orientation** between Holospheres. | Replace with **$O(N_c)$ Equivariant Frame Canonicalization** (`Q_A in SU(2)`, `q_tilde_i = Q_A* q_i`). Export `(Q_A, {q_tilde_i})` across hubs to preserve relative holonomy `Q_AB = Q_A* Q_B`. |
| **4** | PAC / Clock | Fixed `1:6` $\omega_{\text{slow}}:\omega_{\text{fast}}$ ratio claimed to provide Vernier timekeeping | Integer `6:1` is **commensurately locked** ($T_{\text{beat}} = T_{\text{slow}}$, zero Vernier progression) and hard-caps sequence slots at 6 (breaking length gen to `50–1,000`). Uncoupled analog beat clocks diffuse ($\operatorname{Var}[\Delta\phi] \propto t$). | Replace with **Co-Prime Residue Phase Clock (`RNS-FHRR`)**, e.g. moduli $\{3,5,7,11,13,17,19,23\}$ (`>2.23e8` exact steps, zero drift) + load-adaptive slow-window stretching. |
| **5** | Wave Bus Duplex | Single $\omega_{\text{fast}}$ carrier shared by Holosphere writes and Holon reads | Mixes bottom-up encoding with top-down associative retrieval on one carrier, producing **positive-feedback echo loops**. | **Biphasic Cycle Split** (Phase I `[0, pi)` sensory encode / Holon feedback attenuated; Phase II `[pi, 2*pi)` Holon retrieve / external writes attenuated). |
| **6** | Bus Routing & Capacity | Compact $M \ll N$ 0-D wave vector with passive Kuramoto/Larmor coupling | Passive coherence suffers sender-power broadcast capture ("Coherence Through Broadcast"). Small $M \in \{16, 32\}$ collapses under concurrent writers ($\mathrm{SNR} = \sqrt{2M/(K-1)}$). 0-D bus forfeits traveling-wave delay history. | Set **$M = 1024$ complex modes (`512` `SU(2)` blocks = `8 KiB` FP32)**, add 1D traveling-wave phase shifts $e^{i k_g x_g}$, and add a **TRN top-$K_{\text{active}}$ inhibitory gate** (`SNR > 15`). |
| **7** | Sleep Dynamics | Append-only `AlphaEdit` NREM + blind low-damping shadow REM | Pure append-only NREM fills nullspaces with collinear noise $\to$ runaway `AutoMitosis` L2 eviction. Blind low-damping REM has $O(e^{-M})$ hit rate and lacks an oracle for unlabeled streams. | NREM: **Spindle write-masks + SHY singular-value compaction** *before* the `50%` split check. REM: **PGO-seeded Resonator factorization + theta-trough oblique pruning** + cycle-consistency & mutation-gated commit. |
| **8** | Looped Reasoning | Carry-last `K`-step loop with $\ell_2$ halting check | **Convergence Trap** (outputs freeze while latents drift/cycle), **Latent Overthinking**, and **status-content entanglement** past training length. | Add **`O(1)` streaming anchor-decay residual**, explicit **content vs. status spinor partition**, and **`GenericLyapunovHalter`** energy-monotonic stopping. |
| **9** | Multi-Tap Nullspace | Independent per-tap projections + possible shared hub normalization | **Double Collapse** when merging independently projected $\Delta \mathbf{W}_A, \Delta \mathbf{W}_B$. Shared post-tap LayerNorm/RMSNorm leaks variance drift to untouched taps even when $\Delta \mathbf{W} \mathbf{K}_0 = \mathbf{0}$. | Enforce **zero shared post-tap norms**, and project batch/multi-tap NREM consolidations onto the **joint intersection nullspace** $\bigcap_\tau \operatorname{null}(\mathbf{K}_\tau \mathbf{K}_\tau^\top)$. |
| **10** | Upstream Lessons | Only `s2` referenced; `NNT` treated as general backbone; no key-encoder or context spinor | Ignores `Helion`'s `h3` wins (`94.54%` graph reachability), `Solis`'s `NNT` rejection for LM throughput (`5x–13x` slower), `n037` key-encoder failure (`0% -> 96.9%`), and `Rank2CayleyContextSpinor` (`+39.0 pp` @ `18 us`). | Support heterogeneous manifolds (`su2`, `s2`, `h3`); adopt `NNT` algorithmic suite & state separation (not dense $O(C^2)$ cell maps); require **`Plato's Key` Procrustes tap charts + `Rank2CayleyContextSpinor`**. |
| **11** | `SM_86` L2 Reality | Treats `6 MB` L2 as a static pinned Holon pool | GA102 L2 is hardware-managed across two `3 MiB` slices; naive growth evicts hot cores into GDDR6X. | Reuse **`Helion` `MoRAMBank` 3-tier hierarchy**: `128 KiB` FP16 L2-pinned centroid table + `<= 256` active `16 KiB` LRU hot channels (`4.0 MiB`) + cold VRAM/disk spill + `0.85` rank-guarded pre-split. |
| **12** | License & Hygiene | MIT License in draft; mixed oracle/blind metrics | License mismatch with Apache-2.0 `Solis`/`Helion`; risk of conflating oracle-tap or repeat-item metrics with true unseen transfer. | Standardize on **Apache License, Version 2.0**, `assert_disjoint_splits()`, strict blind-router vs. oracle-tap separation, matched-budget controls, and `10/10` negative-oracle mutation gates. |

### Detailed Notes on the Highest-Impact Findings

#### 1. Hopf Fibration Loss: Why $S^2$ Vectors Are Not True Spinors
$\mathrm{SU}(2) \cong \mathrm{Spin}(3) \cong \mathrm{Sp}(1) \cong S^3$ is the universal double cover of $\mathrm{SO}(3)$:
$$1 \longrightarrow \mathbb{Z}_2 \longrightarrow \mathrm{SU}(2) \xrightarrow{\;\operatorname{Ad}\;} \mathrm{SO}(3) \longrightarrow 1.$$
A true spin-$1/2$ spinor $\psi = (z_1, z_2)^\top \in \mathbb{C}^2$ with $\|\psi\|_2 = 1$ ($\psi \in S^3$, 3 real DOF) picks up a sign flip $\psi \mapsto -\psi$ under $2\pi$ rotation ($4\pi$ periodicity). Projecting to an $S^2$ unit vector via the **first Hopf fibration**:
$$\mathbf{s} = \pi(\psi) = \psi^\dagger \boldsymbol{\sigma} \psi \in S^2 \cong \mathbb{CP}^1$$
is invariant under $\psi \mapsto e^{i\chi}\psi$ ($\mathrm{U}(1)$ fiber). Because the first Chern number is $c_1 = \pm 1 \neq 0$, **no continuous global section $S^2 \to S^3$ exists**—any attempt to recover a phase angle $\phi(\mathbf{s})$ from $S^2$ introduces Dirac-string singularities at the poles. Crucially, collapsing $S^3 \to S^2$ destroys:
- **Coherent linear wave interference:** $\|\psi_1 + \psi_2\|^2 = 2 + 2|\langle\psi_1|\psi_2\rangle|\cos(\arg\langle\psi_1|\psi_2\rangle)$ loses $\arg\langle\psi_1|\psi_2\rangle$; identical Bloch vectors $\mathbf{s}_1 = \mathbf{s}_2$ can either double ($\psi_2 = +\psi_1$) or annihilate ($\psi_2 = -\psi_1$).
- **Associative group binding:** By Adams' Hopf-invariant-one theorem, $S^3 \cong \mathrm{SU}(2)$ admits a continuous Lie-group product (exact invertible binding $q_{\text{role}} q_{\text{filler}} \in S^3$); $S^2$ does not.
- **Exact solid angle vs. triple product:** $\frac{1}{6}\mathbf{s}_i \cdot (\mathbf{s}_j \times \mathbf{s}_k)$ is the signed Euclidean tetrahedron volume, which vanishes identically when three vectors lie on a great circle—precisely where the true spherical solid angle $\Omega_{ijk}$ (and Pancharatnam–Berry holonomy $\gamma_{ijk} = -\Omega_{ijk}/2$) reaches $\pm 2\pi$ via the **van Oosterom–Strackee (1983)** formula:
$$\tan\!\left(\frac{\Omega_{ijk}}{2}\right) = \frac{\mathbf{s}_i \cdot (\mathbf{s}_j \times \mathbf{s}_k)}{1 + \mathbf{s}_i\cdot\mathbf{s}_j + \mathbf{s}_j\cdot\mathbf{s}_k + \mathbf{s}_k\cdot\mathbf{s}_i}.$$

#### 2. Three Symmetry & Completeness Bugs in Pooled `SO3InvariantReadout`
By **Weyl's First and Second Fundamental Theorems** (1939; Villar et al. 2021), $\mathrm{SO}(3)$ invariants of $S = [\mathbf{s}_1, \dots, \mathbf{s}_{N_c}] \in (S^2)^{N_c}$ require the **full indexed Gram matrix** $G = S^\top S$ plus a single non-coplanar chiral anchor triple sign $T_{i_0 j_0 k_0} = \det[\mathbf{s}_{i_0}, \mathbf{s}_{j_0}, \mathbf{s}_{k_0}]$. The draft readout fails in three independent ways:
1. Concatenating raw $(s_x, s_y, s_z)$ with scalar invariants breaks $\mathrm{SO}(3)$ invariance immediately (`O(1)` error).
2. Pooling pairwise dot products and triple products loses channel identity (non-isomorphic point configurations collide; Pozdnyakov et al. 2020; Joshi et al. 2023), cancels opposite local chiralities under summation, and hits $\nabla T_{ijk} = \mathbf{0}$ zero-gradient saddles on coplanar/aligned manifolds.
3. Stripping orientation *per module* before writing to `Holon` or `HolographicWaveBus` imposes **product-group invariance** $\mathrm{SO}(3)_A \times \mathrm{SO}(3)_B$, annihilating every cross-module relative orientation $R_A^\top R_B$ and phase relation needed for wave resonance.

#### 3. Exact Capacity Bound of a Shared $M$-Mode Unitary Wave Field
When $K_{\text{active}}$ simultaneous role-filler packets $\mathbf{r}_k \odot \mathbf{x}_k$ are superimposed on an $M$-mode unitary FHRR/GHRR wave surface ($|r_{k,m}| = |x_{k,m}| = 1$), the unbinding readout $S(\mathbf{y}) = \frac{1}{M}\operatorname{Re}\langle\mathbf{y}, \bar{\mathbf{r}}_1 \odot \mathbf{W}\rangle$ obeys:
$$\mathbb{E}[S(\mathbf{x}_1)] = 1, \quad \operatorname{Var}[S(\mathbf{x}_1)] = \frac{K_{\text{active}} - 1}{2M}, \quad \mathrm{SNR}_{\text{unitary}} = \sqrt{\frac{2M}{K_{\text{active}} - 1}}.$$
*(Twice the mode efficiency of real circular-convolution HRR.)* By sub-Gaussian union bound over $D$ candidate symbols/modules, achieving top-1 routing failure probability $\le \delta$ requires:
$$M \ge 4 K_{\text{active}} \ln\!\left(\frac{D}{\delta}\right).$$
Therefore, keeping $M$ "tiny" (e.g., $M = 16$–$32$) collapses routing whenever multiple Holospheres speak concurrently. Setting **$M = 1024$ complex modes (`512` `SU(2)` $2\times 2$ blocks)** consumes only **`8 KiB` in FP32** (`0.13%` of RTX 3090's `6 MiB` L2 cache) while guaranteeing $\mathrm{SNR} > 15$ for up to $K_{\text{active}} \le 8$ concurrent speakers gated by a Thalamic Reticular Nucleus (TRN) winner-take-most mask.

#### 4. Upstream `Solis` & `Helion` Empirical Realities Incorporated
- **Manifold specialization (`Helion` `F1-v2` / `F2-2C`):** Verified `s2` leads raw speed and energy (`4.23M/s`, `-22.3%` uJ/ev vs. real control), while **Poincaré Ball (`h3`)** leads graph reachability (`94.54%`), Othello MSE (`0.0358`), and perturbation anisotropy (`2.50x`). `Holofield` therefore supports `su2` (default wave-capable spinor), `s2` (ultra-fast Euclidean/directional), and `h3` (hierarchical/tree) Holosphere backends behind one interface.
- **Key-encoder lesson (`Helion` `n037_a1` vs. `n037_a2`):** Even with exact nullspace math, naive retrieval encoders hit `0.0%` end-to-end accuracy (`rt1 = 9.4%`); fixing the representation/alignment jumped retrieval to `90.6%–96.9%`. Every `Holon` tap must fit explicit orthogonal Procrustes charts (*Plato's Key*) and verify blind-router recall separately from oracle-tap recall.
- **Slow context spinor (`Solis` Phase 7):** `Rank2CayleyContextSpinor` (`|m_t> in S^{D-1}`) adds **`+39.0 pp` mean-turn / `100.0%` Turn-8** on real degraded 8-turn `Qwen4-35B-A3B` streams at **`18 us/turn`**. Placing one per `Holon` tap gives low-cost cross-turn disambiguation.
- **`NNT` triage (`Solis` `RESEARCH-MASTER`):** Keep `NNT`'s distributed multi-state cell paradigm, bottom-layer re-injection, and algorithmic length-generalization suite (`sorting`, `binary addition`, `parity`), while rejecting dense $O(C^2)$ pairwise cell maps for general language modeling (`5x–13x` lower throughput).

---

## Part II — Synthesized Research Foundation (2025 – Dec 2026 & Classical Theory)

### 2.1 Looped, Multi-Cell & Equilibrium Reasoning

| Reference | Key Mechanism | Verified Constraint / Takeaway for `Holofield` |
| :--- | :--- | :--- |
| **Hamdi & Sasano** (Dec 2026), *Neural Network of Transformers* ([`2612.nnt`](https://www.alphaxiv.org/abs/2612.nnt)) | Multi-cell shared-weight recurrence with bottom-layer input re-injection; OOD length gen with `<25%` params. | Dense $O(C^2)$ inter-cell maps scale poorly; route heterogeneous ganglia via `O(G*M)` wave bus instead. |
| **Zhu, Jin, Huang, & You** (Dec 2026), *Do Loops Count as Reasoning Steps?* ([`arXiv:2612.25599`](https://arxiv.org/abs/2612.25599)) | Shows extra loops act as contractive confidence refinement (`42–68%` sharpen, `3–22%` flip). | **Convergence Trap:** outputs freeze near `K=3–4` while unconstrained latents cycle; requires Lie-algebra damping. |
| **Li et al.** (Oct 2026), *InfiLoop* ([`arXiv:2610.11570`](https://arxiv.org/abs/2610.11570)) | `O(1)`-memory loop-native attention residuals over prior loop states; scales past `20,000` test-time steps. | Adopt exponentially decayed anchor residual to prevent latent overthinking on long algorithmic tasks. |
| **Liang, Jin, & Pan** (Sept 2026), *Beyond the Training Horizon* ([`arXiv:2609.33144`](https://arxiv.org/abs/2609.33144)) | Shows looped states multiplex *content* and *status* (*live–consumed*, *fresh–aged*) subspaces. | Partition `Holosphere` spinors into explicit `N_content` and `N_status` slices to stop horizon overwrites. |
| **Zhang et al.** (Oct 2026), *Recurrent Looped Transformer* ([`arXiv:2610.07591`](https://arxiv.org/abs/2610.07591)) | Decouples parallel encoder from looped state-tracking decoder (solves non-$TC^0$ parity / $S_5$). | Motivates separating lightweight input transducer encoding from looped `Holosphere` state evolution. |
| **Movahedi et al.** (June 2026, NeurIPS), *Fixed-Point Reasoners* ([`arXiv:2606.18206`](https://arxiv.org/abs/2606.18206)) | Pre-norm contractive looped scaling enabling adaptive halting. | **Convergence != Correctness:** spurious OOD fixed points mandate external deterministic oracle gating. |

### 2.2 Oscillatory, Spinor & Geometric Algebra Dynamics

| Reference | Key Mechanism | Verified Constraint / Takeaway for `Holofield` |
| :--- | :--- | :--- |
| **Miyato, Löwe, Geiger, & Welling** (ICLR 2025 Oral), *AKOrN* ([`arXiv:2410.13821`](https://arxiv.org/abs/2410.13821)) | Spherical Kuramoto oscillators ($\dot{\mathbf{x}}_i = \Omega_i \mathbf{x}_i + \operatorname{Proj}_{T_{\mathbf{x}}}(\mathbf{c}_i + \sum_j J_{ij}\mathbf{x}_j)$). | Intrinsic skew-symmetric $\Omega_i$ sustains synchronization/binding; Euler steps drift (use Cayley). |
| **Pasqualetti & Guo** (June 2026), *Attention by Synchronization* ([`arXiv:2606.12059`](https://arxiv.org/abs/2606.12059)) | Kuramoto–Lohe synchronization on $S^{d-1}$ with **fixed reference anchors** gives almost-global unique convergence. | Anchor slow clock phases to avoid metastable chimera traps; use multi-spinor banks ($N_c \gg 1$) for capacity. |
| **Badolia et al.** (Aug 2026), *Kuramoto Neural Operator* ([`arXiv:2608.10234`](https://arxiv.org/abs/2608.10234)) | Links collective synchronization order parameter directly to downstream prediction uncertainty. | Validates binding `polyphase_n3` phase-dispersion variance into `Holofield`'s sleep-pressure accumulator. |
| **Yu** (Dec 2026), *Dual-Interaction Wave Dynamics* ([`arXiv:2612.40287`](https://arxiv.org/abs/2612.40287)) | Decouples **unitary phase-coherent interference** from **external ZOH dissipative integration**. | Mixing phase coupling and decay in one step collapses wave amplitude; split `wave_bus` into 2 stages. |
| **Boyer, Rusch, & Rus** (May 2025), *D-LinOSS* ([`arXiv:2505.12171`](https://arxiv.org/abs/2505.12171)) | Independent dissipation matrix $\mathbf{G}$ and frequency matrix $\mathbf{A}$ in oscillatory SSMs. | Enforce $\gamma_{\text{slow}} \ll \gamma_{\text{fast}}$ decoupled from $\omega_{\text{slow}}, \omega_{\text{fast}}$ for long horizon retention. |
| **Sheng et al.** (2026), *eSpinor* ([`arXiv:2610.29111`](https://arxiv.org/abs/2610.29111)); **Ruhe et al.** (NeurIPS 2023), *CGENN* | True $j=1/2$ $\mathrm{SU}(2)$ spinor message passing and even Clifford subalgebra $\mathcal{Cl}^+_{3,0}$ rotor layers. | Preserves Kramers double-cover sign and coherent phase interference lost by integer $\mathrm{SO}(3)$ irreps. |
| **Classical Foundations:** Lohe (2009); Krishnaprasad & Tan (2001); Markdahl et al. (2018); Villar et al. (2021); Puny et al. (2022) | Non-Abelian Kuramoto on $S^2/\mathrm{SU}(2)$; zero-SFU Cayley-LLG; almost-global sphere consensus; universal scalars & frame averaging. | Mathematical backbone of zero-SFU $\mathrm{SU}(2)$ Cayley integration and $O(N_c)$ equivariant frame canonicalization. |

### 2.3 Systems Neuroscience & Holographic VSA

| Reference | Key Mechanism | Verified Constraint / Takeaway for `Holofield` |
| :--- | :--- | :--- |
| **Miller, Brincat, & Roy** (Sept 2026), *Analog Cognition and Consciousness* (*J. Neurosci.* 46(33), e0711262026) | Slow $\alpha/\beta$ traveling waves act as inhibitory control stencils carving out patches for fast $\gamma$ content bursts. | Waves need spatial gradients ($\nabla \phi \neq 0$) and inhibitory gating, not uniform scalar global broadcast. |
| **Keller, Lyle, & Welling** (ICLR 2024), *Traveling Waves Encode the Recent Past* ([`arXiv:2309.08045`](https://arxiv.org/abs/2309.08045)) | Traveling wave PDE converts spatial coordinate into an online delay-line buffer of history. | Add 1D spatial phase shift $e^{i k_g x_g}$ across Holosphere taps on `HolographicWaveBus`. |
| **Schneider & Vinck** (*Neuron* 2021), *Coherence Through Communication* | Analytical/optogenetic proof that inter-areal coherence tracks sender power $P_X$ & connectivity $w_{XY}$. | Passive phase locking suffers broadcast capture; requires receiver subspace orthogonality + active TRN mask. |
| **Colgin et al.** (*Nature* 2009); **Hasselmo** (*TICS* 1999) | CA1 splits fast-$\gamma$ MEC encoding from slow-$\gamma$ CA3 retrieval across opposite theta phases; ACh gates plasticity. | Motivates biphasic encode/retrieve half-cycles inside `HolographicWaveBus` to eliminate echo loops. |
| **Halassa & Kastner** (*Nat. Neurosci.* 2017); **Wimmer et al.** (2015); **Rikhye et al.** (2018) | MD thalamus emits non-content contextual gain; GABAergic TRN shell actively inhibits competing modules. | `executive_route` acts as MD/TRN top-$K_{\text{active}}$ inhibitory gate rather than holding episodic payloads. |
| **Latchoumane et al.** (*Neuron* 2017); **Tononi & Cirelli** (2014); **Poe** (2017) | NREM SO-spindle-ripple triple lock + SHY downscaling; REM high-ACh/zero-NE theta-trough pruning. | Justifies spindle write-masks + SHY SVD compaction in NREM and oblique pruning in shadow REM. |
| **Plate** (1995), *HRR*; **Frady et al.** (2020), *Resonator Networks* | Unitary complex FHRR binding ($\odot$ exact inverse) and iterative $O(FDM)$ composite factorization. | Replaces blind low-damping random walk in REM with 3–5 step Resonator operator extraction. |
| **Yeung et al.** (2024/2026), *GHRR* ([`arXiv:2405.09689`](https://arxiv.org/abs/2405.09689)); **Kymn et al.** (NeurIPS 2024), *RNS-FHRR* ([`arXiv:2406.18808`](https://arxiv.org/abs/2406.18808)) | Non-commutative $U(m)$ (specifically $m=2$, $\mathrm{SU}(2)$) holographic binding; co-prime modular residue phase clocks. | Unifies ordered cross-modal binding with `Holosphere` spinors and eliminates integer clock wrap-around. |

### 2.4 Continual Nullspace Memory, Sleep Consolidation & Verification

| Reference | Key Mechanism | Verified Constraint / Takeaway for `Holofield` |
| :--- | :--- | :--- |
| **Cheng et al.** (2026), *Plato's Key* ([`arXiv:2612.33762`](https://arxiv.org/abs/2612.33762)) | Orthogonal Procrustes + scalar factor aligns hidden states across distinct frozen backbones. | Foundation for `Holon` multi-tap cross-modal alignment charts (`float64` SVD fit). |
| **Fang et al.** (ICLR 2025), *AlphaEdit* ([`arXiv:2410.02355`](https://arxiv.org/abs/2410.02355)) | Projects edits onto $\operatorname{null}(\mathbf{K}_0 \mathbf{K}_0^\top)$ for zero anchor interference. | Core `Holon` update rule; requires strict rank monitoring and `AutoMitosis` pre-split. |
| **Suresh & Hariharan** (June 2026), *Reproducibility Study of AlphaEdit* ([`arXiv:2606.26783`](https://arxiv.org/abs/2606.26783)) | Identifies `50–70%` rank saturation cliff and post-edit LayerNorm variance leakage. | Validates `Holofield`'s `50%` `AutoMitosis` trigger + **zero shared post-tap normalization** rule. |
| **Sugawara & Okada** (Oct 2026), *FedAlphaEdit* ([`arXiv:2610.11033`](https://arxiv.org/abs/2610.11033)) | Joint intersection nullspace $\bigcap_m \operatorname{null}(\mathbf{K}_m \mathbf{K}_m^\top)$ prevents multi-module **double collapse**. | Mandatory rule when consolidating multi-tap or batched NREM updates onto a shared `Holon`. |
| **Behrouz et al.** (2025–June 2026), *Titans / ATLAS / Nested Learning / Sleep* ([`arXiv:2606.03979`](https://arxiv.org/abs/2606.03979)) | Surprise-gated fast memory, Gram-whitened Omega batch writes, continuum clocks, NREM seeding + REM dreaming. | Direct foundation for multi-frequency `Holon` consolidation; warns unverified dreams hallucinate. |
| **Dey et al.** (June 2026), *SHARP* ([`arXiv:2606.00732`](https://arxiv.org/abs/2606.00732)) | Surprise-thresholded Wake buffering + input-gated accelerated NREM replay (`4x` clock tiers). | Validates state-triggered sleep scheduling without BPTT through unbounded Wake histories. |
| **`@tomdcore`** (`Toolbloxindex/OpenStriker`, MIT); **Jordan / Anthropic** (Dec 2026) | Negative oracle mutation testing (`10/10` kill), dual-mode `-O` sandbox isolation, `SPEC_LOCK` anti-vacuity. | Blueprint for `holofield/verify.py` and the 4-stage REM commit gate. |

---

## Part III — Upgraded Mathematical & Architectural Specification (`Holofield v1.0`)

### 3.0 Physical & Mathematical Motivation: Wiener Broadcast & The Three $(S^{D-1})^L$ Obstructions

Following Norbert Wiener's (1948) broadcast principle (*"to whom it may concern"*), active `Holospheres` emit structured equivariant signals into a bounded shared medium (`HolographicWaveBus`) rather than maintaining dense $O(L^2)$ point-to-point wiring, allowing only phase-resonant receivers to respond. Three mathematical obstructions on $(S^{D-1})^L$ motivate this architecture:

1. **Spatial Locality Obstruction:** Pure nearest-neighbor coupling restricts information flow to local light cones, imposing $O(\operatorname{diam})$ delay on cross-modal binding; conversely, all-to-all coupling scales as $O(L^2)$. A shared $M$-mode unitary wave bus couples $G$ ganglia in $O(G \cdot M)$ while keeping spatial traveling-wave delay history.
2. **Closed-System Liouville Volume Lock ($\gamma = 0$):** Pure skew-symmetric unitary precession is divergence-free ($\operatorname{div}_{S^{D-1}} \mathbf{v} = 0$) and preserves phase-space measure identically. Without open dissipative relaxation ($\gamma > 0$), noise cannot be damped and trajectories cannot contract onto attractors. Conversely, $\gamma > 0$ *without* a persistent input-injection anchor ($\lambda_{\text{anc}} > 0$) risks Markdahl-style consensus collapse onto a single trivial pole on $S^{D-1}$ across deep loops.
3. **Single-Potential Vainberg Reciprocity (Vainberg 1964):** Any autonomous flow derived from a single scalar potential has a symmetric Jacobian ($D\mathbf{F} = (D\mathbf{F})^\top$), forbidding asymmetric causal sequence transitions ($A \to B$), traveling waves, and directed encode/retrieve loops. `Holofield` breaks reciprocity cleanly through non-potential skew-symmetric precession ($\omega \neq 0$), non-commutative $\mathrm{SU}(2)$ GHRR binding, and biphasic encode/retrieve gating.

### 3.1 `Holosphere` (`holofield/holosphere.py` + `holofield/spinor_math.py`)

Each `Holosphere` runs the same canonical geometric core, specialized strictly by lightweight input/output transducers (`vision_2d`, `language_seq`, `compute_math`, `executive_route`). It supports three manifold backends via configuration:
- **`"su2"` (default):** True unit spinors / rotors $q_i \in \mathrm{SU}(2) \cong S^3 \subset \mathbb{H} \cong \mathbb{R}^4$ (`float4`-aligned for 128-bit SMEM/register loads on `SM_86`).
- **`"s2"` / `"sd"` (speed & capacity opt-in):** Generalized $O(D)$ zero-root unit-sphere dynamics on $S^{D-1}$ (defaulting to `D = 3`, `S^2`, matching `Helion`'s 12-FLOP fast path, and cleanly supporting arbitrary `D` such as `D = 8`, `S^7`, for Holosphere capacity ablations).
- **`"h3"` (hierarchical/graph opt-in):** `Helion` zero-sqrt Poincaré-ball Möbius gyrovector updates ($c \|\mathbf{y}\|^2 \le 0.995$).

**Explicit Open-Spinor Parameter Triple `(omega, gamma, lambda_anc)`:**
- **`omega`:** Coherent skew-symmetric precession rate (strictly Liouville measure-preserving when `gamma == 0`).
- **`gamma >= 0`:** Open dissipative relaxation rate ($\gamma > 0$ breaks Liouville lock for noise-damping attractor contraction). *Symbol disambiguation note:* do **not** confuse this open-relaxation $\gamma$ with `Solis`'s legacy `(gamma_gyro, alpha_gilbert)` notation, where `gamma` denoted gyromagnetic precession and `alpha` denoted Gilbert damping.
- **`lambda_anc >= 0`:** Persistent input-injection anchor weight ($\mathbf{h}_i^{(k)} = \mathbf{h}_{\text{rec},i}(\mathbf{s}^{(k)}) + \lambda_{\text{anc}} \mathbf{u}_i^{(0)}$), preventing deep damped loops (`K = 64–128`) from collapsing distinct inputs onto a single trivial pole (`pairwise_cos < 0.99`).

**Generalized $O(D)$ Zero-Root Conformal Möbius & Tangent-Cayley Retraction on $S^{D-1}$:**
Unifying `D = 3` ($S^2$), `D = 4` ($S^3 \cong \mathrm{SU}(2)$), and arbitrary `D` (e.g., `D = 8` on $S^7$) without output square roots (Lipton, Mirollo, & Strogatz 2021):
$$T_{\mathbf{a}}(\mathbf{s}) = \frac{(1 - \|\mathbf{a}\|_2^2)\,\mathbf{s} + 2(1 + \mathbf{a}\cdot\mathbf{s})\,\mathbf{a}}{1 + 2(\mathbf{a}\cdot\mathbf{s}) + \|\mathbf{a}\|_2^2} \in S^{D-1}, \qquad \mathbf{a} = \frac{\frac{\gamma \Delta t}{2}\,\mathbf{h}}{1 + \left(\frac{\gamma \Delta t}{2}\right)^2 \|\mathbf{h}\|_2^2} \quad \left(\|\mathbf{a}\|_2 \le \tfrac{1}{2} < 1\right).$$
Let $r^2 = \|\mathbf{a}\|_2^2$ and $c = \mathbf{a}\cdot\mathbf{s}$. For any $\|\mathbf{s}\|_2 = 1$, direct expansion gives the exact algebraic identity:
$$\|(1 - r^2)\mathbf{s} + 2(1 + c)\mathbf{a}\|_2^2 = (1 - r^2)^2 + 4c(1 - r^2)(1 + c) + 4(1 + c)^2 r^2 \equiv (1 + 2c + r^2)^2.$$
Thus $\|T_{\mathbf{a}}(\mathbf{s})\|_2 \equiv 1$ identically in $O(D)$ FLOPs using **1 scalar division and 0 `sqrt()` calls**. When $\mathbf{a} \perp \mathbf{s}$ ($c = 0$), $T_{\mathbf{a}}(\mathbf{s})$ reduces identically to the orthogonal-tangent Cayley step $\frac{(1 - r^2)\mathbf{s} + 2\mathbf{a}}{1 + r^2}$.

**Zero-SFU $\mathrm{SU}(2)$ Quaternionic Cayley-Kuramoto-Lohe Update:**
Partition the $N_c$ spinors into explicit **content** and **status** slices ($N_c = N_{\text{content}} + N_{\text{status}}$, addressing Liang et al. `2609.33144`). Given local effective field $h_i^{(k)} = \sum_j J_{ij} q_j^{(k)} + c_i^{(k)} \in \mathbb{H}$:

1. **$O(1)$ Streaming Anchor-Decay Input Residual** (addressing `InfiLoop` `2610.11570` & `NNT` bottom re-injection):
   $$c_i^{(k)} = (1 - \beta_k)\, c_i^{(0)} + \beta_k\, \tilde{c}_i^{(k)}, \qquad \beta_k \in [0, 1].$$
2. **Global Singularity-Free $\mathfrak{su}(2)$ Tangent Generator:**
   $$\mathbf{w}_i^{(k)} = \frac{\Delta t}{2}\!\left(\Omega_i + \lambda_{\text{eq}}\, \operatorname{Im}\!\left(h_i^{(k)} \bar{q}_i^{(k)}\right)\right) \in \mathfrak{su}(2) \cong \operatorname{Im}\mathbb{H},$$
   where $\lambda_{\text{eq}} \in (0, 1]$ damps **inside the Lie algebra** (zero SFU instructions), and intrinsic $\Omega_i \in \mathfrak{su}(2)$ maintains a live Hopf-fiber phase clock even after the Bloch vector contracts.
3. **Exact Zero-SFU Cayley Rotor Step (1 scalar div, 0 `sqrt`/`sin`/`cos`):**
   $$\operatorname{cay}_{\mathrm{SU}(2)}(\mathbf{w}_i) = \frac{(1 - \|\mathbf{w}_i\|_2^2) + 2\mathbf{w}_i}{1 + \|\mathbf{w}_i\|_2^2} \in S^3, \qquad q_i^{(k+1)} = \operatorname{cay}_{\mathrm{SU}(2)}\!\left(\mathbf{w}_i^{(k)}\right) q_i^{(k)}.$$
   Algebraically $|\operatorname{cay}_{\mathrm{SU}(2)}(\mathbf{w}_i)|^2 \equiv 1$ identically, preserving $\|q_i\|_2 = 1$ to machine precision (`<= 1e-12` in `float64` across 128+ loops).
4. **Hopf Projection on Demand:** $\mathbf{s}_i = q_i \mathbf{k} \bar{q}_i \in S^2$ (12 multiply-adds, 0 divisions/SFUs).
5. **Wake Contraction & Halting:** Enforce $\|\mathbf{J}\|_{\text{op}} < \min_i \|c_i\|_2$ during fast Wake inference (hemispherical local contraction), and monitor stopping via `GenericLyapunovHalter` (critically damped monotonic energy drop, no learned halting net).

**`EquivariantFrameReadout` (`holofield/frame_readout.py`) — $O(N_c)$ Complete + Inter-Module Holonomy:**
Compute three learned equivariant anchor vectors $\mathbf{a}_m^{(A)} = \sum_{i=1}^{N_c} u_{mi}\, \mathbf{s}_i^{(A)}$ ($m = 1, 2, 3$) inside Holosphere $A$ and Gram-Schmidt construct an orthonormal right-handed frame $F_A \in \mathrm{SO}(3)$ (with smooth norm-gated fallback when $\|\mathbf{a}_1 \times \mathbf{a}_2\| \to 0$) lifted to its canonical rotor $Q_A \in \mathrm{SU}(2)$:
$$\tilde{q}_i^{(A)} = \bar{Q}_A q_i^{(A)} \in S^3, \qquad i = 1, \dots, N_c.$$
- **Intra-module exact global invariance:** Under $q_i^{(A)} \mapsto U q_i^{(A)}$ ($U \in \mathrm{SU}(2)$), $Q_A \mapsto U Q_A$ so $\tilde{q}_i^{(A)}$ is invariant to machine precision (`<= 1e-12` in `float64`) while preserving **all** channel indices, rank-3 Gram geometry, and exact chirality in $O(N_c)$ scalars (plus optional van Oosterom–Strackee solid angles $\Omega_{ijk}$ on anchor triples).
- **Inter-module equivariant transport:** Holosphere $A$ exports the **paired packet** $(Q_A, \{\tilde{q}_i^{(A)}\})$ onto `HolographicWaveBus` and `Holon` taps. Cross-module coupling operates on the **relative gauge holonomy** $Q_{AB} = \bar{Q}_A Q_B \in \mathrm{SU}(2)$—preserving global diagonal $\mathrm{SU}(2)_{\text{diag}}$ symmetry and coherent wave interference. Strict scalar projection is applied *only* at final non-geometric task readouts.

### 3.2 `HolographicWaveBus` (`holofield/wave_bus.py`)

A compact L2-resident shared wave medium coupling $G$ Holospheres and `Holon` taps in **`O(G * M)`** time:

1. **Co-Prime Residue Phase Clock (`RNS-FHRR`):**
   Maintain $L = 8$ co-prime modular frequencies $m_\ell \in \{3, 5, 7, 11, 13, 17, 19, 23\}$ as unit complex phasors $z_\ell(t) \in U(1)$. Each sequence step multiplies $z_\ell \leftarrow z_\ell e^{2\pi i / m_\ell}$ (exact norm `1.0`, zero Brownian drift, collision-free period $\prod m_\ell = 223{,}092{,}870 > 2.23 \times 10^8$ steps). Slow-cycle integration windows stretch dynamically with active item load (Axmacher et al. 2010).
2. **Non-Commutative $\mathrm{SU}(2)^{M/2}$ GHRR Wave Field + Spatial Traveling Shift:**
   Store $M = 1024$ complex modes as $512$ block-unitary $2 \times 2$ $\mathrm{SU}(2)$ quaternions (`8 KiB` FP32). Role-filler packets bind non-commutatively ($\mathbf{U}_{\text{role}} \mathbf{U}_{\text{filler}} \neq \mathbf{U}_{\text{filler}} \mathbf{U}_{\text{role}}$) and imprint a 1D spatial traveling-wave phase offset $e^{i k_g x_g}$ per Holosphere position $x_g$ (encoding recent sequence history as spatial phase gradient; Keller et al. 2024).
3. **DIWD Two-Stage Step + Biphasic Encode/Retrieve Split:**
   - **Stage 1 (Unitary Interference — Norm-Preserving):**
     - *Encode Half-Cycle* ($\phi_{\text{slow}} \in [0, \pi)$): active Holospheres write role-bound equivariant packets; `Holon` top-down feedback attenuated.
     - *Retrieve Half-Cycle* ($\phi_{\text{slow}} \in [\pi, 2\pi)$): `Holon` hubs emit associative completions; external sensory writes attenuated.
   - **Stage 2 (Decoupled ZOH Dissipative Decay):** Apply independent exponential decays $\gamma_{\text{slow}} \ll \gamma_{\text{fast}}$ per band so sequence frames persist across steps while transient binding packets clear cleanly (`DIWD` `arXiv:2612.40287`; `D-LinOSS` `arXiv:2505.12171`).
4. **MD/Pulvinar + TRN Top-$K_{\text{active}}$ Inhibitory Gate & Haar-Calibrated Routing (`haar_calibrate: bool = True`):**
   Driven by `executive_route`, allow at most $K_{\text{active}} \le \lfloor M / (6 \ln D) \rfloor$ concurrent writers per fast cycle (e.g., $K_{\text{active}} \le 4$ for the 4-Holosphere `FruitFlyNetwork`), enforcing $\mathrm{SNR} > 15$ against crosstalk and eliminating passive broadcast capture.
   When scoring phase-selective resonance across $N_b = d_h / D$ independent unit blocks $\mathbf{q}_b, \mathbf{k}_b \sim \operatorname{Unif}(S^{D-1})$ ($\|\mathbf{q}_b\|_2 = \|\mathbf{k}_b\|_2 = 1$), each block inner product has variance $\operatorname{Var}[\mathbf{q}_b \cdot \mathbf{k}_b] = 1/D$, so the unnormalized block-sum logit $S = \sum_{b=1}^{d_h / D} \mathbf{q}_b \cdot \mathbf{k}_b$ has:
   $$\operatorname{Var}[S] = \frac{d_h}{D} \cdot \frac{1}{D} = \frac{d_h}{D^2} \implies \operatorname{Std}[S] = \frac{\sqrt{d_h}}{D}.$$
   Scaling logits by the **Haar-calibrated temperature** $\beta_h = D / \sqrt{d_h}$ restores exact unit variance $\operatorname{Var}[\beta_h S] = 1$ (whereas standard Transformer $1/\sqrt{d_h}$ under-sharpens variance to $1/D^2$). *Implementation guard:* expose `haar_calibrate: bool = True` for direct A/B ablation against $1/\sqrt{d_h}$, and apply $\beta_h = D / \sqrt{d_h}$ to the **unnormalized** sum over unit-$S^{D-1}$ blocks (do **not** pre-divide $\mathbf{q}, \mathbf{k}$ by $\sqrt{d_h / D}$).
5. **Homeostatic Sleep-Pressure Accumulator:**
   Accumulate scalar sleep pressure $P_{\text{sleep}}(t)$ from `polyphase_n3` cross-phase synchronization variance (KNO `arXiv:2608.10234`) plus unresolved routing abstentions.

### 3.3 `Holon` (`holofield/holon.py`)

Multi-tap orthogonal associative hub wrapping `Vibin6up/Solis` (with a clean standalone NumPy/PyTorch fallback adapter for offline CI without `Solis` installed):

1. **Per-Tap Alignment Charts:** Each Holosphere attaches via a `float64`-solved orthogonal Procrustes chart (*Plato's Key* `arXiv:2612.33762`) plus a lightweight **`Rank2CayleyContextSpinor`** (`|m_t> in S^{D-1}`, `18 us/turn`) for cross-turn cue disambiguation.
2. **Zero Shared Post-Tap Normalization Rule:** Every attachment tap reads through its isolated linear orthogonal subspace projection with **no shared cross-modality LayerNorm/RMSNorm** downstream of the edit tap (`arXiv:2606.26783` safeguard).
3. **GDN-2 / Chunkwise WY (`C=64`) Error-Correcting Delta Memory:** Supports exact sequential updates and chunkwise parallel WY triangular solves for batched NREM consolidation.
4. **Joint Intersection Nullspace Projection (`FedAlphaEdit`):** When consolidating multiple episodes across multiple taps simultaneously, compute the update in `float64`/`complex128` inside the **joint nullspace**:
   $$\mathbf{P}_{\text{joint}} = \operatorname{Proj}\!\left(\bigcap_{\tau \in \text{protected}} \operatorname{null}\!\left(\mathbf{K}_\tau \mathbf{K}_\tau^\top\right)\right), \qquad \Delta \mathbf{W}_{\text{safe}} = \Delta \mathbf{W}\, \mathbf{P}_{\text{joint}}.$$
   Never sum independently projected $\Delta \mathbf{W}_A + \Delta \mathbf{W}_B$.
5. **Digital Neurogenesis (`AutoMitosis`) & `0.85` Rank-Guarded Oblique `forget_episode()`:** Trigger zero-shock daughter-Holon splits (`0.0` Step-0 diff) when post-SHY free nullspace utilization reaches `~50%`, and pre-split automatically if `rank(K_keep) >= 0.85 * d_k` before oblique deletion collapses the nullspace.
6. **GA102-Aligned `MoRAM` 3-Tier Storage Hierarchy:**
   - **Tier 1 (Pinned L2):** `128 KiB` FP16 centroid table (`1,024 × 64`) for router-free key self-activation.
   - **Tier 2 (Hot L2 LRU):** `<= 256` active `16 KiB` channel payloads (`4.0 MiB` ceiling, leaving headroom in RTX 3090's `6 MiB` L2).
   - **Tier 3 (Cold VRAM / Disk):** `0o600` atomic persisted archive for unlimited cold domains and exact restart recovery.

### 3.4 `HomeostaticSleepController` (`holofield/sleep_controller.py`)

State-driven, self-paced controller (no blind cron daemons, zero silent systemd timers):

1. **Wake State (external input open, high damping):**
   - Runs live multi-Holosphere inference across `HolographicWaveBus`.
   - Filters candidate episodes through **`SurpriseGate`** (unconditionally rejects `WORKER_SELF_REPORT`) and **`AdaptiveConformalCalibrator`** (`Bern(p_aud)` sparse spot audit with hard safety clamp `min_safety_tau`).
   - Buffers verified surprise episodes in a bounded `0o600` inbox and increments $P_{\text{sleep}}(t)$.
2. **NREM Consolidation State (auto-triggered when $P_{\text{sleep}} \ge P_{\text{thresh}}$; external input gated):**
   - **Spindle Write Masks:** Open plasticity *only* on taps tied to the buffered episodes; untouched taps (`language_seq`) remain bit-frozen.
   - **SHY Singular-Value Compaction:** Rank-distill collinear/redundant buffered episode directions inside the new candidate subspace *before* checking the `50%` `AutoMitosis` split threshold (preventing runaway channel growth).
   - **Algebraic Consolidation:** Execute closed-form **Joint-Nullspace `AlphaEdit` / `AutoMitosis`** (zero BPTT), flush the episodic buffer, and reset $P_{\text{sleep}}$.
3. **REM Recombination State (external input off, live outputs blocked, isolated shadow copy):**
   - **PGO-Seeded Resonator Factorization:** Sample pairs of consolidated `Holon` taps and run `3–5` Resonator unbinding/cleanup iterations on a shadow `HolographicWaveBus` to propose factorized cross-modal composite operators.
   - **Theta-Trough Oblique Pruning:** On opposing shadow phases, apply oblique `forget_episode()` to redundant or mutually conflicting shadow traces.
   - **4-Stage Deterministic Commit Gate:** Promote a shadow proposal to live weights **only** if all four pass:
     1. *Round-Trip Cycle Consistency* on the shadow wave bus (`vision -> math -> vision` reconstruction).
     2. *Independent Deterministic Oracle + `10/10` Negative-Oracle Mutation Kill Rate* (`OpenStriker`-style AST/code mutants; weak oracles blocked as `VACUOUS_ORACLE`; unlabeled proposals quarantined in `AWAITING_ANCHOR` via `AnchorEvidenceGate`).
     3. *Joint-Nullspace Orthogonality Verification* against every protected anchor key across all taps.
     4. *Bit-Exact `0.0` Non-Regression Drift Audit* across all untouched Holospheres and prior certified tasks.
   - Emit `0o600` SHA-256 JSON cycle receipts. Any failure triggers atomic `snapshot()/restore()` rollback with **`0.0` live weight drift**.

---

## Part IV — Proposed Package Architecture & Hardware Memory Map

### 4.1 Clean-Room File Tree (Next Phase: Implementation)

```text
Holofield/
├── LICENSE                          # Apache License, Version 2.0 (exists)
├── NOTICE                           # Attribution & clean-room citations (exists)
├── MISSION.md                       # LocalRSI-aligned founding mission (exists)
├── README.md                        # Repo overview & status (exists)
├── BLUEPRINT.md                     # This v1.0 specification (exists)
├── pyproject.toml                   # Phase 0: optional Solis/Helion extras
├── holofield/
│   ├── __init__.py                  # Public exports
│   ├── spinor_math.py               # Zero-SFU SU(2) Cayley, Hopf, van Oosterom–Strackee, S^2 & H^3 ops
│   ├── frame_readout.py             # O(N_c) EquivariantFrameReadout & relative holonomy Q_AB
│   ├── holosphere.py                # Holosphere (content/status split, anchor residual, GenericLyapunovHalter)
│   ├── wave_bus.py                  # RNS-FHRR clock, SU(2)^(M/2) GHRR field, DIWD, biphasic TRN gate
│   ├── holon.py                     # Procrustes taps, Rank2Cayley, GDN-2/WY, joint nullspace, SHY, MoRAM
│   ├── verify.py                    # SurpriseGate, ACI calibrator, 10-mutant oracle tester, AnchorEvidenceGate
│   ├── sleep_controller.py          # Wake / NREM-SHY / Resonator-REM controller + 0600 receipts
│   └── fruit_fly.py                 # 4-Holosphere FruitFlyNetwork (vision_2d, language_seq, compute_math, executive_route)
├── lean/HolofieldInvariants/        # Phase 2: Lean v4.14 proofs (SU(2) Cayley norm, joint nullspace, RNS period)
├── benchmarks/
│   └── bench_fruit_fly_and_nnt.py   # Disjoint cross-modal + NNT length-gen (parity/addition/sorting) + matched controls
└── tests/
    └── test_holofield_phase0.py     # 12 deterministic proof & falsification tests (tempfile.TemporaryDirectory)
```

### 4.2 Hardware Cache & Memory Budget

| Subsystem | RTX 3090 (`SM_86`, 24 GiB @ 275 W) Target | Household `6–8 GB` GPU / CPU Profile | Physical Residence |
| :--- | :--- | :--- | :--- |
| **Per-`Holosphere` Core** (`su2`/`s2`/`h3`) | `32–48 KiB` packed (`float4`-aligned) | `32 KiB` FP16/INT8 or FP32 CPU | SM Registers & L1/SMEM |
| **`HolographicWaveBus`** (`M = 1024`, `512` `SU(2)` blocks + `L = 8` RNS) | **`~8.1 KiB`** FP32 | **`~8.1 KiB`** FP32 | Shared L2 / CPU L1D |
| **`MoRAM` Centroid Table** (`1,024 × 64` FP16) | **`128 KiB`** exact | **`64–128 KiB`** FP16 | Pinned L2 / CPU L2 |
| **Hot `Holon` Bank** (`256 × 16 KiB` LRU slots) | **`4.00 MiB`** (`<= 384` ceiling) | `0.5–1.5 MiB` (`32–96` hot slots) | L2 Hot Set / CPU L3 |
| **Total Active L2 Working Set** | **`~4.14 MiB` / `6.00 MiB` (`69%`)** | **`< 1.7 MiB`** | Leaves headroom for CUDA driver/staging |
| **Cold `Holon` Archive + `0600` Receipts** | Host RAM / NVMe / VRAM spill | Host RAM / NVMe (`+0` GPU VRAM in CPU mode) | Cold Storage |

---

## Part V — Phased Roadmap & Pre-Registered Falsification Gates

### Phase Overview

- **Phase 0 (Pure Math & Proof Skeleton — CPU / `float64` + PyTorch):** Clean-room implementation of `holofield/*.py`, `FruitFlyNetwork`, and `12/12` deterministic proof & falsification tests (`tests/test_holofield_phase0.py`) plus `bench_fruit_fly_and_nnt.py --quick`.
- **Phase 1 (Matched-Budget Real-Data Validation — RTX 3090 + `6–8 GB` Profile):** Wire read-only `Solis` `v1.0.1` adapter and real modality encoders (fixing `n037`-style key alignment); run blind-router vs. oracle-tap attribution across `su2` vs. `s2` vs. `h3` Holospheres against parameter- and FLOP-matched MLP/Transformer/FHRR controls.
- **Phase 2 (Fused `SM_86` CUDA Kernels & Lean 4.14 Proofs):** Add `float4` zero-SFU `SU(2)` Cayley persistent kernel + `cp.async` wave-bus staging with `ncu` bank-conflict/DRAM-floor audit (`0` spills) and `lean/HolofieldInvariants/` (`SU(2)` norm preservation, joint-nullspace invariance, RNS clock collision freedom, `SPEC_LOCK.json` anti-vacuity).
- **Phase 3 (Closed-Loop Continual Learning & Household Deployment):** Integrate with `LocalRSI` / `solisd` sidecar socket, full `0600` ownership CLI (`inspect`, `correct`, `forget`, `rollback`), and multi-seed wattage/joules-per-verified-task benchmarks.

### Pre-Registered Phase 0/1 Proof & Falsification Gates (`tests/test_holofield_phase0.py`)

| Test ID | Verification Target | Pre-Registered Pass Threshold | On Failure |
| :--- | :--- | :--- | :--- |
| **`test_01`** | **Zero-SFU `SU(2)` Cayley Norm & Contraction** | `max_norm_err <= 1e-12` (`float64`, 128 loops); `GenericLyapunovHalter` monotonic energy increase `<= 1e-12`; `s2` & `h3` manifold invariants pass. | Block commit |
| **`test_02`** | **Hopf Phase Coherence & `EquivariantFrameReadout`** | Constructive vs. destructive interference preserved (`psi` vs `-psi`); global $\mathrm{SU}(2)/\mathrm{SO}(3)$ invariance `<= 1e-12`; cross-module holonomy $Q_{AB}$ distinguishes rotated pairs; `FP64` `gradcheck <= 1e-9`; coplanar triple solid angle matches van Oosterom–Strackee (`±2*pi`). | Block commit |
| **`test_03`** | **`RNS-FHRR` Clock & `SU(2)` GHRR Wave Bus** | Zero collision and `<= 1e-12` norm drift over `10,000` steps; non-commutative binding (`A*B != B*A`); biphasic encode/retrieve eliminates echo gain; TRN top-$K_{\text{active}}$ gate achieves `top1 == 1.0` (`SNR > 15`). | Block commit |
| **`test_04`** | **`Holon` Joint Nullspace vs. Double-Collapse Control** | Independent-merge control *exhibits* cross-tap drift (`> 1e-3`); **joint intersection nullspace** achieves `drift <= 1e-12`; zero shared post-tap norm check passes; `AutoMitosis` keeps `100%` retention across `50%` split; `0.85` rank-guarded `forget_episode()` gives `sib_drift <= 1e-12`. | Block commit |
| **`test_05`** | **SHY Compaction & Anti-Runaway Mitosis** | Stream of collinear noisy episodes is rank-compressed by SHY inside NREM, strictly reducing daughter-Holon spawns vs. uncompacted append-only control while maintaining `100%` anchor retention. | Block commit |
| **`test_06`** | **Wake / NREM-SHY / Resonator-REM Safety** | Auto-triggers NREM on `P_sleep >= P_thresh`; `SurpriseGate` rejects `WORKER_SELF_REPORT`; `OracleMutationTester` kills `10/10` mutants (`VACUOUS_ORACLE` blocked); hallucinated REM proposals rejected with exact **`0.0` live weight drift**; valid `0o600` SHA-256 receipts written. | Block commit |
| **`test_07`** | **4-Holosphere `FruitFlyNetwork` (Disjoint + Blind)** | `assert_disjoint_splits()` passes (`0` entity/template overlap); blind-router `vision_2d + language_seq -> compute_math` binding `>= 0.95` while untouched `language_seq` retention drift `== 0.0`. | Block commit |
| **`test_08`** | **NNT-Style Length Generalization Suite** | Parity (`1–40 -> 1,000`), binary addition (`4–16 -> 32`), and sorting (`4–16 -> 50`) outperform parameter- and FLOP-matched carry-last baseline; content/status partition ablation recorded honestly. | Log & report honestly |
| **`test_09`** | **Open Relaxation, Anti-Collapse Anchor & Zero-Root $O(D)$ Möbius Parity** | Across `D = 3` ($S^2$), `D = 4` ($S^3 \cong \mathrm{SU}(2)$), and `D = 8` ($S^7$): `gamma > 0` contracts perturbed noise while `gamma == 0` remains non-contracting (Liouville lock); `lambda_anc > 0` prevents trivial-pole collapse (`pairwise_cos < 0.99` over `64–128` damped loops for distinct inputs); zero-root $O(D)$ Möbius retraction holds `max_norm_err <= 1e-12` and `FP64` `gradcheck <= 1e-9`. | Block commit |
| **`test_10`** | **Haar-Calibrated Hyperspherical Routing Margin** | `haar_calibrate=True` ($\beta_h = D / \sqrt{d_h}$) achieves `top1 == 1.0` and improves or matches resonant-vs-distractor logit separation over `haar_calibrate=False` ($1 / \sqrt{d_h}$) on $S^{D-1}$ without numerical instability. | Block commit |
| **`test_11`** | **Upstream Read-Only Boundary & `MoRAM` Ceiling** | Active L2 working set verified `<= 4.25 MiB`; zero modifications to `Solis`/`Helion`/`LocalRSI` repos; zero systemd timers added. | Block push |
| **`test_12`** | **Repo Hygiene, Privacy & Citation Audit** | `0` personal-leak grep hits; Apache-2.0 license header verified; all required clean-room citations present in `NOTICE`, `README.md`, and module docstrings. | Block push |

### Non-Negotiable Operational Rules
1. Work strictly inside `Holofield`; never modify `Solis`, `Helion`, `LocalRSI`, live services, GPU power caps, or system drivers.
2. Zero silent background daemons or `systemd` timers.
3. Zero hand-coded regex/stemming/synonym routing crutches in core neural routing (all routing flows through geometry, Procrustes charts, and TRN-gated wave resonance).
4. Record every failed prediction, ablation regression, and scope limitation openly alongside successes.
