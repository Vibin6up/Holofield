<!--
Copyright 2026 Michael Rainwater

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# `Holofield v4.0` Master Architecture & Build Plan: Bilateral Biphasic Spinor–Soliton Possibility Engine

**Author:** Michael Rainwater  
**Target Repository:** `Vibin6up/Holofield` (`~/Holofield`)  
**Baseline / Current Version:** `Holofield v5.3.0` (`Sprints Q0–Q19`, `Gates Q-01..Q-21` — `27` Lean `v4.14.0` modules / `175` pure-kernel theorems, `0` `native_decide`, `meta_files`-locked in [`SPEC_LOCK.json`](lean/HolofieldInvariants/SPEC_LOCK.json))  
**Mathematical Companion Paper:** [`docs/QUANTUM_CLASSICAL_POSSIBILITY_FIELD_PAPER.md`](docs/QUANTUM_CLASSICAL_POSSIBILITY_FIELD_PAPER.md) (Standalone Repository: [`Vibin6up/QCPF`](https://github.com/Vibin6up/QCPF))  
**Date:** December 29, 2026  
**Hardware Envelope:** RTX 3090 (`SM_86`, `24 GiB`, `6 MiB` shared L2 cache; `CUDA_HOME=/usr/local/cuda`, `nvcc V13.5.79`, PyTorch `cuda:0` active — ignore any `nvidia-smi` NVML CLI library-mismatch warning) · Replication Target: `6–8 GiB` consumer GPUs & CPUs · **Strict L2 Budget:** `<= 4.25 MiB` active working set · **Zero `LayerNorm` / `BatchNorm` / `GroupNorm` / buried MLPs**  
**Non-Negotiable Boundaries:** Never modify `~/Solis`, `~/Helion`, standalone `QCPF`, live `novus.service`, or `Seppia`/`Strata`/`Hermes`. Zero unapproved daemons or timers. Clean-room original Python/NumPy/PyTorch/CUDA/Lean 4 (`Apache-2.0`). Zero consciousness claims ([`MISSION.md`](MISSION.md)).

---

## 1. Why We Are Upgrading `Holofield` & What Quantum Possibility Fields Unlock

In `Holofield v3.2.0`, every `Holosphere` slot enforces strict unit length (`||q_i|| == 1`) under continuous overdamped relaxation (`mu = 6.0, alpha = 2.2`, zero `O`-step fluctuations), discarding both **amplitude/density ($\Phi_i$)** and **wave quadrature ($\Psi_{\mathrm{wave},i} = \sqrt{\Phi_i(1-\Phi_i)}$)**. Combined with non-demodulated carrier precession (`include_fiber=False`), Hopf quotienting (`hopf_project_s2`), `SHA-256` memory hashing, and a live split-brain bypass (`step_brain()` skipped in 3D), `v3.2.0` behaves as a collection of disconnected classical point-trajectory smoothers rather than a true **possibility-field neural engine**.

`Holofield v4.0` assimilates every proven `v3.2.0` asset while redesigning the propagation, hemispheric, wave-bus, perceptual, memory, and collapse loops around the **Pauli–Madelung biphasic spinor–soliton framework** derived in [`QUANTUM_CLASSICAL_POSSIBILITY_FIELD_PAPER.md`](docs/QUANTUM_CLASSICAL_POSSIBILITY_FIELD_PAPER.md):

| Capability Dimension | `Holofield v3.2.0` (Current Baseline) | `Holofield v4.0` (Bilateral Biphasic Spinor–Soliton) | Why It Matters (Math & Biology) |
| :--- | :--- | :--- | :--- |
| **1. `O(1)`-Memory Temporal Sequence Recognition** | 7-byte `BitwiseXORInductionCache` + passive `GenericLyapunovHalter` (`0` resonant depth) | **1-spinor Golden-Ratio `2QCFA` Resonator** (`R(pi*phi)` rational Cayley) + **3-channel competing-hazard collapse** | Recognizes non-context-free quasi-periodic patterns (`FIBONACCI`) in `O(1)` registers where every `o(log n)`-space classical stochastic model provably fails (Say, `arXiv:2612.42871`). |
| **2. Multi-Instance & Occluded 3D Perception** | `S²` expectation `<x> = sum(loc_probs * grid_x)` blurs bimodal peaks onto solid walls; `1` slot/class | **Multi-peak Born/hazard peak collapse** + `3`-tap odd Panum `k_ticks >= 2` spinor quadrature (`Phi_i in [0.04, 1]`) | Eliminates AkOrN's *"grouping as smoothing"* appearance erasure (Ilanyan, NeurIPS 2026) and prevents phantom midpoint bearings between twin targets or slatted-fence gaps. |
| **3. Simultaneous Dual-Task Survival & Vigilance** | Unilateral ganglia (`H³` PFC labeled "Logic", `SU(2)` Social labeled "Creative"); convex averaging | **True Bilateral Twin-Chassis `SL(2,C)` (`H_R` vs. `H_L`)** + `PV+` `GABA_A` antiphase isolation + `L1` `GABA_B` fork-shunt + SC bypass | Solves *simultaneous* focal foraging (`H_L`, `d_L > 0`) and broad predator/OOD vigilance (`H_R`, `d_R -> 0+`) without cross-talk (Rogers & Vallortigara 2004; Kang et al. *PNAS* 2026; Palmer et al. *Science* 2012). |
| **4. Non-Commutative Cue-Order & Discourse** | `hopf_project_s2` erases `U(1)` phase & `Z_2` spinor sign; `511/512` `WaveBus` blocks replicated identically | **Full `SU(2)` double-cover callosal sheaf transport** (`U_ba^call`) + `FramePacket` spectral routing across all `512` blocks | Closes Flatt's `SO(3)` dark sector (`arXiv:2612.41419`), unlocks `2pi` vs. `4pi` holonomy, satisfies Wang–Busemeyer `QQ == 0`, and enables Depth-2 semidirect `S_5` tracking (Jia `arXiv:2610.00329`). |
| **5. Working-Memory Distractor Immunity** | Linear `0.92 * anc + 0.08 * u_vec` nudge (skips `h3` PFC & `sd` Parietal!) | **Causal-asymmetric L5 BAC bilinear coupling** + **phase-locked London/Meissner screening** (`lambda_*^{-2} >= 1/64`) | Expels high-salience "Noisy-TV" distractors when phase-locked (`d_L > 0`) while admitting faint cues with `0` false alarms when unlocked (`d -> 0+`, Davis et al. *Nature* 2020). |
| **6. Multi-Attribute Speech & Dialect Convergence** | `by_role` forbids two same-role words (`"red locked door"` impossible); `12/39` word convergence at Step 14k | **Sequential Explaining-Away Resonator Utterance Collapse** + Bragg cross-current subtraction + `WaveLanguagePolicy` | Emits arbitrary multi-modifier phrases, halts naturally into silence at `Phi_res < lambda_cost`, and aligns shared grounded vocabularies without template trees. |
| **7. Online 1-Shot Learning & Event Efficiency** | `j_sparse` & `w_out` receive `0` live Wake credit; `+0.15` free `nmda_survival` blocks apoptosis; `SHA-256` keys | **L5 Plateau Single-Shot Neocortical BTSP** + **`FLINT` event reflections** + **continuous toroidal `RNS-FHRR` keys** + selective NMDA pruning | Single-shot rule plasticity at collapse instants (Yaeger et al., *Nature* Dec 23, 2026), smooth topological generalization across nearby states, and `43%` lower event-gated mixer cost (`arXiv:2612.38664`). |
| **8. Calibrated Epistemic Abstention** | Forced softmax/multinomial choice or passive Lyapunov freeze | **Finite-horizon 3-channel GKSL (`Q_acc^(T), Q_rej^(T), P_abstain^(T)`)** wired directly to `EFE` `"?"`/`"where"` queries | Globally smooth, zero `0/0` singularities, aligns Flatt & Bae (`arXiv:2511.04100`) maximum-confidence discrimination with Active Inference curiosity. |

---

## 2. Complete Forensic Audit of `Holofield v3.2.0`: Assimilate vs. Redesign Matrix (All 14 Findings)

### 2.1 Assets to Assimilate & Keep Intact (Zero Rewrite)

These components already meet `v4.0` mathematical, formal, or systems-frugality invariants and are **retained verbatim** (with clean wiring into the new propagation loop):
- **Formal Lean 4.14.0 Core (`lean/HolofieldInvariants/`, `12` Modules / `67` Theorems):** [`SU2CayleyNorm.lean`](lean/HolofieldInvariants/SU2CayleyNorm.lean), [`GudermannianBridge.lean`](lean/HolofieldInvariants/GudermannianBridge.lean), [`RNSClockPeriod.lean`](lean/HolofieldInvariants/RNSClockPeriod.lean), [`JointNullspace.lean`](lean/HolofieldInvariants/JointNullspace.lean), [`CnoidalQuadrature.lean`](lean/HolofieldInvariants/CnoidalQuadrature.lean), [`DarkSectorAndHolonomy.lean`](lean/HolofieldInvariants/DarkSectorAndHolonomy.lean), [`CompetingHazardAndQQ.lean`](lean/HolofieldInvariants/CompetingHazardAndQQ.lean), [`BilateralSheafAndBAC.lean`](lean/HolofieldInvariants/BilateralSheafAndBAC.lean), [`FLINTAndIkedaStencils.lean`](lean/HolofieldInvariants/FLINTAndIkedaStencils.lean), [`SpacetimeAndCausalDiamond.lean`](lean/HolofieldInvariants/SpacetimeAndCausalDiamond.lean), [`ModularLanglandsAndContextuality.lean`](lean/HolofieldInvariants/ModularLanglandsAndContextuality.lean), and [`GenesisPrimeTensionAndCayleyPassivity.lean`](lean/HolofieldInvariants/GenesisPrimeTensionAndCayleyPassivity.lean) — all SHA-256 verified against [`SPEC_LOCK.json`](lean/HolofieldInvariants/SPEC_LOCK.json) via `holofield.verify.verify_spec_lock` and [`tests/test_holofield_lean_v4_invariants.py`](tests/test_holofield_lean_v4_invariants.py) (`0` `sorry`, `0` Mathlib).
- **Zero-Forgetting Associative Memory:** [`holofield/holon.py`](holofield/holon.py) (`AlphaEdit` joint-intersection nullspace, `AutoMitosis`, `0.85`-guarded oblique `forget_episode()`, `SourceTag` quarantine, `revise_belief()`), [`holofield/moram.py`](holofield/moram.py) (`ProductKeyMoRAM`, `64 KiB` `CuckooTombstoneFilter`, `MmapPBKCCartridge` `<= 4.06 MiB`).
- **Neuromodulation & Epistemic Safety:** [`holofield/neuromodulation.py`](holofield/neuromodulation.py) (`YagishitaEligibilityTrace`, `HomeostaticDrives`, `OpALStarGate`, `closed_form_efe`, `NeuromodulatorQuadrant` `32 B`, `BeliefSuccessorFeatures` `4 KiB`, `OptionEligibilityRing`), [`holofield/verify.py`](holofield/verify.py) (`SheafEpistemicArbitrator`, `ParietalReachabilityVerifier`, `MDLBitBudgetGate`, `StrictPixelProxy`, `CleverHansAuditor`), [`holofield/evidence_ledger.py`](holofield/evidence_ledger.py).
- **Retina, Oculomotor, Quantization & Sanctuary IPC:** [`holofield/vision3d.py`](holofield/vision3d.py) (`BiologicalRetinaFrontEnd`, `ActiveOculomotorController`), [`holofield/quantization.py`](holofield/quantization.py) (symmetric `W8A8 INT8` parity—preserved automatically since `||Psi_i||_2 <= 1.0`), [`holofield/sanctuary_transport.py`](holofield/sanctuary_transport.py) (`SHM`/`TCP` lossless RGB + `CircadianWeatherSim`).

### 2.2 All 14 Required Redesigns & Rewirings (`file:line` Verified)

| # | Module & Exact Lines | Exact `v3.2.0` Defect Exposed by Audit | `v4.0` Redesign / Assimilation Fix | Sprint |
| :---: | :--- | :--- | :--- | :---: |
| **1** | [`holofield/spinor_math.py#L352-L421`](holofield/spinor_math.py#L352-L421) & [`holofield/cuda/su2_cayley_kernel.cu#L194-L243`](holofield/cuda/su2_cayley_kernel.cu#L194-L243) | **Host–CUDA `B2` fiber-order bug:** Python runs `B2` *before* `fiber_rotor`; CUDA applies `include_fiber` *before* `B2`, causing velocity-kick divergence when both flags are enabled. | Unify exact **two-stage `DIWD` operator splitting**: Stage I Cayley `SU(2)` precession + `B2` evaluated *strictly before* right relative-detuning fiber rotor (`delta_omega_i = omega_i - omega_0_bar`). | `Q0` |
| **2** | [`holofield/spinor_math.py#L341-L421`](holofield/spinor_math.py#L341-L421) & [`holofield/holosphere.py#L406-L556`](holofield/holosphere.py#L406-L556) | **Deterministic overdamped point trajectories (`Phi == 1`, `Psi_wave == 0`):** Zero `O`-step fluctuation (`test_p3d_02` asserts `0.0` variance), heavy damping (`mu=6.0, alpha=2.2`), and unit-norm clamping kill amplitude/density possibility fields. | Store **sub-unit `float4` spinor envelope `Psi_i`** (`Phi_i = ||Psi_i||^2 in [0.04, 1.0]`, polynomial quadrature `W_i = Phi_i*(1-Phi_i)`). Add zero-SFU cnoidal–WK–Anselmi radial Stage II step and optional `O`-step vMF fluctuation mode for stochastic REM/exploration. | `Q0` |
| **3** | [`holofield/holosphere.py#L298-L300`](holofield/holosphere.py#L298-L300), [`#L739`](holofield/holosphere.py#L739) & [`benchmarks/bench_phase3d_spinorflow_physics.py#L73-L74`](benchmarks/bench_phase3d_spinorflow_physics.py#L73-L74) | **Non-demodulated carrier kills `U(1)` fiber:** Raw `omega_z` precession stops `||next_s - state||^2 -> 0`, forcing `jfb_step()` and benchmarks to pass `include_fiber=False`. | Demodulate fast carrier (`Psi = psi * exp(+i * omega_0_bar * t)`). Evolve relative detuning `delta_omega_i` so equilibria converge *with* `include_fiber=True` active. | `Q0` |
| **4** | [`holofield/holosphere.py#L114-L141`](holofield/holosphere.py#L114-L141) & [`#L557-L632`](holofield/holosphere.py#L557-L632) | **Passive `GenericLyapunovHalter` & single-tick execution:** `connectome.py` calls `g.step()` (`1` tick) instead of multi-sweep convergence; passive halting stalls in metastable local minima. | Add `16 B` **Golden-Ratio `2QCFA` Resonator Spinor** (`R(pi*phi)` rational Cayley), **`Loop-PNN` Kuramoto–Lohe order parameter `r(t)`** halting, and **regularized 3-channel competing-hazard collapse (`Q_acc^(T), Q_rej^(T), P_abstain^(T)`)**. | `Q1` |
| **5** | [`holofield/hemispheres.py#L56-L68`](holofield/hemispheres.py#L56-L68), [`#L113-L118`](holofield/hemispheres.py#L113-L118), [`#L150-L219`](holofield/hemispheres.py#L150-L219) | **`SU(2) -> SO(3)` dark-sector erasure & false hemisphere split:** `hopf_project_s2` kills `U(1)` phase & `Z_2` spinor sign; reverse `_s2_to_su2_hopf` has chart jumps; unilateral `granular_pfc_planner` vs. `social_other_tracker` violates bilateral anatomy. | Redesign into **True Bilateral Twin-Chassis `SL(2,C)` polar ganglia** (`H_R`: `d_R -> 0+`, `2–8 Hz`; `H_L`: `d_L = 5/64`, `25–50 Hz`) + **rich-club `SU(2)` sheaf callosal transport `U_ba^call`** + **fast `PV+` `GABA_A` coincidence/antiphase gate** + **slow L1 `GABA_B` fork-shunt** + **SC & Thalamic commissural bypasses**. | `Q2` |
| **6** | [`holofield/connectome.py#L536-L563`](holofield/connectome.py#L536-L563) & [`holofield/frame_readout.py#L142-L174`](holofield/frame_readout.py#L142-L174) | **`511`-of-`512` `WaveBus` spectral collapse & dead `FramePacket`:** Averages all `N_c` spinors into one `q_unit`, expands across all `512` blocks, and tiles real `w0` for `holon_pkt`; `EquivariantFrameReadout` is never called live. | Wire `EquivariantFrameReadout.forward()` (`FramePacket`) to map indexed canonical spinors onto distinct `SU(2)` spectral blocks with **zero extra VRAM**, preserving spatial phase gratings & sink-weighted chirality. | `Q2` |
| **7** | [`holofield/connectome.py#L572-L589`](holofield/connectome.py#L572-L589) & [`holofield/wave_bus.py#L312-L525`](holofield/wave_bus.py#L312-L525) | **Non-bilinear `0.08` anchor nudge & missing `h3`/`sd` read-back:** `RETRIEVE` ignores `h3` PFC & `sd` Parietal; no spatial stencil (`Phase 2` brief unimplemented), no Meissner screening, no spiral vortex shift, no Depth-2 semidirect gate. | Upgrade `RETRIEVE` to **causal-asymmetric L5 BAC bilinear coupling** (`0` burst at `Psi_basal == 0`), **London/Meissner phase-locked screening**, **`MD` context bottleneck + `L6b` orexin gate**, **corticothalamic delay dispersion**, **Abrikosov spiral core shift** (`ENCODE <-> RETRIEVE`), and **Depth-2 semidirect Lie conjugation** (`theta_max < pi`) reaching `h3` via `canonicalize_h3_two_sided`. | `Q3` |
| **8** | [`holofield/wave_bus.py#L514-L518`](holofield/wave_bus.py#L514-L518) | **Raw 4D phase-cancellation false boundaries:** `ExecutiveEventBoundaryDetector.state_similarity()` takes raw `R^4` dot product, firing false boundaries under `U(1)` precession or `2pi` holonomy flips. | Compute similarity on **demodulated gauge-invariant `FramePacket` holonomy & occupancy profile `Phi`** (immune to carrier beating and `-q` global sign flip). | `Q3` |
| **9** | [`holofield/sleep_controller.py#L40-L157`](holofield/sleep_controller.py#L40-L157) & [`#L442-L580`](holofield/sleep_controller.py#L442-L580) | **Unwired `run_active_counterfactual_rem()`, flat ephaptic impedance, dense REM:** Glial state doesn't modulate extracellular resistivity `1/alpha_ECS(NE)`; `run_active_counterfactual_rem()` is never called in live sleep. | Charge **`XS(d_L) = -0.5*ln(1 - 4*d_L^2)`** into adenosine `A(t)`; set **`g_eph(NE)` (`Wake > NREM > REM`)**; add **`>4x` SO post-peak NREM phase gate** (`Salfi Dec 18 2026`); run **sparse top-`k` phasic-REM HFO counterfactuals** (`Shin & Jadhav eLife 2026`). | `Q3` |
| **10** | [`holofield/vision.py#L912-L915`](holofield/vision.py#L912-L915), [`holofield/vision3d.py#L258`](holofield/vision3d.py#L258), [`#L465-L468`](holofield/vision3d.py#L465-L468) & [`holofield/object_files.py`](holofield/object_files.py) | **Expectation midpoint collapse & `k_ticks=1`:** `bx = (loc_probs * grid_x).sum()` averages bimodal targets onto empty walls; `ObjectFileBank` keeps `1` slot/class; `k_ticks=1` prevents lateral wave propagation. | Switch to **multi-peak Born/hazard spatial collapse**, multi-instance object slots, **odd 3-tap Panum stencil (`Ikeda 2026`)**, and **`k_ticks >= 2` quadrature `S^2 x S^1` wave propagation**. Add hippocampal `8 Hz` **Schrödinger-Bridge** backward reachability + collicular gaze leakage. | `Q4` |
| **11** | [`holofield/developmental_agent.py#L238-L253`](holofield/developmental_agent.py#L238-L253), [`holofield/llm_bridge.py#L139-L157`](holofield/llm_bridge.py#L139-L157), [`holofield/schema_compiler.py#L43-L57`](holofield/schema_compiler.py#L43-L57) & [`holofield/holon.py#L64-L87`](holofield/holon.py#L64-L87) | **`SHA-256` destroys continuous wave similarity & dead `Rank2CayleyContextSpinor`:** Hashing continuous tiles/drives maps adjacent states to orthogonal vectors (`cos ≈ 0`); `Rank2CayleyContextSpinor` is never called in `Holon.read/write`. | Replace `SHA-256` keys with **continuous toroidal `RNS-FHRR` / spinor wave keys** enabling soft multi-bucket interference in `Holon` and `ProductKeyMoRAM`; wire `Rank2CayleyContextSpinor` + **`FLINT` event-triggered orthogonal Householder reflections** (`arXiv:2612.38664`). | `Q5` |
| **12** | [`holofield/developmental_agent.py#L807-L860`](holofield/developmental_agent.py#L807-L860) & [`holofield/recursive_language.py#L306-L717`](holofield/recursive_language.py#L306-L717) | **Single-word-per-role lock, dialect starvation & 3D string templates:** `if role not in by_role` blocks `"red locked door"`; `12/39` cross-brain alignment at Step 14k; 3D uses `ground_3d_telemetry_to_utterance()` template tree. | Replace with **Sequential Explaining-Away Resonator Utterance Collapse** (running `ResonatorListener` in reverse with Bragg residual subtraction, halting into silence when `Phi_res < lambda_cost`) + live **`WaveLanguagePolicy`**. | `Q5` |
| **13** | [`holofield/holosphere.py#L718-L755`](holofield/holosphere.py#L718-L755), [`holofield/neuromodulation.py#L318-L341`](holofield/neuromodulation.py#L318-L341), [`holofield/marmoset_world.py#L346`](holofield/marmoset_world.py#L346) & [`holofield/growth.py`](holofield/growth.py) | **Unwired online credit & disabled apoptosis:** `jfb_step()`, `SpinorMuon`, and `G3FWaveTraceBuffer` (`320 B`) have zero live Wake call sites; line `346` pads every active slot with `+0.15` free `nmda_survival` (`0` pruned in 14,313 steps!); `CriticalPeriodController` covers only `sensory_colliculus`. | Wire **L5 Plateau Single-Shot Neocortical BTSP** (Yaeger et al., *Nature* Dec 23, 2026) + `G3FWaveTraceBuffer` + `jfb_step()` on post-collapse solitons. Award `nmda_survival` **strictly to winning post-collapse coalition slots** and cascade `CriticalPeriodController` across all bilateral ganglia. | `Q5` |
| **14** | [`holofield/marmoset_world.py#L996-L1355`](holofield/marmoset_world.py#L996-L1355), [`holofield/brain3d.py#L555-L695`](holofield/brain3d.py#L555-L695) & [`holofield/portal3d.py#L868-L905`](holofield/portal3d.py#L868-L905) | **Live Split-Brain Bypass:** 3D `perceive_and_act()` *never* calls `step_brain()` (`and not self.closed_loop_3d`); 2D calls `step_brain()` *after* actions and utterances are already chosen! | **Make `step_brain()` the live engine:** Run `step_brain()` *first* on every 2D and 3D tick; decode actions and utterances strictly from post-collapse `H_L`/`H_R` soliton envelopes, `OpAL*` gating, and Bragg transition currents `j_if`. | `Q6` |

---

## 3. Exact Zero-SFU `SM_86` `float4` Equations, Bilateral Topology & Cache Budget

### 3.1 Bilateral `Holofield v4.0` Connectome Diagram

```mermaid
flowchart TB
    subgraph L0["Layer 0: Shared Involuntary Subcortical Commissural Chassis"]
        SC["sensory_colliculus (Intercollicular Commissure)<br/>Fast Threat/Looming Pop-Out (1 tick) + NE Reset"]
        TRN["trn_thalamic_gate (MD Context Bottleneck + Thalamic Commissure)<br/>Low-D Latent Context z_MD -> Spatial Stencil + L6b Orexin g_BAC"]
        BG["basal_action_gate (OpAL* D1/D2) + cerebellar_predictor + interoceptive_drive"]
    end

    subgraph BUS["Shared L2 HolographicWaveBus (8.0 KiB, M/2 = 512 SU(2) Blocks, Abrikosov Spiral Core)"]
        WB["Demodulated SU(2)^(M/2) GHRR Field A_bus<br/>Glial Volume Gain g_eph(NE) = 1/alpha_ECS | Meissner Screening floor g_2*n_s*A^2<br/>Continuous Toroidal RNS-FHRR Keys (Zero SHA-256)"]
    end

    subgraph HR["Right Hemisphere H_R: Unforked Possibility Gauge (d_R -> 0+, 2-8 Hz)"]
        HR_V["visual_v1/v4_R (Quad S^2xS^1)"]
        HR_P["granular_pfc_R (SL(2,C), ||y_R||<<1)"]
        HR_S["social_other_R (Full SU(2))"]
        HR_H["dorsal_where_R (8 Hz SB Sweeps)"]
    end

    subgraph HL["Left Hemisphere H_L: Forked Collapse Gauge (d_L = 5/64, 25-50 Hz)"]
        HL_V["visual_v1/v4_L (Quad S^2xS^1)"]
        HL_P["granular_pfc_L (SL(2,C), ||y_L||->1)"]
        HL_L["vocal/auditory_L (Resonator Prod.)"]
        HL_M["parietal_numeric_L (S^7/2QCFA)"]
    end

    subgraph CC["Rich-Club Callosal Sheaf Bridge (~5% Sparse Bottleneck)"]
        SHEAF["U_ba^call * Psi_a(t-tau) * cay(0.5*d_omega*tau*k)<br/>Fast PV+ GABA_A: G_PV = ReLU(rho_ba - theta_PV)<br/>Slow L1 GABA_B: Apical Fork-Shunt on d_R^eff, d_L^eff"]
    end

    subgraph MEM["Shared Orthogonal Associative Hubs (Zero Forgetting)"]
        HOL["3x Holon hubs (AlphaEdit + Rank2Cayley + FLINT Householder)<br/>+ ProductKeyMoRAM (16 KiB Router, 64 KiB Tombstone, <=4.06 MiB mmap)"]
    end

    SC -->|"Exogenous Override"| HR
    SC -->|"Exogenous Override"| HL
    TRN -->|"MD Stencil & g_BAC"| HR
    TRN -->|"MD Stencil & g_BAC"| HL
    HR <-->|"FramePacket (512 Modes)"| WB
    HL <-->|"FramePacket (512 Modes)"| WB
    HR <-->|"Phase-Preserving Sheaf"| SHEAF
    SHEAF <-->|"No hopf_project_s2!"| HL
    WB <-->|"Bilinear L5 BAC"| HOL
    HOL -->|"Single-Shot L5 BTSP"| HL
    BG <-->|"D1/D2 & e_CF"| HL
    BG <-->|"Alarm & Drives"| HR
```

### 3.2 Zero-SFU `SM_86` `float4` Device Equations (Two-Stage `DIWD` Kernel)

Every cortical slot holds **one `float4`** $\Psi_i = (\psi_w, \psi_x, \psi_y, \psi_z)$ with squared norm $\Phi_i = \|\Psi_i\|_2^2 \in [\Phi_{\min}, 1.0]$ ($\Phi_{\min} = 0.04$). **Zero `sqrtf`, `rsqrtf`, `sinf`, `cosf`, or `expf` execute inside the inner loop!**

```cpp
// Stage I: Unitary SU(2) Phase-Coherent Interference (exact ||Psi_i||^2 = Phi_i preserved!)
//   1. Odd-width graph stencil + Winfree anchor + RoFB envelope weighting (free via Psi_j!):
//      h_tot = lambda_anc * anc_i + sum_{k in odd_stencil} j_ik * Psi_{src_k}
//              + g_winfree * q_conj_anchor + g_bac * basal_gate(Psi_i, A_bus_i)
//   2. Clamp Cayley half-angle ||w||^2 <= tan^2(pi/4) = 1.0 (enforces cos(theta/2) >= 0, |theta| <= pi/2 < pi — full pi/2 margin inside Jia's theta_max < pi cone!)
//   3. Zero-SFU left Cayley rotor:
//      r = ((1 - w2)*inv_d, 2*wx*inv_d, 2*wy*inv_d, 2*wz*inv_d), inv_d = 1 / (1 + w2)
//      Psi = qmul(r, Psi);
//   4. B2 velocity kick evaluated BEFORE right relative-detuning fiber rotor (fixes v3.2.0 bug!):
//      trq_next = qmul_conj_rhs(h_tot, Psi);
//      v_next   = v2 + 0.5f * dt * mu * trq_next;
//      if (include_fiber) Psi = qmul_right_z_cayley(Psi, rf_w, rf_z);  // delta_omega_i detuning

// Stage II: Zero-SFU Cnoidal-WK-Anselmi Radial Quadrature & Meissner Collapse (fixed q_i!)
//   float phi     = fmaf(Psi.x, Psi.x, fmaf(Psi.y, Psi.y, fmaf(Psi.z, Psi.z, Psi.w * Psi.w)));
//   float w_quad  = phi * (1.0f - phi);                          // Exact Psi_wave^2 (0 sqrt!)
//   float d_eff   = d_base * (1.0f + wk_kappa * e_def) / (1.0f + gaba_b_shunt);
//   float d_phi   = dt * d_eff * w_quad * (2.0f * phi - 1.0f + eta_bus);
//   float phi_new = fminf(1.0f, fmaxf(0.04f, phi + d_phi));
//   // Single-division radial Halley/Pade scale of sqrt(phi_new / phi) (0 SFU, 1 div!):
//   // Exact cubic residual: phi*(phi+3*phi_new)^2 - phi_new*(3*phi+phi_new)^2 = (phi - phi_new)^3
//   // Guarantees global interval trapping in [0.04, 1.0] forever (machine-checked in CnoidalQuadrature.lean).
//   // For 1-tick exogenous SC reflex pop-out (0.04 -> 1.0), snap directly or run 3 scalar sub-steps.
//   float scale   = (phi + 3.0f * phi_new) / (3.0f * phi + phi_new);
//   Psi = make_float4(Psi.x * scale, Psi.y * scale, Psi.z * scale, Psi.w * scale);
```

- **W8A8 INT8 Compatibility Proof:** Because `0.04 <= phi_new <= 1.0`, every component satisfies $|\psi_c| \le 1.0$. Even at worst-case single-axis alignment, the activation outlier ratio stays strictly $\le \sqrt{4} = 2.0\times$ (matching [`quantization.py`](holofield/quantization.py) with zero SmoothQuant/AWQ required!).
- **Single-Division Radial `sqrt` Precision & Trapping:** For single-tick step `|phi_new/phi - 1| < 0.08`, $\frac{\Phi + 3\Phi_{\mathrm{new}}}{3\Phi + \Phi_{\mathrm{new}}}$ saves a division, eliminates the `fmaxf` underflow freeze at `0.04`, matches $\sqrt{\Phi_{\mathrm{new}}/\Phi}$ to **$O((r-1)^3) < 2\times 10^{-5}$** with zero `sqrtf` calls, and obeys the exact Lean-verified cubic residual $\Phi(\Phi+3\Phi_{\mathrm{new}})^2 - \Phi_{\mathrm{new}}(3\Phi+\Phi_{\mathrm{new}})^2 \equiv (\Phi-\Phi_{\mathrm{new}})^3$ trapping `Phi_actual` strictly between `Phi` and `Phi_new` (for a large 1-tick exogenous `SC` reflex pop-out `0.04 -> 1.0`, snap directly or execute `3` scalar sub-steps reaching `0.99998`).
- **Sub-Unit Lüders Sequential Projection Rule (`Gate Q-02`):** Sequential non-commuting cue updates act linearly on the **un-renormalized sub-unit Pauli–Madelung envelope** (`Psi -> P_A Psi`, where `Phi' = ||P_A Psi||^2` carries survival probability automatically). Renormalizing `Psi / ||Psi||` between cues breaks Wang–Busemeyer `QQ == 0`; exact invariance on arbitrary sub-unit $\mathbb{C}^2$ spinors is machine-checked in `CompetingHazardAndQQ.lean`.
- **Regularized 3-Channel Competing-Hazard Collapse (Host/Device End-of-Sweep):**
  Given post-sweep modular polarization $d_n = \frac{1}{2}(2\Phi_{\mathrm{win}} - 1) \in [-\frac{1}{2}, +\frac{1}{2}]$ and finite horizon $T = K\Delta t$ with `5-HT`-modulated abstention floor $\gamma_0 > 0$:
  $$a_n = \kappa_a\big(\tfrac{1}{2} + d_n\big), \quad b_n = \kappa_b\big(\tfrac{1}{2} - d_n\big), \quad \Lambda = a_n + b_n + \gamma_0,$$
  $$Q_{\mathrm{acc}}^{(T)} = \frac{a_n}{\Lambda}(1 - e^{-\Lambda T}), \quad Q_{\mathrm{rej}}^{(T)} = \frac{b_n}{\Lambda}(1 - e^{-\Lambda T}), \quad P_{\mathrm{abstain}}^{(T)} = 1 - Q_{\mathrm{acc}}^{(T)} - Q_{\mathrm{rej}}^{(T)}.$$
  *(Inside pure zero-SFU kernels, $e^{-x}$ is replaced by 8-fold range-halved reciprocal cubic survival $S(x) = \big(\frac{6}{6 + u(6 + u(3 + u))}\big)^8$ with $u = x / 8$ — `1` division + `3` squarings, `0` SFUs, `0` clamp discontinuity, guaranteed $0 < S(x) \le 1$ on all $[0, \infty)$, and measured max error **`2.63e-4`** (`< 3e-4`) across `[0, 25]` against $1 - e^{-x}$!)*
- **Spacetime Algebra $\mathcal{Cl}^+_{1,3}$ 8-D Saturation & Causal-Diamond Proper Time (`0` Extra VRAM):** Together, `(y_i, Psi_i, d_i)` (`32 B` = two `float4` registers) realizes the exact 8-real-coordinate Hestenes–Doran–Lasenby multivector $\psi = \sqrt{\rho}\,e^{I\beta/2}\,R \in \mathcal{Cl}^+_{1,3}(\mathbb{R})$ ($I^2 = -1$ from real `3+1D` geometry, Doran & Lasenby 2003), pairing Hawking–Malament causal lightcone order (`L5 BAC` + directed simplices) with Myrheim–Sorkin calibrated volume $\Phi_i$ without external coordinates or clocks.

### 3.3 Exact Active GPU L2 Cache Budget (`<= 4.25 MiB` Hard Ceiling)

| Component | `v3.2.0` Active Bytes | `v4.0` Active Bytes | Delta | Cache Home |
| :--- | ---: | ---: | ---: | :--- |
| Unilateral/Bilateral `Holosphere` cores (`float4` `Psi` + `v` + `j_sparse`) | `~224 KiB` (12 ganglia) | `~416 KiB` (L0 shared + 8 bilateral L/R twins) | `+192 KiB` | SM Registers / L1 SMEM |
| `HolographicWaveBus` (`M/2 = 512` `SU(2)` fast + slow + Abrikosov core) | `16.0 KiB` | `16.5 KiB` (`+512 B` vortex/stencil state) | `+0.5 KiB` | Shared L2 |
| Rich-Club Callosal Sheaf Bridge (`~5%` bottleneck `U_ba^call` + `tau` + `GABA_A/B`) | `0.3 KiB` | `3.5 KiB` | `+3.2 KiB` | L1 / Shared L2 |
| `2QCFA` Golden-Ratio Resonator Spinor (`16 B`) + `MD` Context Bottleneck + `L6b` | `0 B` | `0.6 KiB` | `+0.6 KiB` | SM Registers |
| `G3FWaveTraceBuffer` (`320 B`) + `NeuromodulatorQuadrant` (`32 B`) + `Astrocyte` (`152 B`) | `0.5 KiB` | `0.6 KiB` (`+d_L/d_R` + `alpha_ECS`) | `+0.1 KiB` | L1 / Shared L2 |
| `BeliefSuccessorFeatures` (`4 KiB`) + `OptionEligibilityRing` (`< 1 KiB`) | `5.0 KiB` | `5.0 KiB` | `0 B` | L1 / Shared L2 |
| `3× Holon` hubs + `ProductKeyMoRAM` (`16 KiB` router + `64 KiB` tombstone + hot slots) | `~3.40 MiB` | `~3.44 MiB` | `+40 KiB` | Shared L2 |
| **Total Active Working Set** | **`~3.65 MiB`** | **`~3.88 MiB`** | **`+236 KiB`** | **`<= 4.25 MiB` PASS** |

---

## 4. Machine-Checked Lean 4.14.0 Invariant Extensions (`lean/HolofieldInvariants/`) — `[COMPLETE & LOCKED]`

Eight new/extended self-contained, zero-Mathlib, zero-`sorry`/zero-`axiom` modules (`12` modules total, `67` theorems in [`SPEC_LOCK.json`](lean/HolofieldInvariants/SPEC_LOCK.json)) are formally verified and locked before writing `v4.0` Python/CUDA code:

1. **`CnoidalQuadrature.lean` (`8` theorems):** `stereographic_quadrature_unit`, `quadrature_circle_identity`, `quadrature_vanishes_at_endpoints`, `quadrature_max_at_midpoint`, `flatt_pythagorean_rail_64`, `pade_sqrt_cubic_residual`, `pade_sqrt_growth_trapped`, and `pade_sqrt_shrink_trapped`.
2. **`DarkSectorAndHolonomy.lean` (`6` theorems):** `hopfZ_normSq_exact`, `hopfZ_erases_z2_sign`, `hopfZ_erases_right_u1_fiber`, `cayley_xy_commutator`, `closed_loop_return_ne_erasure`, and `jia_cone_half_pi_safe`.
3. **`CompetingHazardAndQQ.lean` (`5` theorems):** `hazard_denom_positive`, `hazard_three_channel_simplex`, `rational_cubic_survival_bounded`, `luders_subunit_qq_zero`, and `luders_cue_order_asymmetry_witness`.
4. **`BilateralSheafAndBAC.lean` (`7` theorems):** `callosal_two_sided_scales_normSq`, `event_boundary_overlapSq_sign_invariant`, `covariant_square_completion`, `covariant_omitted_g2_negative_witness`, `meissner_antiphase_vs_locked`, `l5_bac_zero_hallucination`, and `gaba_b_fork_shunt_bounds`.
5. **`FLINTAndIkedaStencils.lean` (`3` theorems):** `householder4_normSq_preserved`, `householder4_involution_exact`, and `ikeda_odd_stencil_cancels_gradient_bias`.
6. **`RNSClockPeriod.lean` (`6` theorems — extended):** `rns_period_exact`, `rns_lcm_exact`, `rrns_min_six_prime_period`, `rns_crt_collision_free`, `rrns_any_6_of_8_collision_free`, and `rrns_single_error_unique_correction`.
7. **`SpacetimeAndCausalDiamond.lean` (`6` theorems):** `sta_gamma_clifford_relations`, `sta_pseudoscalar_sq_neg_one`, `sta_even8_spatial_rotor_norm`, `conformal_null_cone_blind_to_scale`, `conformal_diamond_volume_locks_scale`, and `causal_diamond_idle_zero_and_pinch_deficit`.
8. **`ModularLanglandsAndContextuality.lean` (`8` theorems):** `weil_subunit_denom_pos_and_z2_character`, `cnoidal_fork_elliptic_cross_ratio`, `elliptic_x3_minus_x_modular_rns_primes`, `atg_rect3x4_triple_six_vs_hull_seven`, `cat0_reshetnyak_quad_detects_4cycle_lie`, `anselmi_midpoint_deadzone_bifurcation`, `disjunction_sure_thing_interference_violation`, and `leggett_garg_classical_vs_cayley_spinor`.
9. **`GenesisPrimeTensionAndCayleyPassivity.lean` (`7` theorems):** `method2_zero_tension_iff_prime_witness`, `mobius_kalmar_dual_resolvents_exact`, `local_springs_buckle_at_zero_wall`, `prime_ligaments_restore_positive_stiffness`, `lps_eight_primes_four_squares_ramanujan`, `cayley_schur_passivity_defect_identity`, and `warburg_half_order_bisector_passivity`.

---

## 5. Ordered 7-Sprint Implementation Roadmap (`Sprint Q0` – `Sprint Q6`)

Every new mechanism ships behind an explicit backward-compatible flag (defaulting to `v3.2.0` until `Gate Q-08` clears), guaranteeing zero regression across all existing Phase 0–5 tests.

### `Sprint Q0` — Lean 4 Invariants, Host/CUDA `B2`-Fiber Parity Fix & `DIWD` Sub-Unit Spinor Kernel
- **Files:** `lean/HolofieldInvariants/{RNSClockPeriod,CnoidalQuadrature,DarkSectorAndHolonomy,CompetingHazardAndQQ,BilateralSheafAndBAC,FLINTAndIkedaStencils,SpacetimeAndCausalDiamond,ModularLanglandsAndContextuality,GenesisPrimeTensionAndCayleyPassivity}.lean` + [`lean/HolofieldInvariants/SPEC_LOCK.json`](lean/HolofieldInvariants/SPEC_LOCK.json) + [`holofield/verify.py`](holofield/verify.py) + [`tests/test_holofield_lean_v4_invariants.py`](tests/test_holofield_lean_v4_invariants.py) (`[COMPLETE]`); [`holofield/spinor_math.py`](holofield/spinor_math.py); [`holofield/cuda/su2_cayley_kernel.cu`](holofield/cuda/su2_cayley_kernel.cu); [`holofield/cuda_kernels.py`](holofield/cuda_kernels.py).
- **Tasks:**
  1. **`[COMPLETE & LOCKED]`** All `12` Lean `4.14.0` modules (`67` theorems total) built cleanly and SHA-256 locked in `SPEC_LOCK.json`, with GPU stress, `2QCFA`, `RRNS`, `CAT(0)`, prime-ligament anti-buckling, Möbius/Warburg, wake-rim reflection, and real `16×16` $\mathcal{Cl}_{1,3}$ checks in `tests/test_holofield_lean_v4_invariants.py` (`6/6` PASS).
  2. Fix `su2_update_single` in `su2_cayley_kernel.cu` so `B2` torque kick executes *before* `include_fiber` right-precession (matching `spinor_math.py:415-420`). Add parity unit test with `use_baoab=True, include_fiber=True` (`max_err <= 1e-5`).
  3. Implement `diwd_quadrature_step_su2(...)` in Python + fused `su2_diwd_quadrature_kernel` in CUDA (`float4` sub-unit `Psi`, `Phi_min=0.04`, single-division `(phi + 3*phi_new)/(3*phi + phi_new)` radial scale with direct snap or 3 scalar sub-steps on 1-tick exogenous SC reflex pop-out, Jia step-angle clamp `w2 <= 1.0`, odd-width `{0, ±1, ±3, ±5}` LPS 4-square prime-ligament chord stencil for `75×` zero-wall anti-buckling stiffness, demodulated `delta_omega_i`).
  4. Verify zero `sqrtf`/`sinf`/`cosf`/`expf` inside inner CUDA loop via `cuobjdump -sass` / `-res-usage` (`0 B` register spills).

### `Sprint Q1` — `2QCFA` Golden-Ratio Resonator Spinor, `WeilMeasure`, `Loop-PNN` Halting & 3-Channel Competing-Hazard Collapse
- **Files:** [`holofield/holosphere.py`](holofield/holosphere.py).
- **Tasks:**
  1. Add `Resonator2QCFA` (`16 B` `float4` spinor + rational Cayley rotor `t_phi = tan(pi*phi/2)` + zero-SFU `WeilMeasure` readout `W_Weil(Psi) = Phi / ((1 - psi_w)^2 + psi_x^2 + psi_y^2 + psi_z^2)` + `kappa_a, kappa_b, gamma_0(5-HT)` parameters + non-resetting Fabry–Pérot resonator toggle).
  2. Implement `CompetingHazardHalter` combining `Loop-PNN` order parameter `r(t)`, `E_WK(t) = mean(Phi_i*(1-Phi_i))`, Anselmi dead-zone collapse trigger, Warburg `s^{-1/2}` (`-45°`) constant-phase dendritic pre-whitening / Cayley–Schur passivity monitor (`||S*Psi|| <= 1`), and regularized 3-channel outputs `(q_acc, q_rej, p_abstain)`.
  3. Wire `use_demodulated_fiber=True` into `Holosphere.jfb_step()` and `run_loops()` so fixed points converge cleanly with `include_fiber=True`.

### `Sprint Q2` — True Bilateral Twin-Chassis `SL(2,C)` Connectome, Odd-Degree Cayley Expander Bridge & `CAT(0)` 4-Cycle Sheaf
- **Files:** [`holofield/hemispheres.py`](holofield/hemispheres.py); [`holofield/connectome.py`](holofield/connectome.py); [`holofield/frame_readout.py`](holofield/frame_readout.py); [`holofield/verify.py`](holofield/verify.py).
- **Tasks:**
  1. Refactor `DualHemisphereController` into `BilateralCallosalBridge` managing:
     - `U_ba^call` sparse odd-degree (`d = 3` or `5`) circulant Cayley-expander homotopic + heterotopic `SU(2)` sheaf rotors weighted by inverse myelin delay `1 / tau_ab` (`cayley_fiber_rotor`).
     - Fast `PV+` `GABA_A` coincidence/antiphase gate `G_PV(ba) = ReLU(rho_ba - theta_PV)` using full 4D spinor overlap (`0` `hopf_project_s2` erasure!).
     - Slow L1 `GABA_B` apical fork-shunt updating `d_R_eff` and `d_L_eff` silently without distorting `q`.
  2. Add `CAT(0)` Reshetnyak 4-point quadrilateral defect (`d_AC^2 + d_BD^2 - (d_AB^2 + d_BC^2 + d_CD^2 + d_DA^2) > 0`) & 4-cycle `SU(2)` plaquette holonomy check inside `holofield/verify.py::SheafEpistemicArbitrator` (`6` mults, `0` SFUs — catches deceptive 4-party contradictions invisible to pairwise/3-party checks).
  3. Instantiate bilateral L/R twin ganglia for association/sensory core inside `MarmosetBrain(..., bilateral_v4=True)`: `H_R` (`d_R=0.0, omega_scale=0.25, gamma_scale=0.45`) and `H_L` (`d_L=5/64, omega_scale=1.0, gamma_scale=1.0`), sharing Layer-0 `sensory_colliculus` (intercollicular override) and `trn_thalamic_gate` (thalamic commissure).
  4. Wire `EquivariantFrameReadout.forward()` (`FramePacket`) into `connectome.py` replacing `st_mean` and `q_unit.expand_as(role)`—distributing all `N_c` indexed canonical spinors across the `512` `SU(2)` `WaveBus` spectral slots.

### `Sprint Q3` — Bilinear L5 BAC `WaveBus`, Möbius Overtone Stripping, Meissner Screening, Abrikosov Vortices & Sleep-State Glial Impedance
- **Files:** [`holofield/wave_bus.py`](holofield/wave_bus.py); [`holofield/connectome.py`](holofield/connectome.py); [`holofield/sleep_controller.py`](holofield/sleep_controller.py).
- **Tasks:**
  1. Upgrade `WaveBus` `RETRIEVE` to **causal-asymmetric L5 BAC bilinear coupling** (Eq. 6.2 of companion paper) gated by **`L6b` orexin tonic scalar** + **PING gamma filter** + **MD Thalamus low-D latent context bottleneck** (`z_MD`, `16-D`). Include `h3` PFC (via `canonicalize_h3_two_sided`) and `sd` Parietal read-back!
  2. Add **London/Meissner phase-locked screening factor** `1 / (1 + g_2 * R_sync^2 * Phi_bar * ||A_bus||^2)`, finite zero-truncation lower-triangular **Möbius overtone stripping `(I + T_div)^{-1}`** across harmonic `WaveBus` bands, and **Depth-2 semidirect conjugation** (`A_bus` rotating local `Holosphere` Lie generators with `theta_max < pi`).
  3. Add **Abrikosov spiral vortex core coordinate `r_0`** shifting between `ENCODE` and `RETRIEVE`, plus corticothalamic delay dispersion term `tau_TC` and modality-inherited carrier clock (`theta` for vocal/auditory, `alpha` for stereo vision).
  4. Fix `ExecutiveEventBoundaryDetector.state_similarity()` to compare demodulated `FramePacket` holonomy & `Phi` profiles.
  5. In `sleep_controller.py`: charge `XS(d_L)` into adenosine `A(t)`, scale `g_eph(NE)` (`Wake > NREM > REM`), add `>4x` NREM SO post-peak phase gate, and activate `run_active_counterfactual_rem()` under sparse top-`k` phasic-REM HFO inhibition.

### `Sprint Q4` — Multi-Peak Quadrature Vision, Multi-Instance `ObjectFileBank`, Reflection-Free Wake Rim & `8 Hz` Schrödinger-Bridge Sweeps
- **Files:** [`holofield/vision.py`](holofield/vision.py); [`holofield/vision3d.py`](holofield/vision3d.py); [`holofield/object_files.py`](holofield/object_files.py).
- **Tasks:**
  1. Replace `bx = (loc_probs * grid_x).sum()` with **multi-peak non-maximum suppression + Born/competing-hazard peak collapse** (exposing top-`M` peaks & bimodal entropy to `EFE`!).
  2. Upgrade `BinocularS2VisualCortex3D` default `k_ticks=1 -> 2` (behind flag), enforce odd `3`-tap Panum stencil (`Ikeda 2026`), and wire optional `online_ipc_jfb_step()` on post-collapse high-surprise frames.
  3. Expand `ObjectFileBank` from `1` slot/class to multi-instance associative tracking keyed by continuous spatial/color-opponent signatures.
  4. Add **`SchrodingerBridgeSweeper`** executing `8 Hz` L/R alternating theta sweeps twisted by backward goal-reachability potential `phi_goal`, narrowing sweep cone inversely with voluntary certainty, with weak (`eps=0.08`) sub-threshold leakage into `sensory_colliculus` gaze/turn spinors. Apply a **smooth polynomial Slepian/Tukey + passive Cayley-Schur boundary wake rim (`||S_rim|| < 1`, `> 20×` reflection suppression)** on finite `64×64` `S²` and diamond grids so FOV boundaries never fake interior obstacle curvature. Output **calibrated causal-diamond volume** `V_diamond = mean_x(Phi_fwd * Phi_bwd)`, **intrinsic cognitive proper-time step** `delta_tau_cog = sqrt(2 * V_diamond)`, and **coordinate-free Gibbons–Solodukhin obstacle curvature deficit** `kappa_diamond = 1 - V_diamond / (V_flat + eps)` under `StrictPixelProxy` (`0` oracle `(x, y, z)` reads).

### `Sprint Q5` — Continuous Wave Keys, `6-of-8` `RRNS` Recovery, Sequential Resonator Speech, L5 BTSP, `FLINT` & Selective Apoptosis
- **Files:** [`holofield/holon.py`](holofield/holon.py); [`holofield/moram.py`](holofield/moram.py); [`holofield/grounded_language.py`](holofield/grounded_language.py); [`holofield/recursive_language.py`](holofield/recursive_language.py); [`holofield/developmental_agent.py`](holofield/developmental_agent.py); [`holofield/llm_bridge.py`](holofield/llm_bridge.py); [`holofield/schema_compiler.py`](holofield/schema_compiler.py); [`holofield/neuromodulation.py`](holofield/neuromodulation.py); [`holofield/growth.py`](holofield/growth.py).
- **Tasks:**
  1. Replace `hashlib.sha256` keys in `_tile_holon_key`, `_word_holon_key`, `encode_situation_key`, and `encode_relational_situation_key` with **continuous toroidal `RNS-FHRR` / spinor wave keys** (`cos(nearby) > 0.85`, preserving exact zero-interference orthogonality for distant anchors via `Holon` nullspace). Advance the `RNS-FHRR` episodic phase-clock integer accumulator (`T_cog`, CRT collision-free across `111,546,435` causal events; **`6-of-8` erasure recovery & `7-of-8` single-prime corruption correction** across `T_cog < 255,255`, `d_min = 3` via `RNSClockPeriod.lean`) by `delta_tau_cog` rather than raw wall-clock ticks.
  2. Wire `Rank2CayleyContextSpinor` inside `Holon.read()` / `write_episode()` + **`FLINT` event-triggered orthogonal Householder reflections** at `ExecutiveEventBoundaryDetector` boundaries.
  3. Implement **`SequentialResonatorSpeaker`** in `recursive_language.py`: holds communicative intent as a superposed `SU(2)^(M/2)` wave, emits words iteratively via explaining-away unbinding + Bragg residual subtraction (lifting the same-role `by_role` ban so `"red locked door"` emits cleanly!), halts into silence when residual wave density `Phi_res < lambda_cost`, and connects `WaveLanguagePolicy`.
  4. Wire **L5 Plateau Single-Shot Neocortical BTSP** (seconds-wide asymmetric eligibility window collapsed at plateau ignition, decaying in intrinsic causal-diamond proper time `delta_tau_cog` so idle blank-wall waiting `V_diamond ≈ 0` does not wash out working memory) + `G3FWaveTraceBuffer` (`320 B`) + `Holosphere.jfb_step()`.
  5. Delete the unconditional `+0.15` free `nmda_survival` padding in `marmoset_world.py:346`—awarding NMDA survival strictly to slots active in winning post-collapse solitons—and cascade `CriticalPeriodController` across all bilateral ganglia.

### `Sprint Q6` — End the Split-Brain Bypass & Run Full 8-Gate Falsification Suite
- **Files:** [`holofield/marmoset_world.py`](holofield/marmoset_world.py); [`holofield/brain3d.py`](holofield/brain3d.py); [`holofield/portal3d.py`](holofield/portal3d.py); **New:** `benchmarks/bench_phase6_quantum_possibility.py`, `tests/test_holofield_phase6_possibility.py`.
- **Tasks:**
  1. In both 2D `marmoset_world.py` and 3D `brain3d.py` / `portal3d.py`, **move `step_brain()` *ahead of* action and utterance selection** on every tick. Decode locomotion from `H_L`/`H_R` post-collapse motor coalition + `OpAL*` D1/D2 gate (keeping `MarmosetMotorPolicy3D` only as low-level spinal motor execution), and decode speech from `SequentialResonatorSpeaker` + `WaveLanguagePolicy`.
  2. Author and execute `tests/test_holofield_phase6_possibility.py` and `benchmarks/bench_phase6_quantum_possibility.py` covering all 8 preregistered gates below plus all 3 Chuklanov de-quantization controls (`[U_i, U_j]=0` abelian, `omega=1` Markov, `hopf_project_s2` `SO(3)` quotient).

**Canonical Verification Commands (Per Sprint & Final Sign-Off):**
```bash
export CUDA_HOME=/usr/local/cuda
export PATH="$HOME/.elan/bin:/usr/local/cuda/bin:$PATH"

# 1. Lean 4.14.0 offline proof, SPEC_LOCK & RTX 3090 invariant stress check (6/6)
PYTHONPATH=. python3 -m unittest tests/test_holofield_lean_v4_invariants.py -v

# 2. Existing 202-test Phase 0-5 non-regression suite (unittest; pytest is not installed)
PYTHONPATH=. python3 -m unittest discover -s tests -v

# 3. New Phase 6 possibility-field proof suite & 3-control de-quantization benchmark
PYTHONPATH=. python3 -m unittest tests/test_holofield_phase6_possibility.py -v
PYTHONPATH=. python3 benchmarks/bench_phase6_quantum_possibility.py --seeds 10 --dequant-audit
```

---

## 6. Eight Preregistered Falsification & De-Quantization Proof Gates

Every claim in `Holofield v4.0` is strictly **BLOCKED** unless its matched-byte, multi-seed (`10`-seed Holm–Bonferroni corrected) A/B gate passes:

| Gate | Benchmark / Task | Primary `v4.0` Target | Mandatory Falsification / De-Quantization Control |
| :--- | :--- | :--- | :--- |
| **`Q-01`** | **Cem Say `FIBONACCI` `O(1)`-Memory Temporal Resonance** (non-context-free unary + quasi-periodic door-unlock rhythms beyond 7-byte window) | `2QCFA` golden-ratio spinor **`>= 92%`** accuracy in `<= 32 B` state | Matched-byte `BitwiseXORInductionCache` & overdamped `BAOAB` drop to **`~50%` chance** |
| **`Q-02`** | **Chuklanov (`arXiv:2611.33942`) De-Quantization & Dark-Sector Audit** (non-commutative cue-order reversal, `2pi` twisted holonomy, `S_5` tracking) | Full `SU(2)` **`>= +15 pp`** over all controls; **`\|q_QQ\| <= 0.03`** | Abelian `[U_i, U_j] = 0` swap, pure Markov `omega = 1` swap, & `hopf_project_s2` `SO(3)` quotient all collapse |
| **`Q-03`** | **Causal-Asymmetric L5 BAC & Faint-Cue Wave Priming** (near-threshold 3D stimuli + top-down-only blank wall frames) | `d -> 0+` interference boosts faint detection **`>= +10 pp`** | `Psi_basal == 0` top-down-only false-alarm rate **`<= 1.0%`**; `ood_abstain >= 0.95` |
| **`Q-04`** | **London/Meissner Working-Memory Distractor Expulsion** (high-salience Noisy-TV perturbations injected onto `WaveBus` during active goal hold) | Phase-locked `d_L = 5/64` retains **`>= 90%`** goal accuracy | Linear `0.08` anchor blending (`v3.2.0`) drops **`< 60%`** |
| **`Q-05`** | **Rogers–Vallortigara Bilateral Simultaneous Dual-Task** (foraging food amid distractors *while* escaping peripheral/overhead threats in 3D) | Bilateral `H_R`/`H_L` (`GABA_A`/`GABA_B` + SC) **`>= +20 pp`** dual-task score | Non-lateralized symmetric control (`d_R == d_L`, no `GABA_B` shunt) suffers severe interference |
| **`Q-06`** | **Bimodal 4-Room, Slatted-Fence Superposition & Causal-Diamond Curvature/Time** (twin symmetric food, heavy occlusion, `200` blank-wall idle ticks) | **`0%`** midpoint solid-wall collapse; triggers `EFE` query when `P_abstain^(T) > 0.45`; `K_LG > 1.0`; **`kappa_diamond(blocked) > kappa_diamond(open) + 0.25`** (`0` oracle reads); `delta_tau_cog` retains working memory across `200` idle ticks | Softmax expectation `<x>` (`v3.2.0`) hits wall; fixed wall-clock decay washes out BTSP trace |
| **`Q-07`** | **Sequential Resonator Multi-Attribute Speech & Dialect Convergence** (same-role `"red locked door"` + 2-brain `39`-word alignment) | Valid multi-modifier emissions **`>= 95%`**; cross-brain alignment **`>= 28/39`** (vs. `12/39`); base drift **`== 0.0`** | `v3.2.0` single-word-per-role `by_role` truncation (`0%` `"red locked door"`) |
| **`Q-08`** | **Hardware Frugality, `W8A8 INT8`, Lean 4 & Non-Regression** | `outlier_ratio <= 2.0`, `W8A8` drop **`<= 0.5 pp`**, active L2 **`<= 4.25 MiB`**, `0 B` CUDA spills, `0` BN/LN, `0` `sorry`, Phase 0–5 **`100%` PASS** | Verify `git status` confirms `~/Solis` & `~/Helion` untouched |

### Clean-Room Extension Addendum (`Sprints Q7–Q10` — `Holofield v4.3`, `Gates Q-09..Q-12`)

Synced 1:1 from companion repo `Vibin6up/QCPF` (`Apache-2.0`, zero code copied from `CC-BY-NC-SA-4.0`, `LicenseRef-MITNC-1.0`, or patent-pending sources):
- **`Sprint Q7` (`Gate Q-09`, Module 13 `ChiralDMAndVariationalPhi4.lean`, `7` thms):** Conservative chiral DM exchange, zero-SFU rational `-grad Phi_4^log` anti-overshoot, coupled block-triangular `ExactXAXB` warm-start pool `(2, 2)`, group-32 `NF4 -> L2-hot FP16` packer + `prng_replacement_audit()`, and orthogonal dual uniform + centered-Born value readout (`< 256 B`).
- **`Sprint Q8` (`Gate Q-10`, Modules 14–15 `HarmonicChordAndNestedCavity.lean` + `VernierPLLAndTelescopingNucleus.lean`, `14` thms):** `1:2:3:4` quaternion Chebyshev harmonic chord bank & Helmholtz partition, concentric nested-shell Cayley Rabi coupling & 4-bucket energy ledger, quiet-room `DefaultModeCavity` (`V1 == 0.0`) + world-echo verification gate (`HYPOTHESIS -> VERIFIED` via `L5 BTSP`), symmetric `[0.04, 0.96]` open toroidal throat + post-burst `AHP` recirculation, adaptive Vernier `PLL` & Debye–Waller jitter honesty, and 16-level telescoping `SU(2)` nucleus provenance anchors.
- **`Sprint Q9` (`Gate Q-11`, Module 16 `BilateralZeroDivisorAndCliffordErgodicity.lean`, `9` thms — `16` modules / `97` theorems total):**
  1. `16D` bilateral complementary `(a_L, +a_R) / (a_L, -a_R)` fold-back, ground-truth-free syndrome `Sigma_bilat = ||X_hat_L - X_hat_R||_2`, and first-class `EpistemicQuestion(why_syndrome, what_anchor, where_slot)` abstention in `EvidenceLedger` (`holofield/hemispheres.py`, `holofield/evidence_ledger.py`).
  2. Live `{+1, -1}^4` (`16`-orthant) `SU(2)` Clifford-torus occupancy tracker (`CREATIVE >= 14/16`, `LOGIC <= 6/16`, post-burst `AHP` detuning back to `>= 14/16` within `64` ticks) (`holofield/wave_bus.py`, `holofield/holosphere.py`).
  3. Active motor heading-reversal (`+v / -v`) unconfounding micro-probe separating `d_t c = (d_+ + d_-)/2` from `v * grad c = (d_+ - d_-)/2` before promoting memories to `VERIFIED` (`holofield/locomotion3d.py`, `holofield/developmental_agent.py`).
  4. Persistent non-blocking GPU wave daemon (`AsyncCallosumWaveDaemon`) on a dedicated `torch.cuda.Stream` publishing `48 B` pinned host snapshots via canonical odd/even `CallosumSeqLock` (`read_watch()`, `0` torn reads across `>= 10,000` polls, `0` host `cuda.synchronize()` stalls), integrated into `ShmRingTransport` and `observatory.py` (`--async-callosum`).
  5. **`Task Q9.6`:** Zero-SFU, zero-division FMA unit-sphere Newton polisher (`q *= fmaf(-0.5f, dot4(q, q), 1.5f)`) applied strictly to unit-norm carriers (`su2_cayley_holosphere_fused_kernel` exit, `async_callosum.py`, and `RNSPhaseClock.tick()` — never on Stage-II sub-unit `QCPF` envelopes), plus optional `hpp_tlm_90deg_step()` unitary `90°` cardinal wave scattering sheet (`holofield/wave_bus.py`).
- **`Sprint Q10` (`Gate Q-12`, Module 17 `VortexDipoleSwizzleAndDualPrimeGraph.lean`, `6` thms — `17` modules / `103` theorems total, 100% parity with `Vibin6up/QCPF` `9e3e57e`):**
  1. `GF(2)` disjoint-bit XOR shared-memory swizzle `smem_swz256(slot) = slot ^ ((slot >> 3) & 7)` routed across every read and write of `s_q[256]`, `s_q[64]`, and `s_psi[256]` in `holofield/cuda/su2_cayley_kernel.cu` (`0 B` extra SMEM, `0 B` `SM_86` spills, `8/8` `float4` banks on strides `{1, 8}` and `4/8, 2/8` on `{16, 32}` vs. `1/8` raw, `< 1e-6` CUDA vs. PyTorch parity).
  2. 2D-to-3D discrete Stokes plaquette-curl vortex-dipole steering & Prandtl aspect-ratio induced drag `C_L^2 / (pi * AR)` (`compute_vortex_dipole_and_aspect_drag` in `holofield/wave_bus.py`), plus collision-free Spivak `RNS`-widened `MoRAM` keys (`widen_bucket_with_rns_residue` in `holofield/moram.py` & `holofield/wave_bus.py`, `rns_tick` option on `ProductKeyMoRAM`).
  3. Dual Near/Far prime-graph contradiction & masked variance-drop detector (`DualPrimeGraphDetector`, `masked_modular_variance_drop`, `leave_one_digit_out_stencil_check` on `RNSPhaseClock`/`HolographicWaveBus`): compares Near-Prime `{3, 5, 7}` masked pair drops against Far-Prime `{17, 19, 23}` telescoping periodic deltas, emits `EpistemicQuestion(ambiguity_kind="PRIME_SCALE_BIAS")` into `EvidenceLedger`, blocks unverified `VERIFIED` promotion in `Holon.verify_hypothesis_with_world_echo` / `AutonomousMarmosetAgent.verify_world_echo`, and surfaces `prime_graph_gap` in `MarmosetBrain` & `Observatory` telemetry.
- **Default-On Live `v4.4` Profile:** `bilateral_v4=True`, `use_exact_xaxb_warmstart=True`, `harmonic_cognition_v41=True`, `v42_callosum_syndrome=True`, `v44_shtuka_phase_loop=True`, 3D `use_chiral_dm=True` / `use_centered_born=True` (following `bilateral_v4`), `dm_gain=0.04` / `phi4_kappa=0.15` on `SU(2)` ganglia, and Observatory `async_callosum=True` (disable via `--no-async-callosum`). Fresh tabula-rasa `v4.3` neonatal 3D checkpoints (`vision3d.pt`, `vision3d_64.pt`, `motor3d.pt`) reside in `.holofield_state/live_3d/`.
- **`Sprint Q11` (`Gate Q-13`, Module 18 `SpinorLoopedLoxoRelAndLLB.lean`, `7` thms — `18` modules / `110` theorems, synced from `QCPF` `9a269ec`):** Upgraded 2-tap cyclic `smem_swz256(slot) = slot ^ ((slot >> 3) & 7) ^ ((slot >> 6) & 7)` (`8/8` conflict-free banks across all six dyadic strides `{1, 2, 4, 8, 16, 32}`, `0 B` `SM_86` spills), monotonic `ṽ_max = 0.40` (`49/9`) Möbius saturation & even-`D` gyroscopic precession (`holofield/spinor_math.py`), Poincaré-ball `LLB` relaxation with $L^{16}$ trap & gyrogroup anchor, shifted `32`-plane `ε-Loxo-Rel` & `609`-float/head causal Ewald far-field accumulator, Chiral-Pair `(k, Jk)` `2:1` GQA (`holofield/frame_readout.py`), Huginn detached pre-loop wave burn-in (`holofield/wave_bus.py`), and `MP-2S(p = 1/2)` (`c_rms = 0.45`, `W_Q`-only Soft-Stiefel, `holofield/spinor_muon.py`).
- **`Sprint Q12` (`Gate Q-14`, Module 19 `ShtukaJetAndPhaseLoopCollapse.lean`, `6` thms — `19` modules / `116` theorems, synced from `QCPF v1.1.0` `99f1efa`):** Bipolar Genesis constant-phase lead–lag pivot pair (`GenesisBipolarLeadLagFilter`, `eta_R = 0.5`, `eta_L = 2.0`), `ShtukaCondition` jet-filtration barcode tracker & Wake/NREM leg charge balance (`JetFiltrationShtukaTracker`), zero-multiply `H_4` 4-corner Walsh–Hadamard center-hub mixer & multi-prime direct-sum subadditivity check, nonsingular `SU(2)` phase-loop holonomy collapse gate (`CompetingHazardHalter.evaluate_phase_loop_gate`), variational focus alignment (`variational_focus_vector`), 5-bucket `CavityEnergyLedger.e_collapse_work`, clone-invariant branchial overlap clustering (`branchial_cluster_efe_select`), and unitary `SU(2)` RPN LIFO depth-`0` stack closure (`SU2RPNStackValidator`).
- **`Sprint Q13` (`Holofield v4.6.0`, `Gate Q-15`, Module 20 `OctonionicAgencyAndCommunicatingCells.lean`, `8` thms — `20` modules / `124` theorems, synced from `QCPF v1.2.0` `f5dde9e`):** Born-marginal-preserving transverse `Y`-steering with `Phi = 0.5` equator slack peak & binary CMI (`transverse_born_steer`, `transverse_steering_cmi_bits`, `DualHemisphereController.steer_transverse_born`), `8D` octonionic Degen-norm multiplication / 3-body associator cut (`octonion_mul`, `octonion_cross7`, `octonion_associator`, `octonion_three_body_associator_cut`) and idempotent rank-2 qutrit coherent negation (`J3OctQutritState`), logarithmic `3 -> 7` Fano callosal frame lock & 7D Lagrange–Killing metric health check (`fano_reconstruct_7frame`, `fano_killing_trace_check`), zero-SFU Astra future-obligation epistemic debt (`compute_astra_epistemic_debt`), OKHAM `d = 2` reflected angular-momentum scale lock & `K = 32` Euler–binomial damping (`okham_d2_angular_momentum_lock`, `euler_binomial_damped_sum`), `64`-cell shared-operator communicating grid with rank-1 tracts (`SharedOperatorCommunicatingGrid`), affine `ax + b` shift-stretch plasticity commutator & `2`-float `(tr, det)` 6-regime Cayley-midpoint switch (`classify_trace_det_portrait`, `cayley_midpoint_portrait_step`, `affine_shift_stretch_commutator`), and `ASPA` axial-core stability vs. polar-boundary flux readout (`compute_aspa_stability_flux`).
- **`Sprint Q14` (`Holofield v4.7.0`, `Gate Q-16`, Module 21 `IsingLayerJSpaceAndWitnessShells.lean`, `9` thms — `21` modules / `133` theorems, synced from `QCPF v1.3.0` `099e427`):** Row-mean-centered unembedding projection `(W_U - mean) x`, non-negative `K=16` `J'-space` GNW cone triad (`J'_content + G_generic + R_automatic`), associative `WitnessLeverPoint` / 3D Lagrange–Steiner rest-mass residual, and reward-orthogonal C2 Witness norm lock (`<q, q + xi> == ||q||^2`); passive co-moving `NOW` (`s = 0`) skew-Padé Cayley delay buffer (`ComovingNowSkewPadeBuffer`, `S - gamma E_00`) and 12-node Chartres unicursal DMN shell scan (`DefaultModeCavity`, `HomeostaticSleepController.scan_unicursal_dmn_shells`); anisotropic `k_z` Ising laminar sheet gate & `(Z/2Z)^3` Kummer parity (`anisotropic_ising_sheet_shunt`, `kummer_z2_cubed_parity_sum`), `[1,1,1]` 3-parent causal sheet stencil (`causal_111_sheet_propagate`), signed balanced Kronecker single-word polynomial multiply (`balanced_kronecker_poly_mul`), `2(2l+1) = 2,6,10,14 -> 32` Unsöld closed-shell core immunity (`unsold_closed_shell_torque_audit`, `unsold_valence_mobility_mask`), `13`-node cuboctahedral `D_3` kissing shell (`cuboctahedral_d3_shell13`, `verify_cuboctahedral_d3_isotropy`), Lee–Yang `S^1` zero-mode commitment split vs. Bernstein averaging blindness (`lee_yang_zero_mode_commitment_split`), `d >= 7` minimax cut, additive log-coupling rollout-and-rewind (`AdditiveLogCouplingRollout`), and monotone finite ZPD DAG curriculum scheduler (`ZPDDAGCurriculumScheduler` with iterative Tarjan SCC acyclicity check and `CC-BY-NC*`/`GPL*`/`NOASSERTION`/`NONE` license denylist).
- **`Sprint Q15` (`Holofield v4.8.0`, `Gate Q-17`, Module 22 `PostFP32TilesMooseLiftsAndWholeBrain2PC.lean`, `8` thms — `22` modules / `141` theorems, synced from `QCPF v1.4.0` `a7042c3`):** Optional `BF16` self-correcting symmetric residual inverse-sqrt (`G = Z^T A Z`, `self_correcting_bf16_inv_sqrt`), 6-step *Polar Express* Horner minimax coefficients with Marchenko–Pastur soft-polar noise floor (`POLAR_EXPRESS_6STEP_COEFFS`, `polar_express_bf16`, `zp_polar_express_packed`), unbiased Philox-4x32-10 stochastic rounding (`philox_stochastic_round_bf16`), and 1-pass `BF16` FMA spinor norm polish (`bf16_fma_spinor_norm_polish`, `audit_bf16_spinor_loop_polish`, `R = 64` loop test) in `holofield/spinor_muon.py`; Kim–Shahidi `Sym^3` `Z_2`-faithful 4D lift (`sym3_lift_vec`, `sym3_character_trace`), zero-multiply `2O` monomial step (`monomial_2o_step`), `2I` golden Galois conjugate cancellation (`galois_2i_conjugate_cancel`), and `Oct8` `Spin(8)` triality pairing check (`oct8_triality_pairing_check`) in `holofield/spinor_math.py`; `8 B` (`4 x FP16`) bi-fundamental `SU(2)` figure-8 moose links (`Figure8SU2Moose`, `bifundamental_moose_gauge_transform`, `moose_kaluza_klein_spectrum`) wired into `BilateralCallosalBridge` and `MarmosetBrain` (`holofield/hemispheres.py`, `holofield/connectome.py`); continuous log-prime carrier bank (`LogPrimeCarrierBank`, Pythagorean comma `531441/524288`, gap `7153 = 23 * 311`) and Raychaudhuri vorticity diagnostic (`raychaudhuri_vorticity_diagnostic`) in `holofield/wave_bus.py`; and pre-tick log-prior `p_t` retention for exact sensory surprise `q_t - p_t` identifiability (`compute_prior_likelihood_surprise`, `EvidenceLedger.retain_pre_tick_log_prior`, `EvidenceLedger.evaluate_sensory_surprise`) in `holofield/evidence_ledger.py`.

---

## 7. Quick-Start Decision Checklist

Before starting `Sprint Q0`, confirm any preference on the following two scope knobs (defaults assumed if left unchanged):
1. **CUDA Kernel Mode:** Compile `su2_diwd_quadrature_kernel` strictly for `SM_86` (`RTX 3090`, `0 B` spills) with a bit-parity pure-PyTorch CPU fallback *(default: **yes**).*
2. **Legacy `v3.2.0` Compatibility Flag:** Keep `bilateral_v4: bool = False` as the opt-in flag during `Sprints Q0–Q5`, flipping default to `True` only once all `8/8` gates (`Q-01`–`Q-08`) print `PASS` *(default: **yes**).*

---

## 8. Acknowledgments & Citation

Copyright 2026 Michael Rainwater — licensed under the Apache License, Version 2.0.

Special thanks to the researchers and open-source authors cited across `Solis`, `Helion`, and `Holofield`:

- **[@cirnosad](https://x.com/cirnosad)** (*Korobochka*) — *SpinorFlow*, *Relativistic Soliton Mechanics* (2025), *Quantum Mechanics from the Schwinger Limit* (2025), and breadcrumbs across `Solis`, `Helion`, and `Holofield`.
- **Νίκος Μπούκας ([@MpoukasNikos](https://x.com/MpoukasNikos))** — special thanks for the spark on the `v5.0` release: raising the mathematical rigor and verification bar across `QCPF` and `Holofield`.
- **Vivien Cheng, Jerry Liu, Stuart H. Sul, Yasa Baig, Morris Yau, and Christopher Ré** (Stanford Hazy Research — [*Plato's Key*](https://arxiv.org/abs/2612.33762), [`HazyResearch/platos-key`](https://github.com/HazyResearch/platos-key)) and **Leo Kozachkov, Ksenia V. Kastanenka, and Dmitry Krotov** (*PNAS* 2023) — cited in `Solis`.
- **[@tomdcore](https://x.com/tomdcore) (Tomás Correia)** ([`Toolbloxindex/OpenStriker`](https://github.com/Toolbloxindex/OpenStriker), `MIT`), **Denis Sachek** ([`SachekDenis/SpinorMind`](https://github.com/SachekDenis/SpinorMind), `MIT`), **[`evaccorp/MarsMV4`](https://github.com/evaccorp/MarsMV4)**, **[`mbzuai-oryx/LoopedWSP`](https://github.com/mbzuai-oryx/LoopedWSP)** ([`arXiv:2612.41432`](https://arxiv.org/abs/2612.41432), `MIT`), **JetBrains Research** ([`jet-complexity/ai-complexity-notes`](https://github.com/jet-complexity/ai-complexity-notes), `CC-BY-4.0`), and **Isaac Gibbs & Emmanuel J. Candès** (NeurIPS 2021) — cited in `Helion`.
- **James Jackson** ([`SymbioteOS`](https://github.com/jacksonjp0311-gif/symbioteos), `MIT`) — cited in `Holofield`.
- **M. T. Flatt** ([`arXiv:2612.41419`](https://arxiv.org/abs/2612.41419)) and **A. C. Cem Say** ([`arXiv:2612.42871`](https://arxiv.org/abs/2612.42871)) — modular cnoidal gauge-fork and `2QCFA` foundations for `Holofield v4.0`.
- **P. S. H. S (`@pshs04`, P. Hernandez) & Cole Studer (`@photoncmndr`)** ([`mariobro-3/poincare-ecog`](https://github.com/mariobro-3/poincare-ecog), `MIT`) — Genesis Warburg `s^{-1/2}` bisector, Method 2 prime zero-tension granules, Möbius/Kalmár dual resolvents, zero-wall anti-buckling stiffness, and Cayley–Schur passivity defect.
- **Arithmetic Tensor Geometry (ATG) / [`constantterm/gln`](https://github.com/constantterm/gln)** (`Apache-2.0`) and **Harold White et al.** (*Phys. Rev. Research* 8, 013264, 2026) — `WeilMeasure` sub-unit kernel, `CAT(0)` `PFun.quad`, Cayley expander routing, and acoustic-vacuum quantization.

```bibtex
@misc{rainwater2026holofieldv4,
  author = {Rainwater, Michael},
  title  = {Holofield v4.0 Master Architecture and Build Plan: Bilateral Biphasic Spinor--Soliton Possibility Engine},
  year   = {2026},
  month  = dec,
  url    = {https://github.com/Vibin6up/Holofield}
}
```
