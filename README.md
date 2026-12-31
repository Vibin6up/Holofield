# Holofield

**Brain-inspired modular neural architecture uniting specialized [Helion](https://github.com/Vibin6up/Helion) S² / `SU(2)` / `S^(D-1)` spinor `Holospheres` with orthogonal [Solis](https://github.com/Vibin6up/Solis) memory `Holons` through a shared holographic wave field—enabling natural temporal ordering, zero-forgetting cross-modal binding, and self-paced Wake/NREM/REM consolidation on consumer GPUs.**

> [!TIP]
> **Project Status: `Holofield v5.3.0` (`Sprints Q0–Q19` + Ecological Mitotic 3D Sanctuary, `Gates Q-01..Q-21`) — `239/239` TESTS PASSING (`Phase 0–6 + Sprints A–H + Phase 2C–4 S1 + Lean v4.4.1 + v4.5 Ecological 3D + v4.6 Q13 + v4.7 Q14 + v4.8 Q15 + v5.0 Q16 + v5.1 Q17 + v5.2 Q18 + v5.3 Q19 Adversarial Hardening`), `27` ZERO-MATHLIB, ZERO-`native_decide` LEAN `v4.14.0` MODULES (`175` PURE-KERNEL THEOREMS, `meta_files`-LOCKED, `-Dlinter.unusedVariables=true` CLEAN), `0 B` STACK / `0 B` SPILLS ON `SM_86` KERNELS, `2`-TAP CYCLIC `GF(2)` SWIZZLE (`8/8` BANKS `{1,2,4,8,16,32}`), `S²-V2.3` MEGAKERNEL, `64×64` `sinh`-FOVEATED 3D STEREO VISION (`94.38%`, `r=-0.979`), `4`-MARMOSET TROOP (`Momo, Pip, Kiki, Luna`), `11`-ACTION 3-TIER ECOLOGICAL SANCTUARY (`tree`, `switch`, `stream`, huddling), EXPONENTIAL `k→2k` MITOTIC GROWTH & APOPTOSIS (`N_max ≤ 64`), UNSHACKLED `OpAL*` + `WaveLanguagePolicy` AUTHORITY, EMERGENT ASTROCYTE/`5-HT`/`AHP` LOOP-BREAKING, `ResonatorListener` ACOUSTIC COOPERATION, `MoRAM`, `SanctuaryTransport` & `AsyncCallosumWaveDaemon`.**
> Empirical `25`-day (`9,000`-tick) unshackled 3D ecological troop burn & neural growth analysis: [`docs/MARMOSET_3D_ECOLOGICAL_BURN_V45.md`](docs/MARMOSET_3D_ECOLOGICAL_BURN_V45.md); `15,000`-step 2D `D0→D6` + `1,600`-tick 3D soak report: [`docs/MARMOSET_LIVE_ANALYSIS_V44_STEP15K.md`](docs/MARMOSET_LIVE_ANALYSIS_V44_STEP15K.md) (baseline pre-QCPF report: [`docs/MARMOSET_LIVE_ANALYSIS_STEP14K.md`](docs/MARMOSET_LIVE_ANALYSIS_STEP14K.md)).
> All clean-room modules in `holofield/` (`spinor_math`, `spinor_muon`, `frame_readout`, `holosphere`, `wave_bus`, `holon`, `moram`, `schema_compiler`, `recursive_language`, `evidence_ledger`, `checkpoint`, `cuda_kernels`, `s2_cuda`, `quantization`, `gpu_batched_world`, `hemispheres`, `async_callosum`, `growth`, `neuromodulation`, `verify`, `sleep_controller`, `connectome`, `grounded_language`, `developmental_agent`, `llm_bridge`, `marmoset_world`, `vision`, `vision3d`, `warp_world3d`, `avatars3d`, `locomotion3d`, `prelinguistic_3d`, `object_files`, `induction_cache`, `brain3d`, `continual3d`, `sanctuary_transport`, `portal3d`, and `observatory`) pass **`239/239` deterministic proof, falsification & regression tests** on both CPU-only and RTX 3090 CUDA, backed by **27 self-contained Lean `v4.14.0` formal proof modules (`175` pure-kernel theorems, zero Mathlib, zero `native_decide`, zero `sorry`, `meta_files`-locked)** (`lean/HolofieldInvariants/`), **`21/21` QCPF & Chuklanov de-quantization gates (`Q-01..Q-21`)**, and default-on `--async-callosum` pinned `CallosumSeqLock` streaming (opt out via `--no-async-callosum`).

---

## Watch Both Marmoset Brains Live (Observatory Quickstart)

```bash
# 1. Run all 239 proof, falsification & regression gates (Phase 0–6 + Sprints A–H + Phase 2C–4 S1 + Lean v4.4.1 + v4.5 Ecological 3D + v4.6 Q13 + v4.7 Q14 + v4.8 Q15 + v5.0 Q16 + v5.1 Q17 + v5.2 Q18 + v5.3 Q19)
python3 -m unittest discover -s tests -v

# 2. Live multi-pane Terminal TUI (Rich): firing ganglia, myelin bars, 2D room & dialogue
python3 -m holofield.observatory --tui --steps 60 --delay 0.20

# 3. Interactive Browser Observatory (2D room on :8765, localhost or WiFi LAN)
python3 -m holofield.observatory --web --port 8765
python3 -m holofield.observatory --web --lan --port 8765 --checkpoint-dir .holofield_state/live --rule-flips

# 3b. Interactive 3D Embodied Troop Portal (Momo, Pip, Kiki, Luna with 64x64 stereo eyes on :8766)
python3 -m holofield.observatory --web --world 3d --lan --port 8766 --troop 4 --eye-size 64 --checkpoint-dir .holofield_state/live_3d

# 4. Headless high-resolution PNG snapshot + 0o600 JSONL telemetry
python3 -m holofield.observatory --snapshot observatory.png --steps 48 --jsonl run.jsonl

# 5. Quick Layer 0-2 & NNT parity benchmark (CPU + RTX 3090 CUDA)
PYTHONPATH=. python3 benchmarks/bench_mammalian_layers_and_nnt.py --quick

# 6. Matched-budget Phase 1C Temporal Seating & Belief-Revision benchmark
PYTHONPATH=. python3 benchmarks/bench_temporal_seating.py --quick

# 7. Phase 2B RTX 3090 CUDA SM_86 kernel audit, B=4,096 GPU world & 12-module Lean 4.14.0 SPEC_LOCK
PYTHONPATH=. python3 benchmarks/bench_phase2b_gpu_and_lean.py
(cd lean/HolofieldInvariants && lake build)
PYTHONPATH=. python3 -m unittest tests/test_holofield_lean_v4_invariants.py -v

# 8. Phase 3D SpinorFlow physics, SM_86 Adaptive-K CUDA Graph, W8A8 & Trap-5 benchmark
python3 benchmarks/bench_phase3d_spinorflow_physics.py

# 9. Phase 4 MDL bit-budget gate, Qwen bridge quarantine, Plato's Key & RSS soak benchmark
python3 benchmarks/bench_phase4_llm_bridge.py

# 10. Phase 4C 60s RTX 3090 hard-curriculum No-Qwen vs Qwen-distilled Holon A/B (~45M steps)
PYTHONPATH=. python3 benchmarks/bench_phase4c_gpu_60s_hard_curriculum.py --seconds 60 --batch-per-arm 2048

# 11. Phase 5A-2 3-min RTX 3090 binocular S^2-V2 visual cortex trainer (~2.8M stereo pairs, cosine LR + L_eq/L_fp + K=2x + full W8A8)
PYTHONPATH=. python3 benchmarks/train_phase5a_gpu_vision.py --seconds 180 --batch-size 256 --lr 4e-3

# 12. Matched-parameter S^2 vs boring Conv+BN+ReLU CNN A/B benchmarks & math-freeze sweep
PYTHONPATH=. python3 benchmarks/bench_phase5a_s2_vs_cnn_ab.py --steps 5000 --wall-seconds 45
PYTHONPATH=. python3 benchmarks/bench_phase5a_s2v2_vs_cnn_rematch.py --steps 5000 --wall-seconds 45
# 13. Phase 6 Holofield v5.3 QCPF 21-gate falsification & Chuklanov de-quantization benchmark
PYTHONPATH=. python3 benchmarks/bench_phase6_quantum_possibility.py --seeds 10 --dequant-audit

# 14. Unified Holofield v5.3 full-stack closed-loop GPU/CPU benchmark (zero timed-loop .item() syncs)
PYTHONPATH=. python3 benchmarks/bench_holofield_full_stack.py
```

**Verified Quick Benchmark (`RTX 3090` + CPU, December 27, 2026):**
- `Layer 0 SubcorticalCore`: `4` ganglia, `25.1 KiB` active, `0.66 ms/step` (CPU)
- `Layer 1 EmbodiedMammal`: `7` ganglia, `41.2 KiB` active, `1.13 ms/step` (CPU)
- `Layer 2 CommunicatingMarmoset`: `12` ganglia, `67.1 KiB`/brain active, `1.83 ms/step` (CPU)
- `NNT` Parity (`1–40 -> 1,000`, CUDA `batch=512`): `100.00%` acc in `111.91 ms`, `max_norm_err=0.00e+00`
- `Dual-Marmoset World` (`48` ticks): `4.13 ms/tick`, `32` turns, `judge_ok=True`, `0` overlaps, `0.0e+00` base drift, `0.0e+00` 4D torus origin err
- **Phase 2B Fused `SM_86` `SU(2)` CUDA (`4,096 × 32 × 32` loops, RTX 3090):** **`0.113 ms`** vs `15.781 ms` PyTorch (**`139.46x` speedup**, **`37.1B` spin-steps/sec**, `57` regs, `1,280 B` SMEM, **`0 B` spills**, `max_parity_diff=1.01e-06`)
- **Phase 2B `B = 4,096` GPU Batched Marmoset World (`120` ticks, `210.44 MiB` peak VRAM):** **`919,315` room-steps/sec**, contingent **`78.69%`** mean (**`97.46%`** best room, `24,641` doors opened) vs yoked **`25.46%`** (`+53.2 pp` causal gap)
- **Phase 3C `B = 4,096` 4-Room Multi-Gen GPU Evolution (`3` gens × `40` ticks, `217.41 MiB` peak VRAM, RTX 3090):** **`757,525` room-steps/sec**, contingent **`56.07% → 74.99% → 97.55%`** mean (`7,093` doors, `3,119` switches in Gen 3) vs yoked **`44.29%`** (**`+53.26 pp` causal gap**), safe champion import (`100%` best acc, preserves custom taught word columns)
- **Phase 3D SpinorFlow 6-Point Physics, Kernel, Quantization & Plasticity (RTX 3090):**
  - Critically damped `BAOAB` (`mu = 6.0`, Levi-Civita parallel transport) + `WK` stiffening + `Glial` unit-ball projection: `fp_loss` `0.004354 (K=8) -> 0.003017 (K=16)`, `eq_loss` `0.34545 -> 0.20660`, Lyapunov **`lambda_L = -0.0554`**, two-sided `Glial Tension` OOD/contradiction sensor wired to `DualHemisphereController` & Observatory
  - `SM_86` `5/5` kernels compiled with **`0 B` spill stores / `0 B` spill loads**; Static CUDA Graph branchless `Adaptive-K` (`int32 d_halt_flags`, `B=1,024`): `32.0 -> 24.32` mean ticks (`0.266 -> 0.244 ms`, **`1.09×` speedup**, `0` host syncs, `< 1e-4` parity vs ref)
  - Symmetric per-tensor **`W8A8 INT8`** quantization: `3.98×` compression, `0.999962` cosine similarity, `0.009108` max readout error, `0.0 pp` Top-1 vocal drift on grounded Marmoset contexts
  - **Trap-5** fresh peak plasticity boost (`2.50×` on newly graduated spinors) & parallel-vs.-sequential **`O(1)` equivalence** (`0.0` state/readout diff)
- **Lean `v4.14.0` (`lean/HolofieldInvariants/`):** **`27/27` modules / `175` pure-kernel theorems** compiled offline (zero Mathlib, **zero `native_decide`**, zero `sorry`/`admit`/`axiom`, live `#print axioms` audit + `SPEC_LOCK.json` verified via `holofield.verify.verify_spec_lock()`); RTX 3090 stress & planted-mutation anti-vacuity suite `22/22` PASS (including `test_24`), plus **`21/21` QCPF gates (`Q-01..Q-21`)** in `benchmarks/bench_phase6_quantum_possibility.py`: `2QCFA` `O(1)` resonator, `3`-control Chuklanov de-quantization, `L5 BAC` zero-hallucination, London/Meissner distractor expulsion, bilateral `H_R`/`H_L` dual-task, causal-diamond curvature & `BTSP` idle hold, sequential resonator speech, `W8A8 INT8` / `SM_86` `0 B` spills, `Q7` chiral DM / rational `Phi_4^log` / `ExactXAXB` / `NF4` / centered-Born, `Q8` `1:2:3:4` chord bank / DMN cavity / `[0.04, 0.96]` `AHP` / Vernier `PLL` / telescoping nucleus, `Q9` (`Gate Q-11`) `16D` zero-divisor fold-back syndrome + `EpistemicQuestion` + `{+1,-1}^4` Clifford-torus `16`-orthant switching + `+v/-v` unconfounding + non-blocking `AsyncCallosumWaveDaemon` (`CallosumSeqLock`, `0` torn reads across `>= 10,000` polls), `Q10` (`Gate Q-12`) `GF(2)` disjoint-bit XOR `SM_86` SMEM bank-conflict-free swizzle (`0 B` spills, `< 1e-6` parity) + 2D-to-3D vortex-dipole Stokes/Prandtl steering + Spivak `RNS`-widened `MoRAM` keys + Dual Near/Far prime-graph contradiction detector, `Q11` (`Gate Q-13`) `2`-tap cyclic swizzle + Möbius `49/9` + `LLB` + `ε-Loxo-Rel` + `2:1` Chiral-Pair GQA + `MP-2S` + Ewald far-field, `Q12` (`Gate Q-14`) Genesis lead–lag pivot + `ShtukaCondition` barcodes + `H_4` hub + nonsingular `SU(2)` phase-loop gate + branchial/RPN closure, `Q13` (`Gate Q-15`, `v4.6.0`) Born-marginal-preserving transverse `Y`-steering (`Phi=0.5` peak slack) + `8D` octonionic 3-body associator cut & rank-2 qutrit coherent negation + `3->7` Fano callosal frame lock + `64`-cell shared-operator `NNT` rank-1 tracts + Astra future-obligation epistemic debt + OKHAM `d=2` scale lock & `K=32` Euler–binomial damping + affine shift-stretch plasticity commutator + `(tr, det)` 6-regime phase-portrait switch & `ASPA` readout, `Q14` (`Gate Q-16`, `v4.7.0`) anisotropic `3D->2D` Ising sheet decoupling & `(Z/2Z)^3` Kummer parity + `[1,1,1]` 3-parent causal stencil + signed balanced Kronecker polynomial multiply + Lee–Yang `S^1` zero-mode split vs. Bernstein blindness + `2(2l+1) -> 32` Unsöld closed-shell core immunity + `13`-node cuboctahedral `D_3` kissing shell + centered `J'-space` `K=16` GNW cone triad & associative Steiner Witness lever + passive co-moving `NOW` skew-Padé delay buffer + 12-node Chartres unicursal DMN scan + reward-orthogonal C2 Witness norm lock + additive log-rollout & monotone ZPD DAG scheduler (Tarjan SCC + license denylist), `Q15` (`Gate Q-17`, `v4.8.0`) `BF16` self-correcting symmetric residual inverse-sqrt (`G = Z^T A Z`) + 6-step *Polar Express* Horner minimax with Marchenko–Pastur soft-polar noise floor + unbiased Philox-4x32-10 stochastic rounding + 1-pass `BF16` FMA spinor norm polish (`R = 64`) + `Sym^3` `Z_2`-faithful 4D lift / zero-multiply `2O` monomial / `2I` Galois cancel + `8 B` bi-fundamental `SU(2)` figure-8 moose links + continuous log-prime carrier bank (`531441/524288`, gap `7153`) + Raychaudhuri vorticity diagnostic + `Oct8` `Spin(8)` triality pairing + pre-tick log-prior `p_t` retention for exact sensory surprise `q_t - p_t`, `Q16` (`Gates Q-18 & Q-19`, `v5.0.0`, `QCPF v2.0.0` parity) symmetric 2-GEMM `BF16 -> FP32` Ozaki Gram split & Step-1 *Polar Express* + Gram-free pre-whitened PSGD Lie preconditioner + base-3 `6`-tap `10`-bit genomic-ternary codec & odd-antisymmetric dead-zone snap + `4D` associative `SU(2)` Godement callosal interchange vs. `8D` octonion async tear + zero-bias distributive `[Maybe Spinor]` sparse compaction (`8×` LAN cut) + Naturality-Prism 1-shot completion & split surprise detector + 2D Hypergrid `t1+t2-1` anchor skeleton & depth-2 `canonChain2` recovery (`128.3×` at `[256]×[256]`, additive & `SU(2)`) + signed binomial Pascal Lax Gray zero-shock neurogenesis shear + 3D clamped PL shear bijection + source-positive DAG wave-front invariance + char-2 center-collapse vs. odd mod-3 diagnostic, `Q17` (`Gate Q-20`, `v5.1.0`, `QCPF v2.1.0` parity) zero-SFU bilateral quaternionic Hopf `S^3_L × S^3_R -> S^4` readout + rational Poincaré-ball `MinCyc S^4` boundary single-pole pin + `6D` Witt orthogonal double-shear + division-free `2×2` adjugate routing + `A-Positive` augmentation-ideal DC vacuum guard + `Real-Branch` transport-before-averaging callosal merge + 84-node 3-warp exact degree-7 `Δ_5` simplex cubature + `Start-Frozen` regulated-adapter parity guard + `FP-Resolvent` `h^2 != 0`-tolerant implicit gradient + `16,384`-MAC `INT8 -> INT32` `L1` overflow guard & `<=36`-slice offset-balanced unsigned ternary GEMM + base-`2^32` packed modular right-inverse rank certificates (`0` `FP64` `SVD`), and **`Q18` (`Gate Q-21`, `v5.2.0`, `QCPF v2.2.0` pure-kernel parity) zero `native_decide` across all `27` modules / `175` theorems + live `#print axioms` audit + overflow-safe `cayley_rotor_batch` / `cayley_fiber_rotor` + 16-vertex 4D combinator tesseract (`W=0` `{S,B,C,I}` vs `W=1` `+K`) & `Fin 2` `S`-algebra productive arbor certificate + 3D laminar vorticity / SOS Young `3/4–1/4` viscous absorption floor / eigenframe Krylov chirality bound / Lamb-helicity ellipse & Beltrami soliton lock**, and **`Q19` (`v5.3.0`, `QCPF v2.3.0` / `Mote v1.3.0` adversarial red-team parity) 10 tightened Lean modules (`-Dlinter.unusedVariables=true` clean) + `meta_files`-locked `SPEC_LOCK.json` (`lakefile.lean` / `lean-toolchain`) + string-literal-aware comment stripper & `moreLeanArgs`/`import Lean`/`macro_rules`/`initialize` bans + exact `checkV4` 3D vorticity governor (`v=0` large-strain fail-closed) + recursive `CTerm` AST spine gate + cached `27+27` half-address LUTs + real computed sequential Markov control + `benchmarks/bench_holofield_full_stack.py` (zero timed-loop `.item()` syncs)**.
- **Phase 4C 60s RTX 3090 Hard-Curriculum A/B (`44.85M` room-steps, live frozen Qwen sidecar over LAN):** **`744,259` room-steps/s**, **`25.3 MiB`** peak VRAM, `51.7 °C` GPU temp, **`16`** LLM calls (`14` certified, `2` rejected) → **`43.77M`** local `Holon` GPU recalls; held-out `2,048`-room OOD eval (`0` LLM calls): **`+28.3%`** doors (`2.172 -> 2.786`, `d=+0.231`), **`+20.0%`** switches (`2.936 -> 3.522`, `d=+0.244`), **`+42.6%`** barters (`1.241 -> 1.770`, `d=+0.174`), **`-3.9%`** hazards (`7.956 -> 7.648`).
- **Phase 5A-2 Binocular `S²` Visual Cortex & Honest CNN A/B (RTX 3090, zero LayerNorm/BatchNorm/GroupNorm/buried MLPs; full record in [`docs/PHASE5A_S2_VS_CNN_ABLATION.md`](docs/PHASE5A_S2_VS_CNN_ABLATION.md)):**
  - *Round 1 `S²-V1` (`5,877`p, strided `S²` block-spin pooling, unshared L/R V1, hardcoded `alpha=0.25` bug) vs. `BoringBinocularCNN` (`5,855`p, `Conv+BN+ReLU`):* On `1.28M` identical pairs, CNN won **`97.51%` vs `88.82%`** (`6.6×` faster) and `W8A8` (`93.90%` vs `76.73%`), exposing unused `alpha` damping, readout-only `W8A8` audit, unshared eyes, and coarse `4×4` resolution. `S²-V1` `K=2×` collapsed `-17.85 pp`.
  - *Round 2 Fixed `S²-V2` (`5,797`p, shared Siamese L/R V1, early `s_L×s_R` fusion, directional `3×3` `S²` spin exchange at `6×6`, `alpha=2.2`, `L_eq+L_fp`) vs. `BoringBinocularCNN` (`5,855`p):* On `1.28M` identical pairs, `S²-V2` jumped to **`96.07%`** det acc (`95.34%` F1, `98.58%` door color, `1.027t` MAE) — `1.46 pp` behind CNN's FP32 `97.53%` (`101,977` vs `15,495` pairs/s unfused), while **winning full end-to-end PTQ `W8A8 INT8` (`95.34% / -0.73 pp` vs CNN `88.92% / -8.62 pp`, `+6.42 pp`!)**, outlier ceiling (**`1.732×` vs `27.49×`**), unsupervised **`Glial` OOD AUROC (`1.0000` vs `0.9982` feat / `0.0004` margin)**, dim light (`+7.96 pp`, `-36%` MAE), and zero-retrain **`K=2×` (`96.07% → 95.97%`)**.
  - *Production 3-min `S²-V2` burn (`180 s`, `10,970` steps, `2,808,320` stereo pairs, `395 MiB` VRAM):* **`97.53%`** det acc, **`97.08%`** F1, **`97.63%`** door color, **`0.905`** tile bearing MAE, **`K=2×`: `97.61%` (`+0.08 pp`)**, `S²` norm err `1.19e-07`, outlier `1.732×`, full end-to-end `W8A8 INT8` `3.93×` (`cos=0.987904`, `-1.587 pp`), closed-loop `--pixel-only` verified with `0` symbolic coordinate reads.
  - *Math-freeze (`alpha=2.2` locked over `1.4`) & fused `SM_86` CUDA `S²-BAOAB` kernel (`4/4` kernels **`0 B` spills**, exact analytical backward `< 1e-4` parity / `< 1e-3` FD):* `light_aug` boosted `noise_0.15` **`54.17% → 78.08%`**, `bright_1.6x` **`62.45% → 81.40%`**, `dim_0.5x` **`70.73% → 76.27%`**, `Glial` OOD AUROC **`1.0000`** (vs CNN `0.7880`); fused kernel accelerated end-to-end training **`2.97×`** (`16,164 → 48,005` pairs/s; `45 s` wall-clock Det **`93.85% → 96.70%`**, MAE **`1.378 → 0.953t`**, `W8A8` **`96.31% / -0.07 pp`** vs CNN `90.41% / -7.28 pp`).
  - *Round 3 Sprint B/C `S²-V2.1` (`BC3HW`, `5,656`p, `80` regs, `0 B` spills, leak-free 3-seed protocol):* **`58,172` pairs/s** (**`3.60×`** vs unfused; **`2.05×`** behind cuDNN CNN `117,541`/s). At `5K` steps, fair per-channel+INT32b+static CNN wins FP32 (`99.10%` vs `93.58%` `--aug` `S²-V2.1`) and PTQ (`97.95% / -1.15 pp`), while `S²-V2.1` wins **uncalibrated per-tensor `W8A8` (`93.58% / +0.00 pp`, `cos=0.9953`)**, outlier ceiling (**`1.732×` vs `40.975×`**), real 4-room bearing MAE (**`1.266t` vs `1.476t`**), 2-sided **`Glial+WK` OOD AUROC `1.0000`**, and **`K=2×` (`+0.17 pp`)**. Production `120 s` burn (`99 MiB` VRAM, `6.98M` pairs): **`98.90%` synth**, **`96.24%` real 4-room sim-to-live** (`Partner-A teal 97.67%`, `locked-door color 98.42%`, `DoorLock 97.64%`, `SwLock 97.81%`, `MAE 0.886t`).
  - *Round 4 `S²-V2.2` (`dt=0.18, alpha=2.0, k=1, MF`, `5,698`p, `7/7` `0 B` spill mono-kernel + Static `CUDA Graph`, fully symmetric clean data):* **`86,899` pairs/s (`5.38×` vs unfused; `3.05×` faster `B=1` infer `792.7 → 259.8 µs`)**, **`96.85%` synth / `0.701t` MAE** (beats CNN Graph `0.722t`), **`92.48%` real / `1.198t` MAE** (beats CNN Graph `1.358t`), **`30 s` wall-clock `98.71%`**, **`K=2×` `+0.29 pp`**, **`1.73×` vs `48.55×` outlier**, **`Glial+WK` `1.0000`** vs CNN Graph `0.9659` (`CNN Graph` leads throughput `194,743`/s = `2.24×` and clean `W8A8` `-0.56 pp` vs `-7.28 pp`).
  - *Round 5 `S²-V2.3` (`SM_86` `0 B` stack/spill SASS purge on `16/16` `S²` + `5/5` `SU(2)` kernels + full-cortex single-launch megakernel + triplet Frobenius gauge folding):* **`47.4 µs` `B=1` infer (`21,095`/s, `1.24×` faster than `CNN (Graph)` `58.7 µs`, `16.7×` faster than `S²-V2.1`)**, **`0.43 µs` `B=256` infer (`2.34M`/s, `1.21×` faster than `CNN (Graph)` `1.93M`/s)**, exact parity `logits_err=0.00e+00`, `1.73×` outlier, `1.0000` `Glial+WK` OOD. `120 s` `--aug` burn (`10.33M` pairs, `86,124`/s, `97 MiB` VRAM): **`98.85%` synth**, **`0.603t` MAE**, **`100%` SwLock**, **`98.84%` Partner-A**, **`K=2×` `+0.10 pp`**, **`W8A8` `3.91×` / `cos=0.9966` / `-0.073 pp`** (`real_det=95.21%`, `-0.79 pp` shy of `96%` promotion gate -> `S²-V2.1` kept live; clean PTQ `-12.60 pp` honestly tracked vs `CNN (Graph)` `-0.73 pp`).
- **Phase 3A — Recursive Language, Product-Key `MoRAM` & `SchemaCompiler` (`v3.0.0`–`v3.0.2`):**
  - `RecursiveGHRRCodec`: non-commutative spatial relation binding (`sim=0.0915`), `ResonatorListener` **`100%`** recovery in **`0.622 ms`**, `WaveLanguagePolicy` (`2,340 B`).
  - `ProductKeyMoRAM`: `16 KiB` router, `16,384` buckets, zero-SVD incremental Gram-Schmidt orthogonalization, `CuckooTombstoneFilter` (`64 KiB`), and `MmapPBKCCartridge` (`PBKC0001`).
  - `SchemaCompiler` + `PhysicalCounterAnchorVeto`: **`retention=1.000`** on Qwen-unplug benchmark (`16` unsolicited contradicting advisor proposals vetoed).
  - Portal 3D UX: static Visual Attention Board (5 fixed object chips, bearing arrows, FOV radar SVG, neuromodulator/drive bars), click-to-inspect tick pinning, 3D gaze-ray overlay, perceptual EMA (`0.65/0.35`) + PFC goal-dwell hysteresis (`10` ticks).
- **Phase 3B — Continual 3D, Persistent `MoRAM` & Hard-Negative Vision (`v3.1.0`):**
  - `8`-task continual 3D benchmark: **`BWT=0.0`**, **`PRI=1.0`**, zero-shot stranger Partner-C **`drop=0.00 pp`**; persistent `moram.pbkc` / `aliases_3d.json`.
  - `32×32` Warp3D vision burn with `18%` empty-wall hard negatives & dual coats (`4.44 s`): `val_acc=93.23%`, `W8A8=93.33%`, **`BLANK_WALL_FPR=0.48%`**, `partner=78.9% → 85.4%`, stereo `r=-0.909`, motor collisions halved **`14.9% → 7.98%`**.
- **Phase 4 Stage S1 — `4`-Marmoset Troop, `64×64` Stereo Vision & `SanctuaryTransport` (`v3.2.0`):**
  - Default live troop expanded to **`4` marmosets (`Momo, Pip, Kiki, Luna`, scalable to `6+`)** with selectable eye strip, circadian/weather HUD, and hearth beacon.
  - **`64×64` `sinh`-foveated RTX 3090 stereo vision burn (`10.71 s`, `38,400` pairs):** **`val_acc=94.38%`**, **`W8A8=94.17%` (`-0.21 pp`)**, **`bearing_mae=0.145`**, **stereo `r=-0.979`**, **`partner=88.5%`**, **`BLANK_WALL_FPR=0.72%`**, `Von Kries=98.83%`.
  - Extended `HomeostaticDrives` (`body_temp_c`, `coat_wetness`, `pain_nociception`, `circadian_phase`), `MAX_PRIMS=64` in `warp_world3d`, and `SanctuaryTransport` (double-buffered `/dev/shm` + `TCP_NODELAY` wire protocol for single- or dual-GPU decoupling).

---

## Companion Repositories

To keep `Holofield` lean (`< 10 MiB`, pure Apache-2.0 neural architecture + CUDA kernels + Lean 4 proofs) without mixing multi-GB 3D textures, OpenUSD scenes, or Isaac Sim / Blender dependencies, the standalone math paper/proofs and the hyperrealistic 3D habitat live in dedicated companion repositories:

- **[`Vibin6up/QCPF`](https://github.com/Vibin6up/QCPF)** — Standalone **Quantum–Classical Possibility Fields** paper, provenance/citations, and zero-`Mathlib`, zero-`native_decide` Lean `v4.14.0` formal proof suite (`27` modules, `175` pure-kernel theorems, `SPEC_LOCK.json`, RTX 3090 verification tests).
- **[`Vibin6up/Holofield-Sanctuary`](https://github.com/Vibin6up/Holofield-Sanctuary)** — OpenUSD / NVIDIA Isaac Sim 5.1 indoor/outdoor habitat (cabin, hinged pet door, permanent warm hearth, climbable mossy trees, regrowing fruit bushes, water stream, 15-min circadian weather), canonical **40-bone marmoset rig** (`Momo, Pip, Kiki, Luna` coat variants) + **CC0 caregiver rig**, and `100%` CC0/MIT-0/Public Domain 4K PBR asset fetcher, streaming lossless RGB stereo frames and physics state to `Holofield` brains over **`SanctuaryTransport`**.

---

## Why Holofield

Monolithic Transformers pack perception, symbolic reasoning, and episodic memory into one shared parameter matrix—causing catastrophic forgetting, `O(N^2)` attention bottlenecks, and brittle length generalization. `Holofield` follows a modular three-layer architecture inspired by biological microcircuits, thalamocortical routing, and the physical cache hierarchy of consumer GPUs (primary research target: single RTX 3090 `24 GiB` @ `275 W`; replication target: `6–8 GB` household GPUs and edge CPUs):

```mermaid
flowchart LR
    subgraph L1["Layer 1: Mammalian / Marmoset Ganglia (SM Registers / L1 / SMEM)"]
        SUB["L0: Subcortical / TRN Core (4 ganglia)"]
        EMB["L1: Ventral / Dorsal + Cerebellar Predictor (+3)"]
        CORT["L2: PFC (h3) + Parietal Compute (S7 / SU2)"]
        LANG["L2: Text-Ear / Text-Voice + Social-Other Loop"]
    end

    subgraph L3["Layer 3: Bounded Wave Bus (L2 Cache, ~8 KiB)"]
        W["HolographicWaveBus (RNS-FHRR Clock + SU2 GHRR Field)"]
    end

    subgraph L2["Layer 2: Tiered Associative Hubs (L2 Hot-Set <= 4.14 MiB)"]
        H["3 Holons (Subcortical, Hippocampal, LexicalSemantic)"]
        S["HomeostaticSleepController (Wake / NREM-SHY / Shadow-REM)"]
    end

    CH["SharedTextChannel (Plain UTF-8 Micro-English)"]

    SUB -->|"TRN Top-K Gate"| W
    EMB -->|"Equivariant Packet"| W
    CORT -->|"Equivariant Packet"| W
    LANG <-->|"Corollary Self-Check"| W
    LANG <-->|"Antiphase Turn-Taking"| CH
    W <-->|"Biphasic Encode / Retrieve"| H
    H <-->|"0600 Audit + Rollback"| S
```

| Layer | Component | Mathematical / Computational Role | Upstream Foundation | Target GPU Cache Tier (RTX 3090) |
| :--- | :--- | :--- | :--- | :--- |
| **1. Specialized Ganglia** | **`Holosphere`** | Coupled true `SU(2)` (`S^3`) quaternionic Cayley spinor microcircuits (with opt-in `s2` and `h3` Poincaré-ball manifolds), `O(1)` anchor-decay residuals, content/status partition, and `O(N_c)` equivariant frame readouts. | [`Vibin6up/Helion`](https://github.com/Vibin6up/Helion) | **SM Registers & L1/SMEM** (`32–48 KiB`/core) |
| **2. Associative Hubs** | **`Holon`** | Multi-tap orthogonal nullspace memory hub (`Plato's Key` Procrustes charts + `Rank2CayleyContextSpinor` + GDN-2/WY delta rule + joint-nullspace `AlphaEdit` + `AutoMitosis` + `0.85` rank-guarded oblique `forget_episode()`). | [`Vibin6up/Solis`](https://github.com/Vibin6up/Solis) | **L2 Hot-Set Cache** (`128 KiB` centroids + `<= 4.0 MiB` active bank) + cold VRAM/disk |
| **3. Wave Bus & Consolidation** | **`HolographicWaveBus` + `HomeostaticSleepController`** | Co-prime residue phase clock (`RNS-FHRR`), non-commutative `SU(2)^(M/2)` GHRR wave surface (`M = 1024`), biphasic encode/retrieve split, TRN top-`K` gating, SHY-compacted NREM, and Resonator/mutation-gated shadow REM. | New (`Holofield`) | **Shared L2 Wave Bus** (`~8 KiB` FP32) + CPU/disk `0600` receipts |

---

## Physical Motivation: Wiener Broadcast & The Three `S^(D-1)^L` Obstructions

Pairing local `Holospheres` with a global `HolographicWaveBus` reflects Norbert Wiener's broadcast principle (*"to whom it may concern"*): modules broadcast into a bounded shared medium read selectively by resonant receivers rather than relying on dense `O(L^2)` point-to-point wiring. Three mathematical obstructions on `(S^(D-1))^L` make this hybrid design necessary:

1. **Spatial locality:** Local-only coupling delays cross-modal binding by `O(diam)`, whereas dense graphs scale as `O(L^2)`; the `M`-mode wave bus couples ganglia in `O(G * M)`.
2. **Closed-system Liouville volume lock (`gamma = 0`):** Pure unitary precession preserves phase-space measure and cannot damp noise onto attractors. Explicit open relaxation (`gamma > 0`) breaks the lock, while an input-injection anchor (`lambda_anc >= 0`) prevents deep damped loops from collapsing distinct inputs to a trivial pole.
3. **Single-potential Vainberg reciprocity:** Gradient flows of a single scalar potential have symmetric Jacobians (`DF = DF^T`) and cannot encode directed causal order (`A -> B`) or asymmetric encode/retrieve cycles without skew-symmetric precession and non-commutative binding.

---

## Evolutionary Build Strategy: 4-Layer Mammalian Brain & Readable Marmoset Language

Rather than stopping at a flat 4-node star or jumping straight to a monolithic 30-region network, `Holofield` builds a **single homologous vertebrate-to-primate chassis ring by ring** (Cisek, 2019, *Phylogenetic Refinement*)—freezing verified inner loops before wrapping outer associative and social layers around them:

- **Layer 0 (`SubcorticalCore`, `4` ganglia + `1` Holon, `~160 KiB`):** Colliculus orienting, MD/TRN top-`K` inhibitory gate, Basal action gate, and interoceptive sleep-pressure drive.
- **Layer 1 (`EmbodiedMammal`, `7` ganglia + `2` Holons, `~310 KiB`):** Adds Ventral/Dorsal perception, a Cerebellar efference-copy forward predictor (generating real prediction-error surprise), and a Hippocampal `AutoMitosis` `Holon` tested in a 2D occluded virtual room.
- **Layer 2 (`CommunicatingMarmoset`, `12` ganglia + `3` Holons, `~560 KiB`/brain):** Smooth primate cortex homologs (`granular_pfc_planner` in `h3`, `parietal_numeric_compute` in `S^7`/`su2`, `social_other_tracker`, `auditory_text_comprehension`, and `vocal_text_production` with antiphase turn-taking). Two independent Marmoset brains (`~1.12 MiB` combined—`< 20%` of RTX 3090 L2) converse strictly over a plain-text `SharedTextChannel` in **Compositional Micro-English**, kept human-readable and grounded via **(i) protected `AlphaEdit` lexical nullspace anchors (`0.0` cipher drift)**, **(ii) corollary-discharge self-comprehension loopback**, **(iii) predictive world-model verification**, and **(iv) an independent `HumanTranscriptJudge`**.
- **Layer 3 (`CorticalColumnScaling`):** Horizontal cortical `Holosphere` and `MoRAM` L2 `Holon` expansion, plus optional *Plato's Key* Procrustes bridges to frozen host LLMs.

**Locked `32`-Word Seed Lexicon (`uint32` Warp-Aligned Table, Slots `0..31`):**
- *Perception & Actions (`9`):* `see`, `have`, `need`, `go`, `give`, `press`, `danger`, `?`, `where`
- *Objects & Agents (`6`):* `food`, `drink`, `key`, `door`, `you`, `me`
- *States & Colors (`5`):* `red`, `blue`, `open`, `locked`, `tired`
- *Space & Deixis (`6`):* `north`, `south`, `east`, `west`, `here`, `there`
- *Time, Sequence & Turn (`6`):* `wait`, `now`, `then`, `done`, `yes`, `no`

Separate **Hunger**, **Thirst**, and **Sleep-Pressure** meters drive reciprocal `food`/`drink` barter and `"me tired"` sleep handoffs while reserving **`hungry := need food`** and **`thirsty := need drink`** for **Stage `D6`** live human-taught `AutoMitosis` expansion (`0.0` drift on all 32 base anchors). Early Phase 0–1 development targets **CPU-first low-RAM execution** (`CUDA_VISIBLE_DEVICES=""`, `torch.set_num_threads(2)`, `< 256 MiB` steady RSS, `+0.00 MiB` GPU VRAM), reserving RTX 3090 `SM_86` GPUs for large batched rollouts and fused persistent kernels.

---

## Key Architectural Upgrades in Blueprint v1.4.1

Before writing code, the original Phase 0 draft and Open-Spinor Addendum underwent a multi-disciplinary audit across differential geometry / spinor algebra, systems neuroscience / VSA capacity theory, and late-2026 neural architecture literature. Full derivations and failure-mode analyses live in [`BLUEPRINT.md`](BLUEPRINT.md):

1. **True `SU(2) ~= S^3` Open Spinors & Zero-Root `O(D)` Möbius Retraction (+ `h3` Poincaré Option):** Replaces the `S^2` Bloch-vector misnomer (which discards the Hopf `U(1)` fiber phase needed for coherent interference and Lie-group binding) with `float4`-aligned `SU(2)` Cayley rotors, exposes explicit open-spinor controls (`omega` coherent precession, `gamma > 0` open relaxation breaking Liouville lock, and `lambda_anc >= 0` anti-collapse input anchor), and unifies `D = 3` (`S^2` fast path), `D = 4` (`S^3 ~= SU(2)` rotor path), and `D = 8` (`S^7` capacity ablation) under a zero-root `O(D)` conformal Möbius retraction—while keeping `Helion`'s verified `h3` core selectable per Holosphere.
2. **Separating Precession from Contraction + `O(N_c)` Equivariant Frame Canonicalization:** Fixes the symmetry-breaking raw-coordinate bug and Weyl pooling bottlenecks of pooled `SO(3)` scalars. Canonicalizes indexed channels via a local equivariant rotor `Q_A in SU(2)` while exporting `(Q_A, {q_tilde_i})` so inter-module transport retains relative holonomy `Q_AB = Q_A* Q_B`.
3. **Co-Prime Residue Clock (`RNS-FHRR`), `SU(2)^(M/2)` GHRR Wave Bus & Haar Routing:** Replaces the harmonically locked `1:6` integer clock (zero Vernier drift, 6-slot cap) with `L = 8` co-prime modular frequencies (`> 1.11e8` collision-free steps, exact odd-prime product `3*5*7*11*13*17*19*23 = 111,546,435`, zero phase diffusion), `M = 1024` non-commutative unitary modes (`8 KiB` FP32), DIWD unitary/dissipative decoupling, biphasic encode/retrieve separation (mitigating CA1-style echo loops), a TRN top-`K_active` inhibitory gate enforcing `SNR > 15`, and **Haar-calibrated hyperspherical routing temperature** `beta_h = D / sqrt(d_h)` (`haar_calibrate: bool = True` toggle for direct A/B ablation against `1 / sqrt(d_h)`).
4. **Joint-Nullspace `Holon` Hubs & Zero Shared Post-Tap Norms:** Enforces isolated per-tap projections with zero shared post-edit LayerNorm/RMSNorm (preventing `arXiv:2606.26783` variance leakage), projects multi-tap consolidations onto the joint intersection nullspace (preventing `FedAlphaEdit` `arXiv:2610.11033` double collapse), and integrates `Solis` `Rank2CayleyContextSpinor`, `Plato's Key` Procrustes charts, and `Helion` `MoRAMBank` LRU tiers.
5. **SHY-Compacted NREM & Resonator-Driven Shadow REM:** Adds spindle write-masking and Synaptic Homeostasis (SHY) SVD compaction before checking the `50%` `AutoMitosis` split threshold, and replaces blind low-damping REM drift with PGO-seeded Resonator factorization + theta-trough oblique pruning behind a 4-stage deterministic commit gate (`10/10` negative-oracle mutation kill rate, `0.0` drift on rejected proposals).
6. **Lifetime Growth, Three-Factor Neuromodulation, Frontier & Topological Safeguards, and Disjoint Falsification Gates:** Integrates Marmoset connectome physics (`hierarchy_h`, bow-tie core-periphery, `Murray–Chaudhuri` timescales, `SLN` spectrolaminar waves, dual `PVMN+VAMN` PAG vocal gate, and Wake/Sleep-invariant $\mathbb{T}^{D \cdot L}$ toroidal spatial coding in `dorsal_where`), lifetime morphogenesis (critical-period/PNN closure, **Dual `GradMax`**, **directed-simplex `SRigL` sink routing**, `< 256 B` `OMP-1` myelination, `NORACL` `AutoMitosis`), **three-factor neuromodulation** (Yagishita delayed trace, HRL + oxytocin-VTA, `OpAL*` D1/D2 gate, Tashiro survival, zero-BPTT `JFB` + `e-prop`/`G3F`), the **four `v1.4` frontier safeguards** (zero-SFU Gudermannian–Cayley `h3 <-> SU(2)` bridge + two-sided gauge rule, Doya–Caligiore Super-Learning + closed-form `EFE`, 1-step corollary `RSA` + Sperber `PARTNER_TESTIMONY` quarantine, and `96 B` `AstrocytePurinergicState` / `A1R` homeostasis), disjoint splits (`assert_disjoint_splits()`), and **`20` pre-registered deterministic Phase 0/1 proof gates (`test_01`–`test_20`)**.

---

## Upstream Pinned Foundations (Read-Only)

`Holofield` does **not** modify its upstream siblings; both are pinned Apache-2.0 foundations:

- **[`Vibin6up/LocalRSI`](https://github.com/Vibin6up/LocalRSI)** — Founding mission, benchmark contract, and scientific self-improvement principles (*RSI in every home*).
- **[`Vibin6up/Solis`](https://github.com/Vibin6up/Solis)** (`v1.0.1`, Apache-2.0) — Verified upstream metrics: `0.3808 MiB` base core, `100%` anchor retention via `AutoMitosis` up to `N = 256`, `+39.0 pp` mean-turn gain from `Rank2CayleyContextSpinor` (`18 us/turn`), and Lean `v4.14.0` formal invariants (`SPEC_LOCK.json`).
- **[`Vibin6up/Helion`](https://github.com/Vibin6up/Helion)** (`SM_86`, Apache-2.0) — Verified upstream metrics: `12/12` zero-spill CUDA kernels, `s2` `4.23M/s` (`-22.3%` uJ/ev) and `h3` `94.54%` graph reachability, `MoRAMBank` L2 hot-set routing (`+0.44%` overhead at `256` channels), `MetricPolarOptimizer`, and `OpenStriker`-inspired adversarial verification/mutation gates.

---

## Machine-Checked Formal Proofs (`Lean v4.14.0`, `9` Modules / `43` Theorems)

All core algebraic invariants across `v3.2.0` and the `Holofield v4.0` possibility-field unification are formally proved in self-contained **Lean `v4.14.0`** under [`lean/HolofieldInvariants/`](lean/HolofieldInvariants/README.md) (**zero `Mathlib`**, **zero `sorry` / `admit` / `axiom`**), locked via SHA-256 digests and theorem inventories in [`lean/HolofieldInvariants/SPEC_LOCK.json`](lean/HolofieldInvariants/SPEC_LOCK.json), and audited programmatically by `holofield.verify.verify_spec_lock()` and `run_lean_lake_build()`:

| Module | Thms | Key Verified Invariants |
| :--- | :---: | :--- |
| `SU2CayleyNorm.lean` | `4` | Euler 4-square norm conservation, zero-SFU Cayley rotor & right `U(1)` Hopf fiber invariance |
| `JointNullspace.lean` | `5` | `AlphaEdit` rank-1 nullspace zero-interference & Dual `GradMax` exact Step-0 zero-shock birth |
| `RNSClockPeriod.lean` | `3` | Odd-prime clock product/LCM (`111,546,435`) & CRT collision-freedom |
| `GudermannianBridge.lean` | `2` | Zero-SFU Gudermannian–Cayley `H^3 -> SU(2)` norm law & positive tree-depth clamp |
| `CnoidalQuadrature.lean` | `8` | Stereographic & particle–wave quadrature circle, `(3,4,5)/64` fork rail, single-division radial trapping (`[0.04, 1.0]`) |
| `DarkSectorAndHolonomy.lean` | `6` | Hopf `S^2` dark-sector erasure (`Z_2` sign & `U(1)` fiber), non-Abelian Cayley holonomy, Jia `|θ| ≤ π/2 < π` cone |
| `CompetingHazardAndQQ.lean` | `5` | 3-channel GKSL simplex, schedule-invariant Born odds, zero-SFU cubic survival, universal sub-unit Lüders `QQ == 0` |
| `BilateralSheafAndBAC.lean` | `7` | Two-sided `SU(2)` callosal sheaf, `Z_2`-invariant boundary overlap, `4g_2 = g_1^2` (+ `g_2 = 0` counterexample), Meissner `4×`, L5 BAC zero-hallucination, `GABA_B` shunt |
| `FLINTAndIkedaStencils.lean` | `3` | `FLINT` event Householder norm preservation/involution & Ikeda odd-stencil drift cancellation |

See [`docs/QUANTUM_CLASSICAL_POSSIBILITY_FIELD_PAPER.md`](docs/QUANTUM_CLASSICAL_POSSIBILITY_FIELD_PAPER.md) §8 for the full formal proof ledger, the 4 pre-build algebraic refinements caught during formalization, and RTX 3090 numerical stress receipts (`tests/test_holofield_lean_v4_invariants.py`).

---

## Scientific Framing, Citations & Non-Claims

All future `Holofield` code is committed to be **100% clean-room original Python/NumPy/PyTorch/CUDA** under the Apache License, Version 2.0, with zero external source code, kernels, or weights copied. Key conceptual inspirations include:

- **Geometric / Spinor Dynamics:** Lohe (2009), Miyato et al. (`AKOrN`, ICLR 2025, `arXiv:2410.13821`), Pasqualetti & Guo (`arXiv:2606.12059`), Yu (`DIWD`, `arXiv:2612.40287`), Boyer et al. (`D-LinOSS`, `arXiv:2505.12171`), Ruhe et al. (`CGENN`, NeurIPS 2023), Sheng et al. (`eSpinor`, `arXiv:2610.29111`), Villar et al. (NeurIPS 2021), Puny et al. (ICLR 2022).
- **Looped & Multi-Cell Reasoning:** Hamdi & Sasano (`NNT`, `alphaxiv.org/abs/2612.nnt`), Zhu et al. (`arXiv:2612.25599`), Li et al. (`InfiLoop`, `arXiv:2610.11570`), Liang et al. (`arXiv:2609.33144`), Movahedi et al. (`FPRM`, `arXiv:2606.18206`).
- **Systems Neuroscience & Holographic VSA:** Cisek (*Atten. Percept. Psychophys.* 2019), Reimann, Hess, Markram, et al. (*Front. Comput. Neurosci.* 2017), Gardner, Moser, et al. (*Nature* 2022), Aflalo & Graziano (*J. Exp. Psychol. Hum. Percept. Perform.* 2008), Ambinder et al. (*Psychon. Bull. Rev.* 2009), Takahashi, Fenley, & Ghazanfar (*Curr. Biol.* 2013; *Science* 2015), Eliades & Wang (*Nature* 2008), Omer et al. (*Science* 2018), Lazaridou et al. (ICLR 2017), Lee et al. (EMNLP 2019), Miller, Brincat, & Roy (*J. Neurosci.* 2026), Kozachkov et al. (*PNAS* 2023), Keller et al. (ICLR 2024), Schneider & Vinck (*Neuron* 2021), Colgin et al. (*Nature* 2009), Halassa & Kastner (*Nat. Neurosci.* 2017), Latchoumane et al. (*Neuron* 2017), Tononi & Cirelli (*Neuron* 2014), Poe (*J. Neurosci.* 2017), Plate (1995), Frady et al. (2020), Yeung et al. (`GHRR`, `arXiv:2405.09689`), Kymn et al. (`RNS-FHRR`, `arXiv:2406.18808`).
- **Continual Learning, Temporal Seating, Alignment & Verification:** Murray et al. (*Nat. Neurosci.* 2014), Hasson et al. (*J. Neurosci.* 2008), Gao et al. (*eLife* 2020), Baldassano et al. (*Neuron* 2017), McClelland, McNaughton, & O'Reilly (*Psychol. Rev.* 1995), Regan et al. / Sakana AI (*Continuous Memory Machines*, NeurIPS 2026, `arXiv:2610.07907`), Cheng et al. (*Plato's Key*, `arXiv:2612.33762`), Fang et al. (`AlphaEdit`, `arXiv:2410.02355`), Suresh & Hariharan (`arXiv:2606.26783`), Sugawara & Okada (`FedAlphaEdit`, `arXiv:2610.11033`), Behrouz et al. (`Titans`/`ATLAS`/`Nested Learning`/`Sleep`, `arXiv:2606.03979`), Dey et al. (`SHARP`, `arXiv:2606.00732`), `@tomdcore` (`Toolbloxindex/OpenStriker`, MIT), and Jordan / Anthropic (*Tools for a Golden Library*, Dec 2026).

See [`NOTICE`](NOTICE) and [`BLUEPRINT.md`](BLUEPRINT.md) Part II for complete citations and links.

**Explicit Non-Claims:** Spinor/quaternion precession, Cayley-LLG relaxation, holographic wave interference, thalamocortical gating, and Wake/NREM/REM scheduling are **testable computational priors**, not claims of consciousness, subjective experience, or literal biological magnetism.

---

## Repository Documents

| File | Description |
| :--- | :--- |
| [`MISSION.md`](MISSION.md) | Founding mission, household commitments, scientific self-improvement principles, and non-claims (aligned with `LocalRSI`). |
| [`BLUEPRINT.md`](BLUEPRINT.md) | Locked `v1.4.1` master blueprint: 12-finding audit, research synthesis, math/architecture specs, CPU-first + Day-1 guardrails, and `20` pre-registered proof gates. |
| [`docs/MARMOSET_CONNECTOME_SPEC.md`](docs/MARMOSET_CONNECTOME_SPEC.md) | *Callithrix jacchus* `12`-ganglion `ConnectomeSpec`, Bow-Tie core-periphery law, `Murray–Chaudhuri` timescales, `SLN` spectrolaminar waves, and dual `PVMN+VAMN` PAG vocal gate. |
| [`docs/DEVELOPMENTAL_LANGUAGE_CURRICULUM.md`](docs/DEVELOPMENTAL_LANGUAGE_CURRICULUM.md) | Locked `32`-word `uint32` seed lexicon, Hunger/Thirst/Sleep drives, and 7-stage developmental curriculum (`D0 -> D5` + `D6` live taught `hungry`/`thirsty`). |
| [`docs/NEURAL_GROWTH_AND_MORPHOGENESIS.md`](docs/NEURAL_GROWTH_AND_MORPHOGENESIS.md) | Critical-period cascading / PNN lock, Dual `GradMax` unit-sphere birth, `SRigL` REM spine triage, `< 256 B` `OMP-1` myelination, and `NORACL` `AutoMitosis`. |
| [`docs/NEUROMODULATION_AND_LOCAL_CREDIT.md`](docs/NEUROMODULATION_AND_LOCAL_CREDIT.md) | Three-factor Yagishita eligibility, multi-drive HRL + oxytocin-VTA reward, `OpAL*` D1/D2 gate, Tashiro NMDA survival, and zero-BPTT `JFB` + `e-prop`/`G3F` credit. |
| [`docs/FRONTIER_BRIDGES_AND_SAFEGUARDS.md`](docs/FRONTIER_BRIDGES_AND_SAFEGUARDS.md) | Zero-SFU Gudermannian–Cayley `h3 <-> SU(2)` bridge, Doya–Caligiore + closed-form `EFE`, 1-step corollary `RSA` + epistemic vigilance, and `96 B` astrocytic `A1R` homeostasis. |
| [`docs/MARMOSET_LIVE_ANALYSIS_STEP14K.md`](docs/MARMOSET_LIVE_ANALYSIS_STEP14K.md) | Step-14K empirical analysis of the live evolved pair: head-to-head intelligence, emergent dialect split, grammar audit, recurring proto-phrases, and Phase 4 readiness. |
| [`docs/MARMOSET_LIVE_ANALYSIS_V44_STEP15K.md`](docs/MARMOSET_LIVE_ANALYSIS_V44_STEP15K.md) | `Holofield v4.4.1` `15,000`-step 2D `D0→D6` + `1,600`-tick 3D `4`-troop `64×64` burn report and long-horizon sub-unit `SU(2)` stability fixes. |
| [`docs/MARMOSET_3D_ECOLOGICAL_BURN_V45.md`](docs/MARMOSET_3D_ECOLOGICAL_BURN_V45.md) | `Holofield v4.5.0` `25`-day (`9,000`-tick) unshackled 3D ecological troop burn: 5-epoch learning curve, exponential mitotic growth & `1:1` turnover, internal weight X-ray, and emergent frustration loop-breaking. |
| [`docs/PHASE5A_S2_VS_CNN_ABLATION.md`](docs/PHASE5A_S2_VS_CNN_ABLATION.md) | Honest matched-parameter A/B ablation: Round 1 `S²-V1` loss, bug fixes, Round 2 `S²-V2` vs. `BoringBinocularCNN`, full PTQ `W8A8`, `K=2×`, and 3-min RTX 3090 burn. |
| [`docs/QUANTUM_CLASSICAL_POSSIBILITY_FIELD_PAPER.md`](docs/QUANTUM_CLASSICAL_POSSIBILITY_FIELD_PAPER.md) | Formal unifying paper: biphasic spinor–soliton possibility fields, modular cnoidal gauge forks, open-quantum Lindblad collapse, and bilateral neurodynamics (`Michael Rainwater`, Dec 2026). |
| [`QUANTUM_HOLOFIELD_MASTER_BUILD.md`](QUANTUM_HOLOFIELD_MASTER_BUILD.md) | `Holofield v4.0` master redesign & build plan: bilateral twin-chassis `SL(2,C)` architecture, sprints `Q0–Q5`, and 8 preregistered de-quantization gates. |
| [`docs/RESEARCH_LEDGER.md`](docs/RESEARCH_LEDGER.md) | Permanent 9-table Git research ledger archiving every verified citation, upstream baseline, bibliographic correction, and `ADOPT`/`SAFEGUARD`/`REJECT` decision. |
| [`lean/HolofieldInvariants/`](lean/HolofieldInvariants/README.md) | Self-contained zero-Mathlib, zero-`native_decide` Lean `v4.14.0` proof suite (`27` modules, `175` pure-kernel theorems, SHA-256 `SPEC_LOCK.json`). |
| [`tests/test_holofield_lean_v4_invariants.py`](tests/test_holofield_lean_v4_invariants.py) | `SPEC_LOCK` + planted-mutation anti-vacuity + RTX 3090 stress verification for `v4.0` algebraic invariants. |
| [`NOTICE`](NOTICE) | Apache-2.0 attribution and clean-room conceptual citations. |
| [`LICENSE`](LICENSE) | Apache License, Version 2.0 (`Copyright 2026 Michael Rainwater`). |

---

## Special Thanks

Special thanks to the researchers and open-source authors cited across `Holofield`, [`Helion`](https://github.com/Vibin6up/Helion), and [`Solis`](https://github.com/Vibin6up/Solis):

- **[@cirnosad](https://x.com/cirnosad)** (*Korobochka*) — for *SpinorFlow*, *Relativistic Soliton Mechanics* (2025), *Quantum Mechanics from the Schwinger Limit* (2025), and for dropping a few breadcrumbs along the way across `Solis`, `Helion`, and `Holofield`.
- **Νίκος Μπούκας ([@MpoukasNikos](https://x.com/MpoukasNikos))** — special thanks for the spark on the `v5.0` release: raising the mathematical rigor and verification bar across `QCPF` and `Holofield`.
- **Vivien Cheng, Jerry Liu, Stuart H. Sul, Yasa Baig, Morris Yau, and Christopher Ré** (Stanford Hazy Research — [*Plato's Key: The Shared Geometry of Language Models*](https://arxiv.org/abs/2612.33762), [`HazyResearch/platos-key`](https://github.com/HazyResearch/platos-key)) and **Leo Kozachkov, Ksenia V. Kastanenka, and Dmitry Krotov** (*PNAS* 2023, *Building transformers from neurons and astrocytes*) — acknowledged in `Solis` for cross-model Procrustes geometry and the neuron–astrocyte two-timescale framing.
- **[@tomdcore](https://x.com/tomdcore) (Tomás Correia)** ([`Toolbloxindex/OpenStriker`](https://github.com/Toolbloxindex/OpenStriker), MIT) — for pioneering negative mutation self-testing, dual-mode `-O` replay & process-group isolation, and bounded trust-boundary supervisor patterns acknowledged in `Helion`.
- **Isaac Gibbs & Emmanuel J. Candès** (NeurIPS 2021, *Adaptive Conformal Inference Under Distribution Shift*), **JetBrains Research** ([`jet-complexity/ai-complexity-notes`](https://github.com/jet-complexity/ai-complexity-notes), CC-BY-4.0), **[`evaccorp/MarsMV4`](https://github.com/evaccorp/MarsMV4)**, **[`mbzuai-oryx/LoopedWSP`](https://github.com/mbzuai-oryx/LoopedWSP)** ([`arXiv:2612.41432`](https://arxiv.org/abs/2612.41432), MIT), and **Denis Sachek** ([`SachekDenis/SpinorMind`](https://github.com/SachekDenis/SpinorMind), MIT) — acknowledged in `Helion` for clean-room conceptual inspiration on online conformal calibration, independent adversarial auditing, metric-polar/zero-SFU dyadic spinor geometry, looped weight-space snapping, and Critically Damped GENERIC Lyapunov stopping energy.
- **James Jackson** ([`SymbioteOS`](https://github.com/jacksonjp0311-gif/symbioteos), MIT) — for clean-room conceptual inspiration on drift coherence, cellular sheaf arbitration, stateless spike bypass, micro-verifiers, and idle-tab pacing.
- **M. T. Flatt** ([`arXiv:2612.41419`](https://arxiv.org/abs/2612.41419)) and **A. C. Cem Say** ([`arXiv:2612.42871`](https://arxiv.org/abs/2612.42871)) — for modular cnoidal gauge-fork and sublogarithmic-space `2QCFA` theorems informing `Holofield v4.0`.
- **Urs Schreiber, Hisham Sati, Grigorios Giotopoulos, Nazar Golub, Igor Khavkine & Sadok Kallel** (CQTS, NYU Abu Dhabi — [`SchreiberUrs/I8-project`](https://github.com/SchreiberUrs/I8-project) `CC0-1.0`, `arXiv:2601.03150v2`, `arXiv:2611.41736`, `arXiv:2612.02591`, `arXiv:2612.42312v1`, *SIGMA* `22:124`) — clean-room academic references for universal finite-algebraic, packing, numerical-stability, cubature, Hopf `S^3 × S^3 -> S^4`, `MinCyc S^4`, and finite-jet invariants only (zero 11D-SUGRA, M-brane, or anyon physics claims; zero prose or code copied).
- **N. E. Davis** ([`sigilante/lean-ski`](https://github.com/sigilante/lean-ski), `MIT`; `sigilante/paper-combinators` literature reference only, zero code/prose copied) and **Jarett Dunn (`@staccoverflow`)** ([`staccDOTsol/navier-stokes-3d-core-lean`](https://github.com/staccDOTsol/navier-stokes-3d-core-lean), `MIT`, Dec 30, 2026) — clean-room references for the non-erasing `W=0` `{S,B,C,I}` vs `W=1` `+K` 4D combinator tesseract, `O(|t|)` finite `S`-algebra soundness, 3D vortex-stretching SOS viscous absorption floor, eigenframe Krylov chirality bounds, and V4 Lamb-helicity ellipse (zero Clay Millennium 3D Navier–Stokes global regularity claims).

---

## Citation

```bibtex
@software{rainwater2026holofield,
  author = {Rainwater, Michael},
  title  = {Holofield: Modular Spinor Holospheres, Orthogonal Memory Holons, and Biphasic Possibility Fields},
  year   = {2026},
  url    = {https://github.com/Vibin6up/Holofield}
}
```

---

## License

Licensed under the **Apache License, Version 2.0** (`Copyright 2026 Michael Rainwater`). See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) for full terms and attribution.
