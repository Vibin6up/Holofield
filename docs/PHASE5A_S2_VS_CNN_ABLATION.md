<!-- Copyright 2026 Michael Rainwater | Licensed under the Apache License, Version 2.0 -->

# Phase 5A Ablation: Binocular `S²` Visual Cortex vs. Boring `Conv+BN+ReLU` CNN

> **Scientific Standard:** This ledger records **both** our Round 1 loss against an idiomatic matched-parameter CNN and the Round 2 fix/rematch on the exact same `512` fixed unseen OOD stereo rooms (`seed=302642`), with zero cherry-picking, zero hidden pretrained weights, and full end-to-end `W8A8 INT8` quantization (no QAT, no SmoothQuant).

Reproducible scripts:
- Round 1 (frozen `S²-V1` vs. `BoringBinocularCNN`): [`benchmarks/bench_phase5a_s2_vs_cnn_ab.py`](../benchmarks/bench_phase5a_s2_vs_cnn_ab.py)
- Round 2 (production `S²-V2` vs. `BoringBinocularCNN`): [`benchmarks/bench_phase5a_s2v2_vs_cnn_rematch.py`](../benchmarks/bench_phase5a_s2v2_vs_cnn_rematch.py)
- Production RTX 3090 trainer: [`benchmarks/train_phase5a_gpu_vision.py`](../benchmarks/train_phase5a_gpu_vision.py)

---

## 1. Setup & Fairness Controls

- **Task:** Randomized occluded `24×24` stereo RGB 4-room scenes (`8` object presence classes + retinotopic `(dx, dy)` bearing regression + door red/blue color classification).
- **Strong Baseline (Not a Strawman):** `BoringBinocularCNN` (`5,855` params) concatenates Left & Right eyes early (`6×24×24`), applies 3 overlapping `Conv2d + BatchNorm2d + ReLU` blocks (`24→12→6→6`), folds `BatchNorm2d` into `Conv2d` before `W8A8 INT8` PTQ (`max FP32 err = 3.05e-05`), and uses the exact same global pool + `6×6` spatial-moment bearing head.
- **Data & Optimizer:** Exact same deterministic `generate_gpu_binocular_batch(B=256)` stream (`seed + 11`), `AdamW(lr=4e-3 -> 2e-4 cosine, wd=1e-4)`, grad clip `2.0`, identical task loss (`BCE + 1.2 * masked_SmoothL1 + 0.5 * masked_BCE`).
- **Two Regimes:**
  - **`[A]` Matched Data / Steps:** `5,000` steps (`1,280,000` identical stereo pairs each).
  - **`[B]` Matched Wall-Clock:** `45 s` each on the same RTX 3090.

---

## 2. Three-Way Comparison (`512` Fixed Unseen OOD Rooms)

| Metric | Round 1 `S²-V1` (`5,877p`) | **Round 2 `S²-V2` (`5,797p`)** | `Boring CNN` (`5,855p`) |
| :--- | :---: | :---: | :---: |
| **`[A]` Matched-Data Det Acc** | `88.82%` | **`96.07%`** (`+7.25 pp`) | **`97.53%`** |
| **`[A]` Matched-Data F1** | `86.48%` | **`95.34%`** (`+8.86 pp`) | **`97.08%`** |
| **`[A]` Matched-Data Door Color Acc** | `92.42%` | **`98.58%`** (`+6.16 pp`) | **`99.53%`** |
| **`[A]` Matched-Data Bearing MAE (tiles)** | `1.363` | **`1.027`** (`-25%` err) | **`0.789`** |
| **`[A]` Matched-Data Train Time** | `69.03 s` | `82.61 s` | **`12.55 s`** |
| **`[A]` Throughput (`pairs/s`)** | `18,543` | `15,495` | **`101,977`** (`6.6×` faster) |
| **`[B]` Wall-Clock (`45 s`) Steps** | `3,255` (`833K` pairs) | `2,730` (`699K` pairs) | **`17,960`** (`4.60M` pairs) |
| **`[B]` Wall-Clock Det Acc / F1** | `83.01%` / `79.54%` | `93.85%` / `92.83%` | **`98.75%` / `98.52%`** |
| **`[B]` Wall-Clock Door Color / MAE** | `90.52%` / `1.526t` | `96.68%` / `1.378t` | **`99.05%` / `0.651t`** |
| **Activation Outlier (`max\|x\| / rms`)** | **`1.732×`** ($\sqrt{3}$) | **`1.732×`** ($\sqrt{3}$) | `27.489×` *(R1: `24.260×`)* |
| **Post-train `S²` Max Norm Err** | `1.19e-07` | **`1.19e-07`** | n/a |
| **Full PTQ `W8A8 INT8` Det Acc (drop)** | `76.73%` (`-12.08 pp`) | **`95.34%` (`-0.73 pp`)** | `88.92%` (`-8.62 pp`) *(R1: `93.90%` / `-3.61`)* |
| **Full PTQ `W8A8 INT8` DoorClr (drop)** | `92.89%` (`+0.47 pp`) | **`98.58%` (`+0.00 pp`)** | `98.58%` (`-0.95 pp`) |
| **Full PTQ `W8A8 INT8` MAE (delta)** | `1.406` (`+0.043t`) | `1.068` (`+0.041t`) | **`0.966`** (`+0.177t`) |
| **Full PTQ `W8A8 INT8` Logit Cosine** | `0.732178` | **`0.995240`** | `0.974958` *(R1: `0.983871`)* |
| **Perturb `noise_0.15` Det / MAE** | `48.39%` / `3.593t` | `55.57%` / **`3.133t`** | **`56.03%`** / `3.233t` |
| **Perturb `noise_0.30` Det / MAE** | `44.53%` / `4.234t` | `44.31%` / `4.110t` | **`50.68%` / `4.087t`** |
| **Perturb `dim_0.5x` Det / MAE** | `55.27%` / `2.921t` | **`63.40%` / `3.244t`** | `55.44%` / `5.060t` |
| **Perturb `bright_1.6x` Det / MAE** | `52.73%` / `2.969t` | `58.52%` / `2.881t` | **`64.23%` / `2.784t`** |
| **Unsupervised OOD AUROC** | **`1.0000`** (`Glial`) | **`1.0000`** (`Glial`) | `0.9982` (`feat`) · `0.0004` (`-mean\|logit\|`) |
| **`K=2×` (`k: 2 → 4`) Det / MAE** | `70.97%` / `1.570t` (`-17.85 pp`) | **`95.97%` / `1.031t` (`-0.10 pp`)** | n/a |
| **`eq_loss` / `fp_loss` (`K=2 → K=4`)** | unregularized | **`0.0015 → 0.0015` / `0.00000 → 0.00000`** | n/a |

---

## 3. Root Causes Uncovered in Round 1 (and Fixed in `S²-V2`)

1. **Unused critical damping (`alpha` bug):** Round 1's `KadanoffS2Stage` stored `self.alpha = 2.2` but hardcoded `damp = exp(-(2 * 0.25 + 0.5) * dt)`. Combined with no `L_eq + L_fp` fixed-point loss, `k_ticks=2` learned a transient trajectory, collapsing **`-17.85 pp`** when doubled to `k_ticks=4`.
2. **Readout-only vs. full-network `W8A8` audit:** The original `quantize_visual_cortex_w8a8` only quantized `feat` and `readout`, hiding **`-12.08 pp`** drift when internal `S²` stages were quantized. `quantize_visual_cortex_w8a8` now runs **full end-to-end `W8A8 INT8` PTQ** across all stages and heads.
3. **Unshared L/R V1 & late-only stereo:** Round 1 duplicated `l_stage0/1` and `r_stage0/1` and waited until global average pooling to fuse stereo eyes, halving filter data efficiency.
4. **Coarse non-overlapping pooling (`4×4`):** Non-overlapping `3×3` patches + `2×2` pools left only `16` spatial cells vs. the CNN's `36` (`6×6`), explaining much of the localization gap.

In **`S²-V2`** (`holofield/vision.py`), fixing all four issues — real `alpha=2.2` damping, shared Siamese L/R V1 (`2B` batched GPU pass), early geometric `s_L × s_R` fusion, overlapping `3×3` factorized directional spin exchange keeping `6×6` resolution, and `0.35 * eq_loss + 0.25 * fp_loss` — closed `83%` of the FP32 accuracy gap, eliminated the `K=2×` collapse (`-0.10 pp` in Round 2, **`+0.08 pp`** after the 3-min burn), and beat the BN-folded CNN by **`+6.42 pp`** under end-to-end `W8A8 INT8`.

---

## 4. Production 3-Minute `S²-V2` RTX 3090 Burn

Command: `PYTHONPATH=. python3 benchmarks/train_phase5a_gpu_vision.py --seconds 180 --batch-size 256 --lr 4e-3` (`5,797` params, `0` norm layers, `0` buried MLPs):

| `t (s)` | Step | Pairs Seen | `pairs/s` | LR | Loss | OOD Det | OOD F1 | Door Color | MAE (tiles) | VRAM | GPU |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `30.0` | `1,818` | `465,408` | `15,510` | `3.75e-03` | `0.2896` | `92.68%` | `91.29%` | `95.26%` | `1.259` | `395M` | `61.9 °C` |
| `60.0` | `3,658` | `936,448` | `15,605` | `3.05e-03` | `0.1986` | `95.09%` | `94.20%` | `97.63%` | `1.074` | `395M` | `66.5 °C` |
| `90.0` | `5,486` | `1,404,416` | `15,601` | `2.10e-03` | `0.1364` | `96.63%` | `96.00%` | `98.10%` | `0.961` | `395M` | `68.0 °C` |
| `120.0` | `7,315` | `1,872,640` | `15,601` | `1.15e-03` | `0.1580` | `96.92%` | `96.33%` | `97.63%` | `0.927` | `395M` | `69.2 °C` |
| `150.0` | `9,144` | `2,340,864` | `15,602` | `4.54e-04` | `0.1164` | `97.22%` | `96.71%` | `98.10%` | `0.909` | `395M` | `69.4 °C` |
| **`180.0`** | **`10,970`** | **`2,808,320`** | **`15,601`** | `2.00e-04` | `0.1163` | **`97.53%`** | **`97.08%`** | **`97.63%`** | **`0.905`** | `395M` | `69.2 °C` |

- **Final `S²-V2` invariants:** `S²` norm err **`1.19e-07`**, activation outlier **`1.732×`**, mean disparity **`0.037`**.
- **Test-time `K=2×` (`k: 2 → 4`):** **`97.53% → 97.61%`** (**`+0.08 pp`**), MAE `0.905 → 0.906t`, `eq: 0.0015 → 0.0014`, `fp: 0.00000 → 0.00000`.
- **Full end-to-end `W8A8 INT8` PTQ:** **`3.93×`** compression, `cos = 0.987904`, **`-1.587 pp`** drop (vs. CNN's `-8.62 pp` at `5K` steps; note `S²-V2` quant error varies slightly with weight scale without QAT).
- **Closed-loop `--pixel-only` smoke:** `OK` (`0` symbolic coordinate reads, `20` ticks).

---

## 5. Math-Freeze Sweep (`alpha` Damping & Light Augmentation)

Script: [`benchmarks/bench_phase5a_s2v2_math_freeze.py`](../benchmarks/bench_phase5a_s2v2_math_freeze.py) (`2,500` steps = `640,000` pairs, `512` fixed unseen OOD rooms, `seed=302642`; `light_aug` = `50%` samples get brightness `[0.65, 1.35]` + Gaussian noise `σ ∈ [0.0, 0.10]`):

| Arm | Clean Det | F1 | DoorClr | MAE (t) | `noise_0.15` | `noise_0.30` | `dim_0.5x` | `bright_1.6x` | `W8A8` Drop | OOD AUROC | `K=2×` Drop |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`S²-V2` `a=2.2` clean** | `92.33%` | `90.89%` | `95.73%` | `1.349` | `54.17%` | `44.46%` | `70.73%` | `62.45%` | `+0.10 pp` | `0.9917` | `-0.05 pp` |
| `S²-V2` `a=1.4` clean | `91.21%` | `89.66%` | `95.26%` | `1.454` | `57.08%` | `45.31%` | `67.48%` | `58.94%` | `-0.63 pp` | `0.7546` | `+0.15 pp` |
| **`S²-V2` `a=2.2` `light_aug`** | **`92.97%`** | **`91.71%`** | **`96.68%`** | `1.364` | **`78.08%`** | `48.56%` | **`76.27%`** | **`81.40%`** | **`-0.20 pp`** | **`1.0000`** | **`+0.05 pp`** |
| `BoringCNN` `light_aug` | **`94.02%`** | **`92.92%`** | **`98.58%`** | **`1.029`** | **`86.06%`** | **`54.10%`** | `74.02%` | **`87.62%`** | `+0.17 pp` | `0.7880` | n/a |

**Freeze Decision:** Lock **`alpha = 2.2`** (`+1.12 pp` clean, `-0.105t` MAE, `+0.24` OOD AUROC over `1.4`). Enable **`light_aug`** in future Phase 5B training runs (`+23.91 pp` on `noise_0.15`, `+18.95 pp` on `bright_1.6x`, `+5.54 pp` on `dim_0.5x`, `+0.64 pp` clean, while keeping `Glial` OOD AUROC `1.0000` where CNN `feat`-norm fell to `0.7880`).

---

## 6. Fused `SM_86` CUDA `S²-BAOAB` Kernel (`0 B` Spills, `2.97×` Speedup)

Files: [`holofield/cuda/s2_baoab_kernel.cu`](../holofield/cuda/s2_baoab_kernel.cu) and [`holofield/s2_cuda.py`](../holofield/s2_cuda.py) (recomputes forward states in registers for exact analytical reverse-mode AD with zero extra activation VRAM).

### `ptxas -v` Audit (`sm_86`, RTX 3090)

| Kernel | Registers | Shared Memory | Spill Stores | Spill Loads |
| :--- | :---: | :---: | :---: | :---: |
| `s2_wk_edef_fwd_kernel` | `31` | `1,024 B` | **`0 B`** | **`0 B`** |
| `s2_wk_edef_bwd_kernel` | `40` | `0 B` | **`0 B`** | **`0 B`** |
| `s2_baoab_tick_fwd_kernel` | `39` | `0 B` | **`0 B`** | **`0 B`** |
| `s2_baoab_tick_bwd_kernel` | `94` | `1,024 B` | **`0 B`** | **`0 B`** |

- **Exactness (`test_p5a_12`):** WK & `BAOAB` forward parity `< 1e-5`, analytical backward parity `< 1e-4` across all 7 inputs (`v_in=0` and `v_in≠0`, including replicate-padded corner/edge WK adjoints), central finite-diff `< 1e-3` (with elementwise subtraction: `s=9.84e-06`, `v=8.84e-06`, `h_ext=1.06e-07`, `ex=1.32e-06`, `bias=3.99e-06`, `g_wk=7.50e-05`), full `BinocularS2VisualCortex` fused-vs.-unfused parity `< 1e-4`.
- **Direct End-to-End Speedup (`B=256`, `300` steps):** Unfused PyTorch **`16,164` pairs/s (`4.75 s`)** → **Fused `SM_86` CUDA `48,005` pairs/s (`1.60 s`) — `2.97×` faster!**

### Rematch With Fused `SM_86` Kernel (`5,000` Steps & `45 s` Wall-Clock)

| Metric | Unfused `S²-V2` | **Fused `SM_86` `S²-V2` (`5,797p`)** | `Boring CNN` (`5,855p`) |
| :--- | :---: | :---: | :---: |
| **`[A]` Matched-Data (`1.28M`) Time / Rate** | `82.61 s` (`15,495`/s) | **`30.07 s` (`42,571`/s, `2.75×`)** | **`12.47 s` (`102,642`/s)** |
| **`[A]` Matched-Data Det / F1 / MAE** | `96.07%` / `95.34%` / `1.027t` | **`96.39%` / `95.71%` / `1.009t`** | **`97.68%` / `97.24%` / `0.781t`** |
| **`[B]` Wall-Clock (`45 s`) Steps / Pairs** | `2,730` (`699K`) | **`7,567` (`1.94M`, `2.77×`)** | **`18,048` (`4.62M`)** |
| **`[B]` Wall-Clock Det / DoorClr / MAE** | `93.85%` / `96.68%` / `1.378t` | **`96.70%` / `98.58%` / `0.953t`** | **`98.61%` / `99.05%` / `0.682t`** |
| **Activation Outlier (`max\|x\| / rms`)** | **`1.732×`** | **`1.732×`** | `31.020×` |
| **Full PTQ `W8A8 INT8` Det Acc (drop)** | `95.34%` (`-0.73 pp`) | **`96.31%` (`-0.07 pp`)** | `90.41%` (`-7.28 pp`) |
| **Full PTQ `W8A8 INT8` Logit Cosine** | `0.995240` | **`0.996086`** | `0.979438` |
| **Perturb `noise_0.15` / `dim_0.5x` / `bright_1.6x`** | `55.6%` / `63.4%` / `58.5%` | **`60.2%` / `63.3%` / `61.8%`** | `56.3%` / `50.4%` / `60.7%` |
| **`K=2×` (`k: 2 → 4`) Det / MAE** | `95.97%` / `1.031t` | **`96.24%` / `1.007t` (`-0.15 pp`)** | n/a |
| **Unsupervised OOD AUROC** | `1.0000` (`Glial`) | `0.7491` (`Glial`)* | `0.9989` (`feat`) · `0.0008` (`margin`) |

*\*Honest variance note:* While `Glial` OOD AUROC hit `1.0000` in Round 1, Round 2 unfused, and `light_aug`, this un-augmented fused run scored `0.7491` on the single scalar mean `Glial` tension — demonstrating that per-stage/multi-moment `Glial` scoring or `light_aug` is preferable to trusting a single un-calibrated clean mean across all seeds.

**Bottom line:** Fusing the inner `S²-BAOAB` + `WK` + `Glial` tick eliminated **`~63%`** of training wall time (`6.6× → 2.4×` gap vs. cuDNN `Conv+BN+ReLU`) with **`0 B` spills**, exact analytical gradients, **`+5.90 pp` `W8A8 INT8` advantage over CNN**, and **`17.9×` tighter activation bounds** — ready to scale to higher-res / 3D `NVIDIA/warp` vision in Phase 5B.

---

## Round 3 (Sprint B & C): `S²-V2.1` (`BC3HW`, `5,656`p) Leak-Free Fair Rematch & Real 4-Room Sim-to-Live

Sprint B & C eliminated every fairness and sim-to-live gap flagged by our dual critic audits:
- **Native `BC3HW` fused `SM_86` kernel** (`0 B` spills, `baoab_bwd` `94 → 80` regs, shared-memory reductions for `d_aniso`/`d_bias`): **`58,172` stereo pairs/s** (`3.60×` vs unfused `16,164`/s; **`2.05×`** behind cuDNN `Conv+BN+ReLU`).
- **True-occluded synthetic-vs-real parity:** distinct RGB palette (`≥ 0.25` pairwise separation across all class/lock/partner/gate/wall pairs except architectural `gate_open`/`wall`), randomized vertical-wall distractor `gate` circles in `generate_gpu_binocular_batch`, `door_locked_head` & `switch_locked_head`, antipodal `[mean, amax, -amin]` readout, and unburied `1×1` vMF spatial softmax `loc_head`.
- **Disjoint 3-seed leak-free protocol:** `calib_seed=235982`, `val_seed=258202`, `test_seed=302642`; static CNN PTQ scales and all 4 OOD `mu_calib` baselines fit strictly on `calib_seed`.
- **Transparency note:** In the Round 3 rematch command below (`--steps 5000 --wall-seconds 45 --aug`), `S²-V2.1` trained with `--aug` (gain `[0.75, 1.30]` + 50% `σ=0.05` noise) and two extra lock-state heads (`door_locked`, `switch_locked`), while `BoringBinocularCNN` trained cleanly without `--aug` or lock heads; perturbation robustness reflects that augmentation advantage alongside the architecture.

### 1. Leak-Free Round 3 Table (`512` test rooms, `test_seed=302642`, `calib_seed=235982`)

| Metric | `S²-V2.1` (`5,656`p, `--aug`) | `Boring CNN` (`5,855`p, clean) |
| :--- | ---: | ---: |
| `[A]` Matched-Data Det Acc (`5,000` steps) | `93.58%` | **`99.10%`** |
| `[A]` Matched-Data F1 | `86.21%` | **`98.11%`** |
| `[A]` Matched-Data Door Color Acc *(incl. unlocked)* | `84.21%` | **`87.37%`** |
| `[A]` Matched-Data Bearing MAE (tiles) | `0.799` | **`0.741`** |
| `[A]` Train Time / Throughput | `22.33 s` (`57,322`/s) | **`10.89 s` (`117,541`/s)** |
| `[B]` Wall-Clock (`45 s`) Steps / Det / F1 / MAE | `10,091` / `97.71%` / `95.20%` / `0.654t` | **`20,661` / `99.54%` / `99.04%` / `0.619t`** |
| Real 4-Room (`256` frames, 5K steps) Det / F1 | `87.50%` / `87.92%` | **`96.83%` / `97.04%`** |
| Real 4-Room (`256` frames, 5K steps) Partner-A / B | `63.95%` / `93.83%` | **`100.00%` / `98.77%`** |
| Real 4-Room (`256` frames, 5K steps) Bearing MAE | **`1.266t`** | `1.476t` |
| Activation Outlier `max/rms` | **`1.732×` (`√3`)** | `40.975×` |
| Post-train `S²` norm err / CNN BN-fold err | **`1.79e-07`** | `2.48e-05` |
| PTQ `W8A8` Per-Tensor Det (drop / cos) | **`93.58%` (`+0.00 pp`, `0.995298`)** | `96.53%` (`-2.56 pp`, `0.966247`) |
| PTQ `W8A8` Per-Ch + INT32b + Static (drop / cos) | `n/a` (0-calib needed) | **`97.95%` (`-1.15 pp`, `0.981806`)** |
| Perturb `noise_0.15` Det / MAE | **`61.30%` / `1.943t`** | `37.06%` / `2.487t` |
| Perturb `noise_0.30` Det / MAE | **`35.84%` / `3.433t`** | `27.27%` / `3.526t` |
| Perturb `dim_0.5x` Det / MAE | **`88.79%` / `1.204t`** | `87.67%` / `2.190t` |
| Perturb `bright_1.6x` Det / MAE | **`89.60%` / `1.182t`** | `80.96%` / `1.872t` |
| OOD AUROC 2-sided `\|x - mu_cal\|` (primary) | `Glial 0.6980` | **`FeatN 0.8601`** |
| OOD AUROC 2-sided `\|x - mu_cal\|` (secondary) | **`Glial+WK 1.0000`** | `\|logit\| 0.9894` |
| `S²` `K=2×` (`k: 2 → 4`) Det / MAE / `eq_loss` | **`93.75%` (`+0.17 pp`) / `0.794t` / `0.0058 → 0.0054`** | `n/a` |

### 2. Production `120 s` `S²-V2.1` Burn (`vision_s2v21_rtx3090.pt`, deployed live)

- **Throughput / Memory:** `27,269` steps (`6,980,864` stereo pairs) at **`58,172` pairs/s**, **`99 MiB` VRAM**, `69.25 °C`.
- **Disjoint Synthetic `test_seed=302642`:** **`98.90%` Det Acc**, **`97.71%` F1**, **`0.542t` MAE**, **`99.47%` DoorLock**, **`100.00%` SwLock**, `S²` norm err `1.79e-07`, `K=2×` `98.85%`, uncalibrated `W8A8` `3.92×` (`cos=0.9482`, `-1.709 pp`).
- **Real-World 4-Room Sim-to-Live (`256` `render_binocular_eye_views` frames):**
  - Det Acc jumped from **`68.46%` (pre-fix)** → **`88.28%` (before gate/east-door fix)** → **`96.24%`** (`F1=96.45%`, **`MAE=0.886t`**).
  - Partner-A (teal) recall: **`0% → 97.67%`** (`n=86`); Partner-B (orchid) recall: **`97.53%`** (`n=81`).
  - DoorColor on **locked** doors (`n=190`): **`98.42%`** *(unlocked doors share one `RGB_DOOR_UNLOCKED` hue, yielding `51.56%` chance on `n=64` → `86.61%` pooled; `train_phase5a_gpu_vision.py` now masks `door_color` loss & metric strictly by `door_present & door_locked`)*.
  - DoorLock acc: **`97.64%`** (`n=254`); SwLock acc: **`97.81%`** (`n=137`).

**Key takeaway:** Under fair per-channel PTQ (`-1.15 pp`), standard `Conv+BN+ReLU` still wins raw FP32 sample efficiency (`99.10%` vs `93.58%` at `5K` steps) and throughput (`2.05×`), while `S²-V2.1` delivers a hard **`1.732×` (`√3`)** outlier ceiling (**`23.7×` tighter** than CNN's `40.975×`), **exact `+0.00 pp` uncalibrated per-tensor `W8A8`**, positive **`K=2×` depth scaling (`+0.17 pp`)**, **`1.0000` two-sided `Glial+WK` OOD AUROC**, lower real-world bearing MAE (`1.266t` vs `1.476t` at 5K steps; `0.886t` at 120s), and **`96.24%` real 4-room sim-to-live** in `99 MiB` VRAM with zero norms and zero buried MLPs.

---

## Round 4 (`S²-V2.2`): Bare-Metal `SM_86` Stage Mono-Kernel, Static `CUDA Graph`, `dt` & Mean-Field Sweep

To close the `2.05×` throughput gap transparently, we added:
1. **Wave-propagation & sampling-interval (`dt`) sweep** ([`benchmarks/bench_phase5a_s2_wave_dt_sweep.py`](../benchmarks/bench_phase5a_s2_wave_dt_sweep.py), `2,500` steps, `B=256`, clean):
   - **`dt=0.18, alpha=2.0, k_ticks=1, mean_field=True` (`+42` params)** beat `baseline` (`dt=0.10, k=2`) on every metric with **half the physics ticks**: Synth Det **`90.80% → 93.65%`** (`MAE 1.067 → 0.871t`), Real 4-room Det **`78.96% → 87.40%`** (`MAE 1.927 → 1.587t`), `K=1 → K=2 → K=4`: **`93.65% → 93.53% → 93.21%`**, `S²` norm err `1.79e-07`, `58.1K → 63.1K` pairs/s.
   - Alternating dilation (`dil=1/2`) alone lifted `baseline` (`+0.26 pp` synth, `+1.26 pp` real, `58.1K → 60.5K`/s) with `0` extra params; adding global mean-field (`+42`p) drove the biggest jump (`+2.27 pp` synth, `+6.50 pp` real at `k=2`).
2. **Bare-metal `SM_86` Stage Mono-Kernel** ([`holofield/cuda/s2_baoab_kernel.cu`](../holofield/cuda/s2_baoab_kernel.cu)): `7/7` kernels compile with **`0 B` spill stores / `0 B` spill loads** (`s2_stage_mono_fwd_kernel`: `64` regs, `23,996 B` SMEM; `s2_ex_dw_pw_wk_bwd_kernel`: `52` regs; `s2_baoab_tick_ps_bwd_kernel`: `90` regs). Strict IEEE FP32 (no TF32) parity in `test_p5a_13`: fwd `< 1e-5`, single-launch `no_grad()` infer `< 1e-6`, bwd **`1.3e-7` to `3.8e-6`** across all 6 tensors, central FD `< 1e-3`.
3. **Static `CUDA Graph` capture** ([`holofield/s2_cuda.py`](../holofield/s2_cuda.py), `CUDAGraphTrainer` & `capture_cuda_graph_infer`) applied fairly to **both** `S²-V2.2` and `BoringBinocularCNN` (with a capture-safe static masked `_cnn_loss_fn`).

### Fully Symmetric Clean Round 4 Table (`5,000` steps & `30 s` wall-clock, `test_seed=302642`, ZERO augmentation asymmetry)

| Arm | Params | Train/s | VRAM | SynthDet | SynthMAE | RealDet | RealMAE | Outlier | `W8A8` PT (Δ) | `K=2×` (Δ) | OOD `sec` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `S²-V2.1 (Eager)` | `5,656` | `58,478` | `131M` | `96.58%` | `0.791t` | `91.46%` | `1.325t` | **`1.73×`** | `84.67%` (`-11.91`) | `96.66%` (`+0.07`) | **`1.0000`** |
| `S²-V2.2 Mono (Eager)` | `5,698` | `67,127` | `114M` | `96.41%` | `0.708t` | `91.41%` | `1.316t` | **`1.73×`** | `82.74%` (`-13.67`) | `96.41%` (`+0.00`) | **`1.0000`** |
| **`S²-V2.2 Mono+Graph`** | **`5,698`** | **`86,899`** | `106M` | `96.85%` | **`0.701t`** | `92.48%` | **`1.198t`** | **`1.73×`** | `89.58%` (`-7.28`) | **`97.14%` (`+0.29`)** | **`1.0000`** |
| `CNN (Eager)` | `5,855` | `118,649` | `73M` | `99.07%` | `0.727t` | **`97.75%`** | `1.355t` | `34.13×` | `96.07%` (`-3.00`) | n/a | `0.9927` |
| **`CNN (Graph)`** | `5,855` | **`194,743`** | **`73M`** | **`99.15%`** | `0.722t` | `97.31%` | `1.358t` | `48.55×` | **`98.58%` (`-0.56`)** | n/a | `0.9659` |

*Fair `CNN (Graph)` per-channel + INT32-bias + static PTQ:* `98.14%` (`-1.00 pp`, `cos=0.984464`).

### Wall-Clock (`30 s`) & Inference Latency

| Arm | `30 s` Steps | `30 s` Pairs/s | `30 s` SynthDet | `30 s` RealDet | Infer `B=1` (µs/pair) | Infer `B=256` (µs/pair) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `S²-V2.1 (Eager)` | `6,795` | `57,978` | `97.80%` | `94.09%` | `792.7` (`1,261`/s) | `3.20` (`312.9K`/s) |
| `S²-V2.2 Mono (Eager)` | `7,814` | `66,677` | `97.83%` | `93.99%` | `640.6` (`1,561`/s) | `2.72` (`367.4K`/s) |
| **`S²-V2.2 Mono+Graph`** | `10,124` | `86,356` | **`98.71%`** | `93.70%` | **`259.8` (`3,850`/s)** | `2.30` (`434.8K`/s) |
| `CNN (Eager)` | `14,093` | `120,257` | `99.32%` | **`98.49%`** | `110.8` (`9,024`/s) | `0.57` (`1.75M`/s) |
| **`CNN (Graph)`** | **`22,695`** | **`193,620`** | **`99.44%`** | `96.92%` | **`58.4` (`17,128`/s)** | **`0.52` (`1.94M`/s)** |

**Honest takeaway:** Mono-kernel + CUDA Graph pushed `S²` from `16.2K` (unfused) → **`86.9K` pairs/s (`5.38×` total speedup)** and **`3.05×` faster `B=1` inference**, while **beating CNN on both synthetic MAE (`0.701t` vs `0.722t`) and real 4-room MAE (`1.198t` vs `1.358t`)**, hard outlier ceiling (**`1.73×` vs `48.55×`, `28×` tighter**), `Glial+WK` OOD AUROC (**`1.0000` vs `0.9659`**), and **`K=2×` (`+0.29 pp`)**. When CNN also gets CUDA Graph, CNN leads raw throughput **`2.24×`** (`194.7K` vs `86.9K`/s) and—unexpectedly—beat clean `S²-V2.2` on uncalibrated per-tensor `W8A8` (`-0.56 pp` vs `-7.28 pp`, contrasting with Round 3's `--aug` `S²-V2.1` `+0.00 pp`). That flags `S²-V2.2` clean per-tensor PTQ sensitivity (likely `proj0/1/2` dynamic range without `--aug` or `dt=0.18` `w_global`) as the next focused experiment before deploying `S²-V2.2` to the live marmosets!

---

## Round 5 — `S²-V2.3` `SM_86` `0 B` Stack/Spill SASS Purge, Full-Cortex Megakernel & Gauge-Folded `W8A8` (`v2.8.0`)

Rewrote `holofield/cuda/s2_baoab_kernel.cu` (`libholofield_s2_v23_sm86.so`) and `holofield/cuda/su2_cayley_kernel.cu` (`libholofield_v23_sm86.so`) to eliminate hidden local-memory stack frames (`__sincosf`, templated `s2_stage_mono_fwd_tmpl<4,12,12>` / `<5,6,6>` at `BLOCK=192`, `HW_PAD=HW|1`, warp-parallel `s_mean` via `__shfl_xor_sync`, SMEM-only generic fallback) and added **`s2_cortex_infer_mega_kernel`** (`121` regs, `43,664 B` SMEM, **`0 B` stack, `0 B` spills** — entire `BinocularS2VisualCortex` `eval()` forward in **1 CUDA launch**; exact parity across all 4 `(mf, dil)` modes: `logits_err=0.00e+00`, `dc_err=0.00e+00`, `bearing_err<=1.03e-07`, `disp_err<=1.12e-08`, `gl_err<=2.38e-07`, `wk_err<=2.98e-08`).

**`ptxas -v` audit (`SM_86`):** `S²` `16/16` kernels **`0 B` spill / `0 B` stack** (`all_zero_spill=True, all_zero_stack=True`); `SU(2)` `5/5` kernels **`0 B` spill / `0 B` stack** (`zero_spill=True, zero_stack=True`).

### Matched-Data (`5,000` steps, `B=256`, clean, `test_seed=302642`)

| Arm | Params | Train pairs/s | VRAM | SynthDet | MAE | RealDet | RealMAE | Outlier | `W8_PT` (`Δ`) | `K=2×` (`Δ`) | `OOD_sec` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `S²-V2.1 (Eager)` | `5,656` | `57,331` | `131M` | `96.00%` | `0.750t` | `89.75%` | `1.299t` | **`1.73×`** | `90.48%` (`-5.52`) | `96.12%` (`+0.12`) | **`1.0000`** |
| `S²-V2.2 Mono (Eager)` | `5,698` | `65,686` | `114M` | `96.95%` | **`0.698t`** | `90.92%` | **`1.223t`** | **`1.73×`** | `93.43%` (`-3.52`) | `96.88%` (`-0.07`) | **`1.0000`** |
| `S²-V2.2 Mono+Graph` | `5,698` | `89,428` | `106M` | `96.46%` | `0.762t` | `91.06%` | `1.361t` | **`1.73×`** | `83.86%` (`-12.60`) | `96.68%` (`+0.22`) | **`1.0000`** |
| `CNN (Eager)` | `5,855` | `119,096` | `73M` | `99.17%` | `0.737t` | **`97.41%`** | `1.406t` | `33.14×` | `95.65%` (`-3.52`) | n/a | `0.9608` |
| `CNN (Graph)` | `5,855` | **`195,954`** | **`73M`** | **`99.34%`** | `0.709t` | `97.12%` | `1.326t` | `36.95×` | **`98.61%` (`-0.73`)** | n/a | `0.9824` |

*Fair `CNN (Graph)` per-channel + INT32-bias + static PTQ:* `93.41%` (`-5.93 pp`, `cos=0.907954`).

### Wall-Clock (`25 s`) & Full-Cortex Inference Latency

| Arm | `25 s` Steps | `25 s` Pairs/s | `25 s` SynthDet | `25 s` RealDet | Infer `B=1` (µs/pair) | Infer `B=256` (µs/pair) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `S²-V2.1 (Eager)` | `5,733` | `58,704` | `98.66%` | `95.65%` | `792.3` (`1,262`/s) | `3.16` (`316.7K`/s) |
| `S²-V2.2 Mono (Eager)` | `6,515` | `66,710` | `97.78%` | `93.31%` | `633.8` (`1,578`/s) | `2.53` (`396.0K`/s) |
| `S²-V2.2 Mono+Graph` | `8,598` | `88,001` | `97.85%` | `92.92%` | `249.9` (`4,002`/s) | `2.10` (`475.2K`/s) |
| `CNN (Eager)` | `11,614` | `118,920` | `99.37%` | `96.97%` | `109.8` (`9,105`/s) | `0.57` (`1.76M`/s) |
| `CNN (Graph)` | **`18,964`** | **`194,140`** | **`99.51%`** | **`98.05%`** | `58.7` (`17,026`/s) | `0.52` (`1.93M`/s) |
| **`S²-V2.3 Megakernel`** | — | — | — | — | **`47.4` (`21,095`/s)** | **`0.43` (`2.34M`/s)** |

**First win over graphed CNN on BOTH inference metrics:** `S²-V2.3 Megakernel` runs **`1.24×` faster than `CNN (Graph)` at `B=1`** (`47.4` vs `58.7 µs`, `16.7×` faster than `S²-V2.1`) and **`1.21×` faster at `B=256`** (`2.34M` vs `1.93M` pairs/s, `7.4×` faster than `S²-V2.1`), while holding `1.73×` outlier ceiling and `1.0000` `Glial+WK` OOD AUROC!

### `120 s` `S²-V2.3` Burn (`--mono --cuda-graph --mean-field --dt 0.18 --alpha 2.0 --k-ticks 1 --aug`)

- `40,371` steps, **`10,334,976` stereo pairs** (`86,124`/s, `97 MiB` VRAM, `69.5 °C`).
- **Disjoint Synth Test (`test_seed=302642`):** **`98.85%`** Det, **`97.60%`** F1, **`0.603t`** MAE, `99.30%` DoorColor, `99.47%` DoorLock, **`100.00%`** SwitchLock, **`K=2×`: `98.95%` (`+0.10 pp`)**, `eq: 0.0055 -> 0.0052`, **`S²` norm err `1.79e-07`**, outlier **`1.732×`**.
- **Gauge-Folded `W8A8 INT8`:** **`3.91×` compress | `cos=0.996635` | `drop=-0.073 pp`** (`57×` tighter than un-folded `S²-V2.2`'s `-4.175 pp`!).
- **Real 4-Room Sim-to-Live (`256` frames):** `Partner-A=98.84%`, `Partner-B=97.53%`, `DoorColor=98.95%`, `DoorLock=96.46%`, `SwLock=99.27%`, `MAE=1.048t`, **`Det=95.21%`**.
- **Promotion Gate Result:** `W8A8` (`-0.073 > -1.0 pp`), `Partner-A` (`98.84% >= 95%`), and `DoorLock` (`96.46% >= 95%`) all **PASS**; `real_det` (`95.21%` vs `>= 96.0%`) missed by **`-0.79 pp`**, so **`S²-V2.1` (`96.24%` real_det) stays live** while `S²-V2.3` weights are saved at `.holofield_state/live/vision_s2v23_rtx3090.pt`. Clean (un-augmented) PTQ sensitivity on `S²-V2.2 Mono+Graph` (`-12.60 pp` even after triplet folding) also remains transparently flagged as a real advantage for `CNN (Graph)` clean per-tensor PTQ (`-0.73 pp`).

---

## Round 6 (`S²-V2.4`, `v2.9.0` Phase 0) — Clean `W8A8` Solved (`P1`/`P2`/`T2`), `3×` Fused `s2_stage_mono_bwd_tmpl`, & Live Promotion

### 1. Root Cause & Fix of Clean `S²` `W8A8` Drop (`-12.60 pp` → **`+0.229 pp` 5-seed mean!**)
A 38-site Leave-One-Out ablation isolated **`>92%`** of the clean `S²` per-tensor `W8A8` drop to **`in_rgb = _q_sym_int8(eyes_cat)`**: uncentered `[0, 1]` quantization wastes `[-127, -1]`, colliding `RGB_OCCLUDED = (0.025, 0.035, 0.060)` and `RGB_OOB = (0.020, 0.030, 0.050)` onto the exact same `(R, G)` INT8 bins and amplifying `1,610×` through the `1/||z||₂` `S²` projective singularity on blank patches (propagating `93.9%` via `amax`/`-amin`).
- **Fix `P1` (`0` params, `0` calib, `0` retraining):** Pad RGB with `0.0` first, shift by `-0.5` into `[-0.5, +0.5]` (`scale = 0.5/127`, halving RGB step!), absorb `+0.5 * sum(W0)` into `proj0.bias` (exact in FP32).
- **Fix `P2` (`0` params):** Data-free bi-level Sinkhorn Cross-Layer Equalization (`CLE`, Nagel et al. *ICCV* 2019) on `(proj2_dw, proj2_pw)` and `(ex_dw, ex_pw)` + separated dynamic `INT8` quantization for small-norm `stereo_vec`.
- **Fix `T2` (`0` params, graph-safe):** Optional `use_boundary_ste=True` straight-through projection on input/weights/boundary spins (zero changes inside `s2_stage_mono_fwd_tmpl`).
- **Kernel & Trainer Speedups:** Implemented templated fused backward **`s2_stage_mono_bwd_tmpl<TC,TH,TW,USE_MF>`** (`20/20` kernels **`0 B` spill / `0 B` stack**, `16/16` parity `worst_rel=4.26e-07`, eliminating 32-way/576-way serialized intra-warp `atomicAdd`s: Stage-0 `(4,12,12)` **`253.9 → 83.4 µs` (`3.05×` faster)**, Stage-1/2 `(5,6,6)` **`84.8 → 32.6 µs` (`2.60×` faster)**) + `batch_fn` inside `CUDAGraphTrainer` + `AdamW(fused=True, capturable=True)` + skipping `F.pad` `s0_diff_sq` during `train()`.

### 2. Clean 5-Seed `W8A8` & Throughput (`LOCKED_EVAL_SEEDS_10[:5]`, `5,000` steps, `B=256`, `0` aug)

| Arm (`SM_86`, RTX 3090) | Mean Train/s | FP32 Det | `P1` `W8A8` Drop Mean (Worst) | Uncentered Stock Drop Mean (Worst) |
| :--- | ---: | ---: | ---: | ---: |
| `S²-V2.2 Mono+Graph` *(prev Round 5)* | `89,428`/s | `96.46%` | n/a | `-12.60 pp` *(5-seed prev `-7.87` / `-17.43`)* |
| **`S²-V2.4 Mono+Graph` (`No-STE`, `P1+P2`)** | **`118,216`/s** (`+32.2%`) | **`97.39%`** | **`-0.254 pp` (`-0.66 pp`)** | `-4.048 pp` (`-7.06 pp`) |
| **`S²-V2.4 Mono+Graph+STE` (`P1+P2+T2`)** | `95,861`/s | `96.93%` | **`+0.229 pp` (`+0.05 pp`!)** | `-6.450 pp` (`-9.64 pp`) |
| `CNN (Graph, batch_fn + fused AdamW)` | **`237,080`/s** (`2.01×` vs `No-STE`) | — | *(Round 5 clean PT: `-0.73 pp`, PC: `-5.93 pp`)* | — |

### 3. Production `120 s` `S²-V2.4` Burn (`vision_s2v24_rtx3090.pt`, **4/4 Gates PASSED → PROMOTED LIVE**)
- **Throughput / Memory:** `43,761` steps, **`11,202,816` stereo pairs** (`93,356`/s w/ `STE(T2)` + `--aug`, **`88 MiB` VRAM**, `69.03 °C`).
- **Disjoint Synth Test (`test_seed=302642`):** **`99.00%`** Det, **`97.92%`** F1, **`0.503t`** MAE, `99.30%` DoorColor, `99.47%` DoorLock, `99.19%` SwLock, `K=2×` `98.88%` (`MAE=0.518t`, `eq: 0.0043 -> 0.0042`), **`S²` norm err `1.79e-07`**, outlier **`1.732×`**.
- **Full `W8A8 INT8` (`P1+P2+T2`):** **`3.91×` compress | `cos=0.996762` | `drop=+0.049 pp`**.
- **Real 4-Room Sim-to-Live (`256` frames):** **`Det=97.12%` (`+0.88 pp` over live `S²-V2.1`!)**, **`F1=97.33%`**, **`MAE=0.784t` (`-0.102t` tighter!)**, **`Partner-A=96.51%`**, **`Partner-B=95.06%`**, **`DoorColor=98.95%`**, **`DoorLock=97.24%`**, **`SwLock=100.00%`**.
- **Promotion Gate Verdict:** `real_det` (`97.12% >= 96.0%`), `W8A8` (`+0.049 >= -1.0 pp`), `Partner-A` (`96.51% >= 95%`), and `DoorLock` (`97.24% >= 95%`) **ALL PASS → `S²-V2.4` promoted to the live Observatory (`v2.9.0`, no `--llm-url`)!**
