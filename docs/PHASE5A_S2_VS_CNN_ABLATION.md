<!-- Copyright 2026 Vibin6up | Licensed under the Apache License, Version 2.0 -->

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
