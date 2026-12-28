# Copyright 2026 Vibin6up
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
"""Phase 5A Rematch: Production S^2-V2 (holofield.vision.BinocularS2VisualCortex)
vs. BoringBinocularCNN (Conv2d + BatchNorm2d + ReLU, 5,855 params).

Tests the fixed production S^2-V2 directly against a matched-parameter standard CNN:
  1. Real critical damping: uses self.alpha = 2.2 (not hardcoded 0.25).
  2. Shared Siamese L/R V1 weights (single batched 2B GPU pass) + early stereo fusion.
  3. Overlapping 3x3 directional spin exchange (depthwise+pointwise) keeping 6x6 spatial grid.
  4. D'Alembert equilibrium (L_eq) + fixed-point (L_fp) regularizers during training.
"""

from __future__ import annotations

import argparse
import math
import time
from typing import Dict, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from benchmarks.bench_phase5a_s2_vs_cnn_ab import (
    BoringBinocularCNN,
    auroc_mann_whitney,
    compute_loss,
    compute_metrics,
    outlier_ratio,
    train_model,
)
from holofield.vision import BinocularS2VisualCortex, generate_gpu_binocular_batch


def train_s2v2(
    model: BinocularS2VisualCortex,
    dev: torch.device,
    *,
    batch_size: int,
    lr: float,
    seed: int,
    max_steps: int | None = None,
    max_seconds: float | None = None,
    eq_w: float = 0.35,
    fp_w: float = 0.25,
    label: str = "",
) -> Tuple[int, float, float]:
    """Train S2-V2 with task loss + D'Alembert eq_loss + fixed-point fp_loss."""
    assert (max_steps is not None) ^ (max_seconds is not None)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    min_lr = 0.05 * lr
    gen = torch.Generator(device=dev).manual_seed(seed + 11)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    step = 0
    last_loss = 0.0
    last_eq = 0.0
    last_fp = 0.0
    while True:
        elapsed = time.perf_counter() - t0
        if max_steps is not None and step >= max_steps:
            break
        if max_seconds is not None and elapsed >= max_seconds and step > 0:
            break
        step += 1
        prog = (step - 1) / float(max(1, max_steps)) if max_steps is not None else min(1.0, elapsed / max(1e-6, max_seconds or 1.0))
        lr_now = min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        model.train()
        el, er, gt_p, gt_off, gt_db, gt_dm = generate_gpu_binocular_batch(batch_size, dev, gen)
        out = model(el, er)
        task_loss = compute_loss(out, gt_p, gt_off, gt_db, gt_dm)
        eq_loss = out["eq_loss"]  # type: ignore[assignment]
        fp_loss = out["fp_loss"]  # type: ignore[assignment]
        loss = task_loss + eq_w * eq_loss + fp_w * fp_loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss in {label} at step {step}: {loss}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        last_loss = float(task_loss.item())
        last_eq = float(eq_loss.item())
        last_fp = float(fp_loss.item())
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    dt = time.perf_counter() - t0
    pps = (step * batch_size) / max(dt, 1e-6)
    print(
        f"  [{label}] steps={step:,d} pairs={step*batch_size:,d} time={dt:.2f}s ({pps:,.0f} pairs/s) "
        f"task_loss={last_loss:.4f} eq={last_eq:.4f} fp={last_fp:.5f}",
        flush=True,
    )
    return step, dt, pps


def _cos(a: Tensor, b: Tensor) -> float:
    return float(((a * b).sum(dim=-1) / (a.norm(dim=-1) * b.norm(dim=-1)).clamp_min(1e-12)).mean().item())


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5A Rematch: Fixed S^2-V2 vs Boring CNN")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--wall-seconds", type=float, default=45.0)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=4.0e-3)
    parser.add_argument("--seed", type=int, default=202651)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    steps = 150 if args.quick else int(args.steps)
    wall_s = 3.0 if args.quick else float(args.wall_seconds)
    B = 64 if args.quick else int(args.batch_size)
    eval_B = 128 if args.quick else 512
    eval_seed = int(args.seed) + 99991
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Sanity assertions: zero norm layers & matched parameter budget
    s2_check = BinocularS2VisualCortex(c0=4, c1=5, k_ticks=2, seed=args.seed)
    cnn_check = BoringBinocularCNN(seed=args.seed)
    for mod in s2_check.modules():
        assert not isinstance(mod, (nn.LayerNorm, nn.BatchNorm1d, nn.BatchNorm2d, nn.GroupNorm)), f"Forbidden norm: {mod}"
    p_s2 = sum(p.numel() for p in s2_check.parameters())
    p_cnn = sum(p.numel() for p in cnn_check.parameters())
    assert p_s2 <= p_cnn + 50 and abs(p_s2 - p_cnn) <= 80, f"Param mismatch: S2-V2={p_s2} vs CNN={p_cnn}"

    # Verify unit-sphere norm invariant across all 3 S^2 stages before training
    with torch.no_grad():
        el_t = torch.rand((2, 24, 24, 3))
        er_t = torch.rand((2, 24, 24, 3))
        o_t = s2_check(el_t, er_t)
        norm_errs = [float((h.norm(dim=-1) - 1.0).abs().max().item()) for h in o_t["hiddens"]]  # type: ignore[union-attr]
        assert max(norm_errs) < 1e-5, f"S^2 norm invariant violated: {norm_errs}"

    print("=== Phase 5A Rematch: Production S^2-V2 vs Boring Conv+BN+ReLU CNN ===")
    print(
        f"Device: {dev} | Params: S^2-V2={p_s2:,d} vs CNN={p_cnn:,d} (delta={p_s2-p_cnn:+d}) | "
        f"Init S^2 norm errs={[round(e, 8) for e in norm_errs]} | Batch: {B} | LR: {args.lr:.2e}->{0.05*args.lr:.2e}"
    )
    print(f"Regime A: {steps:,d} identical steps ({steps*B:,d} pairs) | Regime B: {wall_s:.1f}s wall-clock each")

    # Regime A: Matched data / steps
    print("\n--- Training Regime A (Matched Data / Steps) ---")
    s2_a = BinocularS2VisualCortex(c0=4, c1=5, k_ticks=2, seed=args.seed).to(dev)
    _, s2_a_t, s2_a_pps = train_s2v2(s2_a, dev, batch_size=B, lr=args.lr, seed=args.seed, max_steps=steps, label="S2V2-Data")

    cnn_a = BoringBinocularCNN(seed=args.seed).to(dev)
    _, cnn_a_t, cnn_a_pps = train_model(cnn_a, dev, batch_size=B, lr=args.lr, seed=args.seed, max_steps=steps, label="CNN-Data")

    # Regime B: Matched wall-clock
    print("\n--- Training Regime B (Matched Wall-Clock) ---")
    s2_b = BinocularS2VisualCortex(c0=4, c1=5, k_ticks=2, seed=args.seed).to(dev)
    s2_b_steps, _, _ = train_s2v2(s2_b, dev, batch_size=B, lr=args.lr, seed=args.seed, max_seconds=wall_s, label="S2V2-Wall")

    cnn_b = BoringBinocularCNN(seed=args.seed).to(dev)
    cnn_b_steps, _, _ = train_model(cnn_b, dev, batch_size=B, lr=args.lr, seed=args.seed, max_seconds=wall_s, label="CNN-Wall")

    # Fixed unseen OOD eval batch & corrupted OOD batch (identical seeds to Round 1)
    eval_gen = torch.Generator(device=dev).manual_seed(eval_seed)
    el, er, gt_p, gt_off, gt_db, gt_dm = generate_gpu_binocular_batch(eval_B, dev, eval_gen)

    ood_gen = torch.Generator(device=dev).manual_seed(eval_seed + 777)
    el_ood_base, er_ood_base, *_ = generate_gpu_binocular_batch(eval_B, dev, ood_gen)
    el_ood = (el_ood_base[..., [2, 0, 1]] + 0.35 * torch.randn(el_ood_base.shape, generator=ood_gen, device=dev)).clamp(0.0, 1.0)
    er_ood = (er_ood_base[..., [2, 0, 1]] + 0.35 * torch.randn(er_ood_base.shape, generator=ood_gen, device=dev)).clamp(0.0, 1.0)

    s2_a.eval()
    cnn_a.eval()
    s2_b.eval()
    cnn_b.eval()

    with torch.no_grad():
        # Regime A clean eval
        out_s2_a = s2_a(el, er)
        out_cnn_a = cnn_a(el, er)
        m_s2_a = compute_metrics(out_s2_a["logits"], out_s2_a["bearing_xy"], out_s2_a["door_color_logit"], gt_p, gt_off, gt_db, gt_dm)  # type: ignore[arg-type]
        m_cnn_a = compute_metrics(out_cnn_a["logits"], out_cnn_a["bearing_xy"], out_cnn_a["door_color_logit"], gt_p, gt_off, gt_db, gt_dm)  # type: ignore[arg-type]

        # Regime B clean eval
        out_s2_b = s2_b(el, er)
        out_cnn_b = cnn_b(el, er)
        m_s2_b = compute_metrics(out_s2_b["logits"], out_s2_b["bearing_xy"], out_s2_b["door_color_logit"], gt_p, gt_off, gt_db, gt_dm)  # type: ignore[arg-type]
        m_cnn_b = compute_metrics(out_cnn_b["logits"], out_cnn_b["bearing_xy"], out_cnn_b["door_color_logit"], gt_p, gt_off, gt_db, gt_dm)  # type: ignore[arg-type]

        # Activation outlier ratios & post-train S^2 norm errors
        or_s2 = outlier_ratio(out_s2_a["hiddens"])  # type: ignore[arg-type]
        or_cnn = outlier_ratio(out_cnn_a["hiddens"])  # type: ignore[arg-type]
        post_norm_err = max(float((h.norm(dim=-1) - 1.0).abs().max().item()) for h in out_s2_a["hiddens"])  # type: ignore[union-attr]

        # BN fold parity for CNN
        cnn_fold_fp = cnn_a.forward_folded_ptq(el, er, quantize=False)
        bn_fold_err = float((cnn_fold_fp["logits"] - out_cnn_a["logits"]).abs().max().item())  # type: ignore[operator]
        if not math.isfinite(bn_fold_err) or bn_fold_err > 1e-3:
            raise RuntimeError(f"BN fold parity failed: max_err={bn_fold_err}")

        # Full end-to-end PTQ W8A8 INT8 (SpinorFlow-spec S^2 vs BN-folded CNN)
        s2_q = s2_a(el, er, quantize=True)
        cnn_q = cnn_a.forward_folded_ptq(el, er, quantize=True)
        m_s2_q = compute_metrics(s2_q["logits"], s2_q["bearing_xy"], s2_q["door_color_logit"], gt_p, gt_off, gt_db, gt_dm)  # type: ignore[arg-type]
        m_cnn_q = compute_metrics(cnn_q["logits"], cnn_q["bearing_xy"], cnn_q["door_color_logit"], gt_p, gt_off, gt_db, gt_dm)
        cos_s2_q = _cos(out_s2_a["logits"], s2_q["logits"])  # type: ignore[arg-type]
        cos_cnn_q = _cos(cnn_fold_fp["logits"], cnn_q["logits"])

        # Zero-retrain perturbations
        noise_gen = torch.Generator(device=dev).manual_seed(eval_seed + 1234)
        n1 = torch.randn(el.shape, generator=noise_gen, device=dev)
        n2 = torch.randn(er.shape, generator=noise_gen, device=dev)
        perts = {
            "noise_0.15": ((el + 0.15 * n1).clamp(0.0, 1.0), (er + 0.15 * n2).clamp(0.0, 1.0)),
            "noise_0.30": ((el + 0.30 * n1).clamp(0.0, 1.0), (er + 0.30 * n2).clamp(0.0, 1.0)),
            "dim_0.5x": ((el * 0.5).clamp(0.0, 1.0), (er * 0.5).clamp(0.0, 1.0)),
            "bright_1.6x": ((el * 1.6).clamp(0.0, 1.0), (er * 1.6).clamp(0.0, 1.0)),
        }
        pert_s2: Dict[str, Dict[str, float]] = {}
        pert_cnn: Dict[str, Dict[str, float]] = {}
        for pname, (pel, per) in perts.items():
            ps2 = s2_a(pel, per)
            pcnn = cnn_a(pel, per)
            pert_s2[pname] = compute_metrics(ps2["logits"], ps2["bearing_xy"], ps2["door_color_logit"], gt_p, gt_off, gt_db, gt_dm)  # type: ignore[arg-type]
            pert_cnn[pname] = compute_metrics(pcnn["logits"], pcnn["bearing_xy"], pcnn["door_color_logit"], gt_p, gt_off, gt_db, gt_dm)  # type: ignore[arg-type]

        # Unsupervised OOD detection AUROC
        s2_ood = s2_a(el_ood, er_ood)
        g_clean = out_s2_a["glial_ps"]  # type: ignore[assignment]
        g_ood = s2_ood["glial_ps"]  # type: ignore[assignment]
        mu_g = float(g_clean.mean().item())
        auroc_s2_glial = auroc_mann_whitney((g_clean - mu_g).abs(), (g_ood - mu_g).abs())

        cnn_ood = cnn_a(el_ood, er_ood)
        fn_clean = out_cnn_a["feat"].norm(dim=-1)  # type: ignore[union-attr]
        fn_ood = cnn_ood["feat"].norm(dim=-1)  # type: ignore[union-attr]
        mu_fn = float(fn_clean.mean().item())
        auroc_cnn_fnorm = auroc_mann_whitney((fn_clean - mu_fn).abs(), (fn_ood - mu_fn).abs())
        mg_clean = -out_cnn_a["logits"].abs().mean(dim=-1)  # type: ignore[union-attr]
        mg_ood = -cnn_ood["logits"].abs().mean(dim=-1)  # type: ignore[union-attr]
        auroc_cnn_margin = auroc_mann_whitney(mg_clean, mg_ood)

        # K=2x test-time depth extrapolation (k_ticks: 2 -> 4)
        s2_k4 = s2_a(el, er, k_override=4)
        m_s2_k4 = compute_metrics(s2_k4["logits"], s2_k4["bearing_xy"], s2_k4["door_color_logit"], gt_p, gt_off, gt_db, gt_dm)  # type: ignore[arg-type]
        eq_k2, fp_k2 = float(out_s2_a["eq_loss"].item()), float(out_s2_a["fp_loss"].item())  # type: ignore[union-attr]
        eq_k4, fp_k4 = float(s2_k4["eq_loss"].item()), float(s2_k4["fp_loss"].item())  # type: ignore[union-attr]

    # Print formatted results table
    print("\n" + "=" * 88)
    print(f"RESULTS SUMMARY ({eval_B} fixed unseen OOD rooms, seed={eval_seed})")
    print("=" * 88)
    print(f"{'Metric':<35} {'S^2-V2 (' + str(p_s2) + 'p)':>23} {'Boring CNN (' + str(p_cnn) + 'p)':>26}")
    print("-" * 88)
    print(f"{'[A] Matched-Data Det Acc':<35} {m_s2_a['det_acc']:>22.2f}% {m_cnn_a['det_acc']:>25.2f}%")
    print(f"{'[A] Matched-Data F1':<35} {m_s2_a['f1']:>22.2f}% {m_cnn_a['f1']:>25.2f}%")
    print(f"{'[A] Matched-Data Door Color Acc':<35} {m_s2_a['door_color_acc']:>22.2f}% {m_cnn_a['door_color_acc']:>25.2f}%")
    print(f"{'[A] Matched-Data Bearing MAE (t)':<35} {m_s2_a['mae_tiles']:>23.3f} {m_cnn_a['mae_tiles']:>26.3f}")
    print(f"{'[A] Matched-Data Train Time':<35} {s2_a_t:>22.2f}s {cnn_a_t:>25.2f}s")
    print(f"{'[A] Throughput (pairs/s)':<35} {s2_a_pps:>23,.0f} {cnn_a_pps:>26,.0f}")
    print("-" * 88)
    print(f"{'[B] Wall-Clock Steps Completed':<35} {s2_b_steps:>23,d} {cnn_b_steps:>26,d}")
    print(f"{'[B] Wall-Clock Det Acc':<35} {m_s2_b['det_acc']:>22.2f}% {m_cnn_b['det_acc']:>25.2f}%")
    print(f"{'[B] Wall-Clock F1':<35} {m_s2_b['f1']:>22.2f}% {m_cnn_b['f1']:>25.2f}%")
    print(f"{'[B] Wall-Clock Door Color Acc':<35} {m_s2_b['door_color_acc']:>22.2f}% {m_cnn_b['door_color_acc']:>25.2f}%")
    print(f"{'[B] Wall-Clock Bearing MAE (t)':<35} {m_s2_b['mae_tiles']:>23.3f} {m_cnn_b['mae_tiles']:>26.3f}")
    print("-" * 88)
    print(f"{'Activation Outlier max/rms':<35} {or_s2:>22.3f}x {or_cnn:>25.3f}x")
    print(f"{'Post-train S^2 max norm err':<35} {post_norm_err:>23.2e} {'n/a':>26}")
    print(f"{'CNN BN-fold FP32 max err':<35} {'n/a':>23} {bn_fold_err:>26.2e}")
    print(f"{'Full W8A8 PTQ Det Acc (drop)':<35} {m_s2_q['det_acc']:>14.2f}% ({m_s2_q['det_acc']-m_s2_a['det_acc']:+5.2f}) {m_cnn_q['det_acc']:>16.2f}% ({m_cnn_q['det_acc']-m_cnn_a['det_acc']:+5.2f})")
    print(f"{'Full W8A8 PTQ DoorClr (drop)':<35} {m_s2_q['door_color_acc']:>14.2f}% ({m_s2_q['door_color_acc']-m_s2_a['door_color_acc']:+5.2f}) {m_cnn_q['door_color_acc']:>16.2f}% ({m_cnn_q['door_color_acc']-m_cnn_a['door_color_acc']:+5.2f})")
    print(f"{'Full W8A8 PTQ MAE (delta)':<35} {m_s2_q['mae_tiles']:>14.3f} ({m_s2_q['mae_tiles']-m_s2_a['mae_tiles']:+6.3f}) {m_cnn_q['mae_tiles']:>17.3f} ({m_cnn_q['mae_tiles']-m_cnn_a['mae_tiles']:+6.3f})")
    print(f"{'Full W8A8 PTQ Logit Cosine':<35} {cos_s2_q:>23.6f} {cos_cnn_q:>26.6f}")
    print("-" * 88)
    for pname in ("noise_0.15", "noise_0.30", "dim_0.5x", "bright_1.6x"):
        ps2 = pert_s2[pname]
        pc = pert_cnn[pname]
        print(f"{'Perturb ' + pname + ' Det / MAE':<35} {ps2['det_acc']:>13.2f}% / {ps2['mae_tiles']:.3f}t {pc['det_acc']:>16.2f}% / {pc['mae_tiles']:.3f}t")
    print("-" * 88)
    print(f"{'OOD AUROC (Glial vs FeatNorm)':<35} {auroc_s2_glial:>23.4f} {auroc_cnn_fnorm:>26.4f}")
    print(f"{'OOD AUROC (CNN -mean|logit|)':<35} {'n/a':>23} {auroc_cnn_margin:>26.4f}")
    print(f"{'S^2 K=2x (k:2->4) Det / MAE':<35} {m_s2_k4['det_acc']:>13.2f}% / {m_s2_k4['mae_tiles']:.3f}t {'n/a':>26}")
    print(f"{'S^2 eq_loss  (K=2 -> K=4)':<35} {eq_k2:>10.4f} -> {eq_k4:<10.4f} {'n/a':>26}")
    print(f"{'S^2 fp_loss  (K=2 -> K=4)':<35} {fp_k2:>10.5f} -> {fp_k4:<10.5f} {'n/a':>26}")
    print("=" * 88)


if __name__ == "__main__":
    main()
