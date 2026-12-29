# Copyright 2026 Michael Rainwater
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
"""Phase 5A Math-Freeze Sweep: alpha damping (2.2 vs 1.4) & light augmentation.

Compares 4 arms on identical deterministic 24x24 stereo RGB batches (2,500 steps = 640K pairs):
  1. S^2-V2 (alpha=2.2, clean)
  2. S^2-V2 (alpha=1.4, clean)
  3. S^2-V2 (alpha=2.2, light aug: 50% brightness [0.65, 1.35] + Gaussian sigma [0, 0.10])
  4. BoringBinocularCNN (light aug: identical augmentation)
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
    q_sym_int8,
)
from holofield.vision import BinocularS2VisualCortex, generate_gpu_binocular_batch


def apply_light_aug(el: Tensor, er: Tensor, gen: torch.Generator) -> Tuple[Tensor, Tensor]:
    """On 50% of samples: brightness scale [0.65, 1.35] + Gaussian noise sigma [0.0, 0.10]."""
    B = el.shape[0]
    dev = el.device
    do_aug = (torch.rand((B, 1, 1, 1), generator=gen, device=dev) < 0.50).float()
    gain = 0.65 + 0.70 * torch.rand((B, 1, 1, 1), generator=gen, device=dev)
    scale = 1.0 + do_aug * (gain - 1.0)
    sigma = do_aug * (0.10 * torch.rand((B, 1, 1, 1), generator=gen, device=dev))
    nl = torch.randn(el.shape, generator=gen, device=dev) * sigma
    nr = torch.randn(er.shape, generator=gen, device=dev) * sigma
    return (el * scale + nl).clamp(0.0, 1.0), (er * scale + nr).clamp(0.0, 1.0)


def _cos(a: Tensor, b: Tensor) -> float:
    return float(((a * b).sum(dim=-1) / (a.norm(dim=-1) * b.norm(dim=-1)).clamp_min(1e-12)).mean().item())


def run_arm(
    name: str,
    model: nn.Module,
    *,
    is_s2: bool,
    light_aug: bool,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    dev: torch.device,
    eval_bundle: Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor],
    ood_pair: Tuple[Tensor, Tensor],
    perts: Dict[str, Tuple[Tensor, Tensor]],
) -> Dict[str, float]:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    min_lr = 0.05 * lr
    gen = torch.Generator(device=dev).manual_seed(seed + 11)
    aug_gen = torch.Generator(device=dev).manual_seed(seed + 505)

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        prog = (step - 1) / float(max(1, steps))
        lr_now = min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        model.train()
        el, er, gt_p, gt_off, gt_db, gt_dm = generate_gpu_binocular_batch(batch_size, dev, gen)
        if light_aug:
            el, er = apply_light_aug(el, er, aug_gen)
        out = model(el, er)
        loss = compute_loss(out, gt_p, gt_off, gt_db, gt_dm)
        if is_s2:
            loss = loss + 0.35 * out["eq_loss"] + 0.25 * out["fp_loss"]  # type: ignore[operator]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    dt = time.perf_counter() - t0
    pps = (steps * batch_size) / max(dt, 1e-6)

    el_e, er_e, gt_p, gt_off, gt_db, gt_dm = eval_bundle
    el_ood, er_ood = ood_pair
    model.eval()
    with torch.no_grad():
        out_c = model(el_e, er_e)
        mc = compute_metrics(out_c["logits"], out_c["bearing_xy"], out_c["door_color_logit"], gt_p, gt_off, gt_db, gt_dm)  # type: ignore[arg-type]

        # Full end-to-end W8A8 PTQ
        if is_s2:
            out_q = model(el_e, er_e, quantize=True)  # type: ignore[call-arg]
            mq = compute_metrics(out_q["logits"], out_q["bearing_xy"], out_q["door_color_logit"], gt_p, gt_off, gt_db, gt_dm)  # type: ignore[arg-type]
            w8_drop = mq["det_acc"] - mc["det_acc"]
            w8_cos = _cos(out_c["logits"], out_q["logits"])  # type: ignore[arg-type]
            # Unsupervised Glial OOD AUROC
            out_ood = model(el_ood, er_ood)
            gc, go = out_c["glial_ps"], out_ood["glial_ps"]  # type: ignore[assignment]
            mu_g = float(gc.mean().item())
            auroc = auroc_mann_whitney((gc - mu_g).abs(), (go - mu_g).abs())
            # K=2x test-time extrapolation
            o4 = model(el_e, er_e, k_override=4)  # type: ignore[call-arg]
            m4 = compute_metrics(o4["logits"], o4["bearing_xy"], o4["door_color_logit"], gt_p, gt_off, gt_db, gt_dm)  # type: ignore[arg-type]
            k4_drop = m4["det_acc"] - mc["det_acc"]
            eq2, eq4 = float(out_c["eq_loss"].item()), float(o4["eq_loss"].item())  # type: ignore[union-attr]
            fp2, fp4 = float(out_c["fp_loss"].item()), float(o4["fp_loss"].item())  # type: ignore[union-attr]
        else:
            cnn_fp = model.forward_folded_ptq(el_e, er_e, quantize=False)  # type: ignore[operator]
            cnn_q = model.forward_folded_ptq(el_e, er_e, quantize=True)  # type: ignore[operator]
            mq = compute_metrics(cnn_q["logits"], cnn_q["bearing_xy"], cnn_q["door_color_logit"], gt_p, gt_off, gt_db, gt_dm)
            w8_drop = mq["det_acc"] - mc["det_acc"]
            w8_cos = _cos(cnn_fp["logits"], cnn_q["logits"])
            out_ood = model(el_ood, er_ood)
            fc, fo = out_c["feat"].norm(dim=-1), out_ood["feat"].norm(dim=-1)  # type: ignore[union-attr]
            mu_f = float(fc.mean().item())
            auroc = auroc_mann_whitney((fc - mu_f).abs(), (fo - mu_f).abs())
            k4_drop, eq2, eq4, fp2, fp4 = 0.0, 0.0, 0.0, 0.0, 0.0

        pm: Dict[str, float] = {}
        for pk, (pel, per) in perts.items():
            op = model(pel, per)
            pm[pk] = compute_metrics(op["logits"], op["bearing_xy"], op["door_color_logit"], gt_p, gt_off, gt_db, gt_dm)["det_acc"]  # type: ignore[arg-type]

    row = {
        "det": mc["det_acc"],
        "f1": mc["f1"],
        "dc": mc["door_color_acc"],
        "mae": mc["mae_tiles"],
        "n15": pm["noise_0.15"],
        "n30": pm["noise_0.30"],
        "dim": pm["dim_0.5x"],
        "brt": pm["bright_1.6x"],
        "w8_drop": w8_drop,
        "w8_cos": w8_cos,
        "auroc": auroc,
        "k4_drop": k4_drop,
        "eq2": eq2,
        "eq4": eq4,
        "fp2": fp2,
        "fp4": fp4,
        "pps": pps,
        "sec": dt,
    }
    print(
        f"{name:<24} | Det {row['det']:5.2f}% F1 {row['f1']:5.2f}% DC {row['dc']:5.2f}% MAE {row['mae']:.3f} | "
        f"N15 {row['n15']:5.2f}% N30 {row['n30']:5.2f}% DIM {row['dim']:5.2f}% BRT {row['brt']:5.2f}% | "
        f"W8 {row['w8_drop']:+5.2f}pp AUROC {row['auroc']:.4f} "
        + (f"K2x {row['k4_drop']:+5.2f}pp (eq {eq2:.4f}->{eq4:.4f} fp {fp4:.5f})" if is_s2 else "K2x   n/a"),
        flush=True,
    )
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="S^2-V2 alpha & light augmentation math-freeze sweep")
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=4.0e-3)
    parser.add_argument("--seed", type=int, default=202651)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    steps = 100 if args.quick else int(args.steps)
    B = 64 if args.quick else int(args.batch_size)
    eval_B = 128 if args.quick else 512
    eval_seed = int(args.seed) + 99991
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ev_gen = torch.Generator(device=dev).manual_seed(eval_seed)
    eval_bundle = generate_gpu_binocular_batch(eval_B, dev, ev_gen)
    el, er = eval_bundle[0], eval_bundle[1]

    ood_gen = torch.Generator(device=dev).manual_seed(eval_seed + 777)
    el_ob, er_ob, *_ = generate_gpu_binocular_batch(eval_B, dev, ood_gen)
    el_ood = (el_ob[..., [2, 0, 1]] + 0.35 * torch.randn(el_ob.shape, generator=ood_gen, device=dev)).clamp(0.0, 1.0)
    er_ood = (er_ob[..., [2, 0, 1]] + 0.35 * torch.randn(er_ob.shape, generator=ood_gen, device=dev)).clamp(0.0, 1.0)

    ng = torch.Generator(device=dev).manual_seed(eval_seed + 1234)
    n1 = torch.randn(el.shape, generator=ng, device=dev)
    n2 = torch.randn(er.shape, generator=ng, device=dev)
    perts = {
        "noise_0.15": ((el + 0.15 * n1).clamp(0.0, 1.0), (er + 0.15 * n2).clamp(0.0, 1.0)),
        "noise_0.30": ((el + 0.30 * n1).clamp(0.0, 1.0), (er + 0.30 * n2).clamp(0.0, 1.0)),
        "dim_0.5x": ((el * 0.5).clamp(0.0, 1.0), (er * 0.5).clamp(0.0, 1.0)),
        "bright_1.6x": ((el * 1.6).clamp(0.0, 1.0), (er * 1.6).clamp(0.0, 1.0)),
    }

    print(f"=== Phase 5A Math-Freeze Sweep ({steps:,d} steps = {steps*B:,d} pairs, {eval_B} fixed OOD, dev={dev}) ===")
    print("-" * 145)
    arms = [
        ("S2-V2 a=2.2 clean", BinocularS2VisualCortex(c0=4, c1=5, k_ticks=2, alpha=2.2, seed=args.seed).to(dev), True, False),
        ("S2-V2 a=1.4 clean", BinocularS2VisualCortex(c0=4, c1=5, k_ticks=2, alpha=1.4, seed=args.seed).to(dev), True, False),
        ("S2-V2 a=2.2 light_aug", BinocularS2VisualCortex(c0=4, c1=5, k_ticks=2, alpha=2.2, seed=args.seed).to(dev), True, True),
        ("BoringCNN light_aug", BoringBinocularCNN(seed=args.seed).to(dev), False, True),
    ]
    for name, mdl, is_s2, aug in arms:
        run_arm(
            name, mdl, is_s2=is_s2, light_aug=aug, steps=steps, batch_size=B, lr=args.lr,
            seed=args.seed, dev=dev, eval_bundle=eval_bundle, ood_pair=(el_ood, er_ood), perts=perts,
        )
    print("-" * 145)


if __name__ == "__main__":
    main()
