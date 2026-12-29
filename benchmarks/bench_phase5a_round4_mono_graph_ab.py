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
"""Round 4 Fair, Leak-Free Benchmark: S^2-V2.2 (Mono-Kernel + Static CUDA Graph + dt0.18/k=1/MF)
vs. S^2-V2.1 (Eager Fused Tick) vs. BoringBinocularCNN (Eager AND Static CUDA Graph).

Zero asymmetry:
  - Identical clean data stream (no augmentation on any arm) across ALL 5 arms.
  - Identical 3 strictly disjoint seeds: calib (+33331), val (+55551), test (+99991).
  - Exact same real 256-frame 4-room render_binocular_eye_views sim-to-live evaluation.
  - Matched two-sided |x - mu_calib| OOD AUROC and fair per-channel+INT32b+static CNN PTQ.
  - Both B=1 and B=256 inference latency measured (eager vs Mono+Graph vs Graphed CNN).
"""

from __future__ import annotations

import argparse
import math
import time
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from benchmarks.bench_phase5a_s2_vs_cnn_ab import (
    BoringBinocularCNN,
    auroc_mann_whitney,
    compute_loss,
    compute_metrics,
    outlier_ratio,
)
from benchmarks.train_phase5a_gpu_vision import (
    collect_real_4room_frames,
    eval_real_world_4room,
)
from holofield.s2_cuda import CUDAGraphTrainer, capture_cuda_graph_infer, s2_cortex_infer_mega
from holofield.vision import BinocularS2VisualCortex, generate_gpu_binocular_batch


def _s2_loss_fn(out, gt_p, gt_off, gt_db, gt_dm, gt_dl, gt_sl) -> Tensor:
    ld = F.binary_cross_entropy_with_logits(out["logits"], gt_p)
    mo = gt_p.unsqueeze(-1)
    lb = (F.smooth_l1_loss(out["bearing_xy"], gt_off, reduction="none") * mo).sum() / mo.sum().clamp_min(1.0)
    ds = gt_dm.sum().clamp_min(1.0)
    dml = gt_dm * gt_dl
    ldc = (F.binary_cross_entropy_with_logits(out["door_color_logit"], gt_db, reduction="none") * dml).sum() / dml.sum().clamp_min(1.0)
    ldl = (F.binary_cross_entropy_with_logits(out["door_locked_logit"], gt_dl, reduction="none") * gt_dm).sum() / ds
    sm = gt_p[:, 5]
    lsl = (F.binary_cross_entropy_with_logits(out["switch_locked_logit"], gt_sl, reduction="none") * sm).sum() / sm.sum().clamp_min(1.0)
    return ld + 1.2 * lb + 0.5 * ldc + 0.35 * ldl + 0.35 * lsl + 0.35 * out["eq_loss"] + 0.25 * out["fp_loss"]


def _cnn_loss_fn(out, gt_p, gt_off, gt_db, gt_dm) -> Tensor:
    """Static masked CNN loss (zero host sync -> CUDA-Graph-capture-safe!)."""
    ld = F.binary_cross_entropy_with_logits(out["logits"], gt_p)
    mo = gt_p.unsqueeze(-1)
    lb = (F.smooth_l1_loss(out["bearing_xy"], gt_off, reduction="none") * mo).sum() / mo.sum().clamp_min(1.0)
    ldc = (F.binary_cross_entropy_with_logits(out["door_color_logit"], gt_db, reduction="none") * gt_dm).sum() / gt_dm.sum().clamp_min(1.0)
    return ld + 1.2 * lb + 0.5 * ldc


def _train_arm(
    model: nn.Module,
    dev: torch.device,
    *,
    is_s2: bool,
    use_graph: bool,
    batch_size: int,
    lr: float,
    seed: int,
    max_steps: int | None = None,
    max_seconds: float | None = None,
    label: str,
) -> Tuple[int, float, float, float]:
    min_lr = 0.05 * lr
    gen = torch.Generator(device=dev).manual_seed(seed + 11)
    torch.cuda.reset_peak_memory_stats(dev)

    if use_graph:
        gt = CUDAGraphTrainer(
            model,
            _s2_loss_fn if is_s2 else _cnn_loss_fn,
            batch_size=batch_size,
            lr=lr,
            device=dev,
            with_lock_states=is_s2,
        )
        opt = None
    else:
        gt = None
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    step = 0
    while True:
        elapsed = time.perf_counter() - t0
        if max_steps is not None and step >= max_steps:
            break
        if max_seconds is not None and elapsed >= max_seconds and step > 0:
            break
        step += 1
        prog = (step - 1) / float(max(1, max_steps)) if max_steps is not None else min(1.0, elapsed / max(1e-6, max_seconds or 1.0))
        lr_now = min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog))

        el, er, gt_p, gt_off, gt_db, gt_dm, gt_dl, gt_sl = generate_gpu_binocular_batch(
            batch_size, dev, gen, return_lock_states=True
        )
        if gt is not None:
            if is_s2:
                gt.step(el, er, gt_p, gt_off, gt_db, gt_dm, gt_dl, gt_sl, lr_now=lr_now)
            else:
                gt.step(el, er, gt_p, gt_off, gt_db, gt_dm, lr_now=lr_now)
        else:
            for pg in opt.param_groups:  # type: ignore[union-attr]
                pg["lr"] = lr_now
            model.train()
            out = model(el, er)
            loss = _s2_loss_fn(out, gt_p, gt_off, gt_db, gt_dm, gt_dl, gt_sl) if is_s2 else compute_loss(out, gt_p, gt_off, gt_db, gt_dm)
            opt.zero_grad(set_to_none=True)  # type: ignore[union-attr]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()  # type: ignore[union-attr]

    torch.cuda.synchronize(dev)
    dt_s = time.perf_counter() - t0
    pps = (step * batch_size) / max(dt_s, 1e-6)
    vram_mib = torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0)
    print(f"  [{label:<22}] steps={step:>6,d} pairs={step*batch_size:>10,d} time={dt_s:>6.2f}s ({pps:>9,.0f} pairs/s) vram={vram_mib:>5.1f} MiB", flush=True)
    return step, dt_s, pps, vram_mib


def _bench_infer(model: nn.Module, dev: torch.device, batch_size: int, use_graph: bool, iters: int = 200) -> Tuple[float, float]:
    """Return (us_per_pair, pairs_per_sec) for eval-mode forward."""
    model.eval()
    el = torch.rand((batch_size, 24, 24, 3), device=dev)
    er = torch.rand((batch_size, 24, 24, 3), device=dev)
    if use_graph:
        run_fn, _ = capture_cuda_graph_infer(model, el, er)
        for _ in range(20):
            run_fn(el, er)
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        for _ in range(iters):
            run_fn(el, er)
        torch.cuda.synchronize(dev)
    else:
        with torch.no_grad():
            for _ in range(20):
                model(el, er)
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            for _ in range(iters):
                model(el, er)
            torch.cuda.synchronize(dev)
    dt_s = time.perf_counter() - t0
    total_pairs = iters * batch_size
    return (dt_s * 1e6) / total_pairs, total_pairs / max(dt_s, 1e-9)


def _cos(a: Tensor, b: Tensor) -> float:
    return float(((a * b).sum(dim=-1) / (a.norm(dim=-1) * b.norm(dim=-1)).clamp_min(1e-12)).mean().item())


def _eval_arm(
    model: nn.Module,
    dev: torch.device,
    *,
    is_s2: bool,
    k_base: int,
    el_cal: Tensor,
    er_cal: Tensor,
    el: Tensor,
    er: Tensor,
    gt_p: Tensor,
    gt_off: Tensor,
    gt_db: Tensor,
    gt_dm: Tensor,
    gt_dl: Tensor,
    gt_sl: Tensor,
    el_ood: Tensor,
    er_ood: Tensor,
    real_frames: Dict[str, Tensor],
) -> Dict[str, object]:
    model.eval()
    with torch.no_grad():
        oc = model(el_cal, er_cal)
        o = model(el, er)
        m = compute_metrics(o["logits"], o["bearing_xy"], o["door_color_logit"], gt_p, gt_off, gt_db, gt_dm)
        dm_l = (gt_dm > 0.5) & (gt_dl > 0.5)
        dc_locked = float(((torch.sigmoid(o["door_color_logit"][dm_l]) >= 0.5).float() == gt_db[dm_l]).float().mean().item()) * 100.0
        rm = eval_real_world_4room(model, dev, real_frames)
        or_val = outlier_ratio(o["hiddens"])
        o_ood = model(el_ood, er_ood)

        res: Dict[str, object] = {
            "params": sum(p.numel() for p in model.parameters()),
            "det": m["det_acc"],
            "f1": m["f1"],
            "mae": m["mae_tiles"],
            "dc_locked": dc_locked,
            "real_det": rm["det_acc"],
            "real_f1": rm["f1"],
            "real_mae": rm["mae_tiles"],
            "real_pa": rm["partner_a_recall"],
            "real_pb": rm["partner_b_recall"],
            "real_dc_locked": rm["door_color_acc"],
            "real_dl": rm["door_lock_acc"],
            "real_sl": rm["sw_lock_acc"],
            "outlier": or_val,
        }
        if is_s2:
            res["norm_err"] = max(float((h.norm(dim=2) - 1.0).abs().max().item()) for h in o["hiddens"])
            oq = model(el, er, quantize=True)  # type: ignore[call-arg]
            mq = compute_metrics(oq["logits"], oq["bearing_xy"], oq["door_color_logit"], gt_p, gt_off, gt_db, gt_dm)
            res["w8_pt_det"] = mq["det_acc"]
            res["w8_pt_drop"] = mq["det_acc"] - m["det_acc"]
            res["w8_pt_cos"] = _cos(o["logits"], oq["logits"])
            o2 = model(el, er, k_override=2 * k_base)  # type: ignore[call-arg]
            m2 = compute_metrics(o2["logits"], o2["bearing_xy"], o2["door_color_logit"], gt_p, gt_off, gt_db, gt_dm)
            res["k2x_det"] = m2["det_acc"]
            res["k2x_delta"] = m2["det_acc"] - m["det_acc"]
            res["eq_k1"] = float(o["eq_loss"].item())
            res["eq_k2"] = float(o2["eq_loss"].item())

            mu_g = float(oc["glial_ps"].mean().item())
            gwk_c = oc["glial_ps"] + oc["wk_edef_ps"]
            mu_gwk = float(gwk_c.mean().item())
            res["ood_pri"] = auroc_mann_whitney((o["glial_ps"] - mu_g).abs(), (o_ood["glial_ps"] - mu_g).abs())
            res["ood_sec"] = auroc_mann_whitney(
                (o["glial_ps"] + o["wk_edef_ps"] - mu_gwk).abs(),
                (o_ood["glial_ps"] + o_ood["wk_edef_ps"] - mu_gwk).abs(),
            )
        else:
            res["norm_err"] = None
            scales = model.calibrate_act_scales(el_cal, er_cal)  # type: ignore[operator]
            fold_fp = model.forward_folded_ptq(el, er, quantize=False)  # type: ignore[operator]
            oq_pt = model.forward_folded_ptq(el, er, quantize=True)  # type: ignore[operator]
            oq_pc = model.forward_folded_ptq_per_channel(el, er, scales)  # type: ignore[operator]
            mq_pt = compute_metrics(oq_pt["logits"], oq_pt["bearing_xy"], oq_pt["door_color_logit"], gt_p, gt_off, gt_db, gt_dm)
            mq_pc = compute_metrics(oq_pc["logits"], oq_pc["bearing_xy"], oq_pc["door_color_logit"], gt_p, gt_off, gt_db, gt_dm)
            res["w8_pt_det"] = mq_pt["det_acc"]
            res["w8_pt_drop"] = mq_pt["det_acc"] - m["det_acc"]
            res["w8_pt_cos"] = _cos(fold_fp["logits"], oq_pt["logits"])
            res["w8_pc_det"] = mq_pc["det_acc"]
            res["w8_pc_drop"] = mq_pc["det_acc"] - m["det_acc"]
            res["w8_pc_cos"] = _cos(fold_fp["logits"], oq_pc["logits"])

            mu_fn = float(oc["feat"].norm(dim=-1).mean().item())
            mu_lg = float(oc["logits"].abs().mean(dim=-1).mean().item())
            res["ood_pri"] = auroc_mann_whitney(
                (o["feat"].norm(dim=-1) - mu_fn).abs(),
                (o_ood["feat"].norm(dim=-1) - mu_fn).abs(),
            )
            res["ood_sec"] = auroc_mann_whitney(
                (o["logits"].abs().mean(dim=-1) - mu_lg).abs(),
                (o_ood["logits"].abs().mean(dim=-1) - mu_lg).abs(),
            )
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Round 4 Fair Comparison: S^2-V2.2 Mono+Graph vs CNN")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--wall-seconds", type=float, default=30.0)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=4e-3)
    parser.add_argument("--seed", type=int, default=202651)
    args = parser.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type != "cuda":
        raise RuntimeError("Round 4 CUDA Graph + Mono-Kernel benchmark requires CUDA")

    calib_seed = args.seed + 33331
    test_seed = args.seed + 99991
    eval_B = 512

    cal_gen = torch.Generator(device=dev).manual_seed(calib_seed)
    el_cal, er_cal, *_ = generate_gpu_binocular_batch(eval_B, dev, cal_gen, return_lock_states=True)
    test_gen = torch.Generator(device=dev).manual_seed(test_seed)
    el, er, gt_p, gt_off, gt_db, gt_dm, gt_dl, gt_sl = generate_gpu_binocular_batch(eval_B, dev, test_gen, return_lock_states=True)
    ood_gen = torch.Generator(device=dev).manual_seed(test_seed + 777)
    el_ob, er_ob, *_ = generate_gpu_binocular_batch(eval_B, dev, ood_gen)
    el_ood = (el_ob[..., [2, 0, 1]] + 0.35 * torch.randn(el_ob.shape, generator=ood_gen, device=dev)).clamp(0.0, 1.0)
    er_ood = (er_ob[..., [2, 0, 1]] + 0.35 * torch.randn(er_ob.shape, generator=ood_gen, device=dev)).clamp(0.0, 1.0)
    real_frames = collect_real_4room_frames(n_frames=256, seed=test_seed + 404)

    def _make_arms() -> List[Tuple[str, nn.Module, bool, bool, int]]:
        return [
            ("S2-V2.1 (Eager)",      BinocularS2VisualCortex(c0=4, c1=5, k_ticks=2, dt=0.10, alpha=2.2, use_mono_kernel=False, seed=args.seed).to(dev), True, False, 2),
            ("S2-V2.2 Mono (Eager)", BinocularS2VisualCortex(c0=4, c1=5, k_ticks=1, dt=0.18, alpha=2.0, use_mean_field=True, use_mono_kernel=True, seed=args.seed).to(dev), True, False, 1),
            ("S2-V2.2 Mono+Graph",   BinocularS2VisualCortex(c0=4, c1=5, k_ticks=1, dt=0.18, alpha=2.0, use_mean_field=True, use_mono_kernel=True, seed=args.seed).to(dev), True, True, 1),
            ("CNN (Eager)",          BoringBinocularCNN(seed=args.seed).to(dev), False, False, 1),
            ("CNN (Graph)",          BoringBinocularCNN(seed=args.seed).to(dev), False, True, 1),
        ]

    print(f"=== Round 4 Fair Benchmark (ALL CLEAN, IDENTICAL DATA, disjoint test_seed={test_seed}) ===")
    print(f"\n--- Regime A: Matched Data ({args.steps:,d} steps, B={args.batch_size}, {args.steps*args.batch_size:,d} pairs) ---")
    arms_a = _make_arms()
    stats_a: List[Tuple[str, Dict[str, object], float, float]] = []
    for name, mod, is_s2, use_g, kb in arms_a:
        _, _, pps, vram = _train_arm(mod, dev, is_s2=is_s2, use_graph=use_g, batch_size=args.batch_size, lr=args.lr, seed=args.seed, max_steps=args.steps, label=name)
        ev = _eval_arm(
            mod, dev, is_s2=is_s2, k_base=kb,
            el_cal=el_cal, er_cal=er_cal, el=el, er=er, gt_p=gt_p, gt_off=gt_off,
            gt_db=gt_db, gt_dm=gt_dm, gt_dl=gt_dl, gt_sl=gt_sl, el_ood=el_ood, er_ood=er_ood,
            real_frames=real_frames,
        )
        stats_a.append((name, ev, pps, vram))

    print(f"\n--- Regime B: Matched Wall-Clock ({args.wall_seconds:.0f}s each, B={args.batch_size}) ---")
    arms_b = _make_arms()
    stats_b: List[Tuple[str, int, float, float, float]] = []
    for name, mod, is_s2, use_g, kb in arms_b:
        steps_b, _, pps_b, _ = _train_arm(mod, dev, is_s2=is_s2, use_graph=use_g, batch_size=args.batch_size, lr=args.lr, seed=args.seed, max_seconds=args.wall_seconds, label=name)
        ev_b = _eval_arm(
            mod, dev, is_s2=is_s2, k_base=kb,
            el_cal=el_cal, er_cal=er_cal, el=el, er=er, gt_p=gt_p, gt_off=gt_off,
            gt_db=gt_db, gt_dm=gt_dm, gt_dl=gt_dl, gt_sl=gt_sl, el_ood=el_ood, er_ood=er_ood,
            real_frames=real_frames,
        )
        stats_b.append((name, steps_b, pps_b, float(ev_b["det"]), float(ev_b["real_det"])))

    print("\n--- Inference Latency Benchmark (eval mode, zero autograd) ---")
    infer_rows: List[Tuple[str, float, float, float, float]] = []
    for name, mod, _, use_g, _ in arms_a:
        us1, pps1 = _bench_infer(mod, dev, 1, use_g, iters=300)
        us256, pps256 = _bench_infer(mod, dev, 256, use_g, iters=150)
        infer_rows.append((name, us1, pps1, us256, pps256))
        print(f"  [{name:<22}] B=1: {us1:>6.1f} us/pair ({pps1:>9,.0f}/s) | B=256: {us256:>5.2f} us/pair ({pps256:>10,.0f}/s)", flush=True)

    # Full-cortex single-launch SM_86 megakernel inference row (S2-V2.3)
    s2_v22 = [mod for nm, mod, _, _, _ in arms_a if nm == "S2-V2.2 Mono+Graph"][0]
    s2_v22.eval()
    el1_m = torch.rand((1, 24, 24, 3), device=dev)
    er1_m = torch.rand((1, 24, 24, 3), device=dev)
    el256_m = torch.rand((256, 24, 24, 3), device=dev)
    er256_m = torch.rand((256, 24, 24, 3), device=dev)
    for _ in range(20):
        s2_cortex_infer_mega(s2_v22, el1_m, er1_m)
        s2_cortex_infer_mega(s2_v22, el256_m, er256_m)
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    for _ in range(300):
        s2_cortex_infer_mega(s2_v22, el1_m, er1_m)
    torch.cuda.synchronize(dev)
    m_us1 = ((time.perf_counter() - t0) * 1e6) / 300.0
    t0 = time.perf_counter()
    for _ in range(150):
        s2_cortex_infer_mega(s2_v22, el256_m, er256_m)
    torch.cuda.synchronize(dev)
    m_us256 = ((time.perf_counter() - t0) * 1e6) / (150.0 * 256.0)
    print(
        f"  [{'S2-V2.3 Megakernel':<22}] B=1: {m_us1:>6.1f} us/pair ({1e6/m_us1:>9,.0f}/s) | B=256: {m_us256:>5.2f} us/pair ({1e6/m_us256:>10,.0f}/s)",
        flush=True,
    )

    print("\n" + "=" * 124)
    print(f"ROUND 4 SUMMARY — MATCHED DATA ({args.steps:,d} steps, clean) & WALL-CLOCK ({args.wall_seconds:.0f}s)")
    print("=" * 124)
    print(f"{'Arm':<22} {'Params':>6} {'Train/s':>9} {'VRAM':>6} {'SynthDet':>8} {'MAE':>6} {'RealDet':>8} {'RealMAE':>7} {'Outlier':>8} {'W8_PT(d)':>14} {'K=2x(d)':>12} {'OOD_sec':>8}")
    print("-" * 124)
    for name, ev, pps, vram in stats_a:
        w8_s = f"{ev['w8_pt_det']:5.2f}%({ev['w8_pt_drop']:+5.2f})"
        k2_s = f"{ev['k2x_det']:5.2f}%({ev['k2x_delta']:+4.2f})" if "k2x_det" in ev else "    n/a     "
        print(
            f"{name:<22} {ev['params']:>6d} {pps:>9,.0f} {vram:>5.0f}M {ev['det']:>7.2f}% {ev['mae']:>6.3f} "
            f"{ev['real_det']:>7.2f}% {ev['real_mae']:>7.3f} {ev['outlier']:>7.2f}x {w8_s:>14} {k2_s:>12} {ev['ood_sec']:>8.4f}"
        )
    print("-" * 124)
    print(f"{'Wall-Clock (' + str(int(args.wall_seconds)) + 's) Arm':<24} {'Steps':>8} {'Pairs/s':>10} {'SynthDet':>10} {'RealDet':>10}")
    for name, st_b, pps_b, sd_b, rd_b in stats_b:
        print(f"{name:<24} {st_b:>8,d} {pps_b:>10,.0f} {sd_b:>9.2f}% {rd_b:>9.2f}%")
    print("-" * 124)
    cnn_pc = [ev for nm, ev, _, _ in stats_a if nm == "CNN (Graph)"][0]
    print(f"Fair CNN (Graph) Per-Ch+INT32b+Static PTQ: {cnn_pc['w8_pc_det']:.2f}% ({cnn_pc['w8_pc_drop']:+.2f} pp, cos={cnn_pc['w8_pc_cos']:.6f})")
    print("=" * 124)


if __name__ == "__main__":
    main()
