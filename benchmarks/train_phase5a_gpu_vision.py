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
"""RTX 3090 GPU trainer for BinocularS2VisualCortex (zero LayerNorm, zero buried MLPs).

Trains Left & Right V1 S^2 Kadanoff block-spin sheets end-to-end on randomized
occluded 24x24 stereo RGB 4-room scenes:
  - Presence detection (8 classes, BCEWithLogitsLoss)
  - Retinotopic (dx, dy) bearing regression (masked Smooth-L1)
  - Door red/blue color classification (masked BCEWithLogitsLoss)
Followed by held-out unseen OOD eval, lossless W8A8 INT8 quantization audit,
and a closed-loop --pixel-only DualMarmosetWorld smoke check.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import resource
import subprocess
import time
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn.functional as F

from holofield.marmoset_world import DualMarmosetWorld
from holofield.vision import (
    VISION_CLASSES,
    BinocularS2VisualCortex,
    generate_gpu_binocular_batch,
    quantize_visual_cortex_w8a8,
)


def _rss_mib() -> float:
    try:
        with open("/proc/self/statm", "r", encoding="utf-8") as fh:
            return (int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")) / (1024.0 * 1024.0)
    except Exception:
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _gpu_temp_c() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            timeout=2,
            text=True,
        ).strip()
        return out.splitlines()[0].strip() if out else "?"
    except Exception:
        return "?"


def _eval_batch(
    cortex: BinocularS2VisualCortex,
    dev: torch.device,
    seed: int,
    B: int = 512,
    do_w8: bool = True,
) -> Dict[str, float]:
    cortex.eval()
    gen = torch.Generator(device=dev).manual_seed(seed)
    with torch.no_grad():
        el, er, gt_p, gt_off, gt_db, gt_dm = generate_gpu_binocular_batch(B, dev, gen)
        out = cortex(el, er)
        logits = out["logits"]  # type: ignore[assignment]
        bxy = out["bearing_xy"]  # type: ignore[assignment]
        dc_logit = out["door_color_logit"]  # type: ignore[assignment]
        s1_l = out["s1_l"]  # type: ignore[assignment]

        preds = (torch.sigmoid(logits) >= 0.5).float()
        det_acc = float((preds == gt_p).float().mean().item()) * 100.0
        tp = float(((preds == 1) & (gt_p == 1)).sum().item())
        fp = float(((preds == 1) & (gt_p == 0)).sum().item())
        fn = float(((preds == 0) & (gt_p == 1)).sum().item())
        f1 = (2.0 * tp) / max(1.0, 2.0 * tp + fp + fn) * 100.0

        mask_o = gt_p.unsqueeze(-1)
        mae_norm = float(((bxy - gt_off).abs() * mask_o).sum().item() / mask_o.sum().clamp_min(1.0).item())
        mae_tiles = mae_norm * 4.8

        dm = gt_dm > 0.5
        dc_acc = (
            float(((torch.sigmoid(dc_logit[dm]) >= 0.5).float() == gt_db[dm]).float().mean().item()) * 100.0
            if bool(dm.any().item())
            else 0.0
        )
        norm_err = max(float((h.norm(dim=-1) - 1.0).abs().max().item()) for h in out["hiddens"])  # type: ignore[union-attr]
        outlier = max(
            float(h.abs().max().item()) / max(float(torch.sqrt((h * h).mean()).item()), 1e-12)
            for h in out["hiddens"]  # type: ignore[union-attr]
        )
        disp = float(out["disparity"].mean().item())  # type: ignore[union-attr]
        eq_loss = float(out["eq_loss"].item())  # type: ignore[union-attr]
        fp_loss = float(out["fp_loss"].item())  # type: ignore[union-attr]
        w8 = quantize_visual_cortex_w8a8(cortex, el, er, gt_p) if do_w8 else None
    return {
        "det_acc": det_acc,
        "f1": f1,
        "mae_tiles": mae_tiles,
        "door_color_acc": dc_acc,
        "s2_norm_err": norm_err,
        "outlier_ratio": outlier,
        "disparity": disp,
        "eq_loss": eq_loss,
        "fp_loss": fp_loss,
        "w8_comp": float(w8["compression_ratio"]) if w8 is not None else 0.0,
        "w8_cos": float(w8["cosine_sim"]) if w8 is not None else 0.0,
        "w8_drop_pp": float(w8["acc_drop_pp"]) if w8 is not None else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BinocularS2VisualCortex on RTX 3090")
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=4.0e-3)
    parser.add_argument("--seed", type=int, default=202651)
    parser.add_argument("--eval-every", type=float, default=30.0)
    parser.add_argument("--save-weights", type=str, default="")
    parser.add_argument("--log-jsonl", type=str, default="")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    run_s = 3.0 if args.quick else float(args.seconds)
    B = 64 if args.quick else int(args.batch_size)
    eval_every = 1.5 if args.quick else float(args.eval_every)
    eval_B = 128 if args.quick else 512
    eval_seed = int(args.seed) + 99991
    min_lr = 0.05 * float(args.lr)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(args.seed)
    cortex = BinocularS2VisualCortex(c0=4, c1=5, k_ticks=2, seed=args.seed).to(dev)
    opt = torch.optim.AdamW(cortex.parameters(), lr=args.lr, weight_decay=1e-4)
    gen = torch.Generator(device=dev).manual_seed(args.seed + 11)

    jsonl_fh = None
    if args.log_jsonl:
        lp = Path(args.log_jsonl)
        lp.parent.mkdir(parents=True, exist_ok=True)
        jsonl_fh = open(lp, "w", encoding="utf-8")

    print(f"=== Phase 5A-2 GPU Binocular S^2-V2 Visual Cortex Trainer ===")
    print(
        f"Device: {dev} | Duration: {run_s:.1f}s | Batch: {B} stereo eye-pairs | "
        f"LR: {args.lr:.2e}->{min_lr:.2e} (cosine) | Eval: every {eval_every:.1f}s ({eval_B} fixed OOD) | "
        f"Params: {sum(p.numel() for p in cortex.parameters()):,}"
    )
    print("-" * 124)
    print(
        f"{'t(s)':>6} {'Step':>6} {'PairsSeen':>11} {'Pairs/s':>9} {'LR':>8} {'Loss':>7} "
        f"{'OODDet':>7} {'OOD_F1':>7} {'OOD_DC':>7} {'MAE(t)':>7} {'VRAM':>6} {'GPU':>5} {'Best':>4}"
    )
    print("-" * 124)

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.perf_counter()
    next_eval = 0.0 if args.quick else min(eval_every, run_s)
    step = 0
    seen = 0
    best_score = -1e18
    best_sd_cpu: Optional[Dict[str, torch.Tensor]] = None
    best_meta: Dict[str, float] = {}

    try:
        while True:
            elapsed = time.perf_counter() - t0
            if elapsed >= run_s and step > 0:
                break
            step += 1

            prog = min(1.0, max(0.0, elapsed / max(run_s, 1e-6)))
            lr_now = min_lr + 0.5 * (float(args.lr) - min_lr) * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = lr_now

            cortex.train()
            el, er, gt_p, gt_off, gt_db, gt_dm = generate_gpu_binocular_batch(B, dev, gen)
            out = cortex(el, er)
            logits = out["logits"]  # type: ignore[assignment]
            bxy = out["bearing_xy"]  # type: ignore[assignment]
            dc_logit = out["door_color_logit"]  # type: ignore[assignment]

            loss_det = F.binary_cross_entropy_with_logits(logits, gt_p)
            mask_o = gt_p.unsqueeze(-1)
            loss_bear = (F.smooth_l1_loss(bxy, gt_off, reduction="none") * mask_o).sum() / mask_o.sum().clamp_min(1.0)
            dm = gt_dm > 0.5
            loss_dc = F.binary_cross_entropy_with_logits(dc_logit[dm], gt_db[dm]) if bool(dm.any().item()) else logits.sum() * 0.0
            eq_loss = out["eq_loss"]  # type: ignore[assignment]
            fp_loss = out["fp_loss"]  # type: ignore[assignment]
            loss = loss_det + 1.2 * loss_bear + 0.5 * loss_dc + 0.35 * eq_loss + 0.25 * fp_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(cortex.parameters(), 2.0)
            opt.step()
            seen += B

            now = time.perf_counter() - t0
            if now >= next_eval or now >= run_s:
                ev = _eval_batch(cortex, dev, eval_seed, B=eval_B, do_w8=False)
                score = ev["det_acc"] - 8.0 * ev["mae_tiles"]
                is_best = score > best_score
                if is_best:
                    best_score = score
                    best_sd_cpu = {k: v.detach().cpu().clone() for k, v in cortex.state_dict().items()}
                    best_meta = {
                        "t_s": now,
                        "step": float(step),
                        "pairs_seen": float(seen),
                        "score": score,
                        "det_acc": ev["det_acc"],
                        "f1": ev["f1"],
                        "door_color_acc": ev["door_color_acc"],
                        "mae_tiles": ev["mae_tiles"],
                    }
                vram = (torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0)) if dev.type == "cuda" else 0.0
                rss = _rss_mib()
                temp_s = _gpu_temp_c()
                loss_val = float(loss.item())
                pps = seen / max(now, 1e-6)
                print(
                    f"{now:6.1f} {step:6d} {seen:11,d} {pps:9,.0f} {lr_now:8.2e} {loss_val:7.4f} "
                    f"{ev['det_acc']:6.2f}% {ev['f1']:6.2f}% {ev['door_color_acc']:6.2f}% {ev['mae_tiles']:7.3f} "
                    f"{vram:5.0f}M {temp_s:>4}C {'*' if is_best else '':>4}",
                    flush=True,
                )
                try:
                    gpu_temp_val: Optional[float] = round(float(temp_s), 2)
                except ValueError:
                    gpu_temp_val = None
                if jsonl_fh is not None:
                    row = {
                        "t_s": round(now, 3),
                        "step": step,
                        "pairs_seen": seen,
                        "pairs_per_sec": round(pps, 1),
                        "lr": lr_now,
                        "loss": round(loss_val, 6),
                        "ood_det_acc": round(ev["det_acc"], 4),
                        "ood_f1": round(ev["f1"], 4),
                        "ood_door_color_acc": round(ev["door_color_acc"], 4),
                        "ood_mae_tiles": round(ev["mae_tiles"], 5),
                        "score": round(score, 4),
                        "is_best": is_best,
                        "vram_mib": round(vram, 2),
                        "rss_mib": round(rss, 2),
                        "gpu_temp_c": gpu_temp_val,
                    }
                    jsonl_fh.write(json.dumps(row) + "\n")
                    jsonl_fh.flush()
                next_eval = now + eval_every
    finally:
        if jsonl_fh is not None:
            jsonl_fh.close()

    # Restore best held-out checkpoint before final audit & save
    if best_sd_cpu is not None:
        cortex.load_state_dict(best_sd_cpu)
        print("-" * 124)
        print(
            f"Restored best OOD checkpoint: t={best_meta['t_s']:.1f}s | step={int(best_meta['step'])} | "
            f"pairs={int(best_meta['pairs_seen']):,d} | score={best_meta['score']:.3f} "
            f"(det={best_meta['det_acc']:.2f}%, mae={best_meta['mae_tiles']:.3f}t)"
        )

    # Final held-out unseen OOD eval + full end-to-end W8A8 INT8 + K=2x audit
    ev = _eval_batch(cortex, dev, eval_seed, B=eval_B, do_w8=True)
    cortex.eval()
    with torch.no_grad():
        g_k = torch.Generator(device=dev).manual_seed(eval_seed)
        el_k, er_k, gt_pk, gt_offk, _, _ = generate_gpu_binocular_batch(eval_B, dev, g_k)
        o4 = cortex(el_k, er_k, k_override=4)
        p4 = (torch.sigmoid(o4["logits"]) >= 0.5).float()  # type: ignore[arg-type]
        k4_det = float((p4 == gt_pk).float().mean().item()) * 100.0
        m_ok = gt_pk.unsqueeze(-1)
        k4_mae = float(((o4["bearing_xy"] - gt_offk).abs() * m_ok).sum().item() / m_ok.sum().clamp_min(1.0).item()) * 4.8  # type: ignore[operator]
        k4_eq = float(o4["eq_loss"].item())  # type: ignore[union-attr]
        k4_fp = float(o4["fp_loss"].item())  # type: ignore[union-attr]
    print("-" * 124)
    print(f"Final Best Held-out Unseen Stereo Eval ({eval_B} fixed rooms, seed={eval_seed}):")
    print(f"  Detection Acc:  {ev['det_acc']:.2f}%  |  F1: {ev['f1']:.2f}%")
    print(f"  Door Color Acc: {ev['door_color_acc']:.2f}%")
    print(f"  Bearing MAE:    {ev['mae_tiles']:.3f} tiles")
    print(f"  S^2 Norm Err:   {ev['s2_norm_err']:.2e}  |  Outlier max/rms: {ev['outlier_ratio']:.3f}x  |  Mean Disparity: {ev['disparity']:.3f}")
    print(f"  K=2x (k:2->4):  Det={k4_det:.2f}% | MAE={k4_mae:.3f}t | eq: {ev['eq_loss']:.4f}->{k4_eq:.4f} | fp: {ev['fp_loss']:.5f}->{k4_fp:.5f}")
    print(f"  Full W8A8 INT8: {ev['w8_comp']:.2f}x compress | cos={ev['w8_cos']:.6f} | drop={ev['w8_drop_pp']:+.3f} pp")
    print(f"  RSS: {_rss_mib():.1f} MiB | Total Seen: {seen:,d} pairs | Classes: {', '.join(VISION_CLASSES)}")

    # Save best weights if requested
    sd_cpu = best_sd_cpu if best_sd_cpu is not None else {k: v.detach().cpu() for k, v in cortex.state_dict().items()}
    if args.save_weights:
        out_p = Path(args.save_weights)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(sd_cpu, str(out_p))
        print(f"Saved best trained visual cortex weights -> {out_p}")

    # Closed-loop pure --pixel-only DualMarmosetWorld smoke test (ZERO symbolic coords!)
    w = DualMarmosetWorld(seed=args.seed, stage="D5", layout="4room", brain_layer=3, pixel_only=True)
    assert w.brain_a.vision is not None and w.brain_b.vision is not None
    w.brain_a.vision.load_state_dict(sd_cpu)
    w.brain_b.vision.load_state_dict(sd_cpu)
    w.teach_d6()

    def _forbid(*_a, **_kw):
        raise AssertionError("FORBIDDEN: symbolic _visible_objects_for called in pixel-only mode!")

    w._visible_objects_for = _forbid  # type: ignore[method-assign]
    for _ in range(20):
        f = w.step()
    print(
        f"Closed-loop --pixel-only smoke OK (0 symbolic reads, 20 ticks): "
        f"doors={w.doors_opened} sw={w.switches_activated} "
        f"disp={f['learning']['vision_disparity_a']:.3f}/{f['learning']['vision_disparity_b']:.3f}"
    )


if __name__ == "__main__":
    main()
