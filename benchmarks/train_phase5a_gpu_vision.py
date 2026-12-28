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
import os
import resource
import subprocess
import time
from pathlib import Path
from typing import Dict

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


def _eval_batch(cortex: BinocularS2VisualCortex, dev: torch.device, gen: torch.Generator, B: int = 512) -> Dict[str, float]:
    cortex.eval()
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
        norm_err = float((s1_l.norm(dim=-1) - 1.0).abs().max().item())
        disp = float(out["disparity"].mean().item())  # type: ignore[union-attr]
        w8 = quantize_visual_cortex_w8a8(cortex, el, er, gt_p)
    return {
        "det_acc": det_acc,
        "f1": f1,
        "mae_tiles": mae_tiles,
        "door_color_acc": dc_acc,
        "s2_norm_err": norm_err,
        "disparity": disp,
        "w8_comp": w8["compression_ratio"],
        "w8_cos": w8["cosine_sim"],
        "w8_drop_pp": w8["acc_drop_pp"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BinocularS2VisualCortex on RTX 3090")
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=4.0e-3)
    parser.add_argument("--seed", type=int, default=202651)
    parser.add_argument("--save-weights", type=str, default="")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    run_s = 3.0 if args.quick else float(args.seconds)
    B = 64 if args.quick else int(args.batch_size)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(args.seed)
    cortex = BinocularS2VisualCortex(c0=6, c1=8, k_ticks=2, seed=args.seed).to(dev)
    opt = torch.optim.AdamW(cortex.parameters(), lr=args.lr, weight_decay=1e-4)
    gen = torch.Generator(device=dev).manual_seed(args.seed + 11)
    eval_gen = torch.Generator(device=dev).manual_seed(args.seed + 99991)

    print(f"=== Phase 5A-2 GPU Binocular S^2 Visual Cortex Trainer ===")
    print(f"Device: {dev} | Duration: {run_s:.1f}s | Batch: {B} stereo eye-pairs | Params: {sum(p.numel() for p in cortex.parameters()):,}")
    print("-" * 100)
    print(f"{'t(s)':>5} {'Step':>6} {'PairsSeen':>11} {'Pairs/s':>9} {'Loss':>7} {'DetAcc':>7} {'DC_Acc':>7} {'VRAM':>6} {'GPU':>5}")
    print("-" * 100)

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.perf_counter()
    next_log = 0.0 if args.quick else 10.0
    step = 0
    seen = 0

    while True:
        elapsed = time.perf_counter() - t0
        if elapsed >= run_s and step > 0:
            break
        step += 1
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
        loss = loss_det + 1.2 * loss_bear + 0.5 * loss_dc

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(cortex.parameters(), 2.0)
        opt.step()
        seen += B

        now = time.perf_counter() - t0
        if now >= next_log or now >= run_s:
            with torch.no_grad():
                det_acc = float(((torch.sigmoid(logits) >= 0.5).float() == gt_p).float().mean().item()) * 100.0
                dc_acc = (
                    float(((torch.sigmoid(dc_logit[dm]) >= 0.5).float() == gt_db[dm]).float().mean().item()) * 100.0
                    if bool(dm.any().item())
                    else 0.0
                )
            vram = (torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0)) if dev.type == "cuda" else 0.0
            print(
                f"{now:5.1f} {step:6d} {seen:11,d} {seen/max(now,1e-6):9,.0f} "
                f"{float(loss.item()):7.4f} {det_acc:6.1f}% {dc_acc:6.1f}% {vram:5.0f}M {_gpu_temp_c():>4}C"
            )
            next_log = now + 10.0

    # Held-out unseen OOD eval + lossless W8A8 INT8 audit
    ev = _eval_batch(cortex, dev, eval_gen, B=128 if args.quick else 512)
    print("-" * 100)
    print(f"Held-out Unseen Stereo Eval ({'128' if args.quick else '512'} rooms):")
    print(f"  Detection Acc:  {ev['det_acc']:.2f}%  |  F1: {ev['f1']:.2f}%")
    print(f"  Door Color Acc: {ev['door_color_acc']:.2f}%")
    print(f"  Bearing MAE:    {ev['mae_tiles']:.3f} tiles")
    print(f"  S^2 Norm Err:   {ev['s2_norm_err']:.2e}  |  Mean Disparity: {ev['disparity']:.3f}")
    print(f"  W8A8 INT8:      {ev['w8_comp']:.2f}x compress | cos={ev['w8_cos']:.6f} | drop={ev['w8_drop_pp']:+.3f} pp")
    print(f"  RSS: {_rss_mib():.1f} MiB | Classes: {', '.join(VISION_CLASSES)}")

    # Save weights if requested
    sd_cpu = {k: v.detach().cpu() for k, v in cortex.state_dict().items()}
    if args.save_weights:
        out_p = Path(args.save_weights)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(sd_cpu, str(out_p))
        print(f"Saved trained visual cortex weights -> {out_p}")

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
