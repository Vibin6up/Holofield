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
"""RTX 3090 GPU trainer for BinocularS2VisualCortex S^2-V2.1 (BC3HW, 0 LayerNorm, 0 buried MLPs).

Trains Left & Right V1 S^2 Kadanoff block-spin sheets end-to-end on randomized
true-occluded 24x24 stereo RGB 4-room scenes:
  - Presence detection (8 classes, BCEWithLogitsLoss)
  - Retinotopic (dx, dy) bearing regression (masked Smooth-L1 via 1x1 vMF spatial softmax)
  - Door red/blue color classification (static masked BCEWithLogitsLoss)
  - Door & switch lock-state classification (static masked BCEWithLogitsLoss)
Uses strictly disjoint val_seed (model selection) and test_seed (final reported eval),
plus a real DualMarmosetWorld render_binocular_eye_views sim-to-live verification gate.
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
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

from holofield.marmoset_world import DualMarmosetWorld
from holofield.vision import (
    VISION_CLASSES,
    BinocularS2VisualCortex,
    generate_gpu_binocular_batch,
    quantize_visual_cortex_w8a8,
    render_binocular_eye_views,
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


def apply_light_aug(el: Tensor, er: Tensor, gen: torch.Generator) -> Tuple[Tensor, Tensor]:
    """Photometric light augmentation on inputs only: random gain [0.75, 1.30] + mild noise."""
    B = el.shape[0]
    dev = el.device
    gain = 0.75 + 0.55 * torch.rand((B, 1, 1, 1), generator=gen, device=dev)
    el_a = el * gain
    er_a = er * gain
    use_n = (torch.rand((B, 1, 1, 1), generator=gen, device=dev) < 0.50).float()
    if el.device.type == "cuda":
        el_a = el_a + use_n * 0.05 * torch.randn(el.shape, generator=gen, device=dev)
        er_a = er_a + use_n * 0.05 * torch.randn(er.shape, generator=gen, device=dev)
    else:
        el_a = el_a + use_n * 0.05 * torch.randn(el.shape, generator=gen)
        er_a = er_a + use_n * 0.05 * torch.randn(er.shape, generator=gen)
    return el_a.clamp(0.0, 1.0), er_a.clamp(0.0, 1.0)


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
        el, er, gt_p, gt_off, gt_db, gt_dm, gt_dl, gt_sl = generate_gpu_binocular_batch(
            B, dev, gen, return_lock_states=True
        )
        out = cortex(el, er)
        logits = out["logits"]  # type: ignore[assignment]
        bxy = out["bearing_xy"]  # type: ignore[assignment]
        dc_logit = out["door_color_logit"]  # type: ignore[assignment]
        dl_logit = out["door_locked_logit"]  # type: ignore[assignment]
        sl_logit = out["switch_locked_logit"]  # type: ignore[assignment]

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
        dm_l = dm & (gt_dl > 0.5)
        dc_acc = (
            float(((torch.sigmoid(dc_logit[dm_l]) >= 0.5).float() == gt_db[dm_l]).float().mean().item()) * 100.0
            if bool(dm_l.any().item())
            else 0.0
        )
        dl_acc = (
            float(((torch.sigmoid(dl_logit[dm]) >= 0.5).float() == gt_dl[dm]).float().mean().item()) * 100.0
            if bool(dm.any().item())
            else 0.0
        )
        sm = gt_p[:, 5] > 0.5
        sl_acc = (
            float(((torch.sigmoid(sl_logit[sm]) >= 0.5).float() == gt_sl[sm]).float().mean().item()) * 100.0
            if bool(sm.any().item())
            else 0.0
        )
        # BC3HW: unit-sphere norm is strictly along dim=2
        norm_err = max(float((h.norm(dim=2) - 1.0).abs().max().item()) for h in out["hiddens"])  # type: ignore[union-attr]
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
        "door_lock_acc": dl_acc,
        "sw_lock_acc": sl_acc,
        "s2_norm_err": norm_err,
        "outlier_ratio": outlier,
        "disparity": disp,
        "eq_loss": eq_loss,
        "fp_loss": fp_loss,
        "w8_comp": float(w8["compression_ratio"]) if w8 is not None else 0.0,
        "w8_cos": float(w8["cosine_sim"]) if w8 is not None else 0.0,
        "w8_drop_pp": float(w8["acc_drop_pp"]) if w8 is not None else 0.0,
    }


def collect_real_4room_frames(n_frames: int = 256, seed: int = 202699) -> Dict[str, Tensor]:
    """Collect real stereo frames from DualMarmosetWorld(layout='4room') via render_binocular_eye_views.

    Balances Partner-A (teal) & Partner-B (orchid) observations, locked & unlocked doors/switches,
    and red & blue required door colors.
    """
    half = max(1, n_frames // 2)
    w = DualMarmosetWorld(seed=seed, stage="D5", layout="4room", brain_layer=3)
    rng_py = w.rng.py("real_eval")
    door_objs = [o for o in w.objects if o.kind == "door"]
    gate_objs = [o for o in w.objects if o.kind == "gate"]
    sw_objs = [o for o in w.objects if o.kind == "switch"]

    els: List[Tensor] = []
    ers: List[Tensor] = []
    gt_ps: List[Tensor] = []
    gt_offs: List[Tensor] = []
    gt_dbs: List[float] = []
    gt_dms: List[float] = []
    gt_dls: List[float] = []
    gt_sls: List[float] = []
    partner_is_a_list: List[float] = []

    for i in range(n_frames):
        # Synchronize ALL doors (west_door & east_door), gates, and switches
        d_locked = (i % 4 != 0)
        d_color = "blue" if ((i // 2) % 2 == 0) else "red"
        for d_obj in door_objs:
            d_obj.locked = d_locked
            d_obj.color = d_color
        w.gates_locked = (i % 3 != 0)
        for g_obj in gate_objs:
            g_obj.locked = w.gates_locked
        for s_obj in sw_objs:
            s_obj.locked = w.gates_locked
        # Place agents across the 4-room map, ensuring frequent partner co-visibility
        if i % 3 == 0:
            base_x = rng_py.uniform(1.5, 14.5)
            base_y = rng_py.uniform(1.5, 10.5)
            w.brain_a.position = [base_x, base_y]
            w.brain_b.position = [
                max(0.8, min(15.2, base_x + rng_py.uniform(-2.8, 2.8))),
                max(0.8, min(11.2, base_y + rng_py.uniform(-2.4, 2.4))),
            ]
        elif i % 3 == 1:
            # Near door/switch corridor
            w.brain_a.position = [rng_py.uniform(2.5, 7.2), rng_py.uniform(2.0, 6.8)]
            w.brain_b.position = [rng_py.uniform(2.5, 7.2), rng_py.uniform(2.0, 6.8)]
        else:
            w.brain_a.position = [rng_py.uniform(1.0, 15.0), rng_py.uniform(1.0, 11.0)]
            w.brain_b.position = [rng_py.uniform(1.0, 15.0), rng_py.uniform(1.0, 11.0)]

        see_partner_a = i >= half
        if see_partner_a:
            el, er, gt, off = render_binocular_eye_views(
                w.brain_b.position, w, partner_pos=w.brain_a.position, partner_is_a=True, return_offsets=True
            )
        else:
            el, er, gt, off = render_binocular_eye_views(
                w.brain_a.position, w, partner_pos=w.brain_b.position, partner_is_a=False, return_offsets=True
            )
        els.append(el)
        ers.append(er)
        gt_ps.append(torch.tensor([float(gt.get(c, 0.0)) for c in VISION_CLASSES], dtype=torch.float32))
        gt_offs.append(torch.tensor([list(off.get(c, (0.0, 0.0))) for c in VISION_CLASSES], dtype=torch.float32))
        gt_dbs.append(1.0 if d_color == "blue" else 0.0)
        gt_dms.append(1.0 if gt.get("door", 0.0) > 0.5 else 0.0)
        gt_dls.append(1.0 if d_locked else 0.0)
        gt_sls.append(1.0 if w.gates_locked else 0.0)
        partner_is_a_list.append(1.0 if see_partner_a else 0.0)

    return {
        "el": torch.stack(els, dim=0),
        "er": torch.stack(ers, dim=0),
        "gt_p": torch.stack(gt_ps, dim=0),
        "gt_off": torch.stack(gt_offs, dim=0),
        "gt_db": torch.tensor(gt_dbs, dtype=torch.float32),
        "gt_dm": torch.tensor(gt_dms, dtype=torch.float32),
        "gt_dl": torch.tensor(gt_dls, dtype=torch.float32),
        "gt_sl": torch.tensor(gt_sls, dtype=torch.float32),
        "partner_is_a": torch.tensor(partner_is_a_list, dtype=torch.float32),
    }


def eval_real_world_4room(model, dev: torch.device, frames: Dict[str, Tensor]) -> Dict[str, float]:
    """Evaluate any binocular vision model on real render_binocular_eye_views 4-room frames."""
    model.eval()
    with torch.no_grad():
        el = frames["el"].to(dev)
        er = frames["er"].to(dev)
        gt_p = frames["gt_p"].to(dev)
        gt_off = frames["gt_off"].to(dev)
        gt_db = frames["gt_db"].to(dev)
        gt_dm = frames["gt_dm"].to(dev)
        gt_dl = frames["gt_dl"].to(dev)
        gt_sl = frames["gt_sl"].to(dev)
        pa_flag = frames["partner_is_a"].to(dev) > 0.5

        out = model(el, er)
        logits = out["logits"]  # type: ignore[assignment]
        bxy = out["bearing_xy"]  # type: ignore[assignment]
        preds = (torch.sigmoid(logits) >= 0.5).float()
        det_acc = float((preds == gt_p).float().mean().item()) * 100.0
        tp = float(((preds == 1) & (gt_p == 1)).sum().item())
        fp = float(((preds == 1) & (gt_p == 0)).sum().item())
        fn = float(((preds == 0) & (gt_p == 1)).sum().item())
        f1 = (2.0 * tp) / max(1.0, 2.0 * tp + fp + fn) * 100.0

        # Partner-A (teal) & Partner-B (orchid) recall
        p_idx = VISION_CLASSES.index("partner")
        pa_pos = pa_flag & (gt_p[:, p_idx] > 0.5)
        pb_pos = (~pa_flag) & (gt_p[:, p_idx] > 0.5)
        pa_rec = float((preds[pa_pos, p_idx] > 0.5).float().mean().item()) * 100.0 if bool(pa_pos.any().item()) else 0.0
        pb_rec = float((preds[pb_pos, p_idx] > 0.5).float().mean().item()) * 100.0 if bool(pb_pos.any().item()) else 0.0

        mask_o = gt_p.unsqueeze(-1)
        mae_tiles = float(((bxy - gt_off).abs() * mask_o).sum().item() / mask_o.sum().clamp_min(1.0).item()) * 4.8

        dm = gt_dm > 0.5
        dm_l = dm & (gt_dl > 0.5)
        dc_logit = out["door_color_logit"]  # type: ignore[assignment]
        dc_acc = (
            float(((torch.sigmoid(dc_logit[dm_l]) >= 0.5).float() == gt_db[dm_l]).float().mean().item()) * 100.0
            if bool(dm_l.any().item())
            else 0.0
        )
        dl_acc = 0.0
        if "door_locked_logit" in out and bool(dm.any().item()):
            dl_logit = out["door_locked_logit"]  # type: ignore[assignment]
            dl_acc = float(((torch.sigmoid(dl_logit[dm]) >= 0.5).float() == gt_dl[dm]).float().mean().item()) * 100.0
        sm = gt_p[:, 5] > 0.5
        sl_acc = 0.0
        if "switch_locked_logit" in out and bool(sm.any().item()):
            sl_logit = out["switch_locked_logit"]  # type: ignore[assignment]
            sl_acc = float(((torch.sigmoid(sl_logit[sm]) >= 0.5).float() == gt_sl[sm]).float().mean().item()) * 100.0

    return {
        "det_acc": det_acc,
        "f1": f1,
        "partner_a_recall": pa_rec,
        "partner_b_recall": pb_rec,
        "door_color_acc": dc_acc,
        "door_lock_acc": dl_acc,
        "sw_lock_acc": sl_acc,
        "mae_tiles": mae_tiles,
        "n_pa": float(int(pa_pos.sum().item())),
        "n_pb": float(int(pb_pos.sum().item())),
        "n_door": float(int(dm.sum().item())),
        "n_sw": float(int(sm.sum().item())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BinocularS2VisualCortex S^2-V2.1 on RTX 3090")
    parser.add_argument("--seconds", type=float, default=120.0)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=4.0e-3)
    parser.add_argument("--seed", type=int, default=202651)
    parser.add_argument("--eval-every", type=float, default=20.0)
    parser.add_argument("--aug", action="store_true", help="Enable light photometric augmentation (gain + noise)")
    parser.add_argument("--mono", action="store_true", help="Use SM_86 stage mono-kernel")
    parser.add_argument("--cuda-graph", action="store_true", help="Capture full step in one static CUDA Graph")
    parser.add_argument("--dilated", action="store_true", help="Alternate dilation=1/2 across ticks")
    parser.add_argument("--mean-field", action="store_true", help="Add global mean-field coupling (42p)")
    parser.add_argument("--boundary-ste", action="store_true", help="Enable zero-param graph-safe Boundary STE (T2)")
    parser.add_argument("--dt", type=float, default=0.1, help="BAOAB sampling interval dt")
    parser.add_argument("--alpha", type=float, default=2.2, help="BAOAB critical damping alpha")
    parser.add_argument("--k-ticks", type=int, default=2, help="Inner physics ticks per stage")
    parser.add_argument("--save-weights", type=str, default="")
    parser.add_argument("--log-jsonl", type=str, default="")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    run_s = 3.0 if args.quick else float(args.seconds)
    B = 64 if args.quick else int(args.batch_size)
    eval_every = 1.5 if args.quick else float(args.eval_every)
    eval_B = 128 if args.quick else 512
    # Strictly disjoint seeds: val_seed for checkpoint selection, test_seed touched ONCE at the end
    val_seed = int(args.seed) + 55551
    test_seed = int(args.seed) + 99991
    min_lr = 0.05 * float(args.lr)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(args.seed)
    cortex = BinocularS2VisualCortex(
        c0=4,
        c1=5,
        k_ticks=int(args.k_ticks),
        dt=float(args.dt),
        alpha=float(args.alpha),
        use_dilated_wave=bool(args.dilated),
        use_mean_field=bool(args.mean_field),
        use_mono_kernel=bool(args.mono),
        use_boundary_ste=bool(args.boundary_ste),
        seed=args.seed,
    ).to(dev)
    gen = torch.Generator(device=dev).manual_seed(args.seed + 11)
    aug_gen = torch.Generator(device=dev).manual_seed(args.seed + 31)
    use_graph = bool(args.cuda_graph and dev.type == "cuda")
    graph_trainer = None
    if use_graph:
        from holofield.s2_cuda import CUDAGraphTrainer

        def _s2_loss(out, gp, go, gdb, gdm, gdl, gsl):
            ld = F.binary_cross_entropy_with_logits(out["logits"], gp)
            mo = gp.unsqueeze(-1)
            lb = (F.smooth_l1_loss(out["bearing_xy"], go, reduction="none") * mo).sum() / mo.sum().clamp_min(1.0)
            ds = gdm.sum().clamp_min(1.0)
            dml = gdm * gdl
            ldc = (F.binary_cross_entropy_with_logits(out["door_color_logit"], gdb, reduction="none") * dml).sum() / dml.sum().clamp_min(1.0)
            ldl = (F.binary_cross_entropy_with_logits(out["door_locked_logit"], gdl, reduction="none") * gdm).sum() / ds
            sm = gp[:, 5]
            lsl = (F.binary_cross_entropy_with_logits(out["switch_locked_logit"], gsl, reduction="none") * sm).sum() / sm.sum().clamp_min(1.0)
            return ld + 1.2 * lb + 0.5 * ldc + 0.35 * ldl + 0.35 * lsl + 0.35 * out["eq_loss"] + 0.25 * out["fp_loss"]

        def _batch_in_graph():
            el, er, gp, go, gdb, gdm, gdl, gsl = generate_gpu_binocular_batch(
                B, dev, gen, return_lock_states=True
            )
            if args.aug:
                el, er = apply_light_aug(el, er, aug_gen)
            return el, er, gp, go, gdb, gdm, gdl, gsl

        graph_trainer = CUDAGraphTrainer(
            cortex, _s2_loss, batch_size=B, lr=args.lr, device=dev, with_lock_states=True, batch_fn=_batch_in_graph
        )
        opt = graph_trainer.opt
    else:
        opt = torch.optim.AdamW(cortex.parameters(), lr=args.lr, weight_decay=1e-4)

    jsonl_fh = None
    if args.log_jsonl:
        lp = Path(args.log_jsonl)
        lp.parent.mkdir(parents=True, exist_ok=True)
        jsonl_fh = open(lp, "w", encoding="utf-8")

    print("=== Phase 5A-3 GPU Binocular S^2-V2.1 (BC3HW) Visual Cortex Trainer ===")
    print(
        f"Device: {dev} | Duration: {run_s:.1f}s | Batch: {B} | Aug: {args.aug} | "
        f"LR: {args.lr:.2e}->{min_lr:.2e} | val_seed={val_seed} test_seed={test_seed} | "
        f"Params: {sum(p.numel() for p in cortex.parameters()):,}"
    )
    print("-" * 134)
    print(
        f"{'t(s)':>6} {'Step':>6} {'PairsSeen':>11} {'Pairs/s':>9} {'LR':>8} {'Loss':>7} "
        f"{'ValDet':>7} {'ValF1':>7} {'ValDC':>7} {'ValDL':>7} {'MAE(t)':>7} {'VRAM':>6} {'GPU':>5} {'Best':>4}"
    )
    print("-" * 134)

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
            if graph_trainer is not None:
                # Batch generation runs inside the static CUDA Graph via batch_fn!
                graph_trainer.lr_t.fill_(float(lr_now))
                graph_trainer.graph.replay()
                loss = graph_trainer.loss_out
            else:
                el, er, gt_p, gt_off, gt_db, gt_dm, gt_dl, gt_sl = generate_gpu_binocular_batch(
                    B, dev, gen, return_lock_states=True
                )
                if args.aug:
                    el, er = apply_light_aug(el, er, aug_gen)
                out = cortex(el, er)
                logits = out["logits"]  # type: ignore[assignment]
                bxy = out["bearing_xy"]  # type: ignore[assignment]
                dc_logit = out["door_color_logit"]  # type: ignore[assignment]
                dl_logit = out["door_locked_logit"]  # type: ignore[assignment]
                sl_logit = out["switch_locked_logit"]  # type: ignore[assignment]

                # Static masked BCE losses (zero mid-loop host sync!)
                loss_det = F.binary_cross_entropy_with_logits(logits, gt_p)
                mask_o = gt_p.unsqueeze(-1)
                loss_bear = (F.smooth_l1_loss(bxy, gt_off, reduction="none") * mask_o).sum() / mask_o.sum().clamp_min(1.0)
                dm_sum = gt_dm.sum().clamp_min(1.0)
                dm_locked = gt_dm * gt_dl
                loss_dc = (F.binary_cross_entropy_with_logits(dc_logit, gt_db, reduction="none") * dm_locked).sum() / dm_locked.sum().clamp_min(1.0)
                loss_dl = (F.binary_cross_entropy_with_logits(dl_logit, gt_dl, reduction="none") * gt_dm).sum() / dm_sum
                sm = gt_p[:, 5]
                loss_sl = (F.binary_cross_entropy_with_logits(sl_logit, gt_sl, reduction="none") * sm).sum() / sm.sum().clamp_min(1.0)
                eq_loss = out["eq_loss"]  # type: ignore[assignment]
                fp_loss = out["fp_loss"]  # type: ignore[assignment]
                loss = loss_det + 1.2 * loss_bear + 0.5 * loss_dc + 0.35 * loss_dl + 0.35 * loss_sl + 0.35 * eq_loss + 0.25 * fp_loss

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(cortex.parameters(), 2.0)
                opt.step()
            seen += B

            now = time.perf_counter() - t0
            if now >= next_eval or now >= run_s:
                ev = _eval_batch(cortex, dev, val_seed, B=eval_B, do_w8=False)
                score = ev["det_acc"] + 0.10 * ev["door_lock_acc"] + 0.10 * ev["sw_lock_acc"] - 8.0 * ev["mae_tiles"]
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
                        "door_lock_acc": ev["door_lock_acc"],
                        "sw_lock_acc": ev["sw_lock_acc"],
                        "mae_tiles": ev["mae_tiles"],
                    }
                vram = (torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0)) if dev.type == "cuda" else 0.0
                rss = _rss_mib()
                temp_s = _gpu_temp_c()
                loss_val = float(loss.item())
                pps = seen / max(now, 1e-6)
                print(
                    f"{now:6.1f} {step:6d} {seen:11,d} {pps:9,.0f} {lr_now:8.2e} {loss_val:7.4f} "
                    f"{ev['det_acc']:6.2f}% {ev['f1']:6.2f}% {ev['door_color_acc']:6.2f}% {ev['door_lock_acc']:6.2f}% "
                    f"{ev['mae_tiles']:7.3f} {vram:5.0f}M {temp_s:>4}C {'*' if is_best else '':>4}",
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
                        "val_det_acc": round(ev["det_acc"], 4),
                        "val_f1": round(ev["f1"], 4),
                        "val_door_color_acc": round(ev["door_color_acc"], 4),
                        "val_door_lock_acc": round(ev["door_lock_acc"], 4),
                        "val_sw_lock_acc": round(ev["sw_lock_acc"], 4),
                        "val_mae_tiles": round(ev["mae_tiles"], 5),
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

    if best_sd_cpu is not None:
        cortex.load_state_dict(best_sd_cpu)
        print("-" * 134)
        print(
            f"Restored best val checkpoint: t={best_meta['t_s']:.1f}s | step={int(best_meta['step'])} | "
            f"pairs={int(best_meta['pairs_seen']):,d} | val_det={best_meta['det_acc']:.2f}% "
            f"val_dl={best_meta['door_lock_acc']:.2f}% val_sl={best_meta['sw_lock_acc']:.2f}% "
            f"val_mae={best_meta['mae_tiles']:.3f}t"
        )

    # Disjoint test_seed final eval + K=2x + full W8A8 INT8 audit
    ev = _eval_batch(cortex, dev, test_seed, B=eval_B, do_w8=True)
    cortex.eval()
    with torch.no_grad():
        g_k = torch.Generator(device=dev).manual_seed(test_seed)
        el_k, er_k, gt_pk, gt_offk, _, _ = generate_gpu_binocular_batch(eval_B, dev, g_k)
        k_eval = 2 * int(args.k_ticks)
        o4 = cortex(el_k, er_k, k_override=k_eval)
        p4 = (torch.sigmoid(o4["logits"]) >= 0.5).float()  # type: ignore[arg-type]
        k4_det = float((p4 == gt_pk).float().mean().item()) * 100.0
        m_ok = gt_pk.unsqueeze(-1)
        k4_mae = float(((o4["bearing_xy"] - gt_offk).abs() * m_ok).sum().item() / m_ok.sum().clamp_min(1.0).item()) * 4.8  # type: ignore[operator]
        k4_eq = float(o4["eq_loss"].item())  # type: ignore[union-attr]
        k4_fp = float(o4["fp_loss"].item())  # type: ignore[union-attr]

    # Real-world 4-room sim-to-live evaluation via render_binocular_eye_views
    real_frames = collect_real_4room_frames(n_frames=256, seed=test_seed + 404)
    real_m = eval_real_world_4room(cortex, dev, real_frames)

    print("-" * 134)
    print(f"Final Disjoint Test Eval ({eval_B} synth rooms, test_seed={test_seed}):")
    print(f"  Detection Acc:  {ev['det_acc']:.2f}%  |  F1: {ev['f1']:.2f}%  |  Bearing MAE: {ev['mae_tiles']:.3f} tiles")
    print(f"  Door Color:     {ev['door_color_acc']:.2f}%  |  Door Lock: {ev['door_lock_acc']:.2f}%  |  Switch Lock: {ev['sw_lock_acc']:.2f}%")
    print(f"  S^2 Norm Err:   {ev['s2_norm_err']:.2e}  |  Outlier max/rms: {ev['outlier_ratio']:.3f}x  |  Mean Disparity: {ev['disparity']:.3f}")
    print(f"  K=2x (k:{int(args.k_ticks)}->{k_eval}):  Det={k4_det:.2f}% | MAE={k4_mae:.3f}t | eq: {ev['eq_loss']:.4f}->{k4_eq:.4f} | fp: {ev['fp_loss']:.5f}->{k4_fp:.5f}")
    print(f"  Full W8A8 INT8: {ev['w8_comp']:.2f}x compress | cos={ev['w8_cos']:.6f} | drop={ev['w8_drop_pp']:+.3f} pp")
    print(f"Real-World 4-Room Sim-to-Live Eval (256 render_binocular_eye_views frames):")
    print(
        f"  Det={real_m['det_acc']:.2f}% | F1={real_m['f1']:.2f}% | MAE={real_m['mae_tiles']:.3f}t | "
        f"Partner-A(teal)={real_m['partner_a_recall']:.2f}% (n={int(real_m['n_pa'])}) | "
        f"Partner-B(orchid)={real_m['partner_b_recall']:.2f}% (n={int(real_m['n_pb'])})"
    )
    print(
        f"  DoorColor={real_m['door_color_acc']:.2f}% (n={int(real_m['n_door'])}) | "
        f"DoorLock={real_m['door_lock_acc']:.2f}% | SwLock={real_m['sw_lock_acc']:.2f}% (n={int(real_m['n_sw'])})"
    )
    print(f"  RSS: {_rss_mib():.1f} MiB | Total Seen: {seen:,d} pairs | Classes: {', '.join(VISION_CLASSES)}")

    sd_cpu = best_sd_cpu if best_sd_cpu is not None else {k: v.detach().cpu() for k, v in cortex.state_dict().items()}
    if args.save_weights:
        out_p = Path(args.save_weights)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(sd_cpu, str(out_p))
        print(f"Saved best trained visual cortex weights -> {out_p}")

    # Closed-loop pure --pixel-only DualMarmosetWorld smoke test (ZERO symbolic coords!)
    w = DualMarmosetWorld(seed=args.seed, stage="D5", layout="4room", brain_layer=3, pixel_only=True)
    w.brain_a.vision = BinocularS2VisualCortex(
        c0=4, c1=5, k_ticks=int(args.k_ticks), dt=float(args.dt), alpha=float(args.alpha),
        use_dilated_wave=bool(args.dilated), use_mean_field=bool(args.mean_field), seed=args.seed,
    )
    w.brain_b.vision = BinocularS2VisualCortex(
        c0=4, c1=5, k_ticks=int(args.k_ticks), dt=float(args.dt), alpha=float(args.alpha),
        use_dilated_wave=bool(args.dilated), use_mean_field=bool(args.mean_field), seed=args.seed,
    )
    w.brain_a.vision.load_state_dict(sd_cpu, strict=True)
    w.brain_b.vision.load_state_dict(sd_cpu, strict=True)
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
