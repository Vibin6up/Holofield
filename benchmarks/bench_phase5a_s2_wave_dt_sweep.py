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
"""Empirical RTX 3090 sweep: S^2 wave-propagation (dilated, mean-field) & sampling interval (dt, k_ticks)."""

from __future__ import annotations

import argparse
import math
import time
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

from benchmarks.train_phase5a_gpu_vision import collect_real_4room_frames, eval_real_world_4room
from holofield.vision import (
    BinocularS2VisualCortex,
    generate_gpu_binocular_batch,
    quantize_visual_cortex_w8a8,
)

CONFIGS: List[Dict[str, object]] = [
    {"name": "baseline",   "dt": 0.10, "alpha": 2.2, "k": 2, "dil": False, "mf": False},
    {"name": "dilated",    "dt": 0.10, "alpha": 2.2, "k": 2, "dil": True,  "mf": False},
    {"name": "dil+mf",     "dt": 0.10, "alpha": 2.2, "k": 2, "dil": True,  "mf": True},
    {"name": "dt0.14_k2",  "dt": 0.14, "alpha": 2.2, "k": 2, "dil": True,  "mf": True},
    {"name": "dt0.18_k1",  "dt": 0.18, "alpha": 2.0, "k": 1, "dil": False, "mf": True},
    {"name": "dt0.22_k1",  "dt": 0.22, "alpha": 2.2, "k": 1, "dil": False, "mf": True},
]


def _run_cfg(
    cfg: Dict[str, object],
    dev: torch.device,
    *,
    steps: int,
    B: int,
    lr: float,
    seed: int,
    test_seed: int,
    real_frames: Dict[str, torch.Tensor],
) -> Dict[str, float]:
    torch.manual_seed(seed)
    m = BinocularS2VisualCortex(
        c0=4,
        c1=5,
        k_ticks=int(cfg["k"]),  # type: ignore[arg-type]
        dt=float(cfg["dt"]),  # type: ignore[arg-type]
        alpha=float(cfg["alpha"]),  # type: ignore[arg-type]
        use_dilated_wave=bool(cfg["dil"]),
        use_mean_field=bool(cfg["mf"]),
        seed=seed,
    ).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    min_lr = 0.05 * lr
    gen = torch.Generator(device=dev).manual_seed(seed + 11)

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        prog = (step - 1) / float(max(1, steps))
        lr_now = min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        m.train()
        el, er, gt_p, gt_off, gt_db, gt_dm, gt_dl, gt_sl = generate_gpu_binocular_batch(
            B, dev, gen, return_lock_states=True
        )
        out = m(el, er)
        loss_det = F.binary_cross_entropy_with_logits(out["logits"], gt_p)  # type: ignore[arg-type]
        mask_o = gt_p.unsqueeze(-1)
        loss_bear = (F.smooth_l1_loss(out["bearing_xy"], gt_off, reduction="none") * mask_o).sum() / mask_o.sum().clamp_min(1.0)  # type: ignore[arg-type]
        dm_sum = gt_dm.sum().clamp_min(1.0)
        dm_l = gt_dm * gt_dl
        loss_dc = (F.binary_cross_entropy_with_logits(out["door_color_logit"], gt_db, reduction="none") * dm_l).sum() / dm_l.sum().clamp_min(1.0)  # type: ignore[arg-type]
        loss_dl = (F.binary_cross_entropy_with_logits(out["door_locked_logit"], gt_dl, reduction="none") * gt_dm).sum() / dm_sum  # type: ignore[arg-type]
        sm = gt_p[:, 5]
        loss_sl = (F.binary_cross_entropy_with_logits(out["switch_locked_logit"], gt_sl, reduction="none") * sm).sum() / sm.sum().clamp_min(1.0)  # type: ignore[arg-type]
        loss = loss_det + 1.2 * loss_bear + 0.5 * loss_dc + 0.35 * loss_dl + 0.35 * loss_sl + 0.35 * out["eq_loss"] + 0.25 * out["fp_loss"]  # type: ignore[operator]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
        opt.step()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    dt_s = time.perf_counter() - t0
    pps = (steps * B) / max(dt_s, 1e-6)

    m.eval()
    eval_B = 512
    with torch.no_grad():
        tg = torch.Generator(device=dev).manual_seed(test_seed)
        el, er, gt_p, gt_off, gt_db, gt_dm, gt_dl, gt_sl = generate_gpu_binocular_batch(
            eval_B, dev, tg, return_lock_states=True
        )
        o1 = m(el, er)
        p1 = (torch.sigmoid(o1["logits"]) >= 0.5).float()  # type: ignore[arg-type]
        det1 = float((p1 == gt_p).float().mean().item()) * 100.0
        mo = gt_p.unsqueeze(-1)
        mae1 = float(((o1["bearing_xy"] - gt_off).abs() * mo).sum().item() / mo.sum().clamp_min(1.0).item()) * 4.8  # type: ignore[operator]
        nerr = max(float((h.norm(dim=2) - 1.0).abs().max().item()) for h in o1["hiddens"])  # type: ignore[union-attr]

        k_base = int(cfg["k"])  # type: ignore[arg-type]
        o2 = m(el, er, k_override=2 * k_base)
        p2 = (torch.sigmoid(o2["logits"]) >= 0.5).float()  # type: ignore[arg-type]
        det2 = float((p2 == gt_p).float().mean().item()) * 100.0

        det4 = det2
        if k_base == 1:
            o4 = m(el, er, k_override=4)
            p4 = (torch.sigmoid(o4["logits"]) >= 0.5).float()  # type: ignore[arg-type]
            det4 = float((p4 == gt_p).float().mean().item()) * 100.0

        w8 = quantize_visual_cortex_w8a8(m, el, er, gt_p)
        rm = eval_real_world_4room(m, dev, real_frames)

    return {
        "params": float(sum(p.numel() for p in m.parameters())),
        "pps": pps,
        "det": det1,
        "mae": mae1,
        "k2x": det2,
        "k2x_delta": det2 - det1,
        "k4": det4,
        "w8_drop": float(w8["acc_drop_pp"]),
        "real_det": rm["det_acc"],
        "real_mae": rm["mae_tiles"],
        "real_dc_locked": rm["door_color_acc"],
        "norm_err": nerr,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep S^2 wave propagation and dt/k_ticks")
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=4e-3)
    parser.add_argument("--seed", type=int, default=202651)
    args = parser.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_seed = int(args.seed) + 99991
    real_frames = collect_real_4room_frames(n_frames=256, seed=test_seed + 404)

    print(f"=== S^2-V2.2 Wave Propagation & Sampling Interval (dt) Sweep ({args.steps:,d} steps, B={args.batch_size}, clean) ===")
    print(
        f"{'Config':<11} {'Params':>6} {'Pairs/s':>8} {'SynthDet':>8} {'MAE(t)':>7} "
        f"{'K=2x(d)':>11} {'K=4':>7} {'W8drop':>7} {'RealDet':>8} {'RealMAE':>7} {'NormErr':>9}"
    )
    print("-" * 102)
    rows: List[Tuple[str, Dict[str, float]]] = []
    for cfg in CONFIGS:
        res = _run_cfg(
            cfg,
            dev,
            steps=args.steps,
            B=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            test_seed=test_seed,
            real_frames=real_frames,
        )
        rows.append((str(cfg["name"]), res))
        k4_s = f"{res['k4']:6.2f}%" if int(cfg["k"]) == 1 else "   n/a "
        print(
            f"{str(cfg['name']):<11} {int(res['params']):>6d} {res['pps']:>8,.0f} {res['det']:>7.2f}% "
            f"{res['mae']:>7.3f} {res['k2x']:>6.2f}%({res['k2x_delta']:+4.2f}) {k4_s} "
            f"{res['w8_drop']:>+6.2f}p {res['real_det']:>7.2f}% {res['real_mae']:>7.3f} {res['norm_err']:>9.2e}",
            flush=True,
        )


if __name__ == "__main__":
    main()
