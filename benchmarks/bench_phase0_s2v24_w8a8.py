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
"""Phase 0 Clean 5-Seed W8A8 (P1/P2/T2) & S^2-V2.4 Mono-Bwd Throughput Benchmark."""

from __future__ import annotations

import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from benchmarks.bench_phase5a_round4_mono_graph_ab import _cnn_loss_fn
from benchmarks.bench_phase5a_s2_vs_cnn_ab import BoringBinocularCNN
from holofield.s2_cuda import CUDAGraphTrainer
from holofield.verify import LOCKED_EVAL_SEEDS_10
from holofield.vision import (
    BinocularS2VisualCortex,
    generate_gpu_binocular_batch,
)


def _s2_loss_fn(out, gp, go, gdb, gdm, gdl, gsl):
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


def _run_s2_seed(seed: int, *, use_ste: bool, steps: int = 5000, B: int = 256, lr: float = 4e-3) -> Dict[str, float]:
    dev = torch.device("cuda")
    torch.manual_seed(seed)
    m = BinocularS2VisualCortex(
        c0=4, c1=5, k_ticks=1, dt=0.18, alpha=2.0,
        use_mean_field=True, use_mono_kernel=True,
        use_boundary_ste=use_ste, seed=seed,
    ).to(dev)
    gen = torch.Generator(device=dev).manual_seed(seed + 11)

    def _batch():
        return generate_gpu_binocular_batch(B, dev, gen, return_lock_states=True)

    gt = CUDAGraphTrainer(m, _s2_loss_fn, batch_size=B, lr=lr, device=dev, with_lock_states=True, batch_fn=_batch)
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    for s in range(1, steps + 1):
        prog = s / float(steps)
        lr_now = 0.05 * lr + 0.5 * (lr - 0.05 * lr) * (1.0 + np.cos(np.pi * prog))
        gt.lr_t.fill_(float(lr_now))
        gt.graph.replay()
    torch.cuda.synchronize(dev)
    dt = time.perf_counter() - t0
    pps = (steps * B) / max(dt, 1e-9)

    m.eval()
    test_gen = torch.Generator(device=dev).manual_seed(seed + 99991)
    el, er, gp, *_ = generate_gpu_binocular_batch(512, dev, test_gen, return_lock_states=True)
    with torch.no_grad():
        ofp = m(el, er, quantize=False)
        op1 = m(el, er, quantize=True, use_centered_rgb=True)
        ostk = m(el, er, quantize=True, use_centered_rgb=False)
        fp_det = float(((torch.sigmoid(ofp["logits"]) >= 0.5).float() == gp).float().mean().item()) * 100.0
        p1_det = float(((torch.sigmoid(op1["logits"]) >= 0.5).float() == gp).float().mean().item()) * 100.0
        stk_det = float(((torch.sigmoid(ostk["logits"]) >= 0.5).float() == gp).float().mean().item()) * 100.0
        norm_err = max(float((h.norm(dim=2) - 1.0).abs().max().item()) for h in ofp["hiddens"])
    return {
        "seed": float(seed),
        "pps": pps,
        "fp_det": fp_det,
        "p1_det": p1_det,
        "p1_drop": p1_det - fp_det,
        "stk_det": stk_det,
        "stk_drop": stk_det - fp_det,
        "norm_err": norm_err,
    }


def _run_cnn_speed(seed: int, steps: int = 5000, B: int = 256, lr: float = 4e-3) -> float:
    dev = torch.device("cuda")
    torch.manual_seed(seed)
    m = BoringBinocularCNN(seed=seed).to(dev)
    gen = torch.Generator(device=dev).manual_seed(seed + 11)

    def _batch():
        el, er, gp, go, gdb, gdm, _, _ = generate_gpu_binocular_batch(B, dev, gen, return_lock_states=True)
        return el, er, gp, go, gdb, gdm

    gt = CUDAGraphTrainer(m, _cnn_loss_fn, batch_size=B, lr=lr, device=dev, with_lock_states=False, batch_fn=_batch)
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    for s in range(1, steps + 1):
        prog = s / float(steps)
        lr_now = 0.05 * lr + 0.5 * (lr - 0.05 * lr) * (1.0 + np.cos(np.pi * prog))
        gt.lr_t.fill_(float(lr_now))
        gt.graph.replay()
    torch.cuda.synchronize(dev)
    return (steps * B) / max(time.perf_counter() - t0, 1e-9)


def main() -> None:
    seeds = list(LOCKED_EVAL_SEEDS_10[:5])
    print("=== Phase 0 Clean 5-Seed W8A8 (P1/P2/T2) & S^2-V2.4 Mono-Bwd Throughput Benchmark ===")
    print(f"Seeds: {seeds} | Steps: 5,000 | B=256 | Clean (0 aug)")

    rows_no_ste: List[Dict[str, float]] = []
    rows_ste: List[Dict[str, float]] = []
    for sd in seeds:
        r0 = _run_s2_seed(sd, use_ste=False)
        rows_no_ste.append(r0)
        print(f"  [No-STE  sd={sd}] {r0['pps']:9,.0f}/s | FP32={r0['fp_det']:.2f}% | P1_W8={r0['p1_det']:.2f}% ({r0['p1_drop']:+.2f} pp) | Stock_W8={r0['stk_det']:.2f}% ({r0['stk_drop']:+.2f} pp)", flush=True)
        r1 = _run_s2_seed(sd, use_ste=True)
        rows_ste.append(r1)
        print(f"  [STE(T2) sd={sd}] {r1['pps']:9,.0f}/s | FP32={r1['fp_det']:.2f}% | P1_W8={r1['p1_det']:.2f}% ({r1['p1_drop']:+.2f} pp) | Stock_W8={r1['stk_det']:.2f}% ({r1['stk_drop']:+.2f} pp)", flush=True)

    cnn_pps = _run_cnn_speed(seeds[0])
    print("-" * 104)
    print(f"No-STE  5-seed: mean_pps={np.mean([r['pps'] for r in rows_no_ste]):,.0f}/s | FP32={np.mean([r['fp_det'] for r in rows_no_ste]):.2f}% | P1_drop mean={np.mean([r['p1_drop'] for r in rows_no_ste]):+.3f} (worst {min(r['p1_drop'] for r in rows_no_ste):+.2f}) | Stock_drop mean={np.mean([r['stk_drop'] for r in rows_no_ste]):+.3f} (worst {min(r['stk_drop'] for r in rows_no_ste):+.2f})")
    print(f"STE(T2) 5-seed: mean_pps={np.mean([r['pps'] for r in rows_ste]):,.0f}/s | FP32={np.mean([r['fp_det'] for r in rows_ste]):.2f}% | P1_drop mean={np.mean([r['p1_drop'] for r in rows_ste]):+.3f} (worst {min(r['p1_drop'] for r in rows_ste):+.2f}) | Stock_drop mean={np.mean([r['stk_drop'] for r in rows_ste]):+.3f} (worst {min(r['stk_drop'] for r in rows_ste):+.2f})")
    print(f"CNN (Graph, batch_fn+fused AdamW): {cnn_pps:,.0f}/s | Ratio CNN/S2(No-STE)={cnn_pps/np.mean([r['pps'] for r in rows_no_ste]):.2f}x | CNN/S2(STE)={cnn_pps/np.mean([r['pps'] for r in rows_ste]):.2f}x")


if __name__ == "__main__":
    main()
