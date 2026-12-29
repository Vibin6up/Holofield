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
"""Benchmark Layer 0-2 mammalian brains (bytes, CPU/CUDA latency) & NNT length gen."""

from __future__ import annotations

import argparse
import time
import torch

from holofield.connectome import MarmosetBrain
from holofield.marmoset_world import DualMarmosetWorld
from holofield.spinor_math import quat_mul


def bench_layers(steps: int = 20) -> None:
    print("=== Holofield Mammalian Layer Footprints & Step Latency ===")
    for layer, label in ((0, "SubcorticalCore"), (1, "EmbodiedMammal"), (2, "CommunicatingMarmoset")):
        b = MarmosetBrain(name=label, layer=layer, seed=42)
        t0 = time.perf_counter()
        for _ in range(steps):
            b.step_brain()
        dt_ms = (time.perf_counter() - t0) * 1000.0 / steps
        print(f"Layer {layer} {label:22s} | ganglia={len(b.specs):2d} | active={b.active_core_bytes / 1024:6.1f} KiB | {dt_ms:6.2f} ms/step (CPU)")


def bench_nnt_parity_and_cuda(batch: int = 1024, seq_len: int = 1000) -> None:
    print("\n=== NNT-Style Parity Length Gen (1-40 -> 1,000) ===")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gen = torch.Generator(device="cpu").manual_seed(7)
    bits = torch.randint(0, 2, (batch, seq_len), generator=gen).to(device)
    flip = torch.tensor([0.0, 0.0, 0.0, 1.0], device=device, dtype=torch.float32)
    q = torch.zeros((batch, 4), device=device, dtype=torch.float32)
    q[:, 0] = 1.0
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for t in range(seq_len):
        mask = bits[:, t].unsqueeze(-1) == 1
        q_next = quat_mul(flip.unsqueeze(0).expand_as(q), q)
        q = torch.where(mask, q_next, q)
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    pred_odd = q[:, 3].abs() > 0.5
    true_odd = (bits.sum(dim=1) % 2) == 1
    acc = float((pred_odd == true_odd).float().mean().item())
    print(f"Device={device} | batch={batch} | len={seq_len} | acc={acc * 100:.2f}% | elapsed={elapsed_ms:.2f} ms | max_norm_err={float((q.norm(dim=-1)-1).abs().max().item()):.2e}")


def bench_dual_marmoset_world(steps: int = 48) -> None:
    print("\n=== Dual-Marmoset World (Plain UTF-8 Micro-English + 4D Hyper-Room) ===")
    w = DualMarmosetWorld(seed=20261227)
    t0 = time.perf_counter()
    for _ in range(steps):
        w.step()
    dt_ms = (time.perf_counter() - t0) * 1000.0 / steps
    ok, _ = w.judge.judge_transcript(w.dialogue_log)
    r4 = w.run_4d_hyper_room_check()
    print(f"steps={steps} | {dt_ms:.2f} ms/tick | turns={len(w.dialogue_log)} | judge_ok={ok} | overlaps={w.channel.turn_ctrl.overlap_count} | base_drift={w.lex_a.max_base_drift():.1e} | 4D_origin_err={r4['origin_err']:.1e}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    steps = 12 if args.quick else 40
    batch = 512 if args.quick else 4096
    bench_layers(steps=steps)
    bench_nnt_parity_and_cuda(batch=batch, seq_len=1000)
    bench_dual_marmoset_world(steps=48 if args.quick else 120)


if __name__ == "__main__":
    main()
