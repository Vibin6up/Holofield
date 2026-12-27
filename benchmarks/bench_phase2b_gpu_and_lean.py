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
"""Phase 2B Benchmark: SM_86 zero-spill CUDA SU(2) kernels, B=4096 GPU world & Lean 4.14."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
from pathlib import Path
from typing import Dict

import torch

from holofield.cuda_kernels import compile_and_audit_sm86_kernels, cuda_ext_status, su2_cayley_fused_loops
from holofield.gpu_batched_world import BatchedGPUMarmosetWorld
from holofield.holosphere import build_directed_simplex_edges
from holofield.spinor_math import random_unit_su2

REPO_ROOT = Path(__file__).resolve().parent.parent
LEAN_DIR = REPO_ROOT / "lean" / "HolofieldInvariants"


def verify_spec_lock() -> Dict[str, object]:
    lock_path = LEAN_DIR / "SPEC_LOCK.json"
    if not lock_path.exists():
        return {"ok": False, "reason": "SPEC_LOCK.json missing"}
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    for fname, expected_sha in lock.get("files", {}).items():
        fp = LEAN_DIR / fname
        if not fp.exists():
            return {"ok": False, "reason": f"missing {fname}"}
        actual = hashlib.sha256(fp.read_bytes()).hexdigest()
        if actual != expected_sha:
            return {"ok": False, "reason": f"SHA-256 mismatch on {fname}"}
        txt = fp.read_text(encoding="utf-8")
        # Strip Lean line comments before checking for banned proof placeholders
        code_only = re.sub(r"--.*", "", txt)
        for banned in ("sorry", "admit", "axiom"):
            if re.search(rf"\b{banned}\b", code_only):
                return {"ok": False, "reason": f"banned token '{banned}' in {fname}"}
    return {"ok": True, "files": len(lock.get("files", {})), "lean_version": lock.get("lean_version")}


def bench_su2_kernel(batch_size: int = 4096, n_spins: int = 32, loops: int = 32) -> Dict[str, object]:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = torch.Generator(device="cpu").manual_seed(2026)
    src_idx, _ = build_directed_simplex_edges(n_spins, 6, generator=gen, simplex_bias=0.85)
    state = random_unit_su2((batch_size, n_spins), generator=gen, dtype=torch.float32).to(dev)
    anchor = state.clone()
    src_idx = src_idx.to(dev)
    j_sparse = (torch.randn((n_spins, 6), generator=gen, dtype=torch.float32) * (0.20 / math.sqrt(6.0))).to(dev)
    active = torch.ones((n_spins,), dtype=torch.float32, device=dev)
    omega = (0.35 * (0.5 + torch.rand((n_spins,), generator=gen, dtype=torch.float32))).to(dev)

    # Warm up
    out_fused = su2_cayley_fused_loops(state, anchor, src_idx, j_sparse, active, omega, loops, 0.1, 0.25, 0.65)
    out_ref = su2_cayley_fused_loops(state, anchor, src_idx, j_sparse, active, omega, loops, 0.1, 0.25, 0.65, force_ref=True)
    max_diff = float((out_fused - out_ref).abs().max().item())
    max_norm_err = float((out_fused.norm(dim=-1) - 1.0).abs().max().item())

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    for _ in range(5):
        _ = su2_cayley_fused_loops(state, anchor, src_idx, j_sparse, active, omega, loops, 0.1, 0.25, 0.65)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t_fused = (time.perf_counter() - t0) / 5.0

    t1 = time.perf_counter()
    for _ in range(5):
        _ = su2_cayley_fused_loops(state, anchor, src_idx, j_sparse, active, omega, loops, 0.1, 0.25, 0.65, force_ref=True)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t_ref = (time.perf_counter() - t1) / 5.0

    return {
        "device": str(dev),
        "batch_size": batch_size,
        "n_spins": n_spins,
        "loops": loops,
        "fused_ms": round(t_fused * 1000.0, 3),
        "ref_ms": round(t_ref * 1000.0, 3),
        "speedup": round(t_ref / max(1e-9, t_fused), 2),
        "max_parity_diff": max_diff,
        "max_norm_err": max_norm_err,
        "spin_steps_per_sec": round((batch_size * n_spins * loops) / max(1e-9, t_fused), 1),
    }


def run_phase2b_benchmark(quick: bool = False) -> Dict[str, object]:
    use_cuda = torch.cuda.is_available()
    b_world = 64 if (quick or not use_cuda) else 4096
    b_kern = 256 if (quick or not use_cuda) else 4096
    steps = 40 if quick else 120

    audit = compile_and_audit_sm86_kernels()
    ext_stat = cuda_ext_status()
    kern = bench_su2_kernel(batch_size=b_kern, n_spins=32, loops=32)

    w_cont = BatchedGPUMarmosetWorld(batch_size=b_world, control_mode="contingent", seed=2026)
    w_yoke = BatchedGPUMarmosetWorld(batch_size=b_world, control_mode="yoked", seed=2026)
    res_c = w_cont.run_rollout(steps=steps)
    res_y = w_yoke.run_rollout(steps=steps)

    return {
        "cuda_ext": ext_stat,
        "ptxas_audit": audit,
        "su2_kernel": kern,
        "batched_world_contingent": res_c,
        "batched_world_yoked": res_y,
        "spec_lock": verify_spec_lock(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Holofield Phase 2B GPU & Lean Benchmark")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run_phase2b_benchmark(quick=args.quick), indent=2))


if __name__ == "__main__":
    main()
