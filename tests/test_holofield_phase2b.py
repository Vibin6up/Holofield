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
"""Phase 2B tests: SM_86 zero-spill CUDA SU(2) kernels, GPU batched world, and Lean 4.14."""

from __future__ import annotations

import math
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.bench_phase2b_gpu_and_lean import run_phase2b_benchmark, verify_spec_lock
from holofield.cuda_kernels import compile_and_audit_sm86_kernels, su2_cayley_fused_loops, su2_ghrr_bind_decay
from holofield.gpu_batched_world import BatchedGPUMarmosetWorld
from holofield.holosphere import build_directed_simplex_edges
from holofield.marmoset_world import DualMarmosetWorld
from holofield.spinor_math import random_unit_su2


def _find_lake() -> str | None:
    found = shutil.which("lake")
    if found:
        return found
    cand = Path.home() / ".elan" / "bin" / "lake"
    return str(cand) if cand.exists() else None


class TestHolofieldPhase2B(unittest.TestCase):
    def test_p2b_01_sm86_cuda_kernel_parity_zero_spill_and_norm(self) -> None:
        audit = compile_and_audit_sm86_kernels()
        if audit.get("available"):
            self.assertTrue(audit.get("compiled"), f"SM_86 cubin failed: {audit.get('reason')}")
            self.assertTrue(audit.get("zero_spill"), f"Non-zero register spill: {audit.get('kernels')}")

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gen = torch.Generator(device="cpu").manual_seed(77)
        n_spins = 32
        src_idx, _ = build_directed_simplex_edges(n_spins, 6, generator=gen, simplex_bias=0.85)
        state = random_unit_su2((128, n_spins), generator=gen, dtype=torch.float32).to(dev)
        anchor = state.clone()
        j_sp = (torch.randn((n_spins, 6), generator=gen, dtype=torch.float32) * (0.20 / math.sqrt(6.0))).to(dev)
        act = torch.ones((n_spins,), dtype=torch.float32, device=dev)
        omega = (0.35 * (0.5 + torch.rand((n_spins,), generator=gen, dtype=torch.float32))).to(dev)

        out_f = su2_cayley_fused_loops(state, anchor, src_idx.to(dev), j_sp, act, omega, 16, 0.1, 0.25, 0.65)
        out_r = su2_cayley_fused_loops(state, anchor, src_idx.to(dev), j_sp, act, omega, 16, 0.1, 0.25, 0.65, force_ref=True)
        self.assertLessEqual(float((out_f - out_r).abs().max().item()), 1e-5)
        self.assertLessEqual(float((out_f.norm(dim=-1) - 1.0).abs().max().item()), 1e-5)

    def test_p2b_02_su2_ghrr_wave_kernel_parity(self) -> None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gen = torch.Generator(device="cpu").manual_seed(88)
        field = torch.randn((64, 512, 4), generator=gen, dtype=torch.float32).to(dev) * 0.1
        role = random_unit_su2((512,), generator=gen, dtype=torch.float32).to(dev)
        pkt = random_unit_su2((64, 512), generator=gen, dtype=torch.float32).to(dev)

        out_f = su2_ghrr_bind_decay(field, role, pkt, gain=0.5, decay=0.92)
        out_r = su2_ghrr_bind_decay(field, role, pkt, gain=0.5, decay=0.92, force_ref=True)
        self.assertLessEqual(float((out_f - out_r).abs().max().item()), 1e-5)

    def test_p2b_03_batched_gpu_world_contingent_beats_yoked_and_exports_weights(self) -> None:
        b = 128 if torch.cuda.is_available() else 32
        w_c = BatchedGPUMarmosetWorld(batch_size=b, control_mode="contingent", seed=2026)
        w_y = BatchedGPUMarmosetWorld(batch_size=b, control_mode="yoked", seed=2026)
        rc = w_c.run_rollout(steps=80)
        ry = w_y.run_rollout(steps=80)
        self.assertGreater(float(rc["mean_grounded_acc"]), float(ry["mean_grounded_acc"]) + 0.15)
        self.assertGreater(int(rc["total_doors_opened"]), 0)

        # Direct weight export/import into interactive DualMarmosetWorld
        live = DualMarmosetWorld(seed=101, mode="autonomous")
        imp = w_c.import_weights_into_world(live)
        self.assertGreater(imp["imported_best_acc"], 0.6)
        self.assertEqual(tuple(live.agent_a.w_vocal.shape), (24, 34))

    def test_p2b_04_lean414_lake_build_and_zero_sorry_anti_vacuity(self) -> None:
        lean_dir = REPO_ROOT / "lean" / "HolofieldInvariants"
        lake = _find_lake()
        if lake is None:
            self.skipTest("lake not installed")
        proc = subprocess.run([lake, "build"], cwd=str(lean_dir), capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, f"lake build failed:\n{proc.stdout}\n{proc.stderr}")
        spec = verify_spec_lock()
        self.assertTrue(spec["ok"], f"SPEC_LOCK check failed: {spec}")

    def test_p2b_05_phase2b_benchmark_smoke(self) -> None:
        res = run_phase2b_benchmark(quick=True)
        self.assertTrue(res["spec_lock"]["ok"])
        self.assertLessEqual(float(res["su2_kernel"]["max_parity_diff"]), 1e-5)
        self.assertGreater(float(res["batched_world_contingent"]["mean_grounded_acc"]), float(res["batched_world_yoked"]["mean_grounded_acc"]))


if __name__ == "__main__":
    unittest.main()
