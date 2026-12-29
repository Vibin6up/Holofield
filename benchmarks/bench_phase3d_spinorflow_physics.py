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
"""Phase 3D benchmark: SpinorFlow physics invariants, SM_86 Adaptive-K CUDA Graph, W8A8 & Trap-5."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from holofield.cuda_kernels import (
    StaticCUDAGraphPhysicsRunner,
    compile_and_audit_sm86_kernels,
    su2_adaptive_fused_loops,
)
from holofield.growth import apply_graduated_plasticity_step, birth_dual_gradmax_spinor, graduate_or_prune_immature_spinors
from holofield.holosphere import Holosphere, HolosphereConfig
from holofield.marmoset_world import DualMarmosetWorld
from holofield.quantization import quantize_holosphere_w8a8, verify_agent_w8a8_parity
from holofield.spinor_math import random_unit_su2


def main() -> None:
    report: dict[str, object] = {}

    # 1. SM_86 zero-spill audit
    audit = compile_and_audit_sm86_kernels("sm_86")
    report["sm86_audit"] = {
        "compiled": audit.get("compiled", False),
        "zero_spill": audit.get("zero_spill", False),
        "kernels": audit.get("kernels", {}),
    }

    # 2. BAOAB K=2x extrapolation & Lyapunov kick recovery
    cfg = HolosphereConfig(
        manifold="su2", n_content=20, n_status=8, n_dormant=4, fan_in=6,
        dt=0.1, gamma=0.25, lambda_anc=0.85, j_scale=0.18,
        integrator="baoab", baoab_mu=6.0, baoab_alpha=2.2,
        use_glial_projection=True, wk_kappa=0.12, dtype=torch.float32,
    )
    hs = Holosphere(cfg, seed=2026)
    gen = torch.Generator().manual_seed(2026)
    anc = hs.sample_initial_state(batch_shape=(16,), generator=gen)
    s = hs.sample_initial_state(batch_shape=(16,), generator=gen)
    v = torch.zeros((*s.shape[:-1], 3), dtype=s.dtype)
    eq_losses, fp_losses = [], []
    for _ in range(16):
        s, v, _, eq_t, fp_t = hs.step_baoab(s, v, anc, include_fiber=False)
        eq_losses.append(float(eq_t.item()))
        fp_losses.append(float(fp_t.item()))
    s_kick = s + torch.randn(s.shape, generator=gen, dtype=s.dtype) * 0.25
    s_kick = s_kick / s_kick.norm(dim=-1, keepdim=True)
    d0 = float((s_kick - s).norm(dim=-1).mean().item())
    s_ref2, _, _ = hs.run_loops(anc, initial_state=s, steps=12, include_fiber=False, no_grad_loops=True)
    s_rec, _, _ = hs.run_loops(anc, initial_state=s_kick, steps=12, include_fiber=False, no_grad_loops=True)
    d1 = float((s_rec - s_ref2).norm(dim=-1).mean().item())
    report["baoab_stability"] = {
        "fp_loss_k8": round(fp_losses[7], 6),
        "fp_loss_k16": round(fp_losses[15], 6),
        "eq_loss_k8": round(eq_losses[7], 6),
        "eq_loss_k16": round(eq_losses[15], 6),
        "lyapunov_lambda": round(math.log(max(d1, 1e-12) / max(d0, 1e-12)) / 12.0, 4),
    }

    # 3. Static CUDA Graph Adaptive-K vs fixed-K throughput on RTX 3090
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        b_sz = 1024
        anc_b = random_unit_su2((b_sz, hs.cfg.n_max), generator=gen, dtype=torch.float32)
        s_in = anc_b + torch.randn(anc_b.shape, generator=gen, dtype=torch.float32) * 0.08
        s_in = s_in / s_in.norm(dim=-1, keepdim=True)

        runner_fixed = StaticCUDAGraphPhysicsRunner(
            batch_size=b_sz, src_idx=hs.src_idx, j_sparse=hs.j_sparse.detach(),
            active_mask=hs.active_mask, omega_z=hs.omega_vec[:, 2],
            max_steps=32, fp_tol=0.0, use_glial=True, use_baoab=True, device=dev,
        )
        runner_adap = StaticCUDAGraphPhysicsRunner(
            batch_size=b_sz, src_idx=hs.src_idx, j_sparse=hs.j_sparse.detach(),
            active_mask=hs.active_mask, omega_z=hs.omega_vec[:, 2],
            max_steps=32, fp_tol=1e-4, use_glial=True, use_baoab=True, device=dev,
        )
        for _ in range(5):
            runner_fixed.run(s_in, anc_b)
            runner_adap.run(s_in, anc_b)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(50):
            _, st_f = runner_fixed.run(s_in, anc_b)
        torch.cuda.synchronize()
        t_fixed = (time.perf_counter() - t0) / 50.0

        t0 = time.perf_counter()
        for _ in range(50):
            _, st_a = runner_adap.run(s_in, anc_b)
        torch.cuda.synchronize()
        t_adap = (time.perf_counter() - t0) / 50.0

        report["cuda_graph_adaptive_k"] = {
            "batch_size": b_sz,
            "fixed_k_mean_steps": float(st_f.float().mean().item()),
            "adaptive_k_mean_steps": round(float(st_a.float().mean().item()), 2),
            "fixed_ms": round(t_fixed * 1000.0, 3),
            "adaptive_ms": round(t_adap * 1000.0, 3),
            "speedup": round(t_fixed / max(1e-9, t_adap), 2),
        }

    # 4. W8A8 INT8 quantization parity on real grounded Marmoset contexts
    q_rep = quantize_holosphere_w8a8(hs, s)
    world = DualMarmosetWorld(seed=2026)
    ctxs, nfs = [], []
    for _ in range(120):
        world.step()
        ctxs.append(world.agent_a.last_ctx.detach().clone())
        nfs.append(world.agent_a.last_neural_feat.detach().clone())
    v_rep = verify_agent_w8a8_parity(world.agent_a, ctxs, nfs)
    report["w8a8_quantization"] = {
        "holosphere_max_abs_err": round(float(q_rep["max_abs_err"]), 6),
        "holosphere_cos_sim": round(float(q_rep["cosine_sim"]), 6),
        "outlier_ratio": round(float(q_rep["outlier_ratio"]), 4),
        "compression_ratio": round(float(q_rep["compression_ratio"]), 2),
        "agent_top1_drift_pp": round(v_rep["top1_drift_pp"], 3),
    }

    # 5. Trap-5 plasticity ratio
    hs_t5 = Holosphere(cfg, seed=99)
    slot = int(birth_dual_gradmax_spinor(hs_t5)["slot"])
    with torch.no_grad():
        hs_t5.slot_age[slot] = 5.0
        hs_t5.nmda_survival[slot] = 0.9
    graduate_or_prune_immature_spinors(hs_t5, peak_boost=1.5)
    j0 = hs_t5.j_sparse.detach().clone()
    apply_graduated_plasticity_step(hs_t5, torch.ones_like(hs_t5.j_sparse) * 0.1, base_eta=0.05)
    d_new = float((hs_t5.j_sparse[slot] - j0[slot]).abs().mean().item())
    d_old = float((hs_t5.j_sparse[0] - j0[0]).abs().mean().item())
    report["trap5_plasticity_ratio"] = round(d_new / max(1e-12, d_old), 2)

    # 6. Parallel vs sequential O(1) equivalence
    anc_seq = torch.stack([hs.sample_initial_state(generator=gen) for _ in range(32)], dim=0)
    st_par, ro_par = hs.run_sequence_parallel(anc_seq, k_inner=4, streaming_beta=0.15)
    s_prev = None
    st_l, ro_l = [], []
    for t in range(32):
        s_prev, r_t = hs.step_sequence_o1(anc_seq[t], prev_state=s_prev, k_inner=4, streaming_beta=0.15)
        st_l.append(s_prev)
        ro_l.append(r_t)
    report["o1_equivalence"] = {
        "max_state_diff": float((st_par - torch.stack(st_l, dim=0)).abs().max().item()),
        "max_readout_diff": float((ro_par - torch.stack(ro_l, dim=0)).abs().max().item()),
    }

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
