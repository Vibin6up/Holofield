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
"""Lifetime neural growth, critical-period PNN lock, Dual GradMax & directed-simplex SRigL.

Implements:
  - Hierarchical critical-period cascading PRE -> OPEN -> PNN_LOCKED (Kubik et al., 2026).
  - Mandatory Dual GradMax on unit-norm spinor manifolds (W_out == 0.0 -> exact 0.0 Step-0 diff).
  - Symmetric su(2) rotor splitting (Splitting Steepest Descent / Firefly).
  - Immature hyper-excitability bonus & recycling back to dormant.
  - Constant-fan-in SRigL REM spine triage biased toward directed acyclic k-simplices (Reimann et al., 2017).
  - O(N_c * F^2) truncated directed Euler characteristic chi_3 = |V| - |E| + |Delta^2| - |Delta^3|.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
from torch import Tensor

from holofield.holosphere import (
    SLOT_DORMANT,
    SLOT_IMMATURE,
    SLOT_MATURE,
    Holosphere,
    compute_sink_scores,
)
from holofield.neuromodulation import tashiro_rem_survival
from holofield.spinor_math import cayley_su2, quat_mul


def dual_gradmax_init(
    g_aux: Tensor,
    k_new: int,
    scale_c: float = 1.0,
) -> Tuple[Tensor, Tensor, float]:
    """Exact Dual GradMax initialization for unit-norm spinors (S^3 / S^(D-1)).

    Unlike Primal GradMax (W_in = 0, which fails when ||q_i|| == 1 != 0), Dual GradMax sets:
      W_out_new === 0.0   (guarantees exact 0.0 Step-0 diff on ANY unit manifold)
      W_in_new  = (c / sqrt(k)) * V_{:k}^T   (maximizes Step-1 gradient norm ||G_aux W_in^T||_F^2)
    Returns (w_in_new[k, d_in], w_out_new[d_out, k], step1_grad_norm).
    """
    g64 = g_aux.to(dtype=torch.float64)
    d_out, d_in = g64.shape
    k = max(1, min(k_new, min(d_out, d_in)))
    _, s, vt = torch.linalg.svd(g64, full_matrices=False)
    w_in = (scale_c / math.sqrt(float(k))) * vt[:k, :]
    w_out = torch.zeros((d_out, k), dtype=torch.float64, device=g_aux.device)
    grad_mat = g64 @ w_in.T
    grad_norm = float(torch.linalg.norm(grad_mat, ord="fro").item())
    return w_in.to(dtype=g_aux.dtype), w_out.to(dtype=g_aux.dtype), grad_norm


def birth_dual_gradmax_spinor(
    sphere: Holosphere,
    g_aux: Tensor | None = None,
) -> Dict[str, object]:
    """Wake one dormant slot in a Holosphere via Dual GradMax with exact 0.0 Step-0 diff."""
    dormant = (sphere.slot_state == SLOT_DORMANT).nonzero(as_tuple=False).flatten()
    if dormant.numel() == 0:
        return {"woken": False, "slot": -1, "step1_grad_norm": 0.0}
    slot = int(dormant[0].item())
    with torch.no_grad():
        sphere.slot_state[slot] = SLOT_IMMATURE
        sphere.slot_age[slot] = 0.0
        sphere.nmda_survival[slot] = 0.0
        # Exact zero outgoing readout & outgoing recurrent weights guarantee Step-0 output diff == 0.0
        sphere.w_out[slot].zero_()
        sphere.j_sparse[sphere.src_idx == slot] = 0.0
        grad_norm = 0.0
        if g_aux is not None:
            w_in, _, grad_norm = dual_gradmax_init(g_aux, k_new=1, scale_c=0.5)
            # Align incoming sparse weights along top right singular direction indexed by src_idx
            f = sphere.fan_in
            if w_in.shape[1] >= sphere.cfg.n_max:
                v_slice = w_in[0, sphere.src_idx[slot]]
            elif w_in.shape[1] >= f:
                v_slice = w_in[0, :f]
            else:
                v_slice = torch.nn.functional.pad(w_in[0], (0, f - w_in.shape[1]))
            sphere.j_sparse[slot].copy_(v_slice.to(dtype=sphere.j_sparse.dtype))
    return {"woken": True, "slot": slot, "step1_grad_norm": grad_norm}


def su2_symmetric_split(q_parent: Tensor, eps_dir: Tensor, eps: float = 1e-3) -> Tuple[Tensor, Tensor]:
    """Symmetric su(2) rotor split q_pm = cay(+- eps * v_min) * q_parent (Firefly pattern)."""
    v = eps_dir / eps_dir.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    q_plus = quat_mul(cayley_su2(eps * v), q_parent)
    q_minus = quat_mul(cayley_su2(-eps * v), q_parent)
    return q_plus, q_minus


def immature_excitability_bonus(age: Tensor, tau_mat: float = 12.0, kappa_exc: float = 0.6) -> Tensor:
    """Exponential hyper-excitability bonus for newborn immature spinors (Aimone et al., 2011)."""
    return 1.0 + kappa_exc * torch.exp(-age.to(dtype=torch.float32) / max(1e-3, tau_mat))


def graduate_or_prune_immature_spinors(
    sphere: Holosphere,
    da_credit: float = 0.0,
    min_mature_age: float = 3.0,
    min_survival_credit: float = 0.40,
    theta_surv: float = 0.35,
    eps_idle: float = 0.05,
    peak_boost: float = 1.5,
) -> Dict[str, object]:
    """Close neurogenesis lifecycle: graduate high-survival immature slots or recycle idle ones.

    Assigns a fresh Trap-5 peak plasticity boost to newly graduated slots so they do
    not stall on decayed mature learning tails.
    """
    if sphere.cp_state == "PNN_LOCKED":
        return {"graduated": [], "pruned": [], "paused_idle": False, "skipped_locked": True}
    imm_mask = sphere.slot_state == SLOT_IMMATURE
    if not bool(imm_mask.any().item()):
        return {"graduated": [], "pruned": [], "paused_idle": False, "skipped_locked": False}
    graduated: List[int] = []
    pruned: List[int] = []
    with torch.no_grad():
        sphere.slot_age[imm_mask] += 1.0
        if da_credit > 0.0:
            exc = immature_excitability_bonus(sphere.slot_age[imm_mask])
            sinks = sphere.sink_scores[imm_mask].to(dtype=sphere.nmda_survival.dtype)
            sphere.nmda_survival[imm_mask] += da_credit * 0.15 * exc.to(dtype=sphere.nmda_survival.dtype) * (0.5 + sinks)
        res = tashiro_rem_survival(sphere.nmda_survival, imm_mask, theta_surv=theta_surv, eps_idle=eps_idle)
        if not res["paused_idle"]:
            for slot in res["survive"]:
                if float(sphere.slot_age[slot].item()) >= min_mature_age and float(sphere.nmda_survival[slot].item()) >= min_survival_credit:
                    sphere.slot_state[slot] = SLOT_MATURE
                    sphere.grad_plasticity_boost[slot] = float(peak_boost)
                    if float(sphere.w_out[slot].abs().max().item()) < 1e-6:
                        sphere.w_out[slot].fill_(0.08)
                    graduated.append(slot)
            for slot in res["prune"]:
                if float(sphere.slot_age[slot].item()) >= min_mature_age:
                    sphere.slot_state[slot] = SLOT_DORMANT
                    sphere.slot_age[slot] = 0.0
                    sphere.nmda_survival[slot] = 0.0
                    sphere.grad_plasticity_boost[slot] = 0.0
                    sphere.w_out[slot].zero_()
                    sphere.j_sparse[sphere.src_idx == slot] = 0.0
                    pruned.append(slot)
    return {
        "graduated": graduated,
        "pruned": pruned,
        "paused_idle": bool(res["paused_idle"]),
        "skipped_locked": False,
    }


def apply_graduated_plasticity_step(
    sphere: Holosphere,
    grad_j: Tensor,
    base_eta: float = 0.05,
    decay: float = 0.85,
) -> Dict[str, float]:
    """Apply per-slot j_sparse update with Trap-5 fresh peak boost for newly graduated slots."""
    eff_eta = CriticalPeriodController.plasticity_rate(sphere, base_eta=base_eta)
    if eff_eta <= 0.0:
        return {"max_mult": 0.0, "mean_boost": float(sphere.grad_plasticity_boost.mean().item())}
    mult = sphere.slot_plasticity_multipliers(eff_eta)
    with torch.no_grad():
        sphere.j_sparse.sub_(mult.unsqueeze(-1).to(dtype=sphere.j_sparse.dtype) * grad_j.to(dtype=sphere.j_sparse.dtype))
    max_mult = float(mult.max().item())
    sphere.decay_graduated_plasticity(decay=decay)
    mean_boost = float(sphere.grad_plasticity_boost.mean().item())
    return {"max_mult": max_mult, "mean_boost": mean_boost}


def directed_simplex_stats(src_idx: Tensor, n_nodes: int) -> Dict[str, int]:
    """O(N_c * F^2) truncated directed flag-complex audit (Reimann et al., 2017).

    Never runs exponential persistent homology beta_{5..11}. Computes:
      - |V|, |E|
      - |Delta^2|: directed transitive triangles (a->b, b->c, a->c)
      - |Delta^3|: directed 3-simplices (tetrahedra a->b->c->d with all forward chords)
      - reciprocal_2cycles: count of bidirectional pairs a<->b
      - chi_3: truncated directed Euler characteristic |V| - |E| + |Delta^2| - |Delta^3|
    """
    out_adj: List[set[int]] = [set() for _ in range(n_nodes)]
    in_adj: List[set[int]] = [set() for _ in range(n_nodes)]
    edges = 0
    for dst in range(n_nodes):
        for s in src_idx[dst].tolist():
            src = int(s)
            if src == dst:
                continue
            if dst not in out_adj[src]:
                out_adj[src].add(dst)
                in_adj[dst].add(src)
                edges += 1

    recip = 0
    tri_count = 0
    tet_count = 0
    for a in range(n_nodes):
        oa = out_adj[a]
        for b in oa:
            if a in out_adj[b] and a < b:
                recip += 1
            # Directed triangles a -> b -> c with a -> c
            common_c = oa.intersection(out_adj[b])
            tri_count += len(common_c)
            for c in common_c:
                # Directed 3-simplices a -> b -> c -> d with a->d, b->d, c->d
                tet_count += len(common_c.intersection(out_adj[c]))

    chi_3 = n_nodes - edges + tri_count - tet_count
    return {
        "n_vertices": n_nodes,
        "n_edges": edges,
        "n_directed_triangles": tri_count,
        "n_directed_tetrahedra": tet_count,
        "reciprocal_2cycles": recip,
        "chi_3": chi_3,
    }


def srigl_rem_triage(
    sphere: Holosphere,
    grad_scores: Tensor | None = None,
    n_rewire: int = 1,
    simplex_bias: float = 0.85,
) -> Dict[str, object]:
    """Constant-fan-in SRigL REM spine triage with directed-simplex regrowth bias.

    Prunes bottom-k weak unlocked edges and regrows k inactive edges initialized to 0.0
    (preserving exact Step-0 invariance and constant Holosphere byte footprint).
    """
    if sphere.cp_state == "PNN_LOCKED":
        return {"rewired": 0, "skipped_locked": True, "bytes": sphere.core_bytes}
    n_max = sphere.cfg.n_max
    f = sphere.fan_in
    rewired = 0
    with torch.no_grad():
        adj = torch.zeros((n_max, n_max), dtype=torch.bool)
        for i in range(n_max):
            for s in sphere.src_idx[i].tolist():
                adj[int(s), i] = True

        # Only prune weakest edge per selected node (keeps fan-in F strictly constant)
        nodes = list(range(n_max))
        # Sort nodes by smallest min |J_ij|
        min_abs = sphere.j_sparse.abs().min(dim=1)
        order = torch.argsort(min_abs.values).tolist()
        for i in order:
            if rewired >= n_rewire:
                break
            k_drop = int(min_abs.indices[i].item())
            old_src = int(sphere.src_idx[i, k_drop].item())
            current = set(sphere.src_idx[i].tolist())
            best_j = -1
            best_score = -1e9
            for j in nodes:
                if j == i or j in current:
                    continue
                fwd = 1.5 if j < i else -1.0
                two_hop = int((adj[j] & adj[:, i]).sum().item())
                recip_pen = -2.5 if adj[i, j] else 0.0
                g_val = float(grad_scores[i, j].item()) if grad_scores is not None else 0.0
                sc = simplex_bias * (fwd + 0.8 * two_hop + recip_pen) + g_val
                if sc > best_score:
                    best_score = sc
                    best_j = j
            if best_j >= 0:
                adj[old_src, i] = False
                adj[best_j, i] = True
                sphere.src_idx[i, k_drop] = best_j
                sphere.j_sparse[i, k_drop] = 0.0  # Exact Step-0 invariance on regrowth
                rewired += 1

        new_sinks = compute_sink_scores(sphere.src_idx, n_max).to(dtype=sphere.sink_scores.dtype)
        sphere.sink_scores.copy_(new_sinks)
        sphere.frame_readout.update_sink_weights(new_sinks)

    return {"rewired": rewired, "skipped_locked": False, "bytes": sphere.core_bytes}


@dataclass
class CriticalPeriodController:
    """Hierarchical critical-period cascade PRE -> OPEN -> PNN_LOCKED (Kubik et al., 2026)."""

    surprise_eps: float = 0.08
    required_stable_cycles: int = 3
    _stable_counts: Dict[str, int] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self._stable_counts is None:
            self._stable_counts = {}

    def update(self, sphere: Holosphere, ema_surprise: float, procrustes_err: float = 0.0) -> str:
        name = sphere.cfg.name
        if sphere.cp_state == "PNN_LOCKED":
            return "PNN_LOCKED"
        if ema_surprise < self.surprise_eps and procrustes_err < self.surprise_eps:
            cnt = self._stable_counts.get(name, 0) + 1
            self._stable_counts[name] = cnt
            sphere.maturity = min(1.0, float(cnt) / float(self.required_stable_cycles))
            if cnt >= self.required_stable_cycles:
                sphere.cp_state = "PNN_LOCKED"
        else:
            self._stable_counts[name] = 0
            sphere.cp_state = "OPEN"
        return sphere.cp_state

    @staticmethod
    def plasticity_rate(sphere: Holosphere, base_eta: float = 0.05) -> float:
        if sphere.cp_state == "PNN_LOCKED":
            return 0.0
        if sphere.cp_state == "PRE":
            return 0.25 * base_eta
        return base_eta

    def cascade_brain(
        self,
        brain: object,
        surprise_map: Dict[str, float] | None = None,
        procrustes_err: float = 0.0,
    ) -> Dict[str, str]:
        """Cascade PRE -> OPEN -> PNN_LOCKED hierarchically across ALL bilateral ganglia."""
        smap = surprise_map or {}
        states: Dict[str, str] = {}
        # Update Layer 0 -> 3 across main/H_L ganglia
        specs = getattr(brain, "specs", [])
        ganglia = getattr(brain, "ganglia", {})
        ganglia_r = getattr(brain, "ganglia_r", {})
        for spec in sorted(specs, key=lambda sp: sp.layer):
            g = ganglia.get(spec.name)
            if g is None:
                continue
            surp = float(smap.get(spec.name, 0.2))
            states[spec.name] = self.update(g, ema_surprise=surp, procrustes_err=procrustes_err)
            gr = ganglia_r.get(spec.name)
            if gr is not None:
                states[f"{spec.name}_r"] = self.update(gr, ema_surprise=surp, procrustes_err=procrustes_err)
        return states


__all__ = [
    "dual_gradmax_init",
    "birth_dual_gradmax_spinor",
    "su2_symmetric_split",
    "immature_excitability_bonus",
    "graduate_or_prune_immature_spinors",
    "apply_graduated_plasticity_step",
    "directed_simplex_stats",
    "srigl_rem_triage",
    "CriticalPeriodController",
]
