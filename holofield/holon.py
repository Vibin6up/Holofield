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
"""Holon: multi-tap orthogonal nullspace associative memory hub (Solis-inspired).

Implements:
  - Per-tap float64 SVD Orthogonal Procrustes charts (Plato's Key, arXiv:2612.33762).
  - Rank2CayleyContextSpinor per tap for cross-turn disambiguation.
  - Zero shared post-tap normalization (preventing arXiv:2606.26783 variance leakage).
  - Joint Intersection Nullspace Projection (FedAlphaEdit, arXiv:2610.11033)
    + explicit independent-merge control for double-collapse falsification (test_04).
  - SHY singular-value compaction pre-AutoMitosis (test_05).
  - Dual-signal NORACL AutoMitosis (IMMATURE_NURSERY -> MATURE_ANCHOR, 0.0 Step-0 diff).
  - 0.85 rank-guarded oblique forget_episode() (sib_drift <= 1e-12).
  - Source-tag quarantine: PARTNER_TESTIMONY never writes into MATURE_ANCHOR.
  - GA102-aligned MoRAM 3-tier budget (128 KiB centroids + <= 256 x 16 KiB LRU hot slots).
  - Event-boundary-stamped episodic writes & surgical revise_belief() (Baldassano et al.,
    2017; McClelland, McNaughton & O'Reilly, 1995 CLS; Regan et al., 2026 arXiv:2610.07907).
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Literal, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from holofield.spinor_math import helmholtz_chord_partition, mobius_retraction_sd, quat_conj, quat_mul


class SourceTag(str, Enum):
    """Source-monitoring tag enum (inherits str for 100% backward string equality)."""

    SELF_PERCEPT = "SELF_PERCEPT"
    PARTNER_TESTIMONY = "PARTNER_TESTIMONY"
    HUMAN_TEACHER = "HUMAN_TEACHER"
    LLM_PROPOSAL = "LLM_PROPOSAL"
    DREAM_SYNTHETIC = "DREAM_SYNTHETIC"
    CERTIFIED_ANCHOR = "CERTIFIED_ANCHOR"
    HYPOTHESIS = "HYPOTHESIS"
    VERIFIED = "VERIFIED"


QUARANTINED_SOURCE_TAGS = (
    "PARTNER_TESTIMONY",
    "LLM_PROPOSAL",
    "DREAM_SYNTHETIC",
    "HYPOTHESIS",
)
ChannelMaturity = Literal["IMMATURE_NURSERY", "MATURE_ANCHOR"]


def compute_world_echo_gate(psi_pred: Tensor, psi_echo: Tensor) -> Dict[str, float]:
    """Compute world-echo reality gate G_real = <Psi_pred, Psi_echo>^2 & 4D Helmholtz partition."""
    pp = psi_pred.detach().to(dtype=torch.float64).reshape(-1)
    pe = psi_echo.detach().to(dtype=torch.float64).reshape(-1)
    n = min(pp.numel(), pe.numel())
    if n == 0:
        return {"g_real": 0.0, "e_consonance": 0.0, "e_dissonance": 0.0}
    dot_val = float((pp[:n] * pe[:n]).sum().item())
    g_real = dot_val * dot_val
    p4 = torch.zeros((4,), dtype=torch.float64)
    e4 = torch.zeros((4,), dtype=torch.float64)
    m4 = min(4, n)
    p4[:m4] = pp[:m4]
    e4[:m4] = pe[:m4]
    ec, ed = helmholtz_chord_partition(p4, e4)
    return {
        "g_real": g_real,
        "e_consonance": float(ec.item()),
        "e_dissonance": float(ed.item()),
    }


def fit_orthogonal_procrustes(src: Tensor, dst: Tensor) -> Tuple[Tensor, float]:
    """Fit float64 SVD orthogonal Procrustes alignment R, s: s * (src @ R) ~= dst."""
    a = src.to(dtype=torch.float64)
    b = dst.to(dtype=torch.float64)
    m = a.T @ b
    u, _, vt = torch.linalg.svd(m, full_matrices=False)
    r = u @ vt
    if torch.linalg.det(r) < 0:
        u_fix = u.clone()
        u_fix[:, -1] *= -1.0
        r = u_fix @ vt
    aligned = a @ r
    denom = float((aligned * aligned).sum().clamp_min(1e-18).item())
    scale = float((aligned * b).sum().item()) / denom
    return r.to(dtype=src.dtype, device=src.device), scale


def flint_householder_reflect(x: Tensor, v: Tensor) -> Tensor:
    """Norm-preserving exact-involution FLINT Householder reflection H_v(x) = x - 2<v,x>v."""
    v64 = v.to(dtype=x.dtype, device=x.device)
    v_u = v64 / v64.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return x - 2.0 * (v_u * x).sum(dim=-1, keepdim=True) * v_u


class Rank2CayleyContextSpinor:
    """Lightweight cross-turn context spinor |m_t> in S^(D-1) (Solis Phase 7 pattern)."""

    def __init__(self, dim: int = 16, gamma_dt: float = 0.35, dtype: torch.dtype = torch.float64) -> None:
        self.dim = dim
        self.gamma_dt = gamma_dt
        self.dtype = dtype
        m0 = torch.zeros((dim,), dtype=dtype)
        m0[0] = 1.0
        self.state = m0

    def reset(self) -> None:
        self.state.zero_()
        self.state[0] = 1.0

    def update(self, cue: Tensor) -> Tensor:
        c = cue.to(dtype=self.dtype, device=self.state.device)
        if c.shape[-1] != self.dim:
            buf = torch.zeros((self.dim,), dtype=self.dtype, device=self.state.device)
            n = min(self.dim, c.shape[-1])
            buf[:n] = c[:n]
            c = buf
        nrm = c.norm().clamp_min(1e-12)
        c_unit = c / nrm
        self.state = mobius_retraction_sd(self.state, c_unit, self.gamma_dt)
        return self.state


@dataclass
class HolonTap:
    """Isolated per-modality tap (strictly zero shared post-tap LayerNorm/RMSNorm)."""

    name: str
    d_in: int
    d_out: int
    procrustes_r: Tensor  # (d_in, d_k)
    procrustes_scale: float
    context_spinor: Rank2CayleyContextSpinor
    protected_keys: List[Tensor] = field(default_factory=list)  # channel 0 alias for compat
    protected_vals: List[Tensor] = field(default_factory=list)  # channel 0 alias for compat
    channel_keys: Dict[int, List[Tensor]] = field(default_factory=dict)
    channel_vals: Dict[int, List[Tensor]] = field(default_factory=dict)
    shared_post_norm: bool = False  # Hard invariant: MUST remain False

    def __post_init__(self) -> None:
        if 0 not in self.channel_keys:
            self.channel_keys[0] = self.protected_keys
        else:
            self.protected_keys = self.channel_keys[0]
        if 0 not in self.channel_vals:
            self.channel_vals[0] = self.protected_vals
        else:
            self.protected_vals = self.channel_vals[0]

    def keys_for(self, channel_id: int) -> List[Tensor]:
        if channel_id == 0:
            self.channel_keys[0] = self.protected_keys
            return self.protected_keys
        return self.channel_keys.setdefault(channel_id, [])

    def vals_for(self, channel_id: int) -> List[Tensor]:
        if channel_id == 0:
            self.channel_vals[0] = self.protected_vals
            return self.protected_vals
        return self.channel_vals.setdefault(channel_id, [])


@dataclass
class HolonChannel:
    """One 16 KiB-equivalent orthogonal associative channel slot in MoRAM."""

    channel_id: int
    weight: Tensor  # (d_out, d_k) in float64 for exact nullspace arithmetic
    maturity: ChannelMaturity
    nmda_survival: float = 0.0
    age: int = 0
    gloss: str = ""
    source_tag: SourceTag = "SELF_PERCEPT"


@dataclass
class MoRAMBudget:
    """GA102-aligned L2 cache accounting matching Helion MoRAMBank."""

    centroid_bytes: int = 128 * 1024  # 1,024 x 64 FP16 exact
    slot_bytes: int = 16 * 1024
    max_hot_slots: int = 256  # 4.00 MiB ceiling -> ~4.14 MiB total active L2
    hot_slots: int = 1
    cold_slots: int = 0

    @property
    def active_l2_bytes(self) -> int:
        return self.centroid_bytes + min(self.hot_slots, self.max_hot_slots) * self.slot_bytes

    @property
    def ceiling_ok(self) -> bool:
        return self.active_l2_bytes <= int(4.25 * 1024 * 1024)


def nullspace_projector(keys_matrix: Tensor, tol: float = 1e-10) -> Tensor:
    """Compute orthogonal projector onto null(K^T) where K has shape (d_k, N_anchors)."""
    d_k = keys_matrix.shape[0]
    if keys_matrix.numel() == 0 or keys_matrix.shape[1] == 0:
        return torch.eye(d_k, dtype=torch.float64, device=keys_matrix.device)
    k64 = keys_matrix.to(dtype=torch.float64)
    u, s, _ = torch.linalg.svd(k64, full_matrices=True)
    rank = int((s > tol * max(1.0, float(s[0].item()))).sum().item()) if s.numel() > 0 else 0
    if rank == 0:
        return torch.eye(d_k, dtype=torch.float64, device=keys_matrix.device)
    if rank >= d_k:
        return torch.zeros((d_k, d_k), dtype=torch.float64, device=keys_matrix.device)
    u_null = u[:, rank:]
    return u_null @ u_null.T


def shy_compact_episodes(
    keys: Tensor,
    vals: Tensor,
    sv_ratio_thresh: float = 0.08,
) -> Tuple[Tensor, Tensor, float]:
    """SHY singular-value compaction removing collinear redundant buffered episodes.

    keys: (d_k, N), vals: (d_out, N).
    Returns (compact_keys, compact_vals, compaction_ratio in [0, 1]).
    """
    n_orig = keys.shape[1]
    if n_orig <= 1:
        return keys, vals, 0.0
    k64 = keys.to(dtype=torch.float64)
    v64 = vals.to(dtype=torch.float64)
    u, s, vt = torch.linalg.svd(k64, full_matrices=False)
    s_max = float(s[0].item()) if s.numel() > 0 else 0.0
    if s_max < 1e-12:
        return k64[:, :0], v64[:, :0], 1.0
    keep = int((s > sv_ratio_thresh * s_max).sum().item())
    keep = max(1, keep)
    k_comp = u[:, :keep] * s[:keep].unsqueeze(0)
    # Least-squares value aggregation into compacted orthogonal basis
    v_comp = v64 @ vt[:keep].T
    ratio = float(n_orig - keep) / float(n_orig)
    return k_comp, v_comp, ratio


class Holon:
    """Multi-tap orthogonal nullspace memory hub with SHY, NORACL AutoMitosis & quarantine."""

    def __init__(
        self,
        name: str = "Holon",
        d_k: int = 32,
        d_out: int = 32,
        split_rank_frac: float = 0.50,
        forget_guard_frac: float = 0.85,
        max_hot_slots: int = 256,
        use_flint_context: bool = False,
    ) -> None:
        self.name = name
        self.d_k = d_k
        self.d_out = d_out
        self.split_rank_frac = split_rank_frac
        self.forget_guard_frac = forget_guard_frac
        self.use_flint_context = bool(use_flint_context)
        self.flint_reflection_count: int = 0
        self.dense_tick_count: int = 0
        self.taps: Dict[str, HolonTap] = {}
        self.channels: List[HolonChannel] = [
            HolonChannel(
                channel_id=0,
                weight=torch.zeros((d_out, d_k), dtype=torch.float64),
                maturity="MATURE_ANCHOR",
                gloss="base",
            )
        ]
        self.quarantine_episodes: List[Dict[str, object]] = []
        self.episode_metadata: List[Dict[str, object]] = []
        self.certified_registry: List[Dict[str, object]] = []
        self._next_proposal_id: int = 1
        self.budget = MoRAMBudget(max_hot_slots=max_hot_slots, hot_slots=1, cold_slots=0)
        self.spawn_count: int = 0
        self.prune_count: int = 0
        self._rank_cache: Dict[int, int] = {}
        self._pjoint_cache: Dict[int, Tensor] = {}
        self._centroid_cache: Dict[int, Tensor] = {}

    def _invalidate_cache(self, channel_id: int | None = None) -> None:
        if channel_id is None:
            self._rank_cache.clear()
            self._pjoint_cache.clear()
            self._centroid_cache.clear()
        else:
            self._rank_cache.pop(channel_id, None)
            self._pjoint_cache.pop(channel_id, None)
            self._centroid_cache.pop(channel_id, None)

    def _channel_centroid(self, channel_id: int) -> Tensor | None:
        if channel_id in self._centroid_cache:
            return self._centroid_cache[channel_id]
        k_all = self._stack_protected_keys(channel_id=channel_id)
        if k_all.shape[1] == 0:
            return None
        c = k_all.mean(dim=1)
        nrm = float(c.norm().item())
        if nrm <= 1e-12:
            return None
        cu = c / nrm
        self._centroid_cache[channel_id] = cu
        return cu

    def attach_tap(self, name: str, d_in: int | None = None, align_r: Tensor | None = None) -> HolonTap:
        """Attach an isolated linear tap (zero shared post-tap normalization)."""
        din = self.d_k if d_in is None else d_in
        if align_r is None:
            r = torch.eye(din, self.d_k, dtype=torch.float64)
        else:
            r = align_r.to(dtype=torch.float64)
        tap = HolonTap(
            name=name,
            d_in=din,
            d_out=self.d_out,
            procrustes_r=r,
            procrustes_scale=1.0,
            context_spinor=Rank2CayleyContextSpinor(dim=min(16, self.d_k)),
            shared_post_norm=False,
        )
        self.taps[name] = tap
        return tap

    def assert_no_shared_post_tap_norm(self) -> None:
        for t in self.taps.values():
            if t.shared_post_norm:
                raise AssertionError(f"Tap {t.name} violates zero shared post-tap norm rule")

    def project_key(self, tap_name: str, raw_key: Tensor) -> Tensor:
        tap = self.taps[tap_name]
        return tap.procrustes_scale * (raw_key.to(dtype=torch.float64) @ tap.procrustes_r)

    def read(self, tap_name: str, raw_key: Tensor, channel_id: int | None = 0) -> Tensor:
        """Retrieve memory vector through isolated tap (zero cross-tap norm coupling)."""
        k = self.project_key(tap_name, raw_key)
        if channel_id is not None:
            w = self.channels[channel_id].weight
            return (w @ k.T).T if k.ndim == 2 else (w @ k)
        if len(self.channels) == 1:
            w = self.channels[0].weight
            return (w @ k.T).T if k.ndim == 2 else (w @ k)

        # Route across multi-channel Holon via cosine similarity to per-channel unit centroids
        centroids: List[Tuple[int, Tensor]] = []
        for ch in self.channels:
            cu = self._channel_centroid(ch.channel_id)
            if cu is not None:
                centroids.append((ch.channel_id, cu))
        if not centroids:
            w = self.channels[0].weight
            return (w @ k.T).T if k.ndim == 2 else (w @ k)

        c_mat = torch.stack([cu for _, cu in centroids], dim=0).to(device=k.device, dtype=k.dtype)
        c_ids = [cid for cid, _ in centroids]
        if k.ndim == 1:
            kn = k.norm().clamp_min(1e-12)
            scores = c_mat @ (k / kn)
            best_cid = c_ids[int(torch.argmax(scores).item())]
            return self.channels[best_cid].weight @ k
        kn = k.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        scores = (k / kn) @ c_mat.T
        best_pos = torch.argmax(scores, dim=-1).tolist()
        out = torch.empty((k.shape[0], self.d_out), dtype=k.dtype, device=k.device)
        for row_i, bp in enumerate(best_pos):
            out[row_i] = self.channels[c_ids[int(bp)]].weight @ k[row_i]
        return out

    def _stack_protected_keys(self, exclude_tap: str | None = None, channel_id: int = 0) -> Tensor:
        cols: List[Tensor] = []
        for t_name, tap in self.taps.items():
            if exclude_tap is not None and t_name == exclude_tap:
                continue
            for k in tap.keys_for(channel_id):
                cols.append(k.reshape(self.d_k, 1).to(dtype=torch.float64))
        if not cols:
            return torch.zeros((self.d_k, 0), dtype=torch.float64)
        return torch.cat(cols, dim=1)

    def _ensure_channel_svd(self, channel_id: int = 0) -> Tuple[int, Tensor]:
        if channel_id in self._rank_cache and channel_id in self._pjoint_cache:
            return self._rank_cache[channel_id], self._pjoint_cache[channel_id]
        k_all = self._stack_protected_keys(channel_id=channel_id)
        if k_all.shape[1] == 0:
            rk = 0
            pj = torch.eye(self.d_k, dtype=torch.float64)
        else:
            u, s, _ = torch.linalg.svd(k_all, full_matrices=True)
            rk = int((s > 1e-10 * max(1.0, float(s[0].item()))).sum().item()) if s.numel() > 0 else 0
            if rk == 0:
                pj = torch.eye(self.d_k, dtype=torch.float64, device=k_all.device)
            elif rk >= self.d_k:
                pj = torch.zeros((self.d_k, self.d_k), dtype=torch.float64, device=k_all.device)
            else:
                u_null = u[:, rk:]
                pj = u_null @ u_null.T
        self._rank_cache[channel_id] = rk
        self._pjoint_cache[channel_id] = pj
        return rk, pj

    def protected_rank(self, channel_id: int = 0) -> int:
        rk, _ = self._ensure_channel_svd(channel_id)
        return rk

    def joint_nullspace_projector(self, channel_id: int = 0) -> Tensor:
        """FedAlphaEdit joint intersection nullspace projector across ALL taps in channel_id."""
        _, pj = self._ensure_channel_svd(channel_id)
        return pj

    def _select_active_channel(self, allow_mitosis: bool, surprise_exceeded: bool, gloss: str, source_tag: SourceTag) -> Tuple[int, bool]:
        """Route default writes to the latest open channel; spawn only when THAT channel hits split_rank_frac."""
        ch_id = 0
        if (self.protected_rank(0) / float(self.d_k)) >= self.split_rank_frac:
            if len(self.channels) > 1:
                ch_id = len(self.channels) - 1
            elif allow_mitosis and surprise_exceeded:
                ch_id = self.auto_mitosis(gloss=gloss or f"nursery_{self.spawn_count + 1}", source_tag=source_tag)
                return ch_id, True
        if allow_mitosis and surprise_exceeded and (self.protected_rank(ch_id) / float(self.d_k)) >= self.split_rank_frac:
            ch_id = self.auto_mitosis(gloss=gloss or f"nursery_{self.spawn_count + 1}", source_tag=source_tag)
            return ch_id, True
        return ch_id, False

    def on_event_boundary(
        self,
        is_boundary: bool,
        cue_vec: Tensor | None = None,
    ) -> bool:
        """Event-triggered FLINT Householder reflection on tap context spinors (zero anchor drift)."""
        self.dense_tick_count += 1
        if not is_boundary:
            return False
        self.flint_reflection_count += 1
        for tap in self.taps.values():
            dim = tap.context_spinor.dim
            if cue_vec is not None:
                c = cue_vec.detach().to(dtype=tap.context_spinor.dtype, device=tap.context_spinor.state.device).reshape(-1)
                v = torch.zeros((dim,), dtype=tap.context_spinor.dtype, device=tap.context_spinor.state.device)
                n = min(dim, c.numel())
                v[:n] = c[:n]
                if float(v.norm().item()) > 1e-9:
                    tap.context_spinor.state = flint_householder_reflect(tap.context_spinor.state, v)
                tap.context_spinor.update(c)
            else:
                v = torch.ones((dim,), dtype=tap.context_spinor.dtype, device=tap.context_spinor.state.device)
                tap.context_spinor.state = flint_householder_reflect(tap.context_spinor.state, v)
        return True

    def write_episode(
        self,
        tap_name: str,
        raw_key: Tensor,
        value: Tensor,
        source_tag: SourceTag = "SELF_PERCEPT",
        gloss: str = "",
        protect_anchor: bool = True,
        channel_id: int = 0,
        allow_mitosis: bool = True,
        surprise_exceeded: bool = True,
        event_boundary_id: int | None = None,
        wave_phase_stamp: Tuple[int, ...] | None = None,
        key_is_projected: bool = False,
    ) -> Dict[str, object]:
        """Apply per-channel joint-nullspace AlphaEdit write with source-tag quarantine."""
        self.assert_no_shared_post_tap_norm()
        k = (
            raw_key.to(dtype=torch.float64).reshape(self.d_k)
            if key_is_projected
            else self.project_key(tap_name, raw_key).reshape(self.d_k)
        )
        v = value.to(dtype=torch.float64).reshape(self.d_out)
        if self.use_flint_context and tap_name in self.taps:
            self.taps[tap_name].context_spinor.update(k)

        # Sperber epistemic vigilance quarantine: untrusted/synthetic/hypothesis tags never write MATURE_ANCHOR
        if source_tag in QUARANTINED_SOURCE_TAGS:
            pid = self._next_proposal_id
            self._next_proposal_id += 1
            rec = {
                "proposal_id": pid,
                "tap": tap_name,
                "key": k.clone(),
                "value": v.clone(),
                "source_tag": source_tag,
                "gloss": gloss,
                "status": "AWAITING_ANCHOR",
            }
            self.quarantine_episodes.append(rec)
            if len(self.quarantine_episodes) > 256:
                self.quarantine_episodes = self.quarantine_episodes[-256:]
            return {
                "status": "QUARANTINED",
                "channel_id": -1,
                "spawned": False,
                "quarantine_idx": len(self.quarantine_episodes) - 1,
                "proposal_id": pid,
            }

        spawned = False
        if channel_id == 0:
            channel_id, spawned = self._select_active_channel(allow_mitosis, surprise_exceeded, gloss, source_tag)

        ch = self.channels[channel_id]
        p_joint = self.joint_nullspace_projector(channel_id)
        k_proj = p_joint @ k
        denom = float((k_proj * k_proj).sum().item())
        k_sq = float((k * k).sum().item())
        if denom <= max(1e-12, 1e-4 * k_sq):
            return {"status": "RANK_SATURATED", "channel_id": channel_id, "spawned": spawned}
        err = v - (ch.weight @ k)
        # Update lies strictly inside P_joint: Delta_W K_protected == 0 identically
        delta_w = torch.outer(err, k_proj) / denom
        ch.weight = ch.weight + delta_w

        if protect_anchor:
            tap = self.taps[tap_name]
            tap.keys_for(channel_id).append(k.clone())
            tap.vals_for(channel_id).append(v.clone())
            # Incremental O(d_k^2) rank-1 projector update instead of full SVD rebuild
            if channel_id in self._pjoint_cache and channel_id in self._rank_cache:
                p_next = self._pjoint_cache[channel_id] - torch.outer(k_proj, k_proj) / denom
                self._pjoint_cache[channel_id] = 0.5 * (p_next + p_next.T)
                self._rank_cache[channel_id] += 1
            self._centroid_cache.pop(channel_id, None)
        if gloss and not ch.gloss:
            ch.gloss = gloss
        if event_boundary_id is not None or wave_phase_stamp is not None or gloss:
            self.episode_metadata.append(
                {
                    "tap": tap_name,
                    "channel_id": channel_id,
                    "source_tag": source_tag,
                    "gloss": gloss,
                    "event_boundary_id": event_boundary_id,
                    "wave_phase_stamp": tuple(wave_phase_stamp) if wave_phase_stamp is not None else None,
                }
            )
            if len(self.episode_metadata) > 512:
                self.episode_metadata = self.episode_metadata[-512:]
        return {"status": "WRITTEN", "channel_id": channel_id, "spawned": spawned}

    def revise_belief(
        self,
        tap_name: str,
        raw_key: Tensor,
        new_value: Tensor,
        source_tag: SourceTag = "SELF_PERCEPT",
        gloss: str = "",
        match_cos_thresh: float = 0.92,
        channel_id: int | None = None,
        event_boundary_id: int | None = None,
        wave_phase_stamp: Tuple[int, ...] | None = None,
    ) -> Dict[str, object]:
        """Surgically revise an existing belief via oblique forget + AlphaEdit write.

        Quarantines PARTNER_TESTIMONY without touching mature anchors; preserves 0.0
        drift on all untouched modalities and sibling anchors. Scans all channels
        when channel_id is None.
        """
        if source_tag in ("PARTNER_TESTIMONY", "LLM_PROPOSAL", "HYPOTHESIS"):
            q_res = self.write_episode(
                tap_name=tap_name,
                raw_key=raw_key,
                value=new_value,
                source_tag=source_tag,
                gloss=gloss,
                event_boundary_id=event_boundary_id,
                wave_phase_stamp=wave_phase_stamp,
            )
            return {
                "status": q_res["status"],
                "revised": False,
                "replaced_idx": None,
                "channel_id": q_res["channel_id"],
                "spawned": q_res["spawned"],
            }

        k_proj = self.project_key(tap_name, raw_key).reshape(self.d_k)
        k_norm = k_proj.norm().clamp_min(1e-12)
        tap = self.taps[tap_name]
        search_cids = [ch.channel_id for ch in self.channels] if channel_id is None else [channel_id]
        matched_idx: int | None = None
        matched_cid: int = 0 if channel_id is None else channel_id
        best_cos = match_cos_thresh
        for cid in search_cids:
            for i, pk in enumerate(tap.keys_for(cid)):
                p_vec = pk.reshape(self.d_k)
                cos = float(((k_proj * p_vec).sum() / (k_norm * p_vec.norm().clamp_min(1e-12))).item())
                if cos >= best_cos:
                    best_cos = cos
                    matched_idx = i
                    matched_cid = cid

        write_cid = matched_cid if matched_idx is not None else (0 if channel_id is None else channel_id)
        if matched_idx is not None:
            self.forget_episode(tap_name=tap_name, anchor_idx=matched_idx, channel_id=matched_cid)

        w_res = self.write_episode(
            tap_name=tap_name,
            raw_key=raw_key,
            value=new_value,
            source_tag=source_tag,
            gloss=gloss,
            protect_anchor=True,
            channel_id=write_cid,
            event_boundary_id=event_boundary_id,
            wave_phase_stamp=wave_phase_stamp,
        )
        return {
            "status": w_res["status"],
            "revised": matched_idx is not None,
            "replaced_idx": matched_idx,
            "channel_id": w_res["channel_id"],
            "spawned": w_res["spawned"],
        }

    def independent_merge_control(
        self,
        edits: List[Tuple[str, Tensor, Tensor]],
        channel_id: int = 0,
    ) -> Tensor:
        """Deliberately flawed per-tap independent merge control demonstrating Double Collapse."""
        w = self.channels[channel_id].weight.clone()
        delta_sum = torch.zeros_like(w)
        for tap_name, raw_key, value in edits:
            k = self.project_key(tap_name, raw_key).reshape(self.d_k)
            v = value.to(dtype=torch.float64).reshape(self.d_out)
            # Bug: projects only against its OWN tap's keys, ignoring other taps!
            tap = self.taps[tap_name]
            k_own = (
                torch.stack([pk.reshape(self.d_k) for pk in tap.protected_keys], dim=1)
                if tap.protected_keys
                else torch.zeros((self.d_k, 0), dtype=torch.float64)
            )
            p_own = nullspace_projector(k_own)
            k_p = p_own @ k
            denom = float((k_p * k_p).sum().clamp_min(1e-12).item())
            err = v - (w @ k)
            delta_sum = delta_sum + torch.outer(err, k_p) / denom
        return w + delta_sum

    def consolidate_nrem_shy(
        self,
        tap_name: str,
        raw_keys: Tensor,
        values: Tensor,
        use_shy: bool = True,
        sv_ratio_thresh: float = 0.08,
    ) -> Dict[str, object]:
        """NREM consolidation with optional SHY SVD compaction BEFORE the 50% split check."""
        k_mat = torch.stack([self.project_key(tap_name, rk).reshape(self.d_k) for rk in raw_keys], dim=1)
        v_mat = values.to(dtype=torch.float64).T  # (d_out, N)
        compaction_ratio = 0.0
        if use_shy:
            k_mat, v_mat, compaction_ratio = shy_compact_episodes(k_mat, v_mat, sv_ratio_thresh=sv_ratio_thresh)
        spawns_before = self.spawn_count
        written = 0
        for j in range(k_mat.shape[1]):
            res = self.write_episode(
                tap_name=tap_name,
                raw_key=k_mat[:, j],
                value=v_mat[:, j],
                protect_anchor=True,
                allow_mitosis=True,
                surprise_exceeded=True,
                key_is_projected=True,
            )
            if res["status"] == "WRITTEN":
                written += 1
        return {
            "episodes_in": int(raw_keys.shape[0]),
            "episodes_after_shy": int(k_mat.shape[1]),
            "compaction_ratio": compaction_ratio,
            "written": written,
            "spawns": self.spawn_count - spawns_before,
        }

    def auto_mitosis(
        self,
        gloss: str = "",
        source_tag: SourceTag = "SELF_PERCEPT",
    ) -> int:
        """Spawn a zero-shock IMMATURE_NURSERY daughter channel (Delta_W_out == 0.0)."""
        new_id = len(self.channels)
        ch = HolonChannel(
            channel_id=new_id,
            weight=torch.zeros((self.d_out, self.d_k), dtype=torch.float64),
            maturity="IMMATURE_NURSERY",
            gloss=gloss,
            source_tag=source_tag,
        )
        self.channels.append(ch)
        self.spawn_count += 1
        if len(self.channels) <= self.budget.max_hot_slots:
            self.budget.hot_slots = len(self.channels)
        else:
            self.budget.hot_slots = self.budget.max_hot_slots
            self.budget.cold_slots += 1
        return new_id

    def forget_episode(
        self,
        tap_name: str,
        anchor_idx: int,
        channel_id: int = 0,
    ) -> Dict[str, object]:
        """0.85 rank-guarded oblique nullspace forgetting preserving all sibling anchors."""
        tap = self.taps[tap_name]
        ch_keys = tap.keys_for(channel_id)
        ch_vals = tap.vals_for(channel_id)
        k_target = ch_keys[anchor_idx].reshape(self.d_k)

        # Build K_keep containing ALL sibling anchors across ALL taps in channel_id
        keep_cols: List[Tensor] = []
        for t_name, t_obj in self.taps.items():
            for i, pk in enumerate(t_obj.keys_for(channel_id)):
                if t_name == tap_name and i == anchor_idx:
                    continue
                keep_cols.append(pk.reshape(self.d_k, 1))
        k_keep = torch.cat(keep_cols, dim=1) if keep_cols else torch.zeros((self.d_k, 0), dtype=torch.float64)
        rank_keep = 0
        if k_keep.shape[1] > 0:
            s = torch.linalg.svdvals(k_keep)
            rank_keep = int((s > 1e-10 * max(1.0, float(s[0].item()))).sum().item())

        pre_split = False
        if rank_keep >= int(self.forget_guard_frac * self.d_k):
            self.auto_mitosis(gloss="pre_forget_guard")
            pre_split = True

        p_keep = nullspace_projector(k_keep)
        k_obl = p_keep @ k_target
        denom = float((k_obl * k_obl).sum().item())
        if denom > 1e-12:
            # Erase W @ k_obl strictly along null(K_keep^T) (avoids ||W||_F blowup on correlated keys)
            ch = self.channels[channel_id]
            ch.weight = ch.weight - torch.outer(ch.weight @ k_obl, k_obl) / denom
        ch_keys.pop(anchor_idx)
        ch_vals.pop(anchor_idx)
        self._invalidate_cache(channel_id)
        self.prune_count += 1
        return {"pre_split": pre_split, "rank_keep": rank_keep, "erased": denom > 1e-12}

    def attach_platos_key_llm_tap(
        self,
        tap_name: str,
        llm_anchors: Tensor,
        holon_anchors: Tensor,
    ) -> Dict[str, object]:
        """Attach a Plato's Key orthogonal Procrustes tap from a frozen LLM (d_llm >= d_k).

        Computes float64 SVD R_llm in R^{d_llm x d_k} with strictly orthonormal columns
        (R_llm^T R_llm = I_{d_k}) and zero shared post-tap normalization.
        """
        a = llm_anchors.detach().to(dtype=torch.float64)
        b = holon_anchors.detach().to(dtype=torch.float64)
        if a.ndim != 2 or b.ndim != 2:
            raise ValueError("llm_anchors and holon_anchors must be 2D matrices")
        d_llm = int(a.shape[1])
        if int(b.shape[1]) != self.d_k:
            raise ValueError(f"holon_anchors width {b.shape[1]} must match Holon d_k={self.d_k}")
        if d_llm < self.d_k:
            raise ValueError(f"Expected d_llm ({d_llm}) >= d_k ({self.d_k}) for isometric projection")
        m = a.T @ b
        u, _, vt = torch.linalg.svd(m, full_matrices=False)
        r_mat = u @ vt
        # Monotone Stiefel Generalized Power Iteration (GPI) for rectangular d_llm > d_k
        # Warm-start from least-squares polar retraction when well-conditioned.
        if d_llm > self.d_k:
            ls_sol = torch.linalg.lstsq(a, b).solution
            lu, _, lvt = torch.linalg.svd(ls_sol, full_matrices=False)
            r_ls = lu @ lvt
            loss_svd = float(((a @ r_mat - b) ** 2).sum().item())
            loss_ls = float(((a @ r_ls - b) ** 2).sum().item())
            if loss_ls < loss_svd:
                r_mat = r_ls
                best_loss = loss_ls
            else:
                best_loss = loss_svd
            ata = a.T @ a
            eig_max = float(torch.linalg.eigvalsh(ata)[-1].item())
            alpha = 1.02 * max(eig_max, 1e-6)
            for _ in range(32):
                grad_step = alpha * r_mat - ata @ r_mat + m
                gu, _, gvt = torch.linalg.svd(grad_step, full_matrices=False)
                r_cand = gu @ gvt
                cand_loss = float(((a @ r_cand - b) ** 2).sum().item())
                if cand_loss <= best_loss:
                    r_mat = r_cand
                    best_loss = cand_loss
                else:
                    break
        aligned = a @ r_mat
        denom = float((aligned * aligned).sum().clamp_min(1e-18).item())
        scale = float((aligned * b).sum().item()) / denom
        tap = self.attach_tap(tap_name, d_in=d_llm, align_r=r_mat)
        tap.procrustes_scale = float(scale)
        tap.shared_post_norm = False
        orth_err = float((r_mat.T @ r_mat - torch.eye(self.d_k, dtype=torch.float64, device=r_mat.device)).abs().max().item())
        pred = scale * aligned
        num = (pred * b).sum(dim=-1)
        den = (pred.norm(dim=-1) * b.norm(dim=-1)).clamp_min(1e-12)
        align_cos = float((num / den).mean().item())
        return {
            "tap": tap_name,
            "d_llm": d_llm,
            "d_k": self.d_k,
            "orth_err": orth_err,
            "procrustes_scale": float(scale),
            "alignment_cos": align_cos,
            "shared_post_norm": False,
        }

    def certify_quarantined_proposal(
        self,
        quarantine_idx: int = -1,
        delta_surprise: float = 1.0,
        mdl_gate: object | None = None,
        bits_per_weight: int = 8,
        proposal_id: int | None = None,
    ) -> Dict[str, object]:
        """Graduate a quarantined proposal into MATURE_ANCHOR iff physical evidence & MDL pass."""
        rec: Dict[str, object] | None = None
        if proposal_id is not None:
            for cand in reversed(self.quarantine_episodes):
                if cand.get("proposal_id") == proposal_id:
                    rec = cand
                    break
            if rec is None:
                return {"status": "PROPOSAL_NOT_FOUND", "certified": False, "mdl": None}
        else:
            if quarantine_idx < 0 or quarantine_idx >= len(self.quarantine_episodes):
                raise IndexError(f"quarantine_idx {quarantine_idx} out of range")
            rec = self.quarantine_episodes[quarantine_idx]
        if rec.get("status") != "AWAITING_ANCHOR":
            return {"status": str(rec.get("status")), "certified": False, "mdl": None}

        mdl_info: Dict[str, float] | None = None
        if mdl_gate is not None:
            ok_mdl, mdl_info = mdl_gate.should_commit_memory(  # type: ignore[attr-defined]
                delta_surprise=float(delta_surprise),
                d_vec=self.d_out,
                bits_per_weight=int(bits_per_weight),
            )
            if not ok_mdl:
                rec["status"] = "REJECTED_MDL_BUDGET"
                return {"status": "REJECTED_MDL_BUDGET", "certified": False, "mdl": mdl_info}

        tap_name = str(rec["tap"])
        k = rec["key"].to(dtype=torch.float64).reshape(self.d_k)  # type: ignore[union-attr]
        v = rec["value"].to(dtype=torch.float64).reshape(self.d_out)  # type: ignore[union-attr]
        gloss_str = str(rec.get("gloss", ""))

        # Skip redundant rank consumption when an identical certified key already exists (cos > 0.995)
        k_n = k.norm().clamp_min(1e-12)
        tap = self.taps[tap_name]
        for ch_existing in self.channels:
            for pk in tap.keys_for(ch_existing.channel_id):
                pn = pk.norm().clamp_min(1e-12)
                if float(torch.dot(k / k_n, pk.reshape(self.d_k) / pn).item()) > 0.995:
                    rec["status"] = "CERTIFIED_ANCHOR"
                    if not any(
                        e.get("gloss") == gloss_str and e.get("tap") == tap_name
                        for e in self.certified_registry
                    ):
                        self.certified_registry.append(
                            {
                                "tap": tap_name,
                                "channel_id": ch_existing.channel_id,
                                "source_tag": "CERTIFIED_ANCHOR",
                                "gloss": gloss_str,
                            }
                        )
                    return {
                        "status": "CERTIFIED_ANCHOR",
                        "certified": True,
                        "deduplicated": True,
                        "channel_id": ch_existing.channel_id,
                        "spawned": False,
                        "mdl": mdl_info,
                    }

        channel_id, spawned = self._select_active_channel(
            allow_mitosis=True,
            surprise_exceeded=True,
            gloss=gloss_str or "certified_llm",
            source_tag="SELF_PERCEPT",
        )

        ch = self.channels[channel_id]
        p_joint = self.joint_nullspace_projector(channel_id)
        k_proj = p_joint @ k
        denom = float((k_proj * k_proj).sum().item())
        k_sq = float((k * k).sum().item())
        if denom <= max(1e-12, 1e-4 * k_sq):
            rec["status"] = "RANK_SATURATED"
            return {"status": "RANK_SATURATED", "certified": False, "channel_id": channel_id, "spawned": spawned, "mdl": mdl_info}
        err = v - (ch.weight @ k)
        ch.weight = ch.weight + torch.outer(err, k_proj) / denom
        tap.keys_for(channel_id).append(k.clone())
        tap.vals_for(channel_id).append(v.clone())
        if channel_id in self._pjoint_cache and channel_id in self._rank_cache:
            p_next = self._pjoint_cache[channel_id] - torch.outer(k_proj, k_proj) / denom
            self._pjoint_cache[channel_id] = 0.5 * (p_next + p_next.T)
            self._rank_cache[channel_id] += 1
        self._centroid_cache.pop(channel_id, None)
        rec["status"] = "CERTIFIED_ANCHOR"
        cert_entry = {
            "tap": tap_name,
            "channel_id": channel_id,
            "source_tag": "CERTIFIED_ANCHOR",
            "gloss": gloss_str,
            "event_boundary_id": None,
            "wave_phase_stamp": None,
        }
        self.certified_registry.append(cert_entry)
        self.episode_metadata.append(dict(cert_entry))
        if len(self.episode_metadata) > 512:
            self.episode_metadata = self.episode_metadata[-512:]
        return {
            "status": "CERTIFIED_ANCHOR",
            "certified": True,
            "channel_id": channel_id,
            "spawned": spawned,
            "mdl": mdl_info,
        }

    def list_certified_hints(self, limit: int = 32) -> List[Dict[str, object]]:
        """List deduplicated certified advisor HINT anchors (newest first)."""
        seen: set[Tuple[str, int]] = set()
        out: List[Dict[str, object]] = []
        source_list = self.certified_registry if self.certified_registry else self.episode_metadata
        for m in reversed(source_list):
            if m.get("source_tag") != "CERTIFIED_ANCHOR":
                continue
            gloss = str(m.get("gloss", ""))
            if not gloss.startswith("hint:"):
                continue
            hint_text = gloss[len("hint:") :].strip()
            ch_id = int(m.get("channel_id", 0))
            if not hint_text or (hint_text, ch_id) in seen:
                continue
            seen.add((hint_text, ch_id))
            out.append({"hint": hint_text, "channel_id": ch_id, "tap": str(m.get("tap", ""))})
            if len(out) >= limit:
                break
        return out

    def recall_certified_hint(
        self,
        tap_name: str,
        raw_key: Tensor,
        candidate_hint_vecs: Dict[str, Tensor],
        min_cos: float = 0.80,
        min_norm: float = 0.35,
    ) -> Tuple[str, float, int] | None:
        """Geometrically recall a certified hint directly from Holon weight matrices.

        Reads v_rec = W_ch @ P_tap(raw_key) directly (zero cached shortcut): if W_ch
        is zeroed or unaligned, returns None.
        """
        if tap_name not in self.taps or not candidate_hint_vecs:
            return None
        by_ch: Dict[int, List[str]] = {}
        source_list = self.certified_registry if self.certified_registry else self.episode_metadata
        for m in source_list:
            if m.get("source_tag") != "CERTIFIED_ANCHOR":
                continue
            gloss = str(m.get("gloss", ""))
            if not gloss.startswith("hint:"):
                continue
            hint_text = gloss[len("hint:") :].strip()
            if hint_text not in candidate_hint_vecs:
                continue
            ch_id = int(m.get("channel_id", 0))
            if 0 <= ch_id < len(self.channels):
                bucket = by_ch.setdefault(ch_id, [])
                if hint_text not in bucket:
                    bucket.append(hint_text)
        if not by_ch:
            return None

        best_text = ""
        best_cos = -1.0
        best_ch = -1
        with torch.no_grad():
            for ch_id, texts in by_ch.items():
                v_rec = self.read(tap_name, raw_key, channel_id=ch_id).reshape(-1)
                v_norm = float(v_rec.norm().item())
                if v_norm < min_norm:
                    continue
                v_unit = v_rec / v_norm
                for txt in texts:
                    v_cand = candidate_hint_vecs[txt].to(dtype=v_unit.dtype, device=v_unit.device).reshape(-1)
                    c_norm = float(v_cand.norm().item())
                    if c_norm <= 1e-12:
                        continue
                    cos = float(torch.dot(v_unit, v_cand / c_norm).item())
                    if cos > best_cos:
                        best_cos = cos
                        best_text = txt
                        best_ch = ch_id
        if best_ch >= 0 and best_cos >= min_cos:
            return (best_text, best_cos, best_ch)
        return None

    def verify_hypothesis_with_world_echo(
        self,
        proposal_id: int,
        psi_pred: Tensor,
        psi_echo: Tensor,
        *,
        theta_echo: float = 0.55,
        prev_e_diss: float | None = None,
        btsp_trace: object | None = None,
        prime_bias_blocked: bool = False,
        epistemic_question: object | None = None,
    ) -> Dict[str, object]:
        """Promote quarantined HYPOTHESIS -> VERIFIED strictly after consonant sensory echo.

        Refuses promotion when prime_bias_blocked is True or an EpistemicQuestion flags
        PRIME_SCALE_BIAS contradiction from the dual near/far prime-graph detector.
        """
        rec = None
        for q_rec in self.quarantine_episodes:
            if int(q_rec.get("proposal_id", -1)) == int(proposal_id):
                rec = q_rec
                break
        gate = compute_world_echo_gate(psi_pred, psi_echo)
        q_kind = str(getattr(epistemic_question, "ambiguity_kind", "")) if epistemic_question is not None else ""
        if prime_bias_blocked or q_kind == "PRIME_SCALE_BIAS":
            return {"promoted": False, "reason": "PRIME_GRAPH_CONTRADICTION", **gate}
        if rec is None:
            return {"promoted": False, "reason": "PROPOSAL_NOT_FOUND", **gate}
        diss_ok = (
            gate["e_dissonance"] < float(prev_e_diss)
            if prev_e_diss is not None
            else (gate["e_dissonance"] <= gate["e_consonance"])
        )
        if not (gate["g_real"] > float(theta_echo) and diss_ok):
            return {"promoted": False, "reason": "INSUFFICIENT_ECHO", **gate}

        val = rec["value"].clone()  # type: ignore[union-attr]
        if btsp_trace is not None and hasattr(btsp_trace, "step"):
            btsp_trace.step(val[: min(val.numel(), getattr(btsp_trace, "n_pre", val.numel()))], delta_tau_cog=0.1)  # type: ignore[attr-defined]
        w_res = self.write_episode(
            tap_name=str(rec["tap"]),
            raw_key=rec["key"].clone(),  # type: ignore[union-attr]
            value=val,
            source_tag=SourceTag.VERIFIED,
            gloss=str(rec.get("gloss", "verified_hypothesis")),
            protect_anchor=True,
            key_is_projected=True,
        )
        if w_res["status"] == "WRITTEN":
            rec["status"] = "VERIFIED"
            rec["source_tag"] = SourceTag.VERIFIED
            return {"promoted": True, "channel_id": int(w_res["channel_id"]), **gate}
        return {"promoted": False, "reason": str(w_res["status"]), **gate}

    def snapshot(self) -> Dict[str, object]:
        return {
            "channels": copy.deepcopy(self.channels),
            "taps": {n: copy.deepcopy(t) for n, t in self.taps.items()},
            "quarantine": copy.deepcopy(self.quarantine_episodes),
            "episode_metadata": copy.deepcopy(self.episode_metadata),
            "certified_registry": copy.deepcopy(self.certified_registry),
            "next_proposal_id": self._next_proposal_id,
            "spawn_count": self.spawn_count,
            "prune_count": self.prune_count,
            "budget": copy.deepcopy(self.budget),
        }

    def restore(self, snap: Dict[str, object]) -> None:
        self.channels = snap["channels"]  # type: ignore[assignment]
        self.taps = snap["taps"]  # type: ignore[assignment]
        self.quarantine_episodes = snap["quarantine"]  # type: ignore[assignment]
        self.episode_metadata = snap["episode_metadata"]  # type: ignore[assignment]
        self.certified_registry = snap.get("certified_registry", [])  # type: ignore[assignment]
        self._next_proposal_id = int(snap.get("next_proposal_id", self._next_proposal_id))  # type: ignore[arg-type]
        self.spawn_count = int(snap["spawn_count"])  # type: ignore[arg-type]
        self.prune_count = int(snap["prune_count"])  # type: ignore[arg-type]
        self.budget = snap["budget"]  # type: ignore[assignment]
        self._invalidate_cache()


class TelescopingNucleusMemory:
    """Telescoping cycle-close SU(2)/GHRR nucleus promotion & reversible unbinding to Episode 0.

    On cycle close t, binds N_t = C_t * N_{t-1} and writes conjugate key conj(C_t) into Holon
    joint-nullspace memory under an orthogonal level key k_t. Unbinding reads conj(C_t) directly
    from Holon weight matrices (zero cached value list!) and recovers N_0 identically.
    """

    def __init__(
        self,
        holon: Holon,
        tap_name: str = "nucleus",
        n0: Tensor | None = None,
    ) -> None:
        self.holon = holon
        self.tap_name = tap_name
        if tap_name not in self.holon.taps:
            self.holon.attach_tap(tap_name, d_in=self.holon.d_k)
        if n0 is None:
            init = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
        else:
            init = n0.detach().to(dtype=torch.float64).clone()
            init = init / init.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        self.nucleus_c0: Tensor = init.clone()
        self.level_records: List[Tuple[Tensor, int]] = []  # (key k_t, channel_id) — ZERO cached C_t!
        # Deterministic orthogonal basis pool for lossless Holon retrieval across levels
        gen = torch.Generator(device="cpu").manual_seed(20270807)
        q_basis, _ = torch.linalg.qr(torch.randn((self.holon.d_k, self.holon.d_k), generator=gen, dtype=torch.float64))
        self._basis: Tensor = q_basis

    def promote_cycle(self, cycle_rotor: Tensor) -> Tensor:
        """Bind cycle rotor onto current nucleus N_t = C_t * N_{t-1} and store conj(C_t) in Holon."""
        c = cycle_rotor.detach().to(dtype=torch.float64)
        c_u = c / c.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        self.nucleus_c0 = quat_mul(c_u, self.nucleus_c0)
        c_conj = quat_conj(c_u).reshape(-1)
        val = torch.zeros((self.holon.d_out,), dtype=torch.float64)
        n_v = min(self.holon.d_out, c_conj.numel())
        val[:n_v] = c_conj[:n_v]

        lvl = len(self.level_records)
        col_idx = lvl % self.holon.d_k
        k_t = self._basis[:, col_idx].clone()
        # Spawn a fresh channel cleanly if current channel hits orthogonal slot capacity
        ch_id = self.holon.channels[-1].channel_id
        if self.holon.protected_rank(ch_id) >= max(1, self.holon.d_k - 1):
            ch_id = self.holon.auto_mitosis(gloss=f"nucleus_lvl_{lvl}", source_tag=SourceTag.VERIFIED)
        res = self.holon.write_episode(
            tap_name=self.tap_name,
            raw_key=k_t,
            value=val,
            source_tag=SourceTag.VERIFIED,
            gloss=f"nucleus_conj_{lvl}",
            protect_anchor=True,
            channel_id=ch_id,
            allow_mitosis=False,
            key_is_projected=True,
        )
        if res["status"] != "WRITTEN":
            ch_id = self.holon.auto_mitosis(gloss=f"nucleus_ovf_{lvl}", source_tag=SourceTag.VERIFIED)
            res = self.holon.write_episode(
                tap_name=self.tap_name,
                raw_key=k_t,
                value=val,
                source_tag=SourceTag.VERIFIED,
                gloss=f"nucleus_conj_{lvl}",
                protect_anchor=True,
                channel_id=ch_id,
                allow_mitosis=False,
                key_is_projected=True,
            )
        self.level_records.append((k_t, int(res["channel_id"])))
        return self.nucleus_c0.clone()

    def unbind_to_origin(self) -> Tensor:
        """Read conj(C_t) strictly from Holon weights and unbind back to Episode 0."""
        cur = self.nucleus_c0.clone()
        shape_q = cur.shape
        n_flat = cur.numel()
        for k_t, ch_id in reversed(self.level_records):
            v_rec = self.holon.read(self.tap_name, k_t, channel_id=ch_id).reshape(-1)
            c_conj_hat = v_rec[:n_flat].view(shape_q)
            c_conj_hat = c_conj_hat / c_conj_hat.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            cur = quat_mul(c_conj_hat, cur)
        return cur


__all__ = [
    "SourceTag",
    "QUARANTINED_SOURCE_TAGS",
    "ChannelMaturity",
    "compute_world_echo_gate",
    "fit_orthogonal_procrustes",
    "flint_householder_reflect",
    "Rank2CayleyContextSpinor",
    "HolonTap",
    "HolonChannel",
    "MoRAMBudget",
    "nullspace_projector",
    "shy_compact_episodes",
    "Holon",
    "TelescopingNucleusMemory",
]
