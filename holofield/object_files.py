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
"""Phase 2B class-agnostic pre-linguistic object files, binding, curiosity & affordances.

Compact pre-linguistic state budget (verified exact = 2,776 B = 2.71 KiB <= 4.67 KiB):
  - `ObjectFileBank(max_slots=16)`:           (16, 32) FP32 = 2,048 B (128 B/slot)
  - `AKOrNHopfBinder(n_slots=16)`:            (39,)    FP32 =   156 B
  - `LearningProgressCuriosity(n_buckets=16)`:(2, 16)  FP32 =   128 B
  - `AffordanceWorldModel(feat_dim=12, n_aff=6)`: W_aff 288 B + gravity 12 B = 300 B
  - `ToroidalGridAttractor(spatial_dim=3)`:   (3, 3, 2) FP64 =  144 B
  - Total:                                                     2,776 B (2.71 KiB)
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import Tensor

from holofield.connectome import ToroidalGridAttractor

REGIME_EMPTY: float = 0.0
REGIME_VISIBLE: float = 1.0
REGIME_OUT_OF_FOV: float = 2.0
REGIME_OCCLUDED: float = 3.0
REGIME_CONTAINED: float = 4.0

AFFORDANCE_NAMES: Tuple[str, ...] = (
    "passable",
    "climbable",
    "pressable",
    "graspable",
    "ingestible",
    "hazard",
)

# Slot field indices inside ObjectFileBank.slots[i, 0:32] (128 B/slot)
SL_POS = slice(0, 3)
SL_VEL = slice(3, 6)
SL_ACC = slice(6, 9)
SL_COL = slice(9, 12)
SL_EXT = slice(12, 15)
SL_REGIME = 15
SL_CONF = 16
SL_AGE = 17
SL_CARRIER = 18
SL_ANIMACY = 19
SL_VOE = 20
SL_SUPPORT = 21
SL_AFF = slice(22, 28)
SL_DEPTH = 28
SL_DISP = 29
SL_PHASE = 30
SL_SORTAL = 31


class ObjectFileBank:
    """Class-agnostic 128 B/slot persistent object files (2,048 B exact for 16 slots).

    Maintains 4-regime persistence (VISIBLE, OUT_OF_FOV, OCCLUDED, CONTAINED),
    carrier displacement propagation for Stage-6 invisible displacement, physics
    Violation-of-Expectation (VoE) surprise, and non-ballistic animacy scores.
    """

    def __init__(self, max_slots: int = 16, device: torch.device | str = "cpu") -> None:
        self.max_slots = int(max_slots)
        self.device = torch.device(device)
        self.slots = torch.zeros((self.max_slots, 32), device=self.device, dtype=torch.float32)
        self.slots[:, SL_CARRIER] = -1.0
        self.slots[:, SL_SORTAL] = -1.0

    @property
    def nbytes(self) -> int:
        return int(self.slots.numel() * self.slots.element_size())

    def reset(self) -> None:
        self.slots.zero_()
        self.slots[:, SL_CARRIER] = -1.0
        self.slots[:, SL_SORTAL] = -1.0

    def upsert(
        self,
        slot_idx: int,
        pos_3d: Tensor | Tuple[float, float, float],
        *,
        color_opp: Optional[Tensor | Tuple[float, float, float]] = None,
        extent_3d: Optional[Tensor | Tuple[float, float, float]] = None,
        confidence: float = 1.0,
        regime: float = REGIME_VISIBLE,
        carrier_slot: int = -1,
        dt: float = 0.05,
        gravity: float = -9.81,
    ) -> float:
        """Insert or update a slot, returning VoE surprise from ballistic/continuity prediction."""
        i = int(slot_idx)
        p_new = torch.as_tensor(pos_3d, device=self.device, dtype=torch.float32)
        was_active = float(self.slots[i, SL_REGIME].item()) != REGIME_EMPTY
        voe = 0.0

        if was_active:
            p_old = self.slots[i, SL_POS].clone()
            v_old = self.slots[i, SL_VEL].clone()
            p_pred = p_old + v_old * float(dt)
            err = p_new - p_pred
            voe = float(err.norm().item())
            v_new = (p_new - p_old) / max(1e-4, float(dt))
            a_new = (v_new - v_old) / max(1e-4, float(dt))
            # Expected free-fall acceleration only when unsupported above ground (y > extent_y + 0.03)
            ext_y = float(self.slots[i, 13].item())
            supported = float(p_new[1].item()) <= max(0.05, ext_y + 0.04)
            expected_a = torch.tensor([0.0, 0.0 if supported else float(gravity), 0.0], device=self.device)
            non_ballistic = float((a_new - expected_a).norm().item())
            prev_anim = float(self.slots[i, SL_ANIMACY].item())
            # Smooth animacy detector: sustained self-propelled acceleration raises score
            anim_obs = min(1.0, max(0.0, (non_ballistic - 0.6) / 4.0))
            self.slots[i, SL_ANIMACY] = 0.72 * prev_anim + 0.28 * anim_obs
            self.slots[i, SL_VEL] = 0.55 * v_old + 0.45 * v_new
            self.slots[i, SL_ACC] = a_new
            self.slots[i, SL_VOE] = voe
        else:
            self.slots[i, SL_VEL] = 0.0
            self.slots[i, SL_ACC] = 0.0
            self.slots[i, SL_VOE] = 0.0

        self.slots[i, SL_POS] = p_new
        if color_opp is not None:
            self.slots[i, SL_COL] = torch.as_tensor(color_opp, device=self.device, dtype=torch.float32)
        if extent_3d is not None:
            self.slots[i, SL_EXT] = torch.as_tensor(extent_3d, device=self.device, dtype=torch.float32)
        self.slots[i, SL_REGIME] = float(regime)
        self.slots[i, SL_CONF] = float(max(0.0, min(1.0, confidence)))
        self.slots[i, SL_AGE] = 0.0
        self.slots[i, SL_CARRIER] = float(carrier_slot)
        self.slots[i, SL_SUPPORT] = 1.0 if float(p_new[1].item()) <= max(0.06, float(self.slots[i, 13].item()) + 0.05) else 0.0
        return voe

    def mark_regime(self, slot_idx: int, regime: float, carrier_slot: int = -1) -> None:
        i = int(slot_idx)
        self.slots[i, SL_REGIME] = float(regime)
        self.slots[i, SL_CARRIER] = float(carrier_slot)

    def predict_unobserved(self, dt: float = 0.05, conf_decay: float = 0.992) -> None:
        """Propagate occluded / out-of-FOV / contained slots and transfer carrier motion."""
        # First propagate non-contained invisible slots by velocity
        for i in range(self.max_slots):
            reg = float(self.slots[i, SL_REGIME].item())
            if reg in (REGIME_OUT_OF_FOV, REGIME_OCCLUDED):
                self.slots[i, SL_POS] = self.slots[i, SL_POS] + self.slots[i, SL_VEL] * float(dt)
                self.slots[i, SL_AGE] = self.slots[i, SL_AGE] + 1.0
                self.slots[i, SL_CONF] = self.slots[i, SL_CONF] * float(conf_decay)
        # Then transfer carrier position/velocity to contained slots (Stage-6 persistence)
        for i in range(self.max_slots):
            reg = float(self.slots[i, SL_REGIME].item())
            cid = int(round(float(self.slots[i, SL_CARRIER].item())))
            if reg == REGIME_CONTAINED and 0 <= cid < self.max_slots:
                self.slots[i, SL_POS] = self.slots[cid, SL_POS].clone()
                self.slots[i, SL_VEL] = self.slots[cid, SL_VEL].clone()
                self.slots[i, SL_AGE] = self.slots[i, SL_AGE] + 1.0
                self.slots[i, SL_CONF] = self.slots[i, SL_CONF] * max(conf_decay, 0.996)

    def transfer_container(self, content_slot: int, from_carrier: int, to_carrier: int) -> None:
        """Transfer contained object slot cleanly from one carrier to another."""
        i = int(content_slot)
        cur = int(round(float(self.slots[i, SL_CARRIER].item())))
        if cur == int(from_carrier) or cur == -1:
            self.slots[i, SL_CARRIER] = float(to_carrier)
            self.slots[i, SL_REGIME] = REGIME_CONTAINED
            if 0 <= int(to_carrier) < self.max_slots:
                self.slots[i, SL_POS] = self.slots[int(to_carrier), SL_POS].clone()

    def predict_voe_discrepancy(
        self,
        slot_idx: int,
        observed_pos: Tensor | Tuple[float, float, float],
        observed_color: Optional[Tensor | Tuple[float, float, float]] = None,
        observed_visible: bool = True,
        expected_visible: bool = True,
        dt: float = 0.05,
    ) -> float:
        """Compute composite Violation-of-Expectation surprise (solidity, permanence, continuity, color)."""
        i = int(slot_idx)
        reg = float(self.slots[i, SL_REGIME].item())
        if reg == REGIME_EMPTY:
            return 0.0
        obs_p = torch.as_tensor(observed_pos, device=self.device, dtype=torch.float32)
        pred_p = self.slots[i, SL_POS] + self.slots[i, SL_VEL] * float(dt)
        pos_err = float((obs_p - pred_p).norm().item())
        vis_err = 1.6 if (bool(expected_visible) != bool(observed_visible)) else 0.0
        col_err = 0.0
        if observed_color is not None:
            oc = torch.as_tensor(observed_color, device=self.device, dtype=torch.float32)
            col_err = float((oc - self.slots[i, SL_COL]).norm().item())
        voe = pos_err + vis_err + 1.2 * col_err
        self.slots[i, SL_VOE] = voe
        return voe

    def upsert_associative(
        self,
        sortal_id: int,
        pos_3d: Tensor | Tuple[float, float, float],
        *,
        color_opp: Optional[Tensor | Tuple[float, float, float]] = None,
        extent_3d: Optional[Tensor | Tuple[float, float, float]] = None,
        confidence: float = 1.0,
        regime: float = REGIME_VISIBLE,
        match_radius: float = 0.35,
        dt: float = 0.05,
    ) -> Tuple[int, float]:
        """Multi-instance associative upsert (same class at distinct bearings -> distinct slots!).

        Keeps self.slots shape (max_slots, 32) FP32 exact (2,048 B @ 16 slots).
        Returns (slot_idx, voe_surprise).
        """
        p_new = torch.as_tensor(pos_3d, device=self.device, dtype=torch.float32)
        c_new = (
            torch.as_tensor(color_opp, device=self.device, dtype=torch.float32)
            if color_opp is not None
            else None
        )
        sid = float(int(sortal_id))
        best_match = -1
        best_dist = float(match_radius)
        empty_idx = -1
        stalest_idx = 0
        stalest_score = 1e9

        for i in range(self.max_slots):
            reg = float(self.slots[i, SL_REGIME].item())
            if reg == REGIME_EMPTY:
                if empty_idx < 0:
                    empty_idx = i
                continue
            conf_i = float(self.slots[i, SL_CONF].item())
            age_i = float(self.slots[i, SL_AGE].item())
            fresh = conf_i - 0.01 * age_i
            if fresh < stalest_score:
                stalest_score = fresh
                stalest_idx = i
            if float(self.slots[i, SL_SORTAL].item()) != sid:
                continue
            dist = float((self.slots[i, SL_POS] - p_new).norm().item())
            if dist <= best_dist:
                if c_new is not None:
                    c_old = self.slots[i, SL_COL]
                    c_cos = float(
                        ((c_old * c_new).sum() / (c_old.norm().clamp_min(1e-6) * c_new.norm().clamp_min(1e-6))).item()
                    )
                    if c_cos < 0.35:
                        continue
                best_dist = dist
                best_match = i

        target_slot = best_match if best_match >= 0 else (empty_idx if empty_idx >= 0 else stalest_idx)
        self.slots[target_slot, SL_SORTAL] = sid
        voe = self.upsert(
            target_slot,
            p_new,
            color_opp=color_opp,
            extent_3d=extent_3d,
            confidence=confidence,
            regime=regime,
            dt=dt,
        )
        return target_slot, voe

    def query_most_likely_slot(self, target_color: Tensor | Tuple[float, float, float]) -> int:
        tc = torch.as_tensor(target_color, device=self.device, dtype=torch.float32)
        best_i = -1
        best_s = -1e9
        for i in range(self.max_slots):
            if float(self.slots[i, SL_REGIME].item()) == REGIME_EMPTY:
                continue
            d = float((self.slots[i, SL_COL] - tc).norm().item())
            score = float(self.slots[i, SL_CONF].item()) - 2.0 * d
            if score > best_s:
                best_s = score
                best_i = i
        return best_i


class AKOrNHopfBinder:
    """Kuramoto-Hopf oscillator binding layer with exact 156 B FP32 state (39 floats).

    State layout (39 floats = 156 B):
      - `state[0:32]`: 16 unit phasors (cos, sin)
      - `state[32:39]`: 7 global order/synchronization summary registers
    """

    def __init__(self, n_slots: int = 16, device: torch.device | str = "cpu") -> None:
        if int(n_slots) != 16:
            raise ValueError("AKOrNHopfBinder exact 156 B layout targets n_slots=16.")
        self.n_slots = 16
        self.device = torch.device(device)
        self.state = torch.zeros((39,), device=self.device, dtype=torch.float32)
        angles = torch.linspace(0.0, 2.0 * math.pi * (15.0 / 16.0), 16, device=self.device)
        self.state[0:32:2] = torch.cos(angles)
        self.state[1:32:2] = torch.sin(angles)

    @property
    def nbytes(self) -> int:
        return int(self.state.numel() * self.state.element_size())

    def bind_step(
        self,
        slot_features: Tensor,
        *,
        n_iters: int = 4,
        k_coup: float = 0.55,
        dt: float = 0.15,
    ) -> Tensor:
        """Run 3-5 Kuramoto-Hopf coupling steps grouping similar object features in phase."""
        feats = slot_features.to(device=self.device, dtype=torch.float32)
        norm_f = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        sim = norm_f @ norm_f.T  # (16, 16) feature affinity
        # Positive coupling attracts identical parts; weak negative repels distinct objects
        w_coup = torch.where(sim > 0.72, sim, -0.35 * (1.0 - sim))
        w_coup.fill_diagonal_(0.0)

        p = self.state[0:32].view(16, 2).clone()
        for _ in range(int(n_iters)):
            # Kuramoto torque in R^2: dtheta_i = k * sum_j W_ij * (p_i x p_j)
            cross = p[:, 0:1] * p[:, 1:2].T - p[:, 1:2] * p[:, 0:1].T
            torque = float(k_coup) * (w_coup * cross).sum(dim=1)
            ang = torch.atan2(p[:, 1], p[:, 0]) + float(dt) * torque
            p = torch.stack([torch.cos(ang), torch.sin(ang)], dim=-1)

        self.state[0:32] = p.reshape(-1)
        mean_vec = p.mean(dim=0)
        order_r = float(mean_vec.norm().item())
        self.state[32] = order_r
        self.state[33] = float(mean_vec[0].item())
        self.state[34] = float(mean_vec[1].item())
        self.state[35] = float(sim.mean().item())
        self.state[36] = float(p[:, 0].std().item())
        self.state[37] = float(p[:, 1].std().item())
        self.state[38] = float(n_iters)
        return torch.atan2(p[:, 1], p[:, 0])


class LearningProgressCuriosity:
    """Anti-Noisy-TV Learning Progress curiosity with exact 128 B dual-EMA state.

    `state`: `(2, 16)` FP32 (`err_fast`, `err_slow`) = 128 B exact.
    `LP_k = max(0, slow - fast) / (1 + 4 * aleatoric_var) + emp_bonus`.
    """

    def __init__(
        self,
        n_buckets: int = 16,
        alpha_fast: float = 0.28,
        alpha_slow: float = 0.04,
        device: torch.device | str = "cpu",
    ) -> None:
        self.n_buckets = int(n_buckets)
        self.alpha_fast = float(alpha_fast)
        self.alpha_slow = float(alpha_slow)
        self.device = torch.device(device)
        self.state = torch.full((2, self.n_buckets), 0.5, device=self.device, dtype=torch.float32)

    @property
    def nbytes(self) -> int:
        return int(self.state.numel() * self.state.element_size())

    def reset(self, init_err: float = 0.5) -> None:
        self.state.fill_(float(init_err))

    def update(
        self,
        bucket: int,
        pred_err: float,
        *,
        aleatoric_var: float = 0.0,
        empowerment: float = 0.0,
    ) -> float:
        """Update bucket fast/slow EMA and return intrinsic LP_k reward."""
        k = int(bucket) % self.n_buckets
        e = max(0.0, float(pred_err))
        fast = (1.0 - self.alpha_fast) * float(self.state[0, k].item()) + self.alpha_fast * e
        slow = (1.0 - self.alpha_slow) * float(self.state[1, k].item()) + self.alpha_slow * e
        self.state[0, k] = fast
        self.state[1, k] = slow
        lp = max(0.0, slow - fast) / (1.0 + 4.0 * max(0.0, float(aleatoric_var)))
        return lp + 0.02 * max(0.0, float(empowerment))

    def score_buckets(self, aleatoric_vars: Optional[Tensor] = None) -> Tensor:
        lp = (self.state[1] - self.state[0]).clamp_min(0.0)
        if aleatoric_vars is not None:
            av = aleatoric_vars.to(device=self.device, dtype=torch.float32).clamp_min(0.0)
            lp = lp / (1.0 + 4.0 * av)
        return lp


class AffordanceWorldModel:
    """Compact local delta-rule affordance model (`W_aff`: 12x6 = 288 B, `gravity`: 12 B)."""

    def __init__(self, feat_dim: int = 12, n_aff: int = 6, device: torch.device | str = "cpu") -> None:
        self.feat_dim = int(feat_dim)
        self.n_aff = int(n_aff)
        self.device = torch.device(device)
        self.W_aff = torch.zeros((self.feat_dim, self.n_aff), device=self.device, dtype=torch.float32)
        self.gravity = torch.tensor([0.0, -9.81, 0.0], device=self.device, dtype=torch.float32)

    @property
    def nbytes(self) -> int:
        return int(
            self.W_aff.numel() * self.W_aff.element_size()
            + self.gravity.numel() * self.gravity.element_size()
        )

    def predict(self, feat: Tensor) -> Tensor:
        x = feat.to(device=self.device, dtype=torch.float32)
        return torch.sigmoid(x @ self.W_aff)

    def update(self, feat: Tensor, target_aff: Tensor, lr: float = 0.08) -> float:
        x = feat.to(device=self.device, dtype=torch.float32)
        y = target_aff.to(device=self.device, dtype=torch.float32)
        if x.ndim == 1:
            x = x.unsqueeze(0)
            y = y.unsqueeze(0)
        pred = torch.sigmoid(x @ self.W_aff)
        err = y - pred
        self.W_aff.add_(float(lr) * (x.T @ err) / float(max(1, x.shape[0])))
        return float(err.abs().mean().item())


def normalized_mutual_info(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    """Pure-NumPy Normalized Mutual Information (arithmetic mean denominator) in [0, 1]."""
    yt = np.asarray(labels_true).ravel()
    yp = np.asarray(labels_pred).ravel()
    n = yt.size
    if n == 0:
        return 0.0
    u_t, it = np.unique(yt, return_inverse=True)
    u_p, ip = np.unique(yp, return_inverse=True)
    ct = np.zeros((u_t.size, u_p.size), dtype=np.float64)
    np.add.at(ct, (it, ip), 1.0)
    ptp = ct / float(n)
    pt = ptp.sum(axis=1, keepdims=True)
    pp = ptp.sum(axis=0, keepdims=True)
    nz = ptp > 0.0
    mi = float(np.sum(ptp[nz] * np.log(ptp[nz] / (pt * pp)[nz])))
    ht = -float(np.sum(pt[pt > 0.0] * np.log(pt[pt > 0.0])))
    hp = -float(np.sum(pp[pp > 0.0] * np.log(pp[pp > 0.0])))
    denom = 0.5 * (ht + hp)
    if denom <= 1e-12:
        return 1.0 if ht <= 1e-12 and hp <= 1e-12 else 0.0
    return max(0.0, min(1.0, mi / denom))


class PrototypeSortalCrystallizer:
    """NREM spherical von Mises-Fisher k-means crystallizing class-agnostic sortal prototypes."""

    def __init__(self, n_clusters: int = 4, n_iters: int = 20, seed: int = 202601) -> None:
        self.n_clusters = int(n_clusters)
        self.n_iters = int(n_iters)
        self.seed = int(seed)
        self.prototypes: Optional[Tensor] = None

    def fit_predict(self, features: Tensor) -> Tensor:
        x = features.float()
        x = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        n = x.shape[0]
        k = min(self.n_clusters, n)
        g = torch.Generator(device="cpu").manual_seed(self.seed)
        # Farthest-first spherical seeding for deterministic high-NMI convergence
        first = int(torch.randint(0, n, (1,), generator=g).item())
        chosen: List[int] = [first]
        for _ in range(1, k):
            sims = x @ x[chosen].T  # (N, len(chosen))
            max_sim = sims.amax(dim=1)
            nxt = int(torch.argmin(max_sim).item())
            chosen.append(nxt)
        mu = x[chosen].clone()
        labels = torch.zeros((n,), dtype=torch.long)
        for _ in range(self.n_iters):
            sims = x @ mu.T
            labels = torch.argmax(sims, dim=1)
            for c in range(k):
                mask = labels == c
                if bool(mask.any()):
                    mean_v = x[mask].mean(dim=0)
                    mu[c] = mean_v / mean_v.norm().clamp_min(1e-8)
        self.prototypes = mu.detach()
        return labels

    def predict(self, features: Tensor) -> Tensor:
        if self.prototypes is None:
            raise RuntimeError("PrototypeSortalCrystallizer must be fitted before predict().")
        x = features.float()
        x = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        return torch.argmax(x @ self.prototypes.T, dim=1)


def prelinguistic_state_bytes(
    bank: ObjectFileBank,
    binder: AKOrNHopfBinder,
    curiosity: LearningProgressCuriosity,
    affordance: AffordanceWorldModel,
    torus_3d: ToroidalGridAttractor,
) -> Dict[str, int]:
    """Return exact byte breakdown of the pre-linguistic 3D cognitive core."""
    torus_bytes = int(torus_3d.state.numel() * torus_3d.state.element_size())
    parts = {
        "object_files": bank.nbytes,
        "akorn_hopf": binder.nbytes,
        "lp_curiosity": curiosity.nbytes,
        "affordance_world": affordance.nbytes,
        "torus_3d": torus_bytes,
    }
    parts["total"] = sum(parts.values())
    return parts


__all__ = [
    "REGIME_EMPTY",
    "REGIME_VISIBLE",
    "REGIME_OUT_OF_FOV",
    "REGIME_OCCLUDED",
    "REGIME_CONTAINED",
    "AFFORDANCE_NAMES",
    "ObjectFileBank",
    "AKOrNHopfBinder",
    "LearningProgressCuriosity",
    "AffordanceWorldModel",
    "PrototypeSortalCrystallizer",
    "normalized_mutual_info",
    "prelinguistic_state_bytes",
]
