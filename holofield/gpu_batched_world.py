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
"""GPU-resident batched multi-room Marmoset trainer (B = 4,096+ rooms, zero CPU loop).

Runs thousands of parallel occluded 2D dual-Marmoset rooms entirely in PyTorch VRAM
tensors (zero-copy wp.from_torch() ready) coupled to our fused SM_86 float4 zero-SFU
SU(2) Cayley Holosphere kernel:
  - Delayed Yagishita (Delta_t = 2) band-pass eligibility traces * VTA dopamine RPE
  - Contingent vs. yoked non-contingent causal control
  - Oja column L2 homeostatic normalization & online cerebellar predictor (w_cb)
  - Vectorized wall/doorway collision, key unlock, barter, and rule reversals
  - Direct weight export/import into the interactive DualMarmosetWorld Observatory.
"""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING, Dict, Literal

import torch
from torch import Tensor

from holofield.cuda_kernels import su2_cayley_fused_loops
from holofield.developmental_agent import CTX_DIM, FULL_VOCAB_34, N_ACTIONS, OBS_DIM
from holofield.holosphere import build_directed_simplex_edges
from holofield.spinor_math import random_unit_su2

if TYPE_CHECKING:
    from holofield.marmoset_world import DualMarmosetWorld

ControlMode = Literal["contingent", "yoked"]


class BatchedGPUMarmosetWorld:
    """Vectorized B-room dual-Marmoset simulator running entirely on GPU (or CPU fallback)."""

    def __init__(
        self,
        batch_size: int = 4096,
        device: str | torch.device | None = None,
        seed: int = 20261227,
        control_mode: ControlMode = "contingent",
        use_fused_su2: bool = True,
        eta_vocal: float = 0.55,
        eta_cb: float = 0.12,
        layout: Literal["2room", "4room"] = "2room",
    ) -> None:
        self.batch_size = int(batch_size)
        self.device = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.seed = int(seed)
        self.control_mode: ControlMode = control_mode
        self.use_fused_su2 = bool(use_fused_su2)
        self.eta_vocal = float(eta_vocal)
        self.eta_cb = float(eta_cb)
        self.layout: Literal["2room", "4room"] = layout
        self.n_vocab = len(FULL_VOCAB_34)
        if layout == "4room":
            self.width = 16.0
            self.height = 12.0
            self.door_cx = 4.5
            self.wall_y = 6.0
            self.wall_x: float | None = 8.0
        else:
            self.width = 8.0
            self.height = 6.0
            self.door_cx = 4.5
            self.wall_y = 2.0
            self.wall_x = None
        self.step_num = 0

        gen_cpu = torch.Generator(device="cpu").manual_seed(self.seed)
        self.rng = torch.Generator(device=self.device).manual_seed(self.seed + 17)

        B = self.batch_size
        dev = self.device

        # Positions (x, y) & drives (hunger, thirst, adenosine)
        if layout == "4room":
            self.pos_a = torch.tensor([2.5, 2.5], device=dev).expand(B, 2).clone()
            self.pos_b = torch.tensor([12.5, 9.5], device=dev).expand(B, 2).clone()
            self.food_pos = torch.tensor([2.5, 1.5], device=dev).expand(B, 2).clone()
            self.drink_pos = torch.tensor([2.5, 10.5], device=dev).expand(B, 2).clone()
            self.red_key_pos = torch.tensor([14.5, 4.5], device=dev).expand(B, 2).clone()
            self.blue_key_pos = torch.tensor([1.5, 7.5], device=dev).expand(B, 2).clone()
            self.danger_pos = torch.tensor([11.5, 4.5], device=dev).expand(B, 2).clone()
            self.switch_pos = torch.tensor([6.5, 2.5], device=dev).expand(B, 2).clone()
            self.gates_locked = torch.ones((B,), dtype=torch.bool, device=dev)
        else:
            self.pos_a = torch.tensor([1.5, 1.0], device=dev).expand(B, 2).clone()
            self.pos_b = torch.tensor([6.0, 4.0], device=dev).expand(B, 2).clone()
            self.food_pos = torch.tensor([1.5, 0.5], device=dev).expand(B, 2).clone()
            self.drink_pos = torch.tensor([6.5, 5.5], device=dev).expand(B, 2).clone()
            self.red_key_pos = torch.tensor([6.5, 0.5], device=dev).expand(B, 2).clone()
            self.blue_key_pos = torch.tensor([2.5, 4.5], device=dev).expand(B, 2).clone()
            self.danger_pos = torch.tensor([3.5, 3.5], device=dev).expand(B, 2).clone()
            self.switch_pos = torch.tensor([0.0, 0.0], device=dev).expand(B, 2).clone()
            self.gates_locked = torch.zeros((B,), dtype=torch.bool, device=dev)
        self.drives_a = torch.tensor([0.25, 0.68, 0.12], device=dev).expand(B, 3).clone()
        self.drives_b = torch.tensor([0.68, 0.22, 0.12], device=dev).expand(B, 3).clone()
        self.door_locked = torch.ones((B,), dtype=torch.bool, device=dev)
        self.door_is_blue = (torch.rand((B,), generator=self.rng, device=dev) < 0.5)
        self.ticks_open = torch.zeros((B,), dtype=torch.int32, device=dev)
        self.alpha_logic_bias = (torch.rand((B,), generator=self.rng, device=dev) - 0.5) * 0.40

        # Learned vocal weights (B, 24, 34) + Yagishita Delta_t=2 eligibility traces
        self.w_vocal_a = (torch.randn((B, CTX_DIM, self.n_vocab), generator=self.rng, device=dev) * 0.02)
        self.w_vocal_b = (torch.randn((B, CTX_DIM, self.n_vocab), generator=self.rng, device=dev) * 0.02)
        self.e_rise_a = torch.zeros_like(self.w_vocal_a)
        self.e_slow_a = torch.zeros_like(self.w_vocal_a)
        self.e_rise_b = torch.zeros_like(self.w_vocal_b)
        self.e_slow_b = torch.zeros_like(self.w_vocal_b)

        # Delayed Delta_t=2 outcome ring buffers (slots 0, 1)
        self.pending_hit_a = torch.zeros((B, 2), dtype=torch.float32, device=dev)
        self.pending_valid_a = torch.zeros((B, 2), dtype=torch.bool, device=dev)
        self.pending_hit_b = torch.zeros((B, 2), dtype=torch.float32, device=dev)
        self.pending_valid_b = torch.zeros((B, 2), dtype=torch.bool, device=dev)

        # Cerebellar forward predictor weights (B, 12, 32)
        self.w_cb_a = torch.zeros((B, OBS_DIM, CTX_DIM + N_ACTIONS), device=dev)
        self.w_cb_b = torch.zeros((B, OBS_DIM, CTX_DIM + N_ACTIONS), device=dev)
        self.last_cb_in_a = torch.zeros((B, CTX_DIM + N_ACTIONS), device=dev)
        self.last_cb_in_b = torch.zeros((B, CTX_DIM + N_ACTIONS), device=dev)
        self.cb_err_a = torch.full((B,), 0.35, device=dev)
        self.cb_err_b = torch.full((B,), 0.35, device=dev)

        # Per-room metrics
        self.room_hits = torch.zeros((B,), device=dev)
        self.room_attempts = torch.zeros((B,), device=dev)
        self.total_doors_opened = torch.zeros((B,), dtype=torch.int64, device=dev)
        self.total_switches = torch.zeros((B,), dtype=torch.int64, device=dev)
        self.total_barters = torch.zeros((B,), dtype=torch.int64, device=dev)

        # Fused SU(2) Holosphere cortical bank shared across all B rooms (N=16, F=6)
        self.n_spins = 16
        src_idx, _ = build_directed_simplex_edges(self.n_spins, 6, generator=gen_cpu, simplex_bias=0.85)
        self.src_idx = src_idx.to(device=dev)
        self.j_sparse = (torch.randn((self.n_spins, 6), generator=gen_cpu, dtype=torch.float32) * (0.20 / math.sqrt(6.0))).to(device=dev)
        self.active_mask = torch.ones((self.n_spins,), dtype=torch.float32, device=dev)
        self.omega_z = (0.35 * (0.5 + torch.rand((self.n_spins,), generator=gen_cpu, dtype=torch.float32))).to(device=dev)
        self.spin_state = random_unit_su2((B, self.n_spins), generator=gen_cpu, dtype=torch.float32).to(device=dev)
        self.spin_anchor = self.spin_state.clone()

        # Yoked reward ring on device
        self._yoked_ring = torch.tensor([0.65, -0.55, 0.45, -0.60, 0.50, -0.45, 0.30, -0.50], device=dev)

    def _build_ctx_and_d0_targets(self, pos: Tensor, drives: Tensor) -> tuple[Tensor, Tensor]:
        """Vectorized grounded context (B, 24) and D0 primary target idx in {0,1,2,3} (B,)."""
        B = self.batch_size
        d_food = torch.linalg.norm(pos - self.food_pos, dim=-1)
        d_drink = torch.linalg.norm(pos - self.drink_pos, dim=-1)
        d_danger = torch.linalg.norm(pos - self.danger_pos, dim=-1)
        near_danger = (d_danger < 2.2).float()
        is_tired = (drives[:, 2] >= 0.56).float()
        near_food = (d_food <= 2.5).float()
        near_drink = (d_drink <= 2.5).float()
        yes_flag = ((near_danger < 0.5) & (is_tired < 0.5) & ((near_food > 0.5) | (near_drink > 0.5))).float()
        no_flag = ((near_danger < 0.5) & (is_tired < 0.5) & (yes_flag < 0.5)).float()

        ctx = torch.zeros((B, CTX_DIM), device=self.device)
        ctx[:, 0] = 1.5 * near_danger
        ctx[:, 1] = 1.4 * is_tired
        ctx[:, 2] = 1.2 * yes_flag
        ctx[:, 3] = 1.1 * no_flag
        ctx = ctx / ctx.norm(dim=-1, keepdim=True).clamp_min(1e-6)

        # Primary grounded D0 label: 0=danger, 1=tired, 2=yes, 3=no
        tgt = torch.full((B,), 3, dtype=torch.long, device=self.device)
        tgt = torch.where(yes_flag > 0.5, torch.full_like(tgt, 2), tgt)
        tgt = torch.where(is_tired > 0.5, torch.full_like(tgt, 1), tgt)
        tgt = torch.where(near_danger > 0.5, torch.full_like(tgt, 0), tgt)
        return ctx, tgt

    def _yagishita_update(
        self,
        w_vocal: Tensor,
        e_rise: Tensor,
        e_slow: Tensor,
        rpe: Tensor,
        valid: Tensor,
    ) -> None:
        elig = torch.clamp(e_slow - e_rise, min=0.0)
        eff = (rpe * valid.float()).view(-1, 1, 1)
        w_vocal.add_(self.eta_vocal * eff * elig)
        w_vocal.clamp_(-3.5, 3.5)
        col_norms = w_vocal.norm(dim=1, keepdim=True).clamp_min(2.6)
        w_vocal.mul_(2.6 / col_norms)

    def _trace_step(self, e_rise: Tensor, e_slow: Tensor, drive: Tensor | None = None) -> None:
        e_rise.mul_(0.25)
        e_slow.mul_(0.72)
        if drive is not None:
            e_rise.add_(drive)
            e_slow.add_(drive)

    def step_batch(self, sync_metrics: bool = True) -> Dict[str, float]:
        """Advance all B rooms in parallel by 1 tick (zero Python loops over B)."""
        self.step_num += 1
        t = self.step_num
        B = self.batch_size
        dev = self.device
        slot = t % 2

        # 1. Metabolism + adenosine accumulation
        self.drives_a[:, 0] = (self.drives_a[:, 0] + 0.012).clamp(0.0, 1.0)
        self.drives_a[:, 1] = (self.drives_a[:, 1] + 0.016).clamp(0.0, 1.0)
        self.drives_a[:, 2] = (self.drives_a[:, 2] + 0.008).clamp(0.0, 1.0)
        self.drives_b[:, 0] = (self.drives_b[:, 0] + 0.016).clamp(0.0, 1.0)
        self.drives_b[:, 1] = (self.drives_b[:, 1] + 0.012).clamp(0.0, 1.0)
        self.drives_b[:, 2] = (self.drives_b[:, 2] + 0.008).clamp(0.0, 1.0)

        # 2. Perception & grounded targets
        ctx_a, tgt_a = self._build_ctx_and_d0_targets(self.pos_a, self.drives_a)
        ctx_b, tgt_b = self._build_ctx_and_d0_targets(self.pos_b, self.drives_b)

        # 3. Antiphase vocal turn: A speaks odd ticks, B speaks even ticks
        a_speaks = (t % 2 == 1)
        if a_speaks:
            hit_prev = self.pending_hit_a[:, slot]
            val_prev = self.pending_valid_a[:, slot]
            if self.control_mode == "contingent":
                rpe = torch.where(hit_prev > 0.5, torch.full_like(hit_prev, 1.0), torch.full_like(hit_prev, -0.62))
            else:
                rpe = self._yoked_ring[(t + torch.arange(B, device=dev)) % 8]
            self._yagishita_update(self.w_vocal_a, self.e_rise_a, self.e_slow_a, rpe, val_prev)
            self.room_hits.add_(hit_prev * val_prev.float())
            self.room_attempts.add_(val_prev.float())

            # Closed-loop SU(2) spin readout modulates vocal logits causally
            spin_bias = self.spin_state[:, :4, 0] * 0.12
            logits = torch.bmm(ctx_a.unsqueeze(1), self.w_vocal_a[:, :, :4]).squeeze(1) / 0.45 + spin_bias
            probs = torch.softmax(logits, dim=-1)
            word_idx = torch.multinomial(probs, num_samples=1, generator=self.rng).squeeze(-1)
            hit_now = (word_idx == tgt_a).float()
            self.pending_hit_a[:, slot] = hit_now
            self.pending_valid_a[:, slot] = True
            mask_a = torch.zeros((B, self.n_vocab), device=dev)
            mask_a.scatter_(1, word_idx.unsqueeze(1), 1.0)
            self._trace_step(self.e_rise_a, self.e_slow_a, torch.bmm(ctx_a.unsqueeze(2), mask_a.unsqueeze(1)))
            self._trace_step(self.e_rise_b, self.e_slow_b, None)
        else:
            hit_prev = self.pending_hit_b[:, slot]
            val_prev = self.pending_valid_b[:, slot]
            if self.control_mode == "contingent":
                rpe = torch.where(hit_prev > 0.5, torch.full_like(hit_prev, 1.0), torch.full_like(hit_prev, -0.62))
            else:
                rpe = self._yoked_ring[(t + torch.arange(B, device=dev)) % 8]
            self._yagishita_update(self.w_vocal_b, self.e_rise_b, self.e_slow_b, rpe, val_prev)
            self.room_hits.add_(hit_prev * val_prev.float())
            self.room_attempts.add_(val_prev.float())

            # Closed-loop SU(2) spin readout modulates vocal logits causally
            spin_bias = self.spin_state[:, 4:8, 0] * 0.12
            logits = torch.bmm(ctx_b.unsqueeze(1), self.w_vocal_b[:, :, :4]).squeeze(1) / 0.45 + spin_bias
            probs = torch.softmax(logits, dim=-1)
            word_idx = torch.multinomial(probs, num_samples=1, generator=self.rng).squeeze(-1)
            hit_now = (word_idx == tgt_b).float()
            self.pending_hit_b[:, slot] = hit_now
            self.pending_valid_b[:, slot] = True
            mask_b = torch.zeros((B, self.n_vocab), device=dev)
            mask_b.scatter_(1, word_idx.unsqueeze(1), 1.0)
            self._trace_step(self.e_rise_b, self.e_slow_b, torch.bmm(ctx_b.unsqueeze(2), mask_b.unsqueeze(1)))
            self._trace_step(self.e_rise_a, self.e_slow_a, None)

        # 4. Vectorized movement + wall/doorway collision + key unlock + barter
        for pos, drives, ctx, w_cb, last_cb_in, cb_err in (
            (self.pos_a, self.drives_a, ctx_a, self.w_cb_a, self.last_cb_in_a, self.cb_err_a),
            (self.pos_b, self.drives_b, ctx_b, self.w_cb_b, self.last_cb_in_b, self.cb_err_b),
        ):
            # Goal: switch when 4-room gates locked (if same quadrant), else required key, else local food/drink
            req_key = torch.where(self.door_is_blue.unsqueeze(1), self.blue_key_pos, self.red_key_pos)
            key_across_h = ((pos[:, 1] < self.wall_y) & (req_key[:, 1] > self.wall_y)) | ((pos[:, 1] > self.wall_y) & (req_key[:, 1] < self.wall_y))
            if self.wall_x is not None:
                key_across_v = ((pos[:, 0] < self.wall_x) & (req_key[:, 0] > self.wall_x)) | ((pos[:, 0] > self.wall_x) & (req_key[:, 0] < self.wall_x))
                key_blocked = key_across_h | (self.gates_locked & key_across_v)
                sw_across_h = ((pos[:, 1] < self.wall_y) & (self.switch_pos[:, 1] > self.wall_y)) | ((pos[:, 1] > self.wall_y) & (self.switch_pos[:, 1] < self.wall_y))
                sw_across_v = ((pos[:, 0] < self.wall_x) & (self.switch_pos[:, 0] > self.wall_x)) | ((pos[:, 0] > self.wall_x) & (self.switch_pos[:, 0] < self.wall_x))
                go_switch = self.gates_locked & (~sw_across_h) & (~sw_across_v)
            else:
                key_blocked = key_across_h
                go_switch = torch.zeros((B,), dtype=torch.bool, device=dev)
            local_res = torch.where((pos[:, 1] < self.wall_y).unsqueeze(1), self.food_pos, self.drink_pos)
            goal = torch.where((self.door_locked & (~key_blocked)).unsqueeze(1), req_key, local_res)
            goal = torch.where(go_switch.unsqueeze(1), self.switch_pos, goal)

            delta = goal - pos
            dist = torch.linalg.norm(delta, dim=-1, keepdim=True).clamp_min(1e-6)
            jit_scale = (0.28 - 0.30 * self.alpha_logic_bias).clamp(0.14, 0.38).unsqueeze(1)
            jitter = torch.randn((B, 2), generator=self.rng, device=dev) * jit_scale
            step_vec = (delta / dist) * 0.72 + jitter
            nx = (pos[:, 0] + step_vec[:, 0]).clamp(0.35, self.width - 0.35)
            ny = (pos[:, 1] + step_vec[:, 1]).clamp(0.35, self.height - 0.35)
            crossing_h = ((pos[:, 1] < self.wall_y) & (ny >= self.wall_y)) | ((pos[:, 1] >= self.wall_y) & (ny < self.wall_y))
            if self.wall_x is not None:
                in_h_door = ((nx - 4.5).abs() <= 0.75) | ((nx - 12.5).abs() <= 0.75)
            else:
                in_h_door = (nx - self.door_cx).abs() <= 0.75
            blocked_h = crossing_h & (self.door_locked | (~in_h_door))
            ny = torch.where(blocked_h, torch.where(pos[:, 1] < self.wall_y, torch.full_like(ny, self.wall_y - 0.18), torch.full_like(ny, self.wall_y + 0.18)), ny)
            if self.wall_x is not None:
                crossing_v = ((pos[:, 0] < self.wall_x) & (nx >= self.wall_x)) | ((pos[:, 0] >= self.wall_x) & (nx < self.wall_x))
                in_v_gate = ((ny - 3.5).abs() <= 0.75) | ((ny - 9.5).abs() <= 0.75)
                blocked_v = crossing_v & (self.gates_locked | (~in_v_gate))
                nx = torch.where(blocked_v, torch.where(pos[:, 0] < self.wall_x, torch.full_like(nx, self.wall_x - 0.18), torch.full_like(nx, self.wall_x + 0.18)), nx)
            pos[:, 0] = nx
            pos[:, 1] = ny

            if self.wall_x is not None:
                at_sw = (torch.linalg.norm(pos - self.switch_pos, dim=-1) < 1.35) & self.gates_locked
                self.gates_locked = self.gates_locked & (~at_sw)
                self.total_switches.add_(at_sw.long())

            # Eat / drink
            at_food = (torch.linalg.norm(pos - self.food_pos, dim=-1) < 1.15) & (drives[:, 0] > 0.25)
            drives[:, 0] = torch.where(at_food, (drives[:, 0] - 0.55).clamp_min(0.08), drives[:, 0])
            at_drink = (torch.linalg.norm(pos - self.drink_pos, dim=-1) < 1.15) & (drives[:, 1] > 0.25)
            drives[:, 1] = torch.where(at_drink, (drives[:, 1] - 0.55).clamp_min(0.08), drives[:, 1])

            # Sleep clearance
            asleep = drives[:, 2] >= 0.65
            drives[:, 2] = torch.where(asleep, torch.full_like(drives[:, 2], 0.14), drives[:, 2])

            # Unlock door when reaching required key
            at_req_key = (torch.linalg.norm(pos - req_key, dim=-1) < 1.35) & self.door_locked
            self.door_locked = self.door_locked & (~at_req_key)
            self.total_doors_opened.add_(at_req_key.long())

            # Online cerebellar normalized LMS update
            obs = torch.zeros((B, OBS_DIM), device=dev)
            obs[:, 0] = nx / self.width
            obs[:, 1] = ny / self.height
            obs[:, 2:5] = drives
            pred = torch.bmm(w_cb, last_cb_in.unsqueeze(2)).squeeze(2)
            e_cf = obs - pred
            denom = 0.5 + (last_cb_in * last_cb_in).sum(dim=-1, keepdim=True)
            w_cb.add_(torch.bmm((self.eta_cb / denom).unsqueeze(2) * e_cf.unsqueeze(2), last_cb_in.unsqueeze(1)))
            w_cb.clamp_(-1.0, 1.0)
            cb_err.copy_(0.65 * cb_err + 0.35 * (e_cf.norm(dim=-1) / math.sqrt(float(OBS_DIM))))
            last_cb_in[:, :CTX_DIM] = ctx
            last_cb_in[:, CTX_DIM:] = 0.0
            last_cb_in[:, CTX_DIM] = 1.0

        # Cooperative barter when unlocked and close
        p_dist = torch.linalg.norm(self.pos_a - self.pos_b, dim=-1)
        barter_ok = (~self.door_locked) & (p_dist < 3.4) & ((self.drives_a[:, 1] > 0.30) | (self.drives_b[:, 0] > 0.30))
        self.drives_a[:, 1] = torch.where(barter_ok, (self.drives_a[:, 1] - 0.35).clamp_min(0.08), self.drives_a[:, 1])
        self.drives_b[:, 0] = torch.where(barter_ok, (self.drives_b[:, 0] - 0.35).clamp_min(0.08), self.drives_b[:, 0])
        self.total_barters.add_(barter_ok.long())

        # Re-lock door after 16 open ticks
        self.ticks_open = torch.where(~self.door_locked, self.ticks_open + 1, torch.zeros_like(self.ticks_open))
        relock = self.ticks_open >= 16
        self.door_locked = self.door_locked | relock
        if self.wall_x is not None:
            self.gates_locked = self.gates_locked | relock
        self.door_is_blue = torch.where(relock, ~self.door_is_blue, self.door_is_blue)
        self.ticks_open = torch.where(relock, torch.zeros_like(self.ticks_open), self.ticks_open)

        # 5. Closed-loop room context -> SU(2) anchor -> fused SM_86 Cayley Holosphere update
        anc_w = ctx_a[:, :4].unsqueeze(1)
        anc_c = torch.cat([torch.full((B, 1, 1), 0.35, device=dev), anc_w[:, :, :3]], dim=-1)
        anc_c = anc_c / anc_c.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        self.spin_anchor[:, :4, :] = anc_c
        anc_wb = ctx_b[:, :4].unsqueeze(1)
        anc_cb = torch.cat([torch.full((B, 1, 1), 0.35, device=dev), anc_wb[:, :, :3]], dim=-1)
        anc_cb = anc_cb / anc_cb.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        self.spin_anchor[:, 4:8, :] = anc_cb
        self.spin_state = su2_cayley_fused_loops(
            self.spin_state,
            self.spin_anchor,
            self.src_idx,
            self.j_sparse,
            self.active_mask,
            self.omega_z,
            steps=4,
            dt=0.1,
            gamma=0.25,
            lambda_anc=0.65,
            include_fiber=True,
            force_ref=not self.use_fused_su2,
        )

        if not sync_metrics:
            return {}
        acc = (self.room_hits / self.room_attempts.clamp_min(1.0)).mean()
        return {"mean_acc": float(acc.item())}

    def run_rollout(self, steps: int = 120) -> Dict[str, object]:
        """Execute steps batched ticks and return throughput, accuracy, and VRAM stats."""
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        for _ in range(steps):
            self.step_batch(sync_metrics=False)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed = max(1e-6, time.perf_counter() - t0)
        room_accs = self.room_hits / self.room_attempts.clamp_min(1.0)
        best_idx = int(torch.argmax(room_accs).item())
        peak_mib = (
            torch.cuda.max_memory_allocated(self.device) / (1024.0 * 1024.0)
            if self.device.type == "cuda"
            else 0.0
        )
        return {
            "device": str(self.device),
            "layout": self.layout,
            "control_mode": self.control_mode,
            "batch_size": self.batch_size,
            "steps": steps,
            "elapsed_ms": round(elapsed * 1000.0, 2),
            "room_steps_per_sec": round((self.batch_size * steps) / elapsed, 1),
            "mean_grounded_acc": round(float(room_accs.mean().item()), 4),
            "best_room_acc": round(float(room_accs[best_idx].item()), 4),
            "best_room_idx": best_idx,
            "total_doors_opened": int(self.total_doors_opened.sum().item()),
            "total_switches": int(self.total_switches.sum().item()),
            "total_barters": int(self.total_barters.sum().item()),
            "peak_vram_mib": round(peak_mib, 2),
        }

    def evolve_generations(
        self,
        n_generations: int = 3,
        steps_per_gen: int = 40,
        elite_frac: float = 0.15,
        mutation_std: float = 0.04,
    ) -> Dict[str, object]:
        """Multi-generation elitist GPU evolution across B parallel rooms."""
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        B = self.batch_size
        k_elite = max(1, int(round(B * elite_frac)))
        gen_stats = []
        for g in range(n_generations):
            self.room_hits.zero_()
            self.room_attempts.zero_()
            self.total_doors_opened.zero_()
            self.total_switches.zero_()
            self.total_barters.zero_()
            for _ in range(steps_per_gen):
                self.step_batch(sync_metrics=False)
            room_acc = self.room_hits / self.room_attempts.clamp_min(1.0)
            mean_cb = 0.5 * (self.cb_err_a + self.cb_err_b)
            fitness = (
                room_acc
                + 0.15 * self.total_doors_opened.float()
                + 0.12 * self.total_switches.float()
                + 0.05 * self.total_barters.float()
                - 0.10 * mean_cb
            )
            gen_stats.append(
                {
                    "gen": g + 1,
                    "mean_fitness": round(float(fitness.mean().item()), 4),
                    "best_fitness": round(float(fitness.max().item()), 4),
                    "mean_acc": round(float(room_acc.mean().item()), 4),
                    "doors": int(self.total_doors_opened.sum().item()),
                    "switches": int(self.total_switches.sum().item()),
                    "barters": int(self.total_barters.sum().item()),
                }
            )
            if g + 1 < n_generations:
                _, order = torch.topk(fitness, k=k_elite)
                non_elite_mask = torch.ones((B,), dtype=torch.bool, device=self.device)
                non_elite_mask[order] = False
                dst = non_elite_mask.nonzero(as_tuple=False).flatten()
                if dst.numel() > 0:
                    src = order[torch.randint(0, k_elite, (dst.numel(),), generator=self.rng, device=self.device)]
                    with torch.no_grad():
                        self.w_vocal_a[dst] = (self.w_vocal_a[src] + torch.randn_like(self.w_vocal_a[dst]) * mutation_std).clamp(-3.5, 3.5)
                        self.w_vocal_b[dst] = (self.w_vocal_b[src] + torch.randn_like(self.w_vocal_b[dst]) * mutation_std).clamp(-3.5, 3.5)
                        self.w_cb_a[dst] = (self.w_cb_a[src] + torch.randn_like(self.w_cb_a[dst]) * (0.5 * mutation_std)).clamp(-1.0, 1.0)
                        self.w_cb_b[dst] = (self.w_cb_b[src] + torch.randn_like(self.w_cb_b[dst]) * (0.5 * mutation_std)).clamp(-1.0, 1.0)
                        self.alpha_logic_bias[dst] = (self.alpha_logic_bias[src] + torch.randn((dst.numel(),), generator=self.rng, device=self.device) * 0.05).clamp(-0.25, 0.25)
                        for wv in (self.w_vocal_a, self.w_vocal_b):
                            cn = wv.norm(dim=1, keepdim=True).clamp_min(2.6)
                            wv.mul_(2.6 / cn)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed = max(1e-6, time.perf_counter() - t0)
        peak_mib = (
            torch.cuda.max_memory_allocated(self.device) / (1024.0 * 1024.0)
            if self.device.type == "cuda"
            else 0.0
        )
        return {
            "device": str(self.device),
            "layout": self.layout,
            "control_mode": self.control_mode,
            "batch_size": self.batch_size,
            "generations": n_generations,
            "steps_per_gen": steps_per_gen,
            "elapsed_ms": round(elapsed * 1000.0, 2),
            "room_steps_per_sec": round((self.batch_size * n_generations * steps_per_gen) / elapsed, 1),
            "peak_vram_mib": round(peak_mib, 2),
            "history": gen_stats,
        }

    def export_best_brain_weights(self) -> Dict[str, Tensor]:
        room_accs = self.room_hits / self.room_attempts.clamp_min(1.0)
        idx = int(torch.argmax(room_accs).item())
        return {
            "w_vocal_a": self.w_vocal_a[idx].detach().cpu().clone(),
            "w_vocal_b": self.w_vocal_b[idx].detach().cpu().clone(),
            "w_cb_a": self.w_cb_a[idx].detach().cpu().clone(),
            "w_cb_b": self.w_cb_b[idx].detach().cpu().clone(),
            "alpha_logic_bias": self.alpha_logic_bias[idx].detach().cpu().clone(),
            "best_acc": room_accs[idx].detach().cpu().clone(),
        }

    def import_weights_into_world(self, world: DualMarmosetWorld) -> Dict[str, float]:
        """Transfer the best GPU-trained pair into a live world while preserving custom taught words."""
        pack = self.export_best_brain_weights()
        n_base = min(self.n_vocab, world.agent_a.w_vocal.shape[1])
        world.agent_a.w_vocal[:, :n_base].copy_(pack["w_vocal_a"][:, :n_base])
        world.agent_b.w_vocal[:, :n_base].copy_(pack["w_vocal_b"][:, :n_base])
        world.agent_a.w_cb.copy_(pack["w_cb_a"])
        world.agent_b.w_cb.copy_(pack["w_cb_b"])
        bias_val = float(pack["alpha_logic_bias"].item())
        world.brain_a.hemispheres.alpha_bias = bias_val
        world.brain_b.hemispheres.alpha_bias = -bias_val  # complementary logic/creative pair
        return {"imported_best_acc": float(pack["best_acc"].item()), "preserved_custom_cols": max(0, world.agent_a.w_vocal.shape[1] - n_base)}


__all__ = ["ControlMode", "BatchedGPUMarmosetWorld"]
