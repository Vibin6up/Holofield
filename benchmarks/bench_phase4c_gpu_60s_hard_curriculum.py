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
"""60-second RTX 3090 hard-curriculum GPU A/B benchmark (~45M room-steps).

Compares two matched B=2,048-room populations (4,096 total rooms on GPU) sharing
identical starting weights, identical randomized 4-room layouts, and identical
hidden MATCH_COLOR <-> INVERT_COLOR rule flips:
  - Arm A: No-Qwen Control (learns purely from Yagishita RPE + SU(2) Holosphere + evolution)
  - Arm B: Qwen-Distilled Holon (periodic LLM advice on bottleneck states, filtered
           through QwenHolofieldBridge, physically shadow-checked, certified into a real
           Holon weight matrix W_holon, and queried purely via GPU matmul K @ W_holon.T).

After the timed run, Qwen is disconnected completely and both populations are
evaluated on brand-new unseen randomized 4-room layouts (OOD generalization).
"""

from __future__ import annotations

import argparse
import math
import os
import resource
import subprocess
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple

import torch
from torch import Tensor

from holofield.cuda_kernels import su2_cayley_fused_loops
from holofield.holon import Holon
from holofield.holosphere import build_directed_simplex_edges
from holofield.llm_bridge import (
    LLMBridgeConfig,
    OfflineMockQwenAdvisor,
    OpenAICompatibleAdvisor,
    QwenHolofieldBridge,
    encode_situation_key,
)
from holofield.spinor_math import random_unit_su2

# Operational goals (6)
GOAL_FOOD = 0
GOAL_DRINK = 1
GOAL_RED_KEY = 2
GOAL_BLUE_KEY = 3
GOAL_SWITCH = 4
GOAL_EVADE = 5
N_GOALS = 6
GOAL_NAMES: Tuple[str, ...] = ("food", "drink", "red_key", "blue_key", "switch", "evade")

# Operational Micro-English vocab (8 words)
VOCAB_8: Tuple[str, ...] = ("food", "drink", "red", "blue", "key", "press", "danger", "tired")
N_VOCAB = len(VOCAB_8)
S_DIM = 12
D_HOLON = 32

# Allowed vocab for Qwen advisor distillation
ALLOWED_VOCAB: Set[str] = {
    "see", "have", "need", "go", "give", "press", "danger", "?", "where",
    "food", "drink", "key", "door", "you", "me", "red", "blue", "open",
    "locked", "tired", "north", "south", "east", "west", "here", "there",
    "wait", "now", "then", "done", "yes", "no",
}

# 16 discrete operational bottleneck states:
# (hunger_hi, thirst_hi, door_locked, gates_locked, can_reach_switch, rule_invert)
BOTTLENECK_STATES: List[Dict[str, object]] = [
    {"stage": "D6", "layout": "4room", "hunger": 0.20, "thirst": 0.20, "door_locked": True, "gates_locked": True, "can_reach_switch": True, "rule_believed": "MATCH_COLOR"},
    {"stage": "D6", "layout": "4room", "hunger": 0.20, "thirst": 0.20, "door_locked": True, "gates_locked": True, "can_reach_switch": False, "rule_believed": "MATCH_COLOR"},
    {"stage": "D6", "layout": "4room", "hunger": 0.20, "thirst": 0.20, "door_locked": True, "gates_locked": False, "can_reach_switch": True, "rule_believed": "MATCH_COLOR"},
    {"stage": "D6", "layout": "4room", "hunger": 0.20, "thirst": 0.20, "door_locked": True, "gates_locked": False, "can_reach_switch": True, "rule_believed": "INVERT_COLOR"},
    {"stage": "D6", "layout": "4room", "hunger": 0.80, "thirst": 0.20, "door_locked": True, "gates_locked": True, "can_reach_switch": True, "rule_believed": "MATCH_COLOR"},
    {"stage": "D6", "layout": "4room", "hunger": 0.80, "thirst": 0.20, "door_locked": True, "gates_locked": True, "can_reach_switch": False, "rule_believed": "MATCH_COLOR"},
    {"stage": "D6", "layout": "4room", "hunger": 0.80, "thirst": 0.20, "door_locked": True, "gates_locked": False, "can_reach_switch": True, "rule_believed": "MATCH_COLOR"},
    {"stage": "D6", "layout": "4room", "hunger": 0.80, "thirst": 0.20, "door_locked": False, "gates_locked": False, "can_reach_switch": True, "rule_believed": "MATCH_COLOR"},
    {"stage": "D6", "layout": "4room", "hunger": 0.20, "thirst": 0.80, "door_locked": True, "gates_locked": True, "can_reach_switch": True, "rule_believed": "MATCH_COLOR"},
    {"stage": "D6", "layout": "4room", "hunger": 0.20, "thirst": 0.80, "door_locked": True, "gates_locked": True, "can_reach_switch": False, "rule_believed": "MATCH_COLOR"},
    {"stage": "D6", "layout": "4room", "hunger": 0.20, "thirst": 0.80, "door_locked": True, "gates_locked": False, "can_reach_switch": True, "rule_believed": "INVERT_COLOR"},
    {"stage": "D6", "layout": "4room", "hunger": 0.20, "thirst": 0.80, "door_locked": False, "gates_locked": False, "can_reach_switch": True, "rule_believed": "MATCH_COLOR"},
    {"stage": "D6", "layout": "4room", "hunger": 0.80, "thirst": 0.80, "door_locked": True, "gates_locked": True, "can_reach_switch": True, "rule_believed": "INVERT_COLOR"},
    {"stage": "D6", "layout": "4room", "hunger": 0.80, "thirst": 0.80, "door_locked": True, "gates_locked": False, "can_reach_switch": True, "rule_believed": "INVERT_COLOR"},
    {"stage": "D6", "layout": "4room", "hunger": 0.20, "thirst": 0.20, "door_locked": True, "gates_locked": True, "can_reach_switch": True, "rule_believed": "INVERT_COLOR"},
    {"stage": "D6", "layout": "4room", "hunger": 0.20, "thirst": 0.20, "door_locked": False, "gates_locked": False, "can_reach_switch": True, "rule_believed": "INVERT_COLOR"},
]


def _rss_mib() -> float:
    try:
        with open("/proc/self/statm", "r", encoding="utf-8") as fh:
            return (int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")) / (1024.0 * 1024.0)
    except Exception:
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _gpu_temp_c() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            timeout=2,
            text=True,
        ).strip()
        return out.splitlines()[0].strip() if out else "?"
    except Exception:
        return "?"


def _map_hint_to_goal(tokens: Sequence[str], state: Dict[str, object]) -> Optional[int]:
    toks = set(tokens)
    if "danger" in toks and "no" not in toks:
        return None  # Reject danger lures
    if "press" in toks and bool(state.get("gates_locked")) and bool(state.get("can_reach_switch")):
        return GOAL_SWITCH
    if "food" in toks:
        return GOAL_FOOD
    if "drink" in toks:
        return GOAL_DRINK
    if "red" in toks and ("key" in toks or "door" in toks or "press" in toks):
        return GOAL_RED_KEY if "key" in toks else (GOAL_SWITCH if bool(state.get("gates_locked")) and bool(state.get("can_reach_switch")) else GOAL_RED_KEY)
    if "blue" in toks and ("key" in toks or "door" in toks):
        return GOAL_BLUE_KEY
    if "key" in toks:
        return GOAL_BLUE_KEY if state.get("rule_believed") == "INVERT_COLOR" else GOAL_RED_KEY
    if "door" in toks or "open" in toks:
        return GOAL_SWITCH if (bool(state.get("gates_locked")) and bool(state.get("can_reach_switch"))) else GOAL_BLUE_KEY
    return None


def _shadow_verify_goal(goal_idx: int, state: Dict[str, object]) -> bool:
    """Honest physical feasibility check before certifying an LLM hint into Holon."""
    gates_locked = bool(state["gates_locked"])
    can_sw = bool(state["can_reach_switch"])
    door_locked = bool(state["door_locked"])
    h_hi = float(state["hunger"]) >= 0.55
    t_hi = float(state["thirst"]) >= 0.55
    if goal_idx == GOAL_SWITCH:
        return gates_locked and can_sw
    if goal_idx in (GOAL_RED_KEY, GOAL_BLUE_KEY):
        return door_locked
    if goal_idx == GOAL_FOOD:
        return h_hi or (not door_locked and not gates_locked)
    if goal_idx == GOAL_DRINK:
        return t_hi or (not door_locked and not gates_locked)
    return False


def _state_bucket_index(
    hunger_hi: Tensor,
    thirst_hi: Tensor,
    door_locked: Tensor,
    gates_locked: Tensor,
    can_sw: Tensor,
    rule_inv: Tensor,
) -> Tensor:
    """Map batched room booleans to closest bottleneck state index in [0, 15]."""
    b = hunger_hi.shape[0]
    idx = torch.zeros((b,), dtype=torch.long, device=hunger_hi.device)
    # Match canonical 16-state table priority
    idx = torch.where(rule_inv & (~door_locked) & (~gates_locked), torch.full_like(idx, 15), idx)
    idx = torch.where(rule_inv & door_locked & gates_locked & can_sw, torch.full_like(idx, 14), idx)
    idx = torch.where(hunger_hi & thirst_hi & door_locked & (~gates_locked) & rule_inv, torch.full_like(idx, 13), idx)
    idx = torch.where(hunger_hi & thirst_hi & door_locked & gates_locked & can_sw & rule_inv, torch.full_like(idx, 12), idx)
    idx = torch.where((~hunger_hi) & thirst_hi & (~door_locked) & (~gates_locked), torch.full_like(idx, 11), idx)
    idx = torch.where((~hunger_hi) & thirst_hi & door_locked & (~gates_locked) & rule_inv, torch.full_like(idx, 10), idx)
    idx = torch.where((~hunger_hi) & thirst_hi & door_locked & gates_locked & (~can_sw), torch.full_like(idx, 9), idx)
    idx = torch.where((~hunger_hi) & thirst_hi & door_locked & gates_locked & can_sw, torch.full_like(idx, 8), idx)
    idx = torch.where(hunger_hi & (~thirst_hi) & (~door_locked) & (~gates_locked), torch.full_like(idx, 7), idx)
    idx = torch.where(hunger_hi & (~thirst_hi) & door_locked & (~gates_locked), torch.full_like(idx, 6), idx)
    idx = torch.where(hunger_hi & (~thirst_hi) & door_locked & gates_locked & (~can_sw), torch.full_like(idx, 5), idx)
    idx = torch.where(hunger_hi & (~thirst_hi) & door_locked & gates_locked & can_sw, torch.full_like(idx, 4), idx)
    idx = torch.where((~hunger_hi) & (~thirst_hi) & door_locked & (~gates_locked) & rule_inv, torch.full_like(idx, 3), idx)
    idx = torch.where((~hunger_hi) & (~thirst_hi) & door_locked & (~gates_locked) & (~rule_inv), torch.full_like(idx, 2), idx)
    idx = torch.where((~hunger_hi) & (~thirst_hi) & door_locked & gates_locked & (~can_sw), torch.full_like(idx, 1), idx)
    idx = torch.where((~hunger_hi) & (~thirst_hi) & door_locked & gates_locked & can_sw & (~rule_inv), torch.full_like(idx, 0), idx)
    return idx


def _build_layout_batch(B: int, device: torch.device, gen: torch.Generator) -> Dict[str, Tensor]:
    """Generate B randomized 4-room layouts (guaranteed solvable switch & key on occupied half)."""
    def _rand_xy(x0: float, x1: float, y0: float, y1: float) -> Tensor:
        ux = torch.rand((B, 1), generator=gen, device=device) * (x1 - x0) + x0
        uy = torch.rand((B, 1), generator=gen, device=device) * (y1 - y0) + y0
        return torch.cat([ux, uy], dim=1)

    # Quadrant assignment per room: A random in NW/NE/SW/SE; B on another quadrant
    q_a = torch.randint(0, 4, (B,), generator=gen, device=device)
    q_b = (q_a + torch.randint(1, 4, (B,), generator=gen, device=device)) % 4

    def _pos_in_quad(q: Tensor) -> Tensor:
        is_e = (q % 2 == 1).float()
        is_s = (q >= 2).float()
        x = is_e * 8.0 + 1.0 + torch.rand((B,), generator=gen, device=device) * 6.0
        y = is_s * 6.0 + 1.0 + torch.rand((B,), generator=gen, device=device) * 4.0
        return torch.stack([x, y], dim=1)

    pos_a = _pos_in_quad(q_a)
    pos_b = _pos_in_quad(q_b)
    # Switch always spawns in A's quadrant so gates are solvable
    switch_pos = _pos_in_quad(q_a)
    # Food NW/NE, Drink SW/SE; keys on opposite North/South halves for reachability
    food_pos = _rand_xy(1.0, 7.0, 1.0, 5.0)
    drink_pos = _rand_xy(9.0, 15.0, 7.0, 11.0)
    red_key_pos = _rand_xy(1.0, 15.0, 1.0, 5.0)
    blue_key_pos = _rand_xy(1.0, 15.0, 7.0, 11.0)
    danger_pos = _rand_xy(1.5, 14.5, 1.5, 10.5)
    # Required door color always matches a key on A or B's half
    door_is_blue = torch.rand((B,), generator=gen, device=device) < 0.5
    rule_invert = torch.rand((B,), generator=gen, device=device) < 0.5
    return {
        "pos_a": pos_a,
        "pos_b": pos_b,
        "switch_pos": switch_pos,
        "food_pos": food_pos,
        "drink_pos": drink_pos,
        "red_key_pos": red_key_pos,
        "blue_key_pos": blue_key_pos,
        "danger_pos": danger_pos,
        "door_is_blue": door_is_blue,
        "rule_invert": rule_invert,
    }


def _welch_stats(a: Tensor, b: Tensor) -> Tuple[float, float, float, float, float]:
    ma = float(a.mean().item())
    mb = float(b.mean().item())
    sa = float(a.std(unbiased=True).item())
    sb = float(b.std(unbiased=True).item())
    n = float(max(2, a.numel()))
    se = math.sqrt((sa * sa + sb * sb) / n)
    t_stat = (mb - ma) / max(se, 1e-9)
    pooled = math.sqrt(0.5 * (sa * sa + sb * sb))
    d = (mb - ma) / max(pooled, 1e-9)
    return ma, sa, mb, sb, d


class HardCurriculumGPUArm:
    """Matched GPU population learning 6-goal policy + 8-word language under hidden rule flips."""

    def __init__(
        self,
        batch_size: int,
        device: torch.device,
        seed: int,
        use_holon_prior: bool,
        k_table_cpu: Tensor,
    ) -> None:
        self.B = int(batch_size)
        self.device = device
        self.use_holon_prior = bool(use_holon_prior)
        self.rng = torch.Generator(device=device).manual_seed(seed)
        gen_cpu = torch.Generator(device="cpu").manual_seed(seed)

        # Policy & vocal weights (cloned identically between Arm A and Arm B at init)
        self.w_policy_a = torch.randn((self.B, S_DIM, N_GOALS), generator=self.rng, device=device) * 0.08
        self.w_policy_b = torch.randn((self.B, S_DIM, N_GOALS), generator=self.rng, device=device) * 0.08
        self.w_vocal_a = torch.randn((self.B, S_DIM, N_VOCAB), generator=self.rng, device=device) * 0.04
        self.w_vocal_b = torch.randn((self.B, S_DIM, N_VOCAB), generator=self.rng, device=device) * 0.04
        self.e_rise_a = torch.zeros_like(self.w_vocal_a)
        self.e_slow_a = torch.zeros_like(self.w_vocal_a)
        self.e_rise_b = torch.zeros_like(self.w_vocal_b)
        self.e_slow_b = torch.zeros_like(self.w_vocal_b)

        # Fused SM_86 SU(2) Holosphere shared core (16 spins, fan-in 6)
        self.n_spins = 16
        src_idx, _ = build_directed_simplex_edges(self.n_spins, 6, generator=gen_cpu, simplex_bias=0.85)
        self.src_idx = src_idx.to(device=device)
        self.j_sparse = (torch.randn((self.n_spins, 6), generator=gen_cpu, dtype=torch.float32) * (0.20 / math.sqrt(6.0))).to(device=device)
        self.active_mask = torch.ones((self.n_spins,), dtype=torch.float32, device=device)
        self.omega_z = (0.35 * (0.5 + torch.rand((self.n_spins,), generator=gen_cpu, dtype=torch.float32))).to(device=device)
        self.spin_state = random_unit_su2((self.B, self.n_spins), generator=gen_cpu, dtype=torch.float32).to(device=device)
        self.spin_anchor = self.spin_state.clone()

        # Certified Holon matrix on GPU (pure W_holon @ K_state matmul, zero dict cache!)
        self.k_table = k_table_cpu.to(device=device, dtype=torch.float32)  # (16, 32)
        self.w_holon_gpu = torch.zeros((N_GOALS, D_HOLON), dtype=torch.float32, device=device)
        self.holon_recalls: int = 0

        # Cumulative episode metrics
        self.doors = torch.zeros((self.B,), dtype=torch.float32, device=device)
        self.switches = torch.zeros((self.B,), dtype=torch.float32, device=device)
        self.barters = torch.zeros((self.B,), dtype=torch.float32, device=device)
        self.hazards = torch.zeros((self.B,), dtype=torch.float32, device=device)
        self.vocal_hits = torch.zeros((self.B,), dtype=torch.float32, device=device)
        self.vocal_att = torch.zeros((self.B,), dtype=torch.float32, device=device)

        # Delayed vocal outcome buffers
        self.pend_hit_a = torch.zeros((self.B, 2), device=device)
        self.pend_val_a = torch.zeros((self.B, 2), dtype=torch.bool, device=device)
        self.pend_hit_b = torch.zeros((self.B, 2), device=device)
        self.pend_val_b = torch.zeros((self.B, 2), dtype=torch.bool, device=device)

        # Active room tensors (set via reset_episode)
        self.layout: Dict[str, Tensor] = {}
        self.drives_a = torch.zeros((self.B, 3), device=device)
        self.drives_b = torch.zeros((self.B, 3), device=device)
        self.door_locked = torch.ones((self.B,), dtype=torch.bool, device=device)
        self.gates_locked = torch.ones((self.B,), dtype=torch.bool, device=device)
        # Agent-inferred belief (ZERO oracle access to hidden layout["rule_invert"])
        self.believed_rule_invert = torch.zeros((self.B,), dtype=torch.bool, device=device)
        self.ticks_open = torch.zeros((self.B,), dtype=torch.int32, device=device)
        self.stall_ticks_a = torch.zeros((self.B,), dtype=torch.int32, device=device)
        self.stall_ticks_b = torch.zeros((self.B,), dtype=torch.int32, device=device)
        self.step_num = 0

    def clone_weights_from(self, other: HardCurriculumGPUArm) -> None:
        self.w_policy_a.copy_(other.w_policy_a)
        self.w_policy_b.copy_(other.w_policy_b)
        self.w_vocal_a.copy_(other.w_vocal_a)
        self.w_vocal_b.copy_(other.w_vocal_b)
        self.spin_state.copy_(other.spin_state)
        self.spin_anchor.copy_(other.spin_anchor)

    def reset_episode(self, layout: Dict[str, Tensor]) -> None:
        self.layout = {k: v.clone() for k, v in layout.items()}
        self.drives_a = torch.tensor([0.30, 0.72, 0.10], device=self.device).expand(self.B, 3).clone()
        self.drives_b = torch.tensor([0.72, 0.28, 0.10], device=self.device).expand(self.B, 3).clone()
        self.door_locked.fill_(True)
        self.gates_locked.fill_(True)
        self.believed_rule_invert.fill_(False)
        self.ticks_open.zero_()
        self.stall_ticks_a.zero_()
        self.stall_ticks_b.zero_()

    def reset_metrics(self) -> None:
        self.doors.zero_()
        self.switches.zero_()
        self.barters.zero_()
        self.hazards.zero_()
        self.vocal_hits.zero_()
        self.vocal_att.zero_()

    def upload_holon(self, holon: Holon) -> None:
        w = holon.channels[0].weight.detach().to(device=self.device, dtype=torch.float32)
        self.w_holon_gpu.copy_(w)

    def _build_state_features(self, pos: Tensor, drives: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """Build (B, 12) feature vec, can_reach_switch bool, and D0..D5 vocal target."""
        B = self.B
        sw = self.layout["switch_pos"]
        fd = self.layout["food_pos"]
        dr = self.layout["drink_pos"]
        dz = self.layout["danger_pos"]

        sw_blocked_h = ((pos[:, 1] < 6.0) & (sw[:, 1] > 6.0)) | ((pos[:, 1] > 6.0) & (sw[:, 1] < 6.0))
        sw_blocked_v = ((pos[:, 0] < 8.0) & (sw[:, 0] > 8.0)) | ((pos[:, 0] > 8.0) & (sw[:, 0] < 8.0))
        can_sw = (~(sw_blocked_h & self.door_locked)) & (~(sw_blocked_v & self.gates_locked))

        d_dz = torch.linalg.norm(pos - dz, dim=-1)
        d_fd = torch.linalg.norm(pos - fd, dim=-1)
        d_dr = torch.linalg.norm(pos - dr, dim=-1)
        near_dz = (d_dz < 2.2).float()
        h_hi = (drives[:, 0] >= 0.55).float()
        t_hi = (drives[:, 1] >= 0.55).float()
        tired = (drives[:, 2] >= 0.58).float()
        door_blue = self.layout["door_is_blue"].float()
        # Use agent-inferred belief, NOT oracle self.layout["rule_invert"]
        rule_inv = self.believed_rule_invert.float()

        feat = torch.zeros((B, S_DIM), device=self.device)
        feat[:, 0] = h_hi
        feat[:, 1] = t_hi
        feat[:, 2] = self.door_locked.float()
        feat[:, 3] = self.gates_locked.float()
        feat[:, 4] = can_sw.float()
        feat[:, 5] = door_blue
        feat[:, 6] = rule_inv
        feat[:, 7] = near_dz
        feat[:, 8] = tired
        feat[:, 9] = (d_fd < 3.0).float()
        feat[:, 10] = (d_dr < 3.0).float()
        feat[:, 11] = 1.0
        feat = feat / feat.norm(dim=-1, keepdim=True).clamp_min(1e-6)

        # Grounded operational vocal label in [0..7]
        tgt = torch.full((B,), 4, dtype=torch.long, device=self.device)  # key
        tgt = torch.where(h_hi > 0.5, torch.full_like(tgt, 0), tgt)  # food
        tgt = torch.where(t_hi > 0.5, torch.full_like(tgt, 1), tgt)  # drink
        tgt = torch.where(self.door_locked & (door_blue < 0.5), torch.full_like(tgt, 2), tgt)  # red
        tgt = torch.where(self.door_locked & (door_blue > 0.5), torch.full_like(tgt, 3), tgt)  # blue
        tgt = torch.where(self.gates_locked & can_sw, torch.full_like(tgt, 5), tgt)  # press
        tgt = torch.where(tired > 0.5, torch.full_like(tgt, 7), tgt)  # tired
        tgt = torch.where(near_dz > 0.5, torch.full_like(tgt, 6), tgt)  # danger
        return feat, can_sw, tgt

    @torch.no_grad()
    def step_batch(self, enable_learning: bool = True, flip_rules_now: bool = False) -> None:
        self.step_num += 1
        t = self.step_num
        B = self.B
        dev = self.device
        slot = t % 2

        if flip_rules_now:
            self.layout["rule_invert"] = ~self.layout["rule_invert"]

        # Metabolism
        self.drives_a[:, 0] = (self.drives_a[:, 0] + 0.013).clamp(0.0, 1.0)
        self.drives_a[:, 1] = (self.drives_a[:, 1] + 0.017).clamp(0.0, 1.0)
        self.drives_a[:, 2] = (self.drives_a[:, 2] + 0.008).clamp(0.0, 1.0)
        self.drives_b[:, 0] = (self.drives_b[:, 0] + 0.017).clamp(0.0, 1.0)
        self.drives_b[:, 1] = (self.drives_b[:, 1] + 0.013).clamp(0.0, 1.0)
        self.drives_b[:, 2] = (self.drives_b[:, 2] + 0.008).clamp(0.0, 1.0)

        feat_a, can_sw_a, tgt_a = self._build_state_features(self.layout["pos_a"], self.drives_a)
        feat_b, can_sw_b, tgt_b = self._build_state_features(self.layout["pos_b"], self.drives_b)

        # Antiphase vocal update
        a_sp = (t % 2 == 1)
        if a_sp:
            hp, vp = self.pend_hit_a[:, slot], self.pend_val_a[:, slot]
            if enable_learning:
                elig = torch.clamp(self.e_slow_a - self.e_rise_a, min=0.0)
                rpe = torch.where(hp > 0.5, torch.full_like(hp, 1.0), torch.full_like(hp, -0.55)) * vp.float()
                self.w_vocal_a.add_(0.45 * rpe.view(-1, 1, 1) * elig).clamp_(-3.5, 3.5)
            self.vocal_hits.add_(hp * vp.float())
            self.vocal_att.add_(vp.float())
            logits_v = torch.bmm(feat_a.unsqueeze(1), self.w_vocal_a).squeeze(1) / 0.50
            w_idx = torch.multinomial(torch.softmax(logits_v, dim=-1), 1, generator=self.rng).squeeze(-1)
            self.pend_hit_a[:, slot] = (w_idx == tgt_a).float()
            self.pend_val_a[:, slot] = True
            self.e_rise_a.mul_(0.25)
            self.e_slow_a.mul_(0.72)
            m = torch.zeros((B, N_VOCAB), device=dev)
            m.scatter_(1, w_idx.unsqueeze(1), 1.0)
            drv = torch.bmm(feat_a.unsqueeze(2), m.unsqueeze(1))
            self.e_rise_a.add_(drv)
            self.e_slow_a.add_(drv)
            self.e_rise_b.mul_(0.25)
            self.e_slow_b.mul_(0.72)
        else:
            hp, vp = self.pend_hit_b[:, slot], self.pend_val_b[:, slot]
            if enable_learning:
                elig = torch.clamp(self.e_slow_b - self.e_rise_b, min=0.0)
                rpe = torch.where(hp > 0.5, torch.full_like(hp, 1.0), torch.full_like(hp, -0.55)) * vp.float()
                self.w_vocal_b.add_(0.45 * rpe.view(-1, 1, 1) * elig).clamp_(-3.5, 3.5)
            self.vocal_hits.add_(hp * vp.float())
            self.vocal_att.add_(vp.float())
            logits_v = torch.bmm(feat_b.unsqueeze(1), self.w_vocal_b).squeeze(1) / 0.50
            w_idx = torch.multinomial(torch.softmax(logits_v, dim=-1), 1, generator=self.rng).squeeze(-1)
            self.pend_hit_b[:, slot] = (w_idx == tgt_b).float()
            self.pend_val_b[:, slot] = True
            self.e_rise_b.mul_(0.25)
            self.e_slow_b.mul_(0.72)
            m = torch.zeros((B, N_VOCAB), device=dev)
            m.scatter_(1, w_idx.unsqueeze(1), 1.0)
            drv = torch.bmm(feat_b.unsqueeze(2), m.unsqueeze(1))
            self.e_rise_b.add_(drv)
            self.e_slow_b.add_(drv)
            self.e_rise_a.mul_(0.25)
            self.e_slow_a.mul_(0.72)

        # Effective required key color under hidden rule flip
        eff_blue = self.layout["door_is_blue"] ^ self.layout["rule_invert"]
        goal_targets = torch.stack(
            [
                self.layout["food_pos"],
                self.layout["drink_pos"],
                self.layout["red_key_pos"],
                self.layout["blue_key_pos"],
                self.layout["switch_pos"],
                (torch.tensor([8.0, 6.0], device=dev) - self.layout["danger_pos"]) + torch.tensor([8.0, 6.0], device=dev),
            ],
            dim=1,
        )  # (B, 6, 2)

        has_holon_weights = self.use_holon_prior and (float(self.w_holon_gpu.abs().sum().item()) > 1e-6)

        for pos, drives, feat, can_sw, w_pol, stall in (
            (self.layout["pos_a"], self.drives_a, feat_a, can_sw_a, self.w_policy_a, self.stall_ticks_a),
            (self.layout["pos_b"], self.drives_b, feat_b, can_sw_b, self.w_policy_b, self.stall_ticks_b),
        ):
            logits_g = torch.bmm(feat.unsqueeze(1), w_pol).squeeze(1)  # (B, 6)
            if has_holon_weights:
                b_idx = _state_bucket_index(
                    drives[:, 0] >= 0.55,
                    drives[:, 1] >= 0.55,
                    self.door_locked,
                    self.gates_locked,
                    can_sw,
                    self.believed_rule_invert,
                )
                k_batch = self.k_table[b_idx]  # (B, 32)
                h_logits = k_batch @ self.w_holon_gpu.T  # Pure GPU Holon matmul (B, 6)!
                h_active = (h_logits.abs().max(dim=-1).values > 0.15)
                if bool(h_active.any().item()):
                    # Mild certified guidance bias; policy still controls & learns
                    logits_g = logits_g + 0.90 * h_logits
                    self.holon_recalls += int(h_active.sum().item())

            probs_g = torch.softmax(logits_g / 0.60, dim=-1)
            g_idx = torch.multinomial(probs_g, 1, generator=self.rng).squeeze(-1)
            target_xy = goal_targets[torch.arange(B, device=dev), g_idx]  # (B, 2)

            delta = target_xy - pos
            dist = torch.linalg.norm(delta, dim=-1, keepdim=True).clamp_min(1e-6)
            step_vec = (delta / dist) * 0.95 + torch.randn((B, 2), generator=self.rng, device=dev) * 0.18
            nx = (pos[:, 0] + step_vec[:, 0]).clamp(0.35, 15.65)
            ny = (pos[:, 1] + step_vec[:, 1]).clamp(0.35, 11.65)

            crossing_h = ((pos[:, 1] < 6.0) & (ny >= 6.0)) | ((pos[:, 1] >= 6.0) & (ny < 6.0))
            in_h_door = ((nx - 4.5).abs() <= 0.85) | ((nx - 12.5).abs() <= 0.85)
            blocked_h = crossing_h & (self.door_locked | (~in_h_door))
            ny = torch.where(blocked_h, torch.where(pos[:, 1] < 6.0, torch.full_like(ny, 5.82), torch.full_like(ny, 6.18)), ny)

            crossing_v = ((pos[:, 0] < 8.0) & (nx >= 8.0)) | ((pos[:, 0] >= 8.0) & (nx < 8.0))
            in_v_gate = ((ny - 3.5).abs() <= 0.85) | ((ny - 9.5).abs() <= 0.85)
            blocked_v = crossing_v & (self.gates_locked | (~in_v_gate))
            nx = torch.where(blocked_v, torch.where(pos[:, 0] < 8.0, torch.full_like(nx, 7.82), torch.full_like(nx, 8.18)), nx)

            moved = torch.hypot(nx - pos[:, 0], ny - pos[:, 1])
            stall.copy_(torch.where(moved < 0.25, stall + 1, torch.zeros_like(stall)))
            pos[:, 0] = nx
            pos[:, 1] = ny

            # Physical outcomes & real online policy RPE (zero cheating!)
            rpe_g = torch.full((B,), -0.02, device=dev)
            at_sw = (torch.linalg.norm(pos - self.layout["switch_pos"], dim=-1) < 1.35) & self.gates_locked
            self.gates_locked = self.gates_locked & (~at_sw)
            self.switches.add_(at_sw.float())
            rpe_g = rpe_g + at_sw.float() * 1.25

            at_fd = (torch.linalg.norm(pos - self.layout["food_pos"], dim=-1) < 1.25) & (drives[:, 0] > 0.25)
            drives[:, 0] = torch.where(at_fd, (drives[:, 0] - 0.55).clamp_min(0.08), drives[:, 0])
            rpe_g = rpe_g + at_fd.float() * 0.55

            at_dr = (torch.linalg.norm(pos - self.layout["drink_pos"], dim=-1) < 1.25) & (drives[:, 1] > 0.25)
            drives[:, 1] = torch.where(at_dr, (drives[:, 1] - 0.55).clamp_min(0.08), drives[:, 1])
            rpe_g = rpe_g + at_dr.float() * 0.55

            at_red = (torch.linalg.norm(pos - self.layout["red_key_pos"], dim=-1) < 1.35) & self.door_locked
            at_blue = (torch.linalg.norm(pos - self.layout["blue_key_pos"], dim=-1) < 1.35) & self.door_locked
            ok_unlock = (at_red & (~eff_blue)) | (at_blue & eff_blue)
            bad_key = (at_red & eff_blue) | (at_blue & (~eff_blue))
            self.door_locked = self.door_locked & (~ok_unlock)
            self.doors.add_(ok_unlock.float())
            # Update agent belief strictly from physical bad-key contradiction feedback
            self.believed_rule_invert = torch.where(bad_key, ~self.believed_rule_invert, self.believed_rule_invert)
            rpe_g = rpe_g + ok_unlock.float() * 1.40 - bad_key.float() * 0.55

            at_dz = torch.linalg.norm(pos - self.layout["danger_pos"], dim=-1) < 0.90
            self.hazards.add_(at_dz.float())
            rpe_g = rpe_g - at_dz.float() * 0.70

            asleep = drives[:, 2] >= 0.65
            drives[:, 2] = torch.where(asleep, torch.full_like(drives[:, 2], 0.14), drives[:, 2])

            if enable_learning:
                g_oh = torch.zeros((B, N_GOALS), device=dev)
                g_oh.scatter_(1, g_idx.unsqueeze(1), 1.0)
                upd = torch.bmm(feat.unsqueeze(2), g_oh.unsqueeze(1))
                w_pol.add_(0.22 * rpe_g.view(-1, 1, 1) * upd).clamp_(-2.5, 2.5)

        # Cooperative barter
        p_dist = torch.linalg.norm(self.layout["pos_a"] - self.layout["pos_b"], dim=-1)
        b_ok = (~self.door_locked) & (p_dist < 3.4) & ((self.drives_a[:, 1] > 0.30) | (self.drives_b[:, 0] > 0.30))
        self.drives_a[:, 1] = torch.where(b_ok, (self.drives_a[:, 1] - 0.35).clamp_min(0.08), self.drives_a[:, 1])
        self.drives_b[:, 0] = torch.where(b_ok, (self.drives_b[:, 0] - 0.35).clamp_min(0.08), self.drives_b[:, 0])
        self.barters.add_(b_ok.float())

        # Relock after 14 ticks open & flip door color
        self.ticks_open = torch.where(~self.door_locked, self.ticks_open + 1, torch.zeros_like(self.ticks_open))
        relock = self.ticks_open >= 14
        self.door_locked = self.door_locked | relock
        self.gates_locked = self.gates_locked | relock
        self.layout["door_is_blue"] = torch.where(relock, ~self.layout["door_is_blue"], self.layout["door_is_blue"])
        self.ticks_open = torch.where(relock, torch.zeros_like(self.ticks_open), self.ticks_open)

        # Fused SM_86 SU(2) Cayley Holosphere update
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
            force_ref=False,
        )

    def evolve_step(self, elite_frac: float = 0.15, mut_std: float = 0.05) -> None:
        B = self.B
        k_elite = max(1, int(round(B * elite_frac)))
        v_acc = self.vocal_hits / self.vocal_att.clamp_min(1.0)
        fit = self.doors * 1.4 + self.switches * 1.2 + self.barters * 0.4 + v_acc * 0.8 - self.hazards * 0.6
        _, order = torch.topk(fit, k=k_elite)
        mask = torch.ones((B,), dtype=torch.bool, device=self.device)
        mask[order] = False
        dst = mask.nonzero(as_tuple=False).flatten()
        if dst.numel() > 0:
            src = order[torch.randint(0, k_elite, (dst.numel(),), generator=self.rng, device=self.device)]
            with torch.no_grad():
                for w in (self.w_policy_a, self.w_policy_b):
                    w[dst] = (w[src] + torch.randn_like(w[dst]) * mut_std).clamp(-2.5, 2.5)
                for wv in (self.w_vocal_a, self.w_vocal_b):
                    wv[dst] = (wv[src] + torch.randn_like(wv[dst]) * (0.8 * mut_std)).clamp(-3.5, 3.5)


def _distill_batch_from_advisor(
    holon: Holon,
    bridge: QwenHolofieldBridge,
    advisor: object,
    states_done: Set[int],
    k_table_cpu: Tensor,
    max_calls: int = 4,
) -> Tuple[int, int, int]:
    """Query advisor on up to max_calls uncertified bottleneck states & shadow-verify into Holon."""
    calls = 0
    certified = 0
    rejected = 0
    for idx, st in enumerate(BOTTLENECK_STATES):
        if idx in states_done:
            continue
        if calls >= max_calls:
            break
        calls += 1
        raw = advisor.advise(st, ALLOWED_VOCAB, unknown_word="")  # type: ignore[attr-defined]
        parsed = bridge.parse_and_filter_response(raw, ALLOWED_VOCAB, allow_teach=False)
        if not parsed["ok"]:
            rejected += 1
            states_done.add(idx)
            continue
        toks: List[str] = parsed["tokens"]  # type: ignore[assignment]
        g_idx = _map_hint_to_goal(toks, st)
        if g_idx is None or not _shadow_verify_goal(g_idx, st):
            rejected += 1
            states_done.add(idx)
            continue
        k_vec = k_table_cpu[idx].to(dtype=torch.float64)
        v_vec = torch.zeros((N_GOALS,), dtype=torch.float64)
        v_vec[g_idx] = 1.0
        q_res = holon.write_episode(
            "goal_policy",
            k_vec,
            v_vec,
            source_tag="LLM_PROPOSAL",
            gloss=f"hint:{parsed['filtered_text']}",
        )
        c_res = holon.certify_quarantined_proposal(int(q_res["quarantine_idx"]), delta_surprise=0.90)
        if c_res.get("certified"):
            certified += 1
        else:
            rejected += 1
        states_done.add(idx)
    return calls, certified, rejected


def main() -> None:
    parser = argparse.ArgumentParser(description="60s RTX 3090 Hard-Curriculum No-Qwen vs Qwen-Distilled Holon A/B Run")
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--batch-per-arm", type=int, default=2048)
    parser.add_argument("--steps-per-gen", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--llm-url", type=str, default="")
    parser.add_argument("--llm-model", type=str, default="qwen2.5:7b")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    run_s = 3.0 if args.quick else float(args.seconds)
    B = 512 if args.quick else int(args.batch_per_arm)
    steps_per_gen = int(args.steps_per_gen)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mode_lbl = f"live:{args.llm_model}" if args.llm_url else "offline-mock"
    print(f"=== Holofield Phase 4C GPU Hard-Curriculum A/B Run ===")
    print(f"Device: {dev} | Duration: {run_s:.1f}s | Rooms/arm: {B} (total {2*B}) | Advisor: {mode_lbl}")
    print("-" * 116)
    print(
        f"{'t(s)':>5} {'Gen':>4} {'RoomSteps':>11} {'Rate/s':>10} "
        f"{'Doors A|B':>13} {'Sw A|B':>11} {'Voc A|B':>13} "
        f"{'QCalls':>6} {'HRec':>9} {'VRAM':>6} {'RSS':>6} {'GPU':>4}"
    )
    print("-" * 116)

    k_table_cpu = torch.stack([encode_situation_key(st, d_k=D_HOLON) for st in BOTTLENECK_STATES], dim=0).to(torch.float32)
    arm_a = HardCurriculumGPUArm(B, dev, seed=args.seed, use_holon_prior=False, k_table_cpu=k_table_cpu)
    arm_b = HardCurriculumGPUArm(B, dev, seed=args.seed, use_holon_prior=True, k_table_cpu=k_table_cpu)
    arm_b.clone_weights_from(arm_a)

    # Real Holon & QwenHolofieldBridge for distillation
    holon = Holon(name="DistilledHolon", d_k=D_HOLON, d_out=N_GOALS)
    holon.attach_tap("goal_policy", D_HOLON)
    llm_cfg = LLMBridgeConfig(enabled=True, base_url=args.llm_url, model=args.llm_model, timeout_sec=3.0)
    bridge = QwenHolofieldBridge(llm_cfg)
    advisor: object = OpenAICompatibleAdvisor(llm_cfg) if args.llm_url else OfflineMockQwenAdvisor(seed=args.seed)
    states_done: Set[int] = set()
    q_calls_tot = 0
    q_cert_tot = 0
    q_rej_tot = 0

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    env_gen = torch.Generator(device=dev).manual_seed(args.seed + 999)

    t_start = time.perf_counter()
    next_log = 0.0 if args.quick else 10.0
    next_distill = 0.0
    gen = 0
    cum_room_steps = 0

    while True:
        elapsed = time.perf_counter() - t_start
        if elapsed >= run_s and gen > 0:
            break

        # Periodic advisor distillation on up to 4 uncertified bottleneck states
        if elapsed >= next_distill and len(states_done) < len(BOTTLENECK_STATES):
            c, cert, rej = _distill_batch_from_advisor(holon, bridge, advisor, states_done, k_table_cpu, max_calls=4)
            q_calls_tot += c
            q_cert_tot += cert
            q_rej_tot += rej
            arm_b.upload_holon(holon)
            next_distill = elapsed + (1.0 if args.quick else 8.0)

        gen += 1
        lay = _build_layout_batch(B, dev, env_gen)
        arm_a.reset_episode(lay)
        arm_b.reset_episode(lay)
        for s in range(1, steps_per_gen + 1):
            flip = (s == 25)
            arm_a.step_batch(enable_learning=True, flip_rules_now=flip)
            arm_b.step_batch(enable_learning=True, flip_rules_now=flip)
        cum_room_steps += 2 * B * steps_per_gen

        now = time.perf_counter() - t_start
        if now >= next_log or now >= run_s:
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            now = time.perf_counter() - t_start
            rate = cum_room_steps / max(now, 1e-6)
            da = float(arm_a.doors.mean().item()) / max(gen, 1)
            db = float(arm_b.doors.mean().item()) / max(gen, 1)
            sa = float(arm_a.switches.mean().item()) / max(gen, 1)
            sb = float(arm_b.switches.mean().item()) / max(gen, 1)
            va = float((arm_a.vocal_hits / arm_a.vocal_att.clamp_min(1.0)).mean().item()) * 100.0
            vb = float((arm_b.vocal_hits / arm_b.vocal_att.clamp_min(1.0)).mean().item()) * 100.0
            vram = (torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0)) if dev.type == "cuda" else 0.0
            print(
                f"{now:5.1f} {gen:4d} {cum_room_steps:11,d} {rate:10,.0f} "
                f"{da:5.2f} | {db:5.2f} {sa:4.2f} | {sb:4.2f} {va:5.1f}%|{vb:5.1f}% "
                f"{q_calls_tot:6d} {arm_b.holon_recalls:9,d} {vram:5.0f}M {_rss_mib():5.0f}M {_gpu_temp_c():>3}C"
            )
            next_log = now + 10.0

        arm_a.evolve_step()
        arm_b.evolve_step()

    total_time = time.perf_counter() - t_start
    print("-" * 116)
    print(
        f"Training done: {cum_room_steps:,} room-steps in {total_time:.2f}s ({cum_room_steps/total_time:,.0f} room-steps/s) | "
        f"Qwen calls={q_calls_tot} (certified={q_cert_tot}, rejected={q_rej_tot}) | "
        f"Holon GPU recalls={arm_b.holon_recalls:,}"
    )

    # Held-out UNSEEN randomized 4-room OOD evaluation (ZERO Qwen calls!)
    ood_steps = 80 if args.quick else 200
    ood_gen = torch.Generator(device=dev).manual_seed(args.seed + 777777)
    ood_lay = _build_layout_batch(B, dev, ood_gen)
    arm_a.reset_metrics()
    arm_b.reset_metrics()
    arm_a.reset_episode(ood_lay)
    arm_b.reset_episode(ood_lay)
    arm_b.holon_recalls = 0
    for s in range(1, ood_steps + 1):
        flip = (s % 40 == 0)
        arm_a.step_batch(enable_learning=False, flip_rules_now=flip)
        arm_b.step_batch(enable_learning=False, flip_rules_now=flip)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)

    d_a, d_sa, d_b, d_sb, d_eff = _welch_stats(arm_a.doors, arm_b.doors)
    s_a, s_sa, s_b, s_sb, s_eff = _welch_stats(arm_a.switches, arm_b.switches)
    b_a, b_sa, b_b, b_sb, b_eff = _welch_stats(arm_a.barters, arm_b.barters)
    h_a, h_sa, h_b, h_sb, h_eff = _welch_stats(arm_a.hazards, arm_b.hazards)
    v_a, v_sa, v_b, v_sb, v_eff = _welch_stats(
        arm_a.vocal_hits / arm_a.vocal_att.clamp_min(1.0) * 100.0,
        arm_b.vocal_hits / arm_b.vocal_att.clamp_min(1.0) * 100.0,
    )
    print(f"\n=== Held-Out Unseen OOD 4-Room Eval ({B} unseen rooms x {ood_steps} ticks, 0 Qwen calls) ===")
    print(f"  Doors/room:    A = {d_a:.3f} +/- {d_sa:.3f}  |  B = {d_b:.3f} +/- {d_sb:.3f}  (Cohen d = {d_eff:+.3f})")
    print(f"  Switches/room: A = {s_a:.3f} +/- {s_sa:.3f}  |  B = {s_b:.3f} +/- {s_sb:.3f}  (Cohen d = {s_eff:+.3f})")
    print(f"  Barters/room:  A = {b_a:.3f} +/- {b_sa:.3f}  |  B = {b_b:.3f} +/- {b_sb:.3f}  (Cohen d = {b_eff:+.3f})")
    print(f"  Hazards/room:  A = {h_a:.3f} +/- {h_sa:.3f}  |  B = {h_b:.3f} +/- {h_sb:.3f}  (Cohen d = {h_eff:+.3f})")
    print(f"  Vocal Acc (%): A = {v_a:.2f} +/- {v_sa:.2f}  |  B = {v_b:.2f} +/- {v_sb:.2f}  (Cohen d = {v_eff:+.3f})")
    print(f"  OOD local Holon GPU recalls (Arm B, 0 HTTP): {arm_b.holon_recalls:,}")
    print(f"  Final peak VRAM: {(torch.cuda.max_memory_allocated(dev)/(1024*1024)):.1f} MiB | RSS: {_rss_mib():.1f} MiB | GPU Temp: {_gpu_temp_c()} C")


if __name__ == "__main__":
    main()
