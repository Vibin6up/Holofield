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
"""Phase 1B Autonomous Marmoset Agent: unscripted closed-loop learning from babble (D0 -> D6).

All learning is strictly local and zero-BPTT (zero AdamW/RMSprop optimizer bloat):
  - Grounded context -> vocabulary weights updated via Yagishita (2014) delayed
    band-pass eligibility traces (peak at Delta_t = 2) * signed VTA/OXT dopamine RPE.
  - Online cerebellar forward model (climbing-fiber vector error e_CF) feeding
    SurpriseGate, adenosine A(t), and disynaptic precision beta_pi = beta_0 / (1 + ||e_CF||^2).
  - OpAL* D1 Go / D2 No-Go tile-hazard avoidance & vocal gate regulation.
  - Closed-form continuous EFE pragmatic + epistemic action selection.
  - Sperber (2010) epistemic vigilance + deictic holonomy Q_AB swap on incoming peer text.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import torch
from torch import Tensor

from holofield.connectome import MarmosetBrain
from holofield.grounded_language import (
    SEED_LEXICON_32,
    STAGE_WORDS,
    WORD_ROLE,
    GroundedGHRRCodec,
    LexicalAnchorMemory,
    SourceReliabilityTracker,
    deictic_holonomy_swap,
    rsa_select_utterance,
)
from holofield.neuromodulation import (
    YagishitaEligibilityTrace,
    cerebello_striatal_precision,
    closed_form_efe,
    compute_vta_rpe,
)

# Full 34-word ordered table: 32 seed words + D6 taught aliases ("hungry", "thirsty")
FULL_VOCAB_34: Tuple[str, ...] = SEED_LEXICON_32 + ("hungry", "thirsty")
WORD_TO_IDX: Dict[str, int] = {w: i for i, w in enumerate(FULL_VOCAB_34)}

STAGE_ORDER: Tuple[str, ...] = ("D0", "D1", "D2", "D3", "D4", "D5", "D6")
STAGE_MAX_ARITY: Dict[str, int] = {
    "D0": 1,
    "D1": 1,
    "D2": 2,
    "D3": 3,
    "D4": 4,
    "D5": 5,
    "D6": 5,
}

# 24-D grounded perceptual, interoceptive, spatial, social & epistemic context features
CTX_DIM = 24
OBS_DIM = 12
N_ACTIONS = 8  # 0:N, 1:S, 2:E, 3:W, 4:GIVE, 5:PRESS, 6:WAIT, 7:SLEEP

ACTION_DELTAS: Dict[int, Tuple[float, float]] = {
    0: (0.0, -1.0),  # north
    1: (0.0, 1.0),   # south
    2: (1.0, 0.0),   # east
    3: (-1.0, 0.0),  # west
    4: (0.0, 0.0),   # give
    5: (0.0, 0.0),   # press
    6: (0.0, 0.0),   # wait
    7: (0.0, 0.0),   # sleep
}

ROLE_ORDER: Tuple[str, ...] = ("WHO", "ACT", "ATTR", "OBJ", "WHERE", "EPIST")


def unlocked_words_for_stage(stage: str) -> List[str]:
    """Return cumulative unlocked vocabulary up through the given developmental stage."""
    out: List[str] = []
    for st in STAGE_ORDER:
        out.extend(STAGE_WORDS[st])
        if st == stage:
            break
    return out


@dataclass
class EntityBelief:
    pos: Tuple[float, float]
    uncertainty: float = 1.6  # sigma_loc^2 in [0.05, 4.0]
    color: str = ""
    locked: bool = False
    last_src: str = "PRIOR"


@dataclass
class AgentBeliefState:
    """Local occluded belief state maintained independently by each Marmoset brain."""

    sight_radius: float = 2.8
    held_item: str | None = None
    partner_pos: Tuple[float, float] | None = None
    partner_uncertainty: float = 1.8
    partner_needs_food: bool = False
    partner_needs_drink: bool = False
    partner_tired: bool = False
    known_door_color: str | None = None
    entities: Dict[str, EntityBelief] = field(default_factory=dict)

    def decay_uncertainty(self, rate: float = 0.08) -> None:
        self.partner_uncertainty = min(4.0, self.partner_uncertainty + rate)
        for eb in self.entities.values():
            eb.uncertainty = min(4.0, eb.uncertainty + rate)


class AutonomousMarmosetAgent:
    """Independent closed-loop Marmoset learning Micro-English from babble (zero scripts)."""

    def __init__(
        self,
        brain: MarmosetBrain,
        codec: GroundedGHRRCodec,
        lexicon: LexicalAnchorMemory,
        seed: int = 101,
        eta_vocal: float = 0.55,
        eta_cb: float = 0.12,
        beta_0: float = 4.2,
    ) -> None:
        self.brain = brain
        self.codec = codec
        self.lexicon = lexicon
        self.rng = torch.Generator(device="cpu").manual_seed(seed)
        self.eta_vocal = eta_vocal
        self.eta_cb = eta_cb
        self.beta_0 = beta_0

        self.belief = AgentBeliefState()
        self.reliability = SourceReliabilityTracker(alpha=4.0, beta=1.0)

        # Unscripted babble-to-grounded context->word policy weights (zero optimizer bloat)
        self.w_vocal = torch.randn((CTX_DIM, len(FULL_VOCAB_34)), generator=self.rng, dtype=torch.float32) * 0.02
        self.vocal_trace = YagishitaEligibilityTrace((CTX_DIM, len(FULL_VOCAB_34)), alpha_rise=0.25, alpha_slow=0.72)

        # Online cerebellar forward model: predicts next 12-D observation from [ctx(24), action_onehot(8)]
        self.w_cb = torch.zeros((OBS_DIM, CTX_DIM + N_ACTIONS), dtype=torch.float32)
        self.last_cb_input: Tensor | None = None
        self.last_cb_pred: Tensor | None = None
        self.last_cb_err_norm: float = 0.35

        # Tile-indexed OpAL* danger memory: (x, y) -> avoidance score (D2 No-Go)
        self.danger_nogo: Dict[Tuple[int, int], float] = {}
        self.last_ctx: Tensor = torch.zeros((CTX_DIM,), dtype=torch.float32)
        self.last_emitted_mask: Tensor = torch.zeros((len(FULL_VOCAB_34),), dtype=torch.float32)
        self.last_emitted_words: List[str] = []
        self.last_action: int = 6  # wait
        self.last_intended_targets: List[str] = []
        self.partner_utterance_pending: str = ""
        self.locked_vocab_words: set[str] = set()
        self.vocal_attempts: int = 0
        self.vocal_hits: int = 0

    def reset_episode_beliefs(self, start_pos: Tuple[float, float]) -> None:
        self.brain.position = [float(start_pos[0]), float(start_pos[1])]
        self.belief.held_item = None
        self.belief.partner_needs_food = False
        self.belief.partner_needs_drink = False
        self.belief.partner_tired = False
        self.belief.decay_uncertainty(rate=0.6)
        self.last_cb_input = None
        self.last_cb_pred = None
        self.vocal_trace.reset()
        self.last_emitted_mask.zero_()
        self.last_emitted_words = []

    def reset_to_d0(self, seed: int | None = None) -> None:
        if seed is not None:
            self.rng.manual_seed(seed)
        self.w_vocal = torch.randn((CTX_DIM, len(FULL_VOCAB_34)), generator=self.rng, dtype=torch.float32) * 0.02
        self.w_cb.zero_()
        self.vocal_trace.reset()
        self.locked_vocab_words.clear()
        self.danger_nogo.clear()
        self.vocal_attempts = 0
        self.vocal_hits = 0
        self.last_cb_err_norm = 0.35
        self.last_emitted_words = []
        self.last_emitted_mask.zero_()
        self.partner_utterance_pending = ""

    def update_perception(
        self,
        visible_objects: List[Dict[str, object]],
        partner_visible_pos: Tuple[float, float] | None,
        room_w: int,
        room_h: int,
    ) -> Tuple[Tensor, Tensor, List[str]]:
        """Update local belief map, online cerebellar model, and build (ctx[24], obs[12], target_words)."""
        self.belief.decay_uncertainty(rate=0.05)
        ax, ay = self.brain.position[0], self.brain.position[1]

        near_danger = 0.0
        near_food = 0.0
        near_drink = 0.0
        near_key = 0.0
        near_door = 0.0
        is_red = 0.0
        is_blue = 0.0
        is_open = 0.0
        is_locked = 0.0
        has_obj = 1.0 if self.belief.held_item is not None else 0.0
        want_give = 1.0 if (
            (self.belief.held_item == "drink" and self.belief.partner_needs_drink)
            or (self.belief.held_item == "food" and self.belief.partner_needs_food)
        ) else 0.0
        want_press = 0.0
        want_go = 0.0
        dir_n = dir_s = dir_e = dir_w = 0.0
        dx_ref = dy_ref = 0.0

        seen_names = set()
        for o in visible_objects:
            name = str(o["name"])
            kind = str(o["kind"])
            color = str(o["color"])
            ox, oy = float(o["pos"][0]) + 0.5, float(o["pos"][1]) + 0.5
            locked = bool(o.get("locked", False))
            self.belief.entities[name] = EntityBelief(
                pos=(ox, oy), uncertainty=0.05, color=color, locked=locked, last_src="SELF_PERCEPT"
            )
            seen_names.add(name)
            dist = math.hypot(ox - ax, oy - ay)
            if kind == "danger" and dist < 2.2:
                near_danger = 1.0
                self.danger_nogo[(int(o["pos"][0]), int(o["pos"][1]))] = max(
                    self.danger_nogo.get((int(o["pos"][0]), int(o["pos"][1])), 0.0), 0.7
                )
            elif kind == "food":
                near_food = 1.0
                if color == "red":
                    is_red = 1.0
                dx_ref, dy_ref = ox - ax, oy - ay
            elif kind == "drink":
                near_drink = 1.0
                if color == "blue":
                    is_blue = 1.0
                dx_ref, dy_ref = ox - ax, oy - ay
            elif kind == "key":
                near_key = 1.0
                if color == "blue":
                    is_blue = 1.0
                elif color == "red":
                    is_red = 1.0
                if self.belief.known_door_color == color and dist < 1.8:
                    want_press = 1.0
                dx_ref, dy_ref = ox - ax, oy - ay
            elif kind == "door":
                near_door = 1.0
                if locked:
                    is_locked = 1.0
                    self.belief.known_door_color = color
                else:
                    is_open = 1.0
                if color == "blue":
                    is_blue = 1.0
                elif color == "red":
                    is_red = 1.0
                dx_ref, dy_ref = ox - ax, oy - ay

        if partner_visible_pos is not None:
            self.belief.partner_pos = partner_visible_pos
            self.belief.partner_uncertainty = 0.05
            dx_ref, dy_ref = partner_visible_pos[0] - ax, partner_visible_pos[1] - ay

        if abs(dx_ref) >= abs(dy_ref) and abs(dx_ref) > 0.35:
            if dx_ref > 0:
                dir_e = 1.0
            else:
                dir_w = 1.0
            want_go = 1.0
        elif abs(dy_ref) > 0.35:
            if dy_ref > 0:
                dir_s = 1.0
            else:
                dir_n = 1.0
            want_go = 1.0

        # Interoceptive drives
        h = self.brain.drives.hunger
        th = self.brain.drives.thirst
        ad = self.brain.sleep.astro.mean_adenosine
        is_tired = 1.0 if ad >= 0.56 else 0.0
        is_need = 1.0 if (h >= 0.50 or th >= 0.50) else 0.0
        mean_unc = sum(e.uncertainty for e in self.belief.entities.values()) / max(1, len(self.belief.entities))
        high_unc = 1.0 if (self.belief.partner_uncertainty > 0.9 or mean_unc > 0.8) else 0.0
        here_flag = 1.0 if (near_food or near_drink or near_key) else 0.0
        there_flag = 1.0 if (partner_visible_pos is None and (near_door or high_unc)) else 0.0
        done_flag = 1.0 if (is_open > 0.5 or (h < 0.32 and th < 0.32 and ad < 0.45)) else 0.0
        wait_flag = 1.0 if self.belief.partner_tired else 0.0
        yes_flag = 1.0 if (not near_danger and not is_tired and (want_give or is_open or done_flag)) else 0.0
        no_flag = 1.0 if (is_locked or (near_danger and not is_tired)) else 0.0

        # 24-D grounded context vector
        ctx = torch.tensor(
            [
                near_danger,   # 0
                is_tired,      # 1
                yes_flag,      # 2
                no_flag,       # 3
                near_food,     # 4
                near_drink,    # 5
                near_key,      # 6
                near_door,     # 7
                is_need,       # 8
                1.0 if len(seen_names) > 0 else 0.0,  # 9: see
                is_red,        # 10
                is_blue,       # 11
                is_open,       # 12
                is_locked,     # 13
                has_obj,       # 14: have
                want_go,       # 15: go
                want_press,    # 16: press
                want_give,     # 17: give
                dir_n,         # 18: north
                dir_s,         # 19: south
                dir_e,         # 20: east
                dir_w,         # 21: west
                high_unc,      # 22: ? / where
                0.6 * here_flag + 0.4 * there_flag + 0.5 * wait_flag + 0.5 * done_flag,  # 23: deixis/turn
            ],
            dtype=torch.float32,
        )
        nrm = ctx.norm().clamp_min(1e-6)
        ctx = ctx / nrm

        # 12-D observation vector for online cerebellar forward model
        obs = torch.tensor(
            [
                ax / max(1.0, float(room_w)),
                ay / max(1.0, float(room_h)),
                h,
                th,
                ad,
                near_danger,
                near_food,
                near_drink,
                near_key,
                near_door,
                is_open,
                has_obj,
            ],
            dtype=torch.float32,
        )
        # Online cerebellar climbing-fiber update via normalized LMS (zero BPTT, stable)
        if self.last_cb_pred is not None and self.last_cb_input is not None:
            e_cf = obs - self.last_cb_pred
            self.last_cb_err_norm = min(1.5, float(e_cf.norm().item()))
            denom = 0.5 + float((self.last_cb_input * self.last_cb_input).sum().item())
            self.w_cb = self.w_cb + (self.eta_cb / denom) * torch.outer(e_cf, self.last_cb_input)
            self.w_cb.clamp_(-1.0, 1.0)

        # Grounded referent vocabulary targets (for evaluating emergent accuracy & contingent feedback)
        targets: List[str] = []
        if near_danger > 0.5:
            targets.append("danger")
        elif is_tired > 0.5:
            targets.append("tired")
        elif yes_flag > 0.5:
            targets.append("yes")
        else:
            targets.append("no")

        if near_food > 0.5 or h >= 0.55:
            targets.append("food")
        if near_drink > 0.5 or th >= 0.55:
            targets.append("drink")
        if near_key > 0.5:
            targets.append("key")
        if near_door > 0.5:
            targets.append("door")
        if is_need > 0.5:
            targets.append("need")
        if len(seen_names) > 0:
            targets.append("see")
        if is_red > 0.5:
            targets.append("red")
        if is_blue > 0.5:
            targets.append("blue")
        if is_open > 0.5:
            targets.append("open")
        if is_locked > 0.5:
            targets.append("locked")
        if has_obj > 0.5:
            targets.append("have")
        if want_go > 0.5:
            targets.append("go")
        if want_press > 0.5:
            targets.append("press")
        if want_give > 0.5:
            targets.append("give")
        for flag, w in ((dir_n, "north"), (dir_s, "south"), (dir_e, "east"), (dir_w, "west")):
            if flag > 0.5:
                targets.append(w)
        if is_need > 0.5 or is_tired > 0.5 or here_flag > 0.5:
            targets.append("me")
        if partner_visible_pos is not None or want_give > 0.5:
            targets.append("you")
        if here_flag > 0.5:
            targets.append("here")
        if there_flag > 0.5:
            targets.append("there")
        if high_unc > 0.5:
            targets.extend(["?", "where"])
        if wait_flag > 0.5:
            targets.append("wait")
        if done_flag > 0.5:
            targets.append("done")
        if want_press > 0.5:
            targets.append("now")
        if is_open > 0.5:
            targets.append("then")
        if h >= 0.55:
            targets.append("hungry")
        if th >= 0.55:
            targets.append("thirsty")

        self.last_ctx = ctx
        self.last_intended_targets = targets
        return ctx, obs, targets

    def compose_utterance(
        self,
        stage: str,
        ctx: Tensor,
        targets: List[str],
        allow_speak: bool = True,
    ) -> Tuple[str, List[str]]:
        """Unscripted babble-to-grounded utterance composition using w_vocal, corollary & RSA."""
        if not allow_speak:
            self.last_emitted_mask.zero_()
            self.last_emitted_words = []
            return "", []

        vocab = unlocked_words_for_stage(stage)
        max_arity = STAGE_MAX_ARITY.get(stage, 1)
        idx_list = [WORD_TO_IDX[w] for w in vocab]
        logits_full = ctx @ self.w_vocal  # (34,)

        # Disynaptic cerebello-striatal precision shifts smoothly from exploration to sharp recall
        beta_pi = cerebello_striatal_precision(self.beta_0, min(1.0, self.last_cb_err_norm))
        # Early stage / untrained weights sample broadly (babble); learned weights sharpen naturally
        temp = max(0.28, 1.25 / max(0.8, beta_pi))
        sel_logits = logits_full[idx_list] / temp
        probs = torch.softmax(sel_logits, dim=-1)

        if max_arity == 1:
            # Sample 1-word proto-call directly from learned neural distribution (genuine babble at D0!)
            chosen_local = int(torch.multinomial(probs, num_samples=1, generator=self.rng).item())
            chosen = [vocab[chosen_local]]
        else:
            # Sample up to max_arity distinct words across distinct thematic roles
            k_pick = min(max_arity, len(vocab))
            draw_idx = torch.multinomial(probs, num_samples=k_pick, replacement=False, generator=self.rng).tolist()
            by_role: Dict[str, str] = {}
            for li in draw_idx:
                w = vocab[int(li)]
                role = WORD_ROLE.get(w, "EPIST")
                if role not in by_role:
                    by_role[role] = w
            chosen = [by_role[r] for r in ROLE_ORDER if r in by_role][:max_arity]

            # 1-step RSA brevity pruning when partner already expects the bare noun
            if len(chosen) >= 2 and "blue" in chosen and "key" in chosen and self.belief.known_door_color is None:
                utt_rsa, _ = rsa_select_utterance(
                    target_id="blue_key",
                    candidates=("key", "blue key"),
                    candidate_semantics={
                        "key": {"blue_key": 1.0, "box": 0.0},
                        "blue key": {"blue_key": 1.0, "box": 0.0},
                    },
                    partner_prior={"blue_key": 0.5, "box": 0.5},
                    lambda_cost=0.08,
                )
                if utt_rsa == "key":
                    chosen = [w for w in chosen if w != "blue"]

        # Pre-vocal corollary discharge check on single/multi-word frames
        role_map = {WORD_ROLE.get(w, "EPIST"): w for w in chosen}
        ok_cor, _, _ = self.codec.corollary_self_check(role_map)
        if not ok_cor and len(chosen) > 1:
            chosen = chosen[:1]

        # Record strict causal Yagishita eligibility trace (exactly 1 step per tick; peak at Delta_t = 2)
        mask = torch.zeros((len(FULL_VOCAB_34),), dtype=torch.float32)
        for w in chosen:
            mask[WORD_TO_IDX[w]] = 1.0
        self.vocal_trace.step(torch.outer(ctx, mask))
        self.last_emitted_mask = mask
        self.last_emitted_words = list(chosen)

        text = " ".join(chosen)
        return text, chosen

    def apply_delayed_vocal_feedback(
        self,
        da_rpe: float,
        grounded_hit: bool,
        yoked: bool = False,
        advance_trace: bool = True,
    ) -> float:
        """Apply Yagishita-delayed (Delta_t = 2) dopamine update to w_vocal and OpAL* gate."""
        if not advance_trace:
            # Peek current delayed eligibility without double-stepping when agent speaks this tick
            elig = torch.clamp(self.vocal_trace.e_slow - self.vocal_trace.e_rise, min=0.0)
        else:
            elig = self.vocal_trace.step(torch.zeros_like(self.w_vocal))
        elig_norm = float(elig.abs().sum().item())
        if elig_norm <= 1e-8 or da_rpe == 0.0:
            return 0.0
        # Update vocal weights purely through delayed eligibility * signed RPE
        eff_rpe = da_rpe
        self.w_vocal = self.w_vocal + self.eta_vocal * eff_rpe * elig
        self.w_vocal.clamp_(-4.5, 4.5)
        self.brain.opal.update(action_idx=0, da_rpe=eff_rpe, eligibility=min(1.0, elig_norm))
        # Update 3-factor OMP-1 myelin on rewarded vocal/social tracts only
        if not yoked and eff_rpe > 0.05:
            for gn in ("vocal_text_production", "auditory_text_comprehension", "social_other_tracker"):
                idx = self.brain.ganglion_index[gn]
                self.brain.wave_bus.update_omp1_myelin(idx, phase_lag_sin=-0.85, da_rpe=eff_rpe, in_coalition=True)
        return elig_norm

    def decode_partner_utterance(
        self,
        text: str,
        speaker_pos: Tuple[float, float] | None,
        is_self_echo: bool = False,
    ) -> float:
        """Decode incoming UTF-8 Micro-English with deictic swap & Sperber epistemic vigilance."""
        if not text.strip():
            return 0.0
        swapped = deictic_holonomy_swap(text)
        toks = swapped.split()
        vig = self.reliability.vigilance_weight(coherence_cos=0.80, provenance_is_self_echo=is_self_echo)
        if vig <= 0.0:
            return 0.0
        self.brain.last_vigilance = vig
        self.brain.last_src_tag = "PARTNER_TESTIMONY"
        self.brain.partner_reliability = self.reliability.reliability

        if "drink" in toks or "thirsty" in toks:
            self.belief.partner_needs_drink = True
        if "food" in toks or "hungry" in toks:
            self.belief.partner_needs_food = True
        if "tired" in toks:
            self.belief.partner_tired = True
        if "red" in toks and ("door" in toks or "locked" in toks):
            self.belief.known_door_color = "red"
        if "blue" in toks and ("door" in toks or "locked" in toks):
            self.belief.known_door_color = "blue"
        if speaker_pos is not None and ("here" in toks or "there" in toks or any(d in toks for d in ("north", "south", "east", "west"))):
            self.belief.partner_pos = speaker_pos
            self.belief.partner_uncertainty = max(0.15, self.belief.partner_uncertainty * (1.0 - 0.5 * vig))
        return vig

    def select_action(
        self,
        room_w: int,
        room_h: int,
        door_pos: Tuple[int, int],
        door_locked: bool,
    ) -> int:
        """Select motor/social action via closed-form continuous EFE + OpAL* danger avoidance."""
        ax, ay = self.brain.position[0], self.brain.position[1]
        h = self.brain.drives.hunger
        th = self.brain.drives.thirst
        ad = self.brain.sleep.astro.mean_adenosine

        # Sleep automatically when adenosine saturates near NREM threshold
        if ad >= 0.65:
            self.last_action = 7
            return 7
        if self.belief.partner_tired:
            self.last_action = 6
            return 6

        # Decide pragmatic target from internal drives & beliefs
        goal_pos: Tuple[float, float] | None = None
        if self.belief.held_item == "drink" and self.belief.partner_needs_drink and self.belief.partner_pos:
            goal_pos = self.belief.partner_pos
            if math.hypot(goal_pos[0] - ax, goal_pos[1] - ay) < 1.8:
                self.last_action = 4
                return 4
        elif self.belief.held_item == "food" and self.belief.partner_needs_food and self.belief.partner_pos:
            goal_pos = self.belief.partner_pos
            if math.hypot(goal_pos[0] - ax, goal_pos[1] - ay) < 1.8:
                self.last_action = 4
                return 4
        elif th >= h and "drink" in self.belief.entities:
            goal_pos = self.belief.entities["drink"].pos
        elif h > th and "food" in self.belief.entities:
            goal_pos = self.belief.entities["food"].pos
        elif door_locked and self.belief.known_door_color:
            k_name = f"{self.belief.known_door_color}_key"
            if k_name in self.belief.entities:
                goal_pos = self.belief.entities[k_name].pos
                if math.hypot(goal_pos[0] - ax, goal_pos[1] - ay) < 1.2:
                    self.last_action = 5  # press matching key/lever!
                    return 5

        best_a = 6
        best_g = 1e9
        pi_c = torch.tensor([1.0 + 2.0 * h, 1.0 + 2.0 * th, 0.8 + ad], dtype=torch.float64)
        for a in (0, 1, 2, 3, 6):
            dx, dy = ACTION_DELTAS[a]
            nx = max(0.4, min(room_w - 0.4, ax + dx * 0.85))
            ny = max(0.4, min(room_h - 0.4, ay + dy * 0.85))
            dist_term = 0.0
            if goal_pos is not None:
                dist_term = 0.35 * math.hypot(goal_pos[0] - nx, goal_pos[1] - ny)
            # Small curiosity / epistemic bonus pulling toward less-visited coordinates
            unc_info = 0.25 if (dx != 0.0 or dy != 0.0) else 0.02
            tile_nogo = self.danger_nogo.get((int(nx), int(ny)), 0.0)
            mu_m = torch.tensor([max(0.0, h + dist_term * 0.2), max(0.0, th + dist_term * 0.2), ad], dtype=torch.float64)
            sigma_s = torch.eye(2, dtype=torch.float64) * max(0.1, self.belief.partner_uncertainty)
            obs_info = torch.eye(2, dtype=torch.float64) * unc_info
            g_val = closed_form_efe(
                mu_meters=mu_m,
                pi_c_diag=pi_c,
                sigma_meters_diag=torch.full((3,), 0.04, dtype=torch.float64),
                sigma_state=sigma_s,
                obs_info_matrix=obs_info,
                action_cost=0.05 + 1.8 * tile_nogo + (0.25 if a == 6 else 0.0),
            )
            # Mild seeded exploration noise when cerebellar uncertainty is high
            noise = float(torch.randn((), generator=self.rng).item()) * min(0.28, 0.12 + 0.15 * self.last_cb_err_norm)
            if g_val + noise < best_g:
                best_g = g_val + noise
                best_a = a

        # Store input/prediction for next step's online cerebellar update
        a_oh = torch.zeros((N_ACTIONS,), dtype=torch.float32)
        a_oh[best_a] = 1.0
        cb_in = torch.cat((self.last_ctx, a_oh), dim=0)
        self.last_cb_input = cb_in
        self.last_cb_pred = self.w_cb @ cb_in
        self.last_action = best_a
        return best_a


__all__ = [
    "FULL_VOCAB_34",
    "WORD_TO_IDX",
    "STAGE_ORDER",
    "STAGE_MAX_ARITY",
    "AgentBeliefState",
    "AutonomousMarmosetAgent",
    "unlocked_words_for_stage",
]
