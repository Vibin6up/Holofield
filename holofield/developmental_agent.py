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

import hashlib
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
    BeliefSuccessorFeatures,
    OptionEligibilityRing,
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
# Flechsig-inspired developmental tract myelination: expose feature bands as stages unlock
STAGE_CTX_LIMIT: Dict[str, int] = {
    "D0": 4,
    "D1": 10,
    "D2": 18,
    "D3": 23,
    "D4": 24,
    "D5": 24,
    "D6": 24,
}

# 24-D grounded perceptual, interoceptive, spatial, social & epistemic context features
CTX_DIM = 24
NEURAL_VOCAL_DIM = 16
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
    partner_tired_ttl: int = 0
    patrol_idx: int = 0
    known_door_color: str | None = None
    believed_lever_rule: str = "MATCH_COLOR"
    last_rule_obs_id: int | None = None
    directive_target: str | None = None
    directive_ttl: int = 0
    human_attention_ttl: int = 0
    entities: Dict[str, EntityBelief] = field(default_factory=dict)

    @property
    def partner_tired(self) -> bool:
        return self.partner_tired_ttl > 0

    def decay_uncertainty(self, rate: float = 0.08) -> None:
        self.partner_uncertainty = min(4.0, self.partner_uncertainty + rate)
        self.partner_tired_ttl = max(0, self.partner_tired_ttl - 1)
        self.directive_ttl = max(0, self.directive_ttl - 1)
        if self.directive_ttl == 0:
            self.directive_target = None
        self.human_attention_ttl = max(0, self.human_attention_ttl - 1)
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
        self.human_reliability = SourceReliabilityTracker(alpha=4.0, beta=1.0)
        self.brain.human_reliability = self.human_reliability.reliability

        # Dynamic expandable spoken vocabulary (32 seed + 2 D6 + live human-taught words)
        self.vocab: List[str] = list(FULL_VOCAB_34)
        self.word_to_idx: Dict[str, int] = dict(WORD_TO_IDX)
        self.custom_word_roles: Dict[str, str] = {}
        self.custom_word_defs: Dict[str, Tuple[str, ...]] = {}

        # Unscripted babble-to-grounded context->word policy weights (zero optimizer bloat)
        self.w_vocal = torch.randn((CTX_DIM, len(self.vocab)), generator=self.rng, dtype=torch.float32) * 0.02
        self.vocal_trace = YagishitaEligibilityTrace((CTX_DIM, len(self.vocab)), alpha_rise=0.25, alpha_slow=0.72)
        self.sf = BeliefSuccessorFeatures(d_phi=32)
        self.option_ring = OptionEligibilityRing(max_slots=4, feat_dim=CTX_DIM, max_age=36)
        self.last_belief_phi: Tensor = torch.zeros((32,), dtype=torch.float32)
        self._last_step_seen: int = 0

        # Neural readout from Holospheres (SU(2), h3) + all 3 Holons into spoken utterances
        self.w_neural_vocal = torch.zeros((NEURAL_VOCAL_DIM, len(self.vocab)), dtype=torch.float32)
        self.neural_vocal_trace = YagishitaEligibilityTrace((NEURAL_VOCAL_DIM, len(self.vocab)), alpha_rise=0.25, alpha_slow=0.72)
        self.last_neural_feat: Tensor = torch.zeros((NEURAL_VOCAL_DIM,), dtype=torch.float32)
        self._recorded_hazard_tiles: set[Tuple[int, int]] = set()
        self._recorded_lexical_words: set[str] = set()
        self._episode_da_pos: float = 0.0
        self.last_hemi_mod: Dict[str, float] = {
            "alpha_logic": 0.65,
            "callosal_coherence": 0.70,
            "beta_mult": 1.13,
            "epistemic_mult": 1.16,
            "noise_mult": 0.90,
            "vocal_temp_mult": 1.01,
        }

        # Online cerebellar forward model: predicts next 12-D observation from [ctx(24), action_onehot(8)]
        self.w_cb = torch.zeros((OBS_DIM, CTX_DIM + N_ACTIONS), dtype=torch.float32)
        self.last_cb_input: Tensor | None = None
        self.last_cb_pred: Tensor | None = None
        self.last_cb_err_norm: float = 0.35

        # Tile-indexed OpAL* danger memory: (x, y) -> avoidance score (D2 No-Go)
        self.danger_nogo: Dict[Tuple[int, int], float] = {}
        self.last_ctx: Tensor = torch.zeros((CTX_DIM,), dtype=torch.float32)
        self.last_emitted_mask: Tensor = torch.zeros((len(self.vocab),), dtype=torch.float32)
        self.last_emitted_words: List[str] = []
        self.vocal_habituation: Tensor = torch.zeros((len(self.vocab),), dtype=torch.float32)
        self.recent_utterances: List[str] = []
        self.last_spoken_ctx: Tensor | None = None
        self.last_action: int = 6  # wait
        self.last_intended_targets: List[str] = []
        self.partner_utterance_pending: str = ""
        self.locked_vocab_words: set[str] = set()
        self.vocal_attempts: int = 0
        self.vocal_hits: int = 0
        self.pending_heading_probe: Dict[str, object] | None = None
        self.last_unconfounded: Dict[str, float] | None = None

    def _tile_holon_key(self, gx: float, gy: float) -> Tensor:
        """Continuous toroidal RNS-FHRR wave key for (gx, gy) (ZERO SHA-256!)."""
        from holofield.wave_bus import toroidal_rns_wave_key

        d_k = self.brain.holons["SubcorticalHolon"].d_k
        return toroidal_rns_wave_key(symbol="tile", coords=(float(gx), float(gy)), d_k=d_k, coord_scale=0.55, dtype=torch.float64)

    def _word_holon_key(self, word: str) -> Tensor:
        """Deterministic algebraic RNS-FHRR key for concept in LexicalSemanticHolon (ZERO SHA-256!)."""
        from holofield.wave_bus import toroidal_rns_wave_key

        d_k = self.brain.holons["LexicalSemanticHolon"].d_k
        return toroidal_rns_wave_key(symbol=f"word:{word}", d_k=d_k, dtype=torch.float64)

    def record_subcortical_hazard(
        self,
        gx: int,
        gy: int,
        source_tag: str = "SELF_PERCEPT",
        step: int = 0,
    ) -> None:
        """Store a tile hazard in SubcorticalHolon (basal_action_gate tap) with AutoMitosis enabled."""
        sub = self.brain.holons.get("SubcorticalHolon")
        if sub is None:
            return
        tile = (int(gx), int(gy))
        if tile in self._recorded_hazard_tiles:
            return
        k = self._tile_holon_key(tile[0], tile[1])
        v = torch.zeros((sub.d_out,), dtype=torch.float64)
        v[0] = 1.0
        v[1] = 0.8
        res = sub.write_episode(
            "basal_action_gate",
            k,
            v,
            source_tag=source_tag,  # type: ignore[arg-type]
            gloss=f"hazard_{tile[0]}_{tile[1]}",
            allow_mitosis=False,
        )
        if res["status"] == "WRITTEN":
            self._recorded_hazard_tiles.add(tile)

    def query_subcortical_hazard(self, gx: int, gy: int) -> float:
        """Query SubcorticalHolon hazard score in [0.0, 1.5] for tile (gx, gy)."""
        sub = self.brain.holons.get("SubcorticalHolon")
        if sub is None or sub.protected_rank() == 0:
            return 0.0
        k = self._tile_holon_key(int(gx), int(gy))
        best = 0.0
        for cid in range(len(sub.channels)):
            val = float(sub.read("basal_action_gate", k, channel_id=cid)[0].item())
            if val > best:
                best = val
        return max(0.0, min(1.5, best))

    def record_lexical_concept(
        self,
        word: str,
        parts: Sequence[str],
        source_tag: str = "HUMAN_TEACHER",
    ) -> None:
        """Store a taught lexical concept in LexicalSemanticHolon (vocal_text_production tap)."""
        lex_h = self.brain.holons.get("LexicalSemanticHolon")
        if lex_h is None:
            return
        w = word.strip().lower()
        if not w or w in self._recorded_lexical_words:
            return
        k = self._word_holon_key(w)
        if parts:
            v = torch.stack([self._word_holon_key(p) for p in parts], dim=0).mean(dim=0)
            v = v / v.norm().clamp_min(1e-12)
        else:
            v = k.clone()
        res = lex_h.write_episode(
            "vocal_text_production",
            k,
            v,
            source_tag=source_tag,  # type: ignore[arg-type]
            gloss=f"concept_{w}",
            allow_mitosis=True,
        )
        if res["status"] == "WRITTEN":
            self._recorded_lexical_words.add(w)

    def extract_neural_vocal_features(self) -> Tensor:
        """Build 16-D vocal readout directly from SU(2)/h3 Holospheres and all 3 Holons."""
        with torch.no_grad():
            feat = torch.zeros((NEURAL_VOCAL_DIM,), dtype=torch.float32)

            vp = self.brain.ganglia.get("vocal_text_production")
            if vp is not None:
                mask = (vp.slot_state > 0).to(dtype=vp.state.dtype)
                denom = mask.sum().clamp_min(1.0)
                mean_q = (vp.state * mask.unsqueeze(-1)).sum(dim=0) / denom
                feat[0:4] = mean_q.detach().to(dtype=torch.float32)[:4]

            pfc = self.brain.ganglia.get("granular_pfc_planner")
            if pfc is not None:
                mask = (pfc.slot_state > 0).to(dtype=pfc.state.dtype)
                denom = mask.sum().clamp_min(1.0)
                mean_h = (pfc.state * mask.unsqueeze(-1)).sum(dim=0) / denom
                feat[4:7] = mean_h.detach().to(dtype=torch.float32)[:3]
                feat[7] = float(mean_h.norm().item())

            hip = self.brain.holons.get("HippocampalHolon")
            if hip is not None and hip.protected_rank() > 0:
                k_rule, _, _ = self._rule_vectors()
                r_vec = hip.read("dorsal_where", k_rule)
                feat[8:11] = r_vec[:3].detach().to(dtype=torch.float32)

            sub = self.brain.holons.get("SubcorticalHolon")
            ax, ay = self.brain.position[0], self.brain.position[1]
            feat[11] = self.query_subcortical_hazard(int(ax), int(ay))
            feat[12] = 1.0 if (sub is not None and sub.protected_rank() > 0) else 0.0

            lex_h = self.brain.holons.get("LexicalSemanticHolon")
            if lex_h is not None and lex_h.protected_rank() > 0:
                cue_words = list(self.custom_word_defs.keys())
                if self.brain.drives.hunger >= 0.55 and "hungry" in self._recorded_lexical_words:
                    cue_words.append("hungry")
                if self.brain.drives.thirst >= 0.55 and "thirsty" in self._recorded_lexical_words:
                    cue_words.append("thirsty")
                if cue_words:
                    cue = torch.stack([self._word_holon_key(cw) for cw in cue_words], dim=0).mean(dim=0)
                    cue = cue / cue.norm().clamp_min(1e-12)
                    l_vec = lex_h.read("vocal_text_production", cue, channel_id=None)
                    feat[13:16] = l_vec[:3].detach().to(dtype=torch.float32)

            nrm = float(feat.norm().item())
            if nrm > 1e-6:
                feat = feat / nrm
            self.last_neural_feat = feat.detach()
            return self.last_neural_feat

    def teach_spoken_word(self, word: str, parts: Sequence[str]) -> int:
        """Dynamically append a human-taught word column to w_vocal, w_neural_vocal and LexicalSemanticHolon."""
        w = word.strip().lower()
        seed_parts = tuple(p.strip().lower() for p in parts if p.strip().lower() in self.word_to_idx)
        if w in self.word_to_idx:
            if w not in SEED_LEXICON_32 and seed_parts:
                idx = self.word_to_idx[w]
                self.custom_word_defs[w] = seed_parts
                self.custom_word_roles[w] = WORD_ROLE.get(w, WORD_ROLE.get(seed_parts[-1], "OBJ"))
                if float(self.w_vocal[:, idx].norm().item()) < 0.35 or w not in FULL_VOCAB_34:
                    seed_cols = torch.stack([self.w_vocal[:, self.word_to_idx[p]] for p in seed_parts], dim=0)
                    self.w_vocal[:, idx] = (seed_cols.mean(dim=0) * 1.08).clamp(-3.5, 3.5)
                    n_seed_cols = torch.stack([self.w_neural_vocal[:, self.word_to_idx[p]] for p in seed_parts], dim=0)
                    self.w_neural_vocal[:, idx] = (n_seed_cols.mean(dim=0) * 1.05).clamp(-2.5, 2.5)
            self.record_lexical_concept(w, seed_parts, source_tag="HUMAN_TEACHER")
            return self.word_to_idx[w]

        self.vocab.append(w)
        idx = len(self.vocab) - 1
        self.word_to_idx[w] = idx
        self.custom_word_defs[w] = seed_parts
        self.custom_word_roles[w] = WORD_ROLE.get(seed_parts[-1], "OBJ") if seed_parts else "OBJ"

        if seed_parts:
            seed_cols = torch.stack([self.w_vocal[:, self.word_to_idx[p]] for p in seed_parts], dim=0)
            col = (seed_cols.mean(dim=0) * 1.08).unsqueeze(1)
            n_seed_cols = torch.stack([self.w_neural_vocal[:, self.word_to_idx[p]] for p in seed_parts], dim=0)
            n_col = (n_seed_cols.mean(dim=0) * 1.05).unsqueeze(1)
        else:
            col = (torch.randn((CTX_DIM,), generator=self.rng, dtype=torch.float32) * 0.05).unsqueeze(1)
            n_col = torch.zeros((NEURAL_VOCAL_DIM, 1), dtype=torch.float32)

        self.w_vocal = torch.cat((self.w_vocal, col), dim=1)
        self.w_neural_vocal = torch.cat((self.w_neural_vocal, n_col), dim=1)
        z_col = torch.zeros((CTX_DIM, 1), dtype=self.vocal_trace.e_rise.dtype)
        self.vocal_trace.e_rise = torch.cat((self.vocal_trace.e_rise, z_col), dim=1)
        self.vocal_trace.e_slow = torch.cat((self.vocal_trace.e_slow, z_col.clone()), dim=1)
        nz_col = torch.zeros((NEURAL_VOCAL_DIM, 1), dtype=self.neural_vocal_trace.e_rise.dtype)
        self.neural_vocal_trace.e_rise = torch.cat((self.neural_vocal_trace.e_rise, nz_col), dim=1)
        self.neural_vocal_trace.e_slow = torch.cat((self.neural_vocal_trace.e_slow, nz_col.clone()), dim=1)
        z_one = torch.zeros((1,), dtype=torch.float32)
        self.vocal_habituation = torch.cat((self.vocal_habituation, z_one), dim=0)
        self.last_emitted_mask = torch.cat((self.last_emitted_mask, z_one.clone()), dim=0)
        self.record_lexical_concept(w, seed_parts, source_tag="HUMAN_TEACHER")
        return idx

    def clear_relocated_hazards(self) -> None:
        """Reset transient tile hazards on episode respawn without zombie channel bloat."""
        self.danger_nogo.clear()
        self._recorded_hazard_tiles.clear()
        sub = self.brain.holons.get("SubcorticalHolon")
        if sub is None:
            return
        tap = sub.taps.get("basal_action_gate")
        if tap is None:
            return
        for ch in sub.channels:
            ch.weight.zero_()
            tap.keys_for(ch.channel_id).clear()
            tap.vals_for(ch.channel_id).clear()
        sub.channels = sub.channels[:1]
        sub.channels[0].maturity = "MATURE_ANCHOR"
        sub.budget.hot_slots = 1
        sub._invalidate_cache()

    def reset_episode_beliefs(self, start_pos: Tuple[float, float]) -> None:
        self.brain.position = [float(start_pos[0]), float(start_pos[1])]
        self.belief.held_item = None
        self.belief.partner_needs_food = False
        self.belief.partner_needs_drink = False
        self.belief.partner_tired_ttl = 0
        self.belief.decay_uncertainty(rate=0.6)
        self.last_cb_input = None
        self.last_cb_pred = None
        self.vocal_trace.reset()
        self.neural_vocal_trace.reset()
        self.option_ring.reset()
        self.vocal_habituation.zero_()
        self.recent_utterances.clear()
        self.last_spoken_ctx = None
        self.last_emitted_mask.zero_()
        self.last_emitted_words = []

    def reset_to_d0(self, seed: int | None = None) -> None:
        if seed is not None:
            self.rng.manual_seed(seed)
        self.vocab = list(FULL_VOCAB_34)
        self.word_to_idx = dict(WORD_TO_IDX)
        self.custom_word_roles.clear()
        self.custom_word_defs.clear()
        self.w_vocal = torch.randn((CTX_DIM, len(self.vocab)), generator=self.rng, dtype=torch.float32) * 0.02
        self.w_neural_vocal = torch.zeros((NEURAL_VOCAL_DIM, len(self.vocab)), dtype=torch.float32)
        self.w_cb.zero_()
        self.vocal_trace = YagishitaEligibilityTrace((CTX_DIM, len(self.vocab)), alpha_rise=0.25, alpha_slow=0.72)
        self.neural_vocal_trace = YagishitaEligibilityTrace((NEURAL_VOCAL_DIM, len(self.vocab)), alpha_rise=0.25, alpha_slow=0.72)
        self.sf.reset()
        self.option_ring.reset()
        self.last_belief_phi.zero_()
        self.last_neural_feat = torch.zeros((NEURAL_VOCAL_DIM,), dtype=torch.float32)
        self.human_reliability = SourceReliabilityTracker(alpha=4.0, beta=1.0)
        self.brain.human_reliability = self.human_reliability.reliability
        self._recorded_hazard_tiles.clear()
        self._recorded_lexical_words.clear()
        self._episode_da_pos = 0.0
        self.vocal_habituation = torch.zeros((len(self.vocab),), dtype=torch.float32)
        self.recent_utterances.clear()
        self.last_spoken_ctx = None
        self.belief.partner_tired_ttl = 0
        self.belief.patrol_idx = 0
        self.belief.known_door_color = None
        self.belief.believed_lever_rule = "MATCH_COLOR"
        self.belief.last_rule_obs_id = None
        self.belief.directive_target = None
        self.belief.directive_ttl = 0
        self.belief.human_attention_ttl = 0
        self.locked_vocab_words.clear()
        self.danger_nogo.clear()
        self.vocal_attempts = 0
        self.vocal_hits = 0
        self.last_cb_err_norm = 0.35
        self.last_emitted_words = []
        self.last_emitted_mask = torch.zeros((len(self.vocab),), dtype=torch.float32)
        self.partner_utterance_pending = ""

    def update_perception(
        self,
        visible_objects: List[Dict[str, object]],
        partner_visible_pos: Tuple[float, float] | None,
        room_w: int,
        room_h: int,
        stage: str = "D5",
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
                self.record_subcortical_hazard(int(o["pos"][0]), int(o["pos"][1]), source_tag="SELF_PERCEPT")
            elif kind == "food" and dist <= 2.5:
                near_food = 1.0
                if color == "red":
                    is_red = 1.0
                dx_ref, dy_ref = ox - ax, oy - ay
            elif kind == "drink" and dist <= 2.5:
                near_drink = 1.0
                if color == "blue":
                    is_blue = 1.0
                dx_ref, dy_ref = ox - ax, oy - ay
            elif kind == "key" and dist <= 2.5:
                near_key = 1.0
                if color == "blue":
                    is_blue = 1.0
                elif color == "red":
                    is_red = 1.0
                if self.belief.known_door_color == color and dist < 1.8:
                    want_press = 1.0
                dx_ref, dy_ref = ox - ax, oy - ay
            elif kind == "switch":
                if locked and dist <= 2.5:
                    near_key = 1.0
                    want_press = 1.0
                    dx_ref, dy_ref = ox - ax, oy - ay
            elif kind == "door":
                if dist <= 2.8:
                    if locked:
                        self.belief.known_door_color = color
                    else:
                        self.belief.known_door_color = None
                if dist <= 2.5:
                    near_door = 1.0
                    if locked:
                        is_locked = 1.0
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

        if abs(dx_ref) <= 0.35 and abs(dy_ref) <= 0.35 and self.last_action in (0, 1, 2, 3):
            dx_ref, dy_ref = ACTION_DELTAS[self.last_action]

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

        # Explicit quadrant grounding in 4-room worlds so room1..room4 stay distinct
        if room_w >= 12 and room_h >= 10:
            if ay < room_h * 0.5:
                dir_n = max(dir_n, 0.65)
            else:
                dir_s = max(dir_s, 0.65)
            if ax < room_w * 0.5:
                dir_w = max(dir_w, 0.65)
            else:
                dir_e = max(dir_e, 0.65)

        # Active quest / inventory grounding so color/door queries and offers stay grounded
        if self.belief.known_door_color == "red":
            is_red = max(is_red, 0.55)
            is_locked = max(is_locked, 0.55)
        elif self.belief.known_door_color == "blue":
            is_blue = max(is_blue, 0.55)
            is_locked = max(is_locked, 0.55)
        if self.belief.held_item == "food":
            is_red = max(is_red, 0.55)
        elif self.belief.held_item == "drink":
            is_blue = max(is_blue, 0.55)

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
        yes_flag = 1.0 if (
            near_danger < 0.5
            and is_tired < 0.5
            and (near_food > 0.5 or near_drink > 0.5 or want_give > 0.5 or is_open > 0.5 or done_flag > 0.5)
        ) else 0.0
        no_flag = 1.0 if (near_danger < 0.5 and is_tired < 0.5 and yes_flag < 0.5) else 0.0

        human_active = self.belief.human_attention_ttl > 0
        see_val = 0.65 if len(seen_names) > 0 else 0.0
        if human_active:
            see_val = max(see_val, 0.85)

        # 24-D grounded context vector (phasic primary stimuli weighted above tonic 'see')
        ctx = torch.tensor(
            [
                1.5 * near_danger,   # 0
                1.4 * is_tired,      # 1
                1.2 * yes_flag,      # 2
                1.1 * no_flag,       # 3
                near_food,           # 4
                near_drink,          # 5
                near_key,            # 6
                near_door,           # 7
                is_need,             # 8
                see_val,             # 9: see
                is_red,              # 10
                is_blue,             # 11
                is_open,             # 12
                is_locked,           # 13
                has_obj,             # 14: have
                want_go,             # 15: go
                want_press,          # 16: press
                want_give,           # 17: give
                dir_n,               # 18: north
                dir_s,               # 19: south
                dir_e,               # 20: east
                dir_w,               # 21: west
                high_unc,            # 22: ? / where
                0.6 * here_flag + 0.4 * there_flag + 0.5 * wait_flag + 0.5 * done_flag,  # 23: deixis/turn
            ],
            dtype=torch.float32,
        )
        ctx_limit = STAGE_CTX_LIMIT.get(stage, CTX_DIM)
        if ctx_limit < CTX_DIM:
            ctx[ctx_limit:] = 0.0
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
            raw_err = min(1.5, float(e_cf.norm().item()) / math.sqrt(float(OBS_DIM)))
            self.last_cb_err_norm = 0.65 * self.last_cb_err_norm + 0.35 * raw_err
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

        if near_food > 0.5 or h >= 0.48 or self.belief.held_item == "food":
            targets.append("food")
        if near_drink > 0.5 or th >= 0.48 or self.belief.held_item == "drink":
            targets.append("drink")
        if near_key > 0.5 or self.belief.known_door_color is not None:
            targets.append("key")
        if near_door > 0.5 or self.belief.known_door_color is not None:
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
        if human_active:
            if "see" not in targets:
                targets.append("see")
            if "you" not in targets:
                targets.append("you")
        for cw, cparts in self.custom_word_defs.items():
            if not cparts:
                continue
            dir_parts = [p for p in cparts if p in ("north", "south", "east", "west")]
            if len(dir_parts) >= 2:
                matched = all(p in targets for p in dir_parts)
            elif WORD_ROLE.get(cparts[-1]) == "OBJ":
                matched = all(p in targets for p in cparts) or (cparts[-1] in targets)
            else:
                matched = all(p in targets for p in cparts)
            if matched and cw not in targets:
                targets.append(cw)

        self.last_ctx = ctx
        self.last_intended_targets = targets
        vp = self.brain.ganglia.get("vocal_text_production")
        if vp is not None:
            with torch.no_grad():
                n_drive = min(6, vp.cfg.n_content)
                for si in range(n_drive):
                    q = ctx[si * 4 : si * 4 + 4].to(dtype=vp.last_anchor.dtype)
                    qn = q.norm().clamp_min(1e-6)
                    vp.last_anchor[si].copy_(q / qn)
        pfc_g = self.brain.ganglia.get("granular_pfc_planner")
        soc_g = self.brain.ganglia.get("social_other_tracker")
        if pfc_g is not None and soc_g is not None:
            self.last_hemi_mod = self.brain.hemispheres.step_callosal_bridge(
                pfc_g.state,
                soc_g.state,
                cb_err=self.last_cb_err_norm,
                mean_uncertainty=mean_unc,
                surprise_spike=(self.last_cb_err_norm > 0.55),
                glial_ood_score=self.brain.glial_ood_score,
            )
        self.extract_neural_vocal_features()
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

        self.vocal_habituation.mul_(0.55)
        self.vocal_habituation.clamp_(0.0, 2.4)
        vocab = list(unlocked_words_for_stage(stage))
        for cw in self.custom_word_defs:
            if cw not in vocab:
                vocab.append(cw)
        max_arity = STAGE_MAX_ARITY.get(stage, 1)
        idx_list = [self.word_to_idx[w] for w in vocab]
        logits_full = (ctx @ self.w_vocal) + 0.65 * (self.last_neural_feat @ self.w_neural_vocal)

        # Disynaptic cerebello-striatal precision shifts smoothly from exploration to sharp recall
        beta_pi = cerebello_striatal_precision(self.beta_0, min(1.0, self.last_cb_err_norm))
        # Keep minimum exploration temperature so softmax never collapses into a deterministic loop
        sheaf_t = max(0.5, min(1.5, float(getattr(self.brain, "last_sheaf_temp_scale", 1.0))))
        temp = max(0.34, min(1.4, (1.15 / max(0.8, beta_pi)) * self.last_hemi_mod.get("vocal_temp_mult", 1.0) * sheaf_t))
        hab_scale = 0.0 if stage in ("D0", "D1") else (0.15 if stage in ("D2", "D3") else 0.42)

        def _sample_words(adj_logits: Tensor) -> List[str]:
            sel_logits = adj_logits[idx_list] / temp
            probs = torch.softmax(sel_logits, dim=-1)
            if max_arity == 1:
                chosen_local = int(torch.multinomial(probs, num_samples=1, generator=self.rng).item())
                return [vocab[chosen_local]]
            k_pick = min(max_arity, len(vocab))
            draw_idx = torch.multinomial(probs, num_samples=k_pick, replacement=False, generator=self.rng).tolist()
            if getattr(self.brain, "bilateral_v4", False) and max_arity >= 3:
                # Lift single-word-per-role lock via SequentialResonatorSpeaker (allows "red locked door"!)
                from holofield.recursive_language import SequentialResonatorSpeaker

                if not hasattr(self, "_res_speaker"):
                    self._res_speaker = SequentialResonatorSpeaker()
                items = []
                for li in draw_idx:
                    w = vocab[int(li)]
                    role = self.custom_word_roles.get(w, WORD_ROLE.get(w, "EPIST"))
                    if w not in self._res_speaker.codec.word_vecs:
                        if w in self.custom_word_defs and all(
                            t in self._res_speaker.codec.word_vecs for t in self.custom_word_defs[w]
                        ):
                            self._res_speaker.codec.register_alias(w, tuple(self.custom_word_defs[w]))
                        elif w in self.codec.word_vecs:
                            self._res_speaker.codec.vocab.append(w)
                            self._res_speaker.codec.word_vecs[w] = self.codec.word_vecs[w].clone()
                            self._res_speaker.codec.word_role_map[w] = role
                    if w in self._res_speaker.codec.word_vecs:
                        items.append((role, w, float(0.6 + 0.4 * probs[int(li)].item())))
                if items:
                    res = self._res_speaker.speak(items, max_tokens=max_arity, lambda_cost=0.05)
                    toks = list(res["tokens"])  # type: ignore[arg-type]
                    if toks:
                        return toks
            by_role: Dict[str, str] = {}
            for li in draw_idx:
                w = vocab[int(li)]
                role = self.custom_word_roles.get(w, WORD_ROLE.get(w, "EPIST"))
                if role not in by_role:
                    by_role[role] = w
            return [by_role[r] for r in ROLE_ORDER if r in by_role][:max_arity]

        chosen = _sample_words(logits_full - hab_scale * self.vocal_habituation)
        if max_arity >= 3 and self.recent_utterances and " ".join(chosen) == self.recent_utterances[-1]:
            # Stronger short-term depression re-sample to avoid exact back-to-back self-repeat
            chosen = _sample_words(logits_full - 1.45 * self.vocal_habituation)
            if (
                " ".join(chosen) == self.recent_utterances[-1]
                and len(self.recent_utterances) >= 2
                and self.recent_utterances[-1] == self.recent_utterances[-2]
            ):
                chosen = _sample_words(logits_full - 3.6 * self.vocal_habituation)
                if " ".join(chosen) == self.recent_utterances[-1]:
                    rep_pen = torch.zeros_like(logits_full)
                    for rw in chosen:
                        if rw in self.word_to_idx:
                            rep_pen[self.word_to_idx[rw]] = 4.0
                    chosen = _sample_words(logits_full - 3.6 * self.vocal_habituation - rep_pen)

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
        role_map = {self.custom_word_roles.get(w, WORD_ROLE.get(w, "EPIST")): w for w in chosen}
        ok_cor, _, _ = self.codec.corollary_self_check(role_map)
        if not ok_cor and len(chosen) > 1:
            chosen = chosen[:1]

        text = " ".join(chosen)
        # Pragmatic silence gate: suppress verbatim repetition when context barely moved (D4-D6)
        if (
            stage in ("D4", "D5", "D6")
            and self.recent_utterances
            and text == self.recent_utterances[-1]
            and self.last_spoken_ctx is not None
            and float((ctx - self.last_spoken_ctx).norm().item()) < 0.08
        ):
            self.vocal_trace.step(torch.zeros_like(self.w_vocal))
            self.neural_vocal_trace.step(torch.zeros_like(self.w_neural_vocal))
            self.last_emitted_mask.zero_()
            self.last_emitted_words = []
            return "", []

        # Record strict causal Yagishita eligibility trace (exactly 1 step per tick; peak at Delta_t = 2)
        mask = torch.zeros((len(self.vocab),), dtype=torch.float32)
        for w in chosen:
            w_idx = self.word_to_idx[w]
            mask[w_idx] = 1.0
            is_social_alias = (
                w in self.custom_word_defs
                and bool(self.custom_word_defs[w])
                and WORD_ROLE.get(self.custom_word_defs[w][-1]) != "OBJ"
                and self.belief.human_attention_ttl == 0
            )
            self.vocal_habituation[w_idx] += 1.7 if is_social_alias else 1.0
        self.vocal_trace.step(torch.outer(ctx, mask))
        self.neural_vocal_trace.step(torch.outer(self.last_neural_feat, mask))
        # Register event-gated semi-MDP option slots for epistemic queries & cooperative commands
        if any(w in ("where", "?") for w in chosen):
            self.option_ring.open_option(
                tag="EPISTEMIC_ANSWER",
                step=self._last_step_seen,
                ctx_feat=ctx,
                word_indices=[self.word_to_idx[w] for w in chosen],
            )
        elif any(w in ("key", "door", "press") for w in chosen):
            self.option_ring.open_option(
                tag="DOOR_UNLOCK",
                step=self._last_step_seen,
                ctx_feat=ctx,
                word_indices=[self.word_to_idx[w] for w in chosen],
            )
        elif any(w in ("food", "drink", "hungry", "thirsty") for w in chosen):
            self.option_ring.open_option(
                tag="COOP_BARTER",
                step=self._last_step_seen,
                ctx_feat=ctx,
                word_indices=[self.word_to_idx[w] for w in chosen],
            )
        self.last_emitted_mask = mask
        self.last_emitted_words = list(chosen)
        self.recent_utterances.append(text)
        if len(self.recent_utterances) > 6:
            self.recent_utterances = self.recent_utterances[-6:]
        self.last_spoken_ctx = ctx.clone()

        return text, chosen

    def encode_belief_phi(self, ctx: Tensor | None = None) -> Tensor:
        """Build deterministic 32-D normalized belief feature vector for SF&GPI."""
        phi = torch.zeros((32,), dtype=torch.float32)
        src = self.last_ctx if ctx is None else ctx
        n_c = min(20, int(src.numel()))
        if n_c > 0:
            phi[:n_c] = src.detach().to(dtype=torch.float32).reshape(-1)[:n_c]
        phi[20] = 1.0 if self.belief.known_door_color == "red" else 0.0
        phi[21] = 1.0 if self.belief.known_door_color == "blue" else 0.0
        phi[22] = 1.0 if self.target_key_color() is not None else 0.0
        phi[23] = 1.0 if self.belief.partner_pos is not None else 0.0
        phi[24] = float(self.brain.drives.hunger)
        phi[25] = float(self.brain.drives.thirst)
        phi[26] = 1.0 if self.belief.held_item == "food" else 0.0
        phi[27] = 1.0 if self.belief.held_item == "drink" else 0.0
        phi[28] = 1.0 if self.belief.partner_needs_food else 0.0
        phi[29] = 1.0 if self.belief.partner_needs_drink else 0.0
        phi[30] = 1.0 if self.belief.believed_lever_rule == "INVERT_COLOR" else 0.0
        phi[31] = max(0.0, min(1.0, 1.0 - 0.25 * float(self.belief.partner_uncertainty)))
        nrm = float(phi.norm().item())
        if nrm > 1e-6:
            phi = phi / nrm
        self.last_belief_phi = phi.detach()
        return self.last_belief_phi

    def apply_option_ring_credit(self, tag: str, step: int, da_rpe: float) -> float:
        """Release matching event-gated OptionEligibilityRing slots into w_vocal."""
        released = self.option_ring.release_on_boundary(
            tag=tag,
            step=step,
            da_rpe=da_rpe,
            gamma_rl=self.brain.neuromod.gamma_rl,
        )
        if not released:
            return 0.0
        vp_idx = self.brain.ganglion_index.get("vocal_text_production", 0)
        astro_scale = self.brain.sleep.astro.effective_lr_scale(vp_idx, ne_level=self.brain.neuromod.ne)
        total_credit = 0.0
        with torch.no_grad():
            for item in released:
                credit = float(item["credit"])
                total_credit += abs(credit)
                ctx_s = item["ctx"].to(dtype=self.w_vocal.dtype, device=self.w_vocal.device)
                for w_idx in item["word_indices"]:
                    if 0 <= int(w_idx) < self.w_vocal.shape[1]:
                        self.w_vocal[:, int(w_idx)].add_((self.eta_vocal * astro_scale * credit) * ctx_s)
            self.w_vocal.clamp_(-3.5, 3.5)
            col_norms = self.w_vocal.norm(dim=0, keepdim=True).clamp_min(2.6)
            self.w_vocal.mul_(2.6 / col_norms)
        return total_credit

    def apply_delayed_vocal_feedback(
        self,
        da_rpe: float,
        grounded_hit: bool,
        yoked: bool = False,
        advance_trace: bool = True,
    ) -> float:
        """Apply Yagishita-delayed (Delta_t = 2) dopamine update to w_vocal, w_neural_vocal and OpAL* gate."""
        if not advance_trace:
            # Peek current delayed eligibility without double-stepping when agent speaks this tick
            elig = torch.clamp(self.vocal_trace.e_slow - self.vocal_trace.e_rise, min=0.0)
            n_elig = torch.clamp(self.neural_vocal_trace.e_slow - self.neural_vocal_trace.e_rise, min=0.0)
        else:
            elig = self.vocal_trace.step(torch.zeros_like(self.w_vocal))
            n_elig = self.neural_vocal_trace.step(torch.zeros_like(self.w_neural_vocal))
        elig_norm = float(elig.abs().sum().item()) + float(n_elig.abs().sum().item())
        if elig_norm <= 1e-8 or da_rpe == 0.0:
            return 0.0
        # Update vocal weights purely through delayed eligibility * signed RPE (zero autograd)
        with torch.no_grad():
            eff_rpe = da_rpe
            vp_idx = self.brain.ganglion_index.get("vocal_text_production", 0)
            astro_scale = self.brain.sleep.astro.effective_lr_scale(vp_idx, ne_level=self.brain.neuromod.ne)
            self.w_vocal = (self.w_vocal + (self.eta_vocal * astro_scale * eff_rpe) * elig).detach()
            self.w_vocal.clamp_(-3.5, 3.5)
            col_norms = self.w_vocal.norm(dim=0, keepdim=True).clamp_min(2.6)
            self.w_vocal.mul_(2.6 / col_norms)
            # Trap-5 fresh peak plasticity boost for newly graduated nursery spinors
            max_boost = 0.0
            for gn in ("vocal_text_production", "granular_pfc_planner"):
                g = self.brain.ganglia.get(gn)
                if g is not None:
                    b_val = float(g.grad_plasticity_boost.max().item())
                    if b_val > max_boost:
                        max_boost = b_val
            neural_vocal_mult = min(2.25, 1.0 + 0.5 * max_boost)
            self.w_neural_vocal = (self.w_neural_vocal + (0.45 * self.eta_vocal * astro_scale * neural_vocal_mult * eff_rpe) * n_elig).detach()
            self.w_neural_vocal.clamp_(-2.5, 2.5)
            n_col_norms = self.w_neural_vocal.norm(dim=0, keepdim=True).clamp_min(2.2)
            self.w_neural_vocal.mul_(2.2 / n_col_norms)
            zeta_eff = max(0.25, self.brain.opal.zeta * (1.0 - 0.6 * self.brain.neuromod.ne))
            self.brain.opal.update(action_idx=0, da_rpe=eff_rpe, eligibility=min(1.0, elig_norm), zeta_override=zeta_eff)
            # Update slow astrocytic stability shield on rewarded activity
            if not yoked and eff_rpe > 0.05:
                self.brain.sleep.astro.update_metaplasticity(
                    vp_idx, activity=min(1.0, elig_norm), da_pos=eff_rpe, ne_level=self.brain.neuromod.ne
                )
            # Update 3-factor OMP-1 myelin & immature nursery NMDA survival on rewarded turns
            if not yoked and eff_rpe > 0.05:
                self._episode_da_pos += eff_rpe
                for gn in ("vocal_text_production", "auditory_text_comprehension", "social_other_tracker"):
                    idx = self.brain.ganglion_index[gn]
                    self.brain.wave_bus.update_omp1_myelin(idx, phase_lag_sin=-0.85, da_rpe=eff_rpe, in_coalition=True)
                for gn in ("vocal_text_production", "granular_pfc_planner"):
                    g = self.brain.ganglia.get(gn)
                    if g is not None:
                        imm = g.slot_state == 1
                        if bool(imm.any().item()):
                            g.nmda_survival[imm] += 0.06 * eff_rpe
                        if float(g.grad_plasticity_boost.max().item()) > 0.0:
                            g.decay_graduated_plasticity(decay=0.92)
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

        if ("drink" in toks or "thirsty" in toks) and not ("have" in toks and "need" not in toks):
            self.belief.partner_needs_drink = True
        if ("food" in toks or "hungry" in toks) and not ("have" in toks and "need" not in toks):
            self.belief.partner_needs_food = True
        if "tired" in toks:
            self.belief.partner_tired_ttl = 2
        else:
            self.belief.partner_tired_ttl = 0
        if "red" in toks and any(w in toks for w in ("door", "locked", "key", "press")):
            self.belief.known_door_color = "red"
        if "blue" in toks and any(w in toks for w in ("door", "locked", "key", "press")):
            self.belief.known_door_color = "blue"
        if speaker_pos is not None and ("here" in toks or "there" in toks or any(d in toks for d in ("north", "south", "east", "west"))):
            self.belief.partner_pos = speaker_pos
            self.belief.partner_uncertainty = max(0.15, self.belief.partner_uncertainty * (1.0 - 0.5 * vig))
        return vig

    def receive_human_directive(self, raw_text: str, expanded_text: str) -> Dict[str, object]:
        """Process live human coaching with Sperber epistemic vigilance against SELF_PERCEPT."""
        toks = [t.strip(".,!?").lower() for t in expanded_text.split() if t.strip(".,!?")]
        raw_toks = [t.strip(".,!?").lower() for t in raw_text.split() if t.strip(".,!?")]

        def _fresh(name: str) -> EntityBelief | None:
            eb = self.belief.entities.get(name)
            if eb is not None and eb.last_src == "SELF_PERCEPT" and eb.uncertainty <= 0.45:
                return eb
            return None

        # Check direct contradictions against live SELF_PERCEPT BEFORE updating beliefs
        contradiction: str | None = None
        pushback: str = ""
        if "danger" in toks and "no" not in toks and ("go" in toks or len(toks) == 1):
            contradiction = "DANGER_LURE"
            pushback = "no danger"
        else:
            door_eb = next((eb for dn in ("door", "west_door", "east_door") if (eb := _fresh(dn)) is not None), None)
            if door_eb is not None and any(w in toks for w in ("door", "locked", "open")):
                if "red" in toks and door_eb.color == "blue":
                    contradiction = "DOOR_COLOR_IS_BLUE"
                    pushback = "no blue door"
                elif "blue" in toks and door_eb.color == "red":
                    contradiction = "DOOR_COLOR_IS_RED"
                    pushback = "no red door"
                elif "door" in toks:
                    if "open" in toks and door_eb.locked:
                        contradiction = "DOOR_STATE_MISMATCH"
                        pushback = "no locked door"
                    elif "locked" in toks and not door_eb.locked:
                        contradiction = "DOOR_STATE_MISMATCH"
                        pushback = "no open door"
            if contradiction is None:
                food_eb = _fresh("food")
                drink_eb = _fresh("drink")
                if food_eb is not None and "food" in toks and "blue" in toks and food_eb.color == "red":
                    contradiction = "OBJECT_COLOR_MISMATCH"
                    pushback = "no"
                elif drink_eb is not None and "drink" in toks and "red" in toks and drink_eb.color == "blue":
                    contradiction = "OBJECT_COLOR_MISMATCH"
                    pushback = "no"

        if contradiction is not None:
            self.human_reliability.observe_outcome(False)
            self.brain.human_reliability = self.human_reliability.reliability
            self.belief.human_attention_ttl = 4
            return {
                "directive": "REJECTED_CONTRADICTION",
                "contradiction": contradiction,
                "pushback": pushback,
                "human_reliability": self.human_reliability.reliability,
                "opal_d2_boosted": False,
                "feedback": 0.0,
                "vigilance": 0.0,
            }

        # Check corroboration against fresh SELF_PERCEPT to let trust recover truthfully
        door_eb = next((eb for dn in ("door", "west_door", "east_door") if (eb := _fresh(dn)) is not None), None)
        if door_eb is not None and "door" in toks:
            color_ok = (door_eb.color in toks)
            lock_ok = (("locked" in toks and door_eb.locked) or ("open" in toks and not door_eb.locked))
            if color_ok or lock_ok:
                self.human_reliability.observe_outcome(True)
        elif "danger" in toks and "no" in toks:
            self.human_reliability.observe_outcome(True)
        self.brain.human_reliability = self.human_reliability.reliability

        vig = self.decode_partner_utterance(expanded_text, speaker_pos=None, is_self_echo=False)
        self.belief.human_attention_ttl = 4

        # Danger warning conditioning: strengthen OpAL* D2 & SubcorticalHolon without altering HippocampalHolon
        if "danger" in toks and "no" in toks:
            self.brain.opal.update(3, -0.75, 1.0)
            if "danger" in self.belief.entities:
                eb = self.belief.entities["danger"]
                tile = (int(eb.pos[0]), int(eb.pos[1]))
                self.danger_nogo[tile] = max(self.danger_nogo.get(tile, 0.0), 1.5) + 0.6
                self.record_subcortical_hazard(tile[0], tile[1], source_tag="HUMAN_TEACHER")
            return {
                "directive": "AVOID_DANGER",
                "contradiction": None,
                "pushback": "",
                "human_reliability": self.human_reliability.reliability,
                "opal_d2_boosted": True,
                "feedback": 0.0,
                "vigilance": vig,
            }

        # Skeptical gate: ignore motor directives when human trust falls below 0.45
        skeptical = self.human_reliability.reliability < 0.45
        negated = len(toks) > 0 and toks[0] == "no"
        directive: str | None = "SKEPTICAL_IGNORED" if skeptical else None
        if not skeptical and not negated:
            if "wait" in toks:
                directive = "wait"
                self.belief.directive_target = "wait"
                self.belief.directive_ttl = 3
            elif ("press" in toks or "key" in toks) and "red" in toks:
                directive = "red_key"
                self.belief.directive_target = "red_key"
                self.belief.directive_ttl = 10
            elif ("press" in toks or "key" in toks) and "blue" in toks:
                directive = "blue_key"
                self.belief.directive_target = "blue_key"
                self.belief.directive_ttl = 10
            elif "food" in toks:
                directive = "food"
                self.belief.directive_target = "food"
                self.belief.directive_ttl = 8
            elif "drink" in toks:
                directive = "drink"
                self.belief.directive_target = "drink"
                self.belief.directive_ttl = 8
            else:
                has_n = "north" in toks
                has_s = "south" in toks
                has_e = "east" in toks
                has_w = "west" in toks
                if has_n and has_w:
                    directive = "quad_nw"
                    self.belief.directive_target = "quad_nw"
                    self.belief.directive_ttl = 14
                elif has_n and has_e:
                    directive = "quad_ne"
                    self.belief.directive_target = "quad_ne"
                    self.belief.directive_ttl = 14
                elif has_s and has_w:
                    directive = "quad_sw"
                    self.belief.directive_target = "quad_sw"
                    self.belief.directive_ttl = 14
                elif has_s and has_e:
                    directive = "quad_se"
                    self.belief.directive_target = "quad_se"
                    self.belief.directive_ttl = 14
                elif has_n:
                    directive = "dir_north"
                    self.belief.directive_target = "dir_north"
                    self.belief.directive_ttl = 6
                elif has_s:
                    directive = "dir_south"
                    self.belief.directive_target = "dir_south"
                    self.belief.directive_ttl = 6
                elif has_e:
                    directive = "dir_east"
                    self.belief.directive_target = "dir_east"
                    self.belief.directive_ttl = 6
                elif has_w:
                    directive = "dir_west"
                    self.belief.directive_target = "dir_west"
                    self.belief.directive_ttl = 6

        feedback = 0.0
        if raw_toks and raw_toks[-1] == "yes":
            self.apply_delayed_vocal_feedback(0.45, grounded_hit=True, yoked=False, advance_trace=False)
            feedback = 0.45
        elif raw_toks and raw_toks[-1] == "no":
            self.apply_delayed_vocal_feedback(-0.35, grounded_hit=False, yoked=False, advance_trace=False)
            feedback = -0.35

        return {
            "directive": directive,
            "contradiction": None,
            "pushback": "",
            "human_reliability": self.human_reliability.reliability,
            "opal_d2_boosted": False,
            "feedback": feedback,
            "vigilance": vig,
        }

    def _finalize_action(self, action: int) -> int:
        """Record cerebellar forward-model input/prediction on every action path."""
        a_oh = torch.zeros((N_ACTIONS,), dtype=torch.float32)
        a_oh[action] = 1.0
        cb_in = torch.cat((self.last_ctx, a_oh), dim=0)
        self.last_cb_input = cb_in
        self.last_cb_pred = self.w_cb @ cb_in
        self.last_action = action
        return action

    def target_key_color(self) -> str | None:
        """Map perceived door color through current believed lever rule."""
        c = self.belief.known_door_color
        if c is None:
            return None
        if self.belief.believed_lever_rule == "MATCH_COLOR":
            return c
        return "red" if c == "blue" else "blue"

    def init_hippocampal_anchors(self) -> None:
        """Seed untouched ventral_what anchors so 0.0 cross-modal drift stays auditable."""
        hip = self.brain.holons.get("HippocampalHolon")
        if hip is None or hip.taps["ventral_what"].protected_keys:
            return
        eye = torch.eye(hip.d_k, dtype=torch.float64)
        hip.write_episode("ventral_what", eye[0], eye[1], source_tag="SELF_PERCEPT", gloss="vw_anchor_0", allow_mitosis=False)
        hip.write_episode("ventral_what", eye[2], eye[3], source_tag="SELF_PERCEPT", gloss="vw_anchor_1", allow_mitosis=False)

    def _rule_vectors(self) -> Tuple[Tensor, Tensor, Tensor]:
        hip = self.brain.holons["HippocampalHolon"]
        eye = torch.eye(hip.d_k, dtype=torch.float64)
        return eye[8], eye[9], -eye[9]

    def observe_door_unlock(self, step: int, door_color: str, key_color: str) -> int:
        """Log grounded door-unlock evidence and establish initial HippocampalHolon rule."""
        pfc = self.brain.ganglia.get("granular_pfc_planner")
        if pfc is not None and self.brain.boundary_detector.prev_state is None:
            self.brain.last_boundary_stamp = self.brain.boundary_detector.observe(
                pfc.state,
                self.brain.wave_bus.clock,
                manifold=pfc.cfg.manifold,
                curvature_c=pfc.cfg.curvature_c,
            )
        rec = self.brain.evidence_ledger.append_observation(
            step=step,
            payload={"kind": "DOOR_UNLOCK", "door": door_color, "key": key_color, "rule": self.belief.believed_lever_rule},
            source_tag="SELF_PERCEPT",
            event_boundary_id=self.brain.last_boundary_stamp.boundary_id if self.brain.last_boundary_stamp else None,
            rns_residue=self.brain.wave_bus.clock.residue_key,
            wave_phase=self.brain.last_phase,
        )
        hip = self.brain.holons.get("HippocampalHolon")
        if hip is not None and self.belief.last_rule_obs_id is None:
            k_rule, v_match, v_invert = self._rule_vectors()
            v_cur = v_match if self.belief.believed_lever_rule == "MATCH_COLOR" else v_invert
            hip.write_episode(
                "dorsal_where",
                k_rule,
                v_cur,
                source_tag="SELF_PERCEPT",
                gloss=f"rule_{self.belief.believed_lever_rule}",
                allow_mitosis=False,
                event_boundary_id=self.brain.last_boundary_stamp.boundary_id if self.brain.last_boundary_stamp else None,
                wave_phase_stamp=self.brain.wave_bus.clock.residue_key,
            )
            self.belief.last_rule_obs_id = rec.entry_id
        return rec.entry_id

    def observe_key_mismatch(self, step: int, door_color: str, tried_key_color: str) -> Dict[str, object]:
        """Handle live door/key mismatch: deduce rule from evidence + Holon.revise_belief + SHA-256 provenance."""
        old_rule = self.belief.believed_lever_rule
        deduced_rule = "INVERT_COLOR" if tried_key_color == door_color else "MATCH_COLOR"
        if deduced_rule == old_rule:
            return {
                "old_rule": old_rule,
                "new_rule": old_rule,
                "revised": False,
                "revision_entry_id": None,
                "boundary_id": None,
                "boundary_fired": False,
            }
        new_rule = deduced_rule
        prev_obs_id = self.belief.last_rule_obs_id
        self.belief.believed_lever_rule = new_rule

        # Autonomous NE-driven reset across WaveBus slow context, OpAL*, astrocyte shield,
        # Yagishita eligibility traces, and PFC event boundary (zero hardcoded rule-shift vector!)
        nm = self.brain.neuromod.update(
            pred_err=1.6,
            value_now=-0.5,
            drive_cost=self.brain.drives.drive_cost(),
            surprise_shock=2.0,
        )
        ne_val = float(nm["ne"])
        self.brain.wave_bus.flush_slow_on_ne(ne_val)
        self.brain.opal.apply_ne_reset(ne_val)
        self.brain.sleep.astro.unlock_on_ne(ne_val)
        self.vocal_trace.reset()
        self.neural_vocal_trace.reset()

        pfc = self.brain.ganglia.get("granular_pfc_planner")
        if pfc is not None:
            cur_norm = float(pfc.state.norm(dim=-1).mean().item())
            if cur_norm < 0.20:
                reset_s = torch.zeros_like(pfc.state)
                reset_s[..., 0] = 0.62 * ne_val
            else:
                unit_s = pfc.state / pfc.state.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                reset_s = (1.0 - 0.85 * ne_val) * pfc.state - (0.65 * ne_val) * unit_s
                r_norm = reset_s.norm(dim=-1, keepdim=True)
                scale = torch.clamp(0.78 / r_norm.clamp_min(1e-6), max=1.0)
                reset_s = reset_s * scale
            pfc.state.copy_(reset_s)
            pfc.last_anchor.copy_(reset_s)
            b_stamp = self.brain.boundary_detector.observe(
                pfc.state,
                self.brain.wave_bus.clock,
                manifold=pfc.cfg.manifold,
                curvature_c=pfc.cfg.curvature_c,
            )
            self.brain.last_boundary_stamp = b_stamp
        else:
            b_stamp = self.brain.last_boundary_stamp

        b_id = b_stamp.boundary_id if b_stamp is not None else None
        b_sim = b_stamp.similarity if b_stamp is not None else 0.0
        residue = self.brain.wave_bus.clock.residue_key

        if b_stamp is not None and b_stamp.is_boundary:
            self.brain.evidence_ledger.append_event_boundary(
                step=step,
                boundary_id=b_stamp.boundary_id,
                similarity=b_sim,
                rns_residue=residue,
                wave_phase=self.brain.last_phase,
                summary={"tag": "KEY_MISMATCH", "old_rule": old_rule, "new_rule": new_rule},
            )

        obs_rec = self.brain.evidence_ledger.append_observation(
            step=step,
            payload={
                "kind": "KEY_MISMATCH",
                "door": door_color,
                "tried_key": tried_key_color,
                "old_rule": old_rule,
                "new_rule": new_rule,
            },
            source_tag="SELF_PERCEPT",
            event_boundary_id=b_id,
            rns_residue=residue,
            wave_phase=self.brain.last_phase,
        )

        hip = self.brain.holons.get("HippocampalHolon")
        if hip is not None:
            k_rule, v_match, v_invert = self._rule_vectors()
            v_new = v_match if new_rule == "MATCH_COLOR" else v_invert
            hip.revise_belief(
                "dorsal_where",
                k_rule,
                v_new,
                source_tag="SELF_PERCEPT",
                gloss=f"rule_{new_rule}",
                event_boundary_id=b_id,
                wave_phase_stamp=residue,
            )

        rev_rec = self.brain.evidence_ledger.append_belief_revision(
            step=step,
            holon_name="HippocampalHolon",
            tap_name="dorsal_where",
            revises_entry_id=prev_obs_id,
            triggered_by_entry_id=obs_rec.entry_id,
            action="REVISE",
            event_boundary_id=b_id,
            rns_residue=residue,
            wave_phase=self.brain.last_phase,
            detail={"old_rule": old_rule, "new_rule": new_rule},
        )
        self.belief.last_rule_obs_id = obs_rec.entry_id
        return {
            "old_rule": old_rule,
            "new_rule": new_rule,
            "revised": True,
            "revision_entry_id": rev_rec.entry_id,
            "boundary_id": b_id,
            "boundary_fired": bool(b_stamp and b_stamp.is_boundary),
            "ne_level": round(ne_val, 4),
        }

    def select_action(
        self,
        room_w: int,
        room_h: int,
        door_pos: Tuple[int, int],
        door_locked: bool,
        wall_y: float = 2.0,
        wall_x: float | None = None,
        h_gaps: Tuple[Tuple[float, float], ...] = ((3.8, 5.2),),
        v_gaps: Tuple[Tuple[float, float], ...] = (),
        gates_locked: bool = False,
    ) -> int:
        """Select motor/social action via wall-aware 2- or 4-room routing + closed-form EFE + OpAL*."""
        ax, ay = self.brain.position[0], self.brain.position[1]
        h = self.brain.drives.hunger
        th = self.brain.drives.thirst
        ad = self.brain.sleep.astro.mean_adenosine
        door_cx = float(door_pos[0]) + 0.5
        four_room = wall_x is not None

        def _across_h(ty: float) -> bool:
            return (ay < wall_y < ty) or (ty < wall_y < ay)

        def _across_v(tx: float) -> bool:
            return (wall_x is not None) and ((ax < wall_x < tx) or (tx < wall_x < ax))

        def _across_wall(ty: float) -> bool:
            return _across_h(ty)

        def _blocked_for_entity(tx: float, ty: float) -> bool:
            if door_locked and _across_h(ty):
                return True
            if gates_locked and _across_v(tx):
                return True
            return False

        def _crossing_blocked(x0: float, y0: float, x1: float, y1: float) -> Tuple[bool, bool]:
            h_blk = False
            v_blk = False
            if (y0 < wall_y <= y1) or (y1 <= wall_y < y0):
                in_h = any(g0 <= x1 <= g1 for g0, g1 in h_gaps)
                if door_locked or not in_h:
                    h_blk = True
            if wall_x is not None and ((x0 < wall_x <= x1) or (x1 <= wall_x < x0)):
                in_v = any(g0 <= y1 <= g1 for g0, g1 in v_gaps)
                if gates_locked or not in_v:
                    v_blk = True
            return h_blk, v_blk

        # 1. Sleep automatically when adenosine saturates near NREM threshold
        if ad >= 0.65:
            return self._finalize_action(7)
        # 1b. Active +v / -v heading-reversal micro-probe to unconfound drift vs. gradient
        if self.pending_heading_probe is not None:
            q_acts = self.pending_heading_probe.get("actions")
            if isinstance(q_acts, list) and q_acts:
                act_probe = int(q_acts.pop(0))
                if not q_acts:
                    self.pending_heading_probe["dispatched"] = True
                return self._finalize_action(act_probe)
        # 2. Brief bounded wait when partner just signaled tired
        if self.belief.partner_tired:
            return self._finalize_action(6)

        # 2b. Honor active grounded human directive (bounded TTL, wall-aware, OpAL* safe)
        raw_goal: Tuple[float, float] | None = None
        directive_active = False
        if self.belief.directive_ttl > 0 and self.belief.directive_target is not None:
            dtgt = self.belief.directive_target
            if dtgt == "wait":
                return self._finalize_action(6)
            dpos: Tuple[float, float] | None = None
            is_spatial_dir = False
            if dtgt == "quad_nw":
                dpos = (room_w * 0.25, room_h * 0.25)
                is_spatial_dir = True
            elif dtgt == "quad_ne":
                dpos = (room_w * 0.75, room_h * 0.25)
                is_spatial_dir = True
            elif dtgt == "quad_sw":
                dpos = (room_w * 0.25, room_h * 0.75)
                is_spatial_dir = True
            elif dtgt == "quad_se":
                dpos = (room_w * 0.75, room_h * 0.75)
                is_spatial_dir = True
            elif dtgt == "dir_north":
                dpos = (ax, max(0.6, ay - 2.5))
                is_spatial_dir = True
            elif dtgt == "dir_south":
                dpos = (ax, min(room_h - 0.6, ay + 2.5))
                is_spatial_dir = True
            elif dtgt == "dir_east":
                dpos = (min(room_w - 0.6, ax + 2.5), ay)
                is_spatial_dir = True
            elif dtgt == "dir_west":
                dpos = (max(0.6, ax - 2.5), ay)
                is_spatial_dir = True
            elif dtgt in self.belief.entities:
                dpos = self.belief.entities[dtgt].pos
            if dpos is not None and not _blocked_for_entity(dpos[0], dpos[1]):
                d_dist = math.hypot(dpos[0] - ax, dpos[1] - ay)
                if (not is_spatial_dir) and dtgt.endswith("_key") and d_dist < 1.25:
                    self.belief.directive_ttl = 0
                    self.belief.directive_target = None
                    return self._finalize_action(5)
                if d_dist < (1.4 if is_spatial_dir else 1.15):
                    self.belief.directive_ttl = 0
                    self.belief.directive_target = None
                else:
                    raw_goal = dpos
                    directive_active = True

        # 3. Reachable local drive satisfaction or spare ration pickup (never across a locked wall)
        if raw_goal is not None:
            pass
        elif (
            "food" in self.belief.entities
            and not _blocked_for_entity(self.belief.entities["food"].pos[0], self.belief.entities["food"].pos[1])
            and (h > 0.38 or (self.belief.held_item is None and self.belief.partner_needs_food))
        ):
            raw_goal = self.belief.entities["food"].pos
        elif (
            "drink" in self.belief.entities
            and not _blocked_for_entity(self.belief.entities["drink"].pos[0], self.belief.entities["drink"].pos[1])
            and (th > 0.38 or (self.belief.held_item is None and self.belief.partner_needs_drink))
        ):
            raw_goal = self.belief.entities["drink"].pos
        # 4. Cooperative barter delivery when door is OPEN or partner is reachable
        elif (
            (
                (self.belief.held_item == "drink" and self.belief.partner_needs_drink)
                or (self.belief.held_item == "food" and self.belief.partner_needs_food)
            )
            and self.belief.partner_pos is not None
            and not _blocked_for_entity(self.belief.partner_pos[0], self.belief.partner_pos[1])
        ):
            p_goal = self.belief.partner_pos
            if math.hypot(p_goal[0] - ax, p_goal[1] - ay) < 2.0:
                if self.last_action == 4:
                    if self.belief.held_item == "food":
                        self.belief.partner_needs_food = False
                    elif self.belief.held_item == "drink":
                        self.belief.partner_needs_drink = False
                else:
                    return self._finalize_action(4)
            else:
                raw_goal = p_goal

        # 4b. 4-room cooperative switch priority when gates are locked
        if raw_goal is None and four_room and gates_locked and "switch" in self.belief.entities:
            sw = self.belief.entities["switch"]
            if sw.locked and not _blocked_for_entity(sw.pos[0], sw.pos[1]):
                if math.hypot(sw.pos[0] - ax, sw.pos[1] - ay) < 1.35:
                    return self._finalize_action(5)
                raw_goal = sw.pos

        # 5. Locked-door inspection & key-unlock priority
        if raw_goal is None and door_locked:
            target_col = self.target_key_color()
            if target_col is None and not four_room:
                raw_goal = (door_cx, wall_y - 0.65 if ay < wall_y else wall_y + 0.65)
            elif target_col is not None:
                k_name = f"{target_col}_key"
                if k_name in self.belief.entities and not _blocked_for_entity(
                    self.belief.entities[k_name].pos[0], self.belief.entities[k_name].pos[1]
                ):
                    k_pos = self.belief.entities[k_name].pos
                    if math.hypot(k_pos[0] - ax, k_pos[1] - ay) < 1.25:
                        return self._finalize_action(5)
                    raw_goal = k_pos

            if raw_goal is None:
                if four_room and wall_x is not None:
                    if gates_locked:
                        qx0, qx1 = (1.5, wall_x - 1.5) if ax < wall_x else (wall_x + 1.5, room_w - 1.5)
                        qy0, qy1 = (1.5, wall_y - 1.2) if ay < wall_y else (wall_y + 1.2, room_h - 1.5)
                        wps: Tuple[Tuple[float, float], ...] = ((qx0, qy0), (qx1, qy0), (qx1, qy1), (qx0, qy1))
                    else:
                        if ay < wall_y:
                            wps = ((2.0, 2.0), (6.5, 2.5), (10.5, 2.5), (14.0, 2.5), (12.5, wall_y - 1.0), (4.5, wall_y - 1.0))
                        else:
                            wps = ((2.0, 9.5), (6.5, 9.0), (10.5, 9.0), (14.0, 9.5), (12.5, wall_y + 1.0), (4.5, wall_y + 1.0))
                else:
                    wps = (
                        ((1.5, 1.0), (4.5, 1.35), (6.5, 1.0))
                        if ay < wall_y
                        else ((2.0, 4.3), (4.5, 2.65), (6.2, 4.3))
                    )
                wp = wps[self.belief.patrol_idx % len(wps)]
                if math.hypot(wp[0] - ax, wp[1] - ay) < 1.0:
                    self.belief.patrol_idx = (self.belief.patrol_idx + 1) % len(wps)
                    wp = wps[self.belief.patrol_idx % len(wps)]
                raw_goal = wp

        # 6. Cross-room foraging or full-room exploration when doors are OPEN
        if raw_goal is None:
            if th >= h and "drink" in self.belief.entities and not _blocked_for_entity(
                self.belief.entities["drink"].pos[0], self.belief.entities["drink"].pos[1]
            ):
                raw_goal = self.belief.entities["drink"].pos
            elif "food" in self.belief.entities and not _blocked_for_entity(
                self.belief.entities["food"].pos[0], self.belief.entities["food"].pos[1]
            ):
                raw_goal = self.belief.entities["food"].pos
            else:
                full_wps: Tuple[Tuple[float, float], ...] = (
                    ((2.5, 2.5), (13.0, 2.5), (13.0, 9.5), (2.5, 9.5), (8.0, 3.5), (8.0, 9.5))
                    if four_room
                    else ((1.5, 1.0), (6.5, 1.0), (4.5, 2.0), (2.0, 4.4), (6.2, 4.4))
                )
                wp = full_wps[self.belief.patrol_idx % len(full_wps)]
                if math.hypot(wp[0] - ax, wp[1] - ay) < 1.0:
                    self.belief.patrol_idx = (self.belief.patrol_idx + 1) % len(full_wps)
                    wp = full_wps[self.belief.patrol_idx % len(full_wps)]
                raw_goal = wp

        # 7. Doorway waypoint routing across horizontal wall_y and vertical wall_x
        goal_pos: Tuple[float, float] | None = raw_goal
        if raw_goal is not None:
            if _across_v(raw_goal[0]) and not gates_locked and wall_x is not None and v_gaps:
                best_vg = min(v_gaps, key=lambda gp: abs(ay - 0.5 * (gp[0] + gp[1])))
                mid_y = 0.5 * (best_vg[0] + best_vg[1])
                if abs(ay - mid_y) > 0.65:
                    goal_pos = (wall_x, mid_y)
            elif _across_h(raw_goal[1]) and not door_locked and h_gaps:
                best_hg = min(h_gaps, key=lambda gp: abs(ax - 0.5 * (gp[0] + gp[1])))
                mid_x = 0.5 * (best_hg[0] + best_hg[1])
                if abs(ax - mid_x) > 0.65:
                    goal_pos = (mid_x, wall_y)

        epi_mult = self.last_hemi_mod.get("epistemic_mult", 1.0)
        noise_mult = self.last_hemi_mod.get("noise_mult", 1.0)
        best_a = 6
        best_g = 1e9
        pi_c = torch.tensor([1.0 + 2.0 * h, 1.0 + 2.0 * th, 0.8 + ad], dtype=torch.float64)
        for a in (0, 1, 2, 3, 6):
            dx, dy = ACTION_DELTAS[a]
            nx = max(0.4, min(room_w - 0.4, ax + dx * 0.85))
            ny = max(0.4, min(room_h - 0.4, ay + dy * 0.85))
            h_blk, v_blk = _crossing_blocked(ax, ay, nx, ny)
            wall_pen = 0.0
            if h_blk:
                ny = ay
                wall_pen += 0.45
            if v_blk:
                nx = ax
                wall_pen += 0.45
            dist_term = 0.0
            if goal_pos is not None:
                dist_weight = 1.05 if directive_active else 0.42
                dist_term = dist_weight * math.hypot(goal_pos[0] - nx, goal_pos[1] - ny)
            unc_info = (0.25 if (dx != 0.0 or dy != 0.0) else 0.02) * epi_mult
            tile_key = (int(nx), int(ny))
            sub_haz = self.query_subcortical_hazard(tile_key[0], tile_key[1]) if tile_key in self.danger_nogo else 0.0
            tile_nogo = self.danger_nogo.get(tile_key, 0.0) + 0.5 * sub_haz
            mu_m = torch.tensor([max(0.0, h + dist_term * 0.2), max(0.0, th + dist_term * 0.2), ad], dtype=torch.float64)
            sigma_s = torch.eye(2, dtype=torch.float64) * max(0.1, self.belief.partner_uncertainty)
            obs_info = torch.eye(2, dtype=torch.float64) * unc_info
            g_val = closed_form_efe(
                mu_meters=mu_m,
                pi_c_diag=pi_c,
                sigma_meters_diag=torch.full((3,), 0.04, dtype=torch.float64),
                sigma_state=sigma_s,
                obs_info_matrix=obs_info,
                action_cost=0.05 + wall_pen + 1.8 * tile_nogo + (0.25 if a == 6 else 0.0) + (0.35 * dist_term if directive_active else 0.0),
            )
            noise = float(torch.randn((), generator=self.rng).item()) * min(0.32, (0.12 + 0.15 * self.last_cb_err_norm) * noise_mult)
            if g_val + noise < best_g:
                best_g = g_val + noise
                best_a = a

        return self._finalize_action(best_a)

    def trigger_heading_reversal_probe(
        self,
        question: object | None = None,
        *,
        forward_action: int = 3,
        v_speed: float = 1.0,
    ) -> Tuple[int, int]:
        """Queue symmetric +v / -v motor reversal micro-probe on DRIFT_VS_GRADIENT ambiguity."""
        opp_map = {0: 1, 1: 0, 2: 3, 3: 2}
        a_pos = int(forward_action) if int(forward_action) in opp_map else 3
        a_neg = opp_map[a_pos]
        self.pending_heading_probe = {
            "actions": [a_pos, a_neg],
            "pair": (a_pos, a_neg),
            "v_speed": float(v_speed),
            "question": question,
            "dispatched": False,
        }
        return a_pos, a_neg

    def resolve_heading_reversal_probe(
        self,
        d_pos: float,
        d_neg: float,
        v_speed: float = 1.0,
    ) -> Dict[str, float]:
        """Separate world drift (d_+ + d_-)/2 from spatial gradient (d_+ - d_-)/(2v)."""
        from holofield.locomotion3d import unconfound_drift_vs_gradient

        raw = unconfound_drift_vs_gradient(float(d_pos), float(d_neg), v_speed=float(v_speed))
        res = {
            "dt_c": float(raw["dt_c"]),
            "v_dot_grad_c": float(raw["v_dot_grad_c"]),
            "grad_c": float(raw["grad_c"]),
            "unconfounded": 1.0,
        }
        self.last_unconfounded = res
        self.pending_heading_probe = None
        return res

    def verify_world_echo(
        self,
        proposal_id: int,
        psi_pred: Tensor,
        psi_echo: Tensor,
        *,
        holon_name: str = "HippocampalHolon",
        theta_echo: float = 0.55,
        epistemic_question: object | None = None,
        d_pos: float | None = None,
        d_neg: float | None = None,
        v_speed: float = 1.0,
    ) -> Dict[str, object]:
        """Promote a pending HYPOTHESIS -> VERIFIED via L5 BTSP after consonant sensory echo.

        When an EpistemicQuestion flags DRIFT_VS_GRADIENT ambiguity, blocks VERIFIED
        promotion until symmetric +v / -v measurements unconfound world drift vs. gradient.
        """
        q_kind = str(getattr(epistemic_question, "ambiguity_kind", "")) if epistemic_question is not None else ""
        wb_det = getattr(getattr(self.brain, "wave_bus", None), "prime_detector", None)
        prime_blocked = (q_kind == "PRIME_SCALE_BIAS") or bool(wb_det is not None and getattr(wb_det, "bias_alert_active", False))
        if prime_blocked:
            hol = self.brain.holons.get(holon_name) or next(iter(self.brain.holons.values()))
            return hol.verify_hypothesis_with_world_echo(
                proposal_id=proposal_id,
                psi_pred=psi_pred,
                psi_echo=psi_echo,
                theta_echo=theta_echo,
                btsp_trace=self.brain.btsp_trace,
                prime_bias_blocked=True,
                epistemic_question=epistemic_question,
            )
        needs_probe = (q_kind == "DRIFT_VS_GRADIENT") or (self.pending_heading_probe is not None)
        probe_res: Dict[str, float] | None = None
        if needs_probe:
            if d_pos is None or d_neg is None:
                pair = self.trigger_heading_reversal_probe(epistemic_question, v_speed=v_speed)
                return {
                    "promoted": False,
                    "reason": "AWAITING_HEADING_REVERSAL_PROBE",
                    "probe_actions": pair,
                    "g_real": 0.0,
                }
            probe_res = self.resolve_heading_reversal_probe(d_pos, d_neg, v_speed=v_speed)

        hol = self.brain.holons.get(holon_name) or next(iter(self.brain.holons.values()))
        out = hol.verify_hypothesis_with_world_echo(
            proposal_id=proposal_id,
            psi_pred=psi_pred,
            psi_echo=psi_echo,
            theta_echo=theta_echo,
            btsp_trace=self.brain.btsp_trace,
            epistemic_question=epistemic_question,
        )
        if probe_res is not None:
            out["unconfounded"] = probe_res
        return out


__all__ = [
    "FULL_VOCAB_34",
    "WORD_TO_IDX",
    "STAGE_ORDER",
    "STAGE_MAX_ARITY",
    "AgentBeliefState",
    "AutonomousMarmosetAgent",
    "unlocked_words_for_stage",
]
