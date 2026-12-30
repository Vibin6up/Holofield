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
"""Phase 1 Dual-Marmoset Virtual World: unscripted D0 -> D6 learning & scripted verification.

Default mode ("autonomous") runs two independent Layer 2 CommunicatingMarmoset brains
learning plain UTF-8 Micro-English from babble via:
  - Yagishita delayed eligibility (Delta_t = 2) * VTA/Oxytocin dopamine RPE
  - Online cerebellar forward predictor (e_CF) + closed-form continuous EFE
  - OpAL* D1/D2 danger avoidance + 3-factor OMP-1 myelination + NREM-SHY AlphaEdit
  - Explicit control_mode in {"contingent", "yoked", "mute"} for causal falsification.
"""

from __future__ import annotations

import math
import os
import re
import resource
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Literal, Sequence, Tuple


def _process_rss_mib() -> float:
    """Return current process resident set size (MiB) via /proc/self/statm with rusage fallback."""
    try:
        with open("/proc/self/statm", "r", encoding="utf-8") as fh:
            rss_pages = int(fh.read().split()[1])
        return (rss_pages * os.sysconf("SC_PAGE_SIZE")) / (1024.0 * 1024.0)
    except Exception:
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

import torch

from holofield import SplitStreamRNG
from holofield.checkpoint import load_world_checkpoint, save_world_checkpoint
from holofield.connectome import MarmosetBrain
from holofield.developmental_agent import (
    ACTION_DELTAS,
    STAGE_ORDER,
    AutonomousMarmosetAgent,
)
from holofield.evidence_ledger import EvidenceLedger
from holofield.grounded_language import (
    GroundedGHRRCodec,
    HumanTranscriptJudge,
    LexicalAnchorMemory,
    SharedTextChannel,
    SourceReliabilityTracker,
    deictic_holonomy_swap,
    rsa_select_utterance,
)
from holofield.growth import (
    CriticalPeriodController,
    birth_dual_gradmax_spinor,
    build_error_g_aux,
    graduate_or_prune_immature_spinors,
    prune_idle_mature_spinors,
    srigl_rem_triage,
)
from holofield.llm_bridge import LLMBridgeConfig, QwenHolofieldBridge
from holofield.verify import SheafEpistemicArbitrator
from holofield.vision import render_binocular_eye_views
from holofield.neuromodulation import compute_vta_rpe
from holofield.neuromodulation import compute_vta_rpe, tashiro_rem_survival
from holofield.sleep_controller import EpisodicTransition

WorldMode = Literal["autonomous", "scripted"]
ControlMode = Literal["contingent", "yoked", "mute"]
WorldLayout = Literal["2room", "4room"]


@dataclass
class WorldObject:
    name: str
    color: str
    pos: Tuple[int, int]
    kind: str  # "food", "drink", "key", "door", "gate", "switch", "danger"
    locked: bool = False


class DualMarmosetWorld:
    """Seeded 2D occluded room running unscripted D0 -> D6 learning (or scripted verification)."""

    def __init__(
        self,
        width: int = 8,
        height: int = 6,
        seed: int = 20261227,
        mode: WorldMode = "autonomous",
        control_mode: ControlMode = "contingent",
        stage: str | None = None,
        checkpoint_dir: str | Path | None = None,
        enable_rule_flips: bool = False,
        pragmatic_only: bool = False,
        layout: WorldLayout | None = None,
        llm_config: LLMBridgeConfig | None = None,
        brain_layer: int = 3,
        pixel_only: bool = False,
        bilateral_v4: bool = True,
    ) -> None:
        self.pixel_only: bool = bool(pixel_only)
        self.bilateral_v4: bool = bool(bilateral_v4)
        self._explicit_layout: WorldLayout | None = layout
        self.layout: WorldLayout = layout if layout in ("2room", "4room") else "2room"
        if self.layout == "4room":
            self.width = 16
            self.height = 12
            self.wall_y = 6.0
            self.wall_x: float | None = 8.0
            self.h_gaps: Tuple[Tuple[float, float], ...] = ((3.8, 5.2), (11.8, 13.2))
            self.v_gaps: Tuple[Tuple[float, float], ...] = ((2.8, 4.2), (8.8, 10.2))
            self.gates_locked: bool = True
        else:
            self.width = width
            self.height = height
            self.wall_y = 2.0
            self.wall_x = None
            self.h_gaps = ((3.8, 5.2),)
            self.v_gaps = ()
            self.gates_locked = False
        self.seed = seed
        self.mode: WorldMode = mode
        self.control_mode: ControlMode = control_mode
        self.stage: str = stage if stage is not None else ("D0" if mode == "autonomous" else "D5")
        self.rng = SplitStreamRNG(seed=seed)

        self.brain_a = MarmosetBrain(
            name="Marmoset-A", layer=brain_layer, seed=self.rng.subseed("agent_a"), bilateral_v4=self.bilateral_v4
        )
        self.brain_b = MarmosetBrain(
            name="Marmoset-B", layer=brain_layer, seed=self.rng.subseed("agent_b"), bilateral_v4=self.bilateral_v4
        )
        self.brain_a.position = [2.5, 2.5] if self.layout == "4room" else [1.5, 1.0]
        self.brain_b.position = [12.5, 9.5] if self.layout == "4room" else [6.0, 4.0]
        self.brain_a.drives.hunger = 0.25
        self.brain_a.drives.thirst = 0.68
        self.brain_b.drives.hunger = 0.68
        self.brain_b.drives.thirst = 0.22

        self.codec = GroundedGHRRCodec(n_blocks=512, seed=seed)
        self.channel = SharedTextChannel()
        self.judge = HumanTranscriptJudge()
        self.cp_ctrl = CriticalPeriodController(surprise_eps=0.15, required_stable_cycles=2)
        self.lex_a = LexicalAnchorMemory(d_k=64, seed=self.rng.subseed("agent_a"))
        self.lex_b = LexicalAnchorMemory(d_k=64, seed=self.rng.subseed("agent_b"))
        self.rel_a = SourceReliabilityTracker()
        self.rel_b = SourceReliabilityTracker()

        self.agent_a = AutonomousMarmosetAgent(
            brain=self.brain_a, codec=self.codec, lexicon=self.lex_a, seed=self.rng.subseed("agent_a")
        )
        self.agent_b = AutonomousMarmosetAgent(
            brain=self.brain_b, codec=self.codec, lexicon=self.lex_b, seed=self.rng.subseed("agent_b")
        )

        # Randomized door key color (red or blue)
        self.required_key_color = "blue" if (self.rng.py("env").random() < 0.5) else "red"
        self.door_pos: Tuple[int, int] = (4, 6) if self.layout == "4room" else (4, 2)
        self.objects: List[WorldObject] = self._build_objects()

        self.step_num: int = 0
        self.taught_d6: bool = False
        self.history: List[Dict[str, object]] = []
        self.dialogue_log: List[Dict[str, object]] = []
        self.milestones: List[Dict[str, object]] = []

        # Autonomous causal feedback queue (delivers outcome at exact Delta_t = 2)
        self._pending_feedback: List[Dict[str, object]] = []
        self._yoked_reward_ring: List[float] = [0.65, -0.55, 0.45, -0.60, 0.50, -0.45, 0.30, -0.50]
        self._stage_hits: List[int] = []
        self._total_hits: int = 0
        self._total_attempts: int = 0
        self.barter_count: int = 0
        self.doors_opened: int = 0
        self._ticks_open: int = 0
        self.lever_rule: Literal["MATCH_COLOR", "INVERT_COLOR"] = "MATCH_COLOR"
        self.enable_rule_flips: bool = bool(enable_rule_flips)
        self.rule_revisions: int = 0
        self.sleep_cycles: int = 0
        self.checkpoint_count: int = 0
        self._last_auto_ckpt_step: int = -10_000
        self._last_revision_entry_a: int | None = None
        self._last_revision_entry_b: int | None = None
        self.custom_aliases: Dict[str, str] = {}
        self.custom_words_spoken: int = 0
        self._announced_custom_words: set[Tuple[str, str]] = set()
        self.pragmatic_only: bool = bool(pragmatic_only)
        self.pragmatic_rewards: int = 0
        self.neurogenesis_graduated: int = 0
        self.neurogenesis_pruned: int = 0
        self.contradictions_caught: int = 0
        self.switches_activated: int = 0
        self._ticks_since_progress: int = 0
        self.llm_bridge = QwenHolofieldBridge(llm_config)
        self._sheaf = SheafEpistemicArbitrator()
        self._last_sleep_vocal: Dict[str, torch.Tensor] = {}
        self.checkpoint_dir: Path | None = Path(checkpoint_dir) if checkpoint_dir is not None else None

        self.agent_a.init_hippocampal_anchors()
        self.agent_b.init_hippocampal_anchors()

        if self.checkpoint_dir is not None:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            self.brain_a.evidence_ledger = EvidenceLedger(path=self.checkpoint_dir / "evidence_a.jsonl")
            self.brain_b.evidence_ledger = EvidenceLedger(path=self.checkpoint_dir / "evidence_b.jsonl")
            ckpt_file = self.checkpoint_dir / "checkpoint.json"
            if ckpt_file.exists():
                load_world_checkpoint(self, ckpt_file)
                if self._explicit_layout is not None and self.layout != self._explicit_layout:
                    self.switch_layout(self._explicit_layout)

    @property
    def effective_required_key_color(self) -> str:
        if self.lever_rule == "MATCH_COLOR":
            return self.required_key_color
        return "red" if self.required_key_color == "blue" else "blue"

    def flip_lever_rule(self) -> str:
        """Toggle the world's door-key puzzle rule (MATCH_COLOR <-> INVERT_COLOR)."""
        self.lever_rule = "INVERT_COLOR" if self.lever_rule == "MATCH_COLOR" else "MATCH_COLOR"
        self.milestones.append({"step": self.step_num, "text": f"RULE FLIPPED -> {self.lever_rule}"})
        if len(self.milestones) > 100:
            self.milestones = self.milestones[-100:]
        return self.lever_rule

    def save_checkpoint(self) -> Path | None:
        """Atomically persist a 0o600 SHA-256 checkpoint when checkpoint_dir is configured."""
        if self.checkpoint_dir is None:
            return None
        self.checkpoint_count += 1
        ckpt_path = self.checkpoint_dir / "checkpoint.json"
        save_world_checkpoint(self, ckpt_path)
        return ckpt_path

    def _run_sleep_consolidation(self, agent: AutonomousMarmosetAgent, brain: MarmosetBrain) -> None:
        """NREM-SHY clearance + Shadow-REM SRigL/Tashiro/Dual-GradMax + auto-checkpoint."""
        self.sleep_cycles += 1
        brain.sleep.mode = "NREM"
        brain.sleep.astro.clear_nrem(dt_nrem=2.2, rho_compacted=0.45)
        if brain.bilateral_v4:
            # Cascade critical-period state across all bilateral ganglia (L0 -> L3)
            self.cp_ctrl.cascade_brain(brain)
            # Selective NMDA apoptosis: NO unconditional +0.15 padding!
            target_ganglia = list(brain.ganglia.items()) + [(f"{k}_r", v) for k, v in brain.ganglia_r.items()]
        else:
            target_ganglia = [
                (gn, brain.ganglia[gn])
                for gn in ("granular_pfc_planner", "vocal_text_production")
                if gn in brain.ganglia
            ]
        for g_name, g in target_ganglia:
            if g is None or g.cp_state == "PNN_LOCKED":
                continue
            if not brain.bilateral_v4:
                with torch.no_grad():
                    g.nmda_survival.add_(g.active_mask * 0.15)
            grad_res = graduate_or_prune_immature_spinors(
                g,
                da_credit=float(agent._episode_da_pos),
                min_mature_age=3.0,
                theta_surv=0.35,
                eps_idle=0.05,
            )
            base_name = g_name[:-2] if g_name.endswith("_r") else g_name
            base_nc = self.brain_a.spec_map[base_name].n_content if base_name in self.brain_a.spec_map else 0
            prune_m = prune_idle_mature_spinors(g, base_n_content=base_nc)
            n_grad = len(grad_res["graduated"])  # type: ignore[arg-type]
            n_prun = len(grad_res["pruned"]) + len(prune_m["pruned"])  # type: ignore[arg-type]
            self.neurogenesis_graduated += n_grad
            self.neurogenesis_pruned += n_prun
            if n_grad > 0:
                self.milestones.append({"step": self.step_num, "text": f"{brain.name} MATURED +{n_grad} SPINOR(S) in {g_name}"})
                if len(self.milestones) > 100:
                    self.milestones = self.milestones[-100:]
            srigl_rem_triage(g, n_rewire=1)
            if agent.last_cb_err_norm > 0.25 and bool((g.slot_state == 0).any().item()):
                birth_dual_gradmax_spinor(g, g_aux=build_error_g_aux(g, agent.last_cb_err_norm))
        # Drain buffered Wake surprise episodes through SHY SVD compaction when present
        if brain.sleep.inbox:
            try:
                brain.sleep.run_nrem_shy(use_shy=True)
            except Exception:
                pass
        # Active bidirectional EVB-prioritized NREM-SWR replay over episodic ring
        if brain.sleep.episodic_ring:
            try:
                brain.sleep.run_nrem_evb_replay(
                    current_phi=agent.last_belief_phi,
                    gamma_rl=brain.neuromod.gamma_rl,
                )
            except Exception:
                pass
        # Track real multi-sleep vocal drift coherence via PythagoreanDriftTracker (detached CPU FP32)
        if not brain.sleep.inbox and hasattr(agent, "w_vocal"):
            cur_v = agent.w_vocal.detach().to(device="cpu", dtype=torch.float32).clone()
            prev_v = self._last_sleep_vocal.get(brain.name)
            if prev_v is not None and prev_v.shape == cur_v.shape:
                brain.sleep.drift_tracker.commit_delta(cur_v - prev_v)
            self._last_sleep_vocal[brain.name] = cur_v
        agent._episode_da_pos = 0.0
        brain.evidence_ledger.append_observation(
            step=self.step_num,
            payload={"kind": "NREM_SLEEP_CONSOLIDATION", "sleep_cycle": self.sleep_cycles},
            source_tag="SLEEP_CONTROLLER",
            event_boundary_id=brain.last_boundary_stamp.boundary_id if brain.last_boundary_stamp else None,
            rns_residue=brain.wave_bus.clock.residue_key,
            wave_phase=brain.last_phase,
        )
        if self.checkpoint_dir is not None and (self.step_num - self._last_auto_ckpt_step) >= 250:
            self._last_auto_ckpt_step = int(self.step_num)
            self.save_checkpoint()

    def _build_objects(self) -> List[WorldObject]:
        if self.layout == "4room":
            return [
                WorldObject("food", "red", (2, 1), "food"),
                WorldObject("cache_food", "red", (13, 1), "food"),
                WorldObject("drink", "blue", (2, 10), "drink"),
                WorldObject("cache_drink", "blue", (13, 10), "drink"),
                WorldObject("switch", "amber", (6, 2), "switch", locked=True),
                WorldObject("red_key", "red", (14, 4), "key"),
                WorldObject("blue_key", "blue", (1, 7), "key"),
                WorldObject("west_door", self.required_key_color, (4, 6), "door", locked=True),
                WorldObject("east_door", self.required_key_color, (12, 6), "door", locked=True),
                WorldObject("north_gate", "amber", (8, 3), "gate", locked=True),
                WorldObject("south_gate", "amber", (8, 9), "gate", locked=True),
                WorldObject("danger_1", "red", (11, 4), "danger"),
                WorldObject("danger_2", "red", (5, 8), "danger"),
            ]
        return [
            WorldObject("food", "red", (1, 0), "food"),
            WorldObject("drink", "blue", (6, 5), "drink"),
            WorldObject("blue_key", "blue", (2, 4), "key"),
            WorldObject("red_key", "red", (6, 0), "key"),
            WorldObject("door", self.required_key_color, self.door_pos, "door", locked=True),
            WorldObject("danger", "red", (3, 3), "danger"),
        ]

    def switch_layout(self, new_layout: WorldLayout) -> Dict[str, object]:
        """Switch room topology between 2room and 4room while preserving all brains, Holons & vocab."""
        target: WorldLayout = "4room" if new_layout == "4room" else "2room"
        self.layout = target
        if target == "4room":
            self.width = 16
            self.height = 12
            self.wall_y = 6.0
            self.wall_x = 8.0
            self.h_gaps = ((3.8, 5.2), (11.8, 13.2))
            self.v_gaps = ((2.8, 4.2), (8.8, 10.2))
            self.door_pos = (4, 6)
            self.gates_locked = True
            self.brain_a.position = [2.5, 2.5]
            self.brain_b.position = [12.5, 9.5]
        else:
            self.width = 8
            self.height = 6
            self.wall_y = 2.0
            self.wall_x = None
            self.h_gaps = ((3.8, 5.2),)
            self.v_gaps = ()
            self.door_pos = (4, 2)
            self.gates_locked = False
            self.brain_a.position = [1.5, 1.0]
            self.brain_b.position = [6.0, 4.0]
        self.objects = self._build_objects()
        self._ticks_open = 0
        for ag in (self.agent_a, self.agent_b):
            ag.belief.entities.clear()
            ag.belief.known_door_color = None
            ag.belief.directive_target = None
            ag.belief.directive_ttl = 0
            ag.danger_nogo.clear()
            ag.last_cb_input = None
            ag.last_cb_pred = None
        self.milestones.append({"step": self.step_num, "text": f"WORLD LAYOUT -> {target.upper()}"})
        if len(self.milestones) > 100:
            self.milestones = self.milestones[-100:]
        return {"layout": self.layout, "width": self.width, "height": self.height}

    def _quadrant_of(self, x: float, y: float) -> str:
        wx = self.wall_x if self.wall_x is not None else self.width * 0.5
        wy = self.wall_y
        if y < wy:
            return "NW" if x < wx else "NE"
        return "SW" if x < wx else "SE"

    def _respawn_episode_objects(self) -> None:
        """Relocate resources, keys, switch and danger across rooms and re-lock doors/gates."""
        erng = self.rng.py("env")
        if self.layout == "4room":
            nw_tiles = [(x, y) for y in (1, 2, 3, 4) for x in (1, 2, 3, 5, 6)]
            ne_tiles = [(x, y) for y in (1, 2, 3, 4) for x in (9, 10, 11, 13, 14)]
            sw_tiles = [(x, y) for y in (7, 8, 9, 10) for x in (1, 2, 3, 5, 6)]
            se_tiles = [(x, y) for y in (7, 8, 9, 10) for x in (9, 10, 11, 13, 14)]
            nw_p = erng.sample(nw_tiles, 2)
            ne_p = erng.sample(ne_tiles, 3)
            sw_p = erng.sample(sw_tiles, 3)
            se_p = erng.sample(se_tiles, 2)
            used = {nw_p[0], ne_p[0], sw_p[0], se_p[0], ne_p[1], sw_p[1], ne_p[2], sw_p[2]}
            quad_tiles = {"NW": nw_tiles, "NE": ne_tiles, "SW": sw_tiles, "SE": se_tiles}
            occ = list({self._quadrant_of(self.brain_a.position[0], self.brain_a.position[1]), self._quadrant_of(self.brain_b.position[0], self.brain_b.position[1])})
            sw_quad = erng.choice(occ)
            sw_cands = [t for t in quad_tiles[sw_quad] if t not in used]
            sw_pos = erng.choice(sw_cands) if sw_cands else quad_tiles[sw_quad][0]
            has_north = (self.brain_a.position[1] < self.wall_y) or (self.brain_b.position[1] < self.wall_y)
            has_south = (self.brain_a.position[1] >= self.wall_y) or (self.brain_b.position[1] >= self.wall_y)
            if has_north and not has_south:
                target_eff = "red"
            elif has_south and not has_north:
                target_eff = "blue"
            else:
                target_eff = "red" if self.effective_required_key_color == "blue" else "blue"
            if self.lever_rule == "MATCH_COLOR":
                self.required_key_color = target_eff
            else:
                self.required_key_color = "red" if target_eff == "blue" else "blue"
            self.gates_locked = True
            self.objects = [
                WorldObject("food", "red", nw_p[0], "food"),
                WorldObject("cache_food", "red", ne_p[0], "food"),
                WorldObject("drink", "blue", sw_p[0], "drink"),
                WorldObject("cache_drink", "blue", se_p[0], "drink"),
                WorldObject("switch", "amber", sw_pos, "switch", locked=True),
                WorldObject("red_key", "red", ne_p[1], "key"),
                WorldObject("blue_key", "blue", sw_p[1], "key"),
                WorldObject("west_door", self.required_key_color, (4, 6), "door", locked=True),
                WorldObject("east_door", self.required_key_color, (12, 6), "door", locked=True),
                WorldObject("north_gate", "amber", (8, 3), "gate", locked=True),
                WorldObject("south_gate", "amber", (8, 9), "gate", locked=True),
                WorldObject("danger_1", "red", ne_p[2], "danger"),
                WorldObject("danger_2", "red", sw_p[2], "danger"),
            ]
            self._ticks_open = 0
            for br in (self.brain_a, self.brain_b):
                if abs(br.position[1] - self.wall_y) < 0.45:
                    br.position[1] = self.wall_y - 0.65 if br.position[1] < self.wall_y else self.wall_y + 0.65
                if self.wall_x is not None and abs(br.position[0] - self.wall_x) < 0.45:
                    br.position[0] = self.wall_x - 0.65 if br.position[0] < self.wall_x else self.wall_x + 0.65
            for ag in (self.agent_a, self.agent_b):
                ag.belief.entities.clear()
                ag.belief.known_door_color = None
                ag.clear_relocated_hazards()
                ag.belief.decay_uncertainty(rate=1.2)
                ag.last_cb_input = None
                ag.last_cb_pred = None
            return
        north_tiles = [(x, y) for y in (0, 1) for x in (0, 1, 2, 5, 6, 7)]
        south_tiles = [(x, y) for y in (3, 4, 5) for x in (0, 1, 2, 3, 5, 6, 7) if (x, y) != (4, 3)]
        n_pick = erng.sample(north_tiles, 2)
        s_pick = erng.sample(south_tiles, 3)
        n_key_color, s_key_color = ("red", "blue") if erng.random() < 0.5 else ("blue", "red")
        red_key_pos = n_pick[1] if n_key_color == "red" else s_pick[1]
        blue_key_pos = n_pick[1] if n_key_color == "blue" else s_pick[1]
        has_north = (self.brain_a.position[1] < 2.0) or (self.brain_b.position[1] < 2.0)
        has_south = (self.brain_a.position[1] >= 2.0) or (self.brain_b.position[1] >= 2.0)
        if has_north and not has_south:
            target_eff = n_key_color
        elif has_south and not has_north:
            target_eff = s_key_color
        else:
            target_eff = "red" if self.effective_required_key_color == "blue" else "blue"
        if self.lever_rule == "MATCH_COLOR":
            self.required_key_color = target_eff
        else:
            self.required_key_color = "red" if target_eff == "blue" else "blue"
        self.objects = [
            WorldObject("food", "red", n_pick[0], "food"),
            WorldObject("drink", "blue", s_pick[0], "drink"),
            WorldObject("blue_key", "blue", blue_key_pos, "key"),
            WorldObject("red_key", "red", red_key_pos, "key"),
            WorldObject("door", self.required_key_color, self.door_pos, "door", locked=True),
            WorldObject("danger", "red", s_pick[2], "danger"),
        ]
        self._ticks_open = 0
        for br in (self.brain_a, self.brain_b):
            if 1.80 <= br.position[1] <= 2.20:
                br.position[1] = 1.65 if br.position[1] < 2.0 else 2.35
        for ag in (self.agent_a, self.agent_b):
            ag.belief.entities.clear()
            ag.belief.known_door_color = None
            ag.clear_relocated_hazards()
            ag.belief.decay_uncertainty(rate=1.2)
            ag.last_cb_input = None
            ag.last_cb_pred = None

    def reset_to_d0(self) -> Dict[str, object]:
        """Reset autonomous Marmoset brains back to raw D0 babble."""
        self.step_num = 0
        self.stage = "D0"
        self.taught_d6 = False
        self.custom_aliases.clear()
        self.custom_words_spoken = 0
        self._announced_custom_words.clear()
        self.pragmatic_rewards = 0
        self.neurogenesis_graduated = 0
        self.neurogenesis_pruned = 0
        self.contradictions_caught = 0
        self.dialogue_log.clear()
        self.milestones.clear()
        self._pending_feedback.clear()
        self._stage_hits.clear()
        self._total_hits = 0
        self._total_attempts = 0
        self.barter_count = 0
        self.doors_opened = 0
        self._ticks_open = 0
        self.channel = SharedTextChannel()
        self.objects = self._build_objects()
        self.agent_a.reset_to_d0(seed=self.rng.subseed("agent_a") + 7)
        self.agent_b.reset_to_d0(seed=self.rng.subseed("agent_b") + 7)
        self.agent_a.reset_episode_beliefs((1.5, 1.0))
        self.agent_b.reset_episode_beliefs((6.0, 4.0))
        self.brain_a.drives.hunger = 0.25
        self.brain_a.drives.thirst = 0.68
        self.brain_b.drives.hunger = 0.68
        self.brain_b.drives.thirst = 0.22
        self.brain_a.sleep.astro.buf[:, 1] = 0.08
        self.brain_b.sleep.astro.buf[:, 1] = 0.08
        self.brain_a.last_speech = ""
        self.brain_b.last_speech = ""
        return self.step()

    def fast_train(self, n_steps: int = 50) -> Dict[str, object]:
        """Advance n_steps immediately (used by Observatory 'Fast +50' button)."""
        frame: Dict[str, object] = {}
        for _ in range(max(1, n_steps)):
            frame = self.step()
        return frame

    def teach_d6(self) -> Dict[str, object]:
        """Trigger Stage D6 live human teaching: 'hungry := need food', 'thirsty := need drink'."""
        if self.taught_d6:
            return {"status": "ALREADY_TAUGHT"}
        self.codec.register_alias("hungry", ("need", "food"))
        self.codec.register_alias("thirsty", ("need", "drink"))
        ra1 = self.lex_a.teach_d6_alias("hungry", "need", "food")
        ra2 = self.lex_a.teach_d6_alias("thirsty", "need", "drink")
        rb1 = self.lex_b.teach_d6_alias("hungry", "need", "food")
        rb2 = self.lex_b.teach_d6_alias("thirsty", "need", "drink")
        self.agent_a.record_lexical_concept("hungry", ("need", "food"), source_tag="HUMAN_TEACHER")
        self.agent_a.record_lexical_concept("thirsty", ("need", "drink"), source_tag="HUMAN_TEACHER")
        self.agent_b.record_lexical_concept("hungry", ("need", "food"), source_tag="HUMAN_TEACHER")
        self.agent_b.record_lexical_concept("thirsty", ("need", "drink"), source_tag="HUMAN_TEACHER")
        self.taught_d6 = True
        self.stage = "D6"
        self.milestones.append({"step": self.step_num, "text": "HUMAN TAUGHT D6: hungry := need food · thirsty := need drink"})
        return {"agent_a": [ra1, ra2], "agent_b": [rb1, rb2]}

    def teach_alias_from_source(
        self,
        new_word: str,
        parts: Sequence[str],
        *,
        speaker: str = "Human",
        src_tag: str = "HUMAN_TEACHER",
        vigilance: float = 1.0,
    ) -> Dict[str, object]:
        """Teach a new alias word with truthful speaker & provenance tagging."""
        w = str(new_word).strip().lower()
        clean_parts = [p for p in (str(x).strip().lower() for x in parts) if p in self.lex_a.word_keys]
        if not re.match(r"^[a-z][a-z0-9_]{0,23}$", w) or not (1 <= len(clean_parts) <= 6):
            return {"ok": False, "reason": "USE_FORMAT: word := seed1 [seed2 ... up to 6]"}
        self.codec.register_alias(w, tuple(clean_parts))
        ra = self.lex_a.teach_alias(w, clean_parts, source_tag=src_tag)
        rb = self.lex_b.teach_alias(w, clean_parts, source_tag=src_tag)
        self.judge.allowed_vocab.add(w)
        self.agent_a.teach_spoken_word(w, clean_parts)
        self.agent_b.teach_spoken_word(w, clean_parts)
        defn = " ".join(clean_parts)
        self.custom_aliases[w] = defn
        clean = f"{w} := {defn}"
        vig = round(float(vigilance), 3)
        self.channel.send(self.step_num, speaker, clean, provenance=speaker, src_tag=src_tag, vigilance=vig)
        self.dialogue_log.append(
            {
                "step": self.step_num,
                "stage": self.stage,
                "speaker": speaker,
                "text": clean,
                "deictic_swap": defn,
                "src_tag": src_tag,
                "vigilance": vig,
            }
        )
        if len(self.dialogue_log) > 1000:
            self.dialogue_log = self.dialogue_log[-1000:]
        label = "HUMAN" if speaker == "Human" else speaker.upper()
        self.milestones.append({"step": self.step_num, "text": f"{label} TAUGHT: {w} := {defn}"})
        if len(self.milestones) > 100:
            self.milestones = self.milestones[-100:]
        ev_kind = "HUMAN_TEACH_ALIAS" if speaker == "Human" else f"{speaker.upper()}_TEACH_ALIAS"
        for br in (self.brain_a, self.brain_b):
            br.evidence_ledger.append_observation(
                step=self.step_num,
                payload={"kind": ev_kind, "word": w, "definition": defn, "speaker": speaker},
                source_tag=src_tag,
                event_boundary_id=br.last_boundary_stamp.boundary_id if br.last_boundary_stamp else None,
                rns_residue=br.wave_bus.clock.residue_key,
                wave_phase=br.last_phase,
            )
        return {
            "ok": True,
            "mode": "TEACH",
            "speaker": speaker,
            "src_tag": src_tag,
            "word": w,
            "definition": defn,
            "vocab_size": len(self.agent_a.vocab),
            "agent_a": ra,
            "agent_b": rb,
            "base_drift": max(self.lex_a.max_base_drift(), self.lex_b.max_base_drift()),
        }

    def human_say(self, text: str, target: Literal["both", "A", "B"] = "both") -> Dict[str, object]:
        """Accept plain UTF-8 Micro-English or custom alias teaching ('word := seed1 [seed2]') from human."""
        clean = " ".join(str(text).strip().split())[:120]
        if not clean:
            return {"ok": False, "reason": "EMPTY"}
        tgt: Literal["both", "A", "B"] = target if target in ("both", "A", "B") else "both"

        # Branch A: custom alias teaching (e.g. "water := blue drink" or "room1 := you go north west")
        if ":=" in clean:
            lhs, rhs = clean.split(":=", 1)
            new_word = lhs.strip().lower()
            parts = [p for p in rhs.strip().lower().split() if p in self.lex_a.word_keys]
            return self.teach_alias_from_source(
                new_word,
                parts,
                speaker="Human",
                src_tag="HUMAN_TEACHER",
                vigilance=1.0,
            )

        # Branch B: direct Micro-English message to A, B, or both
        # If enabled, unknown single human words trigger a grounded LLM_PROPOSAL alias request
        if self.llm_bridge.cfg.enabled and len(clean.split()) == 1:
            cand = clean.strip(".,!?").lower()
            if cand and cand not in self.agent_a.word_to_idx and cand not in self.custom_aliases:
                adv_res = self.llm_bridge.maybe_consult(
                    step=self.step_num,
                    agent=self.agent_a,
                    world=self,
                    unknown_word=cand,
                )
                if adv_res.get("called"):
                    prop = str(adv_res.get("filtered_text") or self.llm_bridge.last_proposal or "")[:48]
                    self.milestones.append(
                        {"step": self.step_num, "text": f'ADVISOR TEACH ({cand}): "{prop}" [{adv_res.get("verdict")}]'}
                    )
                    if len(self.milestones) > 100:
                        self.milestones = self.milestones[-100:]
        alias_map = {"hungry": "need food", "thirsty": "need drink", **self.custom_aliases}
        expanded = " ".join(alias_map.get(tok.lower(), tok.lower()) for tok in clean.split())
        self.channel.send(self.step_num, "Human", clean, provenance="Human", src_tag="HUMAN_TEACHER", vigilance=1.0)
        self.dialogue_log.append(
            {
                "step": self.step_num,
                "stage": self.stage,
                "speaker": "Human",
                "text": clean,
                "deictic_swap": deictic_holonomy_swap(expanded),
                "src_tag": "HUMAN_TEACHER",
                "vigilance": 1.0,
            }
        )
        if len(self.dialogue_log) > 1000:
            self.dialogue_log = self.dialogue_log[-1000:]

        targets = []
        if tgt in ("both", "A"):
            targets.append((self.agent_a, self.brain_a))
        if tgt in ("both", "B"):
            targets.append((self.agent_b, self.brain_b))

        directives: Dict[str, Dict[str, object]] = {}
        contradictions: List[Dict[str, object]] = []
        for ag, br in targets:
            s_rep = self._sheaf.evaluate_agent_claim(
                ag,
                "HUMAN_TEACHER",
                expanded.split(),
                candidate_reliability=ag.human_reliability.reliability,
            )
            br.last_sheaf_energy = float(s_rep["energy"])
            br.last_sheaf_outlier = str(s_rep["outlier"])
            br.last_sheaf_temp_scale = float(s_rep["temp_scale"])
            res = ag.receive_human_directive(clean, expanded)
            directives[br.name] = res
            if res.get("contradiction"):
                self.contradictions_caught += 1
                pushback = str(res.get("pushback") or "no")
                contradictions.append(
                    {
                        "agent": br.name,
                        "reason": res["contradiction"],
                        "pushback": pushback,
                        "human_reliability": res["human_reliability"],
                    }
                )
                br.evidence_ledger.append_observation(
                    step=self.step_num,
                    payload={
                        "kind": "HUMAN_CONTRADICTION",
                        "text": clean,
                        "reason": res["contradiction"],
                        "pushback": pushback,
                        "human_reliability": round(float(res["human_reliability"]), 4),
                    },
                    source_tag="SELF_PERCEPT",
                    event_boundary_id=br.last_boundary_stamp.boundary_id if br.last_boundary_stamp else None,
                    rns_residue=br.wave_bus.clock.residue_key,
                    wave_phase=br.last_phase,
                )
                other_br = self.brain_b if br is self.brain_a else self.brain_a
                other_rel = self.agent_b.reliability if br is self.brain_a else self.agent_a.reliability
                self.channel.send(self.step_num, br.name, pushback, provenance=br.name, src_tag="SELF_PERCEPT", vigilance=1.0)
                br.last_speech = pushback
                other_br.last_src_tag = "SELF_PERCEPT"
                other_br.partner_reliability = other_rel.reliability
                self.dialogue_log.append(
                    {
                        "step": self.step_num,
                        "stage": self.stage,
                        "speaker": br.name,
                        "text": pushback,
                        "deictic_swap": deictic_holonomy_swap(pushback),
                        "src_tag": "SELF_PERCEPT",
                        "vigilance": 1.0,
                    }
                )
                self.milestones.append(
                    {
                        "step": self.step_num,
                        "text": f'{br.name} REJECTED FALSE CLAIM ({res["contradiction"]}, trust={float(res["human_reliability"]):.2f})',
                    }
                )
                if len(self.milestones) > 100:
                    self.milestones = self.milestones[-100:]
            else:
                br.evidence_ledger.append_observation(
                    step=self.step_num,
                    payload={
                        "kind": "HUMAN_CHAT",
                        "text": clean,
                        "target": tgt,
                        "directive": res["directive"],
                        "opal_d2_boosted": res["opal_d2_boosted"],
                    },
                    source_tag="HUMAN_TEACHER",
                    event_boundary_id=br.last_boundary_stamp.boundary_id if br.last_boundary_stamp else None,
                    rns_residue=br.wave_bus.clock.residue_key,
                    wave_phase=br.last_phase,
                )
        return {
            "ok": True,
            "mode": "CHAT",
            "text": clean,
            "target": tgt,
            "directives": directives,
            "contradictions": contradictions,
        }

    def _emit_turn(
        self,
        speaker: MarmosetBrain,
        listener: MarmosetBrain,
        text: str,
        rel_listener: SourceReliabilityTracker,
        src_tag: str = "PARTNER_TESTIMONY",
    ) -> float:
        ok_j, _ = self.judge.judge_utterance(text)
        if not ok_j:
            return 0.0
        vig = rel_listener.vigilance_weight(coherence_cos=0.85, provenance_is_self_echo=False, age_steps=0)
        self.channel.send(
            step=self.step_num,
            speaker=speaker.name,
            text=text,
            provenance=speaker.name,
            src_tag=src_tag,
            vigilance=vig,
        )
        speaker.last_speech = text
        listener.last_src_tag = src_tag
        listener.last_vigilance = vig
        listener.partner_reliability = rel_listener.reliability
        self.dialogue_log.append(
            {
                "step": self.step_num,
                "stage": self.stage,
                "speaker": speaker.name,
                "text": text,
                "deictic_swap": deictic_holonomy_swap(text),
                "src_tag": src_tag,
                "vigilance": round(vig, 3),
            }
        )
        return vig

    def _visible_objects_for(self, brain: MarmosetBrain, sight_radius: float | None = None) -> List[Dict[str, object]]:
        sr = sight_radius if sight_radius is not None else (4.2 if self.layout == "4room" else 2.8)
        ax, ay = brain.position[0], brain.position[1]
        door = next((o for o in self.objects if o.kind == "door"), None)
        door_locked = bool(door.locked) if door else False
        out: List[Dict[str, object]] = []
        for o in self.objects:
            ox, oy = o.pos[0] + 0.5, o.pos[1] + 0.5
            dist = math.hypot(ox - ax, oy - ay)
            across_h = (ay < self.wall_y < oy) or (oy < self.wall_y < ay)
            across_v = (self.wall_x is not None) and ((ax < self.wall_x < ox) or (ox < self.wall_x < ax))
            if o.kind in ("door", "gate"):
                if dist <= sr + 0.6:
                    out.append(
                        {"name": o.name, "kind": o.kind, "color": o.color, "pos": list(o.pos), "locked": o.locked}
                    )
            elif not ((door_locked and across_h) or (self.gates_locked and across_v)) and dist <= sr:
                out.append(
                    {"name": o.name, "kind": o.kind, "color": o.color, "pos": list(o.pos), "locked": o.locked}
                )
        return out

    def _maybe_advance_stage(self) -> str:
        """Promote D0 -> D1 -> D2 -> D3 -> D4 -> D5 on rolling grounded accuracy >= 0.78."""
        if self.stage in ("D5", "D6"):
            return ""
        if len(self._stage_hits) < 12:
            return ""
        window = self._stage_hits[-16:]
        acc = sum(window) / float(len(window))
        if acc < 0.78:
            return ""
        idx = STAGE_ORDER.index(self.stage)
        next_stage = STAGE_ORDER[idx + 1]
        # NREM-SHY consolidation + Dual GradMax growth + Critical-Period progression
        self.brain_a.sleep.mode = "NREM"
        self.brain_b.sleep.mode = "NREM"
        self.brain_a.sleep.astro.clear_nrem(dt_nrem=2.2, rho_compacted=0.50)
        self.brain_b.sleep.astro.clear_nrem(dt_nrem=2.2, rho_compacted=0.50)
        birth_dual_gradmax_spinor(self.brain_a.ganglia["granular_pfc_planner"])
        birth_dual_gradmax_spinor(self.brain_b.ganglia["granular_pfc_planner"])
        self.cp_ctrl.update(self.brain_a.ganglia["sensory_colliculus"], ema_surprise=0.05, procrustes_err=0.02)
        self.cp_ctrl.update(self.brain_b.ganglia["sensory_colliculus"], ema_surprise=0.05, procrustes_err=0.02)
        old_stage = self.stage
        self.stage = next_stage
        self._stage_hits.clear()
        msg = f"PROMOTED {old_stage} -> {next_stage} (acc={acc*100:.0f}%)"
        self.milestones.append({"step": self.step_num, "text": msg})
        return msg

    def _step_autonomous(self) -> Dict[str, object]:
        self.step_num += 1
        t = self.step_num
        self.agent_a._last_step_seen = t
        self.agent_b._last_step_seen = t
        phi_prev_a = self.agent_a.last_belief_phi.clone()
        phi_prev_b = self.agent_b.last_belief_phi.clone()
        prev_known_door_a = self.agent_a.belief.known_door_color
        prev_known_door_b = self.agent_b.belief.known_door_color
        self.brain_a.sleep.mode = "WAKE"
        self.brain_b.sleep.mode = "WAKE"
        self.brain_a.drives.step_metabolism(dh=0.012, dt=0.016)
        self.brain_b.drives.step_metabolism(dh=0.016, dt=0.012)
        self.brain_a.sleep.astro.accumulate_wake(bus_energy=0.35, cf_err_sq=min(0.45, self.agent_a.last_cb_err_norm ** 2), r_sync=0.68)
        self.brain_b.sleep.astro.accumulate_wake(bus_energy=0.33, cf_err_sq=min(0.45, self.agent_b.last_cb_err_norm ** 2), r_sync=0.70)

        door = next(o for o in self.objects if o.kind == "door")
        # 1. Determine who speaks this tick (antiphase: A on odd, B on even)
        a_speaks = (self.control_mode != "mute") and (t % 2 == 1)
        b_speaks = (self.control_mode != "mute") and (t % 2 == 0)

        # Deliver pending Δt = 2 contingent feedback FIRST (hits exact 0.47 Yagishita peak!)
        due = [p for p in self._pending_feedback if int(p["deliver_step"]) == t]
        self._pending_feedback = [p for p in self._pending_feedback if int(p["deliver_step"]) != t]
        da_a = 0.0
        da_b = 0.0
        event = "AUTONOMOUS_LEARN"
        for item in due:
            spk_agent: AutonomousMarmosetAgent = item["speaker_agent"]  # type: ignore[assignment]
            hit: bool = bool(item["hit"])
            is_spk_now = a_speaks if (spk_agent is self.agent_a) else b_speaks
            if self.control_mode == "yoked":
                rpe = self._yoked_reward_ring[(t + len(item["words"])) % len(self._yoked_reward_ring)]  # type: ignore[arg-type]
                spk_agent.apply_delayed_vocal_feedback(rpe, grounded_hit=False, yoked=True, advance_trace=not is_spk_now)
            elif self.pragmatic_only:
                # Pure pragmatic mode: zero perceptual-target grading; wait for physical/social outcome RPE below
                rpe = -0.04
                spk_agent.apply_delayed_vocal_feedback(rpe, grounded_hit=False, yoked=False, advance_trace=not is_spk_now)
                event = "PRAGMATIC_ONLY"
            else:
                frac = float(item.get("frac", 1.0 if hit else 0.0))
                rpe = (0.38 + 0.62 * frac) if hit else (-0.62 + 0.35 * frac)
                spk_agent.apply_delayed_vocal_feedback(rpe, grounded_hit=hit, yoked=False, advance_trace=not is_spk_now)
                spk_agent.reliability.observe_outcome(hit)
                if hit:
                    spk_agent.vocal_hits += 1
                    event = "CONTINGENT_REINFORCE"
                else:
                    event = "BABBLE_CORRECTION"
            spk_agent.vocal_attempts += 1
            self._total_attempts += 1
            self._total_hits += 1 if hit else 0
            self._stage_hits.append(1 if hit else 0)
            if len(self._stage_hits) > 32:
                self._stage_hits = self._stage_hits[-32:]
            if spk_agent is self.agent_a:
                da_a = rpe
            else:
                da_b = rpe
        # Advance non-speaking agent trace ONCE per tick (zero double-stepping)
        if not a_speaks and not any(d["speaker_agent"] is self.agent_a for d in due):
            self.agent_a.apply_delayed_vocal_feedback(0.0, grounded_hit=False, advance_trace=True)
        if not b_speaks and not any(d["speaker_agent"] is self.agent_b for d in due):
            self.agent_b.apply_delayed_vocal_feedback(0.0, grounded_hit=False, advance_trace=True)

        # 2. Binocular S^2 Kadanoff visual cortex pass (raw 24x24 RGB eyes!)
        vis_res_a: Dict[str, object] = {"disparity": 0.0, "v1_l_sal": 0.25, "v1_r_sal": 0.25, "ventral_sal": 0.25, "dorsal_sal": 0.60, "vis_acc": 0.0, "pixel_vis_objs": [], "pixel_partner_pos": None}
        vis_res_b: Dict[str, object] = {"disparity": 0.0, "v1_l_sal": 0.25, "v1_r_sal": 0.25, "ventral_sal": 0.25, "dorsal_sal": 0.60, "vis_acc": 0.0, "pixel_vis_objs": [], "pixel_partner_pos": None}
        door_is_blue_f = 1.0 if door.color == "blue" else 0.0
        door_is_locked_f = 1.0 if door.locked else 0.0
        sw_obj = next((o for o in self.objects if o.kind == "switch"), None)
        sw_is_locked_f: float | None = (1.0 if sw_obj.locked else 0.0) if sw_obj is not None else None
        if self.brain_a.vision is not None:
            if self.pixel_only:
                el_a, er_a, _ = render_binocular_eye_views(
                    self.brain_a.position, self, partner_pos=self.brain_b.position, partner_is_a=False
                )
                vis_res_a = self.brain_a.observe_binocular_eyes(
                    el_a, er_a, gt_present=None, learn_readout=False, width=float(self.width), height=float(self.height)
                )
            else:
                el_a, er_a, gt_a, off_a = render_binocular_eye_views(
                    self.brain_a.position, self, partner_pos=self.brain_b.position, partner_is_a=False, return_offsets=True
                )
                vis_res_a = self.brain_a.observe_binocular_eyes(
                    el_a, er_a, gt_present=gt_a, learn_readout=True, gt_offsets=off_a,
                    door_is_blue=(door_is_blue_f if gt_a.get("door", 0.0) > 0.5 else None),
                    door_is_locked=(door_is_locked_f if gt_a.get("door", 0.0) > 0.5 else None),
                    switch_is_locked=(sw_is_locked_f if (sw_is_locked_f is not None and gt_a.get("switch", 0.0) > 0.5) else None),
                    width=float(self.width), height=float(self.height),
                )
        if self.brain_b.vision is not None:
            if self.pixel_only:
                el_b, er_b, _ = render_binocular_eye_views(
                    self.brain_b.position, self, partner_pos=self.brain_a.position, partner_is_a=True
                )
                vis_res_b = self.brain_b.observe_binocular_eyes(
                    el_b, er_b, gt_present=None, learn_readout=False, width=float(self.width), height=float(self.height)
                )
            else:
                el_b, er_b, gt_b, off_b = render_binocular_eye_views(
                    self.brain_b.position, self, partner_pos=self.brain_a.position, partner_is_a=True, return_offsets=True
                )
                vis_res_b = self.brain_b.observe_binocular_eyes(
                    el_b, er_b, gt_present=gt_b, learn_readout=True, gt_offsets=off_b,
                    door_is_blue=(door_is_blue_f if gt_b.get("door", 0.0) > 0.5 else None),
                    door_is_locked=(door_is_locked_f if gt_b.get("door", 0.0) > 0.5 else None),
                    switch_is_locked=(sw_is_locked_f if (sw_is_locked_f is not None and gt_b.get("switch", 0.0) > 0.5) else None),
                    width=float(self.width), height=float(self.height),
                )

        # In pixel_only mode, ZERO calls to _visible_objects_for(): agents perceive pixels only!
        if self.pixel_only and self.brain_a.vision is not None:
            vis_a = list(vis_res_a["pixel_vis_objs"])  # type: ignore[arg-type]
            vis_b = list(vis_res_b["pixel_vis_objs"])  # type: ignore[arg-type]
            partner_a = vis_res_a["pixel_partner_pos"]
            partner_b = vis_res_b["pixel_partner_pos"]
        else:
            vis_a = self._visible_objects_for(self.brain_a)
            vis_b = self._visible_objects_for(self.brain_b)
            p_dist = math.hypot(self.brain_a.position[0] - self.brain_b.position[0], self.brain_a.position[1] - self.brain_b.position[1])
            across_h_vis = (self.brain_a.position[1] < self.wall_y < self.brain_b.position[1]) or (self.brain_b.position[1] < self.wall_y < self.brain_a.position[1])
            across_v_vis = self.wall_x is not None and (
                (self.brain_a.position[0] < self.wall_x < self.brain_b.position[0])
                or (self.brain_b.position[0] < self.wall_x < self.brain_a.position[0])
            )
            blocked_ab_vis = (door.locked and across_h_vis) or (self.gates_locked and across_v_vis)
            can_see_partner = (not blocked_ab_vis) or p_dist <= 2.6
            partner_a = tuple(self.brain_b.position) if can_see_partner else None
            partner_b = tuple(self.brain_a.position) if can_see_partner else None
        ctx_a, _, targets_a = self.agent_a.update_perception(
            vis_a, partner_a, self.width, self.height, stage=self.stage  # type: ignore[arg-type]
        )
        ctx_b, _, targets_b = self.agent_b.update_perception(
            vis_b, partner_b, self.width, self.height, stage=self.stage  # type: ignore[arg-type]
        )

        # v4.0 Brain-First Execution: run step_brain() BEFORE speaking and BEFORE motor selection!
        brain_stepped_first = False
        if self.bilateral_v4:
            pre_sal_a = {
                "sensory_colliculus": 0.45 + 0.45 * float(ctx_a[0].item()),
                "visual_v1_left": float(vis_res_a["v1_l_sal"]),  # type: ignore[arg-type]
                "visual_v1_right": float(vis_res_a["v1_r_sal"]),  # type: ignore[arg-type]
                "ventral_what": max(0.65 if vis_a else 0.25, float(vis_res_a["ventral_sal"])),  # type: ignore[arg-type]
                "dorsal_where": max(0.60, float(vis_res_a["dorsal_sal"])),  # type: ignore[arg-type]
                "trn_thalamic_gate": 0.65,
                "basal_action_gate": 0.45,
                "interoceptive_drive": max(0.20, min(0.95, 0.5 * (self.brain_a.drives.hunger + self.brain_a.drives.thirst))),
                "cerebellar_predictor": max(0.20, min(0.95, 0.25 + float(self.agent_a.last_cb_err_norm))),
                "parietal_numeric_compute": 0.42 if self.agent_a.belief.held_item is not None else 0.22,
                "vocal_text_production": 0.70 if a_speaks else 0.20,
                "auditory_text_comprehension": 0.70 if b_speaks else 0.20,
                "granular_pfc_planner": 0.78 if self.stage in ("D4", "D5", "D6") else 0.45,
                "social_other_tracker": 0.75 if (partner_a is not None) else 0.30,
            }
            pre_sal_b = {
                "sensory_colliculus": 0.45 + 0.45 * float(ctx_b[0].item()),
                "visual_v1_left": float(vis_res_b["v1_l_sal"]),  # type: ignore[arg-type]
                "visual_v1_right": float(vis_res_b["v1_r_sal"]),  # type: ignore[arg-type]
                "ventral_what": max(0.65 if vis_b else 0.25, float(vis_res_b["ventral_sal"])),  # type: ignore[arg-type]
                "dorsal_where": max(0.60, float(vis_res_b["dorsal_sal"])),  # type: ignore[arg-type]
                "trn_thalamic_gate": 0.65,
                "basal_action_gate": 0.45,
                "interoceptive_drive": max(0.20, min(0.95, 0.5 * (self.brain_b.drives.hunger + self.brain_b.drives.thirst))),
                "cerebellar_predictor": max(0.20, min(0.95, 0.25 + float(self.agent_b.last_cb_err_norm))),
                "parietal_numeric_compute": 0.42 if self.agent_b.belief.held_item is not None else 0.22,
                "vocal_text_production": 0.70 if b_speaks else 0.20,
                "auditory_text_comprehension": 0.70 if a_speaks else 0.20,
                "granular_pfc_planner": 0.78 if self.stage in ("D4", "D5", "D6") else 0.45,
                "social_other_tracker": 0.75 if (partner_b is not None) else 0.30,
            }
            wm_a_pre: float | None = (
                -3.5 if not door.locked
                else (3.5 if self.agent_a.belief.known_door_color is not None else None)
            )
            wm_b_pre: float | None = (
                -3.5 if not door.locked
                else (3.5 if self.agent_b.belief.known_door_color is not None else None)
            )
            self.brain_a.step_brain(saliences=pre_sal_a, velocity=None, wm_hold=wm_a_pre)
            self.brain_b.step_brain(saliences=pre_sal_b, velocity=None, wm_hold=wm_b_pre)
            # Epistemic abstention (p_abstain > 0.45) triggers '?' / 'where' query intention
            if self.brain_a.last_p_abstain > 0.45 and "?" not in targets_a and self.stage in ("D5", "D6"):
                targets_a.append("?")
            if self.brain_b.last_p_abstain > 0.45 and "?" not in targets_b and self.stage in ("D5", "D6"):
                targets_b.append("?")
            # Selective NMDA survival strictly to winning post-collapse coalition slots
            for br_w in (self.brain_a, self.brain_b):
                for g_w in list(br_w.ganglia.values()) + list(br_w.ganglia_r.values()):
                    if g_w._winning_mask is not None and g_w.cp_state != "PNN_LOCKED":
                        with torch.no_grad():
                            g_w.nmda_survival.add_(g_w._winning_mask.to(dtype=g_w.nmda_survival.dtype) * 0.04)
            brain_stepped_first = True

        # 3. Antiphase unscripted speaking (A speaks on odd ticks, B speaks on even ticks)
        text_a, words_a = self.agent_a.compose_utterance(self.stage, ctx_a, targets_a, allow_speak=a_speaks)
        text_b, words_b = self.agent_b.compose_utterance(self.stage, ctx_b, targets_b, allow_speak=b_speaks)
        for spk_name, words in (("Marmoset-A", words_a), ("Marmoset-B", words_b)):
            for w in words:
                if w in self.custom_aliases:
                    self.custom_words_spoken += 1
                    key = (spk_name, w)
                    if key not in self._announced_custom_words:
                        self._announced_custom_words.add(key)
                        self.milestones.append({"step": t, "text": f'{spk_name} SPOKE TAUGHT WORD: "{w}"'})
                        if len(self.milestones) > 100:
                            self.milestones = self.milestones[-100:]

        if text_a:
            self._emit_turn(self.brain_a, self.brain_b, text_a, self.agent_b.reliability)
            s_rep_b = self._sheaf.evaluate_agent_claim(
                self.agent_b,
                "PARTNER_TESTIMONY",
                words_a,
                candidate_reliability=self.agent_b.reliability.reliability,
            )
            self.brain_b.last_sheaf_energy = float(s_rep_b["energy"])
            self.brain_b.last_sheaf_outlier = str(s_rep_b["outlier"])
            self.brain_b.last_sheaf_temp_scale = float(s_rep_b["temp_scale"])
            self.agent_b.decode_partner_utterance(text_a, tuple(self.brain_a.position))
            if prev_known_door_b is None and self.agent_b.belief.known_door_color is not None:
                phi_b_ep = self.agent_b.encode_belief_phi(ctx_b)
                v_cb = self.agent_b.sf.value(phi_prev_b)
                v_nb = self.agent_b.sf.value(phi_b_ep)
                td_ep = compute_vta_rpe(0.0, 0.0, v_curr=v_cb, v_next=v_nb + 0.35, gamma_rl=self.brain_b.neuromod.gamma_rl)
                da_b += max(0.0, td_ep)
                self.agent_b.sf.td_update(phi_prev_b, phi_b_ep, r_imm=0.25, gamma_rl=self.brain_b.neuromod.gamma_rl)
                self.agent_b.apply_option_ring_credit("EPISTEMIC_ANSWER", t, max(0.15, td_ep))
            # Honest strict grounding: >= 2/3 of emitted words must match live perceptual targets
            frac_a = sum(1 for w in words_a if w in targets_a) / float(max(1, len(words_a)))
            hit_a = frac_a >= 0.66
            self._pending_feedback.append({"deliver_step": t + 2, "speaker_agent": self.agent_a, "words": words_a, "hit": hit_a, "frac": frac_a})
        if text_b:
            self._emit_turn(self.brain_b, self.brain_a, text_b, self.agent_a.reliability)
            s_rep_a = self._sheaf.evaluate_agent_claim(
                self.agent_a,
                "PARTNER_TESTIMONY",
                words_b,
                candidate_reliability=self.agent_a.reliability.reliability,
            )
            self.brain_a.last_sheaf_energy = float(s_rep_a["energy"])
            self.brain_a.last_sheaf_outlier = str(s_rep_a["outlier"])
            self.brain_a.last_sheaf_temp_scale = float(s_rep_a["temp_scale"])
            self.agent_a.decode_partner_utterance(text_b, tuple(self.brain_b.position))
            if prev_known_door_a is None and self.agent_a.belief.known_door_color is not None:
                phi_a_ep = self.agent_a.encode_belief_phi(ctx_a)
                v_ca = self.agent_a.sf.value(phi_prev_a)
                v_na = self.agent_a.sf.value(phi_a_ep)
                td_ep = compute_vta_rpe(0.0, 0.0, v_curr=v_ca, v_next=v_na + 0.35, gamma_rl=self.brain_a.neuromod.gamma_rl)
                da_a += max(0.0, td_ep)
                self.agent_a.sf.td_update(phi_prev_a, phi_a_ep, r_imm=0.25, gamma_rl=self.brain_a.neuromod.gamma_rl)
                self.agent_a.apply_option_ring_credit("EPISTEMIC_ANSWER", t, max(0.15, td_ep))
            frac_b = sum(1 for w in words_b if w in targets_b) / float(max(1, len(words_b)))
            hit_b = frac_b >= 0.66
            self._pending_feedback.append({"deliver_step": t + 2, "speaker_agent": self.agent_b, "words": words_b, "hit": hit_b, "frac": frac_b})

        # 4. Closed-form EFE + OpAL* autonomous motor actions (nearest locked door in 4-room mode)
        locked_doors = [o.pos for o in self.objects if o.kind == "door" and o.locked]
        door_pos_a = (
            min(locked_doors, key=lambda p: math.hypot((p[0] + 0.5) - self.brain_a.position[0], (p[1] + 0.5) - self.brain_a.position[1]))
            if locked_doors
            else self.door_pos
        )
        door_pos_b = (
            min(locked_doors, key=lambda p: math.hypot((p[0] + 0.5) - self.brain_b.position[0], (p[1] + 0.5) - self.brain_b.position[1]))
            if locked_doors
            else self.door_pos
        )
        act_a = self.agent_a.select_action(
            self.width,
            self.height,
            door_pos_a,
            door.locked,
            wall_y=self.wall_y,
            wall_x=self.wall_x,
            h_gaps=self.h_gaps,
            v_gaps=self.v_gaps,
            gates_locked=self.gates_locked,
        )
        act_b = self.agent_b.select_action(
            self.width,
            self.height,
            door_pos_b,
            door.locked,
            wall_y=self.wall_y,
            wall_x=self.wall_x,
            h_gaps=self.h_gaps,
            v_gaps=self.v_gaps,
            gates_locked=self.gates_locked,
        )
        va = list(ACTION_DELTAS[act_a])
        vb = list(ACTION_DELTAS[act_b])
        if act_a == 7:
            self._run_sleep_consolidation(self.agent_a, self.brain_a)
            event = "SLEEP_NREM_A"
        if act_b == 7:
            self._run_sleep_consolidation(self.agent_b, self.brain_b)
            event = "SLEEP_NREM_B"

        # Execute movement + pick-up / barter / press / danger physics
        prev_pos_a = list(self.brain_a.position)
        prev_pos_b = list(self.brain_b.position)
        prag_rpe_a = 0.0
        prag_rpe_b = 0.0
        for ag, br, act in ((self.agent_a, self.brain_a, act_a), (self.agent_b, self.brain_b, act_b)):
            dx, dy = ACTION_DELTAS[act]
            nx = max(0.35, min(self.width - 0.35, br.position[0] + dx * 1.0))
            ny = max(0.35, min(self.height - 0.35, br.position[1] + dy * 1.0))
            # Solid horizontal wall across wall_y + optional vertical wall across wall_x
            crossing_h = (br.position[1] < self.wall_y <= ny) or (ny <= self.wall_y < br.position[1])
            in_h_gap = any(g0 <= nx <= g1 for g0, g1 in self.h_gaps)
            if crossing_h and (door.locked or not in_h_gap):
                ny = self.wall_y - 0.18 if br.position[1] < self.wall_y else self.wall_y + 0.18
            if self.wall_x is not None:
                crossing_v = (br.position[0] < self.wall_x <= nx) or (nx <= self.wall_x < br.position[0])
                in_v_gap = any(g0 <= ny <= g1 for g0, g1 in self.v_gaps)
                if crossing_v and (self.gates_locked or not in_v_gap):
                    nx = self.wall_x - 0.18 if br.position[0] < self.wall_x else self.wall_x + 0.18
            br.position[0], br.position[1] = nx, ny
            for o in self.objects:
                dist = math.hypot((o.pos[0] + 0.5) - nx, (o.pos[1] + 0.5) - ny)
                if o.kind == "switch" and o.locked and dist < 1.35:
                    o.locked = False
                    self.gates_locked = False
                    for g_obj in self.objects:
                        if g_obj.kind == "gate":
                            g_obj.locked = False
                    self.switches_activated += 1
                    br.hemispheres.record_breakthrough()
                    event = "COOP_SWITCH_OPEN"
                    br.evidence_ledger.append_observation(
                        step=t,
                        payload={"kind": "SWITCH_ACTIVATED", "switch": o.name},
                        source_tag="SELF_PERCEPT",
                        event_boundary_id=br.last_boundary_stamp.boundary_id if br.last_boundary_stamp else None,
                        rns_residue=br.wave_bus.clock.residue_key,
                        wave_phase=br.last_phase,
                    )
                    if ag is self.agent_a:
                        da_a += 0.75
                        prag_rpe_a += 0.75
                    else:
                        da_b += 0.75
                        prag_rpe_b += 0.75
                    self.agent_a.apply_option_ring_credit("DOOR_UNLOCK", t, 0.75)
                    self.agent_b.apply_option_ring_credit("DOOR_UNLOCK", t, 0.75)
                    self.milestones.append({"step": t, "text": f"{br.name} ACTIVATED COOP SWITCH -> GATES OPEN"})
                    if len(self.milestones) > 100:
                        self.milestones = self.milestones[-100:]
                elif o.kind == "food" and dist < 1.15:
                    if br.drives.hunger > 0.25:
                        br.drives.hunger = max(0.08, br.drives.hunger - 0.55)
                        if ag is self.agent_a:
                            prag_rpe_a += 0.45
                        else:
                            prag_rpe_b += 0.45
                    if ag.belief.held_item is None:
                        ag.belief.held_item = "food"
                elif o.kind == "drink" and dist < 1.15:
                    if br.drives.thirst > 0.25:
                        br.drives.thirst = max(0.08, br.drives.thirst - 0.55)
                        if ag is self.agent_a:
                            prag_rpe_a += 0.45
                        else:
                            prag_rpe_b += 0.45
                    if ag.belief.held_item is None:
                        ag.belief.held_item = "drink"
                elif o.kind == "key" and dist < 1.25 and door.locked and (act == 5 or o.color == ag.target_key_color()):
                    if o.color == self.effective_required_key_color:
                        for d_obj in self.objects:
                            if d_obj.kind == "door":
                                d_obj.locked = False
                        self._ticks_open = 0
                        self.doors_opened += 1
                        br.hemispheres.record_breakthrough()
                        event = "DOOR_UNLOCKED_COOP"
                        ag.observe_door_unlock(t, door.color, o.color)
                        if ag is self.agent_a:
                            da_a += 0.90
                            prag_rpe_a += 0.85
                        else:
                            da_b += 0.90
                            prag_rpe_b += 0.85
                        self.agent_a.apply_option_ring_credit("DOOR_UNLOCK", t, 0.90)
                        self.agent_b.apply_option_ring_credit("DOOR_UNLOCK", t, 0.90)
                        if self.enable_rule_flips and self.doors_opened > 0 and self.doors_opened % 4 == 0:
                            self.flip_lever_rule()
                    else:
                        rev = ag.observe_key_mismatch(t, door.color, o.color)
                        if rev.get("revised", True):
                            self.rule_revisions += 1
                            if ag is self.agent_a:
                                self._last_revision_entry_a = int(rev["revision_entry_id"])  # type: ignore[arg-type]
                                da_a -= 0.35
                            else:
                                self._last_revision_entry_b = int(rev["revision_entry_id"])  # type: ignore[arg-type]
                                da_b -= 0.35
                            event = "BELIEF_REVISION_RULE"
                            self.milestones.append({"step": t, "text": f"{br.name} REVISED RULE -> {rev['new_rule']}"})
                elif o.kind == "danger" and dist < 0.85:
                    br.opal.update(3, -0.85, 1.0)
                    ag.danger_nogo[o.pos] = 1.5
                    ag.record_subcortical_hazard(o.pos[0], o.pos[1], source_tag="SELF_PERCEPT")
                    if ag is self.agent_a:
                        da_a -= 0.75
                        prag_rpe_a -= 0.65
                    else:
                        da_b -= 0.75
                        prag_rpe_b -= 0.65
                    event = "DANGER_D2_AVOID"

        # Cooperative resource barter (allowed whenever no locked wall separates A and B)
        partner_dist = math.hypot(self.brain_a.position[0] - self.brain_b.position[0], self.brain_a.position[1] - self.brain_b.position[1])
        across_h = (self.brain_a.position[1] < self.wall_y < self.brain_b.position[1]) or (self.brain_b.position[1] < self.wall_y < self.brain_a.position[1])
        across_v = self.wall_x is not None and (
            (self.brain_a.position[0] < self.wall_x < self.brain_b.position[0])
            or (self.brain_b.position[0] < self.wall_x < self.brain_a.position[0])
        )
        can_reach_ab = not ((door.locked and across_h) or (self.gates_locked and across_v))
        if self.control_mode != "mute" and can_reach_ab and partner_dist < 3.4:
            if self.agent_a.belief.partner_needs_food:
                if self.brain_b.drives.hunger > 0.18:
                    self.brain_b.drives.hunger = max(0.08, self.brain_b.drives.hunger - 0.50)
                    if self.agent_a.belief.held_item == "food":
                        self.agent_a.belief.held_item = None
                    self.barter_count += 1
                    self.agent_a.belief.partner_needs_food = False
                    da_a += 0.55
                    da_b += 0.55
                    prag_rpe_a += 0.70
                    prag_rpe_b += 0.70
                    event = "COOP_BARTER"
                    self.agent_a.apply_option_ring_credit("COOP_BARTER", t, 0.55)
                    self.agent_b.apply_option_ring_credit("COOP_BARTER", t, 0.55)
                elif partner_dist < 2.2:
                    self.agent_a.belief.partner_needs_food = False
            if self.agent_b.belief.partner_needs_drink:
                if self.brain_a.drives.thirst > 0.18:
                    self.brain_a.drives.thirst = max(0.08, self.brain_a.drives.thirst - 0.50)
                    if self.agent_b.belief.held_item == "drink":
                        self.agent_b.belief.held_item = None
                    self.barter_count += 1
                    self.agent_b.belief.partner_needs_drink = False
                    da_a += 0.55
                    da_b += 0.55
                    prag_rpe_a += 0.70
                    prag_rpe_b += 0.70
                    event = "COOP_BARTER"
                    self.agent_a.apply_option_ring_credit("COOP_BARTER", t, 0.55)
                    self.agent_b.apply_option_ring_credit("COOP_BARTER", t, 0.55)
                elif partner_dist < 2.2:
                    self.agent_b.belief.partner_needs_drink = False

        # In pure pragmatic mode, reinforce speech strictly from physical/social consequences
        if self.pragmatic_only:
            if abs(prag_rpe_a) > 1e-6:
                self.agent_a.apply_delayed_vocal_feedback(prag_rpe_a, grounded_hit=(prag_rpe_a > 0), yoked=False, advance_trace=False)
                if prag_rpe_a > 0:
                    self.pragmatic_rewards += 1
            if abs(prag_rpe_b) > 1e-6:
                self.agent_b.apply_delayed_vocal_feedback(prag_rpe_b, grounded_hit=(prag_rpe_b > 0), yoked=False, advance_trace=False)
                if prag_rpe_b > 0:
                    self.pragmatic_rewards += 1

        # Dynamic mini-episode respawn & door relock after open window
        if not door.locked:
            self._ticks_open += 1
            if self._ticks_open >= 16:
                self._respawn_episode_objects()
                event = "NEW_FORAGE_CYCLE"

        # Optional frozen LLM / Qwen advisor wake gate (MDL-gated, quarantined as LLM_PROPOSAL)
        if event in ("DOOR_UNLOCKED_COOP", "COOP_BARTER", "COOP_SWITCH_OPEN"):
            self._ticks_since_progress = 0
            if self.llm_bridge.cfg.enabled:
                for cert_br in (self.brain_a, self.brain_b):
                    lex_h = cert_br.holons.get("LexicalSemanticHolon")
                    if lex_h is not None:
                        cert_res = self.llm_bridge.verify_and_certify_latest(
                            lex_h,
                            delta_surprise=0.85,
                            step=t,
                            ledger=cert_br.evidence_ledger,
                            agent_name=cert_br.name,
                        )
                        if cert_res.get("certified"):
                            self.milestones.append(
                                {"step": t, "text": f"{cert_br.name} ADVISOR PROPOSAL CERTIFIED -> MATURE_ANCHOR"}
                            )
                            if len(self.milestones) > 100:
                                self.milestones = self.milestones[-100:]
        else:
            self._ticks_since_progress += 1
        if self.llm_bridge.cfg.enabled:
            active_ag = self.agent_a if a_speaks else self.agent_b
            adv_res = self.llm_bridge.maybe_consult(
                step=t,
                agent=active_ag,
                world=self,
                deadlock_ticks=self._ticks_since_progress,
            )
            if adv_res.get("recalled_from_holon"):
                self.milestones.append(
                    {
                        "step": t,
                        "text": f'HOLON RECALL -> {active_ag.brain.name}: "{adv_res["filtered_text"]}" (cos={float(adv_res["recall_cos"]):.2f}, Qwen asleep)',
                    }
                )
                if len(self.milestones) > 100:
                    self.milestones = self.milestones[-100:]
            elif adv_res.get("called"):
                prop = str(adv_res.get("filtered_text") or self.llm_bridge.last_proposal or "")[:48]
                verd = str(adv_res.get("verdict") or "")
                prefix = "ADVISOR HINT" if adv_res.get("kind") == "HINT" else "ADVISOR"
                self.milestones.append({"step": t, "text": f'{prefix} -> {active_ag.brain.name}: "{prop}" [{verd}]'})
                if len(self.milestones) > 100:
                    self.milestones = self.milestones[-100:]

        # Check developmental stage promotion D0 -> D1 -> ... -> D5
        promo = self._maybe_advance_stage()
        if promo:
            event = promo

        # Step PyTorch brain dynamics
        sal_a = {
            "sensory_colliculus": 0.45 + 0.45 * float(ctx_a[0].item()),
            "visual_v1_left": float(vis_res_a["v1_l_sal"]),  # type: ignore[arg-type]
            "visual_v1_right": float(vis_res_a["v1_r_sal"]),  # type: ignore[arg-type]
            "ventral_what": max(0.65 if vis_a else 0.25, float(vis_res_a["ventral_sal"])),  # type: ignore[arg-type]
            "dorsal_where": max(0.60, float(vis_res_a["dorsal_sal"])),  # type: ignore[arg-type]
            "trn_thalamic_gate": 0.65,
            "basal_action_gate": 0.55 if abs(da_a) > 0.1 else 0.30,
            "interoceptive_drive": max(0.20, min(0.95, 0.5 * (self.brain_a.drives.hunger + self.brain_a.drives.thirst))),
            "cerebellar_predictor": max(0.20, min(0.95, 0.25 + float(self.agent_a.last_cb_err_norm))),
            "parietal_numeric_compute": 0.42 if self.agent_a.belief.held_item is not None else 0.22,
            "vocal_text_production": 0.90 if text_a else 0.20,
            "auditory_text_comprehension": 0.85 if text_b else 0.20,
            "granular_pfc_planner": 0.78 if self.stage in ("D4", "D5", "D6") else 0.45,
            "social_other_tracker": 0.80 if (text_a or text_b) else 0.30,
        }
        sal_b = {
            "sensory_colliculus": 0.45 + 0.45 * float(ctx_b[0].item()),
            "visual_v1_left": float(vis_res_b["v1_l_sal"]),  # type: ignore[arg-type]
            "visual_v1_right": float(vis_res_b["v1_r_sal"]),  # type: ignore[arg-type]
            "ventral_what": max(0.65 if vis_b else 0.25, float(vis_res_b["ventral_sal"])),  # type: ignore[arg-type]
            "dorsal_where": max(0.60, float(vis_res_b["dorsal_sal"])),  # type: ignore[arg-type]
            "trn_thalamic_gate": 0.65,
            "basal_action_gate": 0.55 if abs(da_b) > 0.1 else 0.30,
            "interoceptive_drive": max(0.20, min(0.95, 0.5 * (self.brain_b.drives.hunger + self.brain_b.drives.thirst))),
            "cerebellar_predictor": max(0.20, min(0.95, 0.25 + float(self.agent_b.last_cb_err_norm))),
            "parietal_numeric_compute": 0.42 if self.agent_b.belief.held_item is not None else 0.22,
            "vocal_text_production": 0.90 if text_b else 0.20,
            "auditory_text_comprehension": 0.85 if text_a else 0.20,
            "granular_pfc_planner": 0.78 if self.stage in ("D4", "D5", "D6") else 0.45,
            "social_other_tracker": 0.80 if (text_a or text_b) else 0.30,
        }
        wm_hold_a: float | None = (
            -3.5 if event == "DOOR_UNLOCKED_COOP"
            else (3.5 if (door.locked and self.agent_a.belief.known_door_color is not None) else None)
        )
        wm_hold_b: float | None = (
            -3.5 if event == "DOOR_UNLOCKED_COOP"
            else (3.5 if (door.locked and self.agent_b.belief.known_door_color is not None) else None)
        )
        actual_va = [self.brain_a.position[0] - prev_pos_a[0], self.brain_a.position[1] - prev_pos_a[1]]
        actual_vb = [self.brain_b.position[0] - prev_pos_b[0], self.brain_b.position[1] - prev_pos_b[1]]
        self.brain_a.torus.step_velocity(actual_va)
        self.brain_b.torus.step_velocity(actual_vb)
        # Update belief-space SF&GPI, 4-neuromodulator quadrant & episodic SWR ring
        for ag_i, br_i, phi_p, act_i, da_i, ctx_i in (
            (self.agent_a, self.brain_a, phi_prev_a, act_a, da_a, ctx_a),
            (self.agent_b, self.brain_b, phi_prev_b, act_b, da_b, ctx_b),
        ):
            phi_n = ag_i.encode_belief_phi(ctx_i)
            v_c = ag_i.sf.value(phi_p)
            br_i.neuromod.update(
                pred_err=ag_i.last_cb_err_norm,
                value_now=v_c,
                drive_cost=br_i.drives.drive_cost(),
            )
            ag_i.sf.td_update(phi_p, phi_n, r_imm=da_i, gamma_rl=br_i.neuromod.gamma_rl)
            if abs(da_i) > 0.02 or (t % 4 == 0):
                br_i.sleep.record_transition(
                    EpisodicTransition(
                        step=t,
                        tap_name="dorsal_where",
                        phi_s=phi_p,
                        action=act_i,
                        r_imm=da_i,
                        phi_next=phi_n,
                        da_rpe=da_i,
                        source_tag="SELF_PERCEPT",
                    )
                )

        if not brain_stepped_first:
            self.brain_a.step_brain(saliences=sal_a, velocity=None, wm_hold=wm_hold_a)
            self.brain_b.step_brain(saliences=sal_b, velocity=None, wm_hold=wm_hold_b)
        self.brain_a.last_da_rpe = da_a
        self.brain_b.last_da_rpe = da_b

        grounded_acc = (sum(self._stage_hits[-16:]) / len(self._stage_hits[-16:])) if self._stage_hits else (
            float(self._total_hits) / float(max(1, self._total_attempts))
        )
        if self.step_num % 256 == 0:
            ledger_ok = self.brain_a.evidence_ledger.verify_chain()[0] and self.brain_b.evidence_ledger.verify_chain()[0]
        else:
            ledger_ok = self.brain_a.evidence_ledger.verify_chain_fast()[0] and self.brain_b.evidence_ledger.verify_chain_fast()[0]
        frame = {
            "step": self.step_num,
            "stage": self.stage,
            "mode": self.mode,
            "control_mode": self.control_mode,
            "event": event,
            "learning": {
                "grounded_acc": round(grounded_acc, 3),
                "total_acc": round(float(self._total_hits) / float(max(1, self._total_attempts)), 3),
                "attempts": self._total_attempts,
                "barters": self.barter_count,
                "doors_opened": self.doors_opened,
                "cb_err": round(0.5 * (self.agent_a.last_cb_err_norm + self.agent_b.last_cb_err_norm), 3),
                "lever_rule": self.lever_rule,
                "rule_revisions": self.rule_revisions,
                "sleep_cycles": self.sleep_cycles,
                "checkpoints": self.checkpoint_count,
                "ledger_a": len(self.brain_a.evidence_ledger),
                "ledger_b": len(self.brain_b.evidence_ledger),
                "ledger_ok": ledger_ok,
                "custom_words_taught": len(self.custom_aliases),
                "custom_words_spoken": self.custom_words_spoken,
                "pragmatic_only": self.pragmatic_only,
                "pragmatic_rewards": self.pragmatic_rewards,
                "neurogenesis_graduated": self.neurogenesis_graduated,
                "neurogenesis_pruned": self.neurogenesis_pruned,
                "contradictions_caught": self.contradictions_caught,
                "human_trust_a": round(self.agent_a.human_reliability.reliability, 3),
                "human_trust_b": round(self.agent_b.human_reliability.reliability, 3),
                "layout": self.layout,
                "switches_activated": self.switches_activated,
                "alpha_logic_a": round(self.brain_a.hemispheres.alpha_logic, 3),
                "alpha_logic_b": round(self.brain_b.hemispheres.alpha_logic, 3),
                "dominant_a": self.brain_a.hemispheres.dominant,
                "dominant_b": self.brain_b.hemispheres.dominant,
                "callosal_coh_a": round(self.brain_a.hemispheres.callosal_coherence, 3),
                "callosal_coh_b": round(self.brain_b.hemispheres.callosal_coherence, 3),
                "creative_breakthroughs": (
                    self.brain_a.hemispheres.creative_breakthroughs
                    + self.brain_b.hemispheres.creative_breakthroughs
                ),
                "integrator": self.brain_a.integrator,
                "glial_tension_a": round(self.brain_a.mean_glial_tension, 3),
                "glial_tension_b": round(self.brain_b.mean_glial_tension, 3),
                "glial_ood_a": round(self.brain_a.glial_ood_score, 3),
                "glial_ood_b": round(self.brain_b.glial_ood_score, 3),
                "glial_bypasses": self.brain_a.glial_emergency_bypasses + self.brain_b.glial_emergency_bypasses,
                "sheaf_energy_a": round(self.brain_a.last_sheaf_energy, 3),
                "sheaf_energy_b": round(self.brain_b.last_sheaf_energy, 3),
                "sheaf_outlier_a": self.brain_a.last_sheaf_outlier,
                "sheaf_outlier_b": self.brain_b.last_sheaf_outlier,
                "prime_graph_gap": round(
                    max(
                        float(self.brain_a.wave_bus.prime_detector.last_gap),
                        float(self.brain_b.wave_bus.prime_detector.last_gap),
                    ),
                    6,
                ),
                "prime_bias_alert": bool(
                    self.brain_a.wave_bus.prime_detector.bias_alert_active
                    or self.brain_b.wave_bus.prime_detector.bias_alert_active
                ),
                "sleep_kappa_a": round(self.brain_a.sleep.drift_tracker.last_kappa, 3),
                "sleep_kappa_b": round(self.brain_b.sleep.drift_tracker.last_kappa, 3),
                "vision_disparity_a": round(self.brain_a.last_visual_disparity, 3),
                "vision_disparity_b": round(self.brain_b.last_visual_disparity, 3),
                "vision_acc_a": round(self.brain_a.last_visual_acc, 3),
                "vision_acc_b": round(self.brain_b.last_visual_acc, 3),
                "pixel_only": self.pixel_only,
                "rss_mib": round(_process_rss_mib(), 1),
                "llm": self.llm_bridge.snapshot(),
                "lexicon": self._lexicon_telemetry(),
            },
            "milestones": list(self.milestones[-16:]),
            "room": {
                "layout": self.layout,
                "width": self.width,
                "height": self.height,
                "wall_y": self.wall_y,
                "wall_x": self.wall_x,
                "walls": (
                    [
                        {"axis": "h", "pos": self.wall_y, "gaps": [list(gp) for gp in self.h_gaps]},
                        {"axis": "v", "pos": self.wall_x, "gaps": [list(gp) for gp in self.v_gaps]},
                    ]
                    if self.wall_x is not None
                    else [{"axis": "h", "pos": self.wall_y, "gaps": [list(gp) for gp in self.h_gaps]}]
                ),
                "objects": [
                    {"name": o.name, "color": o.color, "pos": list(o.pos), "kind": o.kind, "locked": o.locked}
                    for o in self.objects
                ],
            },
            "brain_a": self.brain_a.snapshot_telemetry(),
            "brain_b": self.brain_b.snapshot_telemetry(),
            "dialogue": list(self.dialogue_log[-60:]),
            "overlap_count": self.channel.turn_ctrl.overlap_count,
        }
        # O(1) overnight-safe ring buffers (strip large base64 eyes from archived history)
        hist_frame = dict(frame)
        for bk in ("brain_a", "brain_b"):
            b_copy = dict(hist_frame[bk])  # type: ignore[arg-type]
            if isinstance(b_copy.get("vision"), dict):
                v_copy = dict(b_copy["vision"])
                v_copy["eye_l"] = ""
                v_copy["eye_r"] = ""
                b_copy["vision"] = v_copy
            hist_frame[bk] = b_copy
        self.history.append(hist_frame)
        if len(self.history) > 32:
            self.history = self.history[-32:]
        if len(self.dialogue_log) > 1000:
            self.dialogue_log = self.dialogue_log[-1000:]
        if len(self.milestones) > 100:
            self.milestones = self.milestones[-100:]
        return frame

    def step(self) -> Dict[str, object]:
        """Advance world by 1 tick (autonomous closed-loop by default)."""
        if self.mode == "autonomous":
            return self._step_autonomous()
        return self._step_scripted()

    def _step_scripted(self) -> Dict[str, object]:
        """Legacy scripted 24-tick verification choreography (explicit opt-in only)."""
        self.step_num += 1
        t = self.step_num
        self.agent_a._last_step_seen = t
        self.agent_b._last_step_seen = t
        phi_prev_a = self.agent_a.last_belief_phi.clone()
        phi_prev_b = self.agent_b.last_belief_phi.clone()
        prev_known_door_a = self.agent_a.belief.known_door_color
        prev_known_door_b = self.agent_b.belief.known_door_color
        self.brain_a.drives.step_metabolism(dh=0.014, dt=0.018)
        self.brain_b.drives.step_metabolism(dh=0.018, dt=0.013)
        self.brain_a.sleep.astro.accumulate_wake(bus_energy=0.45, cf_err_sq=0.18, r_sync=0.65, dt=1.0)
        self.brain_b.sleep.astro.accumulate_wake(bus_energy=0.42, cf_err_sq=0.15, r_sync=0.68, dt=1.0)
        va = [0.0, 0.0]
        vb = [0.0, 0.0]
        sal_a = {"sensory_colliculus": 0.45, "ventral_what": 0.55, "dorsal_where": 0.50, "trn_thalamic_gate": 0.60}
        sal_b = {"sensory_colliculus": 0.40, "ventral_what": 0.50, "dorsal_where": 0.55, "trn_thalamic_gate": 0.58}
        event = ""
        da_a = 0.0
        da_b = 0.0
        d_prev_a = self.brain_a.drives.drive_cost()
        d_prev_b = self.brain_b.drives.drive_cost()
        phase_idx = (t - 1) % 24
        if phase_idx == 0:
            self._emit_turn(self.brain_a, self.brain_b, "me thirsty" if self.taught_d6 else "me need drink", self.rel_b)
            event = "BARTER_REQUEST_A"
        elif phase_idx == 1:
            self._emit_turn(self.brain_b, self.brain_a, "me have drink here", self.rel_a)
            event = "BARTER_OFFER_B"
        elif phase_idx == 6:
            self._emit_turn(self.brain_b, self.brain_a, "give you drink", self.rel_a)
            self.brain_a.drives.thirst = max(0.08, self.brain_a.drives.thirst - 0.55)
            self.brain_b.drives.hunger = max(0.10, self.brain_b.drives.hunger - 0.45)
            da_a = compute_vta_rpe(d_prev_a, self.brain_a.drives.drive_cost(), in_contingent_social_window=True)
            da_b = compute_vta_rpe(d_prev_b, self.brain_b.drives.drive_cost(), d_prev_a, self.brain_a.drives.drive_cost(), in_contingent_social_window=True)
            event = "PROSOCIAL_BARTER_SUCCESS"
        elif phase_idx == 11:
            utt, _ = rsa_select_utterance(
                target_id="blue_key",
                candidates=("key", "blue key"),
                candidate_semantics={"key": {"blue_key": 1.0, "red_key": 1.0}, "blue key": {"blue_key": 1.0, "red_key": 0.0}},
                partner_prior={"blue_key": 0.5, "red_key": 0.5},
            )
            self._emit_turn(self.brain_a, self.brain_b, f"where {utt} ?", self.rel_b)
            event = "RSA_QUERY_BLUE_KEY"
        elif phase_idx == 15:
            self._emit_turn(self.brain_b, self.brain_a, "wait", self.rel_a)
            self.brain_a.sleep.mode = "NREM"
            self.brain_a.sleep.astro.clear_nrem(dt_nrem=2.2, rho_compacted=0.45)
            event = "NREM_SHY_AND_GROWTH"
        else:
            self.brain_a.sleep.mode = "WAKE"
            va = [0.25 if (t % 4 < 2) else -0.25, 0.0]
            vb = [-0.25 if (t % 4 < 2) else 0.25, 0.0]
            event = "SCRIPTED_EXPLORE"
        self.brain_a.step_brain(saliences=sal_a, velocity=va)
        self.brain_b.step_brain(saliences=sal_b, velocity=vb)
        self.brain_a.last_da_rpe = da_a
        self.brain_b.last_da_rpe = da_b
        frame = {
            "step": self.step_num,
            "stage": self.stage,
            "mode": self.mode,
            "control_mode": self.control_mode,
            "event": event,
            "learning": {"grounded_acc": 1.0, "total_acc": 1.0, "attempts": t, "barters": 0, "doors_opened": 0, "cb_err": 0.0},
            "milestones": list(self.milestones[-16:]),
            "room": {
                "width": self.width,
                "height": self.height,
                "wall_y": 2,
                "objects": [{"name": o.name, "color": o.color, "pos": list(o.pos), "kind": o.kind, "locked": o.locked} for o in self.objects],
            },
            "brain_a": self.brain_a.snapshot_telemetry(),
            "brain_b": self.brain_b.snapshot_telemetry(),
            "dialogue": list(self.dialogue_log[-60:]),
            "overlap_count": self.channel.turn_ctrl.overlap_count,
        }
        self.history.append(frame)
        if len(self.history) > 256:
            self.history = self.history[-256:]
        if len(self.dialogue_log) > 1000:
            self.dialogue_log = self.dialogue_log[-1000:]
        return frame

    def _lexicon_telemetry(self) -> Dict[str, object]:
        """Compact live Lexicon, A<->B word alignment & certified Holon hint snapshot."""
        base_words = sorted(self.agent_a.vocab[:32])
        taught: List[Dict[str, object]] = []
        with torch.no_grad():
            for w, defn in sorted(self.custom_aliases.items()):
                cos_ab = 0.0
                ia = self.agent_a.word_to_idx.get(w)
                ib = self.agent_b.word_to_idx.get(w)
                if ia is not None and ib is not None:
                    va = self.agent_a.w_vocal[:, ia].detach().to(dtype=torch.float32)
                    vb = self.agent_b.w_vocal[:, ib].detach().to(dtype=torch.float32)
                    na = float(va.norm().item())
                    nb = float(vb.norm().item())
                    if na > 1e-8 and nb > 1e-8:
                        cos_ab = float(torch.dot(va / na, vb / nb).item())
                taught.append({"word": w, "definition": defn, "cos_ab": round(cos_ab, 3)})
        cert_mems: List[Dict[str, object]] = []
        for lbl, br in (("A", self.brain_a), ("B", self.brain_b)):
            lex_h = br.holons.get("LexicalSemanticHolon")
            if lex_h is not None:
                for entry in lex_h.list_certified_hints(limit=8):
                    cert_mems.append(
                        {"brain": lbl, "hint": str(entry["hint"]), "ch": int(entry["channel_id"])}
                    )
        return {
            "base_words": base_words,
            "taught": taught,
            "certified_memories": cert_mems[:16],
        }

    def run_4d_hyper_room_check(self, path_steps: Sequence[Tuple[float, float, float, float]] | None = None) -> Dict[str, float]:
        """Optional Aflalo-Ambinder 4D occluded hyper-maze path-integration OOD check."""
        from holofield.connectome import ToroidalGridAttractor

        moves = path_steps or (
            (1.0, 0.0, 0.0, 0.0),
            (0.0, 1.0, 0.0, 0.0),
            (0.0, 0.0, 1.0, 0.0),
            (0.0, 0.0, 0.0, 2.0),  # bypass locked 3D barrier via 4th axis w
            (-1.0, 0.0, 0.0, 0.0),
        )
        torus_4d = ToroidalGridAttractor(spatial_dim=4, moduli=(5, 7, 11))
        for mv in moves:
            torus_4d.step_velocity(mv)
        origin_vec = torus_4d.origin_vector()
        expected = [-sum(m[i] for m in moves) for i in range(4)]
        err = max(abs(a - b) for a, b in zip(origin_vec, expected))
        return {"max_norm_err": torus_4d.max_norm_err(), "origin_err": err}


__all__ = [
    "WorldMode",
    "ControlMode",
    "WorldObject",
    "DualMarmosetWorld",
]
