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
"""Phase 1 Dual-Marmoset Virtual World: 2D occluded barter, sleep handoff & lock-and-lever.

Couples two independent Layer 2 CommunicatingMarmoset brains strictly across a plain UTF-8
SharedTextChannel (zero shared weights, zero tensor telepathy), plus an optional D=4
occluded hyper-maze path-integration OOD check (Aflalo & Graziano, 2008; Ambinder et al., 2009).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import torch

from holofield import SplitStreamRNG
from holofield.connectome import MarmosetBrain
from holofield.grounded_language import (
    GroundedGHRRCodec,
    HumanTranscriptJudge,
    LexicalAnchorMemory,
    SharedTextChannel,
    SourceReliabilityTracker,
    deictic_holonomy_swap,
    rsa_select_utterance,
)
from holofield.growth import CriticalPeriodController, birth_dual_gradmax_spinor
from holofield.neuromodulation import compute_vta_rpe


@dataclass
class WorldObject:
    name: str
    color: str
    pos: Tuple[int, int]
    kind: str  # "food", "drink", "key", "door", "danger", "lever"
    locked: bool = False


class DualMarmosetWorld:
    """Seeded 2D occluded room running D0 -> D6 developmental episodes with telemetry."""

    def __init__(
        self,
        width: int = 8,
        height: int = 6,
        seed: int = 20261227,
        stage: str = "D5",
    ) -> None:
        self.width = width
        self.height = height
        self.stage = stage
        self.rng = SplitStreamRNG(seed=seed)

        self.brain_a = MarmosetBrain(name="Marmoset-A", layer=2, seed=self.rng.subseed("agent_a"))
        self.brain_b = MarmosetBrain(name="Marmoset-B", layer=2, seed=self.rng.subseed("agent_b"))
        self.brain_a.position = [1.0, 2.0]
        self.brain_b.position = [6.0, 3.0]
        self.brain_a.drives.hunger = 0.20
        self.brain_a.drives.thirst = 0.72
        self.brain_b.drives.hunger = 0.74
        self.brain_b.drives.thirst = 0.18

        self.codec = GroundedGHRRCodec(n_blocks=512, seed=seed)
        self.channel = SharedTextChannel()
        self.judge = HumanTranscriptJudge()
        self.cp_ctrl = CriticalPeriodController(surprise_eps=0.15, required_stable_cycles=2)
        self.lex_a = LexicalAnchorMemory(d_k=64, seed=self.rng.subseed("agent_a"))
        self.lex_b = LexicalAnchorMemory(d_k=64, seed=self.rng.subseed("agent_b"))
        self.rel_a = SourceReliabilityTracker()
        self.rel_b = SourceReliabilityTracker()

        self.objects: List[WorldObject] = [
            WorldObject("food", "red", (6, 2), "food"),
            WorldObject("drink", "blue", (2, 4), "drink"),
            WorldObject("key", "blue", (5, 4), "key"),
            WorldObject("door", "red", (4, 0), "door", locked=True),
            WorldObject("danger", "red", (3, 3), "danger"),
        ]
        self.step_num: int = 0
        self.taught_d6: bool = False
        self.history: List[Dict[str, object]] = []
        self.dialogue_log: List[Dict[str, object]] = []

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
        self.taught_d6 = True
        self.stage = "D6"
        return {"agent_a": [ra1, ra2], "agent_b": [rb1, rb2]}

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
        row = {
            "step": self.step_num,
            "stage": self.stage,
            "speaker": speaker.name,
            "text": text,
            "deictic_swap": deictic_holonomy_swap(text),
            "src_tag": src_tag,
            "vigilance": round(vig, 3),
        }
        self.dialogue_log.append(row)
        return vig

    def step(self) -> Dict[str, object]:
        """Advance world + both independent Marmoset brains + antiphase dialogue by 1 tick."""
        self.step_num += 1
        t = self.step_num
        self.brain_a.drives.step_metabolism(dh=0.014, dt=0.018)
        self.brain_b.drives.step_metabolism(dh=0.018, dt=0.013)

        # Accumulate saturating astrocytic adenosine A(t) during Wake
        self.brain_a.sleep.astro.accumulate_wake(bus_energy=0.45, cf_err_sq=0.18, r_sync=0.65, dt=1.0)
        self.brain_b.sleep.astro.accumulate_wake(bus_energy=0.42, cf_err_sq=0.15, r_sync=0.68, dt=1.0)

        # Default subtle movement patrol / approaching objects
        va = [0.0, 0.0]
        vb = [0.0, 0.0]
        sal_a = {"sensory_colliculus": 0.45, "ventral_what": 0.55, "dorsal_where": 0.50, "trn_thalamic_gate": 0.60}
        sal_b = {"sensory_colliculus": 0.40, "ventral_what": 0.50, "dorsal_where": 0.55, "trn_thalamic_gate": 0.58}

        # Scripted cooperative scenarios exercising all curriculum stages D0 -> D6
        event = ""
        da_a = 0.0
        da_b = 0.0
        d_prev_a = self.brain_a.drives.drive_cost()
        d_prev_b = self.brain_b.drives.drive_cost()

        phase_idx = (t - 1) % 24
        if phase_idx == 0:
            txt = "me thirsty" if self.taught_d6 else "me need drink"
            self._emit_turn(self.brain_a, self.brain_b, txt, self.rel_b)
            sal_a.update({"interoceptive_drive": 0.90, "vocal_text_production": 0.92, "granular_pfc_planner": 0.78})
            sal_b.update({"auditory_text_comprehension": 0.88, "social_other_tracker": 0.82})
            event = "BARTER_REQUEST_A"
        elif phase_idx == 1:
            self._emit_turn(self.brain_b, self.brain_a, "me have drink here", self.rel_a)
            sal_b.update({"ventral_what": 0.78, "vocal_text_production": 0.90})
            sal_a.update({"auditory_text_comprehension": 0.86, "social_other_tracker": 0.80})
            event = "BARTER_OFFER_B"
        elif phase_idx == 2:
            self._emit_turn(self.brain_a, self.brain_b, "you where ?", self.rel_b)
            sal_a.update({"granular_pfc_planner": 0.92, "dorsal_where": 0.76, "vocal_text_production": 0.88})
            sal_b.update({"auditory_text_comprehension": 0.85, "dorsal_where": 0.80})
            event = "EPISTEMIC_QUERY_A"
        elif phase_idx == 3:
            self._emit_turn(self.brain_b, self.brain_a, "me east", self.rel_a)
            sal_b.update({"dorsal_where": 0.88, "vocal_text_production": 0.86})
            sal_a.update({"auditory_text_comprehension": 0.88, "parietal_numeric_compute": 0.75})
            event = "SPATIAL_REPLY_B"
        elif phase_idx == 4:
            va = [0.6, 0.2]
            vb = [-0.5, 0.0]
            self._emit_turn(self.brain_a, self.brain_b, "go east", self.rel_b)
            sal_a.update({"basal_action_gate": 0.88, "dorsal_where": 0.82})
            event = "APPROACH_BARTER"
        elif phase_idx == 6:
            self._emit_turn(self.brain_b, self.brain_a, "give you drink", self.rel_a)
            self.brain_a.drives.thirst = max(0.08, self.brain_a.drives.thirst - 0.55)
            self.brain_b.drives.hunger = max(0.10, self.brain_b.drives.hunger - 0.45)
            self.rel_a.observe_outcome(True)
            self.rel_b.observe_outcome(True)
            da_a = compute_vta_rpe(d_prev_a, self.brain_a.drives.drive_cost(), in_contingent_social_window=True)
            da_b = compute_vta_rpe(d_prev_b, self.brain_b.drives.drive_cost(), d_prev_a, self.brain_a.drives.drive_cost(), in_contingent_social_window=True)
            # Three-factor OMP-1 myelin thickening on rewarded coalition tracts
            for g_name in ("auditory_text_comprehension", "vocal_text_production", "social_other_tracker"):
                idx_a = self.brain_a.ganglion_index[g_name]
                idx_b = self.brain_b.ganglion_index[g_name]
                self.brain_a.wave_bus.update_omp1_myelin(idx_a, phase_lag_sin=-0.85, da_rpe=da_a, in_coalition=True)
                self.brain_b.wave_bus.update_omp1_myelin(idx_b, phase_lag_sin=-0.85, da_rpe=da_b, in_coalition=True)
            self.brain_a.opal.update(0, da_a, 1.0)
            self.brain_b.opal.update(0, da_b, 1.0)
            sal_a.update({"interoceptive_drive": 0.85, "basal_action_gate": 0.90, "social_other_tracker": 0.88})
            sal_b.update({"basal_action_gate": 0.86, "social_other_tracker": 0.92})
            event = "PROSOCIAL_BARTER_SUCCESS"
        elif phase_idx == 7:
            self._emit_turn(self.brain_a, self.brain_b, "done yes", self.rel_b)
            event = "CONFIRM_DONE"
        elif phase_idx == 10:
            self._emit_turn(self.brain_a, self.brain_b, "door locked north", self.rel_b)
            sal_a.update({"ventral_what": 0.84, "cerebellar_predictor": 0.88, "granular_pfc_planner": 0.85})
            event = "LOCK_DISCOVERED"
        elif phase_idx == 11:
            # 1-step RSA decides whether 'blue key' vs 'key' is needed
            utt, _ = rsa_select_utterance(
                target_id="blue_key",
                candidates=("key", "blue key"),
                candidate_semantics={
                    "key": {"blue_key": 1.0, "red_key": 1.0},
                    "blue key": {"blue_key": 1.0, "red_key": 0.0},
                },
                partner_prior={"blue_key": 0.5, "red_key": 0.5},
            )
            self._emit_turn(self.brain_a, self.brain_b, f"where {utt} ?", self.rel_b)
            sal_a.update({"granular_pfc_planner": 0.95, "parietal_numeric_compute": 0.80})
            event = "RSA_QUERY_BLUE_KEY"
        elif phase_idx == 12:
            self._emit_turn(self.brain_b, self.brain_a, "see blue key there", self.rel_a)
            sal_b.update({"ventral_what": 0.88, "dorsal_where": 0.85, "vocal_text_production": 0.90})
            event = "KEY_LOCATED"
        elif phase_idx == 14:
            self._emit_turn(self.brain_a, self.brain_b, "me tired", self.rel_b)
            self.brain_a.sleep.astro.buf[:, 1] = 0.78
            event = "SLEEP_HANDOFF_START"
        elif phase_idx == 15:
            self._emit_turn(self.brain_b, self.brain_a, "wait", self.rel_a)
            # Marmoset-A runs NREM-SHY + Dual GradMax growth step
            self.brain_a.sleep.mode = "NREM"
            self.brain_a.sleep.astro.clear_nrem(dt_nrem=2.2, rho_compacted=0.45)
            birth_dual_gradmax_spinor(self.brain_a.ganglia["granular_pfc_planner"])
            self.cp_ctrl.update(self.brain_a.ganglia["sensory_colliculus"], ema_surprise=0.05, procrustes_err=0.02)
            event = "NREM_SHY_AND_GROWTH"
        elif phase_idx == 16:
            self.brain_a.sleep.mode = "WAKE"
            self._emit_turn(self.brain_a, self.brain_b, "press blue now", self.rel_b)
            event = "COOP_PRESS"
        elif phase_idx == 17:
            self._emit_turn(self.brain_b, self.brain_a, "press blue done", self.rel_a)
            for obj in self.objects:
                if obj.kind == "door":
                    obj.locked = False
            da_a = 0.55
            da_b = 0.55
            event = "DOOR_OPENED"
        elif phase_idx == 18:
            self._emit_turn(self.brain_a, self.brain_b, "door open north then go north", self.rel_b)
            va = [0.0, -0.5]
            vb = [0.0, -0.4]
            self.brain_a.wave_bus.update_omp1_myelin(
                self.brain_a.ganglion_index["granular_pfc_planner"], phase_lag_sin=-0.9, da_rpe=0.5, in_coalition=True
            )
            self.brain_b.wave_bus.update_omp1_myelin(
                self.brain_b.ganglion_index["parietal_numeric_compute"], phase_lag_sin=-0.9, da_rpe=0.5, in_coalition=True
            )
            event = "SEQUENCE_EXECUTION"
        elif phase_idx == 20:
            self._emit_turn(self.brain_b, self.brain_a, "danger here", self.rel_a)
            self.brain_a.opal.update(3, -0.85, 1.0)
            da_a = -0.85
            sal_a.update({"sensory_colliculus": 0.96, "basal_action_gate": 0.92})
            event = "DANGER_D2_AVOID"
        elif phase_idx == 22:
            if not self.taught_d6 and t >= 20:
                self.teach_d6()
                event = "STAGE_D6_LIVE_TEACH"
            else:
                va = [-0.4, 0.2]
                vb = [0.4, -0.1]
                event = "EXPLORE"
        else:
            va = [0.25 if (t % 4 < 2) else -0.25, 0.15 if (t % 6 < 3) else -0.15]
            vb = [-0.25 if (t % 4 < 2) else 0.25, -0.15 if (t % 6 < 3) else 0.15]
            event = "EXPLORE"

        # Clamp positions inside 2D room bounds
        self.brain_a.step_brain(saliences=sal_a, velocity=va)
        self.brain_b.step_brain(saliences=sal_b, velocity=vb)
        self.brain_a.position[0] = max(0.3, min(self.width - 0.3, self.brain_a.position[0]))
        self.brain_a.position[1] = max(0.3, min(self.height - 0.3, self.brain_a.position[1]))
        self.brain_b.position[0] = max(0.3, min(self.width - 0.3, self.brain_b.position[0]))
        self.brain_b.position[1] = max(0.3, min(self.height - 0.3, self.brain_b.position[1]))
        self.brain_a.last_da_rpe = da_a
        self.brain_b.last_da_rpe = da_b

        frame = {
            "step": self.step_num,
            "stage": self.stage,
            "event": event,
            "room": {
                "width": self.width,
                "height": self.height,
                "objects": [
                    {"name": o.name, "color": o.color, "pos": list(o.pos), "kind": o.kind, "locked": o.locked}
                    for o in self.objects
                ],
            },
            "brain_a": self.brain_a.snapshot_telemetry(),
            "brain_b": self.brain_b.snapshot_telemetry(),
            "dialogue": list(self.dialogue_log[-18:]),
            "overlap_count": self.channel.turn_ctrl.overlap_count,
        }
        self.history.append(frame)
        return frame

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
    "WorldObject",
    "DualMarmosetWorld",
]
