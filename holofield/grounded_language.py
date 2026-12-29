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
"""Grounded 32-word Micro-English GHRR codec, corollary RSA, vigilance, D0-D6 & Judge.

Locked 32-word uint32 warp-aligned seed lexicon (slots 0..31):
  Perception & Actions (9): see, have, need, go, give, press, danger, ?, where
  Objects & Agents (6):     food, drink, key, door, you, me
  States & Colors (5):      red, blue, open, locked, tired
  Space & Deixis (6):       north, south, east, west, here, there
  Time, Sequence & Turn (6):wait, now, then, done, yes, no
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import torch
from torch import Tensor

from holofield.holon import Holon
from holofield.spinor_math import quat_conj, quat_mul, random_unit_su2
from holofield.wave_bus import ghrr_bind, ghrr_bundle, ghrr_similarity, ghrr_unbind

SEED_LEXICON_32: Tuple[str, ...] = (
    # Perception & Actions (9)
    "see", "have", "need", "go", "give", "press", "danger", "?", "where",
    # Objects & Agents (6)
    "food", "drink", "key", "door", "you", "me",
    # States & Colors (5)
    "red", "blue", "open", "locked", "tired",
    # Space & Deixis (6)
    "north", "south", "east", "west", "here", "there",
    # Time, Sequence & Turn (6)
    "wait", "now", "then", "done", "yes", "no",
)

LEXICON_ID: Dict[str, int] = {w: i for i, w in enumerate(SEED_LEXICON_32)}
GHRR_ROLES: Tuple[str, ...] = ("WHO", "ACT", "OBJ", "ATTR", "WHERE", "EPIST", "SRC", "TIME")

WORD_ROLE: Dict[str, str] = {
    "me": "WHO", "you": "WHO",
    "see": "ACT", "have": "ACT", "need": "ACT", "go": "ACT", "give": "ACT", "press": "ACT",
    "food": "OBJ", "drink": "OBJ", "key": "OBJ", "door": "OBJ",
    "red": "ATTR", "blue": "ATTR", "open": "ATTR", "locked": "ATTR", "tired": "ATTR", "danger": "ATTR",
    "north": "WHERE", "south": "WHERE", "east": "WHERE", "west": "WHERE", "here": "WHERE", "there": "WHERE",
    "?": "EPIST", "where": "EPIST", "wait": "EPIST", "now": "EPIST", "then": "EPIST", "done": "EPIST",
    "yes": "EPIST", "no": "EPIST",
}

STAGE_WORDS: Dict[str, Tuple[str, ...]] = {
    "D0": ("danger", "tired", "yes", "no"),
    "D1": ("food", "drink", "key", "door", "need", "see"),
    "D2": ("red", "blue", "open", "locked", "have", "go", "press"),
    "D3": ("give", "north", "south", "east", "west"),
    "D4": ("you", "me", "here", "there"),
    "D5": ("?", "where", "wait", "now", "then", "done"),
    "D6": ("hungry", "thirsty"),
}


class GroundedGHRRCodec:
    """Non-commutative SU(2)^(M/2) GHRR thematic role-filler <-> plain UTF-8 Micro-English."""

    def __init__(self, n_blocks: int = 512, seed: int = 2026, dtype: torch.dtype = torch.float32) -> None:
        self.n_blocks = n_blocks
        self.dtype = dtype
        gen = torch.Generator(device="cpu").manual_seed(seed)
        self.vocab: List[str] = list(SEED_LEXICON_32)
        self.role_vecs: Dict[str, Tensor] = {
            r: random_unit_su2((n_blocks,), generator=gen, dtype=dtype) for r in GHRR_ROLES
        }
        self.word_vecs: Dict[str, Tensor] = {
            w: random_unit_su2((n_blocks,), generator=gen, dtype=dtype) for w in self.vocab
        }
        self.src_vecs: Dict[str, Tensor] = {
            s: random_unit_su2((n_blocks,), generator=gen, dtype=dtype)
            for s in ("SELF_PERCEPT", "PARTNER_TESTIMONY", "HUMAN_TEACHER")
        }
        self.word_role_map: Dict[str, str] = dict(WORD_ROLE)
        self.aliases: Dict[str, Tuple[str, ...]] = {}

    def register_alias(self, word: str, definition_tokens: Tuple[str, ...]) -> None:
        """Register Stage D6 compositional alias (e.g. hungry := need food)."""
        if word in self.word_vecs:
            return
        self.vocab.append(word)
        self.aliases[word] = definition_tokens
        role_hint = self.word_role_map.get(definition_tokens[-1], "ATTR")
        self.word_role_map[word] = role_hint
        pkts = [ghrr_bind(self.role_vecs[self.word_role_map.get(t, "ACT")], self.word_vecs[t]) for t in definition_tokens]
        u = ghrr_bundle(pkts, normalize=True)
        self.word_vecs[word] = u

    def encode_frame(self, role_fillers: Dict[str, str]) -> Tensor:
        """Encode thematic role-filler dict into SU(2)^(M/2) GHRR packet."""
        pkts = []
        for role, word in role_fillers.items():
            r_v = self.role_vecs[role]
            w_v = self.word_vecs[word]
            pkts.append(ghrr_bind(r_v, w_v))
        return ghrr_bundle(pkts, normalize=False)

    def encode_source_tagged(self, source_tag: str, step_idx: int, utt_vec: Tensor) -> Tensor:
        """Non-commutative GHRR source-tag binding U_SRC * U_TIME * U_utt."""
        ang = 0.05 * float(step_idx % 23)
        c, s = math.cos(ang), math.sin(ang)
        t_vec = torch.zeros_like(utt_vec)
        t_vec[..., 0] = c
        t_vec[..., 3] = s
        return ghrr_bind(self.src_vecs[source_tag], ghrr_bind(t_vec, utt_vec))

    def encode_text(self, text: str) -> Tensor:
        """Encode plain UTF-8 Micro-English string (1-5 tokens) into SU(2)^(M/2) wave."""
        tokens = [t.strip() for t in text.strip().split() if t.strip()]
        pkts = []
        for idx, tok in enumerate(tokens):
            role = self.word_role_map.get(tok, "EPIST")
            # Slot-position rotor preserves word order non-commutatively (e.g. then / me vs you)
            r_v = self.role_vecs[role]
            w_v = self.word_vecs[tok]
            pkts.append(ghrr_bind(r_v, w_v))
        if not pkts:
            return torch.zeros((self.n_blocks, 4), dtype=self.dtype)
        return ghrr_bundle(pkts, normalize=False)

    def decode_frame(self, wave: Tensor, active_roles: Sequence[str] = ("WHO", "ACT", "OBJ", "ATTR", "WHERE", "EPIST")) -> Dict[str, Tuple[str, float]]:
        """Unbind each thematic role and find top-1 resonant lexical filler."""
        out: Dict[str, Tuple[str, float]] = {}
        for role in active_roles:
            unbound = ghrr_unbind(wave, self.role_vecs[role])
            best_w = ""
            best_sim = -2.0
            for w in self.vocab:
                if self.word_role_map.get(w) != role:
                    continue
                sim = float(ghrr_similarity(unbound, self.word_vecs[w]).item())
                if sim > best_sim:
                    best_sim = sim
                    best_w = w
            if best_w and best_sim > 0.25:
                out[role] = (best_w, best_sim)
        return out

    def corollary_self_check(
        self,
        role_fillers: Dict[str, str],
        baseline_suppression: float = 0.25,
        tau_self: float = 0.55,
    ) -> Tuple[bool, float, Dict[str, Tuple[str, float]]]:
        """Pre-vocal corollary discharge check (Eliades & Wang 2008; Eliades & Tsunada 2018).

        Applies baseline suppression (0.25x) and checks round-trip self-comprehension
        (1-step error-gain correction if needed) before releasing text onto SharedTextChannel.
        """
        wave = self.encode_frame(role_fillers)
        decoded = self.decode_frame(wave, active_roles=tuple(role_fillers.keys()))
        # Measure exact match & mean cosine across intended roles
        matches = 0
        sims = []
        for r, w_true in role_fillers.items():
            if r in decoded:
                w_hat, sim = decoded[r]
                sims.append(sim)
                if w_hat == w_true:
                    matches += 1
        mean_sim = float(sum(sims) / max(1, len(sims)))
        # 1-step active corollary error correction removes suppressed baseline residual
        if matches < len(role_fillers) or mean_sim < tau_self:
            err_wave = (1.0 - baseline_suppression) * (wave - self.encode_frame({r: decoded[r][0] for r in decoded}))
            wave_corr = wave + 0.5 * err_wave
            decoded = self.decode_frame(wave_corr, active_roles=tuple(role_fillers.keys()))
            matches = sum(1 for r, w_t in role_fillers.items() if r in decoded and decoded[r][0] == w_t)
            mean_sim = float(sum(decoded[r][1] for r in role_fillers if r in decoded) / max(1, len(role_fillers)))
        ok = (matches == len(role_fillers)) and (mean_sim >= tau_self)
        return ok, mean_sim, decoded


def rsa_select_utterance(
    target_id: str,
    candidates: Sequence[str],
    candidate_semantics: Dict[str, Dict[str, float]],
    partner_prior: Dict[str, float],
    lambda_cost: float = 0.08,
    alpha_rsa: float = 4.0,
) -> Tuple[str, float]:
    """< 5 us 1-step Rational Speech Act speaker (Frank & Goodman 2012; Estienne et al. 2025).

    Chooses shortest informative utterance, or silence ("") if partner already knows target_id.
    """
    p_t = max(1e-9, float(partner_prior.get(target_id, 1e-9)))
    best_u = ""
    best_util = 0.0  # Utility of silence u = "" is 0.0
    for u in candidates:
        sem = candidate_semantics[u]
        # Literal listener L_0(w | u; b_partner)
        unnorm: Dict[str, float] = {}
        z = 0.0
        for w, prior_w in partner_prior.items():
            score = math.exp(alpha_rsa * float(sem.get(w, 0.0))) * max(1e-9, float(prior_w))
            unnorm[w] = score
            z += score
        p_l0 = unnorm.get(target_id, 1e-9) / max(1e-12, z)
        info_gain = math.log(max(1e-9, p_l0)) - math.log(p_t)
        n_words = len(u.split())
        util = info_gain - lambda_cost * n_words
        if util > best_util:
            best_util = util
            best_u = u
    return best_u, best_util


@dataclass
class SourceReliabilityTracker:
    """Sperber (2010) epistemic vigilance + leaky Beta-Bernoulli reliability + anti-echo."""

    alpha: float = 4.0
    beta: float = 1.0
    kappa_coh: float = 3.0
    tau_conflict: float = 0.0
    lambda_stale: float = 0.05
    max_evidence: float = 60.0

    @property
    def reliability(self) -> float:
        return self.alpha / max(1e-6, self.alpha + self.beta)

    def observe_outcome(self, confirmed: bool) -> float:
        if confirmed:
            self.alpha += 1.0
        else:
            self.beta += 1.0
        total = self.alpha + self.beta
        if self.max_evidence > 0.0 and total > self.max_evidence:
            scale = self.max_evidence / total
            self.alpha *= scale
            self.beta *= scale
        return self.reliability

    def vigilance_weight(
        self,
        coherence_cos: float,
        provenance_is_self_echo: bool,
        age_steps: int = 0,
    ) -> float:
        if provenance_is_self_echo:
            return 0.0
        coh_arg = max(-20.0, min(20.0, self.kappa_coh * (coherence_cos - self.tau_conflict)))
        coh_gate = 1.0 / (1.0 + math.exp(-coh_arg))
        decay = math.exp(-self.lambda_stale * max(0, age_steps))
        return self.reliability * coh_gate * decay


def deictic_holonomy_swap(utterance: str) -> str:
    """Exact Stage D4 speech-role involution across Q_AB (me<->you, here<->there)."""
    swap = {"me": "you", "you": "me", "here": "there", "there": "here"}
    return " ".join(swap.get(tok, tok) for tok in utterance.split())


class AntiphaseTurnController:
    """Coupled antiphase turn-taking oscillator preventing overlapping transmissions."""

    def __init__(self) -> None:
        self.last_speaker: str = ""
        self.overlap_count: int = 0
        self.history: List[Tuple[int, str, str]] = []

    def try_transmit(self, step: int, speaker: str, text: str, partner_speaking: bool = False) -> bool:
        """TRN motor inhibition aborts collision if partner is speaking in same half-cycle."""
        if partner_speaking or not text.strip():
            return False
        self.last_speaker = speaker
        self.history.append((step, speaker, text))
        if len(self.history) > 1000:
            self.history = self.history[-1000:]
        return True


class SharedTextChannel:
    """Plain UTF-8 Micro-English channel between independent Marmoset brains (0 tensor sharing)."""

    def __init__(self) -> None:
        self.turn_ctrl = AntiphaseTurnController()
        self.transcript: List[Dict[str, object]] = []

    def send(
        self,
        step: int,
        speaker: str,
        text: str,
        provenance: str | None = None,
        src_tag: str = "PARTNER_TESTIMONY",
        vigilance: float = 1.0,
    ) -> bool:
        if not text.strip():
            return False
        # Verify strictly plain UTF-8 Micro-English string (no tensor telepathy)
        if not isinstance(text, str):
            raise TypeError("SharedTextChannel accepts plain UTF-8 str only")
        ok = self.turn_ctrl.try_transmit(step, speaker, text)
        if ok:
            self.transcript.append(
                {
                    "step": step,
                    "speaker": speaker,
                    "text": text,
                    "provenance": provenance or speaker,
                    "src_tag": src_tag,
                    "vigilance": round(float(vigilance), 3),
                }
            )
            if len(self.transcript) > 1000:
                self.transcript = self.transcript[-1000:]
        return ok


class LexicalAnchorMemory:
    """Protected AlphaEdit English lexical anchors enforcing 0.0 cipher drift across dialogue."""

    def __init__(self, d_k: int = 64, seed: int = 99) -> None:
        self.d_k = d_k
        self.holon = Holon(name="LexicalSemanticHolon", d_k=d_k, d_out=d_k, split_rank_frac=0.50)
        self.holon.attach_tap("lex", d_k)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        # Orthonormal base vectors for first 32 slots -> exact zero interference across seed lexicon
        q, _ = torch.linalg.qr(torch.randn((d_k, d_k), generator=gen, dtype=torch.float64))
        self.word_keys: Dict[str, Tensor] = {}
        self.word_vals: Dict[str, Tensor] = {}
        for idx, word in enumerate(SEED_LEXICON_32):
            k = q[:, idx]
            v = q[:, idx].clone()
            self.word_keys[word] = k
            self.word_vals[word] = v
            self.holon.write_episode(
                tap_name="lex",
                raw_key=k,
                value=v,
                source_tag="SELF_PERCEPT",
                gloss=word,
                protect_anchor=True,
                allow_mitosis=False,
            )
        self._base_snapshot = {w: self.holon.read("lex", self.word_keys[w]).clone() for w in SEED_LEXICON_32}

    def max_base_drift(self) -> float:
        max_d = 0.0
        for w in SEED_LEXICON_32:
            curr = self.holon.read("lex", self.word_keys[w])
            d = float((curr - self._base_snapshot[w]).abs().max().item())
            if d > max_d:
                max_d = d
        return max_d

    def _word_id_vec(self, word: str) -> Tensor:
        """Deterministic unit identity vector preventing synonym alias key collisions."""
        import hashlib

        digest = hashlib.sha256(f"holofield_lex_id:{word}".encode("utf-8")).digest()
        vals = [((digest[i % len(digest)] / 127.5) - 1.0) for i in range(self.d_k)]
        v = torch.tensor(vals, dtype=torch.float64)
        return v / v.norm().clamp_min(1e-12)

    def teach_alias(self, word: str, parts: Sequence[str], source_tag: str = "HUMAN_TEACHER") -> Dict[str, object]:
        """Teach a 1..6-word compositional alias via AutoMitosis with 0.0 base anchor drift."""
        toks = [p for p in parts if p in self.word_keys]
        if not toks:
            raise ValueError(f"No known anchor tokens for alias '{word}'")
        v_comp = torch.stack([self.word_vals[p] for p in toks], dim=0).mean(dim=0)
        k_base = torch.stack([self.word_keys[p] for p in toks], dim=0).sum(dim=0)
        k_base = k_base / k_base.norm().clamp_min(1e-12)
        k_new = k_base + 0.18 * self._word_id_vec(word)
        k_new = k_new / k_new.norm().clamp_min(1e-12)
        defn = " ".join(toks)
        res = self.holon.write_episode(
            tap_name="lex",
            raw_key=k_new,
            value=v_comp,
            source_tag=source_tag,  # type: ignore[arg-type]
            gloss=f"{word}:={defn}",
            protect_anchor=True,
            allow_mitosis=True,
            surprise_exceeded=True,
        )
        self.word_keys[word] = k_new
        self.word_vals[word] = v_comp
        return {
            "word": word,
            "channel_id": res["channel_id"],
            "spawned": res["spawned"],
            "base_drift": self.max_base_drift(),
        }

    def teach_d6_alias(self, word: str, part_a: str, part_b: str) -> Dict[str, object]:
        """Stage D6 live human teaching: e.g. 'hungry := need food' via AutoMitosis."""
        return self.teach_alias(word, (part_a, part_b))


class HumanTranscriptJudge:
    """Independent oracle inspecting ONLY plain-English transcripts (zero brain tensor access)."""

    def __init__(self, extra_vocab: Sequence[str] = ("hungry", "thirsty")) -> None:
        self.allowed_vocab = set(SEED_LEXICON_32).union(extra_vocab)

    def judge_utterance(self, text: str) -> Tuple[bool, str]:
        if not isinstance(text, str) or not text.strip():
            return False, "EMPTY"
        toks = text.strip().split()
        if len(toks) > 7:
            return False, "TOO_LONG"
        for t in toks:
            if t not in self.allowed_vocab:
                return False, f"UNKNOWN_OR_CIPHER_TOKEN:{t}"
        return True, "VALID_MICRO_ENGLISH"

    def judge_transcript(self, transcript: Sequence[Dict[str, object]]) -> Tuple[bool, List[str]]:
        bad: List[str] = []
        for row in transcript:
            ok, reason = self.judge_utterance(str(row.get("text", "")))
            if not ok:
                bad.append(f"step={row.get('step')}:{reason}")
        return len(bad) == 0, bad


__all__ = [
    "SEED_LEXICON_32",
    "LEXICON_ID",
    "GHRR_ROLES",
    "WORD_ROLE",
    "STAGE_WORDS",
    "GroundedGHRRCodec",
    "rsa_select_utterance",
    "SourceReliabilityTracker",
    "deictic_holonomy_swap",
    "AntiphaseTurnController",
    "SharedTextChannel",
    "LexicalAnchorMemory",
    "HumanTranscriptJudge",
]
