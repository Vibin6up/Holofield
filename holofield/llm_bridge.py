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
"""Phase 4 Frozen LLM / Qwen Bridge with MDL Bit-Budget Gate & LLM_PROPOSAL Quarantine.

Connects an optional frozen LLM (Ollama / llama.cpp / vLLM OpenAI-compatible endpoint
or deterministic offline mock for CI) to autonomous Marmoset brains under 4 guardrails:
  1. Two-way Micro-English vocabulary bottleneck (HINT: <known> or TEACH: w := <known>).
  2. Epistemic quarantine: all proposals enter as LLM_PROPOSAL with their own
     SourceReliabilityTracker and never write MATURE_ANCHOR until verified physically.
  3. MDL Bit-Budget Wake Gate (Delta_S > lambda_b * b_req * cost_bit) + cooldown so
     the LLM stays asleep >90% of ticks with zero latency when surprise is low.
  4. Plato's Key orthogonal Procrustes tap (R_llm^T R_llm = I, zero shared post-tap norm)
     enabling 0.0-drift continual episodic read/write without touching LLM weights.
"""

from __future__ import annotations

import hashlib
import json
import re
import urllib.error
import urllib.request
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Sequence, Set, Tuple

import torch
from torch import Tensor

from holofield.evidence_ledger import EvidenceLedger
from holofield.grounded_language import SourceReliabilityTracker
from holofield.verify import (
    MDLBitBudgetGate,
    ParietalReachabilityVerifier,
    SheafEpistemicArbitrator,
)

if TYPE_CHECKING:
    from holofield.developmental_agent import AutonomousMarmosetAgent
    from holofield.holon import Holon
    from holofield.marmoset_world import DualMarmosetWorld

_STEM_GROUNDINGS: Dict[str, Tuple[str, ...]] = {
    "water": ("blue", "drink"),
    "hydrate": ("blue", "drink"),
    "thirst": ("need", "drink"),
    "aqua": ("blue", "drink"),
    "snack": ("red", "food"),
    "berry": ("red", "food"),
    "apple": ("red", "food"),
    "meal": ("red", "food"),
    "hunger": ("need", "food"),
    "portal": ("open", "door"),
    "exit": ("open", "door"),
    "gate": ("locked", "door"),
    "unlock": ("press", "key"),
    "hazard": ("danger", "no"),
    "trap": ("danger", "no"),
    "dangerzone": ("danger", "no"),
    "greet": ("see", "you"),
    "hi": ("see", "you"),
    "lever": ("press", "here"),
}


@dataclass
class LLMBridgeConfig:
    """Configuration for the optional frozen LLM / Qwen sidecar."""

    enabled: bool = False
    base_url: str = ""
    model: str = "qwen2.5:7b"
    api_key: str = ""
    timeout_sec: float = 3.0
    cooldown_steps: int = 20
    max_hint_words: int = 5
    d_llm: int = 64
    lambda_b: float = 1.0e-3
    enable_holon_reuse: bool = True
    async_http: bool = True


class LLMProposalMailbox:
    """Non-blocking single-worker mailbox keeping HTTP LLM latency off 60 Hz ticks."""

    def __init__(self) -> None:
        self._exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="holofield-llm")
        self._future: Optional[Future] = None
        self._meta: Dict[str, object] = {}

    @property
    def pending(self) -> bool:
        return self._future is not None and not self._future.done()

    def submit_if_idle(self, fn: Callable, *args, meta: Optional[Dict[str, object]] = None) -> bool:
        """Dispatch work only when idle; returns immediately in < 0.1 ms."""
        if self._future is not None:
            return False
        self._meta = dict(meta or {})
        self._future = self._exec.submit(fn, *args)
        return True

    def poll_ready(self) -> Optional[Tuple[Dict[str, object], str]]:
        """Return (meta, raw_reply) if a prior request completed, else None."""
        if self._future is None or not self._future.done():
            return None
        fut = self._future
        meta = self._meta
        self._future = None
        self._meta = {}
        try:
            reply = str(fut.result() or "")
        except Exception:
            reply = ""
        return meta, reply

    def close(self, wait: bool = False) -> None:
        self._exec.shutdown(wait=wait)
        self._future = None
        self._meta = {}


def encode_situation_key(state_summary: Dict[str, object], d_k: int = 32) -> Tensor:
    """Continuous toroidal RNS-FHRR wave key for live room/drive situation (ZERO SHA-256!).

    Smoothly encodes continuous `hunger`/`thirst` (nearby shifts retain cos > 0.85)
    while discrete state flips (`door_locked`, `gates_locked`, `layout`, `rule_believed`)
    rotate RNS harmonic phases orthogonally (cos < 0.45). Excludes `stage`.
    """
    from holofield.wave_bus import toroidal_rns_wave_key

    h = float(state_summary.get("hunger", 0.0))
    t = float(state_summary.get("thirst", 0.0))
    d_lock = int(bool(state_summary.get("door_locked", False)))
    g_lock = int(bool(state_summary.get("gates_locked", False)))
    can_sw = int(bool(state_summary.get("can_reach_switch", True)))
    layout = str(state_summary.get("layout", ""))
    rule = str(state_summary.get("rule_believed", ""))
    disc_sig = f"L={layout}|g={g_lock}|s={can_sw}"
    rule_v = 0.5 if rule == "INVERT_COLOR" else 0.0
    v_disc = toroidal_rns_wave_key(symbol=disc_sig, d_k=int(d_k), dtype=torch.float64)
    # Continuous drive/rule subspace (smooth toroidal angles -> cos > 0.92 across drift/flips)
    v_cont = toroidal_rns_wave_key(
        symbol="", coords=(h, t, rule_v), d_k=int(d_k), coord_scale=0.65, dtype=torch.float64
    )
    # Multiplicative sign modulation preserves both smooth drive similarity & sharp discrete flip
    combined = 0.85 * v_disc + 0.15 * v_cont
    # Flip 1/4 of (cos, sin) phasor pairs on door_locked toggle (<k0,k1> ~ 0.48 < 0.85, > min_norm=0.35)
    if d_lock == 1:
        sign = torch.ones((int(d_k),), dtype=torch.float64)
        sign[0::8] = -1.0
        sign[1::8] = -1.0
        combined = combined * sign
    if g_lock == 1:
        sign_g = torch.ones((int(d_k),), dtype=torch.float64)
        sign_g[1::4] = -1.0
        sign_g[3::4] = -1.0
        combined = combined * sign_g
    return (combined / combined.norm().clamp_min(1e-12)).detach()


def _encode_hint_vector(agent: AutonomousMarmosetAgent, tokens: Sequence[str]) -> Tensor:
    vecs = [agent._word_holon_key(t) for t in tokens if t]
    v_mean = torch.stack(vecs, dim=0).mean(dim=0)
    return (v_mean / v_mean.norm().clamp_min(1e-12)).detach()


class OfflineMockQwenAdvisor:
    """Deterministic offline advisor + frozen d_llm-D orthogonal latent concept encoder."""

    def __init__(self, d_llm: int = 64, seed: int = 202604, inject_hallucination: Optional[str] = None) -> None:
        self.d_llm = int(d_llm)
        self.inject_hallucination = inject_hallucination
        gen = torch.Generator(device="cpu").manual_seed(seed)
        q, _ = torch.linalg.qr(torch.randn((self.d_llm, self.d_llm), generator=gen, dtype=torch.float64))
        self.q_frozen = q  # Strictly frozen orthogonal basis (requires_grad=False)

    def encode_concept(self, concept: str) -> Tensor:
        """Deterministic frozen d_llm-D unit hidden vector for concept string."""
        digest = hashlib.sha256(concept.strip().lower().encode("utf-8")).digest()
        raw = torch.tensor(
            [((digest[i % len(digest)] / 127.5) - 1.0) for i in range(self.d_llm)],
            dtype=torch.float64,
        )
        vec = self.q_frozen @ raw
        return (vec / vec.norm().clamp_min(1e-12)).detach()

    def advise(
        self,
        state_summary: Dict[str, object],
        known_vocab: Set[str],
        unknown_word: str = "",
    ) -> str:
        if self.inject_hallucination is not None:
            return self.inject_hallucination
        uw = unknown_word.strip().lower()
        if uw and re.match(r"^[a-z][a-z0-9_]{0,23}$", uw):
            parts = _STEM_GROUNDINGS.get(uw, ("see", "here"))
            safe = [p for p in parts if p in known_vocab]
            if not safe:
                safe = [next(iter(sorted(known_vocab)))] if known_vocab else []
            if safe:
                return f"TEACH: {uw} := {' '.join(safe)}"
        if bool(state_summary.get("gates_locked", False)):
            if state_summary.get("can_reach_switch") is False and "open" in known_vocab:
                return "HINT: need open"
            return "HINT: go press" if "press" in known_vocab else "HINT: go door"
        if float(state_summary.get("hunger", 0.0)) >= 0.65 and "food" in known_vocab:
            return "HINT: need food"
        if float(state_summary.get("thirst", 0.0)) >= 0.65 and "drink" in known_vocab:
            return "HINT: need drink"
        if bool(state_summary.get("door_locked", False)) and "key" in known_vocab:
            return "HINT: need key"
        return "HINT: see door" if "door" in known_vocab else "HINT: see here"


class OpenAICompatibleAdvisor:
    """Zero-dependency HTTP client for local OpenAI-compatible Qwen endpoints."""

    def __init__(self, cfg: LLMBridgeConfig) -> None:
        self.cfg = cfg

    def advise(
        self,
        state_summary: Dict[str, object],
        known_vocab: Set[str],
        unknown_word: str = "",
    ) -> str:
        url = self.cfg.base_url.rstrip("/") + "/chat/completions"
        vocab_str = ", ".join(sorted(known_vocab))
        if unknown_word:
            sys_prompt = (
                "You advise a small grounded marmoset agent. Reply with EXACTLY ONE line:\n"
                f"TEACH: {unknown_word} := <1 to 4 words ONLY from ALLOWED_VOCAB>\n"
                "No explanations, no punctuation except ':='.\n"
                f"ALLOWED_VOCAB: {vocab_str}"
            )
        else:
            sys_prompt = (
                "You advise a small grounded marmoset agent. Reply with EXACTLY ONE line:\n"
                f"HINT: <1 to {self.cfg.max_hint_words} words ONLY from ALLOWED_VOCAB>\n"
                "Never use TEACH unless asked about an unknown word. No explanations, no punctuation except '?'.\n"
                f"ALLOWED_VOCAB: {vocab_str}"
            )
        user_msg = f"STATE: {json.dumps(state_summary, sort_keys=True)}"
        if unknown_word:
            user_msg += f"\nUNKNOWN_HUMAN_WORD: {unknown_word}"
        body = json.dumps(
            {
                "model": self.cfg.model,
                "temperature": 0.2,
                "max_tokens": 24,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_msg},
                ],
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.cfg.api_key:
            headers["Authorization"] = f"Bearer {self.cfg.api_key}"
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(req, timeout=max(0.5, float(self.cfg.timeout_sec))) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            choices = data.get("choices") or []
            if choices and isinstance(choices[0], dict):
                msg = choices[0].get("message") or {}
                content = str(msg.get("content", "")).strip()
                if content:
                    return content.splitlines()[0].strip()
            return ""
        except (urllib.error.URLError, TimeoutError, ValueError, OSError):
            return ""


def _check_contradiction_against_percept(
    agent: AutonomousMarmosetAgent,
    tokens: Sequence[str],
) -> Optional[str]:
    """Check advisor tokens strictly against agent's fresh SELF_PERCEPT beliefs."""
    toks = [t.strip(".,!?").lower() for t in tokens if t.strip(".,!?")]

    def _fresh(name: str):
        eb = agent.belief.entities.get(name)
        if eb is not None and eb.last_src == "SELF_PERCEPT" and eb.uncertainty <= 0.45:
            return eb
        return None

    if "danger" in toks and "no" not in toks and ("go" in toks or len(toks) == 1):
        return "DANGER_LURE"
    for dname in ("door", "west_door", "east_door"):
        door_eb = _fresh(dname)
        if door_eb is not None and any(w in toks for w in ("door", "locked", "open")):
            if "red" in toks and door_eb.color == "blue":
                return "DOOR_COLOR_MISMATCH"
            if "blue" in toks and door_eb.color == "red":
                return "DOOR_COLOR_MISMATCH"
            if "door" in toks:
                if "open" in toks and door_eb.locked:
                    return "DOOR_STATE_MISMATCH"
                if "locked" in toks and not door_eb.locked:
                    return "DOOR_STATE_MISMATCH"
    food_eb = _fresh("food")
    drink_eb = _fresh("drink")
    if food_eb is not None and "food" in toks and "blue" in toks and food_eb.color == "red":
        return "OBJECT_COLOR_MISMATCH"
    if drink_eb is not None and "drink" in toks and "red" in toks and drink_eb.color == "blue":
        return "OBJECT_COLOR_MISMATCH"
    return None


class QwenHolofieldBridge:
    """Rate-limited, MDL-gated, epistemically quarantined bridge to a frozen LLM."""

    def __init__(self, config: Optional[LLMBridgeConfig] = None) -> None:
        self.cfg = config or LLMBridgeConfig()
        self.mdl_gate = MDLBitBudgetGate(lambda_b=self.cfg.lambda_b)
        self.sheaf_arbitrator = SheafEpistemicArbitrator()
        self.parietal_verifier = ParietalReachabilityVerifier()
        self.reliability = SourceReliabilityTracker(alpha=3.0, beta=1.0)
        self.mock_advisor = OfflineMockQwenAdvisor(d_llm=self.cfg.d_llm)
        self.http_advisor = OpenAICompatibleAdvisor(self.cfg) if self.cfg.base_url else None
        self.mailbox = LLMProposalMailbox()

        self.total_queries: int = 0
        self.accepted_proposals: int = 0
        self.rejected_hallucinations: int = 0
        self.rejected_sheaf_outliers: int = 0
        self.rejected_unreachable: int = 0
        self.rejected_oov: int = 0
        self.certified_commits: int = 0
        self.holon_recall_hits: int = 0
        self.last_recalled_hint: str = ""
        self.last_call_step: int = -10_000
        self.last_proposal: str = ""
        self.last_verdict: str = "IDLE"
        self._pending_quarantine_idx: Optional[int] = None
        self._pending_holon: Optional[Holon] = None
        self._pending_by_agent: Dict[str, Tuple[int, Holon]] = {}  # stores monotonic proposal_id
        self._last_call_by_agent: Dict[str, int] = {}

    def set_enabled(self, enabled: bool) -> None:
        self.cfg.enabled = bool(enabled)
        if not enabled:
            self.last_verdict = "DISABLED"

    def parse_and_filter_response(
        self,
        raw_reply: str,
        known_vocab: Set[str],
        *,
        allow_teach: bool = True,
        expected_teach_word: str = "",
    ) -> Dict[str, object]:
        """Enforce strict Micro-English vocabulary bottleneck on raw advisor text."""
        line = raw_reply.strip().splitlines()[0].strip() if raw_reply.strip() else ""
        if not line:
            return {"ok": False, "reason": "EMPTY_REPLY", "kind": "NONE", "tokens": []}

        if line.upper().startswith("TEACH:") and ":=" in line:
            if not allow_teach:
                return {"ok": False, "reason": "REJECTED_UNSOLICITED_TEACH", "kind": "TEACH", "tokens": []}
            body = line.split(":", 1)[1].strip()
            lhs, rhs = body.split(":=", 1)
            new_word = lhs.strip().lower()
            if not re.match(r"^[a-z][a-z0-9_]{0,23}$", new_word):
                return {"ok": False, "reason": "INVALID_ALIAS_NAME", "kind": "TEACH", "tokens": []}
            if new_word in known_vocab:
                return {"ok": False, "reason": "REJECTED_EXISTING_WORD", "kind": "TEACH", "tokens": []}
            if expected_teach_word and new_word != expected_teach_word.strip().lower():
                return {"ok": False, "reason": "REJECTED_WRONG_TEACH_WORD", "kind": "TEACH", "tokens": []}
            rhs_toks = [t.strip(".,!").lower() for t in rhs.split() if t.strip(".,!")]
            if not (1 <= len(rhs_toks) <= 4):
                return {"ok": False, "reason": "INVALID_ALIAS_LENGTH", "kind": "TEACH", "tokens": []}
            if any(t not in known_vocab for t in rhs_toks):
                return {"ok": False, "reason": "REJECTED_OOV_JARGON", "kind": "TEACH", "tokens": rhs_toks}
            return {
                "ok": True,
                "reason": "OK",
                "kind": "TEACH",
                "word": new_word,
                "tokens": rhs_toks,
                "filtered_text": f"{new_word} := {' '.join(rhs_toks)}",
            }

        if line.upper().startswith("HINT:"):
            hint_body = line.split(":", 1)[1].strip()
        else:
            hint_body = line
        toks = [t.strip(".,!").lower() for t in hint_body.split() if t.strip(".,!")]
        if not toks or len(toks) > self.cfg.max_hint_words:
            return {"ok": False, "reason": "REJECTED_OOV_JARGON", "kind": "HINT", "tokens": toks}
        if any(t not in known_vocab for t in toks):
            return {"ok": False, "reason": "REJECTED_OOV_JARGON", "kind": "HINT", "tokens": toks}
        return {
            "ok": True,
            "reason": "OK",
            "kind": "HINT",
            "tokens": toks,
            "filtered_text": " ".join(toks),
        }

    def maybe_consult(
        self,
        step: int,
        agent: AutonomousMarmosetAgent,
        world: DualMarmosetWorld,
        deadlock_ticks: int = 0,
        unknown_word: str = "",
        force: bool = False,
    ) -> Dict[str, object]:
        """Consult frozen advisor only when enabled, off cooldown, and MDL-justified."""
        # Non-blocking mailbox poll: drain completed HTTP reply without stalling tick loop
        if self.cfg.base_url and self.http_advisor is not None and self.cfg.async_http:
            ready = self.mailbox.poll_ready()
            if ready is not None:
                meta, async_reply = ready
                if not async_reply:
                    self.last_verdict = "ENDPOINT_UNAVAILABLE"
                    return {"called": True, "async": True, "verdict": "ENDPOINT_UNAVAILABLE", "mdl": meta.get("mdl", {})}
                return self._finalize_reply(
                    step=step,
                    agent=agent,
                    world=world,
                    raw_reply=async_reply,
                    known_vocab=set(meta.get("known_vocab", agent.vocab)),  # type: ignore[arg-type]
                    unknown_word=str(meta.get("unknown_word", "")),
                    k_state=meta.get("k_state"),  # type: ignore[arg-type]
                    mdl_info=dict(meta.get("mdl", {})),  # type: ignore[arg-type]
                )

        if not self.cfg.enabled and not force:
            return {"called": False, "verdict": "DISABLED"}

        ag_name = agent.brain.name
        last_ag_step = self._last_call_by_agent.get(ag_name, -10_000)
        if not force and not unknown_word and (int(step) - last_ag_step) < self.cfg.cooldown_steps:
            return {"called": False, "verdict": "COOLDOWN"}

        mean_unc = (
            sum(eb.uncertainty for eb in agent.belief.entities.values()) / max(1, len(agent.belief.entities))
            if agent.belief.entities
            else 1.0
        )
        if not force and not unknown_word:
            wake_ok, mdl_info = self.mdl_gate.should_wake_advisor(
                cb_err=agent.last_cb_err_norm,
                glial_ood=agent.brain.glial_ood_score,
                uncertainty=mean_unc,
                deadlock_ticks=deadlock_ticks,
            )
            if not wake_ok:
                self.last_verdict = "MDL_ASLEEP"
                return {"called": False, "verdict": "MDL_ASLEEP", "mdl": mdl_info}
        else:
            mdl_info = {"s_ledger": -1.0, "b_req": 0.0, "bit_penalty": 0.0, "net_gain": 0.0}

        known_vocab: Set[str] = set(agent.vocab)
        door_locked = any(o.locked for o in world.objects if o.kind == "door")
        sw_check = self.parietal_verifier.verify_hint_tokens(agent, world, ("go", "press"))
        state_summary: Dict[str, object] = {
            "stage": world.stage,
            "layout": world.layout,
            "hunger": round(agent.brain.drives.hunger, 2),
            "thirst": round(agent.brain.drives.thirst, 2),
            "door_locked": door_locked,
            "gates_locked": bool(world.gates_locked),
            "can_reach_switch": bool(sw_check["ok"]) if bool(world.gates_locked) else True,
            "rule_believed": agent.belief.believed_lever_rule,
            "held_item": agent.belief.held_item or "",
            "known_door_color": agent.belief.known_door_color or "",
        }

        # Phase 4C Recall-Before-Wake: check local certified Holon memories before waking external LLM
        lex_h = agent.brain.holons.get("LexicalSemanticHolon")
        k_state = encode_situation_key(state_summary, d_k=lex_h.d_k) if lex_h is not None else None
        if (
            self.cfg.enable_holon_reuse
            and not unknown_word
            and not force
            and lex_h is not None
            and k_state is not None
        ):
            cert_entries = lex_h.list_certified_hints()
            if cert_entries:
                cand_vecs = {
                    str(e["hint"]): _encode_hint_vector(agent, str(e["hint"]).split())
                    for e in cert_entries
                }
                recalled = lex_h.recall_certified_hint(
                    "vocal_text_production",
                    k_state,
                    cand_vecs,
                    min_cos=0.80,
                    min_norm=0.35,
                )
                if recalled is not None:
                    hint_text, recall_cos, ch_id = recalled
                    hint_toks = hint_text.split()
                    contra_r = _check_contradiction_against_percept(agent, hint_toks)
                    sheaf_r = self.sheaf_arbitrator.evaluate_agent_claim(
                        agent, "HOLON_MEMORY", hint_toks, candidate_reliability=0.90
                    )
                    p_r = self.parietal_verifier.verify_hint_tokens(agent, world, hint_toks)
                    if contra_r is None and not bool(sheaf_r.get("is_outlier")) and bool(p_r.get("ok")):
                        self.holon_recall_hits += 1
                        self.last_call_step = int(step)
                        self._last_call_by_agent[agent.brain.name] = int(step)
                        self.last_recalled_hint = hint_text
                        self.last_proposal = f"HOLON: {hint_text}"
                        self.last_verdict = "HOLON_RECALL_HIT"
                        agent.receive_human_directive(hint_text, hint_text)
                        agent.brain.evidence_ledger.append_observation(
                            step=step,
                            payload={
                                "kind": "HOLON_RECALL_HIT",
                                "hint": hint_text,
                                "recall_cos": round(recall_cos, 4),
                                "channel_id": ch_id,
                            },
                            source_tag="HOLON_MEMORY",
                            rns_residue=agent.brain.wave_bus.clock.residue_key,
                            wave_phase=agent.brain.last_phase,
                        )
                        return {
                            "called": False,
                            "recalled_from_holon": True,
                            "verdict": "HOLON_RECALL_HIT",
                            "filtered_text": hint_text,
                            "recall_cos": round(recall_cos, 4),
                            "channel_id": ch_id,
                            "mdl": mdl_info,
                        }

        advisor = self.http_advisor if (self.cfg.base_url and self.http_advisor is not None) else self.mock_advisor
        if self.cfg.base_url and self.http_advisor is not None and self.cfg.async_http:
            dispatched = self.mailbox.submit_if_idle(
                self.http_advisor.advise,
                state_summary,
                known_vocab,
                unknown_word,
                meta={
                    "known_vocab": known_vocab,
                    "unknown_word": unknown_word,
                    "k_state": k_state,
                    "mdl": mdl_info,
                },
            )
            if dispatched:
                self.last_call_step = int(step)
                self._last_call_by_agent[agent.brain.name] = int(step)
                self.last_verdict = "ASYNC_DISPATCHED"
                return {"called": True, "async": True, "verdict": "ASYNC_DISPATCHED", "mdl": mdl_info}
            return {"called": False, "async": True, "verdict": "ASYNC_BUSY", "mdl": mdl_info}

        raw_reply = advisor.advise(state_summary, known_vocab, unknown_word=unknown_word)
        if not raw_reply and self.cfg.base_url:
            # Fail closed on offline endpoint without crashing simulation
            self.last_verdict = "ENDPOINT_UNAVAILABLE"
            return {"called": True, "verdict": "ENDPOINT_UNAVAILABLE", "mdl": mdl_info}

        return self._finalize_reply(
            step=step,
            agent=agent,
            world=world,
            raw_reply=raw_reply,
            known_vocab=known_vocab,
            unknown_word=unknown_word,
            k_state=k_state,
            mdl_info=mdl_info,
        )

    def _finalize_reply(
        self,
        *,
        step: int,
        agent: AutonomousMarmosetAgent,
        world: DualMarmosetWorld,
        raw_reply: str,
        known_vocab: Set[str],
        unknown_word: str,
        k_state: Optional[Tensor],
        mdl_info: Dict[str, object],
    ) -> Dict[str, object]:
        lex_h = agent.brain.holons.get("LexicalSemanticHolon")
        self.total_queries += 1
        self.last_call_step = int(step)
        self.last_proposal = raw_reply

        parsed = self.parse_and_filter_response(
            raw_reply,
            known_vocab,
            allow_teach=bool(unknown_word),
            expected_teach_word=unknown_word,
        )
        if not parsed["ok"]:
            self.rejected_oov += 1
            self.reliability.observe_outcome(False)
            self.last_verdict = str(parsed["reason"])
            agent.brain.evidence_ledger.append_observation(
                step=step,
                payload={"kind": "LLM_REJECTED_OOV", "raw": raw_reply[:120], "reason": parsed["reason"]},
                source_tag="LLM_PROPOSAL",
                rns_residue=agent.brain.wave_bus.clock.residue_key,
                wave_phase=agent.brain.last_phase,
            )
            return {"called": True, "verdict": self.last_verdict, "raw": raw_reply, "mdl": mdl_info}

        toks: List[str] = parsed["tokens"]  # type: ignore[assignment]
        # 5-node Cellular Sheaf evaluation (pinpoints outlier source + cools temp under tension)
        sheaf_rep = self.sheaf_arbitrator.evaluate_agent_claim(
            agent,
            "LLM_PROPOSAL",
            toks,
            candidate_reliability=self.reliability.reliability,
        )
        agent.brain.last_sheaf_energy = float(sheaf_rep["energy"])
        agent.brain.last_sheaf_outlier = str(sheaf_rep["outlier"])
        agent.brain.last_sheaf_temp_scale = float(sheaf_rep["temp_scale"])

        contra = _check_contradiction_against_percept(agent, toks)
        if contra is not None:
            self.rejected_hallucinations += 1
            self.reliability.observe_outcome(False)
            self.last_verdict = f"REJECTED_CONTRADICTION:{contra}"
            agent.brain.evidence_ledger.append_observation(
                step=step,
                payload={
                    "kind": "LLM_CONTRADICTION",
                    "raw": raw_reply[:120],
                    "contradiction": contra,
                    "sheaf_energy": sheaf_rep["energy"],
                    "sheaf_outlier": sheaf_rep["outlier"],
                    "trust": round(self.reliability.reliability, 3),
                },
                source_tag="LLM_PROPOSAL",
                rns_residue=agent.brain.wave_bus.clock.residue_key,
                wave_phase=agent.brain.last_phase,
            )
            return {
                "called": True,
                "verdict": "REJECTED_CONTRADICTION",
                "contradiction": contra,
                "sheaf": sheaf_rep,
                "trust": round(self.reliability.reliability, 3),
                "mdl": mdl_info,
            }

        if bool(sheaf_rep.get("is_outlier")):
            self.rejected_sheaf_outliers += 1
            self.rejected_hallucinations += 1
            self.reliability.observe_outcome(False)
            self.last_verdict = "REJECTED_SHEAF_OUTLIER"
            agent.brain.evidence_ledger.append_observation(
                step=step,
                payload={
                    "kind": "LLM_SHEAF_OUTLIER",
                    "raw": raw_reply[:120],
                    "sheaf": sheaf_rep,
                    "trust": round(self.reliability.reliability, 3),
                },
                source_tag="LLM_PROPOSAL",
                rns_residue=agent.brain.wave_bus.clock.residue_key,
                wave_phase=agent.brain.last_phase,
            )
            return {
                "called": True,
                "verdict": "REJECTED_SHEAF_OUTLIER",
                "sheaf": sheaf_rep,
                "trust": round(self.reliability.reliability, 3),
                "mdl": mdl_info,
            }

        # Deterministic < 1 KiB parietal reachability / held-item count falsifier on HINTs
        if parsed["kind"] == "HINT":
            p_rep = self.parietal_verifier.verify_hint_tokens(agent, world, toks)
            if not bool(p_rep["ok"]):
                self.rejected_unreachable += 1
                self.last_verdict = f"REJECTED_{p_rep['reason']}"
                agent.brain.evidence_ledger.append_observation(
                    step=step,
                    payload={
                        "kind": "LLM_PARIETAL_REJECTED",
                        "raw": raw_reply[:120],
                        "reason": p_rep["reason"],
                        "target_kind": p_rep.get("target_kind", ""),
                    },
                    source_tag="LLM_PROPOSAL",
                    rns_residue=agent.brain.wave_bus.clock.residue_key,
                    wave_phase=agent.brain.last_phase,
                )
                return {
                    "called": True,
                    "verdict": "REJECTED_PARIETAL_UNREACHABLE",
                    "reason": p_rep["reason"],
                    "parietal": p_rep,
                    "sheaf": sheaf_rep,
                    "mdl": mdl_info,
                }

        # Quarantine valid proposal in LexicalSemanticHolon (zero MATURE_ANCHOR mutation!)
        q_idx: Optional[int] = None
        if lex_h is not None:
            if parsed["kind"] == "HINT" and k_state is not None:
                k_vec = k_state
                q_gloss = f"hint:{parsed['filtered_text']}"
            else:
                k_vec = agent._word_holon_key(str(parsed.get("word", toks[0])))
                q_gloss = f"teach:{str(parsed['filtered_text'])[:32]}"
            v_vec = _encode_hint_vector(agent, toks)
            q_res = lex_h.write_episode(
                "vocal_text_production",
                k_vec,
                v_vec,
                source_tag="LLM_PROPOSAL",
                gloss=q_gloss,
            )
            if isinstance(q_res.get("quarantine_idx"), int):
                q_idx = int(q_res["quarantine_idx"])
                self._pending_quarantine_idx = q_idx
                self._pending_holon = lex_h
                p_id = int(q_res.get("proposal_id", -1))
                self._pending_by_agent[agent.brain.name] = (p_id, lex_h)
        self.last_call_step = int(step)
        self._last_call_by_agent[agent.brain.name] = int(step)

        self.accepted_proposals += 1
        self.last_verdict = "QUARANTINED_ACCEPTED"
        agent.brain.evidence_ledger.append_observation(
            step=step,
            payload={
                "kind": "LLM_PROPOSAL_QUARANTINED",
                "proposal_kind": parsed["kind"],
                "text": parsed["filtered_text"],
                "quarantine_idx": q_idx,
            },
            source_tag="LLM_PROPOSAL",
            rns_residue=agent.brain.wave_bus.clock.residue_key,
            wave_phase=agent.brain.last_phase,
        )

        # Apply gentle operational hint/alias ONLY when advisor reliability >= 0.50
        applied = False
        if self.reliability.reliability >= 0.50:
            if parsed["kind"] == "TEACH":
                new_word = str(parsed["word"])
                world.teach_alias_from_source(
                    new_word,
                    toks,
                    speaker="Advisor",
                    src_tag="LLM_PROPOSAL",
                    vigilance=self.reliability.reliability,
                )
                applied = True
            elif parsed["kind"] == "HINT":
                hint_text = str(parsed["filtered_text"])
                agent.receive_human_directive(hint_text, hint_text)
                applied = True

        return {
            "called": True,
            "verdict": "QUARANTINED_ACCEPTED",
            "applied": applied,
            "kind": parsed["kind"],
            "filtered_text": parsed["filtered_text"],
            "quarantine_idx": q_idx,
            "trust": round(self.reliability.reliability, 3),
            "mdl": mdl_info,
        }

    def verify_and_certify_latest(
        self,
        holon: Holon,
        delta_surprise: float,
        step: int = 0,
        ledger: Optional[EvidenceLedger] = None,
        agent_name: Optional[str] = None,
    ) -> Dict[str, object]:
        """Certify the most recent quarantined LLM_PROPOSAL for agent_name after physical verification."""
        proposal_id: Optional[int] = None
        idx: int = -1
        if agent_name is not None:
            entry = self._pending_by_agent.pop(agent_name, None)
            if entry is None:
                return {"certified": False, "status": "NONE_PENDING"}
            p_id, target_holon = entry
            if p_id >= 0:
                proposal_id = p_id
            else:
                idx = p_id
            if self._pending_holon is target_holon:
                self._pending_quarantine_idx = None
                self._pending_holon = None
        else:
            if self._pending_quarantine_idx is None:
                return {"certified": False, "status": "NONE_PENDING"}
            target_holon = self._pending_holon if self._pending_holon is not None else holon
            idx = self._pending_quarantine_idx
            self._pending_quarantine_idx = None
            self._pending_holon = None
        if proposal_id is None and (idx < 0 or idx >= len(target_holon.quarantine_episodes)):
            return {"certified": False, "status": "NONE_PENDING"}
        res = target_holon.certify_quarantined_proposal(
            quarantine_idx=idx,
            delta_surprise=delta_surprise,
            mdl_gate=self.mdl_gate,
            proposal_id=proposal_id,
        )
        if res.get("certified"):
            self.certified_commits += 1
            self.reliability.observe_outcome(True)
            self.last_verdict = "CERTIFIED_ANCHOR"
            if ledger is not None:
                ledger.append_observation(
                    step=step,
                    payload={"kind": "LLM_PROPOSAL_CERTIFIED", "quarantine_idx": idx, "delta_s": delta_surprise},
                    source_tag="SELF_PERCEPT",
                )
        else:
            self.last_verdict = str(res.get("status", "REJECTED_MDL_BUDGET"))
        return res

    def snapshot(self) -> Dict[str, object]:
        return {
            "enabled": bool(self.cfg.enabled),
            "mode": "http" if self.cfg.base_url else "mock",
            "model": self.cfg.model if self.cfg.base_url else "offline-mock-qwen",
            "queries": self.total_queries,
            "accepted": self.accepted_proposals,
            "rejected_lies": self.rejected_hallucinations,
            "rejected_sheaf": self.rejected_sheaf_outliers,
            "rejected_unreachable": self.rejected_unreachable,
            "rejected_oov": self.rejected_oov,
            "certified": self.certified_commits,
            "holon_recalls": self.holon_recall_hits,
            "mdl_sleep": self.mdl_gate.wakes_suppressed,
            "mdl_wakes": self.mdl_gate.wakes_allowed,
            "trust": round(self.reliability.reliability, 3),
            "trust_alpha": float(self.reliability.alpha),
            "trust_beta": float(self.reliability.beta),
            "last_call_step": int(self.last_call_step),
            "last_verdict": self.last_verdict,
            "last_proposal": self.last_proposal[:80],
        }


__all__ = [
    "LLMBridgeConfig",
    "encode_situation_key",
    "OfflineMockQwenAdvisor",
    "OpenAICompatibleAdvisor",
    "QwenHolofieldBridge",
]
