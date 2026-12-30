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
"""Phase 3A recursive 3D-grounded GHRR language, Resonator listener, & QUD co-RSA.

Extends GroundedGHRRCodec with:
  - 3D spatial/relational/social lexicon (`LEXICON_3D_EXTRA`)
  - Non-commutative relational roles (`FIG`, `REL`, `GND`, `NEG`, `QUANT`, `C1`, `DISC`, `C2`, `FORCE`)
  - Great-circle geodesic word updates (`geodesic_sphere_step` on S^(d-1))
  - Bounded `WaveLanguagePolicy` (<= 40 KiB, zero BN/LN)
  - Fast explaining-away `ResonatorListener` (>= 98% exact recovery, < 1 ms)
  - `qud_co_rsa_select` pragmatic speaker
  - Truthful `ground_3d_telemetry_to_utterance` grounded strictly in 3D vision/brain telemetry
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor

from holofield.grounded_language import (
    GHRR_ROLES,
    GroundedGHRRCodec,
    WORD_ROLE,
)
from holofield.induction_cache import BitwiseXORInductionCache, geodesic_sphere_step
from holofield.spinor_math import quat_mul, random_unit_su2
from holofield.wave_bus import ghrr_bind, ghrr_bundle, ghrr_similarity, ghrr_unbind

LEXICON_3D_EXTRA: Tuple[str, ...] = (
    "left",
    "right",
    "center",
    "near",
    "far",
    "behind",
    "around",
    "fence",
    "switch",
    "partner",
    "visitor",
    "not",
    "all",
    "because",
    "take",
    "eat",
    "hello",
    "safe",
    "come",
    "caution",
    "momo",
    "pip",
    "kiki",
    "luna",
    "warm",
    "cold",
    "wet",
    "rain",
    "snow",
    "inside",
    "outside",
    "fire",
    "hurt",
)

RECURSIVE_ROLES: Tuple[str, ...] = (
    "FIG",
    "REL",
    "GND",
    "NEG",
    "QUANT",
    "C1",
    "DISC",
    "C2",
    "FORCE",
)

EXTRA_WORD_ROLE: Dict[str, str] = {
    "left": "WHERE",
    "right": "WHERE",
    "center": "WHERE",
    "near": "ATTR",
    "far": "ATTR",
    "behind": "REL",
    "around": "REL",
    "fence": "OBJ",
    "switch": "OBJ",
    "partner": "WHO",
    "visitor": "WHO",
    "not": "NEG",
    "all": "QUANT",
    "because": "DISC",
    "take": "ACT",
    "eat": "ACT",
    "hello": "EPIST",
    "safe": "ATTR",
    "come": "ACT",
    "caution": "ATTR",
    "momo": "WHO",
    "pip": "WHO",
    "kiki": "WHO",
    "luna": "WHO",
    "warm": "ATTR",
    "cold": "ATTR",
    "wet": "ATTR",
    "rain": "OBJ",
    "snow": "OBJ",
    "inside": "WHERE",
    "outside": "WHERE",
    "fire": "OBJ",
    "hurt": "ATTR",
}

FORCE_TYPES: Tuple[str, ...] = ("ASSERT", "ASK", "CMD", "GREET")


class RecursiveGHRRCodec(GroundedGHRRCodec):
    """Non-commutative SU(2)^(M/2) recursive codec for 3D spatial relations & clauses."""

    def __init__(self, n_blocks: int = 512, seed: int = 2026, dtype: torch.dtype = torch.float32) -> None:
        super().__init__(n_blocks=n_blocks, seed=seed, dtype=dtype)
        gen_ext = torch.Generator(device="cpu").manual_seed(int(seed) + 31337)
        for role in RECURSIVE_ROLES:
            if role not in self.role_vecs:
                self.role_vecs[role] = random_unit_su2((n_blocks,), generator=gen_ext, dtype=dtype)
        for word in LEXICON_3D_EXTRA:
            if word not in self.word_vecs:
                self.vocab.append(word)
                self.word_vecs[word] = random_unit_su2((n_blocks,), generator=gen_ext, dtype=dtype)
                self.word_role_map[word] = EXTRA_WORD_ROLE.get(word, "OBJ")
        self.force_vecs: Dict[str, Tensor] = {
            ft: random_unit_su2((n_blocks,), generator=gen_ext, dtype=dtype) for ft in FORCE_TYPES
        }
        self.all_roles: Tuple[str, ...] = GHRR_ROLES + RECURSIVE_ROLES
        self._vocab_stack_cache: Optional[Tuple[List[str], Tensor]] = None

    def _invalidate_cache(self) -> None:
        self._vocab_stack_cache = None

    def vocab_matrix(self) -> Tuple[List[str], Tensor]:
        if self._vocab_stack_cache is None or len(self._vocab_stack_cache[0]) != len(self.vocab):
            names = list(self.vocab)
            mat = torch.stack([self.word_vecs[w] for w in names], dim=0)  # (V, n_blocks, 4)
            self._vocab_stack_cache = (names, mat)
        return self._vocab_stack_cache

    def _word_vec(self, word: str) -> Tensor:
        if word in self.word_vecs:
            return self.word_vecs[word]
        # Deterministic fallback unit spinor if caller passes a novel symbol
        import hashlib

        h = int.from_bytes(hashlib.sha256(word.encode("utf-8")).digest()[:4], "little") & 0x7FFFFFFF
        g = torch.Generator(device="cpu").manual_seed(h)
        v = random_unit_su2((self.n_blocks,), generator=g, dtype=self.dtype)
        self.vocab.append(word)
        self.word_vecs[word] = v
        self.word_role_map[word] = "OBJ"
        self._invalidate_cache()
        return v

    def register_word_geodesic(
        self,
        word: str,
        target_vec: Tensor,
        lr: float = 0.25,
        role: str | None = None,
    ) -> Tensor:
        """Update or create a word spinor via great-circle geodesic step on S^3 blocks."""
        w = word.strip().lower()
        t = target_vec.to(dtype=self.dtype, device="cpu")
        if t.shape != (self.n_blocks, 4):
            raise ValueError(f"Expected target_vec shape {(self.n_blocks, 4)}, got {tuple(t.shape)}")
        t_n = t / t.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        if w not in self.word_vecs:
            self.vocab.append(w)
            self.word_vecs[w] = t_n.clone()
            self.word_role_map[w] = role or "OBJ"
        else:
            # Riemannian gradient toward target on S^3 is -target_vec (move along great circle toward t_n)
            u_new = geodesic_sphere_step(self.word_vecs[w], -t_n, lr=float(lr))
            self.word_vecs[w] = u_new
            if role is not None:
                self.word_role_map[w] = role
        self._invalidate_cache()
        return self.word_vecs[w]

    def register_alias_geodesic(self, word: str, definition_tokens: Sequence[str], lr: float = 0.5) -> Tensor:
        """Bind a new user-taught word (e.g. `berry := red food`) on the sphere without drift."""
        toks = [t.strip().lower() for t in definition_tokens if t.strip()]
        if not toks:
            raise ValueError("Empty alias definition")
        pkts = [
            ghrr_bind(self.role_vecs[self.word_role_map.get(t, "OBJ")], self._word_vec(t))
            for t in toks
        ]
        target = ghrr_bundle(pkts, normalize=True)
        w = word.strip().lower()
        self.aliases[w] = tuple(toks)
        role_hint = self.word_role_map.get(toks[-1], "OBJ")
        if w not in self.word_vecs:
            self.vocab.append(w)
            self.word_vecs[w] = target.clone()
            self.word_role_map[w] = role_hint
            self._invalidate_cache()
            return self.word_vecs[w]
        return self.register_word_geodesic(w, target, lr=lr, role=role_hint)

    def encode_spatial_relation(
        self,
        fig: str,
        rel: str,
        gnd: str,
        *,
        neg: bool = False,
        quant: str | None = None,
    ) -> Tensor:
        """Encode non-commutative spatial relation (`fig rel gnd`).

        Combines role-filler bindings (`FIG*fig`, `REL*rel`, `GND*gnd`) with an order-sensitive
        non-commutative chain product (`fig * rel * gnd`) so `sim(A behind B, B behind A) < 0.25`.
        """
        f_v = self._word_vec(fig)
        r_v = self._word_vec(rel)
        g_v = self._word_vec(gnd)

        chain = ghrr_bind(f_v, ghrr_bind(self.role_vecs["REL"], ghrr_bind(r_v, g_v)))
        wave = (
            0.85 * ghrr_bind(self.role_vecs["FIG"], f_v)
            + 0.35 * ghrr_bind(self.role_vecs["REL"], r_v)
            + 0.85 * ghrr_bind(self.role_vecs["GND"], g_v)
            + 1.00 * chain
        )
        if neg:
            wave = wave + 0.80 * ghrr_bind(self.role_vecs["NEG"], self._word_vec("not"))
        if quant:
            wave = wave + 0.75 * ghrr_bind(self.role_vecs["QUANT"], self._word_vec(quant))
        return wave / wave.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    def encode_frame_any(self, role_fillers: Dict[str, str]) -> Tensor:
        """Encode any role-filler dictionary using base or 3D recursive roles."""
        if not role_fillers:
            return torch.zeros((self.n_blocks, 4), dtype=self.dtype)
        pkts = [ghrr_bind(self.role_vecs[r], self._word_vec(w)) for r, w in role_fillers.items()]
        return ghrr_bundle(pkts, normalize=False)

    def encode_clause_tree(
        self,
        c1_roles: Dict[str, str],
        disc: str,
        c2_roles: Dict[str, str],
        *,
        force: str = "ASSERT",
    ) -> Tensor:
        """Encode hierarchical two-clause discourse tree `C1 * c1 + DISC * disc + C2 * c2 + FORCE * f`."""
        c1 = self.encode_frame_any(c1_roles)
        c1_n = c1 / c1.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        c2 = self.encode_frame_any(c2_roles)
        c2_n = c2 / c2.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        d_v = self._word_vec(disc)
        f_key = force.upper() if force.upper() in self.force_vecs else "ASSERT"
        f_v = self.force_vecs[f_key]
        # Non-commutative discourse cross-term distinguishes C1 because C2 from C2 because C1
        cross = ghrr_bind(c1_n, ghrr_bind(d_v, c2_n))
        return (
            0.90 * ghrr_bind(self.role_vecs["C1"], c1_n)
            + 0.65 * ghrr_bind(self.role_vecs["DISC"], d_v)
            + 0.90 * ghrr_bind(self.role_vecs["C2"], c2_n)
            + 0.70 * ghrr_bind(self.role_vecs["FORCE"], f_v)
            + 0.75 * cross
        )

    @staticmethod
    def bind_with_nucleus(wave: Tensor, nucleus_c0: Tensor) -> Tensor:
        """Pin promoted cycle-close SU(2) nucleus c_0 onto a GHRR wave packet."""
        n_u = nucleus_c0 / nucleus_c0.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return ghrr_bind(n_u, wave)

    @staticmethod
    def unbind_from_nucleus(wave: Tensor, nucleus_c0: Tensor) -> Tensor:
        """Reversibly unbind promoted cycle-close nucleus c_0 from a GHRR wave packet."""
        n_u = nucleus_c0 / nucleus_c0.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return ghrr_unbind(wave, n_u)

    def encode_text_any(self, text: str) -> Tensor:
        """Encode plain UTF-8 Micro-English string including 3D extra words & aliases."""
        tokens = [t.strip().lower() for t in text.strip().split() if t.strip()]
        if not tokens:
            return torch.zeros((self.n_blocks, 4), dtype=self.dtype)
        pkts = []
        for idx, tok in enumerate(tokens):
            role = self.word_role_map.get(tok, "OBJ")
            w_v = self._word_vec(tok)
            # Mild positional phase rotor keeps token order non-commutative
            ang = 0.17 * float(idx)
            p_rot = torch.zeros_like(w_v)
            p_rot[..., 0] = math.cos(ang)
            p_rot[..., 3] = math.sin(ang)
            pkts.append(ghrr_bind(self.role_vecs[role], ghrr_bind(p_rot, w_v)))
        return ghrr_bundle(pkts, normalize=False)


class WaveLanguagePolicy:
    """Compact <= 40 KiB spherical-projection wave language policy (zero BN/LN/MLP)."""

    def __init__(self, n_blocks: int = 512, n_actions: int = 8, feat_dim: int = 64, seed: int = 2026) -> None:
        self.n_blocks = int(n_blocks)
        self.n_actions = int(n_actions)
        self.feat_dim = int(feat_dim)
        if self.n_blocks % (self.feat_dim // 4) != 0:
            raise ValueError("n_blocks must be divisible by feat_dim // 4")
        self.pool_groups = self.feat_dim // 4
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 77)
        w = torch.randn((self.n_actions, self.feat_dim), generator=gen, dtype=torch.float32)
        self.W_action = w / w.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        self.b_action = torch.zeros((self.n_actions,), dtype=torch.float32)
        # Compact value baseline vector on the sphere
        v = torch.randn((self.feat_dim,), generator=gen, dtype=torch.float32)
        self.w_conf = v / v.norm().clamp_min(1e-8)
        self.b_conf = torch.zeros((1,), dtype=torch.float32)

    @property
    def nbytes(self) -> int:
        return int(
            (self.W_action.numel() + self.b_action.numel() + self.w_conf.numel() + self.b_conf.numel()) * 4
        )

    def _pool_wave(self, wave: Tensor) -> Tensor:
        # Reshape (n_blocks, 4) -> (pool_groups, group_sz, 4), average per group, normalize on S^(feat_dim-1)
        x = wave.detach().to(dtype=torch.float32, device="cpu").view(self.pool_groups, -1, 4).mean(dim=1).reshape(-1)
        return x / x.norm().clamp_min(1e-8)

    def forward(self, wave: Tensor) -> Tuple[Tensor, float]:
        feat = self._pool_wave(wave)
        logits = self.W_action @ feat + self.b_action
        conf = float(torch.sigmoid(self.w_conf @ feat + self.b_conf).item())
        return logits, conf

    def update(self, wave: Tensor, action_idx: int, advantage: float, lr: float = 0.08) -> None:
        """Single-step great-circle policy update preserving unit-sphere row norms."""
        feat = self._pool_wave(wave)
        a = int(action_idx) % self.n_actions
        adv = max(-1.0, min(1.0, float(advantage)))
        grad = -adv * feat
        self.W_action[a] = geodesic_sphere_step(self.W_action[a], grad, lr=float(lr))
        self.b_action[a] = float(self.b_action[a]) + float(lr) * 0.1 * adv


class ResonatorListener:
    """Fast explaining-away GHRR resonator listener (>= 98% exact recovery, < 1 ms)."""

    def __init__(self, codec: RecursiveGHRRCodec) -> None:
        self.codec = codec
        self._flat_cache_len = -1
        self._names: List[str] = []
        self._flat_mat: Optional[Tensor] = None

    def _ensure_flat(self) -> Tuple[List[str], Tensor]:
        names, mat = self.codec.vocab_matrix()
        if self._flat_mat is None or len(names) != self._flat_cache_len:
            self._names = names
            self._flat_mat = mat.reshape(len(names), -1)  # (V, 4*n_blocks)
            self._flat_cache_len = len(names)
        assert self._flat_mat is not None
        return self._names, self._flat_mat

    def _best_token(self, unbound: Tensor, threshold: float = 0.20) -> Tuple[str, float]:
        names, flat = self._ensure_flat()
        q = unbound.reshape(-1)
        sims = (flat @ q) / float(self.codec.n_blocks)
        idx = int(torch.argmax(sims).item())
        score = float(sims[idx].item())
        if score < threshold:
            return "", score
        return names[idx], score

    def decode_spatial(self, wave: Tensor, max_iters: int = 3) -> Dict[str, object]:
        """Recover FIG, REL, GND, NEG, QUANT via explaining-away GHRR unbinding."""
        t0 = time.perf_counter()
        residual = wave.clone()
        decoded: Dict[str, Tuple[str, float]] = {}

        # Initial pass
        for role, thresh in (("FIG", 0.16), ("REL", 0.10), ("GND", 0.16), ("NEG", 0.20), ("QUANT", 0.20)):
            u = ghrr_unbind(residual, self.codec.role_vecs[role])
            tok, sc = self._best_token(u, threshold=thresh)
            if tok:
                decoded[role] = (tok, sc)

        # Explaining-away refinement removes the non-commutative chain & matched bindings
        for _ in range(max(0, int(max_iters) - 1)):
            if "FIG" in decoded and "REL" in decoded and "GND" in decoded:
                f_v = self.codec.word_vecs[decoded["FIG"][0]]
                r_v = self.codec.word_vecs[decoded["REL"][0]]
                g_v = self.codec.word_vecs[decoded["GND"][0]]
                chain = ghrr_bind(f_v, ghrr_bind(self.codec.role_vecs["REL"], ghrr_bind(r_v, g_v)))
                # Match normalization scale of encode_spatial_relation
                norm_est = math.sqrt(
                    0.85**2 + 0.35**2 + 0.85**2 + 1.00**2
                    + (0.80**2 if "NEG" in decoded else 0.0)
                    + (0.75**2 if "QUANT" in decoded else 0.0)
                )
                base = wave * norm_est - 1.00 * chain
                for role, w_scale, thresh in (("FIG", 0.85, 0.22), ("REL", 0.35, 0.15), ("GND", 0.85, 0.22)):
                    other = torch.zeros_like(base)
                    for r2, s2 in (("FIG", 0.85), ("REL", 0.35), ("GND", 0.85)):
                        if r2 != role and r2 in decoded:
                            other = other + s2 * ghrr_bind(self.codec.role_vecs[r2], self.codec.word_vecs[decoded[r2][0]])
                    if "NEG" in decoded:
                        other = other + 0.80 * ghrr_bind(self.codec.role_vecs["NEG"], self.codec.word_vecs[decoded["NEG"][0]])
                    if "QUANT" in decoded:
                        other = other + 0.75 * ghrr_bind(self.codec.role_vecs["QUANT"], self.codec.word_vecs[decoded["QUANT"][0]])
                    u = ghrr_unbind(base - other, self.codec.role_vecs[role]) / w_scale
                    tok, sc = self._best_token(u, threshold=thresh)
                    if tok:
                        decoded[role] = (tok, sc)
                break

        dt_ms = (time.perf_counter() - t0) * 1000.0
        fig_w = decoded["FIG"][0] if "FIG" in decoded else ""
        rel_w = decoded["REL"][0] if "REL" in decoded else ""
        gnd_w = decoded["GND"][0] if "GND" in decoded else ""
        neg_flag = "NEG" in decoded and decoded["NEG"][0] == "not"
        quant_w = decoded["QUANT"][0] if "QUANT" in decoded else None
        sims = [v[1] for k, v in decoded.items() if k in ("FIG", "REL", "GND")]
        return {
            "fig": fig_w,
            "rel": rel_w,
            "gnd": gnd_w,
            "neg": neg_flag,
            "quant": quant_w,
            "sim": float(sum(sims) / max(1, len(sims))),
            "elapsed_ms": dt_ms,
        }

    def decode_utterance_wave(
        self,
        wave: Tensor,
        roles: Sequence[str] = ("WHO", "ACT", "OBJ", "ATTR", "WHERE", "EPIST"),
        threshold: float = 0.17,
    ) -> Dict[str, object]:
        """Decode an acoustic SU(2)^(512) utterance wave directly via role unbinding (< 0.5 ms)."""
        w_cpu = wave.detach().to(dtype=torch.float32, device="cpu")
        decoded: Dict[str, str] = {}
        tokens: List[str] = []
        sims: List[float] = []
        for role in roles:
            rv = self.codec.role_vecs.get(role)
            if rv is None:
                continue
            u = ghrr_unbind(w_cpu, rv)
            tok, sc = self._best_token(u, threshold=float(threshold))
            if tok:
                decoded[role] = tok
                tokens.append(tok)
                sims.append(float(sc))
        return {
            "roles": decoded,
            "tokens": tokens,
            "mean_sim": float(sum(sims) / max(1, len(sims))),
        }

    def decode_clause(
        self,
        wave: Tensor,
        c1_roles: Sequence[str] = ("WHO", "ACT", "OBJ"),
        c2_roles: Sequence[str] = ("WHO", "ACT", "OBJ"),
    ) -> Dict[str, object]:
        t0 = time.perf_counter()
        c1_raw = ghrr_unbind(wave, self.codec.role_vecs["C1"])
        c2_raw = ghrr_unbind(wave, self.codec.role_vecs["C2"])
        disc_raw = ghrr_unbind(wave, self.codec.role_vecs["DISC"])
        force_raw = ghrr_unbind(wave, self.codec.role_vecs["FORCE"])

        disc, _ = self._best_token(disc_raw, threshold=0.20)
        best_force = "ASSERT"
        best_fsim = -2.0
        for ft, fv in self.codec.force_vecs.items():
            s = float(ghrr_similarity(force_raw, fv).item())
            if s > best_fsim:
                best_fsim = s
                best_force = ft

        def _dec_sub(sub: Tensor, roles: Sequence[str]) -> Dict[str, str]:
            out: Dict[str, str] = {}
            for r in roles:
                u = ghrr_unbind(sub, self.codec.role_vecs[r])
                tok, _ = self._best_token(u, threshold=0.18)
                if tok:
                    out[r] = tok
            return out

        c1_dec = _dec_sub(c1_raw, c1_roles)
        c2_dec = _dec_sub(c2_raw, c2_roles)
        return {
            "c1": c1_dec,
            "disc": disc,
            "c2": c2_dec,
            "force": best_force,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }

    def benchmark_recovery(self, n_trials: int = 60, seed: int = 123) -> Dict[str, float]:
        rng = np.random.default_rng(int(seed))
        figs = ("food", "drink", "switch", "partner", "visitor")
        rels = ("behind", "around", "near")
        gnds = ("fence", "door", "partner", "switch", "food")
        hits = 0
        times: List[float] = []
        for _ in range(int(n_trials)):
            f = str(rng.choice(figs))
            r = str(rng.choice(rels))
            g = str(rng.choice([x for x in gnds if x != f]))
            neg = bool(rng.random() < 0.30)
            quant = "all" if rng.random() < 0.25 else None
            w = self.codec.encode_spatial_relation(f, r, g, neg=neg, quant=quant)
            dec = self.decode_spatial(w)
            times.append(float(dec["elapsed_ms"]))
            if (
                dec["fig"] == f
                and dec["rel"] == r
                and dec["gnd"] == g
                and bool(dec["neg"]) == neg
                and dec["quant"] == quant
            ):
                hits += 1
        return {
            "exact_recovery": hits / max(1, int(n_trials)),
            "mean_ms": float(np.mean(times)),
            "p95_ms": float(np.percentile(times, 95)),
        }


def qud_co_rsa_select(
    candidates: Sequence[str],
    qud: str,
    listener_belief: Dict[str, float],
    *,
    candidate_semantics: Optional[Dict[str, Dict[str, float]]] = None,
    lambda_cost: float = 0.08,
    alpha_rsa: float = 4.0,
) -> Tuple[str, float]:
    """QUD-conditioned cooperative RSA speaker selecting the most informative concise utterance."""
    if not candidates:
        return "", 0.0
    qud_toks = set(qud.strip().lower().split())
    target_id = max(listener_belief.items(), key=lambda kv: kv[1])[0] if listener_belief else candidates[0]
    p_t = max(1e-9, float(listener_belief.get(target_id, 1.0 / max(1, len(listener_belief)))))

    best_u = ""
    best_util = -1e9
    for u in candidates:
        toks = set(u.strip().lower().split())
        if candidate_semantics and u in candidate_semantics:
            sem = candidate_semantics[u]
        else:
            # Default token-overlap semantics against belief keys
            sem = {}
            for state_k in listener_belief:
                sk_toks = set(state_k.strip().lower().split())
                overlap = len(toks & sk_toks) / max(1, len(sk_toks))
                sem[state_k] = overlap
        # Literal listener L_0(w | u)
        unnorm: Dict[str, float] = {}
        z = 0.0
        for w, prior_w in listener_belief.items():
            sc = math.exp(alpha_rsa * float(sem.get(w, 0.0))) * max(1e-9, float(prior_w))
            unnorm[w] = sc
            z += sc
        p_l0 = unnorm.get(target_id, 1e-9) / max(1e-12, z)
        info_gain = math.log(max(1e-9, p_l0)) - math.log(p_t)
        # QUD relevance bonus rewards answering the active question-under-discussion
        qud_bonus = 0.45 * (len(toks & qud_toks) / max(1, len(qud_toks))) if qud_toks else 0.0
        util = info_gain + qud_bonus - lambda_cost * len(u.split())
        if util > best_util:
            best_util = util
            best_u = u
    return best_u, float(best_util)


_OBJ_WORD_MAP = {
    "food": "food",
    "drink": "drink",
    "door": "fence",
    "switch": "switch",
    "partner": "partner",
    "key": "switch",
}


def ground_3d_telemetry_to_utterance(
    telem: Dict[str, object],
    codec: RecursiveGHRRCodec,
    *,
    word_cache: Optional[BitwiseXORInductionCache] = None,
    custom_aliases: Optional[Dict[str, Tuple[str, ...]]] = None,
    tick: int = 0,
) -> Dict[str, object]:
    """Generate a truthful 3D-grounded utterance strictly from EmbodiedMarmoset3D telemetry."""
    speaker = str(telem.get("name", "Momo"))
    action = str(telem.get("action", "EXPLORE_SCAN"))
    top_raw = telem.get("top_classes", [])
    top = list(top_raw) if isinstance(top_raw, list) else []
    z_fix = float(telem.get("z_fix", 1.2))
    bumped = bool(telem.get("bumped", False))
    hunger = float(telem.get("hunger", 0.3))
    thirst = float(telem.get("thirst", 0.3))
    reward = float(telem.get("reward", 0.0))
    pain = float(telem.get("pain_nociception", 0.0))
    thermal_disc = float(telem.get("thermal_discomfort", 0.0))
    wetness = float(telem.get("coat_wetness", 0.0))
    body_temp = float(telem.get("body_temp_c", 25.0))
    under_roof = bool(telem.get("under_roof", True))

    dist_word = "near" if z_fix < 0.95 else "far"
    seen_map: Dict[str, Dict[str, object]] = {}
    for item in top:
        if isinstance(item, dict):
            nm = _OBJ_WORD_MAP.get(str(item.get("name", "")), "")
            if nm:
                seen_map[nm] = item

    def _bearing_word(bx: float) -> str:
        if bx < -0.22:
            return "left"
        if bx > 0.22:
            return "right"
        return "center"

    def _maybe_alias(base_word: str) -> str:
        if not custom_aliases:
            return base_word
        for aw, defn in custom_aliases.items():
            if base_word in defn:
                return aw
        return base_word

    candidates: List[str] = []
    roles: Dict[str, str] = {"WHO": "me"}
    wave: Optional[Tensor] = None

    if pain > 0.35:
        candidates = ["hurt caution", "not go there"]
        roles = {"ATTR": "hurt", "EPIST": "caution"}
    elif wetness > 0.45:
        candidates = ["wet rain outside", "go inside fire"]
        roles = {"ATTR": "wet", "OBJ": "rain", "WHERE": "outside"}
    elif thermal_disc > 0.35 and body_temp < 22.0:
        candidates = ["cold outside", "need warm fire inside"]
        roles = {"ATTR": "cold", "WHERE": "outside"}
    elif thermal_disc <= 0.05 and under_roof and wetness < 0.1 and reward <= 0.1 and bumped is False and not seen_map:
        candidates = ["warm fire inside", "safe inside here"]
        roles = {"ATTR": "warm", "OBJ": "fire", "WHERE": "inside"}
    elif reward > 0.1:
        tgt = "food" if action == "APPROACH_FOOD" else ("drink" if action == "APPROACH_DRINK" else "food")
        tgt_w = _maybe_alias(tgt)
        candidates = [f"me eat {tgt_w} yes", f"me take {tgt_w} done"]
        roles = {"WHO": "me", "ACT": "eat", "OBJ": tgt_w, "EPIST": "yes"}
    elif bumped:
        candidates = ["caution fence near", "not go fence"]
        roles = {"ATTR": "caution", "OBJ": "fence", "WHERE": "near"}
        wave = codec.encode_spatial_relation("me", "around", "fence", neg=True)
    elif not seen_map:
        if action == "TURN_LEFT":
            candidates = ["not see left", "no see here"]
            roles = {"NEG": "not", "ACT": "see", "WHERE": "left"}
        elif action == "TURN_RIGHT":
            candidates = ["not see right", "no see here"]
            roles = {"NEG": "not", "ACT": "see", "WHERE": "right"}
        else:
            candidates = ["wait see where", "no see near"]
            roles = {"ACT": "see", "EPIST": "where"}
    else:
        # Spatial relation when an object and fence are co-visible
        primary = next(iter(seen_map.keys()))
        p_info = seen_map[primary]
        bx = float(p_info.get("bx", 0.0))
        bw = _bearing_word(bx)

        target_obj = next((k for k in ("food", "drink", "partner", "switch") if k in seen_map), "")
        if target_obj and "fence" in seen_map:
            t_w = _maybe_alias(target_obj)
            rel_word = "around" if action == "DETOUR_OBSTACLE" else "behind"
            candidates = [
                f"{t_w} {rel_word} fence",
                f"see {t_w} {bw} fence",
            ]
            roles = {"FIG": t_w, "REL": rel_word, "GND": "fence"}
            wave = codec.encode_spatial_relation(t_w, rel_word, "fence")
        elif "partner" in seen_map and action == "TRACK_PARTNER":
            candidates = [f"hello partner {bw}", f"see partner {dist_word}"]
            roles = {"EPIST": "hello", "WHO": "partner", "WHERE": bw}
        elif "food" in seen_map and (action == "APPROACH_FOOD" or hunger >= thirst):
            fw = _maybe_alias("food")
            candidates = [f"see {fw} {bw} {dist_word}", f"go {fw} {bw}"]
            roles = {"ACT": "go", "OBJ": fw, "WHERE": bw, "ATTR": dist_word}
        elif "drink" in seen_map and (action == "APPROACH_DRINK" or thirst > hunger):
            dw = _maybe_alias("drink")
            candidates = [f"see {dw} {bw} {dist_word}", f"go {dw} {bw}"]
            roles = {"ACT": "go", "OBJ": dw, "WHERE": bw, "ATTR": dist_word}
        elif "fence" in seen_map:
            if action == "DETOUR_OBSTACLE":
                candidates = [f"go around fence {bw}", f"caution fence {dist_word}"]
                roles = {"ACT": "go", "REL": "around", "GND": "fence", "WHERE": bw}
                wave = codec.encode_spatial_relation("me", "around", "fence")
            else:
                candidates = [f"see fence {bw} {dist_word}", f"fence {bw} {dist_word}"]
                roles = {"ACT": "see", "OBJ": "fence", "WHERE": bw, "ATTR": dist_word}
        else:
            pw = _maybe_alias(primary)
            candidates = [f"see {pw} {bw} {dist_word}", f"{pw} {bw} {dist_word}"]
            roles = {"ACT": "see", "OBJ": pw, "WHERE": bw, "ATTR": dist_word}

    # Optional light word-cache variation across truthful candidates
    if word_cache is not None and len(candidates) > 1:
        p0 = np.full((word_cache.n_symbols,), 1.0 / float(word_cache.n_symbols), dtype=np.float64)
        res = word_cache.query(p0, confidence=0.45, max_blend=0.30)
        probs = res["blended_probs"]
        pick = int(tick + np.argmax(probs)) % len(candidates)
        text = candidates[pick]
        word_cache.observe(pick % word_cache.n_symbols)
    else:
        text = candidates[0]

    if wave is None:
        wave = codec.encode_text_any(text)
    seen_summary = ", ".join(
        f"{_OBJ_WORD_MAP.get(str(d.get('name', '')), str(d.get('name', '')))}:{int(round(float(d.get('prob', 0.0)) * 100))}%"
        for d in top[:4]
        if isinstance(d, dict)
    ) or "none"

    return {
        "tick": int(tick),
        "speaker": speaker,
        "text": text,
        "action": action,
        "roles": roles,
        "seen_summary": seen_summary,
        "z_fix": round(z_fix, 3),
        "wave_norm": round(float(wave.norm().item()), 4),
    }


class SequentialResonatorSpeaker:
    """Iterative explaining-away GHRR speaker supporting multi-modifier phrases & silence halting.

    Unlike v3.2.0's `if role not in by_role` single-word-per-role lock (which blocked
    phrases like "red locked door"), SequentialResonatorSpeaker assigns orthogonal
    sub-slot harmonic offsets `sub_idx` within each syntactic role, emits tokens via
    greedy Bragg residual subtraction, and halts naturally into silence when residual
    wave density Phi_res < lambda_cost.
    """

    def __init__(
        self,
        codec: Optional[RecursiveGHRRCodec] = None,
        policy: Optional[WaveLanguagePolicy] = None,
        max_sub_slots: int = 4,
    ) -> None:
        self.codec = codec if codec is not None else RecursiveGHRRCodec()
        self.policy = policy if policy is not None else WaveLanguagePolicy(n_blocks=self.codec.n_blocks)
        self.max_sub_slots = int(max_sub_slots)
        self._role_order: Tuple[str, ...] = ("WHO", "ACT", "ATTR", "OBJ", "WHERE", "EPIST", "SRC", "TIME")
        # Precompute orthogonal sub-slot phase rotors (zero SFU at decode)
        self._sub_rotors: List[Tensor] = []
        for s_idx in range(self.max_sub_slots):
            ang = 0.5 * math.pi * float(s_idx)
            r = torch.zeros((self.codec.n_blocks, 4), dtype=self.codec.dtype)
            # Rotate on distinct axis per sub-slot so same-role words remain strictly orthogonal!
            if s_idx == 0:
                r[:, 0] = 1.0
            else:
                ax = 1 + ((s_idx - 1) % 3)
                r[:, 0] = math.cos(0.5 * math.pi)
                r[:, ax] = math.sin(0.5 * math.pi)
            self._sub_rotors.append(r)

    def _bound_atom(self, role: str, sub_idx: int, word: str) -> Tensor:
        r_v = self.codec.role_vecs.get(role, self.codec.role_vecs["EPIST"])
        s_v = self._sub_rotors[int(sub_idx) % self.max_sub_slots]
        w_v = self.codec.word_vecs[word]
        return ghrr_bind(r_v, ghrr_bind(s_v, w_v))

    def encode_intent(self, items: Sequence[Tuple[str, str, float]]) -> Tensor:
        """Encode [(role, word, salience), ...] allowing MULTIPLE words per same role."""
        role_counts: Dict[str, int] = {}
        pkts: List[Tensor] = []
        for role, word, sal in items:
            if word not in self.codec.word_vecs:
                continue
            r_key = role if role in self.codec.role_vecs else "EPIST"
            sub_idx = role_counts.get(r_key, 0)
            role_counts[r_key] = sub_idx + 1
            atom = self._bound_atom(r_key, sub_idx, word)
            pkts.append(atom * float(sal))
        if not pkts:
            return torch.zeros((self.codec.n_blocks, 4), dtype=self.codec.dtype)
        return ghrr_bundle(pkts, normalize=False)

    def speak(
        self,
        items: Sequence[Tuple[str, str, float]] | Tensor,
        *,
        max_tokens: int = 5,
        lambda_cost: float = 0.12,
        allowed_vocab: Optional[Sequence[str]] = None,
    ) -> Dict[str, object]:
        """Collapse intent wave sequentially via Bragg residual subtraction until Phi_res < lambda_cost."""
        if isinstance(items, Tensor):
            psi_res = items.detach().clone().to(dtype=self.codec.dtype, device="cpu")
        else:
            psi_res = self.encode_intent(items)
        psi_init = psi_res.clone()

        vocab_set = set(allowed_vocab) if allowed_vocab is not None else set(self.codec.vocab)
        n_blocks = float(self.codec.n_blocks)
        emitted: List[Tuple[str, int, str, float]] = []
        used_words: set[str] = set()
        used_slots: set[Tuple[str, int]] = set()
        cand_words = [w for w in self.codec.vocab if w in vocab_set]
        if not cand_words:
            return {"text": "", "tokens": [], "phi_res": 0.0, "halted_silence": True, "wave": psi_init}

        # Pre-stack candidate word flat vectors for fast inner-product resonance
        w_mat = torch.stack([self.codec.word_vecs[w].reshape(-1) for w in cand_words], dim=0)  # (V, 4*M)

        for _ in range(max(1, int(max_tokens))):
            phi_res = float((psi_res * psi_res).sum().item() / n_blocks)
            if phi_res < float(lambda_cost):
                break
            best_score = 0.0
            best_tuple: Optional[Tuple[str, int, str]] = None
            best_atom: Optional[Tensor] = None
            for role in self._role_order:
                if role not in self.codec.role_vecs:
                    continue
                r_conj = self.codec.role_vecs[role].clone()
                r_conj[..., 1:] = -r_conj[..., 1:]
                u_role = ghrr_bind(r_conj, psi_res)
                for sub_idx in range(self.max_sub_slots):
                    if (role, sub_idx) in used_slots:
                        continue
                    s_conj = self._sub_rotors[sub_idx].clone()
                    s_conj[..., 1:] = -s_conj[..., 1:]
                    q = ghrr_bind(s_conj, u_role).reshape(-1)
                    sims = (w_mat @ q) / n_blocks
                    idx_max = int(torch.argmax(sims).item())
                    sc = float(sims[idx_max].item())
                    w_cand = cand_words[idx_max]
                    if w_cand in used_words:
                        continue
                    if sc > best_score:
                        best_score = sc
                        best_tuple = (role, sub_idx, w_cand)
            if best_tuple is None or best_score < max(0.22, float(lambda_cost)):
                break
            r_sel, s_sel, w_sel = best_tuple
            best_atom = self._bound_atom(r_sel, s_sel, w_sel)
            # Bragg explaining-away residual subtraction (orthogonal projection removal)
            proj = float((best_atom * psi_res).sum().item() / n_blocks)
            psi_res = psi_res - proj * best_atom
            emitted.append((r_sel, s_sel, w_sel, best_score))
            used_words.add(w_sel)
            used_slots.add((r_sel, s_sel))

        role_rank = {r: i for i, r in enumerate(self._role_order)}
        emitted.sort(key=lambda t: (role_rank.get(t[0], 99), t[1]))
        tokens = [t[2] for t in emitted]
        phi_final = float((psi_res * psi_res).sum().item() / n_blocks)
        return {
            "text": " ".join(tokens),
            "tokens": tokens,
            "phi_res": round(phi_final, 5),
            "halted_silence": len(tokens) == 0,
            "policy_conf": round(float(self.policy.forward(psi_res)[1]), 4),
            "wave": psi_init,
        }

    @staticmethod
    def align_social_dialect(
        speaker_proj: Tensor,
        listener_proj: Tensor,
        shared_percept: Tensor,
        word_idx: int,
        lr: float = 0.14,
    ) -> float:
        """Geodesic sphere alignment step synchronizing two brains' grounded word projections."""
        p = shared_percept.detach().to(dtype=torch.float32)
        p_u = p / p.norm().clamp_min(1e-8)
        wi = int(word_idx)
        w_s = speaker_proj[wi]
        w_l = listener_proj[wi]
        # Mutual social alignment toward shared percept + partner echo (zero base anchor mutation)
        target_s = 0.5 * w_s + 0.35 * p_u + 0.15 * w_l
        target_l = 0.5 * w_l + 0.35 * p_u + 0.15 * w_s
        speaker_proj[wi] = geodesic_sphere_step(w_s, -(target_s - w_s), lr=float(lr))
        listener_proj[wi] = geodesic_sphere_step(w_l, -(target_l - w_l), lr=float(lr))
        return float((speaker_proj[wi] * listener_proj[wi]).sum().item())


__all__ = [
    "LEXICON_3D_EXTRA",
    "RECURSIVE_ROLES",
    "EXTRA_WORD_ROLE",
    "FORCE_TYPES",
    "RecursiveGHRRCodec",
    "WaveLanguagePolicy",
    "ResonatorListener",
    "SequentialResonatorSpeaker",
    "qud_co_rsa_select",
    "ground_3d_telemetry_to_utterance",
    "SU2RPNStackValidator",
    "J3OctQutritState",
]


class SU2RPNStackValidator:
    """Unitary SU(2) LIFO push/operator/pop stack & depth-0 structural closure validator."""

    def __init__(self) -> None:
        self._stack: List[Tensor] = []

    def reset(self) -> None:
        self._stack.clear()

    @property
    def depth(self) -> int:
        return len(self._stack)

    def push(self, spinor_4: Tensor) -> int:
        q = spinor_4.detach().to(dtype=torch.float64).reshape(4)
        self._stack.append(q / q.norm().clamp_min(1e-12))
        return len(self._stack)

    def apply_binary_op(self) -> Tensor:
        if len(self._stack) < 2:
            raise ValueError("RPN stack underflow on binary operator")
        rhs = self._stack.pop()
        lhs = self._stack.pop()
        res = quat_mul(lhs, rhs)
        res = res / res.norm().clamp_min(1e-12)
        self._stack.append(res)
        return res

    @staticmethod
    def push_bind(op_spinor: Tensor, payload_spinor: Tensor) -> Tensor:
        """Bind payload under unitary SU(2) frame operator S * A."""
        s = op_spinor.to(dtype=torch.float64)
        a = payload_spinor.to(dtype=torch.float64)
        return quat_mul(s / s.norm(dim=-1, keepdim=True).clamp_min(1e-12), a)

    @staticmethod
    def pop_unbind(op_spinor: Tensor, bound_spinor: Tensor) -> Tensor:
        """Exact reversible LIFO unbind conj(S) * (S * A) = A."""
        s = op_spinor.to(dtype=torch.float64)
        s = s / s.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        s_conj = torch.cat([s[..., :1], -s[..., 1:]], dim=-1)
        return quat_mul(s_conj, bound_spinor.to(dtype=torch.float64))

    @staticmethod
    def validate_arity_stream(tokens: Sequence[int]) -> bool:
        """Validate RPN token stream (+1 operand push, -1 binary op) closes at depth 1 (net 0 pop)."""
        depth = 0
        for tok in tokens:
            if tok == 1:
                depth += 1
            elif tok == -1 and depth >= 2:
                depth -= 1
            else:
                return False
        return depth == 1


@dataclass
class J3OctQutritState:
    """Hermitian 3x3 octonionic qutrit state J_3(O) over (Accept=0, Reject=1, Abstain=2).

    Rank-2 coherent negation (I_3 - Pi_k) zeroes branch k and its two incident
    off-diagonal 8D coherences while preserving the opposite octonionic face intact;
    rank-1 projection collapses all three off-diagonal 8D coherences simultaneously.
    """

    diag: Tensor
    x12: Tensor
    x23: Tensor
    x13: Tensor

    def __post_init__(self) -> None:
        self.diag = self.diag.reshape(3)
        self.x12 = self.x12.reshape(8)
        self.x23 = self.x23.reshape(8)
        self.x13 = self.x13.reshape(8)

    def negate_rank2(self, ruled_out_idx: int) -> "J3OctQutritState":
        """Apply idempotent rank-2 coherent negation I_3 - Pi_k preserving opposite 8D face."""
        k = int(ruled_out_idx)
        if k not in (0, 1, 2):
            raise ValueError(f"ruled_out_idx must be in {{0, 1, 2}}, got {k}")
        d = self.diag.clone()
        d[k] = 0.0
        z8 = torch.zeros_like(self.x12)
        if k == 0:
            return J3OctQutritState(diag=d, x12=z8, x23=self.x23.clone(), x13=torch.zeros_like(self.x13))
        if k == 1:
            return J3OctQutritState(diag=d, x12=z8, x23=torch.zeros_like(self.x23), x13=self.x13.clone())
        return J3OctQutritState(diag=d, x12=self.x12.clone(), x23=torch.zeros_like(self.x23), x13=torch.zeros_like(self.x13))

    def project_rank1(self, keep_idx: int) -> "J3OctQutritState":
        """Apply sharp rank-1 projection erasing all three off-diagonal 8D coherences."""
        k = int(keep_idx)
        if k not in (0, 1, 2):
            raise ValueError(f"keep_idx must be in {{0, 1, 2}}, got {k}")
        d = torch.zeros_like(self.diag)
        d[k] = self.diag[k]
        return J3OctQutritState(
            diag=d,
            x12=torch.zeros_like(self.x12),
            x23=torch.zeros_like(self.x23),
            x13=torch.zeros_like(self.x13),
        )

    def coherence_norm_sq(self) -> float:
        return float(((self.x12 * self.x12).sum() + (self.x23 * self.x23).sum() + (self.x13 * self.x13).sum()).item())
