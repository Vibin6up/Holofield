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
"""Atomic 0o600 SHA-256 JSON checkpointing for DualMarmosetWorld (zero pickle).

Persists the full deterministic state of both Marmoset brains (up to 14 Holospheres,
3 Holons + Procrustes taps + per-channel keys/values + quarantine + episode metadata,
WaveBus RNS clock + OMP-1 myelin, AstrocytePurinergicState, OpAL*, toroidal grid,
binocular S^2-V2.1 vision, LLM trust/reliability, vocal/cerebellar weights, beliefs,
and world state) with atomic temp-replace writes and strict SHA-256 verification.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Tuple

import numpy as np
import torch
from torch import Tensor

if TYPE_CHECKING:
    from holofield.connectome import MarmosetBrain
    from holofield.developmental_agent import AutonomousMarmosetAgent
    from holofield.marmoset_world import DualMarmosetWorld

SCHEMA_VERSION = "holofield_ckpt_v1"

_DTYPE_MAP: Dict[str, torch.dtype] = {
    "float64": torch.float64,
    "float32": torch.float32,
    "float16": torch.float16,
    "int64": torch.int64,
    "int32": torch.int32,
    "int8": torch.int8,
    "bool": torch.bool,
}
_INV_DTYPE_MAP: Dict[torch.dtype, str] = {v: k for k, v in _DTYPE_MAP.items()}


def _tensor_to_json(t: Tensor) -> Dict[str, object]:
    td = t.detach().cpu().contiguous()
    dtype_name = _INV_DTYPE_MAP.get(td.dtype, "float32")
    if td.dtype != _DTYPE_MAP[dtype_name]:
        td = td.to(dtype=_DTYPE_MAP[dtype_name])
    arr = td.numpy()
    raw_bytes = arr.astype(arr.dtype.newbyteorder("<"), copy=False).tobytes()
    return {
        "dtype": dtype_name,
        "shape": list(td.shape),
        "b64_le": base64.b64encode(raw_bytes).decode("ascii"),
    }


def _tensor_from_json(d: Dict[str, object]) -> Tensor:
    dtype_name = str(d["dtype"])
    dtype = _DTYPE_MAP[dtype_name]
    shape = [int(x) for x in d["shape"]]  # type: ignore[union-attr]
    if "b64_le" in d:
        np_dtype_map = {
            "float64": np.dtype("<f8"),
            "float32": np.dtype("<f4"),
            "float16": np.dtype("<f2"),
            "int64": np.dtype("<i8"),
            "int32": np.dtype("<i4"),
            "int8": np.dtype("i1"),
            "bool": np.dtype("bool"),
        }
        raw = base64.b64decode(str(d["b64_le"]))
        arr = np.frombuffer(raw, dtype=np_dtype_map[dtype_name]).copy().reshape(shape)
        return torch.from_numpy(arr).to(dtype=dtype)
    data = d["data"]
    return torch.tensor(data, dtype=dtype).reshape(shape)


def _canonical_sha256(obj: Dict[str, object]) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _serialize_brain(brain: MarmosetBrain) -> Dict[str, object]:
    ganglia_json: Dict[str, object] = {}
    for g_name, g in brain.ganglia.items():
        ganglia_json[g_name] = {
            "state": _tensor_to_json(g.state),
            "last_anchor": _tensor_to_json(g.last_anchor),
            "slot_state": _tensor_to_json(g.slot_state),
            "slot_age": _tensor_to_json(g.slot_age),
            "nmda_survival": _tensor_to_json(g.nmda_survival),
            "src_idx": _tensor_to_json(g.src_idx),
            "sink_scores": _tensor_to_json(g.sink_scores),
            "j_sparse": _tensor_to_json(g.j_sparse),
            "w_out": _tensor_to_json(g.w_out),
            "velocity": _tensor_to_json(g.velocity),
            "grad_plasticity_boost": _tensor_to_json(g.grad_plasticity_boost),
            "cp_state": g.cp_state,
            "maturity": float(g.maturity),
        }

    holons_json: Dict[str, object] = {}
    for h_name, h in brain.holons.items():
        channels = [
            {
                "channel_id": int(ch.channel_id),
                "weight": _tensor_to_json(ch.weight),
                "maturity": ch.maturity,
                "gloss": ch.gloss,
                "source_tag": ch.source_tag,
            }
            for ch in h.channels
        ]
        taps = {
            t_name: {
                "procrustes_r": _tensor_to_json(t.procrustes_r),
                "procrustes_scale": float(t.procrustes_scale),
                "protected_keys": [_tensor_to_json(k) for k in t.protected_keys],
                "protected_vals": [_tensor_to_json(v) for v in t.protected_vals],
                "channel_keys": {
                    str(cid): [_tensor_to_json(k) for k in ks]
                    for cid, ks in t.channel_keys.items()
                },
                "channel_vals": {
                    str(cid): [_tensor_to_json(v) for v in vs]
                    for cid, vs in t.channel_vals.items()
                },
            }
            for t_name, t in h.taps.items()
        }
        quar_json = [
            {
                "tap": str(q.get("tap", "")),
                "key": _tensor_to_json(q["key"]),  # type: ignore[arg-type]
                "value": _tensor_to_json(q["value"]),  # type: ignore[arg-type]
                "source_tag": str(q.get("source_tag", "LLM_PROPOSAL")),
                "gloss": str(q.get("gloss", "")),
                "status": str(q.get("status", "AWAITING_ANCHOR")),
            }
            for q in h.quarantine_episodes[-64:]
        ]
        ep_meta = [
            {
                "tap": m.get("tap"),
                "channel_id": m.get("channel_id"),
                "source_tag": m.get("source_tag"),
                "gloss": m.get("gloss"),
                "event_boundary_id": m.get("event_boundary_id"),
                "wave_phase_stamp": list(m["wave_phase_stamp"]) if m.get("wave_phase_stamp") is not None else None,
            }
            for m in h.episode_metadata
        ]
        holons_json[h_name] = {
            "channels": channels,
            "taps": taps,
            "quarantine_episodes": quar_json,
            "episode_metadata": ep_meta,
            "certified_registry": list(h.certified_registry),
            "next_proposal_id": int(h._next_proposal_id),
            "spawn_count": int(h.spawn_count),
            "prune_count": int(h.prune_count),
            "hot_slots": int(h.budget.hot_slots),
            "cold_slots": int(h.budget.cold_slots),
        }

    return {
        "bilateral_v4": bool(getattr(brain, "bilateral_v4", False)),
        "ganglia_r": {
            gn: {
                "state": _tensor_to_json(gr.state),
                "last_anchor": _tensor_to_json(gr.last_anchor),
                "slot_state": _tensor_to_json(gr.slot_state),
                "slot_age": _tensor_to_json(gr.slot_age),
                "nmda_survival": _tensor_to_json(gr.nmda_survival),
                "j_sparse": _tensor_to_json(gr.j_sparse),
                "w_out": _tensor_to_json(gr.w_out),
            }
            for gn, gr in getattr(brain, "ganglia_r", {}).items()
        },
        "position": [float(x) for x in brain.position],
        "drives": {
            "hunger": float(brain.drives.hunger),
            "thirst": float(brain.drives.thirst),
            "sleep_pressure": float(brain.drives.sleep_pressure),
        },
        "opal": {
            "go": _tensor_to_json(brain.opal.go),
            "nogo": _tensor_to_json(brain.opal.nogo),
            "eta_pos": float(brain.opal.eta_pos),
            "eta_neg": float(brain.opal.eta_neg),
        },
        "torus": {
            "state": _tensor_to_json(brain.torus.state),
            "coords": [float(c) for c in brain.torus.coords],
        },
        "wave_bus": {
            "myelin": _tensor_to_json(brain.wave_bus.myelin),
            "clock": {
                "step_count": int(brain.wave_bus.clock.step_count),
                "slow_phase": float(brain.wave_bus.clock.slow_phase),
                "re": _tensor_to_json(brain.wave_bus.clock.re),
                "im": _tensor_to_json(brain.wave_bus.clock.im),
            },
        },
        "sleep": {
            "mode": brain.sleep.mode,
            "astro_buf": {
                "dtype": "float32",
                "shape": list(brain.sleep.astro.buf.shape),
                "data": brain.sleep.astro.buf.reshape(-1).tolist(),
            },
            "m_astro": brain.sleep.astro.m_astro.tolist(),
        },
        "neuromod": brain.neuromod.state_dict(),
        "last_speech": brain.last_speech,
        "last_da_rpe": float(brain.last_da_rpe),
        "last_vigilance": float(brain.last_vigilance),
        "last_src_tag": brain.last_src_tag,
        "partner_reliability": float(brain.partner_reliability),
        "human_reliability": float(brain.human_reliability),
        "hemispheres": brain.hemispheres.snapshot(),
        "ganglia": ganglia_json,
        "holons": holons_json,
        "vision_cfg": (
            {
                "c0": int(brain.vision.c0),
                "c1": int(brain.vision.c1),
                "k_ticks": int(brain.vision.k_ticks),
                "dt": float(brain.vision.dt),
                "alpha": float(brain.vision.alpha),
                "mu": float(brain.vision.mu),
                "wk_kappa": float(brain.vision.wk_kappa),
                "use_dilated_wave": bool(brain.vision.use_dilated_wave),
                "use_mean_field": bool(brain.vision.use_mean_field),
                "use_mono_kernel": bool(getattr(brain.vision, "use_mono_kernel", False)),
            }
            if brain.vision is not None
            else None
        ),
        "vision": (
            {k: _tensor_to_json(v) for k, v in brain.vision.state_dict().items()}
            if brain.vision is not None
            else None
        ),
    }


def _restore_brain(brain: MarmosetBrain, data: Dict[str, object]) -> None:
    brain.position = [float(x) for x in data["position"]]  # type: ignore[union-attr]
    dr = data["drives"]  # type: ignore[assignment]
    brain.drives.hunger = float(dr["hunger"])  # type: ignore[index]
    brain.drives.thirst = float(dr["thirst"])  # type: ignore[index]
    brain.drives.sleep_pressure = float(dr["sleep_pressure"])  # type: ignore[index]

    op = data["opal"]  # type: ignore[assignment]
    go_loaded = _tensor_from_json(op["go"])  # type: ignore[index]
    nogo_loaded = _tensor_from_json(op["nogo"])  # type: ignore[index]
    n_op = min(int(brain.opal.go.numel()), int(go_loaded.numel()))
    brain.opal.go[:n_op].copy_(go_loaded[:n_op])
    brain.opal.nogo[:n_op].copy_(nogo_loaded[:n_op])
    brain.opal.eta_pos = float(op["eta_pos"])  # type: ignore[index]
    brain.opal.eta_neg = float(op["eta_neg"])  # type: ignore[index]

    tr = data["torus"]  # type: ignore[assignment]
    brain.torus.state = _tensor_from_json(tr["state"])  # type: ignore[index]
    brain.torus.coords = [float(c) for c in tr["coords"]]  # type: ignore[index]

    wb = data["wave_bus"]  # type: ignore[assignment]
    m_old = _tensor_from_json(wb["myelin"])  # type: ignore[index]
    n_m = min(int(m_old.numel()), int(brain.wave_bus.myelin.numel()))
    brain.wave_bus.myelin[:n_m].copy_(m_old[:n_m])
    ck = wb["clock"]  # type: ignore[index]
    brain.wave_bus.clock.step_count = int(ck["step_count"])
    brain.wave_bus.clock.slow_phase = float(ck["slow_phase"])
    brain.wave_bus.clock.re = _tensor_from_json(ck["re"])
    brain.wave_bus.clock.im = _tensor_from_json(ck["im"])

    sl = data["sleep"]  # type: ignore[assignment]
    brain.sleep.mode = str(sl["mode"])  # type: ignore[index]
    ab = sl["astro_buf"]  # type: ignore[index]
    arr = np.array(ab["data"], dtype=np.float32).reshape(tuple(int(x) for x in ab["shape"]))
    n_a = min(int(arr.shape[0]), int(brain.sleep.astro.buf.shape[0]))
    brain.sleep.astro.buf[:n_a] = arr[:n_a]
    m_raw = sl.get("m_astro")  # type: ignore[union-attr]
    if isinstance(m_raw, list):
        m_arr = np.array(m_raw, dtype=np.float32)
        n_ma = min(int(m_arr.shape[0]), int(brain.sleep.astro.m_astro.shape[0]))
        brain.sleep.astro.m_astro[:n_ma] = m_arr[:n_ma]
    nm_raw = data.get("neuromod")
    if isinstance(nm_raw, dict):
        brain.neuromod.load_state_dict(nm_raw)

    brain.last_speech = str(data.get("last_speech", ""))
    brain.last_da_rpe = float(data.get("last_da_rpe", 0.0))  # type: ignore[arg-type]
    brain.last_vigilance = float(data.get("last_vigilance", 1.0))  # type: ignore[arg-type]
    brain.last_src_tag = str(data.get("last_src_tag", "SELF_PERCEPT"))
    brain.partner_reliability = float(data.get("partner_reliability", 0.85))  # type: ignore[arg-type]
    brain.human_reliability = float(data.get("human_reliability", 0.80))  # type: ignore[arg-type]
    hd_hemi = data.get("hemispheres")
    if isinstance(hd_hemi, dict):
        brain.hemispheres.alpha_logic = float(hd_hemi.get("alpha_logic", 0.65))
        brain.hemispheres.alpha_bias = float(hd_hemi.get("alpha_bias", 0.0))
        brain.hemispheres.callosal_coherence = float(hd_hemi.get("callosal_coherence", 0.70))
        brain.hemispheres.creative_breakthroughs = int(hd_hemi.get("creative_breakthroughs", 0))
        brain.hemispheres.logic_verifications = int(hd_hemi.get("logic_verifications", 0))
        brain.hemispheres._update_mode()

    for g_name, gd in data["ganglia"].items():  # type: ignore[union-attr]
        if g_name not in brain.ganglia:
            continue
        g = brain.ganglia[g_name]
        st_l = _tensor_from_json(gd["state"])
        if st_l.shape != g.state.shape:
            continue
        g.state.copy_(st_l)
        g.last_anchor.copy_(_tensor_from_json(gd["last_anchor"]))
        g.slot_state.copy_(_tensor_from_json(gd["slot_state"]))
        g.slot_age.copy_(_tensor_from_json(gd["slot_age"]))
        g.nmda_survival.copy_(_tensor_from_json(gd["nmda_survival"]))
        g.src_idx.copy_(_tensor_from_json(gd["src_idx"]))
        g.sink_scores.copy_(_tensor_from_json(gd["sink_scores"]))
        with torch.no_grad():
            g.j_sparse.copy_(_tensor_from_json(gd["j_sparse"]))
            g.w_out.copy_(_tensor_from_json(gd["w_out"]))
        if "velocity" in gd:
            g.velocity.copy_(_tensor_from_json(gd["velocity"]))
        else:
            g.velocity.zero_()
        if "grad_plasticity_boost" in gd:
            g.grad_plasticity_boost.copy_(_tensor_from_json(gd["grad_plasticity_boost"]))
        else:
            g.grad_plasticity_boost.zero_()
        g.cp_state = gd["cp_state"]
        g.maturity = float(gd["maturity"])

    gr_raw = data.get("ganglia_r")
    if isinstance(gr_raw, dict):
        for g_name, gd in gr_raw.items():
            if g_name not in brain.ganglia_r or not isinstance(gd, dict):
                continue
            gr = brain.ganglia_r[g_name]
            st_r = _tensor_from_json(gd["state"])
            if st_r.shape != gr.state.shape:
                continue
            gr.state.copy_(st_r)
            gr.last_anchor.copy_(_tensor_from_json(gd["last_anchor"]))
            gr.slot_state.copy_(_tensor_from_json(gd["slot_state"]))
            gr.slot_age.copy_(_tensor_from_json(gd["slot_age"]))
            gr.nmda_survival.copy_(_tensor_from_json(gd["nmda_survival"]))
            with torch.no_grad():
                gr.j_sparse.copy_(_tensor_from_json(gd["j_sparse"]))
                gr.w_out.copy_(_tensor_from_json(gd["w_out"]))

    from holofield.holon import HolonChannel

    for h_name, hd in data["holons"].items():  # type: ignore[union-attr]
        if h_name not in brain.holons:
            continue
        h = brain.holons[h_name]
        h.channels = [
            HolonChannel(
                channel_id=int(ch["channel_id"]),
                weight=_tensor_from_json(ch["weight"]),
                maturity=ch["maturity"],
                gloss=str(ch["gloss"]),
                source_tag=ch["source_tag"],
            )
            for ch in hd["channels"]
        ]
        for t_name, td in hd["taps"].items():
            if t_name not in h.taps:
                continue
            tap = h.taps[t_name]
            tap.procrustes_r = _tensor_from_json(td["procrustes_r"])
            tap.procrustes_scale = float(td["procrustes_scale"])
            tap.protected_keys = [_tensor_from_json(k) for k in td["protected_keys"]]
            tap.protected_vals = [_tensor_from_json(v) for v in td["protected_vals"]]
            tap.channel_keys = {0: tap.protected_keys}
            tap.channel_vals = {0: tap.protected_vals}
            for cid_s, ks in (td.get("channel_keys") or {}).items():
                cid = int(cid_s)
                if cid != 0:
                    tap.channel_keys[cid] = [_tensor_from_json(k) for k in ks]
            for cid_s, vs in (td.get("channel_vals") or {}).items():
                cid = int(cid_s)
                if cid != 0:
                    tap.channel_vals[cid] = [_tensor_from_json(v) for v in vs]
        if "quarantine_episodes" in hd:
            h.quarantine_episodes = [
                {
                    "tap": str(q.get("tap", "")),
                    "key": _tensor_from_json(q["key"]),
                    "value": _tensor_from_json(q["value"]),
                    "source_tag": str(q.get("source_tag", "LLM_PROPOSAL")),
                    "gloss": str(q.get("gloss", "")),
                    "status": str(q.get("status", "AWAITING_ANCHOR")),
                }
                for q in hd["quarantine_episodes"]
            ]
        h._invalidate_cache()
        h.episode_metadata = [
            {
                "tap": m.get("tap"),
                "channel_id": m.get("channel_id"),
                "source_tag": m.get("source_tag"),
                "gloss": m.get("gloss"),
                "event_boundary_id": m.get("event_boundary_id"),
                "wave_phase_stamp": tuple(m["wave_phase_stamp"]) if m.get("wave_phase_stamp") is not None else None,
            }
            for m in hd.get("episode_metadata", [])
        ]
        h.certified_registry = [dict(x) for x in hd.get("certified_registry", [])]
        h._next_proposal_id = int(hd.get("next_proposal_id", h._next_proposal_id))
        h.spawn_count = int(hd["spawn_count"])
        h.prune_count = int(hd["prune_count"])
        h.budget.hot_slots = int(hd.get("hot_slots", len(h.channels)))
        h.budget.cold_slots = int(hd.get("cold_slots", 0))

    vis_cfg = data.get("vision_cfg")
    if isinstance(vis_cfg, dict) and brain.vision is not None:
        from holofield.vision import BinocularS2VisualCortex

        c0_v = int(vis_cfg.get("c0", brain.vision.c0))
        c1_v = int(vis_cfg.get("c1", brain.vision.c1))
        k_v = int(vis_cfg.get("k_ticks", brain.vision.k_ticks))
        dt_v = float(vis_cfg.get("dt", brain.vision.dt))
        al_v = float(vis_cfg.get("alpha", brain.vision.alpha))
        mu_v = float(vis_cfg.get("mu", brain.vision.mu))
        wk_v = float(vis_cfg.get("wk_kappa", brain.vision.wk_kappa))
        dil_v = bool(vis_cfg.get("use_dilated_wave", brain.vision.use_dilated_wave))
        mf_v = bool(vis_cfg.get("use_mean_field", brain.vision.use_mean_field))
        mono_v = bool(vis_cfg.get("use_mono_kernel", getattr(brain.vision, "use_mono_kernel", False)))
        if (
            c0_v != brain.vision.c0
            or c1_v != brain.vision.c1
            or k_v != brain.vision.k_ticks
            or abs(dt_v - brain.vision.dt) > 1e-6
            or abs(al_v - brain.vision.alpha) > 1e-6
            or abs(mu_v - brain.vision.mu) > 1e-6
            or abs(wk_v - brain.vision.wk_kappa) > 1e-6
            or dil_v != brain.vision.use_dilated_wave
            or mf_v != brain.vision.use_mean_field
            or mono_v != bool(getattr(brain.vision, "use_mono_kernel", False))
        ):
            brain.vision = BinocularS2VisualCortex(
                c0=c0_v,
                c1=c1_v,
                k_ticks=k_v,
                dt=dt_v,
                alpha=al_v,
                mu=mu_v,
                wk_kappa=wk_v,
                use_fused_cuda=brain.vision.use_fused_cuda,
                use_dilated_wave=dil_v,
                use_mean_field=mf_v,
                use_mono_kernel=mono_v,
            )

    vis_data = data.get("vision")
    if isinstance(vis_data, dict) and brain.vision is not None:
        sd = brain.vision.state_dict()
        with torch.no_grad():
            for vk, vd in vis_data.items():
                if vk in sd and vk not in ("grid_x", "grid_y"):
                    vt = _tensor_from_json(vd)
                    if vt.shape == sd[vk].shape:
                        sd[vk].copy_(vt)

    gr_data = data.get("ganglia_r")
    if isinstance(gr_data, dict) and getattr(brain, "ganglia_r", None):
        with torch.no_grad():
            for gn, gd in gr_data.items():
                gr = brain.ganglia_r.get(gn)
                if gr is None or not isinstance(gd, dict):
                    continue
                for key in ("state", "last_anchor", "slot_state", "slot_age", "nmda_survival", "j_sparse", "w_out"):
                    if key in gd:
                        t_v = _tensor_from_json(gd[key])
                        dst = getattr(gr, key)
                        if t_v.shape == dst.shape:
                            dst.copy_(t_v.to(device=dst.device, dtype=dst.dtype))


def _serialize_agent(agent: AutonomousMarmosetAgent) -> Dict[str, object]:
    return {
        "vocab": list(agent.vocab),
        "custom_word_roles": dict(agent.custom_word_roles),
        "custom_word_defs": {k: list(v) for k, v in agent.custom_word_defs.items()},
        "w_vocal": _tensor_to_json(agent.w_vocal),
        "w_neural_vocal": _tensor_to_json(agent.w_neural_vocal),
        "w_cb": _tensor_to_json(agent.w_cb),
        "vocal_habituation": _tensor_to_json(agent.vocal_habituation),
        "last_cb_err_norm": float(agent.last_cb_err_norm),
        "danger_nogo": [[int(k[0]), int(k[1]), float(v)] for k, v in agent.danger_nogo.items()],
        "recorded_hazard_tiles": [[int(k[0]), int(k[1])] for k in sorted(agent._recorded_hazard_tiles)],
        "recorded_lexical_words": sorted(agent._recorded_lexical_words),
        "reliability": {"alpha": float(agent.reliability.alpha), "beta": float(agent.reliability.beta)},
        "human_reliability": {"alpha": float(agent.human_reliability.alpha), "beta": float(agent.human_reliability.beta)},
        "vocal_attempts": int(agent.vocal_attempts),
        "vocal_hits": int(agent.vocal_hits),
        "belief": {
            "held_item": agent.belief.held_item,
            "known_door_color": agent.belief.known_door_color,
            "believed_lever_rule": agent.belief.believed_lever_rule,
            "last_rule_obs_id": agent.belief.last_rule_obs_id,
            "partner_needs_food": bool(agent.belief.partner_needs_food),
            "partner_needs_drink": bool(agent.belief.partner_needs_drink),
            "patrol_idx": int(agent.belief.patrol_idx),
        },
    }


def _restore_agent(agent: AutonomousMarmosetAgent, data: Dict[str, object]) -> None:
    from holofield.developmental_agent import FULL_VOCAB_34, NEURAL_VOCAL_DIM
    from holofield.neuromodulation import YagishitaEligibilityTrace

    vocab_list = [str(w) for w in data.get("vocab", FULL_VOCAB_34)]  # type: ignore[union-attr]
    agent.vocab = vocab_list
    agent.word_to_idx = {w: i for i, w in enumerate(agent.vocab)}
    agent.custom_word_roles = {str(k): str(v) for k, v in data.get("custom_word_roles", {}).items()}  # type: ignore[union-attr]
    agent.custom_word_defs = {
        str(k): tuple(str(x) for x in v)
        for k, v in data.get("custom_word_defs", {}).items()  # type: ignore[union-attr]
    }
    agent.w_vocal = _tensor_from_json(data["w_vocal"])  # type: ignore[arg-type]
    if "w_neural_vocal" in data:
        agent.w_neural_vocal = _tensor_from_json(data["w_neural_vocal"])  # type: ignore[arg-type]
    else:
        agent.w_neural_vocal = torch.zeros((NEURAL_VOCAL_DIM, agent.w_vocal.shape[1]), dtype=torch.float32)
    agent.w_cb = _tensor_from_json(data["w_cb"])  # type: ignore[arg-type]
    agent.vocal_habituation = _tensor_from_json(data["vocal_habituation"])  # type: ignore[arg-type]
    agent.vocal_trace = YagishitaEligibilityTrace(tuple(agent.w_vocal.shape), alpha_rise=0.25, alpha_slow=0.72)
    agent.neural_vocal_trace = YagishitaEligibilityTrace(tuple(agent.w_neural_vocal.shape), alpha_rise=0.25, alpha_slow=0.72)
    agent.last_neural_feat = torch.zeros((NEURAL_VOCAL_DIM,), dtype=torch.float32)
    agent.last_emitted_mask = torch.zeros((agent.w_vocal.shape[1],), dtype=torch.float32)
    agent.last_cb_err_norm = float(data["last_cb_err_norm"])  # type: ignore[arg-type]
    agent.danger_nogo = {(int(r[0]), int(r[1])): float(r[2]) for r in data.get("danger_nogo", [])}  # type: ignore[union-attr]
    agent._recorded_hazard_tiles = {(int(r[0]), int(r[1])) for r in data.get("recorded_hazard_tiles", [])}  # type: ignore[union-attr]
    agent._recorded_lexical_words = {str(w) for w in data.get("recorded_lexical_words", [])}  # type: ignore[union-attr]
    rel = data["reliability"]  # type: ignore[assignment]
    agent.reliability.alpha = float(rel["alpha"])  # type: ignore[index]
    agent.reliability.beta = float(rel["beta"])  # type: ignore[index]
    hrel = data.get("human_reliability")  # type: ignore[assignment]
    if isinstance(hrel, dict):
        agent.human_reliability.alpha = float(hrel["alpha"])
        agent.human_reliability.beta = float(hrel["beta"])
    agent.brain.human_reliability = agent.human_reliability.reliability
    agent._episode_da_pos = 0.0
    agent.vocal_attempts = int(data["vocal_attempts"])  # type: ignore[arg-type]
    agent.vocal_hits = int(data["vocal_hits"])  # type: ignore[arg-type]
    bl = data["belief"]  # type: ignore[assignment]
    agent.belief.held_item = bl["held_item"]  # type: ignore[index]
    agent.belief.known_door_color = bl["known_door_color"]  # type: ignore[index]
    agent.belief.believed_lever_rule = str(bl.get("believed_lever_rule", "MATCH_COLOR"))  # type: ignore[attr-defined]
    agent.belief.last_rule_obs_id = bl.get("last_rule_obs_id")  # type: ignore[attr-defined]
    agent.belief.partner_needs_food = bool(bl["partner_needs_food"])  # type: ignore[index]
    agent.belief.partner_needs_drink = bool(bl["partner_needs_drink"])  # type: ignore[index]
    agent.belief.patrol_idx = int(bl.get("patrol_idx", 0))  # type: ignore[attr-defined]
    agent.belief.directive_target = None
    agent.belief.directive_ttl = 0
    agent.belief.human_attention_ttl = 0
    agent.last_cb_input = None
    agent.last_cb_pred = None


def _fsync_dir(directory: Path) -> None:
    try:
        dir_fd = os.open(str(directory), os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except OSError:
        pass


def _prev_backup_path(target: Path) -> Path:
    return target.with_name(f"{target.stem}.prev{target.suffix}")


def _write_verified_payload(payload: Dict[str, object], target: Path) -> Dict[str, object]:
    payload_json = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(payload_json.encode("utf-8")).hexdigest()
    tmp_path = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    encoded = f'{{"payload":{payload_json},"schema":"{SCHEMA_VERSION}","sha256":"{digest}"}}'.encode("utf-8")
    fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        view = memoryview(encoded)
        while view:
            written = os.write(fd, view)
            view = view[written:]
        os.fsync(fd)
    finally:
        os.close(fd)
    if target.exists():
        prev_ok, _ = verify_checkpoint(target)
        if prev_ok:
            prev_path = _prev_backup_path(target)
            prev_tmp = target.with_name(f".{prev_path.name}.{os.getpid()}.tmp")
            shutil.copy2(str(target), str(prev_tmp))
            os.chmod(prev_tmp, 0o600)
            os.replace(prev_tmp, prev_path)
            os.chmod(prev_path, 0o600)
    os.replace(tmp_path, target)
    os.chmod(target, 0o600)
    _fsync_dir(target.parent)
    return {"path": str(target), "sha256": digest, "bytes": len(encoded), "step_num": int(payload["step_num"])}


def _snapshot_world_payload(world: DualMarmosetWorld) -> Dict[str, object]:
    return {
        "schema": SCHEMA_VERSION,
        "step_num": int(world.step_num),
        "stage": str(world.stage),
        "mode": str(world.mode),
        "control_mode": str(world.control_mode),
        "taught_d6": bool(world.taught_d6),
        "custom_aliases": dict(world.custom_aliases),
        "custom_words_spoken": int(world.custom_words_spoken),
        "pragmatic_only": bool(world.pragmatic_only),
        "pragmatic_rewards": int(world.pragmatic_rewards),
        "neurogenesis_graduated": int(world.neurogenesis_graduated),
        "neurogenesis_pruned": int(world.neurogenesis_pruned),
        "contradictions_caught": int(world.contradictions_caught),
        "llm_bridge": world.llm_bridge.snapshot(),
        "layout": str(world.layout),
        "gates_locked": bool(world.gates_locked),
        "switches_activated": int(world.switches_activated),
        "required_key_color": str(world.required_key_color),
        "lever_rule": str(world.lever_rule),
        "barter_count": int(world.barter_count),
        "doors_opened": int(world.doors_opened),
        "rule_revisions": int(world.rule_revisions),
        "sleep_cycles": int(world.sleep_cycles),
        "checkpoint_count": int(world.checkpoint_count),
        "total_hits": int(world._total_hits),
        "total_attempts": int(world._total_attempts),
        "stage_hits": [int(x) for x in world._stage_hits],
        "ticks_open": int(world._ticks_open),
        "objects": [
            {"name": o.name, "color": o.color, "pos": [int(o.pos[0]), int(o.pos[1])], "kind": o.kind, "locked": bool(o.locked)}
            for o in world.objects
        ],
        "milestones": list(world.milestones[-100:]),
        "dialogue_log": list(world.dialogue_log[-200:]),
        "brain_a": _serialize_brain(world.brain_a),
        "brain_b": _serialize_brain(world.brain_b),
        "agent_a": _serialize_agent(world.agent_a),
        "agent_b": _serialize_agent(world.agent_b),
    }


def save_world_checkpoint(world: DualMarmosetWorld, path: str | Path) -> Dict[str, object]:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = _snapshot_world_payload(world)
    return _write_verified_payload(payload, target)


class AsyncCheckpointWriter:
    """2-stage Chandy-Lamport async checkpoint writer (snapshot < 1.5 ms, fsync off-thread)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self.last_result: Dict[str, object] | None = None
        self.last_error: str = ""

    def submit(self, world: DualMarmosetWorld, path: str | Path) -> bool:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return False
            target = Path(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            payload = _snapshot_world_payload(world)

            def _commit() -> None:
                try:
                    res = _write_verified_payload(payload, target)
                    with self._lock:
                        self.last_result = res
                        self.last_error = ""
                except Exception as exc:
                    with self._lock:
                        self.last_error = str(exc)

            self._thread = threading.Thread(target=_commit, name="holofield-ckpt", daemon=True)
            self._thread.start()
            return True

    def flush(self, timeout: float = 5.0) -> bool:
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=timeout)
        return not (self._thread is not None and self._thread.is_alive())

    def close(self, timeout: float = 5.0) -> None:
        self.flush(timeout=timeout)


def verify_checkpoint(path: str | Path) -> Tuple[bool, str]:
    """Verify schema and canonical SHA-256 digest of a checkpoint JSON file."""
    target = Path(path)
    if not target.exists():
        return False, f"checkpoint not found: {target}"
    try:
        env = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(env, dict) or env.get("schema") != SCHEMA_VERSION:
            return False, "invalid checkpoint schema"
        stored = env.get("sha256")
        payload = env.get("payload")
        if not isinstance(stored, str) or not isinstance(payload, dict):
            return False, "missing sha256 or payload"
        recomputed = _canonical_sha256(payload)
        if stored != recomputed:
            return False, "SHA-256 checksum mismatch (tamper or corruption)"
        return True, "OK"
    except Exception as exc:
        return False, f"corrupt checkpoint JSON: {exc}"


def load_world_checkpoint(
    world: DualMarmosetWorld,
    path: str | Path,
    *,
    allow_rollback: bool = True,
) -> Dict[str, object]:
    """Verify and restore full DualMarmosetWorld state from a 0o600 SHA-256 checkpoint.

    Falls back cleanly to `<stem>.prev<suffix>` if primary is corrupt and rollback is allowed.
    """
    target = Path(path)
    rolled_back = False
    ok, msg = verify_checkpoint(target)
    if not ok:
        prev = _prev_backup_path(target)
        if allow_rollback and prev.exists() and verify_checkpoint(prev)[0]:
            target = prev
            rolled_back = True
        else:
            raise ValueError(f"Checkpoint verification failed: {msg}")
    env = json.loads(target.read_text(encoding="utf-8"))
    payload = env["payload"]

    from holofield.marmoset_world import WorldObject

    world.step_num = int(payload["step_num"])
    world.stage = str(payload["stage"])
    world.mode = payload["mode"]
    world.control_mode = payload["control_mode"]
    world.required_key_color = str(payload["required_key_color"])
    world.lever_rule = payload["lever_rule"]
    world.barter_count = int(payload["barter_count"])
    world.doors_opened = int(payload["doors_opened"])
    world.rule_revisions = int(payload.get("rule_revisions", 0))
    world.sleep_cycles = int(payload.get("sleep_cycles", 0))
    world.checkpoint_count = int(payload.get("checkpoint_count", 0))
    world._total_hits = int(payload["total_hits"])
    world._total_attempts = int(payload["total_attempts"])
    world._stage_hits = [int(x) for x in payload["stage_hits"]]
    world._ticks_open = int(payload["ticks_open"])
    world.objects = [
        WorldObject(
            name=str(o["name"]),
            color=str(o["color"]),
            pos=(int(o["pos"][0]), int(o["pos"][1])),
            kind=str(o["kind"]),
            locked=bool(o["locked"]),
        )
        for o in payload["objects"]
    ]
    world.milestones = list(payload.get("milestones", []))
    world.dialogue_log = list(payload.get("dialogue_log", []))
    world._pending_feedback.clear()

    _restore_brain(world.brain_a, payload["brain_a"])
    _restore_brain(world.brain_b, payload["brain_b"])
    _restore_agent(world.agent_a, payload["agent_a"])
    _restore_agent(world.agent_b, payload["agent_b"])

    if bool(payload.get("taught_d6", False)) and not world.taught_d6:
        world.codec.register_alias("hungry", ("need", "food"))
        world.codec.register_alias("thirsty", ("need", "drink"))
        world.lex_a.teach_d6_alias("hungry", "need", "food")
        world.lex_a.teach_d6_alias("thirsty", "need", "drink")
        world.lex_b.teach_d6_alias("hungry", "need", "food")
        world.lex_b.teach_d6_alias("thirsty", "need", "drink")
        world.taught_d6 = True

    world.custom_aliases = {str(k): str(v) for k, v in payload.get("custom_aliases", {}).items()}
    world.custom_words_spoken = int(payload.get("custom_words_spoken", 0))
    world.pragmatic_only = bool(payload.get("pragmatic_only", world.pragmatic_only))
    world.pragmatic_rewards = int(payload.get("pragmatic_rewards", 0))
    world.neurogenesis_graduated = int(payload.get("neurogenesis_graduated", 0))
    world.neurogenesis_pruned = int(payload.get("neurogenesis_pruned", 0))
    world.contradictions_caught = int(payload.get("contradictions_caught", 0))
    llm_snap = payload.get("llm_bridge")
    if isinstance(llm_snap, dict):
        world.llm_bridge.total_queries = int(llm_snap.get("queries", 0))
        world.llm_bridge.accepted_proposals = int(llm_snap.get("accepted", 0))
        world.llm_bridge.rejected_hallucinations = int(llm_snap.get("rejected_lies", 0))
        world.llm_bridge.rejected_sheaf_outliers = int(llm_snap.get("rejected_sheaf", 0))
        world.llm_bridge.rejected_unreachable = int(llm_snap.get("rejected_unreachable", 0))
        world.llm_bridge.rejected_oov = int(llm_snap.get("rejected_oov", 0))
        world.llm_bridge.certified_commits = int(llm_snap.get("certified", 0))
        world.llm_bridge.holon_recall_hits = int(llm_snap.get("holon_recalls", 0))
        world.llm_bridge.mdl_gate.wakes_suppressed = int(llm_snap.get("mdl_sleep", 0))
        world.llm_bridge.mdl_gate.wakes_allowed = int(llm_snap.get("mdl_wakes", 0))
        if "trust_alpha" in llm_snap:
            world.llm_bridge.reliability.alpha = float(llm_snap["trust_alpha"])
        if "trust_beta" in llm_snap:
            world.llm_bridge.reliability.beta = float(llm_snap["trust_beta"])
        if "last_call_step" in llm_snap:
            world.llm_bridge.last_call_step = int(llm_snap["last_call_step"])
        world.llm_bridge.last_verdict = str(llm_snap.get("last_verdict", "IDLE"))
    saved_layout = str(payload.get("layout", "2room"))
    if saved_layout == "4room":
        world.layout = "4room"
        world.width = 16
        world.height = 12
        world.wall_y = 6.0
        world.wall_x = 8.0
        world.h_gaps = ((3.8, 5.2), (11.8, 13.2))
        world.v_gaps = ((2.8, 4.2), (8.8, 10.2))
        world.door_pos = (4, 6)
    else:
        world.layout = "2room"
        world.width = 8
        world.height = 6
        world.wall_y = 2.0
        world.wall_x = None
        world.h_gaps = ((3.8, 5.2),)
        world.v_gaps = ()
        world.door_pos = (4, 2)
    world.gates_locked = bool(payload.get("gates_locked", saved_layout == "4room"))
    world.switches_activated = int(payload.get("switches_activated", 0))
    for word, defn in world.custom_aliases.items():
        parts = tuple(p for p in defn.split() if p in world.lex_a.word_keys)
        if parts:
            world.codec.register_alias(word, parts)
            world.lex_a.teach_alias(word, parts)
            world.lex_b.teach_alias(word, parts)
            if world.brain_a.holons["LexicalSemanticHolon"].protected_rank() == 0 or word not in world.agent_a._recorded_lexical_words:
                world.agent_a.record_lexical_concept(word, parts, source_tag="HUMAN_TEACHER")
            if world.brain_b.holons["LexicalSemanticHolon"].protected_rank() == 0 or word not in world.agent_b._recorded_lexical_words:
                world.agent_b.record_lexical_concept(word, parts, source_tag="HUMAN_TEACHER")
            if word in ("hungry", "thirsty"):
                for ag in (world.agent_a, world.agent_b):
                    idx = ag.word_to_idx.get(word)
                    if idx is not None and float(ag.w_vocal[:, idx].norm().item()) < 0.35:
                        ag.teach_spoken_word(word, parts)
        world.judge.allowed_vocab.add(word)

    # Ensure 4-room cooperative switch is reachable when gates and doors are locked on resume
    if world.layout == "4room" and world.gates_locked and all(o.locked for o in world.objects if o.kind == "door"):
        sw = next((o for o in world.objects if o.kind == "switch"), None)
        if sw is not None and sw.locked:
            occ = {
                world._quadrant_of(world.brain_a.position[0], world.brain_a.position[1]),
                world._quadrant_of(world.brain_b.position[0], world.brain_b.position[1]),
            }
            if world._quadrant_of(sw.pos[0] + 0.5, sw.pos[1] + 0.5) not in occ:
                q_a = world._quadrant_of(world.brain_a.position[0], world.brain_a.position[1])
                base_x = 1 if "W" in q_a else 9
                base_y = 1 if "N" in q_a else 7
                used_pos = {o.pos for o in world.objects if o is not sw}
                for cy in range(base_y, base_y + 4):
                    for cx in range(base_x, base_x + 6):
                        if (cx, cy) not in used_pos:
                            sw.pos = (cx, cy)
                            break
                    else:
                        continue
                    break

    # Ensure 4-room locked doors can always be opened by a key on an occupied North/South half
    if world.layout == "4room" and all(o.locked for o in world.objects if o.kind == "door"):
        occ_halves = {
            "N" if world.brain_a.position[1] < world.wall_y else "S",
            "N" if world.brain_b.position[1] < world.wall_y else "S",
        }
        keys = [o for o in world.objects if o.kind == "key"]
        eff_key = world.effective_required_key_color
        eff_reachable = any(
            k.color == eff_key and (("N" if (k.pos[1] + 0.5) < world.wall_y else "S") in occ_halves)
            for k in keys
        )
        if not eff_reachable:
            reachable_key = next(
                (k for k in keys if ("N" if (k.pos[1] + 0.5) < world.wall_y else "S") in occ_halves),
                None,
            )
            if reachable_key is not None:
                target_eff = reachable_key.color
                world.required_key_color = (
                    target_eff
                    if world.lever_rule == "MATCH_COLOR"
                    else ("red" if target_eff == "blue" else "blue")
                )
                for o in world.objects:
                    if o.kind == "door" and o.locked:
                        o.color = world.required_key_color

    return {
        "step_num": world.step_num,
        "stage": world.stage,
        "sha256": env["sha256"],
        "rolled_back": rolled_back,
        "path": str(target),
    }


__all__ = [
    "SCHEMA_VERSION",
    "save_world_checkpoint",
    "verify_checkpoint",
    "load_world_checkpoint",
    "AsyncCheckpointWriter",
]
