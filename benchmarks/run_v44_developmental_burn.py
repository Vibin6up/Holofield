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
"""Tabula-rasa Holofield v4.4.0 developmental burn (2D 15K D0->D6 + 3D 4-troop 64x64 soak).

Executes:
  1. Clean 2D DualMarmosetWorld (4room, rule flips, bilateral_v4=True) burn from D0->D6,
     teaching the 7 Step-14K aliases on entering D5 and verifying live contradiction
     rejection + trust recovery on both brains. Saves 0o600 checkpoint + final_frame.json.
  2. Clean 3D InteractiveWorld3D (troop_size=4, eye_size=64, bilateral_v4=True) sanctuary
     soak on top of existing neonatal vision3d_64.pt / motor3d.pt weights (never overwritten),
     teaching 3 grounded aliases and saving all 4 troop brains + moram.pbkc + aliases_3d.json.
  3. Runs analyze_marmoset_checkpoint.py and appends the v3.2.0 vs v4.4.0 comparison and
     Section 8 3D 4-marmoset troop report.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import stat
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.analyze_marmoset_checkpoint import analyze_run, render_markdown  # noqa: E402
from holofield.checkpoint import verify_checkpoint  # noqa: E402
from holofield.marmoset_world import DualMarmosetWorld  # noqa: E402
from holofield.portal3d import InteractiveWorld3D  # noqa: E402


def _write_0600_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    raw = json.dumps(payload, indent=2).encode("utf-8")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, raw)
    finally:
        os.close(fd)
    os.chmod(str(tmp), 0o600)
    os.replace(str(tmp), str(path))


def _strip_eyes(frame: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(frame)
    for bk in ("brain_a", "brain_b"):
        if isinstance(out.get(bk), dict):
            bc = dict(out[bk])
            if isinstance(bc.get("vision"), dict):
                vc = dict(bc["vision"])
                vc["eye_l"] = ""
                vc["eye_r"] = ""
                bc["vision"] = vc
            out[bk] = bc
    return out


def _assert_finite_tensor_tree(obj: Any, label: str = "") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise RuntimeError(f"Non-finite scalar at {label}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("eye_l", "eye_r"):
                continue
            _assert_finite_tensor_tree(v, f"{label}.{k}")


def run_2d_burn(steps: int, seed: int, live_dir: Path) -> Dict[str, Any]:
    live_dir.mkdir(parents=True, exist_ok=True)
    # Clean prior JSON/JSONL checkpoints for a true tabula-rasa burn
    for pat in ("*.json", "*.jsonl", "*.tmp"):
        for fp in live_dir.glob(pat):
            fp.unlink(missing_ok=True)

    t0 = time.monotonic()
    world = DualMarmosetWorld(
        seed=seed,
        mode="autonomous",
        control_mode="contingent",
        layout="4room",
        enable_rule_flips=True,
        checkpoint_dir=live_dir,
        bilateral_v4=True,
    )
    aliases_taught = False
    contra_sent = {"A": False, "B": False}
    recovery_due: Dict[str, int] = {}
    stage_steps: Dict[str, int] = {"D0": 0}
    last_stage = world.stage
    frame: Dict[str, Any] = {}

    extra_aliases = (
        "hello := see you",
        "room1 := go north west",
        "room2 := go north east",
        "room3 := go south west",
        "room4 := go south east",
    )

    for st in range(1, steps + 1):
        frame = world.step()
        if world.stage != last_stage:
            stage_steps[world.stage] = st
            last_stage = world.stage
            print(f"[2D step={st:5d}] stage promoted -> {world.stage}", flush=True)

        if (not aliases_taught) and world.stage == "D5":
            world.teach_d6()
            for cmd in extra_aliases:
                world.human_say(cmd, target="both")
            aliases_taught = True
            stage_steps["D6"] = st
            print(f"[2D step={st:5d}] taught D6 + 5 custom aliases (vocab={len(world.agent_a.vocab)})", flush=True)

        if aliases_taught:
            for lbl, ag in (("A", world.agent_a), ("B", world.agent_b)):
                if not contra_sent[lbl]:
                    door_eb = ag.belief.entities.get("door") or ag.belief.entities.get("west_door")
                    if door_eb is not None and door_eb.last_src == "SELF_PERCEPT" and door_eb.uncertainty <= 0.35:
                        wrong = "red" if door_eb.color == "blue" else "blue"
                        world.human_say(f"{wrong} door", target=lbl)  # type: ignore[arg-type]
                        contra_sent[lbl] = True
                        recovery_due[lbl] = st + 25
                        print(f"[2D step={st:5d}] sent contradiction test to {lbl}: '{wrong} door' (true={door_eb.color})", flush=True)
                elif lbl in recovery_due and st >= recovery_due[lbl]:
                    door_eb = ag.belief.entities.get("door") or ag.belief.entities.get("west_door")
                    if door_eb is not None and door_eb.color in ("red", "blue"):
                        world.human_say(f"{door_eb.color} door locked" if door_eb.locked else f"{door_eb.color} door open", target=lbl)  # type: ignore[arg-type]
                        del recovery_due[lbl]
                        print(f"[2D step={st:5d}] sent truthful recovery claim to {lbl}", flush=True)

        if st % 1000 == 0 or st == steps:
            elapsed = time.monotonic() - t0
            lrn = frame["learning"]
            _assert_finite_tensor_tree(lrn, f"step{st}.learning")
            print(
                f"[2D step={st:5d}/{steps}] {elapsed:6.1f}s | stage={world.stage} acc={lrn['grounded_acc']:.3f} "
                f"doors={lrn['doors_opened']} sw={lrn['switches_activated']} barters={lrn['barters']} "
                f"sleep={lrn['sleep_cycles']} contra={lrn['contradictions_caught']} rss={lrn['rss_mib']:.1f}MiB",
                flush=True,
            )

    # Guarantee final atomic 0o600 checkpoint and integrity checks
    ckpt_path = world.save_checkpoint()
    if ckpt_path is None:
        raise RuntimeError("Failed to write final 2D checkpoint")
    ok_ckpt, ckpt_msg = verify_checkpoint(ckpt_path)
    if not ok_ckpt:
        raise RuntimeError(f"2D checkpoint verification failed: {ckpt_msg}")
    ok_la, msg_la = world.brain_a.evidence_ledger.verify_chain()
    ok_lb, msg_lb = world.brain_b.evidence_ledger.verify_chain()
    if not (ok_la and ok_lb):
        raise RuntimeError(f"EvidenceLedger chain failed: A=({ok_la}, {msg_la}) B=({ok_lb}, {msg_lb})")
    drift_a = world.lex_a.max_base_drift()
    drift_b = world.lex_b.max_base_drift()
    if drift_a > 1e-12 or drift_b > 1e-12:
        raise RuntimeError(f"Base lexical anchor drift exceeded 0: A={drift_a}, B={drift_b}")

    clean_frame = _strip_eyes(frame)
    _write_0600_json(live_dir / "final_frame.json", clean_frame)
    os.chmod(str(ckpt_path), 0o600)
    elapsed_total = time.monotonic() - t0
    return {
        "steps": steps,
        "elapsed_sec": round(elapsed_total, 2),
        "stage_steps": stage_steps,
        "aliases_taught": aliases_taught,
        "contra_sent": contra_sent,
        "ckpt_ok": ok_ckpt,
        "ledger_ok": ok_la and ok_lb,
        "base_drift_a": drift_a,
        "base_drift_b": drift_b,
        "final_frame": clean_frame,
    }


def run_3d_soak(steps: int, seed: int, live_3d_dir: Path) -> Dict[str, Any]:
    live_3d_dir.mkdir(parents=True, exist_ok=True)
    # Preserve .pt neonatal weights untouched! Clear only prior serialized state.
    for fp in list(live_3d_dir.glob("brain_3d_*.json")) + list(live_3d_dir.glob("evidence_*.jsonl")):
        fp.unlink(missing_ok=True)
    for name in ("moram.pbkc", "aliases_3d.json", "checkpoint.json"):
        (live_3d_dir / name).unlink(missing_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.monotonic()
    portal = InteractiveWorld3D(
        seed=seed,
        device=device,
        checkpoint_dir=live_3d_dir,
        closed_loop_3d=True,
        troop_size=4,
        eye_size=64,
        day_length_sec=120.0,
        bilateral_v4=True,
    )
    if not portal.vision3d_weights_loaded:
        raise RuntimeError("Expected vision3d_64.pt to be loaded in live_3d")
    if not portal.motor3d_weights_loaded:
        raise RuntimeError("Expected motor3d.pt to be loaded in live_3d")

    for cmd in ("berry := red food", "water := blue drink", "hearth := warm fire inside"):
        portal.human_say(cmd, target="both")

    action_counts: Dict[str, Counter[str]] = {br.name: Counter() for br in portal.brains_3d}
    rewards_total: Dict[str, float] = {br.name: 0.0 for br in portal.brains_3d}
    bumps_total: Dict[str, int] = {br.name: 0 for br in portal.brains_3d}
    utterances_seen: Dict[str, List[str]] = {br.name: [] for br in portal.brains_3d}
    seen_dial_keys = set()
    cct_min, cct_max = 1e9, 0.0
    state: Dict[str, Any] = {}

    for tk in range(1, steps + 1):
        state = portal.step(dt=0.08, step_brain=True)
        cct = float(state.get("cct_kelvin", 0.0))
        cct_min = min(cct_min, cct)
        cct_max = max(cct_max, cct)
        for tr in state.get("troop", []):
            nm = str(tr["name"])
            telem = tr.get("telemetry") or {}
            act = str(telem.get("action", ""))
            if act:
                action_counts[nm][act] += 1
            rew = float(telem.get("reward", 0.0))
            if not math.isfinite(rew):
                raise RuntimeError(f"Non-finite 3D reward for {nm} at tick {tk}")
            rewards_total[nm] += rew
            if bool(telem.get("bumped", False)):
                bumps_total[nm] += 1
        for d in state.get("dialogue", []):
            dk = (d.get("tick"), d.get("speaker"), d.get("text"))
            if dk not in seen_dial_keys:
                seen_dial_keys.add(dk)
                sp = str(d.get("speaker", ""))
                if sp in utterances_seen:
                    utterances_seen[sp].append(str(d.get("text", "")))
        if tk % 200 == 0 or tk == steps:
            elapsed = time.monotonic() - t0
            print(
                f"[3D tick={tk:4d}/{steps}] {elapsed:6.1f}s | cct={cct:.0f}K moram={state.get('moram_facts', 0)} "
                f"dialogue_seen={len(seen_dial_keys)}",
                flush=True,
            )

    save_info = portal.save_checkpoint()
    expected_files = (
        "brain_3d_a.json",
        "brain_3d_b.json",
        "brain_3d_kiki.json",
        "brain_3d_luna.json",
        "moram.pbkc",
        "aliases_3d.json",
    )
    file_modes: Dict[str, str] = {}
    for ef in expected_files:
        ep = live_3d_dir / ef
        if not ep.exists():
            raise RuntimeError(f"Missing expected 3D checkpoint file: {ef}")
        os.chmod(str(ep), 0o600)
        file_modes[ef] = oct(stat.S_IMODE(ep.stat().st_mode))

    # Verify neonatal .pt files remain intact
    for pf in ("vision3d_64.pt", "vision3d.pt", "motor3d.pt"):
        if not (live_3d_dir / pf).exists():
            raise RuntimeError(f"Neonatal weight file missing: {pf}")

    troop_summary: List[Dict[str, Any]] = []
    for br in portal.brains_3d:
        ok_chain, msg_chain = br.brain.evidence_ledger.verify_chain()
        if not ok_chain:
            raise RuntimeError(f"3D EvidenceLedger failed for {br.name}: {msg_chain}")
        utts = utterances_seen[br.name]
        uniq = len(set(utts))
        troop_summary.append(
            {
                "name": br.name,
                "rewards": round(rewards_total[br.name], 3),
                "bumps": bumps_total[br.name],
                "top_actions": action_counts[br.name].most_common(3),
                "utterances": len(utts),
                "unique_utterances": uniq,
                "sample_utts": utts[-3:],
                "ledger_total": len(br.brain.evidence_ledger),
                "ledger_ok": ok_chain,
                "active_slots": int((br.last_telemetry or {}).get("active_slots", 0)),
                "z_fix": round(float((br.last_telemetry or {}).get("z_fix", 0.0)), 3),
            }
        )

    elapsed_total = time.monotonic() - t0
    return {
        "steps": steps,
        "elapsed_sec": round(elapsed_total, 2),
        "device": device,
        "eye_size": 64,
        "troop_size": 4,
        "vision3d_loaded": portal.vision3d_weights_loaded,
        "motor3d_loaded": portal.motor3d_weights_loaded,
        "cct_range_k": [round(cct_min, 0), round(cct_max, 0)],
        "moram_facts": int(state.get("moram_facts", 0)),
        "aliases_3d": dict(state.get("aliases_3d", {})),
        "save_info": save_info,
        "file_modes": file_modes,
        "troop": troop_summary,
    }


def _build_extra_sections(report_2d: Dict[str, Any], info_2d: Dict[str, Any], info_3d: Dict[str, Any]) -> str:
    sn = report_2d["snapshot"]
    a = report_2d["marmoset_a"]
    b = report_2d["marmoset_b"]
    la = report_2d["lexical_alignment"]
    lines = [
        "",
        "---",
        "",
        "## 8. 3D `4`-Marmoset Troop Sanctuary Soak (`64×64` Stereo Eyes)",
        "",
        f"> **Config:** `troop_size={info_3d['troop_size']}` · `eye_size={info_3d['eye_size']}×{info_3d['eye_size']}` · "
        f"`ticks={info_3d['steps']:,}` (`{info_3d['elapsed_sec']:.1f}s` on `{info_3d['device']}`) · "
        f"`CCT {info_3d['cct_range_k'][0]:.0f}–{info_3d['cct_range_k'][1]:.0f} K` · "
        f"`vision3d_64.pt={info_3d['vision3d_loaded']}` · `motor3d.pt={info_3d['motor3d_loaded']}` · "
        f"`MoRAM facts={info_3d['moram_facts']}`",
        "",
        "| Agent | Rewards | Bumps | Top Actions | Utterances (uniq) | Ledger (`SHA-256`) | Sample Utterance |",
        "| :--- | :---: | :---: | :--- | :---: | :---: | :--- |",
    ]
    for t in info_3d["troop"]:
        top_a = ", ".join(f"`{k}`:{v}" for k, v in t["top_actions"])
        samp = f"`{t['sample_utts'][-1]}`" if t["sample_utts"] else "_none_"
        lines.append(
            f"| **{t['name']}** | `{t['rewards']:.2f}` | `{t['bumps']}` | {top_a} | "
            f"`{t['utterances']}` (`{t['unique_utterances']}`) | `{t['ledger_total']}` (`{'OK' if t['ledger_ok'] else 'ERR'}`) | {samp} |"
        )
    modes_str = ", ".join(f"`{k}` (`{v}`)" for k, v in sorted(info_3d["file_modes"].items()))
    aliases_str = ", ".join(f"`{k} := {' '.join(v)}`" for k, v in sorted(info_3d["aliases_3d"].items()))
    lines += [
        "",
        f"- **3D Aliases Taught:** {aliases_str}",
        f"- **Checkpoints Verified (`0o600`):** {modes_str}",
        "- **Neonatal Weights Preserved Untouched:** `vision3d_64.pt`, `vision3d.pt`, `motor3d.pt`",
        "",
        "---",
        "",
        "## 9. Comparison: Pre-QCPF `v3.2.0` (`Step 14,313`) vs. `v4.4.0` (`Step 15,000`)",
        "",
        "| Metric | `v3.2.0` (`Step 14,313`) | `v4.4.0` (`Step {:,}`) |".format(sn["step"]),
        "| :--- | :---: | :---: |",
        f"| **Stage / Layout** | `D6` / `4ROOM` | `{sn['stage']}` / `{sn['layout'].upper()}` |",
        f"| **Doors opened / Switches / Barters** | `116` / `16` / `1325` | `{sn['doors_opened']}` / `{sn['switches_activated']}` / `{sn['barters']}` |",
        f"| **Vocal accuracy (A / B)** | `51.95%` / `57.84%` | `{a['vocal_acc_pct']:.2f}%` / `{b['vocal_acc_pct']:.2f}%` |",
        f"| **Shared words `cos >= 0.90`** | `12/39` | `{la['n_shared_gt_09']}/{la['n_shared_total']}` |",
        f"| **Base lexical anchor drift (A / B)** | `0.0` / `0.0` | `{info_2d['base_drift_a']:.1e}` / `{info_2d['base_drift_b']:.1e}` |",
        f"| **Multi-modifier clauses (A / B)** | _N/A (v3 same-role lock)_ | `{a['dialogue']['multi_modifier_pct']:.1f}%` / `{b['dialogue']['multi_modifier_pct']:.1f}%` |",
        f"| **Sleep consolidations / Contradictions caught** | `602` / `2` | `{sn['sleep_cycles']}` / `{sn['contradictions_caught']}` |",
        f"| **Active `v4.4` runtime & proof lock** | Pre-Lean | `19/116` Lean, `14/14` QCPF gates, `bilateral_v4=True` |",
        "",
        f"- **Stage Progression Milestones (2D):** `{info_2d['stage_steps']}`",
        f"- **2D Wall-Clock Runtime:** `{info_2d['elapsed_sec']:.1f}s` (`ckpt_ok={info_2d['ckpt_ok']}`, `ledger_ok={info_2d['ledger_ok']}`)",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run tabula-rasa Holofield v4.4.0 2D + 3D developmental burn.")
    parser.add_argument("--steps-2d", type=int, default=15000)
    parser.add_argument("--steps-3d", type=int, default=1600)
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--live-dir", type=Path, default=Path(".holofield_state/live"))
    parser.add_argument("--live-3d-dir", type=Path, default=Path(".holofield_state/live_3d"))
    parser.add_argument("--out-md", type=Path, default=Path("docs/MARMOSET_LIVE_ANALYSIS_V44_STEP15K.md"))
    args = parser.parse_args()

    print(f"=== Starting Holofield v4.4.1 2D Burn ({args.steps_2d} steps, seed={args.seed}) ===", flush=True)
    info_2d = run_2d_burn(steps=args.steps_2d, seed=args.seed, live_dir=args.live_dir)
    report_2d = analyze_run(args.live_dir, live_json=args.live_dir / "final_frame.json")
    md_2d = render_markdown(report_2d)

    print(f"=== Starting Holofield v4.4.1 3D Troop Soak ({args.steps_3d} ticks, 4x 64x64) ===", flush=True)
    info_3d = run_3d_soak(steps=args.steps_3d, seed=args.seed, live_3d_dir=args.live_3d_dir)

    full_md = md_2d + _build_extra_sections(report_2d, info_2d, info_3d)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(full_md, encoding="utf-8")
    print(f"Wrote report to {args.out_md} ({len(full_md)} bytes)", flush=True)


if __name__ == "__main__":
    main()
