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
"""Resumable multi-day Holofield v4.5.0 3D ecological troop training burn.

Features:
  - Runs 4-marmoset troop (Momo, Pip, Kiki, Luna; 64x64 stereo eyes; ecological_v45=True)
    across complete circadian days until wall-clock elapsed >= --minutes * 60.0.
  - Preserves neonatal .pt weights (.holofield_state/live_3d/{vision3d_64.pt,vision3d.pt,motor3d.pt})
    untouched on both fresh start and --resume.
  - Saves atomic 0o600 checkpoints every 2 days and at exit so you can seamlessly resume for
    another 15-30 minutes after reviewing the Day-by-Day report.
  - Writes docs/MARMOSET_3D_ECOLOGICAL_BURN_V45.md comparing Early vs. Middle vs. Late days honestly.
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


def _mean(vals: List[float]) -> float:
    return (sum(vals) / len(vals)) if vals else 0.0


def _render_report(
    history: List[Dict[str, Any]],
    meta: Dict[str, Any],
    troop_final: List[Dict[str, Any]],
    elapsed_s: float,
) -> str:
    n = len(history)
    third = max(1, n // 3)
    early = history[:third]
    mid = history[third : 2 * third] if n >= 3 else history
    late = history[-third:]

    def _agg(bucket: List[Dict[str, Any]], key: str) -> float:
        return _mean([float(d.get(key, 0.0)) for d in bucket])

    def _agg_frac(bucket: List[Dict[str, Any]]) -> float:
        sp = sum(int(d.get("fruits_spawned", 0)) for d in bucket)
        ea = sum(int(d.get("fruits_eaten", 0)) for d in bucket)
        return (100.0 * ea / sp) if sp > 0 else 0.0

    def _agg_lat(bucket: List[Dict[str, Any]]) -> str:
        lats = [float(d["first_meal_tick"]) for d in bucket if d.get("first_meal_tick") is not None]
        return f"{_mean(lats):.1f}" if lats else "—"

    lines: List[str] = [
        "# Holofield v4.5.0 — 3D Ecological 4-Marmoset Troop Training Burn",
        "",
        f"> **Runtime:** `{elapsed_s:.1f}s` (`{elapsed_s/60.0:.2f} min`) · **Total Days:** `{n}` · "
        f"**Ticks/Day:** `{meta['ticks_per_day']}` (`dt={meta['dt']}s`, total `{n * meta['ticks_per_day']}` ticks) · "
        f"**Device:** `{meta['device']}` · **Eye Size:** `64×64` · **Cortical Scale:** `2.0x` (`N_max <= 64`)",
        "",
        "Grounded engineering measurements only (zero claims of consciousness, sentience, or biological qubits).",
        "",
        "## 1. Early vs. Middle vs. Late Third Longitudinal Summary",
        "",
        "| Metric | Early Third | Middle Third | Late Third |",
        "| :--- | :---: | :---: | :---: |",
        f"| **Days covered** | `D{early[0]['day']}–D{early[-1]['day']}` | `D{mid[0]['day']}–D{mid[-1]['day']}` | `D{late[0]['day']}–D{late[-1]['day']}` |",
        f"| **Fruits found (%)** | `{_agg_frac(early):.1f}%` | `{_agg_frac(mid):.1f}%` | `{_agg_frac(late):.1f}%` |",
        f"| **Dawn → first meal (ticks)** | `{_agg_lat(early)}` | `{_agg_lat(mid)}` | `{_agg_lat(late)}` |",
        f"| **Drinks / day** | `{_agg(early, 'drinks'):.2f}` | `{_agg(mid, 'drinks'):.2f}` | `{_agg(late, 'drinks'):.2f}` |",
        f"| **Switches triggered / day** | `{_agg(early, 'switches'):.2f}` | `{_agg(mid, 'switches'):.2f}` | `{_agg(late, 'switches'):.2f}` |",
        f"| **Tree climbs / day** | `{_agg(early, 'tree_climbs'):.2f}` | `{_agg(mid, 'tree_climbs'):.2f}` | `{_agg(late, 'tree_climbs'):.2f}` |",
        f"| **Bumps / day** | `{_agg(early, 'bumps'):.1f}` | `{_agg(mid, 'bumps'):.1f}` | `{_agg(late, 'bumps'):.1f}` |",
        f"| **Falls / day** | `{_agg(early, 'falls'):.2f}` | `{_agg(mid, 'falls'):.2f}` | `{_agg(late, 'falls'):.2f}` |",
        f"| **Sleep bouts / day** | `{_agg(early, 'sleep_bouts'):.2f}` | `{_agg(mid, 'sleep_bouts'):.2f}` | `{_agg(late, 'sleep_bouts'):.2f}` |",
        f"| **Huddle ticks / day** | `{_agg(early, 'huddle_ticks'):.1f}` | `{_agg(mid, 'huddle_ticks'):.1f}` | `{_agg(late, 'huddle_ticks'):.1f}` |",
        f"| **Shelter ticks / day** | `{_agg(early, 'shelter_ticks'):.1f}` | `{_agg(mid, 'shelter_ticks'):.1f}` | `{_agg(late, 'shelter_ticks'):.1f}` |",
        f"| **Acoustic calls / coop arrivals** | `{_agg(early, 'calls'):.1f} / {_agg(early, 'coop_hits'):.2f}` | `{_agg(mid, 'calls'):.1f} / {_agg(mid, 'coop_hits'):.2f}` | `{_agg(late, 'calls'):.1f} / {_agg(late, 'coop_hits'):.2f}` |",
        f"| **Mean `w_cb_motor` norm** | `{_agg(early, 'mean_cb_norm'):.4f}` | `{_agg(mid, 'mean_cb_norm'):.4f}` | `{_agg(late, 'mean_cb_norm'):.4f}` |",
        f"| **Mean active neurons / brain** | `{_agg(early, 'mean_active_neurons'):.1f}` | `{_agg(mid, 'mean_active_neurons'):.1f}` | `{_agg(late, 'mean_active_neurons'):.1f}` |",
        f"| **Mitotic splits / day** | `{_agg(early, 'mitotic_delta'):.1f}` | `{_agg(mid, 'mitotic_delta'):.1f}` | `{_agg(late, 'mitotic_delta'):.1f}` |",
        f"| **Frustration resets / day** | `{_agg(early, 'frust_delta'):.1f}` | `{_agg(mid, 'frust_delta'):.1f}` | `{_agg(late, 'frust_delta'):.1f}` |",
        f"| **CREATIVE hemisphere ticks / day** | `{_agg(early, 'creative_delta'):.1f}` | `{_agg(mid, 'creative_delta'):.1f}` | `{_agg(late, 'creative_delta'):.1f}` |",
        "",
        "## 2. Final Troop Snapshot (Independent Brains, `MoRAM`, Mitotic Growth & `SHA-256` Ledgers)",
        "",
        "| Agent | Active Neurons | Mitotic / Born / Grad / Pruned | Frust Resets | CREATIVE | `MoRAM` | Place Tags | Ledger (`SHA-256`) | Top Actions (last day) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for tf in troop_final:
        lines.append(
            f"| **{tf['name']}** | `{tf['active_neurons']}` | "
            f"`{tf['mitotic']} / {tf['born']} / {tf['grad']} / {tf['pruned']}` | "
            f"`{tf['frust_resets']}` | `{tf['creative_ticks']}` | `{tf['moram_facts']}` | "
            f"`{','.join(tf['places']) or '—'}` | "
            f"`{tf['ledger_len']}` (`{'OK' if tf['ledger_ok'] else 'FAIL'}`) | `{tf['top_actions']}` |"
        )
    lines += [
        "",
        "## 3. Day-by-Day Ecological Scorecard",
        "",
        "| Day | Weather (min °C) | Fruit | Tiers | 1st | Dr | Sw | Cl | Bmp | Slp | Hud | Neurons | Mit/Prun | Frust | CREAT |",
        "| :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for d in history:
        te = ",".join(f"{k}:{v}" for k, v in d.get("tiers_eaten", {}).items() if v > 0) or "—"
        fm = str(d["first_meal_tick"]) if d.get("first_meal_tick") is not None else "—"
        lines.append(
            f"| `D{d['day']}` | `{d['weather']} ({d['min_temp_c']:.1f}°C)` | "
            f"`{d['fruits_eaten']}/{d['fruits_spawned']}` | `{te}` | `{fm}` | "
            f"`{d['drinks']}` | `{d['switches']}` | `{d['tree_climbs']}` | "
            f"`{d['bumps']}` | `{d['sleep_bouts']}` | `{d['huddle_ticks']}` | "
            f"`{d.get('mean_active_neurons', 0):.0f}` | `{d.get('mitotic_delta', 0)}/{d['pruned_delta']}` | "
            f"`{d.get('frust_delta', 0)}` | `{d.get('creative_delta', 0)}` |"
        )
    lines += [
        "",
        "## 4. Resumable Checkpoints & Neonatal Weights Integrity",
        "",
        f"- **Preserved `.pt` weights untouched:** `{', '.join(meta['pt_weights'])}`",
        f"- **Checkpoint dir (`0o600`):** `{meta['live_3d_dir']}`",
        "- **Continue training:** `PYTHONPATH=. python3 benchmarks/run_v45_3d_ecological_burn.py --resume --minutes 20.0`",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run resumable Holofield v4.5.0 3D ecological training burn.")
    parser.add_argument("--minutes", type=float, default=15.0)
    parser.add_argument("--ticks-per-day", type=int, default=360)
    parser.add_argument("--dt", type=float, default=0.08)
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--live-3d-dir", type=str, default=".holofield_state/live_3d")
    parser.add_argument("--out-md", type=str, default="docs/MARMOSET_3D_ECOLOGICAL_BURN_V45.md")
    args = parser.parse_args()

    live_dir = Path(args.live_3d_dir)
    live_dir.mkdir(parents=True, exist_ok=True)
    hist_path = live_dir / "ecological_burn_history.json"
    out_md = Path(args.out_md)

    for pf in ("vision3d_64.pt", "vision3d.pt", "motor3d.pt"):
        if not (live_dir / pf).exists():
            raise RuntimeError(f"Expected neonatal weight file in {live_dir}: {pf}")

    history: List[Dict[str, Any]] = []
    elapsed_prior = 0.0
    if not args.resume:
        # Clean prior serialized state ONLY — never touch .pt files!
        for fp in list(live_dir.glob("brain_3d_*.json")) + list(live_dir.glob("evidence_*.jsonl")) + list(live_dir.glob("moram*.pbkc")):
            fp.unlink(missing_ok=True)
        for name in ("aliases_3d.json", "checkpoint.json", "ecological_world_state.json", "ecological_burn_history.json"):
            (live_dir / name).unlink(missing_ok=True)
    elif hist_path.exists():
        h_data = json.loads(hist_path.read_text(encoding="utf-8"))
        history = list(h_data.get("days", []))
        elapsed_prior = float(h_data.get("total_elapsed_s", 0.0))

    day_length_sec = float(args.ticks_per_day + 2) * float(args.dt)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    portal = InteractiveWorld3D(
        seed=int(args.seed),
        device=device,
        checkpoint_dir=live_dir,
        closed_loop_3d=True,
        troop_size=4,
        eye_size=64,
        day_length_sec=day_length_sec,
        bilateral_v4=True,
        ecological_v45=True,
    )
    if args.resume:
        loaded_eco = portal.load_ecological_world_state()
        print(f"[v4.5] Resumed from {live_dir} (eco_state={loaded_eco}, prior_days={len(history)})", flush=True)
    else:
        # Align Day 1 cleanly to dawn (phase=0.25) so every ticks_per_day block is one full circadian day
        portal.weather_sim.sim_time_s = 0.25 * day_length_sec
        portal.weather_sim._recompute()
        portal._last_day_index = int(portal.weather_sim.day_index)
        portal._spawn_daily_fruits(portal._last_day_index)
        for cmd in ("berry := red food", "water := blue drink", "hearth := warm fire inside", "lever := amber switch"):
            portal.human_say(cmd, target="both")
        print(f"[v4.5] Fresh 4-troop 64x64 ecological burn started on {device} (target={args.minutes:.1f} min)", flush=True)

    target_s = max(5.0, float(args.minutes) * 60.0)
    t0 = time.monotonic()
    last_day_actions: Dict[str, Counter[str]] = {br.name: Counter() for br in portal.brains_3d}

    while True:
        day_num = len(history) + 1
        # Snapshots of cumulative counters at start of day
        sw_0 = portal.switches_triggered
        cl_0 = portal.tree_climbs
        dr_0 = portal.drinks_count
        fl_0 = portal.falls_count
        ac_0 = portal.acoustic_calls_emitted
        ch_0 = portal.acoustic_coop_hits
        sb_0 = sum(br.sleep_bouts for br in portal.brains_3d)
        bn_0 = sum(br.spinors_born for br in portal.brains_3d)
        mit_0 = sum(br.mitotic_splits for br in portal.brains_3d)
        pr_0 = sum(br.spinors_pruned for br in portal.brains_3d)
        fr_0 = sum(br.frustration_resets for br in portal.brains_3d)
        cr_0 = sum(br.creative_ticks for br in portal.brains_3d)
        # Align phase strictly to sunrise (0.2505) through pre-dawn (0.245 next day) — zero mid-block rollover!
        cur_day_idx = day_num - 1
        portal.weather_sim.sim_time_s = (cur_day_idx + 0.2505) * day_length_sec
        portal.weather_sim._recompute()
        portal._last_day_index = portal._dawn_day_index()
        portal._spawn_daily_fruits(cur_day_idx)

        bumps_d = 0
        huddle_t = 0
        shelter_t = 0
        min_temp = 999.0
        weather_counts: Counter[str] = Counter()
        first_meal_tick: int | None = None
        last_day_actions = {br.name: Counter() for br in portal.brains_3d}
        eaten_before_ids = set()

        for tk_d in range(1, int(args.ticks_per_day) + 1):
            st = portal.step(dt=float(args.dt), step_brain=True)
            w = st.get("weather") or {}
            weather_counts[str(w.get("weather", "clear"))] += 1
            min_temp = min(min_temp, float(w.get("outdoor_temp_c", 20.0)))
            for tr in st.get("troop", []):
                nm = str(tr["name"])
                telem = tr.get("telemetry") or {}
                act = str(telem.get("action", ""))
                if act:
                    last_day_actions[nm][act] += 1
                if bool(telem.get("bumped", False)):
                    bumps_d += 1
                if int(telem.get("huddle_neighbors", 0)) > 0:
                    huddle_t += 1
                if bool(telem.get("under_roof", False)):
                    shelter_t += 1
                rew = float(telem.get("reward", 0.0))
                if not math.isfinite(rew):
                    raise RuntimeError(f"Non-finite reward for {nm} on D{day_num} tick {tk_d}")
            if first_meal_tick is None:
                for fm in portal._daily_fruits_meta:
                    if bool(fm.get("eaten", False)) and int(fm.get("slot", -1)) not in eaten_before_ids:
                        first_meal_tick = tk_d
                        break

        tiers_eaten: Counter[str] = Counter()
        n_spawned = len(portal._daily_fruits_meta)
        n_eaten = 0
        for fm in portal._daily_fruits_meta:
            if bool(fm.get("eaten", False)):
                n_eaten += 1
                tiers_eaten[str(fm.get("tier", "ground"))] += 1

        cb_norm_mean = _mean([float(br.w_cb_motor.norm().item()) for br in portal.brains_3d])
        active_n_mean = _mean(
            [
                float(sum(int((g.slot_state != 0).sum().item()) for g in list(br.brain.ganglia.values()) + list(br.brain.ganglia_r.values())))
                for br in portal.brains_3d
            ]
        )
        day_rec = {
            "day": day_num,
            "weather": weather_counts.most_common(1)[0][0] if weather_counts else "clear",
            "min_temp_c": round(min_temp, 1),
            "fruits_spawned": n_spawned,
            "fruits_eaten": n_eaten,
            "tiers_eaten": dict(tiers_eaten),
            "first_meal_tick": first_meal_tick,
            "drinks": portal.drinks_count - dr_0,
            "switches": portal.switches_triggered - sw_0,
            "tree_climbs": portal.tree_climbs - cl_0,
            "falls": portal.falls_count - fl_0,
            "bumps": bumps_d,
            "sleep_bouts": sum(br.sleep_bouts for br in portal.brains_3d) - sb_0,
            "huddle_ticks": huddle_t,
            "shelter_ticks": shelter_t,
            "calls": portal.acoustic_calls_emitted - ac_0,
            "coop_hits": portal.acoustic_coop_hits - ch_0,
            "born_delta": sum(br.spinors_born for br in portal.brains_3d) - bn_0,
            "mitotic_delta": sum(br.mitotic_splits for br in portal.brains_3d) - mit_0,
            "pruned_delta": sum(br.spinors_pruned for br in portal.brains_3d) - pr_0,
            "frust_delta": sum(br.frustration_resets for br in portal.brains_3d) - fr_0,
            "creative_delta": sum(br.creative_ticks for br in portal.brains_3d) - cr_0,
            "mean_active_neurons": round(active_n_mean, 1),
            "mean_cb_norm": round(cb_norm_mean, 4),
        }
        history.append(day_rec)
        elapsed_run = time.monotonic() - t0
        print(
            f"[D{day_num:02d}] {elapsed_run:6.1f}s | {day_rec['weather']:6s} {day_rec['min_temp_c']:4.1f}C | "
            f"fruit={n_eaten}/{n_spawned} {dict(tiers_eaten)} | dr={day_rec['drinks']} sw={day_rec['switches']} "
            f"cl={day_rec['tree_climbs']} bmp={bumps_d} slp={day_rec['sleep_bouts']} "
            f"N={active_n_mean:.0f} mit={day_rec['mitotic_delta']} pr={day_rec['pruned_delta']} "
            f"frust={day_rec['frust_delta']} creat={day_rec['creative_delta']}",
            flush=True,
        )

        if day_num % 2 == 0 or elapsed_run >= target_s:
            portal.save_checkpoint()
            _write_0600_json(
                hist_path,
                {
                    "total_elapsed_s": round(elapsed_prior + elapsed_run, 2),
                    "days": history,
                },
            )
        if elapsed_run >= target_s:
            break

    # Final integrity & report
    elapsed_total = elapsed_prior + (time.monotonic() - t0)
    troop_final: List[Dict[str, Any]] = []
    for br in portal.brains_3d:
        ok_chain, msg_chain = br.brain.evidence_ledger.verify_chain()
        if not ok_chain:
            raise RuntimeError(f"EvidenceLedger failed for {br.name}: {msg_chain}")
        top_a = ", ".join(f"{k}:{v}" for k, v in last_day_actions[br.name].most_common(3))
        troop_final.append(
            {
                "name": br.name,
                "active_neurons": int(
                    sum(int((g.slot_state != 0).sum().item()) for g in list(br.brain.ganglia.values()) + list(br.brain.ganglia_r.values()))
                ),
                "mitotic": int(br.mitotic_splits),
                "frust_resets": int(br.frustration_resets),
                "creative_ticks": int(br.creative_ticks),
                "moram_facts": int(br.moram.fact_count),
                "places": sorted(br.place_memory.keys()),
                "w_cb_norm": float(br.w_cb_motor.norm().item()),
                "sleep_bouts": int(br.sleep_bouts),
                "born": int(br.spinors_born),
                "grad": int(br.spinors_graduated),
                "pruned": int(br.spinors_pruned),
                "calls_heard": int(br.calls_heard),
                "ledger_len": len(br.brain.evidence_ledger),
                "ledger_ok": ok_chain,
                "top_actions": top_a,
            }
        )
    for fp in list(live_dir.glob("*.json")) + list(live_dir.glob("*.pbkc")) + list(live_dir.glob("*.jsonl")):
        os.chmod(str(fp), 0o600)

    meta = {
        "ticks_per_day": int(args.ticks_per_day),
        "dt": float(args.dt),
        "device": device,
        "live_3d_dir": str(live_dir),
        "pt_weights": ["vision3d_64.pt", "vision3d.pt", "motor3d.pt"],
    }
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(_render_report(history, meta, troop_final, elapsed_total), encoding="utf-8")
    print(f"[v4.5] DONE -> {out_md} ({len(history)} days, {elapsed_total:.1f}s total)", flush=True)


if __name__ == "__main__":
    main()
