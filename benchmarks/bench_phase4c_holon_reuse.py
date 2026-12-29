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
"""Phase 4C A/B benchmark: does Certified Holon Recall reduce LLM wakes over time?

Runs three matched-seed 4-room arms (default offline mock; optional --llm-url/--llm-model
for live LAN OpenAI-compatible evaluation):
  1. Marmosets Alone (Advisor OFF)
  2. Marmosets + Advisor (No Holon Reuse)
  3. Marmosets + Advisor + Certified Holon Reuse (Recall-Before-Wake)
"""

from __future__ import annotations

import argparse
import time
from typing import Dict

from holofield.llm_bridge import LLMBridgeConfig
from holofield.marmoset_world import DualMarmosetWorld


def _run_arm(
    label: str,
    steps: int,
    seed: int,
    llm_cfg: LLMBridgeConfig,
) -> Dict[str, object]:
    half = steps // 2
    w = DualMarmosetWorld(seed=seed, stage="D5", layout="4room", enable_rule_flips=True, llm_config=llm_cfg)
    w.teach_d6()
    t0 = time.perf_counter()
    q_early = 0
    rec_early = 0
    frame: Dict[str, object] = {}
    for i in range(1, steps + 1):
        frame = w.step()
        if i == half:
            q_early = w.llm_bridge.total_queries
            rec_early = w.llm_bridge.holon_recall_hits
    elapsed = time.perf_counter() - t0
    q_total = w.llm_bridge.total_queries
    rec_total = w.llm_bridge.holon_recall_hits
    q_late = q_total - q_early
    rec_late = rec_total - rec_early
    lrn = frame.get("learning", {})  # type: ignore[assignment]
    return {
        "label": label,
        "doors": int(w.doors_opened),
        "switches": int(w.switches_activated),
        "barters": int(w.barter_count),
        "acc": float(lrn.get("grounded_acc", 0.0)),  # type: ignore[arg-type]
        "q_early": q_early,
        "q_late": q_late,
        "q_total": q_total,
        "rec_early": rec_early,
        "rec_late": rec_late,
        "rec_total": rec_total,
        "certified": int(w.llm_bridge.certified_commits),
        "elapsed_s": round(elapsed, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4C Certified Holon Recall A/B Benchmark")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--seed", type=int, default=202643)
    parser.add_argument("--cooldown", type=int, default=12)
    parser.add_argument("--llm-url", type=str, default="")
    parser.add_argument("--llm-model", type=str, default="qwen2.5:7b")
    args = parser.parse_args()

    mode_lbl = f"live:{args.llm_model}" if args.llm_url else "offline-mock"
    print(f"Phase 4C A/B Benchmark | mode={mode_lbl} | steps={args.steps} | seed={args.seed} | layout=4room")
    print("-" * 112)
    print(
        f"{'Arm':<36} {'Doors':>5} {'Sw':>3} {'Acc':>6} {'Q(1H)':>6} {'Q(2H)':>6} {'Q(Tot)':>6} "
        f"{'Rec(1H)':>7} {'Rec(2H)':>7} {'Cert':>5} {'Time':>6}"
    )
    print("-" * 112)

    arms = [
        ("1. Marmosets Alone", LLMBridgeConfig(enabled=False)),
        (
            "2. +Advisor (No Reuse)",
            LLMBridgeConfig(
                enabled=True,
                base_url=args.llm_url,
                model=args.llm_model,
                cooldown_steps=args.cooldown,
                enable_holon_reuse=False,
            ),
        ),
        (
            "3. +Advisor +Holon Reuse",
            LLMBridgeConfig(
                enabled=True,
                base_url=args.llm_url,
                model=args.llm_model,
                cooldown_steps=args.cooldown,
                enable_holon_reuse=True,
            ),
        ),
    ]
    results = []
    for name, cfg in arms:
        r = _run_arm(name, args.steps, args.seed, cfg)
        results.append(r)
        print(
            f"{r['label']:<36} {r['doors']:>5} {r['switches']:>3} {r['acc']*100:>5.1f}% "
            f"{r['q_early']:>6} {r['q_late']:>6} {r['q_total']:>6} "
            f"{r['rec_early']:>7} {r['rec_late']:>7} {r['certified']:>5} {r['elapsed_s']:>5.2f}s"
        )
    print("-" * 112)
    q_no = int(results[1]["q_late"])
    q_yes = int(results[2]["q_late"])
    if q_no > 0:
        drop_pct = 100.0 * (q_no - q_yes) / float(q_no)
        print(f"2nd-half LLM wake reduction (Reuse vs No-Reuse): {drop_pct:+.1f}% ({q_no} -> {q_yes} calls)")
    else:
        print("2nd-half LLM wake reduction: N/A (0 baseline calls)")


if __name__ == "__main__":
    main()
