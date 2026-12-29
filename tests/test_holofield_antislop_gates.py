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
"""Phase 0 Anti-Slop Rigor & Scientific Evaluation Gate Tests."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from holofield import EVAL_SPLIT_DOMAINS, SplitStreamRNG
from holofield.verify import (
    LOCKED_EVAL_SEEDS_10,
    CleverHansAuditor,
    StrictPixelProxy,
    assert_arm_symmetry,
    assert_disjoint_splits,
    holm_bonferroni,
    rliable_iqm_poi_bootstrap,
)
from holofield.vision import BinocularS2VisualCortex


class TestHolofieldAntiSlopGates(unittest.TestCase):
    def test_gate_01_locked_seeds_and_4way_split_rng(self) -> None:
        self.assertEqual(len(LOCKED_EVAL_SEEDS_10), 10)
        self.assertEqual(len(set(LOCKED_EVAL_SEEDS_10)), 10)
        self.assertEqual(EVAL_SPLIT_DOMAINS, ("train", "calib", "val", "test"))
        sub = SplitStreamRNG(seed=20261227).eval_subseeds()
        self.assertEqual(set(sub.keys()), {"train", "calib", "val", "test"})
        self.assertEqual(len(set(sub.values())), 4)
        self.assertNotEqual(sub["calib"], sub["test"])

    def test_gate_02_rliable_iqm_poi_bootstrap_and_holm(self) -> None:
        rng = np.random.default_rng(7)
        strong = np.clip(0.92 + 0.03 * rng.standard_normal((3, 10)), 0.0, 1.0)
        weak = np.clip(0.75 + 0.03 * rng.standard_normal((3, 10)), 0.0, 1.0)
        rep = rliable_iqm_poi_bootstrap(strong, weak, n_boot=500, seed=123)
        self.assertGreater(rep["iqm_a"], rep["iqm_b"])
        self.assertGreater(rep["poi"], 0.95)
        self.assertGreater(rep["cliffs_delta"], 0.90)
        self.assertTrue(rep["significant_improvement"])

        rep_tie = rliable_iqm_poi_bootstrap(strong, strong, n_boot=200, seed=123)
        self.assertLess(abs(float(rep_tie["poi"]) - 0.5), 1e-12)
        self.assertFalse(rep_tie["significant_improvement"])

        self.assertEqual(holm_bonferroni([0.001, 0.02, 0.40], alpha=0.05), [True, True, False])
        self.assertEqual(holm_bonferroni([0.04, 0.03, 0.02], alpha=0.05), [False, False, False])

    def test_gate_03_disjoint_splits_and_arm_symmetry_contracts(self) -> None:
        assert_disjoint_splits({"r1_a", "r2_b"}, {"r3_c", "r4_d"})
        with self.assertRaises(AssertionError):
            assert_disjoint_splits({"r1_a", "r2_b"}, {"r2_b", "r3_c"})

        base_a = {"params": 5698, "aug": False, "cuda_graph": True, "steps": 5000, "batch_size": 256}
        base_b = {"params": 5855, "aug": False, "cuda_graph": True, "steps": 5000, "batch_size": 256}
        assert_arm_symmetry(base_a, base_b, max_param_rel_diff=0.05)

        with self.assertRaisesRegex(ValueError, "Asymmetric parameter"):
            assert_arm_symmetry(base_a, {**base_b, "params": 12000}, max_param_rel_diff=0.05)
        with self.assertRaisesRegex(ValueError, "aug"):
            assert_arm_symmetry(base_a, {**base_b, "aug": True})

    def test_gate_04_strict_pixel_proxy_blocks_oracle_attrs(self) -> None:
        class _FakeEnv:
            def __init__(self) -> None:
                self.drives = (0.2, 0.3)
                self.objects = ["oracle_food"]
                self.wall_x = 8.0
                self.goal_targets = [(1.0, 2.0)]

            def render_binocular(self) -> str:
                return "eyes"

        proxy = StrictPixelProxy(_FakeEnv())
        self.assertEqual(proxy.render_binocular(), "eyes")
        self.assertEqual(proxy.drives, (0.2, 0.3))
        for forbidden in ("objects", "wall_x", "goal_targets"):
            with self.assertRaisesRegex(RuntimeError, "forbidden oracle"):
                getattr(proxy, forbidden)
        with self.assertRaisesRegex(RuntimeError, "read-only"):
            proxy.wall_x = 0.0

    def test_gate_05_clever_hans_auditor_and_k2x_depth_invariance(self) -> None:
        torch.manual_seed(11)
        model = BinocularS2VisualCortex(
            dt=0.18, alpha=2.0, k_ticks=1, use_mean_field=True, use_dilated_wave=True, use_fused_cuda=False
        ).eval()
        bf = CleverHansAuditor.probe_blindfold(model, (2, 24, 24, 3))
        self.assertTrue(0.0 <= bf["max_prob"] <= 1.0)

        el = torch.rand((2, 24, 24, 3))
        er = torch.rand((2, 24, 24, 3))
        chrom = CleverHansAuditor.probe_chromatic_shift(model, el, er)
        self.assertTrue(0.0 <= chrom["pred_agreement"] <= 1.0)

        bg_mask = torch.zeros((2, 24, 24))
        bg_mask[:, :4, :] = 1.0
        bg = CleverHansAuditor.probe_bg_swap(model, el, er, bg_mask)
        self.assertTrue(0.0 <= bg["pred_agreement"] <= 1.0)

        tmask = torch.zeros((2, 24, 24))
        tmask[:, 10:14, 10:14] = 1.0
        tm = CleverHansAuditor.probe_target_mask(model, el, er, tmask, tmask, class_idx=0)
        self.assertIn("prob_drop", tm)

        sw = CleverHansAuditor.probe_stereo_swap(model, el, er)
        self.assertEqual(sw["has_stereo_vec"], 1.0)
        self.assertLess(sw["anti_sym_err"], 1e-6)

        with torch.no_grad():
            o1 = model(el, er, k_override=1)
            o2 = model(el, er, k_override=2)
        self.assertLess((o1["s2"].norm(dim=2) - 1.0).abs().max().item(), 1e-5)
        self.assertLess((o2["s2"].norm(dim=2) - 1.0).abs().max().item(), 1e-5)


if __name__ == "__main__":
    unittest.main()
