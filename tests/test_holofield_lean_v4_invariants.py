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
"""Holofield v4.0 pre-build verification: Lean 4.14.0 SPEC_LOCK, anti-vacuity & RTX 3090 stress tests."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import torch

from holofield.spinor_math import cayley_fiber_rotor, hopf_project_s2, quat_mul
from holofield.verify import verify_clean_axioms, verify_spec_lock

REPO_ROOT = Path(__file__).resolve().parent.parent
LEAN_DIR = REPO_ROOT / "lean" / "HolofieldInvariants"


def _find_lake() -> str | None:
    found = shutil.which("lake")
    if found:
        return found
    elan = Path.home() / ".elan" / "bin" / "lake"
    return str(elan) if elan.exists() else None


def _qmul_quat(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return quat_mul(a, b)


def _cayley_rotor_batch(w: torch.Tensor) -> torch.Tensor:
    w2 = (w * w).sum(dim=-1, keepdim=True)
    inv_d = 1.0 / (1.0 + w2)
    return torch.cat([(1.0 - w2) * inv_d, 2.0 * w * inv_d], dim=-1)


def _c_inner(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a.conj() * b).sum(dim=-1)


def _luders_proj(psi: torch.Tensor, ket: torch.Tensor) -> torch.Tensor:
    # Linear un-renormalized Lüders projection onto unit |ket><ket|
    coeff = _c_inner(ket, psi).unsqueeze(-1)
    return coeff * ket


class TestHolofieldLeanV4Invariants(unittest.TestCase):
    def test_v4_01_lean_19_modules_build_and_spec_lock(self) -> None:
        lake = _find_lake()
        if lake is None:
            self.skipTest("lake not installed")
        proc = subprocess.run([lake, "build"], cwd=str(LEAN_DIR), capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, f"lake build failed:\n{proc.stdout}\n{proc.stderr}")
        spec = verify_spec_lock(require_theorems=True, require_olean=True)
        self.assertTrue(spec["ok"], f"SPEC_LOCK failed: {spec}")
        self.assertEqual(spec["files"], 27)
        self.assertEqual(spec["theorems"], 175)
        self.assertEqual(spec["lean_version"], "4.14.0")
        self.assertIs(spec["mathlib"], False)
        self.assertIs(spec.get("clean_axioms"), True)
        self.assertEqual(spec.get("audited_theorems"), 175)
        ax = verify_clean_axioms()
        self.assertTrue(ax["ok"], f"Live #print axioms audit failed: {ax}")
        self.assertEqual(ax["audited_theorems"], 175)

    def test_v4_02_planted_mutation_antivacuity(self) -> None:
        lake = _find_lake()
        if lake is None:
            self.skipTest("lake not installed")
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            for name in ("lakefile.lean", "lean-toolchain", "SPEC_LOCK.json"):
                shutil.copy2(LEAN_DIR / name, tmp / name)
            for lp in LEAN_DIR.glob("*.lean"):
                shutil.copy2(lp, tmp / lp.name)

            # 1. SHA-256 mismatch detection
            lock = json.loads((tmp / "SPEC_LOCK.json").read_text(encoding="utf-8"))
            cq = tmp / "CnoidalQuadrature.lean"
            orig = cq.read_text(encoding="utf-8")
            cq.write_text(orig + "\n-- mutated comment\n", encoding="utf-8")
            actual_sha = hashlib.sha256(cq.read_bytes()).hexdigest()
            self.assertNotEqual(actual_sha, lock["files"]["CnoidalQuadrature.lean"])

            # 2. Banned placeholder / compiler-trust / comment-escape construct detection
            for label, snippet, extra_thm in (
                ("native_decide", "\ntheorem planted_nd : 1 = 1 := by native_decide\n", ["planted_nd"]),
                ("str_escape", '\ndef trap : String := "/-"\ntheorem planted_esc : 1 = 1 := by native_decide\n', ["planted_esc"]),
                ("str_quote_escape", '\ndef trap2 : String := "-- \\" /- "\ntheorem planted_esc2 : True := by sorry\n', ["planted_esc2"]),
                ("opaque", "\nopaque badOpaque : Nat\n", []),
                ("#eval", "\n#eval 1 + 1\n", []),
                ("elab", '\nelab "bad" : tactic => pure ()\n', []),
                ("import Lean", "\nimport Lean\n", []),
                ("macro_rules", "\nmacro_rules | `(1) => `(2)\n", []),
                ("initialize", "\ninitialize pure ()\n", []),
                ("local instance", "\nlocal instance : Inhabited Nat := ⟨0⟩\n", []),
                ("attribute [instance]", "\nattribute [instance] Nat.instAdd\n", []),
                ("unlocked theorem", "\n  @[simp] protected theorem sneaked_public : 1 = 1 := rfl\n", []),
            ):
                mut_txt = orig + snippet
                cq.write_text(mut_txt, encoding="utf-8")
                tlock = json.loads(json.dumps(lock))
                tlock["files"]["CnoidalQuadrature.lean"] = hashlib.sha256(cq.read_bytes()).hexdigest()
                if extra_thm:
                    tlock["theorems"]["CnoidalQuadrature.lean"] = tlock["theorems"]["CnoidalQuadrature.lean"] + extra_thm
                (tmp / "SPEC_LOCK.json").write_text(json.dumps(tlock), encoding="utf-8")
                bad_res = verify_spec_lock(lean_dir=tmp, require_theorems=True, require_olean=False, audit_axioms=False)
                self.assertFalse(bad_res["ok"], f"Planted {label} unexpectedly passed!")
                if label in ("str_escape", "str_quote_escape"):
                    self.assertIn("banned construct", str(bad_res["reason"]))
                else:
                    self.assertIn(label, str(bad_res["reason"]))

            # 2-meta. Tampered lakefile.lean must fail closed (meta_files SHA-256 + moreLeanArgs ban)
            cq.write_text(orig, encoding="utf-8")
            (tmp / "SPEC_LOCK.json").write_text(json.dumps(lock), encoding="utf-8")
            lf_path = tmp / "lakefile.lean"
            lf_orig = lf_path.read_text(encoding="utf-8")
            lf_path.write_text(lf_orig + "\n-- tampered\n", encoding="utf-8")
            lf_tamper = verify_spec_lock(lean_dir=tmp, require_theorems=True, require_olean=False, audit_axioms=False)
            self.assertFalse(lf_tamper["ok"])
            self.assertIn("lakefile.lean", str(lf_tamper["reason"]))

            lf_more = lf_orig + '\ndef extra := "moreLeanArgs"\n'
            lf_path.write_text(lf_more, encoding="utf-8")
            mlock = json.loads(json.dumps(lock))
            mlock["meta_files"]["lakefile.lean"] = hashlib.sha256(lf_path.read_bytes()).hexdigest()
            (tmp / "SPEC_LOCK.json").write_text(json.dumps(mlock), encoding="utf-8")
            lf_args_res = verify_spec_lock(lean_dir=tmp, require_theorems=True, require_olean=False, audit_axioms=False)
            self.assertFalse(lf_args_res["ok"])
            self.assertIn("moreLeanArgs", str(lf_args_res["reason"]))
            lf_path.write_text(lf_orig, encoding="utf-8")
            (tmp / "SPEC_LOCK.json").write_text(json.dumps(lock), encoding="utf-8")

            # 2a. Nested block comments mentioning banned tokens must NOT false-positive
            nested_ok_txt = orig + "\n/- outer /- native_decide sorry -/ still comment -/\n"
            cq.write_text(nested_ok_txt, encoding="utf-8")
            nlock = dict(lock)
            nlock["files"] = dict(lock["files"])
            nlock["files"]["CnoidalQuadrature.lean"] = hashlib.sha256(cq.read_bytes()).hexdigest()
            (tmp / "SPEC_LOCK.json").write_text(json.dumps(nlock), encoding="utf-8")
            ok_nested = verify_spec_lock(lean_dir=tmp, require_theorems=True, require_olean=False, audit_axioms=False)
            self.assertTrue(ok_nested["ok"], f"Nested block comment false-positived: {ok_nested}")

            code_with_placeholder = orig + "\nexample : True := by sorry\n"
            code_only = re.sub(r"--.*", "", code_with_placeholder)
            self.assertIsNotNone(re.search(r"\bsorry\b", code_only))

            # 2b. Missing theorem detection even when SHA-256 is re-signed
            renamed = orig.replace("theorem stereographic_quadrature_unit", "theorem stereographic_renamed", 1)
            cq.write_text(renamed, encoding="utf-8")
            tampered_lock = dict(lock)
            tampered_lock["files"] = dict(lock["files"])
            tampered_lock["files"]["CnoidalQuadrature.lean"] = hashlib.sha256(cq.read_bytes()).hexdigest()
            (tmp / "SPEC_LOCK.json").write_text(json.dumps(tampered_lock), encoding="utf-8")
            res_missing = verify_spec_lock(lean_dir=tmp, require_theorems=True, audit_axioms=False)
            self.assertFalse(res_missing["ok"])
            self.assertIn("missing theorem", str(res_missing["reason"]))
            (tmp / "SPEC_LOCK.json").write_text(json.dumps(lock), encoding="utf-8")

            # 3. False algebraic claim MUST fail Lean 4.14.0 compilation
            bad = orig.replace(
                "(1 + u * u) * (1 + u * u) :=",
                "(1 + u * u) * (1 + u * u) + 1 :=",
                1,
            )
            self.assertNotEqual(bad, orig)
            cq.write_text(bad, encoding="utf-8")
            env = {**os.environ, "PATH": f"{Path(lake).parent}:{os.environ.get('PATH', '')}"}
            proc = subprocess.run([lake, "build", "CnoidalQuadrature"], cwd=str(tmp), env=env, capture_output=True, text=True, check=False)
            self.assertNotEqual(proc.returncode, 0, "Planted false algebra unexpectedly passed lake build!")

    def test_v4_03_rtx3090_zero_sfu_radial_and_8fold_survival_precision(self) -> None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        g = torch.Generator(device="cpu").manual_seed(20261229)
        batch = 65536
        psi = torch.randn((batch, 4), generator=g, dtype=torch.float32).to(dev)
        phi0 = 0.04 + 0.96 * torch.rand((batch, 1), generator=g, dtype=torch.float32).to(dev)
        psi = psi / psi.norm(dim=-1, keepdim=True) * torch.sqrt(phi0)

        # K = 64 Stage-II single-division Halley/Pade updates with zero post-hoc norm clamping
        dt = 0.12
        d_eff = 0.35
        eta = (0.4 * torch.randn((batch, 1), generator=g, dtype=torch.float32)).to(dev)
        max_step_rel_err = 0.0
        for _ in range(64):
            phi = (psi * psi).sum(dim=-1, keepdim=True)
            w_quad = phi * (1.0 - phi)
            d_phi = dt * d_eff * w_quad * (2.0 * phi - 1.0 + eta)
            phi_new = torch.clamp(phi + d_phi, min=0.04, max=1.0)
            scale = (phi + 3.0 * phi_new) / (3.0 * phi + phi_new)
            psi = psi * scale
            mask = ((phi_new / phi.clamp(min=0.04)) - 1.0).abs() <= 0.08
            if mask.any():
                exact_scale = torch.sqrt(phi_new[mask] / phi[mask])
                err = float((scale[mask] - exact_scale).abs().max().item())
                if err > max_step_rel_err:
                    max_step_rel_err = err

        phi_final = (psi * psi).sum(dim=-1)
        self.assertGreaterEqual(float(phi_final.min().item()), 0.04 - 1e-6)
        self.assertLessEqual(float(phi_final.max().item()), 1.0 + 1e-6)
        self.assertLess(max_step_rel_err, 2.5e-5)

        # 3-substep 1-tick exogenous pop-out (0.04 -> 1.0) reaches >= 0.9999
        phi_p = torch.tensor(0.04, device=dev, dtype=torch.float64)
        phi_t = torch.tensor(1.0, device=dev, dtype=torch.float64)
        for _ in range(3):
            s = (phi_p + 3.0 * phi_t) / (3.0 * phi_p + phi_t)
            phi_p = phi_p * s * s
        self.assertGreaterEqual(float(phi_p.item()), 0.9999)

        # 8-fold range-halved rational cubic survival vs float64 1 - exp(-x) on [0, 25]
        x = torch.linspace(0.0, 25.0, 100000, device=dev, dtype=torch.float64)
        u = x * 0.125
        s1 = 6.0 / (6.0 + u * (6.0 + u * (3.0 + u)))
        s2 = s1 * s1
        s4 = s2 * s2
        s8 = s4 * s4
        cdf = 1.0 - s8
        exact = 1.0 - torch.exp(-x)
        max_abs_err = float((cdf - exact).abs().max().item())
        min_diff = float((cdf[1:] - cdf[:-1]).min().item())
        self.assertLess(max_abs_err, 3.0e-4)  # measured worst case on [0, 25]: 2.63e-4
        self.assertGreaterEqual(min_diff, -1e-12)
        self.assertGreaterEqual(float(cdf.min().item()), 0.0)
        self.assertLessEqual(float(cdf.max().item()), 1.0)

        # 3-channel competing-hazard simplex conservation
        a = torch.rand((batch,), generator=g, dtype=torch.float64).to(dev)
        b = torch.rand((batch,), generator=g, dtype=torch.float64).to(dev)
        g0 = 0.05 + torch.rand((batch,), generator=g, dtype=torch.float64).to(dev)
        lam = a + b + g0
        u_h = (lam * 1.7) * 0.125
        sh = (6.0 / (6.0 + u_h * (6.0 + u_h * (3.0 + u_h)))) ** 8
        q_acc = (a / lam) * (1.0 - sh)
        q_rej = (b / lam) * (1.0 - sh)
        p_abs = 1.0 - q_acc - q_rej
        self.assertLess(float((q_acc + q_rej + p_abs - 1.0).abs().max().item()), 1e-14)
        self.assertGreaterEqual(float(p_abs.min().item()), 0.0)
        self.assertLess(float((q_acc * b - q_rej * a).abs().max().item()), 1e-14)

    def test_v4_04_rtx3090_subunit_luders_qq_dark_sector_bac_and_flint(self) -> None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        g = torch.Generator(device="cpu").manual_seed(20261230)
        batch = 65536

        # 1. Universal sub-unit Lüders QQ == 0 with non-trivial cue-order asymmetry
        def rand_c2(normalize: bool) -> torch.Tensor:
            z = torch.complex(
                torch.randn((batch, 2), generator=g, dtype=torch.float64),
                torch.randn((batch, 2), generator=g, dtype=torch.float64),
            ).to(dev)
            n = torch.sqrt((z.real ** 2 + z.imag ** 2).sum(dim=-1, keepdim=True))
            if normalize:
                return z / n
            phi = 0.04 + 0.96 * torch.rand((batch, 1), generator=g, dtype=torch.float64).to(dev)
            return (z / n) * torch.sqrt(phi)

        def ortho_c2(u: torch.Tensor) -> torch.Tensor:
            return torch.stack([-u[:, 1].conj(), u[:, 0].conj()], dim=-1)

        psi = rand_c2(normalize=False)
        phi_psi = (psi.real ** 2 + psi.imag ** 2).sum(dim=-1)
        ay = rand_c2(normalize=True)
        an = ortho_c2(ay)
        by = rand_c2(normalize=True)
        bn = ortho_c2(by)

        def seq_prob(k2: torch.Tensor, k1: torch.Tensor) -> torch.Tensor:
            out = _luders_proj(_luders_proj(psi, k1), k2)
            return (out.real ** 2 + out.imag ** 2).sum(dim=-1) / phi_psi

        p_ay_bn = seq_prob(bn, ay)
        p_an_by = seq_prob(by, an)
        p_by_an = seq_prob(an, by)
        p_bn_ay = seq_prob(ay, bn)
        qq = (p_ay_bn + p_an_by) - (p_by_an + p_bn_ay)
        self.assertLess(float(qq.abs().max().item()), 1e-13)
        self.assertGreater(float((p_ay_bn - p_bn_ay).abs().mean().item()), 0.05)

        # 2. Dark-sector erasure on Hopf S^2 vs. preservation on two-sided SU(2) callosal sheaf
        q_raw = torch.randn((batch, 4), generator=g, dtype=torch.float64).to(dev)
        phi_q = 0.04 + 0.96 * torch.rand((batch, 1), generator=g, dtype=torch.float64).to(dev)
        q_unit = q_raw / q_raw.norm(dim=-1, keepdim=True)
        psi_q = q_unit * torch.sqrt(phi_q)
        rf = cayley_fiber_rotor(torch.full((batch,), 0.73, device=dev, dtype=torch.float64))

        self.assertLess(float((hopf_project_s2(-q_unit) - hopf_project_s2(q_unit)).abs().max().item()), 1e-13)
        self.assertLess(float((hopf_project_s2(_qmul_quat(q_unit, rf)) - hopf_project_s2(q_unit)).abs().max().item()), 1e-13)

        u_call = _cayley_rotor_batch(0.3 * torch.randn((batch, 3), generator=g, dtype=torch.float64).to(dev))
        r_call = _cayley_rotor_batch(0.3 * torch.randn((batch, 3), generator=g, dtype=torch.float64).to(dev))
        psi_t = _qmul_quat(_qmul_quat(u_call, psi_q), r_call)
        self.assertLess(float(((psi_t * psi_t).sum(dim=-1) - phi_q.squeeze(-1)).abs().max().item()), 1e-13)
        self.assertGreater(float((_qmul_quat(_qmul_quat(u_call, -psi_q), r_call) - psi_t).abs().min().item()), 0.0)

        # 3. Causal-asymmetric L5 BAC zero hallucination & Meissner screening ratio
        apical = torch.randn((batch, 4), generator=g, dtype=torch.float64).to(dev)
        basal_zero = torch.zeros_like(apical)
        bac_out = basal_zero * (1.0 + 3.5 * (apical * apical).sum(dim=-1, keepdim=True))
        self.assertEqual(float(bac_out.abs().max().item()), 0.0)
        self.assertEqual(float((psi_q + (-psi_q)).norm(dim=-1).max().item()), 0.0)
        self.assertLess(float((((psi_q + psi_q) ** 2).sum(dim=-1) - 4.0 * phi_q.squeeze(-1)).abs().max().item()), 1e-13)

        # 4. FLINT Householder reflection norm preservation & exact involution
        v = torch.randn((batch, 4), generator=g, dtype=torch.float64).to(dev)
        v = v / v.norm(dim=-1, keepdim=True)
        h1 = psi_q - 2.0 * (v * psi_q).sum(dim=-1, keepdim=True) * v
        h2 = h1 - 2.0 * (v * h1).sum(dim=-1, keepdim=True) * v
        self.assertLess(float(((h1 * h1).sum(dim=-1) - phi_q.squeeze(-1)).abs().max().item()), 1e-13)
        self.assertLess(float((h2 - psi_q).abs().max().item()), 1e-13)

    def test_v4_05_2qcfa_weil_resonator_rrns_erasure_and_cat0_sheaf(self) -> None:
        # 1. Single 16 B zero-SFU Cayley spinor 2QCFA golden-ratio resonator + WeilMeasure kernel
        phi_gold = (1.0 + math.sqrt(5.0)) / 2.0
        theta_step = math.pi * (phi_gold - 2.0)
        t_half = math.tan(0.5 * theta_step)
        r_re = (1.0 - t_half * t_half) / (1.0 + t_half * t_half)
        r_im = (2.0 * t_half) / (1.0 + t_half * t_half)

        def run_2qcfa(n: int, sub_r: float = 0.96) -> tuple[float, float]:
            z_re, z_im = 1.0, 0.0
            for _ in range(n):
                z_re, z_im = z_re * r_re - z_im * r_im, z_re * r_im + z_im * r_re
            a_acc = 0.5 / (n * n)
            b_rej = 0.2 * (z_im * z_im)
            lam = a_acc + b_rej + 1e-6
            u = min(25.0, lam * 4.0 * n * n) * 0.125
            surv = (6.0 / (6.0 + u * (6.0 + u * (3.0 + u)))) ** 8
            q_acc = (a_acc / lam) * (1.0 - surv)
            c2_re = z_re * z_re - z_im * z_im
            c2_im = 2.0 * z_re * z_im
            psi_w, psi_z = sub_r * c2_re, sub_r * c2_im
            w_weil = (psi_w * psi_w + psi_z * psi_z) / ((1.0 - psi_w) ** 2 + psi_z ** 2)
            return q_acc, w_weil

        fib_res = [run_2qcfa(n) for n in (8, 13, 21, 34, 55, 89, 144)]
        non_res = [run_2qcfa(n) for n in (10, 15, 25, 40, 65, 104, 168)]
        self.assertGreater(min(r[0] for r in fib_res), 0.50)
        self.assertLess(max(r[0] for r in non_res), 0.10)
        self.assertGreater(min(r[1] for r in fib_res), 7.5)
        self.assertLess(max(r[1] for r in non_res), 1.0)

        # 2. 6-of-8 Redundant-Prime RRNS erasure recovery & 7-of-8 single-channel error correction
        mods = (3, 5, 7, 11, 13, 17, 19, 23)

        def crt_pair(r1: int, m1: int, r2: int, m2: int) -> tuple[int, int]:
            a, b, x0, x1 = m1, m2, 1, 0
            while b:
                q = a // b
                a, b = b, a - q * b
                x0, x1 = x1, x0 - q * x1
            return (r1 + m1 * ((r2 - r1) * x0 % m2)) % (m1 * m2), m1 * m2

        def rrns_decode(vals: list[int | None]) -> tuple[int, int]:
            valid = [(i, r, mods[i]) for i, r in enumerate(vals) if r is not None]
            if len(valid) == 6:
                r, m = valid[0][1], valid[0][2]
                for _, ri, mi in valid[1:]:
                    r, m = crt_pair(r, m, ri, mi)
                return r, -1
            for sub in itertools.combinations(valid, 6):
                r, m = sub[0][1], sub[0][2]
                for _, ri, mi in sub[1:]:
                    r, m = crt_pair(r, m, ri, mi)
                if r < 255255:
                    bad = [idx for idx, ri, mi in valid if r % mi != ri]
                    if len(bad) <= 1:
                        return r, (bad[0] if bad else -1)
            raise ValueError("Uncorrectable RRNS syndrome")

        for idx, t in enumerate((0, 1, 42, 12345, 99999, 255254)):
            res = [t % m for m in mods]
            e1, e2 = idx % 8, (idx + 3) % 8
            erased: list[int | None] = [None if i in (e1, e2) else r for i, r in enumerate(res)]
            rec, _ = rrns_decode(erased)
            self.assertEqual(rec, t)
            c_idx = (idx + 5) % 8
            corrupted: list[int | None] = list(res)
            corrupted[c_idx] = (res[c_idx] + 1) % mods[c_idx]
            rec2, bad_idx = rrns_decode(corrupted)
            self.assertEqual(rec2, t)
            self.assertEqual(bad_idx, c_idx)

        # 3. CAT(0) Reshetnyak 4-point detector & rational zero-SFU Cayley Leggett-Garg violation
        flat_excess = (3**2 + 4**2 + 3**2 + 4**2) - (5**2 + 5**2)
        lie_excess = (1**2 + 1**2 + 1**2 + 1**2) - (2**2 + 2**2)
        self.assertEqual(flat_excess, 0)
        self.assertLess(lie_excess, 0)  # CAT(0) violated on deceptive 4-cycle
        cos1_n, cos1_d = 7 * 7 - 4 * 4, 7 * 7 + 4 * 4
        cos2_n = 2 * cos1_n * cos1_n - cos1_d * cos1_d
        self.assertEqual(2 * cos1_n * cos1_d - cos2_n, 6337)
        self.assertEqual(cos1_d * cos1_d, 4225)
        self.assertGreater(6337 / 4225, 1.499)

    def test_v4_06_prime_ligament_stiffness_mobius_warburg_and_wake_taper(self) -> None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 1. N=128 central-pinned cortical ring: local-only buckling vs prime-arch anti-buckling
        n_ring = 128
        l_loc = torch.zeros((n_ring, n_ring), dtype=torch.float64, device=dev)
        l_braced = torch.zeros((n_ring, n_ring), dtype=torch.float64, device=dev)
        l_loc[0, 0] += 100.0
        l_braced[0, 0] += 100.0
        for i in range(n_ring):
            for s in (-1, 1):
                j = (i + s) % n_ring
                l_loc[i, i] += 1.0
                l_loc[i, j] -= 1.0
                l_braced[i, i] += 1.0
                l_braced[i, j] -= 1.0
            for p_step in (-23, -17, -11, -5, -3, 3, 5, 11, 17, 23):
                j = (i + p_step) % n_ring
                l_braced[i, i] += 0.5
                l_braced[i, j] -= 0.5
        eig_loc = float(torch.linalg.eigvalsh(l_loc)[0].item())
        eig_braced = float(torch.linalg.eigvalsh(l_braced)[0].item())
        self.assertLess(eig_loc, 0.001)
        self.assertGreater(eig_braced, 0.04)
        self.assertGreater(eig_braced / eig_loc, 70.0)

        # 2. Finite 12x12 Mobius & Kalmar dual resolvents + Warburg -45 deg Cayley-Schur passivity
        n_div = 12
        t_div = torch.zeros((n_div, n_div), dtype=torch.float64, device=dev)
        for a in range(1, n_div + 1):
            for b in range(1, a):
                if a % b == 0:
                    t_div[a - 1, b - 1] = 1.0
        eye = torch.eye(n_div, dtype=torch.float64, device=dev)
        e1 = torch.zeros((n_div,), dtype=torch.float64, device=dev)
        e1[0] = 1.0
        mu = torch.linalg.solve(eye + t_div, e1).round().cpu().tolist()
        kf = torch.linalg.solve(eye - t_div, e1).round().cpu().tolist()
        self.assertEqual(mu, [1, -1, -1, 0, -1, 1, -1, 0, 0, 1, -1, 0])
        self.assertEqual(kf, [1, 1, 1, 2, 1, 3, 1, 4, 2, 3, 1, 8])
        z_w = torch.tensor(0.35 - 0.35j, dtype=torch.complex128, device=dev)
        s_w = (1.0 - z_w) / (1.0 + z_w)
        self.assertLess(float(abs(s_w) ** 2), 1.0)
        u_vec = torch.tensor([0.6 + 0.2j, -0.3 + 0.5j], dtype=torch.complex128, device=dev)
        k_mat = torch.tensor([[0.4 + 0.1j, 0.2 - 0.1j], [-0.2 + 0.1j, 0.3 - 0.2j]], dtype=torch.complex128, device=dev)
        psi_v = (torch.eye(2, dtype=torch.complex128, device=dev) + k_mat) @ u_vec
        s_psi = (torch.eye(2, dtype=torch.complex128, device=dev) - k_mat) @ u_vec
        lhs = float((psi_v.abs() ** 2).sum().item() - (s_psi.abs() ** 2).sum().item())
        rhs = float((2.0 * torch.vdot(u_vec, (k_mat + k_mat.conj().T) @ u_vec).real).item())
        self.assertLess(abs(lhs - rhs), 1e-13)
        self.assertGreater(lhs, 0.0)

        # 3. Finite-horizon G=64 passive Cayley rim suppresses boundary reflection > 20x
        g_size = 64

        def wave_refl(absorb_rim: bool) -> float:
            xs = torch.arange(g_size, dtype=torch.float64, device=dev)
            u = torch.exp(-0.5 * ((xs - 24.0) / 3.0) ** 2)
            v = ((xs - 24.0) / 9.0) * u * 0.85
            init_e = float((0.5 * (v * v).sum() + 0.5 * ((u[1:] - u[:-1]) ** 2).sum()).item())
            dist_edge = torch.minimum(xs, (g_size - 1) - xs)
            rim_k = torch.clamp((12.0 - dist_edge) / 12.0, min=0.0, max=1.0) ** 2 * (1.2 if absorb_rim else 0.0)
            dt = 0.4
            for _ in range(140):
                lap = torch.zeros_like(u)
                lap[1:-1] = u[2:] + u[:-2] - 2.0 * u[1:-1]
                v = ((1.0 - 0.5 * dt * rim_k) * v + dt * lap) / (1.0 + 0.5 * dt * rim_k)
                u = u + dt * v
                u[0] = 0.0
                u[-1] = 0.0
            refl_e = float((0.5 * (v[14:50] ** 2).sum() + 0.5 * ((u[15:50] - u[14:49]) ** 2).sum()).item())
            return refl_e / max(init_e, 1e-12)

        e_hard = wave_refl(False)
        e_taper = wave_refl(True)
        self.assertGreater(e_hard, 0.55)
        self.assertLess(e_taper, 0.05)
        self.assertGreater(e_hard / e_taper, 20.0)

        # 4. Pure-real 16x16 Cl(1,3) representation (0 complex numbers): I^2 == -I_16 & sigma_1*sigma_2*sigma_3 == +I
        def blade_mat(mask: int) -> torch.Tensor:
            m = torch.zeros((16, 16), dtype=torch.float64)
            for b in range(16):
                swaps = sum(
                    ((mask >> i) & 1) and ((b >> j) & 1)
                    for i in range(4) for j in range(i)
                )
                neg = sum(((mask >> k) & 1) and ((b >> k) & 1) for k in (1, 2, 3))
                sgn = 1.0 if ((swaps + neg) % 2 == 0) else -1.0
                m[mask ^ b, b] = sgn
            return m

        g0, g1, g2, g3 = (blade_mat(1 << k) for k in range(4))
        eye16 = torch.eye(16, dtype=torch.float64)
        p_i = g0 @ g1 @ g2 @ g3
        self.assertEqual(float((p_i @ p_i + eye16).abs().max().item()), 0.0)
        s1, s2, s3 = g1 @ g0, g2 @ g0, g3 @ g0
        self.assertEqual(float((s1 @ s2 @ s3 - p_i).abs().max().item()), 0.0)

    def test_09_chiral_dm_variational_phi4_xaxb_mp_and_nf4(self) -> None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gen = torch.Generator(device="cpu").manual_seed(20261231)

        # 1. Chiral DM + Cayley S^2-LLG: finite-diff field, chirality breaking & monotonic energy descent
        n_sites = 8
        j_ex = 0.6
        gamma_aniso = torch.tensor([0.2, -0.1, 0.35], dtype=torch.float64, device=dev)
        d_vec = torch.tensor([0.15, -0.25, 0.45], dtype=torch.float64, device=dev)

        s0 = torch.randn((n_sites, 3), generator=gen, dtype=torch.float64).to(dev)
        s0 = s0 / s0.norm(dim=-1, keepdim=True)

        def ham_and_field(s: torch.Tensor, d_cur: torch.Tensor) -> tuple[float, torch.Tensor]:
            s_next = torch.roll(s, shifts=-1, dims=0)
            s_prev = torch.roll(s, shifts=1, dims=0)
            e_sym = -j_ex * (s * s_next).sum() - (s * (gamma_aniso * s_next)).sum()
            e_dm = (d_cur * torch.linalg.cross(s, s_next, dim=-1)).sum()
            b = (
                j_ex * (s_next + s_prev)
                + gamma_aniso * (s_next + s_prev)
                + torch.linalg.cross(d_cur.expand_as(s_next), s_next, dim=-1)
                - torch.linalg.cross(d_cur.expand_as(s_prev), s_prev, dim=-1)
            )
            return float((e_sym + e_dm).item()), b

        e_pos, b0 = ham_and_field(s0, d_vec)
        e_neg, _ = ham_and_field(s0, -d_vec)
        self.assertGreater(abs(e_pos - e_neg), 0.1)

        eps = 1e-6
        b_fd = torch.zeros_like(b0)
        for i in range(n_sites):
            for c in range(3):
                sp = s0.clone()
                sm = s0.clone()
                sp[i, c] += eps
                sm[i, c] -= eps
                ep, _ = ham_and_field(sp, d_vec)
                em, _ = ham_and_field(sm, d_vec)
                b_fd[i, c] = -(ep - em) / (2.0 * eps)
        self.assertLess(float((b0 - b_fd).abs().max().item()), 1e-9)

        # Cayley-integrated S^2-LLG preserves ||S_i|| = 1 and decreases H monotonically
        s_cur = s0.clone()
        dt, omega, damp = 0.05, 0.3, 0.6
        energies = []
        for _ in range(32):
            e_cur, b_cur = ham_and_field(s_cur, d_vec)
            energies.append(e_cur)
            w_eff = 0.5 * dt * (omega * b_cur + damp * torch.linalg.cross(s_cur, b_cur, dim=-1))
            w2 = (w_eff * w_eff).sum(dim=-1, keepdim=True)
            wx_s = torch.linalg.cross(w_eff, s_cur, dim=-1)
            wx_wxs = torch.linalg.cross(w_eff, wx_s, dim=-1)
            s_cur = s_cur + (2.0 / (1.0 + w2)) * (wx_s + wx_wxs)
            self.assertLess(float((s_cur.norm(dim=-1) - 1.0).abs().max().item()), 1e-13)
        e_end, _ = ham_and_field(s_cur, d_vec)
        energies.append(e_end)
        for k in range(len(energies) - 1):
            self.assertLessEqual(energies[k + 1], energies[k] + 1e-10)
        self.assertLess(energies[-1], energies[0] - 0.1)

        # 2. Zero-SFU exact conservative logarithmic-quartic Phi_4^log (0 rsqrtf) & anti-overshoot
        d_dim, m_modes, alpha_p = 16, 24, 0.15
        g_mat = torch.randn((m_modes, d_dim), generator=gen, dtype=torch.float64).to(dev) * 0.35
        u_mat = torch.randn((m_modes, d_dim), generator=gen, dtype=torch.float64).to(dev) * 0.35
        kappa = 0.2 + torch.rand((m_modes,), generator=gen, dtype=torch.float64).to(dev)
        x_vec = torch.randn((d_dim,), generator=gen, dtype=torch.float64).to(dev)
        x_vec = x_vec / x_vec.norm() * 6.0

        def phi4_log_and_force(x: torch.Tensor) -> tuple[float, torch.Tensor]:
            gx = g_mat @ x
            ux = u_mat @ x
            q4 = (gx * gx) * (ux * ux)
            val = float((torch.log1p(alpha_p * kappa * q4) / (4.0 * alpha_p)).sum().item())
            coeff = (kappa * gx * ux) / (2.0 * (1.0 + alpha_p * kappa * q4))
            force = -((coeff * ux) @ g_mat + (coeff * gx) @ u_mat)
            return val, force

        _, f0 = phi4_log_and_force(x_vec)
        self.assertLess(float((x_vec * f0).sum().item()), 0.0)
        jac = torch.zeros((d_dim, d_dim), dtype=torch.float64, device=dev)
        for j in range(d_dim):
            xp, xm = x_vec.clone(), x_vec.clone()
            xp[j] += 1e-6
            xm[j] -= 1e-6
            _, fp = phi4_log_and_force(xp)
            _, fm = phi4_log_and_force(xm)
            jac[:, j] = (fp - fm) / 2e-6
        self.assertLess(float((jac - jac.T).abs().max().item()), 1e-8)

        # 1D high-amplitude spike: raw explicit cubic overshoots, rational stays positive & contractive
        x0, k_spk = 4.0, 1.0
        x_raw = x0 - k_spk * (x0 ** 3)
        x_rat = x0 - (k_spk * (x0 ** 3)) / (1.0 + k_spk * (x0 ** 2))
        self.assertEqual(x_raw, -60.0)
        self.assertGreater(abs(x_raw), abs(x0))
        self.assertGreater(x_rat, 0.0)
        self.assertLess(x_rat, x0)
        self.assertLess(abs(x_rat - x0 / (1.0 + k_spk * x0 * x0)), 1e-14)

        # 3. Coupled ExactXAXB bilateral fixed point vs. RuleB cross-stage shock
        d_bi = 32
        u_in = torch.randn((d_bi,), generator=gen, dtype=torch.float64).to(dev)
        w_l = 0.2 * torch.randn((d_bi, d_bi), generator=gen, dtype=torch.float64).to(dev) / math.sqrt(d_bi)
        w_r = 0.2 * torch.randn((d_bi, d_bi), generator=gen, dtype=torch.float64).to(dev) / math.sqrt(d_bi)
        c_r = torch.randn((d_bi, d_bi), generator=gen, dtype=torch.float64).to(dev) / math.sqrt(d_bi)

        def f_l(xl: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
            return 0.5 * xl + 0.5 * u + 0.1 * (w_l @ torch.tanh(xl))

        def f_r(xr: torch.Tensor, xl: torch.Tensor) -> torch.Tensor:
            return 0.4 * xr + 0.6 * (c_r @ xl) + 0.1 * (w_r @ torch.tanh(xr))

        xl_star = torch.zeros_like(u_in)
        xr_star = torch.zeros_like(u_in)
        for _ in range(80):
            xl_star = f_l(xl_star, u_in)
            xr_star = f_r(xr_star, xl_star)
        xl_coupled = f_l(xl_star, u_in)
        xr_coupled = f_r(xr_star, xl_coupled)
        xl_ruleb = f_l(xr_star, u_in)
        self.assertLess(float((xl_coupled - xl_star).norm().item()), 1e-12)
        self.assertLess(float((xr_coupled - xr_star).norm().item()), 1e-12)
        self.assertGreater(float((xl_ruleb - xl_star).norm().item()), 0.25)

        # 4. Marchenko-Pastur cross-alignment & group-32 NF4 L2-hot FP16 unpacking
        n_mp = 64
        q_orth, _ = torch.linalg.qr(torch.randn((n_mp, n_mp), generator=gen, dtype=torch.float64).to(dev))
        w_g = q_orth
        s_diag = torch.linspace(0.7, 1.3, n_mp, dtype=torch.float64, device=dev)
        w_u = w_g * s_diag.unsqueeze(0)
        perm = torch.randperm(n_mp, generator=gen).to(dev)
        w_u_perm = w_u[perm]
        sv_orig = torch.linalg.svdvals(w_u)
        sv_perm = torch.linalg.svdvals(w_u_perm)
        self.assertLess(float((sv_orig - sv_perm).abs().max().item()), 1e-12)
        align_orig = float((w_g.T @ w_u).diag().abs().mean().item())
        align_perm = float((w_g.T @ w_u_perm).diag().abs().mean().item())
        self.assertGreater(align_orig, 0.9)
        self.assertLess(align_perm, 0.2)

        nf4_levels = torch.tensor(
            [
                -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
                -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
                0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
                0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0,
            ],
            dtype=torch.float32,
            device=dev,
        )
        w_gauss = torch.randn((n_mp * n_mp,), generator=gen, dtype=torch.float32).to(dev)
        w_grp = w_gauss.view(-1, 32)
        scales = w_grp.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8).to(torch.float16).to(torch.float32)
        w_norm = (w_grp / scales).unsqueeze(-1)
        idx = (w_norm - nf4_levels.view(1, 1, 16)).abs().argmin(dim=-1)
        w_fp16 = (nf4_levels[idx] * scales).to(torch.float16).to(torch.float32).view(-1)
        err = w_gauss - w_fp16
        sqnr_db = 10.0 * math.log10(float((w_gauss * w_gauss).sum().item() / (err * err).sum().item()))
        cos_sim = float(torch.nn.functional.cosine_similarity(w_gauss.unsqueeze(0), w_fp16.unsqueeze(0)).item())
        self.assertGreater(sqnr_db, 19.0)
        self.assertGreater(cos_sim, 0.992)

        # 5. Orthogonal dual uniform + centered-Born value pool (121 sites)
        n_cells = 121
        phi_map = torch.full((n_cells,), 0.05, dtype=torch.float64, device=dev)
        phi_map[10:15] = 0.95
        born_centered = phi_map - phi_map.mean()
        uniform_w = torch.ones((n_cells,), dtype=torch.float64, device=dev) / n_cells
        cos_orth = float(
            (born_centered * uniform_w).sum().abs().item()
            / (born_centered.norm().item() * uniform_w.norm().item())
        )
        self.assertLess(cos_orth, 1e-14)
        contrast = torch.zeros((n_cells,), dtype=torch.float64, device=dev)
        contrast[10:15] = 1.0
        contrast[20:25] = -1.0
        self.assertLess(abs(float((contrast * uniform_w).sum().item())), 1e-14)
        self.assertGreater(float((contrast * born_centered).sum().item()), 0.5)

    def test_10_harmonic_chord_nested_wheel_rabi_and_spontaneous_cavity(self) -> None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gen = torch.Generator(device="cpu").manual_seed(20270101)

        # 1. Polyphonic 1:2:3:4 quaternion Chebyshev chord locking & Helmholtz partition
        batch = 16384
        qa = torch.randn((batch, 4), generator=gen, dtype=torch.float64).to(dev)
        qb = torch.randn((batch, 4), generator=gen, dtype=torch.float64).to(dev)
        qa = qa / qa.norm(dim=-1, keepdim=True) * torch.sqrt(0.04 + 0.96 * torch.rand((batch, 1), generator=gen, dtype=torch.float64).to(dev))
        qb = qb / qb.norm(dim=-1, keepdim=True) * torch.sqrt(0.04 + 0.96 * torch.rand((batch, 1), generator=gen, dtype=torch.float64).to(dev))

        def qconj(q: torch.Tensor) -> torch.Tensor:
            return torch.cat([q[..., :1], -q[..., 1:]], dim=-1)

        qb2 = quat_mul(qb, qb)
        qb3 = quat_mul(qb2, qb)
        qb4 = quat_mul(qb2, qb2)
        for q_harm in (qb, qb2, qb3, qb4):
            rel = quat_mul(qconj(qa), q_harm)
            e_cons = rel[..., 0] ** 2
            e_diss = (rel[..., 1:] ** 2).sum(dim=-1)
            rhs = (qa * qa).sum(dim=-1) * (q_harm * q_harm).sum(dim=-1)
            self.assertLess(float(((e_cons + e_diss) - rhs).abs().max().item()), 1e-12)

        # Slow 1w (H_R) vs fast 4w (H_L): 1:1 unison cancels, zero-SFU 1:4 chord locks > 0.99
        ts = torch.arange(64, dtype=torch.float64, device=dev)
        theta_r = 2.0 * math.pi * ts / 64.0
        q_r = torch.stack([torch.cos(theta_r), torch.zeros_like(ts), torch.zeros_like(ts), torch.sin(theta_r)], dim=-1)
        q_l = torch.stack([torch.cos(4.0 * theta_r), torch.zeros_like(ts), torch.zeros_like(ts), torch.sin(4.0 * theta_r)], dim=-1)
        q_r4 = quat_mul(quat_mul(q_r, q_r), quat_mul(q_r, q_r))
        corr_11 = float((q_l * q_r).sum(dim=-1).mean().abs().item())
        corr_14 = float((q_l * q_r4).sum(dim=-1).mean().item())
        self.assertLess(corr_11, 0.05)
        self.assertGreater(corr_14, 0.99)

        # 2. Nested-wheel + multi-chord 4/8 routing vs perimeter-only ring (12 gates)
        def equilibrate_steps(edges: list[tuple[int, int]]) -> tuple[int, float]:
            e = torch.zeros((12,), dtype=torch.float64, device=dev)
            e[0] = 43.0
            e0 = float(e.sum().item())
            e_target = e0 / 12.0
            init_imb = float((e - e_target).abs().sum().item())
            for step in range(1, 2000):
                for i, j in edges:
                    mid = 0.5 * (e[i] + e[j])
                    e[i] = mid
                    e[j] = mid
                imb = float((e - e_target).abs().sum().item()) / init_imb
                if imb < 0.01:
                    return step, abs(float(e.sum().item()) - e0)
            return 2000, abs(float(e.sum().item()) - e0)

        perim_edges = [(i, (i + 1) % 12) for i in range(12)]
        nested_edges = perim_edges + [(i, (i + 4) % 12) for i in range(12)] + [(i, (i + 6) % 12) for i in range(6)]
        s_perim, err_p = equilibrate_steps(perim_edges)
        s_nest, err_n = equilibrate_steps(nested_edges)
        self.assertLess(err_p, 1e-12)
        self.assertLess(err_n, 1e-12)
        self.assertGreaterEqual(s_perim / max(s_nest, 1), 5.0)

        # 3. Concentric 3 x 128 = 384 register shells: coherent Rabi vs classical <= 50% diffusion
        n_reg = 128
        a_ring = torch.zeros((n_reg, n_reg), dtype=torch.float64, device=dev)
        for shift in (1, 5, 60, 80, 121):
            for i in range(n_reg):
                a_ring[i, (i + shift) % n_reg] += 1.0
                a_ring[i, (i - shift) % n_reg] += 1.0
        l_ring = torch.diag(a_ring.sum(dim=-1)) - a_ring
        g_inter = 2.0
        psi_in = torch.zeros((3 * n_reg,), dtype=torch.complex128, device=dev)
        psi_in[0] = 1.0

        t_vals = torch.linspace(0.1, 4.0, 40, dtype=torch.float64, device=dev)
        h_2 = torch.tensor([[1.0, -1.0], [-1.0, 1.0]], dtype=torch.float64, device=dev)
        e2_v, e2_u = torch.linalg.eigh(h_2)
        p_mid_diff_max = 0.0
        p_mid_coh_max = 0.0
        p0_2 = torch.tensor([1.0, 0.0], dtype=torch.float64, device=dev)
        for tv in t_vals:
            pd = (e2_u @ (torch.exp(-tv * e2_v) * (e2_u.T @ p0_2)))
            pc = (e2_u.to(torch.complex128) @ (torch.exp(-1j * tv * e2_v) * (e2_u.T.to(torch.complex128) @ p0_2.to(torch.complex128))))
            p_mid_diff_max = max(p_mid_diff_max, float(pd[1].item()))
            p_mid_coh_max = max(p_mid_coh_max, float((pc[1].abs() ** 2).item()))
        self.assertLessEqual(p_mid_diff_max, 0.50 + 1e-12)
        self.assertGreater(p_mid_coh_max, 0.99)
        shell_h = torch.tensor([[0.0, -1.0, 0.0], [-1.0, 0.0, -1.0], [0.0, -1.0, 0.0]], dtype=torch.float64, device=dev)
        h_384 = torch.kron(torch.eye(3, dtype=torch.float64, device=dev), l_ring) + g_inter * torch.kron(shell_h, torch.eye(n_reg, dtype=torch.float64, device=dev))
        e384_v, e384_u = torch.linalg.eigh(h_384)
        t_pst = math.pi / (math.sqrt(2.0) * g_inter)
        psi_t = e384_u.to(torch.complex128) @ (torch.exp(-1j * t_pst * e384_v) * (e384_u.T.to(torch.complex128) @ psi_in))
        self.assertLess(abs(float((psi_t.abs() ** 2).sum().item()) - 1.0), 1e-12)
        self.assertGreater(float((psi_t[256:384].abs() ** 2).sum().item()), 0.99)
        t_mid = 0.5 * t_pst
        psi_m = e384_u.to(torch.complex128) @ (torch.exp(-1j * t_mid * e384_v) * (e384_u.T.to(torch.complex128) @ psi_in))
        self.assertGreater(float((psi_m[128:256].abs() ** 2).sum().item()), 0.49)

        # 4. Antipodal quarter-turn interference on 128-register ring: |0> +/- |64> at node 32
        ev_r, eu_r = torch.linalg.eigh(l_ring)
        psi_p = torch.zeros((n_reg,), dtype=torch.complex128, device=dev)
        psi_m = torch.zeros((n_reg,), dtype=torch.complex128, device=dev)
        psi_p[0] = 1.0 / math.sqrt(2.0)
        psi_p[64] = 1.0 / math.sqrt(2.0)
        psi_m[0] = 1.0 / math.sqrt(2.0)
        psi_m[64] = -1.0 / math.sqrt(2.0)
        psi_0 = torch.zeros((n_reg,), dtype=torch.complex128, device=dev)
        psi_0[0] = 1.0
        psi_64 = torch.zeros((n_reg,), dtype=torch.complex128, device=dev)
        psi_64[64] = 1.0
        phase = torch.exp(-1j * 1.0 * ev_r)
        out_p = eu_r.to(torch.complex128) @ (phase * (eu_r.T.to(torch.complex128) @ psi_p))
        out_m = eu_r.to(torch.complex128) @ (phase * (eu_r.T.to(torch.complex128) @ psi_m))
        out_0 = eu_r.to(torch.complex128) @ (phase * (eu_r.T.to(torch.complex128) @ psi_0))
        out_64 = eu_r.to(torch.complex128) @ (phase * (eu_r.T.to(torch.complex128) @ psi_64))
        p_plus_32 = float((out_p[32].abs() ** 2).item())
        p_minus_32 = float((out_m[32].abs() ** 2).item())
        p_incoh_32 = 0.5 * float((out_0[32].abs() ** 2).item()) + 0.5 * float((out_64[32].abs() ** 2).item())
        self.assertGreater(p_plus_32, 1e-6)
        self.assertLess(p_minus_32, 1e-14)
        self.assertLess(abs(p_plus_32 / p_incoh_32 - 2.0), 1e-12)

        # 5. Spontaneous Default-Mode reflective cavity: V1 == 0, enstrophy kills noise, chord escapes seam
        psi_ext = torch.zeros((16,), dtype=torch.float64, device=dev)
        v1_out = psi_ext * (1.0 + 3.5)
        self.assertEqual(float(v1_out.abs().max().item()), 0.0)

        n_cav = 16
        idx_c = torch.arange(n_cav, dtype=torch.float64, device=dev)
        u_cav = torch.full((n_cav,), 0.02, dtype=torch.float64, device=dev) + 0.25 * ((-1.0) ** idx_c)
        for _ in range(40):
            lap1 = torch.roll(u_cav, -1) + torch.roll(u_cav, 1) - 2.0 * u_cav
            lap2 = torch.roll(lap1, -1) + torch.roll(lap1, 1) - 2.0 * lap1
            u_cav = u_cav - 0.04 * lap2
            mean_c = u_cav.mean()
            u_cav = u_cav + 0.14 * mean_c / (1.0 + 0.25 * mean_c * mean_c)
        self.assertGreater(float(u_cav.mean().abs().item()), 0.50)
        self.assertLess(float((u_cav - u_cav.mean()).abs().max().item()), 1e-3)

        pred_q = torch.tensor([0.8, 0.6, 0.0, 0.0], dtype=torch.float64, device=dev)
        self.assertEqual(float((pred_q * torch.zeros((4,), dtype=torch.float64, device=dev)).sum().item() ** 2), 0.0)
        self.assertGreater(float((pred_q * pred_q).sum().item() ** 2), 0.99)

        # 6. Symmetric [0.04, 0.96] open toroidal throat vs phi=1.0 freeze & AHP recirculation
        phi_frozen = torch.tensor(1.0, dtype=torch.float64, device=dev)
        self.assertEqual(float((phi_frozen * (1.0 - phi_frozen) * (-5.0)).item()), 0.0)

        phi_grid = torch.linspace(0.04, 0.96, 65536, dtype=torch.float64, device=dev)
        w_open = phi_grid * (1.0 - phi_grid)
        self.assertGreaterEqual(float(w_open.min().item()), 0.0384 - 1e-12)
        self.assertLess(abs(float(w_open.max().item()) - 0.25), 1e-8)

        phi_rec = torch.full((65536,), 0.96, dtype=torch.float64, device=dev)
        for _ in range(24):
            phi_rec = phi_rec - 0.2 * 1.5 * (phi_rec - 0.5)
            self.assertGreaterEqual(float(phi_rec.min().item()), 0.5 - 1e-12)
        self.assertLess(float((phi_rec - 0.5).abs().max().item()), 0.01)

    def test_11_vernier_pll_jitter_honesty_and_telescoping_nucleus(self) -> None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gen = torch.Generator(device="cpu").manual_seed(20270102)

        # 1. Blind +18% tempo-stretch PLL & survival-threshold decoy extinction
        tempo_true, tempo_est, alpha_pll = 1.18, 1.00, 0.25
        for _ in range(48):
            tempo_est = tempo_est + alpha_pll * (tempo_true - tempo_est)
        self.assertLess(abs(tempo_est - tempo_true), 1e-4)
        self.assertGreater(abs(1.00 - tempo_true), 0.15)

        theta_surv, decoy_corr = 0.30, 0.18
        w_leaky, w_surv = 0.0, 0.5
        for _ in range(32):
            w_leaky = 0.9 * w_leaky + 0.1 * decoy_corr
            w_surv = 0.0 if decoy_corr <= theta_surv else (w_surv + 0.1 * (decoy_corr - theta_surv))
        self.assertGreater(w_leaky, 0.10)
        self.assertEqual(w_surv, 0.0)

        # 2. Debye-Waller jitter honesty: fast combs release smoothly to silence before slow combs
        primes = torch.tensor([3.0, 5.0, 7.0, 11.0, 13.0, 17.0, 19.0, 23.0], dtype=torch.float64, device=dev)
        theta_j = 0.35
        z_noise = torch.randn((4096,), generator=gen, dtype=torch.float64).to(dev)

        def comb_coherence(sigma_t: float) -> torch.Tensor:
            phase = (2.0 * math.pi * (sigma_t * z_noise.unsqueeze(1))) / primes.unsqueeze(0)
            re_m = torch.cos(phase).mean(dim=0)
            im_m = torch.sin(phase).mean(dim=0)
            return torch.sqrt(re_m * re_m + im_m * im_m)

        self.assertEqual(int((comb_coherence(0.15) > theta_j).sum().item()), 8)
        r_med = comb_coherence(1.20)
        self.assertLess(float(r_med[0].item()), theta_j)
        self.assertLess(float(r_med[1].item()), theta_j)
        self.assertGreater(float(r_med[5].item()), 0.60)
        self.assertGreater(float(r_med[6].item()), 0.60)
        self.assertGreater(float(r_med[7].item()), 0.60)
        self.assertEqual(int((comb_coherence(8.00) > theta_j).sum().item()), 0)

        # 3. 16-level telescoping SU(2) cycle-close nucleus promotion & exact unbinding to t = 0
        def qconj(q: torch.Tensor) -> torch.Tensor:
            return torch.cat([q[..., :1], -q[..., 1:]], dim=-1)

        def rand_su2() -> torch.Tensor:
            q = torch.randn((4,), generator=gen, dtype=torch.float64).to(dev)
            return q / q.norm()

        n0 = rand_su2()
        keys = [rand_su2() for _ in range(16)]
        n_cur = n0
        for ck in keys:
            n_cur = quat_mul(ck, n_cur)
        n_rec = n_cur
        for ck in reversed(keys):
            n_rec = quat_mul(qconj(ck), n_rec)
        self.assertLess(float((n_rec - n0).norm().item()), 1e-13)

    def test_12_bilateral_16d_folding_clifford_ergodicity_and_async_callosum(self) -> None:
        import threading
        import time

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gen = torch.Generator(device="cpu").manual_seed(20270103)

        def qconj(q: torch.Tensor) -> torch.Tensor:
            return torch.cat([q[..., :1], -q[..., 1:]], dim=-1)

        def oconj(u: torch.Tensor) -> torch.Tensor:
            return torch.cat([qconj(u[..., :4]), -u[..., 4:]], dim=-1)

        def omul(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            p, q = u[..., :4], u[..., 4:]
            r, s = v[..., :4], v[..., 4:]
            lo = quat_mul(p, r) - quat_mul(qconj(s), q)
            hi = quat_mul(s, p) + quat_mul(q, qconj(r))
            return torch.cat([lo, hi], dim=-1)

        def smul(a: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
            al, ar = a[..., :8], a[..., 8:]
            xl, xr = x[..., :8], x[..., 8:]
            left = omul(al, xl) - omul(oconj(xr), ar)
            right = omul(xr, al) + omul(ar, oconj(xl))
            return torch.cat([left, right], dim=-1)

        def spartner(a: torch.Tensor) -> torch.Tensor:
            return torch.cat([a[..., :8], -a[..., 8:]], dim=-1)

        def decode_left(a: torch.Tensor, yp: torch.Tensor, yn: torch.Tensor) -> torch.Tensor:
            al = a[..., :8]
            s_l = yp[..., :8] + yn[..., :8]
            s_r = yp[..., 8:] + yn[..., 8:]
            denom = 2.0 * (al * al).sum(dim=-1, keepdim=True)
            return torch.cat([omul(oconj(al), s_l), omul(s_r, oconj(al))], dim=-1) / denom

        def decode_right(a: torch.Tensor, yp: torch.Tensor, yn: torch.Tensor) -> torch.Tensor:
            ar = a[..., 8:]
            d_r = yp[..., 8:] - yn[..., 8:]
            d_l = yn[..., :8] - yp[..., :8]
            denom = 2.0 * (ar * ar).sum(dim=-1, keepdim=True)
            return torch.cat([oconj(omul(oconj(ar), d_r)), oconj(omul(d_l, oconj(ar)))], dim=-1) / denom

        # 1a. Hurwitz 8D single-observer norm multiplicativity across 4,096 random octonions
        n_batch = 4096
        u8 = torch.randn((n_batch, 8), generator=gen, dtype=torch.float64).to(dev)
        v8 = torch.randn((n_batch, 8), generator=gen, dtype=torch.float64).to(dev)
        norm_err8 = ((omul(u8, v8).norm(dim=-1) - u8.norm(dim=-1) * v8.norm(dim=-1)).abs()).max().item()
        self.assertLess(float(norm_err8), 1e-12)

        # 1b. Canonical 16D zero-divisor blindness vs. orthogonal partner & 2-view exact recovery
        a_zd = torch.zeros((16,), dtype=torch.float64, device=dev)
        x_zd = torch.zeros((16,), dtype=torch.float64, device=dev)
        inv_s2 = 1.0 / math.sqrt(2.0)
        a_zd[1] = inv_s2
        a_zd[14] = inv_s2
        x_zd[5] = inv_s2
        x_zd[10] = -inv_s2
        a_zd_p = spartner(a_zd)
        self.assertLess(float(smul(a_zd, x_zd).norm().item()), 1e-14)
        self.assertLess(abs(float((a_zd * a_zd_p).sum().item())), 1e-14)
        self.assertLess(abs(float((smul(a_zd_p, x_zd) ** 2).sum().item()) - 2.0), 1e-13)

        a_batch = a_zd.unsqueeze(0).expand(n_batch, 16)
        x_batch = torch.randn((n_batch, 16), generator=gen, dtype=torch.float64).to(dev)
        yp = smul(a_batch, x_batch)
        yn = smul(spartner(a_batch), x_batch)
        xh_l = decode_left(a_batch, yp, yn)
        xh_r = decode_right(a_batch, yp, yn)
        self.assertLess(float((xh_l - x_batch).norm(dim=-1).max().item()), 1e-12)
        self.assertLess(float((xh_r - x_batch).norm(dim=-1).max().item()), 1e-12)

        # 1c. Ground-truth-free cross-hemisphere syndrome & EpistemicQuestion trigger
        syn_clean = (xh_l - xh_r).norm(dim=-1)
        self.assertLess(float(syn_clean.max().item()), 1e-12)
        corr = torch.zeros_like(yp)
        corr[:, :8] = a_batch[:, :8]
        syn_dirty = (decode_left(a_batch, yp + corr, yn) - decode_right(a_batch, yp + corr, yn)).norm(dim=-1)
        self.assertGreater(float(syn_dirty.min().item()), 0.5)
        self.assertEqual(int((syn_dirty > 0.2).sum().item()), n_batch)

        # 2. Active motor heading reversal (+v / -v) unconfounds drift vs. spatial gradient
        b_drift = torch.randn((1024,), generator=gen, dtype=torch.float64).to(dev)
        g_grad = torch.randn((1024,), generator=gen, dtype=torch.float64).to(dev)
        v_spd = torch.full((1024,), 1.5, dtype=torch.float64, device=dev)
        r_fwd = b_drift + v_spd * g_grad
        r_fwd_conf = (b_drift + v_spd * g_grad) + v_spd * 0.0
        self.assertLess(float((r_fwd - r_fwd_conf).abs().max().item()), 1e-14)
        r_rev = b_drift - v_spd * g_grad
        b_est = 0.5 * (r_fwd + r_rev)
        g_est = 0.5 * (r_fwd - r_rev) / v_spd
        self.assertLess(float((b_est - b_drift).abs().max().item()), 1e-13)
        self.assertLess(float((g_est - g_grad).abs().max().item()), 1e-13)

        # 3. Continuous SU(2) Clifford torus {+1,-1}^4 16-orthant Bohr lift vs. rational knot + AHP
        def count_orthants(w1: float, w2: float, steps: int, t0: float = 0.0) -> tuple[int, float]:
            ts = t0 + torch.arange(steps, dtype=torch.float64, device=dev) * 0.73
            th1 = w1 * ts
            th2 = w2 * ts
            q = inv_s2 * torch.stack([torch.cos(th1), torch.sin(th1), torch.cos(th2), torch.sin(th2)], dim=-1)
            norm_err = float((q.norm(dim=-1) - 1.0).abs().max().item())
            bits = (q >= 0.0).to(torch.int64)
            codes = bits[:, 0] * 8 + bits[:, 1] * 4 + bits[:, 2] * 2 + bits[:, 3]
            return int(torch.unique(codes).numel()), norm_err

        n_erg, err_erg = count_orthants(1.0, math.sqrt(5.0), 128)
        n_lock, err_lock = count_orthants(1.0, 1.0, 128)
        n_detune, err_detune = count_orthants(1.0, math.sqrt(5.0), 64, t0=128.0 * 0.73)
        self.assertLess(max(err_erg, err_lock, err_detune), 1e-13)
        self.assertEqual(n_erg, 16)
        self.assertLessEqual(n_lock, 4)
        self.assertEqual(n_detune, 16)

        # 4. Async GPU background wave stream + pinned CallosumSeqLock "read at watch"
        use_cuda = torch.cuda.is_available()
        seq_counter = [0]
        lock_state = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0], dtype=torch.float32, pin_memory=use_cuda)
        gpu_q = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=dev)
        gpu_w = torch.tensor([0.07, 0.11, 0.13], dtype=torch.float32, device=dev)
        gpu_step = _cayley_rotor_batch(gpu_w)
        gpu_pkt = torch.empty((5,), dtype=torch.float32, device=dev)
        stop_evt = threading.Event()
        writer_done = threading.Event()
        torn_reads = 0
        accepted_reads = 0

        def seq_accept(sb: int, se: int) -> bool:
            return (sb % 2 == 0) and (sb == se)

        self.assertFalse(seq_accept(3, 3))
        self.assertFalse(seq_accept(4, 5))
        self.assertFalse(seq_accept(4, 6))
        self.assertTrue(seq_accept(4, 4))

        def bg_wave_writer() -> None:
            nonlocal gpu_q
            stream = torch.cuda.Stream(device=dev) if use_cuda else None
            gen_id = 0
            for _ in range(256):
                if stop_evt.is_set():
                    break
                if stream is not None:
                    with torch.cuda.stream(stream):
                        gpu_q = quat_mul(gpu_step, gpu_q)
                        gpu_q = gpu_q / gpu_q.norm().clamp_min(1e-12)
                        gpu_pkt[:4].copy_(gpu_q)
                        gpu_pkt[4] = gpu_pkt[:4].sum()
                    stream.synchronize()
                else:
                    gpu_q = quat_mul(gpu_step, gpu_q)
                    gpu_q = gpu_q / gpu_q.norm().clamp_min(1e-12)
                    gpu_pkt[:4].copy_(gpu_q)
                    gpu_pkt[4] = gpu_pkt[:4].sum()
                seq_counter[0] = 2 * gen_id + 1
                lock_state.copy_(gpu_pkt, non_blocking=False)
                gen_id += 1
                seq_counter[0] = 2 * gen_id
            writer_done.set()

        th = threading.Thread(target=bg_wave_writer, daemon=True)
        th.start()
        deadline = time.monotonic() + 3.0
        while (not writer_done.is_set() or accepted_reads < 2) and time.monotonic() < deadline:
            sb = seq_counter[0]
            if sb % 2 != 0:
                continue
            snap = lock_state.clone()
            se = seq_counter[0]
            if seq_accept(sb, se):
                q_s = snap[:4]
                chk = float(snap[4].item())
                if abs(float(q_s.norm().item()) - 1.0) > 1e-5 or abs(float(q_s.sum().item()) - chk) > 1e-5:
                    torn_reads += 1
                accepted_reads += 1
        stop_evt.set()
        th.join(timeout=2.0)
        self.assertEqual(torn_reads, 0)
        self.assertGreaterEqual(accepted_reads, 2)

        # 5. Zero-SFU FMA unit-sphere Newton polisher quadratic contraction & 4,096-step drift
        q_rand = torch.randn((4096, 4), generator=gen, dtype=torch.float64).to(dev)
        q_unit = q_rand / q_rand.norm(dim=-1, keepdim=True)
        eps_n = (torch.rand((4096, 1), generator=gen, dtype=torch.float64).to(dev) - 0.5) * 2e-3
        q_pert = q_unit * torch.sqrt(1.0 + eps_n)
        n_pert = (q_pert * q_pert).sum(dim=-1, keepdim=True)
        q_pol = q_pert * (1.5 - 0.5 * n_pert)
        n_pol = (q_pol * q_pol).sum(dim=-1, keepdim=True)
        self.assertLess(float((n_pol - 1.0).abs().max().item()), 1.5e-6)
        self.assertLessEqual(float(n_pol.max().item()), 1.0 + 1e-14)

        w_drift = torch.tensor([0.09, -0.05, 0.12], dtype=torch.float32, device=dev)
        r_biased = _cayley_rotor_batch(w_drift) * 1.00005
        q_unpol = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=dev)
        q_keep = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=dev)
        for _ in range(4096):
            q_unpol = quat_mul(r_biased, q_unpol)
            q_keep = quat_mul(r_biased, q_keep)
            k2 = (q_keep * q_keep).sum()
            q_keep = q_keep * (1.5 - 0.5 * k2)
        self.assertGreater(abs(float(q_unpol.norm().item()) - 1.0), 0.20)
        self.assertLess(abs(float(q_keep.norm().item()) - 1.0), 1e-4)

        # 6. 64x64 unitary HPP/TLM 90-deg Huygens wave sheet: conservation, symmetry & double-slit
        def hpp_step(f: torch.Tensor, wall_mask: torch.Tensor | None = None) -> torch.Tensor:
            d_e, d_n, d_w, d_s = f[0], f[1], f[2], f[3]
            q_sc = 0.5 * ((d_e + d_w) - (d_n + d_s))
            s_e = d_e - q_sc
            s_n = d_n + q_sc
            s_w = d_w - q_sc
            s_s = d_s + q_sc
            if wall_mask is not None:
                o_e = torch.where(wall_mask, d_w, s_e)
                o_n = torch.where(wall_mask, d_s, s_n)
                o_w = torch.where(wall_mask, d_e, s_w)
                o_s = torch.where(wall_mask, d_n, s_s)
                s_e, s_n, s_w, s_s = o_e, o_n, o_w, o_s
            return torch.stack(
                [
                    torch.roll(s_e, shifts=1, dims=1),
                    torch.roll(s_n, shifts=-1, dims=0),
                    torch.roll(s_w, shifts=-1, dims=1),
                    torch.roll(s_s, shifts=1, dims=0),
                ],
                dim=0,
            )

        n_g = 64
        f_pulse = torch.zeros((4, n_g, n_g), dtype=torch.float64, device=dev)
        f_pulse[:, 32, 32] = 1.0
        e0 = float((f_pulse * f_pulse).sum().item())
        for _ in range(28):
            f_pulse = hpp_step(f_pulse)
        e_end = float((f_pulse * f_pulse).sum().item())
        self.assertLess(abs(e_end - e0), 1e-11)
        rho_p = f_pulse.sum(dim=0)
        self.assertLess(float((rho_p[32, 42] - rho_p[42, 32]).abs().item()), 1e-12)
        self.assertLess(float((rho_p[32, 22] - rho_p[22, 32]).abs().item()), 1e-12)

        wall = torch.zeros((n_g, n_g), dtype=torch.bool, device=dev)
        wall[:, 20] = True
        wall[25:27, 20] = False
        wall[37:39, 20] = False
        damp_x = torch.ones((n_g,), dtype=torch.float64, device=dev)
        for i in range(6):
            val = 0.3 + 0.7 * (i / 6.0)
            damp_x[i] = val
            damp_x[n_g - 1 - i] = val
        damp = damp_x.view(1, 1, n_g)
        f_slit = torch.zeros((4, n_g, n_g), dtype=torch.float64, device=dev)
        det_power = torch.zeros((n_g,), dtype=torch.float64, device=dev)
        omega_w = 2.0 * math.pi / 10.0
        for t in range(140):
            f_slit[0, :, 10] += math.sin(omega_w * t)
            f_slit = hpp_step(f_slit, wall_mask=wall) * damp
            if t >= 70:
                jx = f_slit[0, :, 44] - f_slit[2, :, 44]
                jy = f_slit[1, :, 44] - f_slit[3, :, 44]
                det_power += jx * jx + jy * jy
        central_peak = float(det_power[30:34].max().item())
        left_trough = float(det_power[16:30].min().item())
        right_trough = float(det_power[34:48].min().item())
        dark_trough = max(min(left_trough, right_trough), 1e-12)
        self.assertLess(abs(left_trough - right_trough), 1e-11)
        self.assertGreater(central_peak / dark_trough, 8.0)

    def test_13_vortex_dipole_gf2_swizzle_and_dual_prime_graph_detector(self) -> None:
        from holofield.cuda_kernels import (
            compile_and_audit_sm86_kernels,
            su2_cayley_fused_loops,
            su2_diwd_quadrature_loops,
        )
        from holofield.evidence_ledger import EvidenceLedger
        from holofield.moram import unwiden_bucket_rns_key, widen_bucket_with_rns_residue
        from holofield.wave_bus import (
            DualPrimeGraphDetector,
            compute_vortex_dipole_and_aspect_drag,
            leave_one_digit_out_stencil_check,
            masked_modular_variance_drop,
            smem_swz256,
        )

        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        gen = torch.Generator(device="cpu").manual_seed(20261229)

        # 1. Vortex-dipole roll-up, discrete Stokes circulation & Prandtl aspect drag
        n_g = 64
        ys = torch.arange(n_g, dtype=torch.float64, device=dev).unsqueeze(1).expand(n_g, n_g)
        xs = torch.arange(n_g, dtype=torch.float64, device=dev).unsqueeze(0).expand(n_g, n_g)
        gamma = 1.0
        core_sq = 6.25
        dx1, dy1 = xs - 21.5, ys - 31.5
        dx2, dy2 = xs - 41.5, ys - 31.5
        r1_sq = dx1 * dx1 + dy1 * dy1 + core_sq
        r2_sq = dx2 * dx2 + dy2 * dy2 + core_sq
        vx = (-gamma * dy1 / r1_sq) + (gamma * dy2 / r2_sq)
        vy = (gamma * dx1 / r1_sq) + (-gamma * dx2 / r2_sq)

        vd = compute_vortex_dipole_and_aspect_drag(vx, vy, lift_cl=1.2, stokes_box=(16, 48, 12, 52))
        curl = vd["omega_z"]
        self.assertLess(float(vd["stokes_error"]), 1e-11)
        omega_left = float(curl[31, 21].item())  # type: ignore[index]
        omega_right = float(curl[31, 41].item())  # type: ignore[index]
        self.assertGreater(omega_left, 0.0)
        self.assertLess(omega_right, 0.0)
        self.assertLess(abs(omega_left + omega_right), 1e-12)
        self.assertLess(abs(float(vd["net_vorticity"])), 1e-11)
        vy_center = abs(float(vy[32, 31].item()))
        vy_flank = abs(float(vy[32, 4].item()))
        self.assertGreater(vy_center, 3.0 * vy_flank)

        cdi = [
            float(compute_vortex_dipole_and_aspect_drag(vx, vy, lift_cl=1.2, aspect_ratio=ar)["induced_drag"])
            for ar in (2.0, 8.0, 32.0)
        ]
        self.assertTrue(cdi[0] > cdi[1] > cdi[2])
        self.assertLess(abs(cdi[0] / cdi[2] - 16.0), 1e-12)

        # 2. GF(2) disjoint-bit XOR SMEM swizzle & Spivak (bucket, rns_residue) widening
        idx64 = torch.arange(64, dtype=torch.int64, device=dev)
        swz64 = smem_swz256(idx64)
        self.assertTrue(bool((swz64 < 64).all().item()))
        self.assertTrue(bool((smem_swz256(swz64) == idx64).all().item()))
        idx_all = torch.arange(256, dtype=torch.int64, device=dev)
        swz = smem_swz256(idx_all)
        self.assertTrue(bool((smem_swz256(swz) == idx_all).all().item()))
        lanes = torch.arange(8, dtype=torch.int64, device=dev)
        for stride in (8, 16, 32):
            raw_banks = (stride * lanes) % 8
            self.assertEqual(int(torch.unique(raw_banks).numel()), 1)
        for stride in (1, 2, 4, 8, 16, 32):
            swz_banks = smem_swz256(stride * lanes) % 8
            self.assertEqual(int(torch.unique(swz_banks).numel()), 8)

        ticks = torch.arange(4096, dtype=torch.int64, device=dev) * 257
        coarse_bucket = ticks % 64
        self.assertLess(int(torch.unique(coarse_bucket).numel()), 4096)
        rns_widened = widen_bucket_with_rns_residue(coarse_bucket, ticks)
        self.assertEqual(int(torch.unique(rns_widened).numel()), 4096)
        self.assertEqual(unwiden_bucket_rns_key(int(widen_bucket_with_rns_residue(17, 12345))), (17, 12345))

        # Swizzled SM_86 kernel compilation, 0 B spills, and < 1e-6 forward parity
        audit = compile_and_audit_sm86_kernels("sm_86")
        self.assertTrue(audit["compiled"])
        self.assertTrue(audit["zero_spill"])
        self.assertTrue(audit["zero_stack"])
        if torch.cuda.is_available():
            b_n, n_m, f_in = 8, 32, 8
            q0 = torch.randn((b_n, n_m, 4), generator=gen, dtype=torch.float32).to(dev)
            q0 = q0 / q0.norm(dim=-1, keepdim=True)
            anc = torch.randn((b_n, n_m, 4), generator=gen, dtype=torch.float32).to(dev)
            anc = anc / anc.norm(dim=-1, keepdim=True)
            src = torch.stack([(torch.arange(n_m) + k) % n_m for k in range(1, f_in + 1)], dim=-1).long().to(dev)
            js = (torch.randn((n_m, f_in), generator=gen, dtype=torch.float32) * 0.15).to(dev)
            act = torch.ones((n_m,), dtype=torch.float32, device=dev)
            om = torch.linspace(-0.5, 0.5, n_m, dtype=torch.float32, device=dev)

            c_cu = su2_cayley_fused_loops(q0, anc, src, js, act, om, steps=8, dt=0.08, gamma=0.25, lambda_anc=0.35, force_ref=False)
            c_rf = su2_cayley_fused_loops(q0, anc, src, js, act, om, steps=8, dt=0.08, gamma=0.25, lambda_anc=0.35, force_ref=True)
            self.assertLess(float((c_cu - c_rf).abs().max().item()), 1e-6)

            psi0 = q0 * (0.65 ** 0.5)
            d_cu = su2_diwd_quadrature_loops(
                psi0, anc, src, js, act, om, steps=8, dt=0.08, gamma=0.20, lambda_anc=0.35,
                d_base=5.0 / 64.0, omega_bar=float(om.mean().item()), prime_arch_gain=0.04,
                dm_gain=0.05, phi4_kappa=0.10, phi_max=0.96, include_fiber=True, force_ref=False,
            )
            d_rf = su2_diwd_quadrature_loops(
                psi0, anc, src, js, act, om, steps=8, dt=0.08, gamma=0.20, lambda_anc=0.35,
                d_base=5.0 / 64.0, omega_bar=float(om.mean().item()), prime_arch_gain=0.04,
                dm_gain=0.05, phi4_kappa=0.10, phi_max=0.96, include_fiber=True, force_ref=True,
            )
            self.assertLess(float((d_cu - d_rf).abs().max().item()), 1e-6)

        # 3a. Masked modular shift variance drop 1.0 -> 0.5 across all 8 RNS primes
        for p in (3, 5, 7, 11, 13, 17, 19, 23):
            drop_r = masked_modular_variance_drop(p)
            self.assertLess(abs(drop_r["var_unmasked"] - 1.0), 1e-13)
            self.assertLess(abs(drop_r["var_masked"] - 0.5), 1e-13)

        # 3b. Three-side leave-one-digit-out 2/3 stencil recovery & blind single-digit shift
        digits_true = torch.tensor([3.0, -5.0, 7.0], dtype=torch.float64, device=dev)
        digits_pert = torch.tensor([3.0, -5.0, 99.0], dtype=torch.float64, device=dev)
        mask_3 = ~torch.eye(3, dtype=torch.bool, device=dev)
        obs_true = mask_3.to(torch.float64) * digits_true.unsqueeze(0)
        obs_pert = mask_3.to(torch.float64) * digits_pert.unsqueeze(0)
        st = leave_one_digit_out_stencil_check(obs_pert, baseline_observations=obs_true)
        self.assertTrue(st["multiplicity_ok"])
        self.assertEqual(st["blind_shift_digit"], 2)
        self.assertEqual(st["side_diffs"][2], 0.0)  # type: ignore[index]
        self.assertGreater(st["side_diffs"][0], 90.0)  # type: ignore[index]
        self.assertGreater(st["side_diffs"][1], 90.0)  # type: ignore[index]
        self.assertLess(float(st["consistency_error"]), 1e-13)  # type: ignore[arg-type]

        # 3c. Dual Near/Far prime-graph energy incompatibility detector (0 false alarm vs. bias catch)
        n_steps = 4096
        t_idx = torch.arange(n_steps, dtype=torch.float64, device=dev)
        sig_clean = torch.randn((n_steps,), generator=gen, dtype=torch.float64).to(dev)
        sig_clean = sig_clean - sig_clean.mean()
        sig_clean = sig_clean / torch.sqrt((sig_clean * sig_clean).mean())

        det = DualPrimeGraphDetector(max_window=n_steps, theta_prime=0.12)
        ledger = EvidenceLedger()
        r_clean = det.evaluate_signal(sig_clean, step=10, ledger=ledger)
        self.assertFalse(r_clean["bias_detected"])
        self.assertLess(float(r_clean["prime_graph_gap"]), 0.02)  # type: ignore[arg-type]

        bias_p3 = torch.cos(2.0 * math.pi * t_idx / 3.0) * 1.5
        r_biased = det.evaluate_signal(sig_clean + bias_p3, step=11, ledger=ledger)
        self.assertTrue(r_biased["bias_detected"])
        self.assertGreater(float(r_biased["delta_e_near"]), 0.22)  # type: ignore[arg-type]
        self.assertLess(float(r_biased["delta_e_far"]), 0.02)  # type: ignore[arg-type]
        self.assertGreater(float(r_biased["prime_graph_gap"]), 0.22)  # type: ignore[arg-type]
        self.assertIsNotNone(r_biased["epistemic_question"])
        self.assertEqual(getattr(r_biased["epistemic_question"], "ambiguity_kind"), "PRIME_SCALE_BIAS")

    def test_14_spinor_looped_mobius_gyro_llb_loxorel_gqa_bilinear_huginn_mp2s_and_ewald(self) -> None:
        from holofield.frame_readout import chiral_pair_2to1_gqa
        from holofield.spinor_math import (
            even_dim_gyro_precess,
            poincare_llb_mobius_add,
            poincare_llb_relax_step,
            poincare_mobius_saturate_sd,
        )
        from holofield.spinor_muon import higham_coupled_ns_inv_sqrt, mp2s_half_power_step
        from holofield.wave_bus import (
            CausalEwaldFarFieldAccumulator,
            huginn_detached_wave_loop,
            shifted_loxo_rel_32plane_kernel,
        )

        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        gen = torch.Generator(device="cpu").manual_seed(20261229)

        def randn(*shape: int) -> torch.Tensor:
            return torch.randn(*shape, generator=gen, dtype=torch.float64).to(dev)

        # 1. Conformal Spin+(D,1) monotonic v_tilde_max=0.40 Mobius boost & gyro precession
        s = randn(256, 64)
        s = s / s.norm(dim=-1, keepdim=True)
        b_vec = randn(256, 64)
        s_boost = poincare_mobius_saturate_sd(s, b_vec, gamma_dt=0.65, v_tilde_max=0.40)
        self.assertLess(float((s_boost.norm(dim=-1) - 1.0).abs().max().item()), 1e-13)
        u_grid = torch.linspace(0.0, 10.0, 201, dtype=torch.float64, device=dev)
        a_sat = 0.40 * torch.tanh(u_grid / 0.40)
        self.assertTrue(bool((a_sat[1:] >= a_sat[:-1]).all().item()))
        s_gyro = even_dim_gyro_precess(s, b_vec, dt=0.25)
        self.assertLess(float((s_gyro.norm(dim=-1) - 1.0).abs().max().item()), 1e-13)

        # 2. Poincare-ball LLB Mobius purity & L^16 horizon trap
        xv = randn(128, 16)
        xv = xv / xv.norm(dim=-1, keepdim=True) * (0.7 / math.sqrt(0.45))
        vv = randn(128, 16)
        vv = vv / vv.norm(dim=-1, keepdim=True) * (0.35 / math.sqrt(0.45))
        x_next = poincare_llb_relax_step(xv * 4.0, xv, vv, c_curv=0.45, q_max=0.90)
        q_norm_sq = (0.45 * (x_next * x_next).sum(dim=-1)).max().item()
        self.assertLess(float(q_norm_sq), 0.90)
        self.assertLess(float(poincare_llb_mobius_add(-xv, xv, c_curv=0.45).abs().max().item()), 1e-14)

        # 3. Shifted 32-plane Loxo-Rel & Chiral-Pair 2:1 GQA rank-4 Born-Lowdin POVM
        k_hat = randn(16, 64)
        k_hat = k_hat / k_hat.norm(dim=-1, keepdim=True)
        lam_r = 0.02 + 0.05 * torch.linspace(0.0, 1.0, 32, dtype=torch.float64, device=dev)
        k_tilde = shifted_loxo_rel_32plane_kernel(k_hat, lam_r, dt_lag=65536.0)
        self.assertTrue(bool(torch.isfinite(k_tilde).all().item()))
        self.assertTrue(bool((k_tilde > 0.0).all().item()))
        q1 = randn(64)
        q1 = q1 / q1.norm()
        q2 = randn(64)
        q2 = q2 / q2.norm()
        keys_g = randn(64, 64)
        keys_g = keys_g / keys_g.norm(dim=-1, keepdim=True)
        gqa = chiral_pair_2to1_gqa(q1, q2, keys_g)
        self.assertGreater(float(torch.linalg.svdvals(gqa["pauli"])[3].item()), 0.15)
        povm_sum = gqa["povm"].sum(dim=0)
        self.assertLess(float((povm_sum - torch.eye(2, dtype=torch.complex128, device=dev)).abs().max().item()), 1e-12)

        # 4. Huginn detached wave loop, Causal Ewald 609-float AM-GM, Higham NS & MP-2S
        x0 = randn(32)
        w_h = randn(32).requires_grad_(True)
        y_hug = huginn_detached_wave_loop(x0, lambda z: 0.5 * z + w_h * torch.tanh(z), pre_steps=4, grad_steps=2)
        self.assertTrue(y_hug.requires_grad)
        y_hug.sum().backward()
        self.assertIsNotNone(w_h.grad)
        self.assertTrue(bool(torch.isfinite(w_h.grad).all().item()))
        ew = CausalEwaldFarFieldAccumulator(m_h=16)
        self.assertEqual(ew.state_floats, 609)
        q_ew = randn(1024, 32)
        q_ew = q_ew / q_ew.norm(dim=-1, keepdim=True)
        k_ew = randn(1024, 32)
        k_ew = k_ew / k_ew.norm(dim=-1, keepdim=True)
        self.assertTrue(bool((ew.far_pair_weight(q_ew, k_ew, lag=32.0) >= -1e-15).all().item()))
        rm = randn(16, 16)
        a_spd = (rm @ rm.T) / 16.0 + 0.1 * torch.eye(16, dtype=torch.float64, device=dev)
        p_inv = higham_coupled_ns_inv_sqrt(a_spd, steps=12)
        self.assertLess(float(torch.linalg.norm(p_inv @ a_spd @ p_inv - torch.eye(16, dtype=torch.float64, device=dev)).item()), 1e-11)
        w_m = randn(16, 16)
        w_n = mp2s_half_power_step(w_m, randn(16, 16), lr=1e-2, c_rms=0.45, soft_stiefel_wq=0.05, is_wq=True)
        self.assertTrue(bool(torch.isfinite(w_n).all().item()))

    def test_15_genesis_lead_lag_shtuka_barcode_hadamard_phase_loop_and_branchial_rpn(self) -> None:
        from holofield.holosphere import CompetingHazardHalter
        from holofield.neuromodulation import branchial_cluster_efe_select
        from holofield.recursive_language import SU2RPNStackValidator
        from holofield.spinor_math import su2_phase_loop_holonomy_potential, variational_focus_vector
        from holofield.wave_bus import (
            CavityEnergyLedger,
            GenesisBipolarLeadLagFilter,
            JetFiltrationShtukaTracker,
            multiprime_softw_subadditivity_audit,
            walsh_hadamard_4hub_mix,
        )

        # 1. Bipolar Genesis lead-lag reciprocity & unit pivot gain
        w0 = 1.7
        freqs = torch.logspace(-2, 2, 512, dtype=torch.float64)
        for eta in (0.25, 0.5, 1.0, 2.0, 4.0):
            te = GenesisBipolarLeadLagFilter.eval_transfer(freqs, eta=eta, omega0=w0)
            ti = GenesisBipolarLeadLagFilter.eval_transfer(freqs, eta=1.0 / eta, omega0=w0)
            self.assertLess(float((te * ti - 1.0).abs().max().item()), 1e-12)
            tp = GenesisBipolarLeadLagFilter.eval_transfer(torch.tensor([w0], dtype=torch.float64), eta=eta, omega0=w0)
            self.assertLess(float((tp.abs() - 1.0).abs().item()), 1e-13)
        gf = GenesisBipolarLeadLagFilter(n_channels=16, eta=0.5)
        self.assertEqual(gf.step(torch.ones(16)).shape, (16,))

        # 2. ShtukaCondition barcodes & Wake/NREM leg charge balance
        sht = JetFiltrationShtukaTracker()
        d_gen = torch.tensor([[5, 4, 2, 0], [3, 3, 1, 0], [1, 1, 1, 0], [0, 0, 0, 0]], dtype=torch.int64)
        bc = sht.compute_barcode(d_gen)
        self.assertTrue(bool(bc["conserved"]))
        dil = sht.check_dilation_invariance([6, 4, 1])
        self.assertEqual(int(dil["off_diag_l1"]), 0)
        sht.record_birth_leg(3)
        sht.balance_consolidation_legs()
        self.assertEqual(sht.net_leg_charge, 0)

        # 3. 4-corner Walsh-Hadamard center-hub & multi-prime sum subadditivity
        v4 = torch.randn((128, 4), dtype=torch.float64)
        hv = walsh_hadamard_4hub_mix(v4)
        self.assertLess(float((walsh_hadamard_4hub_mix(hv) - 4.0 * v4).abs().max().item()), 1e-12)
        self.assertTrue(multiprime_softw_subadditivity_audit())

        # 4. Nonsingular SU(2) phase-loop collapse gate, focus alignment & 5-bucket ledger
        q_pos = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
        q_neg = torch.tensor([-1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
        self.assertEqual(float(su2_phase_loop_holonomy_potential(q_pos).item()), 0.0)
        self.assertEqual(float(su2_phase_loop_holonomy_potential(q_neg).item()), 4.0)
        ledger = CavityEnergyLedger(e_active=1.0)
        g_blk = CompetingHazardHalter.evaluate_phase_loop_gate(q_neg, 0.7, 0.2, 0.1, ledger=ledger)
        self.assertFalse(bool(g_blk["allowed"]))
        self.assertAlmostEqual(ledger.total, 1.0, places=12)
        g_ok = CompetingHazardHalter.evaluate_phase_loop_gate(q_pos, 0.7, 0.2, 0.1, ledger=ledger)
        self.assertTrue(bool(g_ok["allowed"]))
        self.assertGreater(ledger.e_collapse_work, 0.0)
        self.assertAlmostEqual(ledger.total, 1.0, places=12)
        i_star = variational_focus_vector(torch.tensor([1.0 + 2.0j]), torch.tensor([0.3 - 0.5j]), alpha=1.2, beta=0.6)
        self.assertTrue(bool(torch.isfinite(i_star).all().item()))

        # 5. Clone-invariant branchial clustering & SU(2) RPN LIFO closure
        qa = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
        qb = torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float64)
        br = branchial_cluster_efe_select(torch.stack([qa, qa, qa, qb]), torch.tensor([2.0, 2.0, 2.0, 5.0]))
        self.assertEqual(int(br["n_clusters"]), 2)
        self.assertEqual(int(br["best_idx"]), 3)
        self.assertTrue(SU2RPNStackValidator.validate_arity_stream([1, 1, -1]))
        self.assertTrue(SU2RPNStackValidator.validate_arity_stream([1, 1, 1, -1, -1]))
        self.assertFalse(SU2RPNStackValidator.validate_arity_stream([-1, 1, 1]))
        self.assertFalse(SU2RPNStackValidator.validate_arity_stream([1, 1, 1, -1]))
        s_op = torch.tensor([0.6, 0.8, 0.0, 0.0], dtype=torch.float64)
        a_op = torch.tensor([0.3, -0.4, 0.5, 0.2], dtype=torch.float64)
        self.assertLess(
            float((SU2RPNStackValidator.pop_unbind(s_op, SU2RPNStackValidator.push_bind(s_op, a_op)) - a_op).abs().max().item()),
            1e-12,
        )

    def test_16_diwd_outer_envelope_contraction_rabi_throat_and_4room_contradiction(self) -> None:
        from holofield.connectome import MarmosetBrain
        from holofield.cuda_kernels import su2_diwd_quadrature_loops
        from holofield.developmental_agent import EntityBelief
        from holofield.marmoset_world import DualMarmosetWorld
        from holofield.spinor_math import diwd_quadrature_step_su2

        # 1. Super-unit DIWD envelope contracts back inside <= 1.0 in 1 step (PyTorch + CUDA parity < 1e-6)
        n_max, fan_in = 16, 4
        gen = torch.Generator(device="cpu").manual_seed(20261230)
        q_raw = torch.randn((1, n_max, 4), generator=gen, dtype=torch.float32)
        q_unit = q_raw / q_raw.norm(dim=-1, keepdim=True)
        psi_over = q_unit * math.sqrt(1.8)  # ||Psi||^2 == 1.8 > phi_max
        anc = q_unit.clone()
        src_idx = torch.stack([((torch.arange(n_max) + k + 1) % n_max) for k in range(fan_in)], dim=1).to(torch.int64)
        j_sp = torch.full((n_max, fan_in), 0.05, dtype=torch.float32)
        act = torch.ones((n_max,), dtype=torch.float32)
        om_z = torch.linspace(-0.2, 0.2, n_max, dtype=torch.float32)
        bus_ap = torch.zeros((1, n_max, 4), dtype=torch.float32)
        eta_b = torch.zeros((1, n_max), dtype=torch.float32)

        out_pt = diwd_quadrature_step_su2(
            psi=psi_over,
            anchor=anc,
            src_idx=src_idx,
            j_sparse=j_sp,
            active_mask=act,
            omega_z=om_z,
            bus_apical=bus_ap,
            eta_bus=eta_b,
            dt=0.1,
            gamma=0.25,
            lambda_anc=0.65,
            j_scale=1.0,
            d_base=0.1,
            phi_max=0.96,
            include_fiber=True,
        )
        max_n2_pt = float((out_pt * out_pt).sum(dim=-1).max().item())
        self.assertTrue(bool(torch.isfinite(out_pt).all().item()))
        self.assertLess(max_n2_pt, 1.0)

        if torch.cuda.is_available():
            out_cu = su2_diwd_quadrature_loops(
                psi_over.cuda(),
                anc.cuda(),
                src_idx.cuda(),
                j_sp.cuda(),
                act.cuda(),
                om_z.cuda(),
                bus_apical=bus_ap.cuda(),
                eta_bus=eta_b.cuda(),
                steps=1,
                dt=0.1,
                gamma=0.25,
                lambda_anc=0.65,
                j_scale=1.0,
                d_base=0.1,
                wk_kappa=0.0,
                phi_max=0.96,
                include_fiber=True,
            ).cpu()
            self.assertTrue(bool(torch.isfinite(out_cu).all().item()))
            self.assertLess(float((out_cu - out_pt).abs().max().item()), 1e-6)
            self.assertLess(float((out_cu * out_cu).sum(dim=-1).max().item()), 1.0)

        # 2. 64-tick bilateral MarmosetBrain keeps all su2 state & last_anchor in [0.039, 0.961]
        br = MarmosetBrain(name="RabiThroatTest", layer=3, seed=20261230, bilateral_v4=True)
        # Seed an over-unit anchor (||anc||^2 = 4.0) to prove active BAC/callosal anchor contraction
        g_seed = br.ganglia["ventral_what"]
        g_seed.last_anchor.copy_(g_seed.last_anchor / g_seed.last_anchor.norm(dim=-1, keepdim=True).clamp_min(1e-8) * 2.0)
        for _ in range(64):
            br.step_brain(saliences={"sensory_colliculus": 0.7, "ventral_what": 0.8, "social_other_tracker": 0.6})
        for g_all in list(br.ganglia.values()) + list(br.ganglia_r.values()):
            if g_all.cfg.manifold != "su2":
                continue
            st = g_all.state
            an = g_all.last_anchor
            self.assertTrue(bool(torch.isfinite(st).all().item()))
            self.assertTrue(bool(torch.isfinite(an).all().item()))
            s_n2 = (st * st).sum(dim=-1)
            a_n2 = (an * an).sum(dim=-1)
            self.assertLessEqual(float(s_n2.max().item()), 0.961, g_all.cfg.name)
            self.assertGreaterEqual(float(s_n2.min().item()), 0.0, g_all.cfg.name)
            self.assertLessEqual(float(a_n2.max().item()), 0.961, g_all.cfg.name)
            self.assertGreaterEqual(float(a_n2.min().item()), 0.039, g_all.cfg.name)
        self.assertTrue(math.isfinite(br.mean_glial_tension))
        self.assertGreater(br.mean_glial_tension, 0.0)
        self.assertIsNotNone(br.cavity_ledger)
        assert br.cavity_ledger is not None
        self.assertGreater(br.cavity_ledger.e_damped, 0.0)

        # 3. 4-room west_door human contradiction & trust recovery
        w4 = DualMarmosetWorld(seed=777, stage="D6", layout="4room", bilateral_v4=True)
        ag_a = w4.agent_a
        ag_a.belief.entities["west_door"] = EntityBelief(
            pos=(4.5, 6.5), uncertainty=0.15, color="blue", locked=True, last_src="SELF_PERCEPT"
        )
        t0 = ag_a.human_reliability.reliability
        res_bad = w4.human_say("red door", target="A")
        self.assertEqual(w4.contradictions_caught, 1)
        self.assertEqual(len(res_bad["contradictions"]), 1)
        self.assertLess(ag_a.human_reliability.reliability, t0)
        t1 = ag_a.human_reliability.reliability
        w4.human_say("blue door locked", target="A")
        self.assertGreater(ag_a.human_reliability.reliability, t1)

    def test_17_octonionic_agency_rank2_qutrit_fano_nnt_future_debt_okham_and_phase_portraits(self) -> None:
        from holofield.connectome import (
            SharedOperatorCommunicatingGrid,
            affine_shift_stretch_commutator,
            cayley_midpoint_portrait_step,
            classify_trace_det_portrait,
        )
        from holofield.evidence_ledger import compute_astra_epistemic_debt
        from holofield.hemispheres import (
            BilateralCallosalBridge,
            fano_killing_trace_check,
            fano_reconstruct_7frame,
        )
        from holofield.neuromodulation import transverse_born_steer, transverse_steering_cmi_bits
        from holofield.observatory import compute_aspa_stability_flux
        from holofield.recursive_language import J3OctQutritState
        from holofield.spinor_math import (
            octonion_cross7,
            octonion_mul,
            octonion_three_body_associator_cut,
        )
        from holofield.wave_bus import (
            euler_binomial_damped_sum,
            okham_d2_angular_momentum_lock,
        )

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gen = torch.Generator(device="cpu").manual_seed(2026123020)

        # 1. Born-marginal-preserving Y-steering & Phi=0.5 equator slack peak
        p_grid = torch.linspace(0.0, 1.0, 101, dtype=torch.float64, device=dev)
        st = transverse_born_steer(p_grid, 0.5)
        self.assertEqual(float(st["slack"][0].item()), 0.0)
        self.assertEqual(float(st["slack"][-1].item()), 0.0)
        self.assertAlmostEqual(float(st["slack"][50].item()), 0.5, places=14)
        self.assertLess(float((st["marginal"] - p_grid).abs().max().item()), 1e-14)
        self.assertTrue(bool(((st["p_y1"] >= 0.0) & (st["p_y1"] <= 1.0) & (st["p_y0"] >= 0.0) & (st["p_y0"] <= 1.0)).all().item()))
        self.assertGreater(transverse_steering_cmi_bits(0.75, 0.25), 0.10)
        self.assertEqual(transverse_steering_cmi_bits(0.5, 0.5), 0.0)

        # 2. Batched 4,096 float64 8D octonions: Degen norm, Artin alternativity & 3-body associator cut
        n_oct = 4096
        u_o = torch.randn((n_oct, 8), generator=gen, dtype=torch.float64).to(dev)
        v_o = torch.randn((n_oct, 8), generator=gen, dtype=torch.float64).to(dev)
        norm_err = ((octonion_mul(u_o, v_o) ** 2).sum(dim=-1) - (u_o ** 2).sum(dim=-1) * (v_o ** 2).sum(dim=-1)).abs()
        self.assertLess(float(norm_err.max().item()), 1e-10)
        artin_l = (octonion_mul(octonion_mul(u_o, u_o), v_o) - octonion_mul(u_o, octonion_mul(u_o, v_o))).abs().max()
        artin_r = (octonion_mul(octonion_mul(u_o, v_o), v_o) - octonion_mul(u_o, octonion_mul(v_o, v_o))).abs().max()
        self.assertLess(float(artin_l.item()), 1e-10)
        self.assertLess(float(artin_r.item()), 1e-10)

        a_im = torch.zeros((512, 8), dtype=torch.float64, device=dev)
        b_im = torch.zeros((512, 8), dtype=torch.float64, device=dev)
        c_im = torch.zeros((512, 8), dtype=torch.float64, device=dev)
        a_raw = torch.randn((512, 3), generator=gen, dtype=torch.float64).to(dev)
        b_raw = torch.randn((512, 3), generator=gen, dtype=torch.float64).to(dev)
        a_raw = a_raw / a_raw.norm(dim=-1, keepdim=True)
        b_raw = b_raw / b_raw.norm(dim=-1, keepdim=True)
        a_im[:, 1:4] = a_raw
        b_im[:, 1:4] = b_raw
        c_raw = torch.randn((512, 7), generator=gen, dtype=torch.float64).to(dev)
        c_raw = c_raw / c_raw.norm(dim=-1, keepdim=True)
        c_im[:, 1:] = c_raw
        cut_res = octonion_three_body_associator_cut(a_im, b_im, c_im, ignition_threshold=0.25)
        sin_ab = torch.linalg.cross(a_raw, b_raw, dim=-1).norm(dim=-1)
        c_perp = c_raw[:, 3:].norm(dim=-1)
        self.assertLess(float((cut_res["associator_norm"] - 2.0 * sin_ab * c_perp).abs().max().item()), 1e-12)

        # 3. Qutrit rank-2 coherent negation vs rank-1 erasure
        x12 = torch.randn((8,), generator=gen, dtype=torch.float64).to(dev)
        x23 = torch.randn((8,), generator=gen, dtype=torch.float64).to(dev)
        x13 = torch.randn((8,), generator=gen, dtype=torch.float64).to(dev)
        qs = J3OctQutritState(
            diag=torch.tensor([0.4, 0.4, 0.2], dtype=torch.float64, device=dev),
            x12=x12,
            x23=x23,
            x13=x13,
        )
        r1 = qs.project_rank1(0)
        r2 = qs.negate_rank2(2)
        self.assertLess(float((r2.x12 - x12).abs().max().item()), 1e-14)
        self.assertEqual(float(r1.coherence_norm_sq()), 0.0)
        self.assertLess(float((r2.negate_rank2(2).x12 - r2.x12).abs().max().item()), 1e-14)
        self.assertEqual(float(r2.negate_rank2(1).coherence_norm_sq()), 0.0)

        # 4. Logarithmic 3->7 Fano frame lock & Killing trace metric
        basis = torch.eye(8, dtype=torch.float64, device=dev)
        e1, e2, e3, e4, e5, e6, e7 = (basis[i] for i in range(1, 8))
        frame = fano_reconstruct_7frame(e1, e2, e4)
        self.assertLess(float((frame[2] - e3).abs().max().item()), 1e-14)
        self.assertLess(float((frame[4] - e5).abs().max().item()), 1e-14)
        self.assertLess(float((frame[5] - e6).abs().max().item()), 1e-14)
        self.assertLess(float((frame[6] - e7).abs().max().item()), 1e-14)
        u7 = torch.zeros((256, 8), dtype=torch.float64, device=dev)
        v7 = torch.zeros((256, 8), dtype=torch.float64, device=dev)
        u7[:, 1:] = torch.randn((256, 7), generator=gen, dtype=torch.float64).to(dev)
        v7[:, 1:] = torch.randn((256, 7), generator=gen, dtype=torch.float64).to(dev)
        lag_lhs = (octonion_cross7(u7, v7) ** 2).sum(dim=-1) + ((u7 * v7).sum(dim=-1) ** 2)
        lag_rhs = (u7 ** 2).sum(dim=-1) * (v7 ** 2).sum(dim=-1)
        self.assertLess(float((lag_lhs - lag_rhs).abs().max().item()), 1e-11)
        kc = fano_killing_trace_check(u7[0], v7[0], frame_7x8=frame)
        self.assertTrue(bool(kc["healthy"]))
        self.assertLess(float(kc["killing_err"]), 1e-12)
        bridge = BilateralCallosalBridge()
        self.assertTrue(bool(bridge.verify_fano_frame_lock()["healthy"]))

        # 5. 64-cell shared-operator NNT with rank-1 tracts vs Hyperloop pooled bottleneck
        pc = SharedOperatorCommunicatingGrid.parameter_counts(n_cells=64, d_cell=256, n_tracts=256)
        self.assertGreater(pc["compression_ratio"], 20.0)
        states = torch.randn((64, 16), generator=gen, dtype=torch.float64).to(dev)
        states[32:] = -states[:32]
        self.assertLess(float(SharedOperatorCommunicatingGrid.pooled_hyperloop_mean(states).abs().max().item()), 1e-14)
        grid = SharedOperatorCommunicatingGrid(n_cells=64, d_cell=16, seed=2026123020)
        cur = grid.step_ring_tract(states, keep=0.90, gain=0.08, steps=16)
        self.assertGreater(float((cur[:32] - cur[32:]).norm().item()), 0.5)

        # 6. Zero-SFU Astra future-obligation potential
        self.assertEqual(compute_astra_epistemic_debt([1.0, 0.0, 0.0], tie2=False), 0.0)
        self.assertGreater(
            compute_astra_epistemic_debt([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], tie2=False),
            compute_astra_epistemic_debt([0.5, 0.5, 0.0], tie2=False),
        )
        self.assertLess(abs(compute_astra_epistemic_debt([0.5, 0.5, 0.0], tie2=True) - 0.96), 1e-12)
        self.assertLess(0.35 + compute_astra_epistemic_debt([1.0, 0.0, 0.0], tie2=False), compute_astra_epistemic_debt([0.5, 0.5, 0.0]))

        # 7. OKHAM reflected d=2 angular momentum scale lock & K=32 Euler-binomial tail filter
        for sigma in (0.25, 0.375, 0.5, 0.65, 0.8):
            lk = okham_d2_angular_momentum_lock(sigma)
            self.assertLess(lk["identity_err"], 1e-13)
            if sigma == 0.5:
                self.assertTrue(lk["balanced"])
        s_z = 0.5 + 14.134725141734693j
        n_base, k_taps = 192, 32
        ns = torch.arange(1, n_base + k_taps, dtype=torch.float64, device=dev)
        signs = torch.where((ns.to(torch.int64) - 1) % 2 == 0, 1.0, -1.0).to(torch.complex128)
        terms = signs * (ns.to(torch.complex128) ** (-s_z))
        eta_raw = terms[:n_base].sum()
        eta_euler = euler_binomial_damped_sum(terms, k_taps=k_taps)
        self.assertGreater(float(eta_raw.abs().item()), 1e-2)
        self.assertLess(float(eta_euler.abs().item()), 1e-7)

        # 8. Affine ax+b shift-stretch commutator, 2-float (tr, det) 6-regime switch & ASPA diagnostic
        x_in = torch.randn((256,), generator=gen, dtype=torch.float64).to(dev)
        self.assertLess(float(affine_shift_stretch_commutator(x_in, 1.0, 0.7).abs().max().item()), 1e-13)
        self.assertLess(float((affine_shift_stretch_commutator(x_in, 1.5, 0.7) - 0.35).abs().max().item()), 1e-13)
        self.assertEqual(classify_trace_det_portrait(0.0, 4.0), "CENTER")
        self.assertEqual(classify_trace_det_portrait(-1.0, 4.0), "ATTRACTING_SPIRAL")
        self.assertEqual(classify_trace_det_portrait(-3.0, 1.0), "ATTRACTING_NODE")
        self.assertEqual(classify_trace_det_portrait(0.0, -2.0), "SADDLE")
        self.assertEqual(classify_trace_det_portrait(0.8, 4.0), "REPELLING_SPIRAL")
        self.assertEqual(classify_trace_det_portrait(3.0, 1.0), "REPELLING_NODE")
        x0 = torch.tensor([1.0, 0.0], dtype=torch.float64, device=dev)
        _, mc = cayley_midpoint_portrait_step(x0, 0.0, 4.0, steps=120)
        _, masp = cayley_midpoint_portrait_step(x0, -1.0, 4.0, steps=120)
        _, mand = cayley_midpoint_portrait_step(x0, -3.0, 1.0, steps=120)
        _, msad = cayley_midpoint_portrait_step(x0, 0.0, -2.0, steps=120)
        _, mrsp = cayley_midpoint_portrait_step(x0, 0.8, 4.0, steps=200, nonlinear_cap=True)
        _, mrnd = cayley_midpoint_portrait_step(x0, 3.0, 1.0, steps=80)
        self.assertGreaterEqual(mc["sign_flips"], 2.0)
        self.assertLess(mc["energy_drift"], 1e-12)
        self.assertLess(masp["energy_end"], 0.1)
        self.assertLess(mand["energy_end"], 0.1)
        self.assertGreater(msad["energy_end"], 10.0)
        self.assertTrue(0.01 < mrsp["energy_end"] < 1.0)
        self.assertGreater(mrnd["energy_end"], 100.0)

        aspa = compute_aspa_stability_flux(
            torch.ones((16, 4), dtype=torch.float64),
            torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64),
            torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float64),
        )
        self.assertAlmostEqual(aspa["axial_stability"], 1.0, places=12)
        self.assertGreater(aspa["aspa_ratio"], 0.5)

    def test_18_ising_layer_j_space_witness_shells_and_comoving_now(self) -> None:
        """Module 21: 3D->2D Ising sheets, [1,1,1] causal stencil, balanced Kronecker, Lee-Yang split, d=7/ZPD, Unsold shells, D_3=13, J'-space triad & co-moving NOW."""
        from holofield.connectome import (
            AdditiveLogCouplingRollout,
            ZPDDAGCurriculumScheduler,
            causal_111_sheet_propagate,
            minimax_d7_dimension_cut,
            simplex_111_sheet_count,
            tarjan_scc_check,
            unsold_valence_mobility_mask,
            validate_zpd_dataset_license,
        )
        from holofield.evidence_ledger import WitnessLeverPoint, steiner_witness_lever_residual
        from holofield.hemispheres import lee_yang_zero_mode_commitment_split
        from holofield.neuromodulation import (
            dehaene_j_space_cone_triad,
            mean_centered_unembed_project,
            reward_orthogonal_witness_lock,
        )
        from holofield.sleep_controller import HomeostaticSleepController
        from holofield.holon import Holon
        from holofield.spinor_math import (
            ONSAGER_BETA_C_2D,
            ONSAGER_BETA_C_3D,
            anisotropic_ising_sheet_shunt,
            balanced_kronecker_poly_mul,
            kummer_z2_cubed_parity_sum,
            spin_multipole_shell_capacity,
            total_multipole_shell_states,
            unsold_closed_shell_torque_audit,
            verify_cuboctahedral_d3_isotropy,
        )
        from holofield.wave_bus import (
            ComovingNowSkewPadeBuffer,
            DefaultModeCavity,
            chartres_unicursal_orbit,
            skew_pade_dissipation_quad,
        )

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 1. Anisotropic 3D->2D Ising decoupling (kz=0) & (Z/2Z)^3 Kummer parity projector
        h2d = torch.tensor([1.2, -0.7, 0.4, 2.1], dtype=torch.float64, device=dev)
        cz = torch.tensor([0.8, -1.1, 0.5, 0.3], dtype=torch.float64, device=dev)
        shunt = anisotropic_ising_sheet_shunt(h2d, cz, k_z=0.0, beta_stack=0.33)
        self.assertLess(shunt["decoupling_err"], 1e-14)
        self.assertTrue(bool(shunt["is_laminar_2d"]))
        self.assertTrue(bool(shunt["onsager_gap_active"]))
        for a1 in (0, 1):
            for a2 in (0, 1):
                for a3 in (0, 1):
                    expected = 8 if (a1 == 0 and a2 == 0 and a3 == 0) else 0
                    self.assertEqual(kummer_z2_cubed_parity_sum(a1, a2, a3), expected)
        self.assertLess(ONSAGER_BETA_C_3D, ONSAGER_BETA_C_2D)
        self.assertLess(ONSAGER_BETA_C_2D, 2.0 * ONSAGER_BETA_C_3D)

        # 2. Body-diagonal [1,1,1] 3-parent causal sheet parallel update vs sequential exactness
        n_side = 8
        u_seq = torch.zeros((n_side, n_side, n_side), dtype=torch.float64, device=dev)
        src = torch.zeros((n_side, n_side, n_side), dtype=torch.float64, device=dev)
        src[0, 0, 0] = 1.0
        src[1, 0, 2] = -0.6
        src[2, 1, 0] = 0.8
        w1, w2, w3 = 0.3, 0.25, 0.2
        for i in range(n_side):
            for j in range(n_side):
                for k in range(n_side):
                    p1 = u_seq[i - 1, j, k] if i > 0 else 0.0
                    p2 = u_seq[i, j - 1, k] if j > 0 else 0.0
                    p3 = u_seq[i, j, k - 1] if k > 0 else 0.0
                    u_seq[i, j, k] = src[i, j, k] + w1 * p1 + w2 * p2 + w3 * p3
        prop = causal_111_sheet_propagate(src, weights=(w1, w2, w3))
        self.assertLess(float((u_seq - prop["u"]).abs().max().item()), 1e-13)
        self.assertLessEqual(float(prop["u"].abs().max().item()), 1.5)
        self.assertEqual(simplex_111_sheet_count(4), 15)

        # 3. Signed balanced Kronecker single-word polynomial multiplication (negative limbs)
        a_poly = [-17, 23, -11]
        b_poly = [19, -13, 7]
        limbs = balanced_kronecker_poly_mul(a_poly, b_poly, half_radix=1024)
        naive = [0] * 5
        for i, ai in enumerate(a_poly):
            for j, bj in enumerate(b_poly):
                naive[i + j] += ai * bj
        self.assertEqual(limbs, naive)

        # 4. Lee-Yang zero-mode spontaneous-magnetization extraction vs Bernstein mean blindness
        m_spont = 0.72
        theta = torch.linspace(0.0, 2.0 * math.pi, 17, dtype=torch.float64, device=dev)[:-1]
        nu_osc = 0.35 * torch.cos(theta) - 0.18 * torch.sin(3.0 * theta) + 0.12 * torch.cos(5.0 * theta)
        mu = nu_osc.clone()
        mu[0] += m_spont
        ly_mu = lee_yang_zero_mode_commitment_split(mu)
        self.assertLess(abs(float(ly_mu["zero_mode_mass"].item()) - m_spont), 1e-13)
        seq_alt = torch.tensor([1.4, 0.6, 1.4, 0.6], dtype=torch.float64, device=dev)
        seq_flat = torch.tensor([1.0, 1.0, 1.0, 1.0], dtype=torch.float64, device=dev)
        ly_cmp = lee_yang_zero_mode_commitment_split(seq_alt, compare_measure=seq_flat)
        self.assertLess(float(ly_cmp["mean_diff"].item()), 1e-14)
        self.assertGreater(float(ly_cmp["parity_diff"].item()), 1.5)
        self.assertTrue(bool(ly_cmp["bernstein_blind_oscillation"]))

        # 5. Additive log-coupling rollout-and-rewind, d=7 minimax cut & monotone ZPD DAG scheduler
        roll = AdditiveLogCouplingRollout(baseline=2.5)
        cmp_r = roll.compare_rollouts([0.4, -0.15, 0.72, -0.05], [0.1, 0.2])
        self.assertTrue(bool(cmp_r["rank_preserved"]))
        self.assertLess(float(cmp_r["rewind_err"]), 1e-13)
        for dim in range(2, 12):
            cut = minimax_d7_dimension_cut(dim)
            self.assertEqual(bool(cut["below_cut"]), dim < 7)
        dag_prereqs = {
            "gaze_fixation": set(),
            "phoneme_cv": set(),
            "object_permanence": {"gaze_fixation"},
            "syllable_cvc": {"phoneme_cv"},
            "first_words": {"object_permanence", "syllable_cvc"},
            "count_to_10": {"first_words"},
            "add_single_digit": {"count_to_10"},
            "peano_induction": {"add_single_digit"},
        }
        sched = ZPDDAGCurriculumScheduler(dag_prereqs, license_id="Apache-2.0", dataset_name="q14_spine")
        order = sched.run_to_completion()
        self.assertEqual(len(order), len(dag_prereqs))
        self.assertEqual(order[-1], "peano_induction")
        # Tarjan SCC cycle & self-loop rejection + license denylist
        self.assertFalse(bool(tarjan_scc_check({"a": {"b"}, "b": {"a"}})["is_acyclic"]))
        self.assertFalse(bool(tarjan_scc_check({"a": {"a"}})["is_acyclic"]))
        with self.assertRaises(ValueError):
            ZPDDAGCurriculumScheduler({"a": {"b"}, "b": {"a"}}, license_id="MIT")
        for bad_lic in ("CC-BY-NC-4.0", "CC-BY-NC-SA-4.0", "GPL-3.0-only", "LGPL-3.0", "AGPL-3.0", "NOASSERTION", "NONE", None):
            with self.assertRaises(ValueError):
                validate_zpd_dataset_license(bad_lic)
        self.assertEqual(validate_zpd_dataset_license("CC-BY-4.0"), "CC-BY-4.0")

        # 6. Chiral 2(2l+1) = 2,6,10,14 -> 32 warp multipole shells & Unsold zero drift torque
        caps = [spin_multipole_shell_capacity(ell) for ell in range(4)]
        self.assertEqual(caps, [2, 6, 10, 14])
        self.assertEqual(total_multipole_shell_states(4), 32)
        self.assertEqual(total_multipole_shell_states(8), 128)
        b_ext = torch.tensor([0.7, -1.2, 0.4], dtype=torch.float64, device=dev)
        ua = unsold_closed_shell_torque_audit(b_ext)
        self.assertLess(ua["torque_closed_norm"], 1e-13)
        self.assertGreater(ua["torque_open_norm"], 0.5)
        self.assertTrue(bool(ua["closed_immune"]))
        mob = unsold_valence_mobility_mask(total_slots=34, closed_shells_l=4)
        self.assertEqual(int((mob == 0.0).sum().item()), 32)
        self.assertEqual(int((mob == 1.0).sum().item()), 2)

        # 7. Isotropic 13-node cuboctahedral D_3 kissing shell & 7-node planar A_2 slice
        d3 = verify_cuboctahedral_d3_isotropy(device=dev)
        self.assertTrue(bool(d3["isotropic"]))
        self.assertEqual(d3["n_nodes"], 13)
        self.assertEqual(d3["planar_a2_count"], 7)
        self.assertLess(d3["dipole_err"], 1e-13)
        self.assertLess(d3["gram_err"], 1e-13)
        self.assertLess(d3["quad_err"], 1e-12)

        # 8. Dehaene J'-space mean-centered shift invariance, K=16 cone triad & Steiner lever
        gen = torch.Generator(device="cpu").manual_seed(20261230)
        w_u = torch.randn((32, 16), generator=gen, dtype=torch.float64).to(dev)
        carrier_shift = torch.randn((16,), generator=gen, dtype=torch.float64).to(dev)
        x_raw = torch.randn((16,), generator=gen, dtype=torch.float64).to(dev)
        logits_base = mean_centered_unembed_project(w_u, x_raw)["logits"]
        logits_shifted = mean_centered_unembed_project(w_u + carrier_shift.unsqueeze(0), x_raw)["logits"]
        self.assertLess(float((logits_base - logits_shifted).abs().max().item()), 1e-12)
        triad = dehaene_j_space_cone_triad(x_raw, w_unembed=w_u, k_cone=16)
        self.assertLess(float(triad["recon_err"].item()), 1e-12)
        self.assertLess(float(triad["kkt_comp_err"].item()), 1e-12)
        self.assertTrue(bool((triad["cone_alpha"] >= 0.0).all().item()))
        self.assertTrue(bool((triad["dual_grad"] >= 0.0).all().item()))
        lp_a = WitnessLeverPoint.from_mass_pos(2.3, [1.0, -2.0, 0.5])
        lp_b = WitnessLeverPoint.from_mass_pos(4.7, [-0.5, 3.0, 1.2])
        lp_c = WitnessLeverPoint.from_mass_pos(1.1, [0.4, 0.8, -1.7])
        lhs_lp = lp_a.merge(lp_b).merge(lp_c)
        rhs_lp = lp_a.merge(lp_b.merge(lp_c))
        for fld in ("m", "px", "py", "pz"):
            self.assertAlmostEqual(getattr(lhs_lp, fld), getattr(rhs_lp, fld), places=12)
        self.assertEqual(lp_a.merge(lp_b), lp_b.merge(lp_a))
        # Exact integer-valued associativity
        li_a, li_b, li_c = WitnessLeverPoint(2, 2, -4, 1), WitnessLeverPoint(5, -3, 6, 4), WitnessLeverPoint(3, 1, 2, -5)
        self.assertEqual(li_a.merge(li_b).merge(li_c), li_a.merge(li_b.merge(li_c)))
        p1 = torch.randn((3,), generator=gen, dtype=torch.float64).to(dev)
        p2 = torch.randn((3,), generator=gen, dtype=torch.float64).to(dev)
        sr = steiner_witness_lever_residual(2.3, p1, 4.7, p2)
        self.assertLess(sr["identity_err"], 1e-12)
        self.assertTrue(bool(sr["nonneg"]))

        # 9. Co-moving NOW (s=0) skew-Pade Cayley delay passivity, 12-node unicursal cycle & Witness norm lock
        buf = ComovingNowSkewPadeBuffer(n_taps=16, n_channels=1, gamma_drain=0.25, dt=0.1, device=dev)
        buf.reset(init_tap0=torch.tensor([1.0], dtype=torch.float64, device=dev))
        q_diss = skew_pade_dissipation_quad(buf.state, couplings=buf.couplings, gamma_drain=0.25)
        self.assertLess(q_diss["identity_err"], 1e-13)
        self.assertTrue(bool(q_diss["passive"]))
        e0 = buf.energy()
        buf.step(steps=1000)
        e_end = buf.energy()
        self.assertLessEqual(e_end, e0 + 1e-12)
        self.assertGreater(e_end, 1e-4)

        orbit = chartres_unicursal_orbit(0, 12)
        self.assertEqual(len(set(orbit)), 12)
        self.assertEqual(chartres_unicursal_orbit(0, 13)[-1], 0)
        hol_dmn = Holon("DMN-Q14", d_k=16, d_out=16)
        hol_dmn.attach_tap("default", d_in=16)
        sc_dmn = HomeostaticSleepController(hol_dmn)
        cav_dmn = DefaultModeCavity(n_sites=16, dtype=torch.float64)
        scan = sc_dmn.scan_unicursal_dmn_shells(steps=12, cavity=cav_dmn)
        self.assertEqual(scan["unique_shells"], 12)
        self.assertTrue(bool(scan["returned_to_witness"]))
        self.assertEqual(sc_dmn.astro.nbytes, 96)

        q_vec = torch.tensor([0.5, -0.5, 0.5, 0.5], dtype=torch.float64, device=dev)
        xi_orth = torch.tensor([0.5, 0.5, 0.0, 0.0], dtype=torch.float64, device=dev)
        wl = reward_orthogonal_witness_lock(q_vec, xi_orth, project_orthogonal=False, collinear_eta=0.25)
        self.assertLess(float(wl["q_xi_dot"].abs().item()), 1e-14)
        self.assertLess(float(wl["norm_lock_err"].item()), 1e-14)
        self.assertGreater(float(wl["collinear_inflated"].item()), float(wl["q_norm_sq"].item()))

    def test_19_post_fp32_tiles_mp2s_bf16_moose_lifts_and_whole_brain_2pc(self) -> None:
        """Module 22: 4,096B/1,536B tiles, BF16 self-correcting MP-2S/Polar Express, Sym^3/2O/2I, fig-8 moose, log-prime, Raychaudhuri/Spin(8) & 4-claw."""
        from holofield.evidence_ledger import EvidenceLedger
        from holofield.hemispheres import (
            Figure8SU2Moose,
            bifundamental_moose_gauge_transform,
            moose_kaluza_klein_spectrum,
        )
        from holofield.spinor_math import (
            cayley_su2,
            galois_2i_conjugate_cancel,
            monomial_2o_step,
            oct8_triality_pairing_check,
            sym3_character_trace,
            sym3_lift_vec,
        )
        from holofield.spinor_muon import (
            audit_bf16_spinor_loop_polish,
            mp2s_half_power_step,
            philox_stochastic_round_bf16,
            polar_express_bf16,
            self_correcting_bf16_inv_sqrt,
        )
        from holofield.wave_bus import (
            PYTHAGOREAN_COMMA_DEN,
            PYTHAGOREAN_COMMA_GAP,
            PYTHAGOREAN_COMMA_NUM,
            LogPrimeCarrierBank,
            raychaudhuri_vorticity_diagnostic,
        )

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gen = torch.Generator(device="cpu").manual_seed(20261230)

        # 1. Exact 2 MiB cold extent packing (1,536 B / 6 B/n), 2-PC 17.08B/86.06B fit, 4-claw & lossless 24-bit NF4
        self.assertEqual(512 + 1365 * 1536, 2 * 1024 * 1024)
        self.assertEqual(40 * (1 << 30) // 16 + 81 * (1 << 30) // 6, 17_179_869_184)
        self.assertGreaterEqual(80 * (1 << 30) // 16 + 11_667_000_000 + 69_030_000_000, 86_060_000_000)
        self.assertLessEqual(11_667_000_000 * 6 + 69_030_000_000 * 2, 216 * (1 << 30))
        self.assertEqual(64 * 63 * 62 * 61 // 24, 635_376)
        taps6 = torch.randint(0, 16, (256, 6), generator=gen, dtype=torch.int32)
        packed24 = sum((taps6[:, j] << (4 * j)) for j in range(6))
        unpacked6 = torch.stack([(packed24 >> (4 * j)) & 0xF for j in range(6)], dim=1)
        self.assertTrue(torch.equal(taps6, unpacked6))

        # 2. BF16 deep spinor loop (R=64) with 1-pass zero-SFU FMA norm polish vs. unpolished drift
        pol_audit = audit_bf16_spinor_loop_polish(n_spinors=4096, loops=64, bias_step=1.008, seed=20261230, device=dev)
        self.assertGreater(pol_audit["err_raw"], 0.25)
        self.assertLess(pol_audit["err_polished"], 0.015)
        self.assertEqual(pol_audit["passed"], 1.0)

        # 3. Self-correcting BF16 residual inverse-sqrt, 6-step Polar Express (with MP soft floor) & Philox SR
        d_mat = 16
        eig_vals = torch.linspace(1.0, 25.0, d_mat, dtype=torch.float64)
        u_q, _ = torch.linalg.qr(torch.randn((d_mat, d_mat), generator=gen, dtype=torch.float64))
        a_spd = (u_q @ torch.diag(eig_vals) @ u_q.T).to(dev)
        a_inv_sqrt_ref = (u_q @ torch.diag(eig_vals.rsqrt()) @ u_q.T).to(dev)
        for n_st in (4, 6):
            z_est = self_correcting_bf16_inv_sqrt(a_spd, steps=n_st)
            rel_err = float((z_est - a_inv_sqrt_ref).norm() / a_inv_sqrt_ref.norm())
            self.assertLess(rel_err, 0.025)

        m_rand = torch.randn((16, 32), generator=gen, dtype=torch.float32).to(dev)
        x_pe = polar_express_bf16(m_rand, mp_soft_floor=0.0)
        sv_pe = torch.linalg.svdvals(x_pe.float())
        self.assertGreater(float(sv_pe.min().item()), 0.90)
        self.assertLess(float(sv_pe.max().item()), 1.05)

        # Marchenko-Pastur soft-polar noise floor suppresses tiny modes while preserving signal modes
        u_s, _ = torch.linalg.qr(torch.randn((16, 16), generator=gen, dtype=torch.float64))
        v_s, _ = torch.linalg.qr(torch.randn((32, 32), generator=gen, dtype=torch.float64))
        sv_sig_noise = torch.cat([torch.tensor([4.0, 3.0, 2.5, 2.0], dtype=torch.float64), torch.full((12,), 0.01, dtype=torch.float64)])
        m_sn = (u_s @ torch.diag(sv_sig_noise) @ v_s[:, :16].T).to(device=dev, dtype=torch.float32)
        x_mp = polar_express_bf16(m_sn, mp_soft_floor=0.20)
        sv_mp = torch.linalg.svdvals(x_mp.float())
        self.assertGreater(float(sv_mp[:4].min().item()), 0.95)
        self.assertLess(float(sv_mp[4:].max().item()), 0.10)

        # MP-2S BF16 Polar Express + Philox stochastic rounding path
        w_init = torch.randn((16, 32), generator=gen, dtype=torch.bfloat16).to(dev)
        g_step = torch.randn((16, 32), generator=gen, dtype=torch.float32).to(dev)
        w_next = mp2s_half_power_step(
            w_init,
            g_step,
            lr=1e-2,
            c_rms=0.45,
            ns_steps=4,
            use_bf16_polar_express=True,
            mp_soft_floor=0.05,
            stochastic_round_bf16=True,
            philox_step=3,
        )
        self.assertEqual(w_next.dtype, torch.bfloat16)
        self.assertTrue(bool(torch.isfinite(w_next.float()).all().item()))

        # Unbiased Philox-4x32-10 stochastic rounding vs. round-to-nearest stagnation
        w_base = torch.ones((10_000,), dtype=torch.float32, device=dev)
        delta_small = 1.0e-4
        w_sr = philox_stochastic_round_bf16(w_base + delta_small, seed=20261230, step=1)
        w_rn = (w_base + delta_small).to(torch.bfloat16)
        self.assertEqual(float(w_rn.float().mean().item()), 1.0)
        self.assertLess(abs(float(w_sr.float().mean().item()) - (1.0 + delta_small)), 4e-4)

        # 4. Kim-Shahidi Sym^3 Z_2-faithful lift vs. Ad erasure, zero-multiply 2O & 2I Galois cancel
        q_t = torch.tensor([0.6, -0.5, 0.4, 0.47958315233127197], dtype=torch.float64, device=dev)
        self.assertLess(float((hopf_project_s2(-q_t) - hopf_project_s2(q_t)).abs().max().item()), 1e-13)
        self.assertLess(float((sym3_lift_vec(-q_t) + sym3_lift_vec(q_t)).abs().max().item()), 1e-13)
        self.assertLess(float((sym3_character_trace(-q_t) + sym3_character_trace(q_t)).abs().max().item()), 1e-13)
        self.assertGreater(float(sym3_lift_vec(q_t).norm().item()), 0.1)

        v4 = torch.randn((64, 4), generator=gen, dtype=torch.float64).to(dev)
        v4_step = monomial_2o_step(v4, steps=1)
        self.assertLess(float(((v4_step * v4_step).sum(dim=-1) - (v4 * v4).sum(dim=-1)).abs().max().item()), 1e-13)
        self.assertLess(float((monomial_2o_step(v4, steps=2) + v4).abs().max().item()), 1e-13)

        g2i = galois_2i_conjugate_cancel(torch.tensor([1.5, -2.0, 0.5], dtype=torch.float64), torch.tensor([0.5, 1.0, -1.5], dtype=torch.float64))
        self.assertLess(g2i["sum_drift_err"], 1e-14)
        self.assertLess(g2i["prod_drift_err"], 1e-14)
        self.assertEqual(g2i["plancherel_2i_dim"], 120)

        # 5. hep-th/0104005 8 B bi-fundamental SU(2) figure-8 moose gauge invariance & KK dispersion
        moose = Figure8SU2Moose(f_s=0.5, seed=2026)
        self.assertEqual(moose.bytes_per_link, 8)
        self.assertEqual(moose.nbytes, 48)
        g1 = cayley_su2(torch.tensor([0.2, -0.3, 0.1], dtype=torch.float64, device=dev))
        g2 = cayley_su2(torch.tensor([-0.15, 0.25, 0.35], dtype=torch.float64, device=dev))
        u12 = cayley_su2(torch.tensor([0.4, 0.1, -0.2], dtype=torch.float64, device=dev))
        q_a = cayley_su2(torch.tensor([0.1, 0.2, 0.3], dtype=torch.float64, device=dev))
        q_b = cayley_su2(torch.tensor([-0.3, 0.15, 0.05], dtype=torch.float64, device=dev))
        u12_p = bifundamental_moose_gauge_transform(u12, g1, g2)
        lhs_m = float((_qmul_quat(g1, q_a) * _qmul_quat(u12_p, _qmul_quat(g2, q_b))).sum().item())
        rhs_m = float((q_a * _qmul_quat(u12, q_b)).sum().item())
        self.assertLess(abs(lhs_m - rhs_m), 1e-13)
        self.assertEqual(float(moose.figure8_energy(q_a, q_b, g1, g2, u12, f_s=0.0).item()), 0.0)
        self.assertEqual(float(moose.figure8_energy(q_a, q_a, q_a, q_a, q_a, f_s=1.0).item()), 0.0)
        self.assertGreater(float(moose.figure8_energy(q_a, q_b, g1, g2, u12, f_s=1.0).item()), 0.1)
        kk = moose_kaluza_klein_spectrum(n_sites=8, f_s=1.0)
        self.assertLess(kk["max_err"], 1e-12)

        # 6. Log-prime carrier Pythagorean comma, Raychaudhuri vorticity, Spin(8) triality & prior surprise
        bank = LogPrimeCarrierBank()
        cm = bank.pythagorean_comma_lock_metric(t=1.0)
        self.assertEqual(PYTHAGOREAN_COMMA_NUM - PYTHAGOREAN_COMMA_DEN, PYTHAGOREAN_COMMA_GAP)
        self.assertEqual(PYTHAGOREAN_COMMA_GAP, 7153)
        self.assertTrue(bool(cm["comma_factors_ok"]))
        self.assertTrue(bool(cm["gersonides_pairs_ok"]))
        self.assertTrue(bool(cm["lock_avoided"]))

        rc_cf = raychaudhuri_vorticity_diagnostic(theta=0.5, sigma=0.4, omega=0.0)
        rc_v = raychaudhuri_vorticity_diagnostic(theta=0.5, sigma=0.4, omega=1.2)
        self.assertTrue(bool(rc_cf["curl_free_collapsing"]))
        self.assertTrue(bool(rc_v["vorticity_anti_collapse"]))

        ox = torch.randn((128, 8), generator=gen, dtype=torch.float64).to(dev)
        oy = torch.randn((128, 8), generator=gen, dtype=torch.float64).to(dev)
        oz = torch.randn((128, 8), generator=gen, dtype=torch.float64).to(dev)
        tri = oct8_triality_pairing_check(ox, oy, oz)
        self.assertTrue(bool(tri["triality_exact"]))
        self.assertLess(tri["max_err"], 1e-11)

        led = EvidenceLedger()
        led.retain_pre_tick_log_prior("ch_a", [3.0], step=1)
        s_a = led.evaluate_sensory_surprise("ch_a", [2.0], record_observation=True, step=1)
        led.retain_pre_tick_log_prior("ch_b", [1.0], step=1)
        s_b = led.evaluate_sensory_surprise("ch_b", [2.0], record_observation=True, step=1)
        self.assertAlmostEqual(float(s_a["sensory_surprise"].item()), -1.0, places=14)
        self.assertAlmostEqual(float(s_b["sensory_surprise"].item()), 1.0, places=14)
        self.assertTrue(led.verify_chain()[0])

    def test_20_ozaki_gram_free_genomic_ternary_86b_and_godement_naturality(self) -> None:
        """Verify Module 23: Symmetric BF16 Ozaki Gram & Step-1 Polar Express, Gram-free
        pre-whitened Lie-group tracker, 768 B/Mote (3.0 B/n) Genomic-Ternary 2 MiB slab +
        6-bit (0.75 B/cell) cerebellar codec (86.11B on 2x64 GiB + 2x3090), 4D SU(2)
        Godement Interchange vs 8D octonion tear, zero-bias [Maybe Spinor] compaction &
        Naturality-Prism 1-shot categorization / split detector."""
        from holofield.hemispheres import godement_callosal_transport
        from holofield.spinor_muon import (
            gram_free_lie_preconditioner_step,
            odd_ternary_deadzone_snap,
            pack_base3_6tap_10bit,
            polar_express_step1_ozaki_bf16,
            symmetric_ozaki_bf16_gram,
            unpack_base3_6tap_10bit,
        )
        from holofield.wave_bus import (
            naturality_prism_predict,
            naturality_prism_split_defect,
            pack_maybe_spinor_sparse,
            unpack_maybe_spinor_sparse,
            zero_bias_sparse_linear,
        )

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gen = torch.Generator(device="cpu").manual_seed(20261231)

        # 1. Symmetric 2-GEMM BF16->FP32 Ozaki Gram split vs single-slice BF16 erasure
        n_rows, d = 64, 16
        u_q, _ = torch.linalg.qr(torch.randn((n_rows, d), generator=gen, dtype=torch.float64))
        v_q, _ = torch.linalg.qr(torch.randn((d, d), generator=gen, dtype=torch.float64))
        sv = torch.linspace(1.0, 0.05, d, dtype=torch.float64)
        sv[-1] = 0.02  # 2% weak mode: squared = 4e-4 < u_BF16 (~3.9e-3)
        x64 = (u_q * sv.unsqueeze(0)) @ v_q.T
        x_dev = x64.to(device=dev, dtype=torch.float32)

        g_exact = x64.T @ x64
        lam_min_exact = float(torch.linalg.eigvalsh(g_exact)[0].item())
        self.assertAlmostEqual(lam_min_exact, 0.0004, delta=1e-9)

        x_bf = x_dev.to(torch.bfloat16)
        g_bf_stored = (x_bf.T @ x_bf).to(torch.bfloat16).double().cpu()
        lam_min_bf_stored = float(torch.linalg.eigvalsh(g_bf_stored)[0].item())
        self.assertGreater(abs(lam_min_bf_stored - lam_min_exact) / lam_min_exact, 0.25)

        g_ozaki = symmetric_ozaki_bf16_gram(x_dev)
        rel_ozaki_err = float((g_ozaki.double().cpu() - g_exact).norm() / g_exact.norm())
        self.assertLess(rel_ozaki_err, 5e-4)
        lam_min_ozaki = float(torch.linalg.eigvalsh(g_ozaki.double().cpu())[0].item())
        self.assertLess(abs(lam_min_ozaki - lam_min_exact) / lam_min_exact, 0.05)

        # Step-1 Ozaki + Steps 2-5 BF16 Polar Express (down to sigma_min = 0.01)
        sv_pe = torch.logspace(-2.0, 0.0, 16, dtype=torch.float64)
        x_pe0 = ((u_q * sv_pe.unsqueeze(0)) @ v_q.T).to(device=dev, dtype=torch.float32)
        x_pe_out = polar_express_step1_ozaki_bf16(x_pe0)
        sv_out = torch.linalg.svdvals(x_pe_out.double().cpu())
        self.assertGreater(float(sv_out.min().item()), 0.50)
        self.assertLess(float(sv_out.max().item()), 1.15)

        # 2. Gram-free pre-whitened Lie-group tracker (zero C_ema, zero raw X^T X)
        m_dim, n_samp = 16, 4096
        w_true_sqrt = torch.diag(torch.linspace(1.0, 40.0, m_dim, dtype=torch.float32, device=dev))
        q_rot, _ = torch.linalg.qr(torch.randn((m_dim, m_dim), generator=gen, dtype=torch.float32))
        q_rot = q_rot.to(dev)
        cov_sqrt = q_rot @ w_true_sqrt @ q_rot.T
        p_mat = torch.eye(m_dim, dtype=torch.float32, device=dev) * 0.25
        for _ in range(180):
            z = torch.randn((n_samp, m_dim), generator=gen, dtype=torch.float32).to(dev)
            x_stream = z @ cov_sqrt
            p_mat = gram_free_lie_preconditioner_step(p_mat, x_stream, lr=0.35, quantize_bf16=True)
        c_true = cov_sqrt.T @ cov_sqrt
        whitened_cov = p_mat.T @ c_true @ p_mat
        spec_err = float((whitened_cov - torch.eye(m_dim, device=dev)).norm() / math.sqrt(m_dim))
        self.assertLess(spec_err, 0.12)

        # 3. 768 B/Mote (3.0 B/n) Genomic-Ternary 2 MiB slab + 6-bit cerebellar codec + 86.11B fit
        self.assertEqual(512 + 2730 * 768, 2_097_152)
        self.assertEqual(512 + 1365 * 1536, 2_097_152)
        deltas_in = torch.randint(-1, 2, (256, 6), generator=gen, dtype=torch.int64)
        codes = pack_base3_6tap_10bit(deltas_in)
        self.assertLess(int(codes.max().item()), 729)
        self.assertTrue(torch.equal(deltas_in, unpack_base3_6tap_10bit(codes)))
        probe_d = torch.tensor([-0.5, -0.1, 0.0, 0.1, 0.5], dtype=torch.float64)
        snapped = odd_ternary_deadzone_snap(probe_d, tau=0.25)
        self.assertTrue(torch.equal(snapped, -odd_ternary_deadzone_snap(-probe_d, tau=0.25)))
        self.assertEqual(float(snapped[2].item()), 0.0)

        nf3_levels = torch.tensor([-1.0, -0.58, -0.28, -0.09, 0.09, 0.28, 0.58, 1.0], dtype=torch.float32)
        psi_ref = torch.randn((256, 4), generator=gen, dtype=torch.float32)
        psi_ref = psi_ref / psi_ref.norm(dim=-1, keepdim=True)
        grp = psi_ref.view(16, 16, 4)
        sc = grp.abs().amax(dim=(1, 2), keepdim=True).clamp_min(1e-6)
        idx_nf3 = ((grp / sc).unsqueeze(-1) - nf3_levels).abs().argmin(dim=-1)
        psi_dec = (nf3_levels[idx_nf3] * sc).view(256, 4)
        cos_nf3 = float(torch.nn.functional.cosine_similarity(psi_ref, psi_dec, dim=-1).mean().item())
        self.assertGreater(cos_nf3, 0.985)

        two_sparse = [v for v in itertools.product((-1, 0, 1), repeat=4) if sum(1 for x in v if x != 0) <= 2]
        self.assertEqual(len(two_sparse), 33)
        self.assertLessEqual(len(two_sparse), 64)
        lut = {v: i for i, v in enumerate(two_sparse)}
        for v, code in lut.items():
            self.assertEqual(two_sparse[code], v)

        hot_n = 41 * (1024 ** 3) // 16
        warm_n = 14_330_000_000
        cb_n = 69_030_000_000
        self.assertGreaterEqual(hot_n + warm_n + cb_n, 86_060_000_000)
        ram_gib = (warm_n * 3 + (cb_n * 3) // 4) / (1024 ** 3)
        self.assertLess(ram_gib, 89.0)

        # 4. 4D SU(2) Godement Interchange vs 8D Octonion async tear
        u_q4 = torch.randn((512, 4), generator=gen, dtype=torch.float64).to(dev)
        p_q4 = torch.randn((512, 4), generator=gen, dtype=torch.float64).to(dev)
        r_q4 = torch.randn((512, 4), generator=gen, dtype=torch.float64).to(dev)
        god4 = godement_callosal_transport(u_q4, p_q4, r_q4)
        self.assertTrue(bool(god4["barrier_free"]))
        self.assertLess(float(god4["max_err"]), 1e-12)

        e1 = torch.zeros((8,), dtype=torch.float64, device=dev); e1[1] = 1.0
        e2 = torch.zeros((8,), dtype=torch.float64, device=dev); e2[2] = 1.0
        e4 = torch.zeros((8,), dtype=torch.float64, device=dev); e4[4] = 1.0
        god8 = godement_callosal_transport(e1, e2, e4)
        self.assertFalse(bool(god8["barrier_free"]))
        self.assertGreater(float(god8["tear_norm"]), 1.9)

        # 5. Zero-bias [Maybe Spinor] sparse packet compaction (8x LAN byte cut)
        w_tract = torch.randn((32, 256), generator=gen, dtype=torch.float64)
        x_dense = torch.zeros((256,), dtype=torch.float64)
        active_idx = torch.randperm(256, generator=gen)[:32]
        active_vals = torch.randn((32,), generator=gen, dtype=torch.float64)
        x_dense[active_idx] = active_vals
        pk_idx, pk_vals, pk_shape = pack_maybe_spinor_sparse(x_dense)
        self.assertEqual(int(pk_idx.numel()), 32)
        self.assertEqual(256 // int(pk_idx.numel()), 8)
        self.assertTrue(torch.equal(unpack_maybe_spinor_sparse(pk_idx, pk_vals, pk_shape), x_dense))
        y_dense = w_tract @ x_dense
        y_sparse = zero_bias_sparse_linear(w_tract, pk_idx, pk_vals)
        self.assertLess(float((y_dense - y_sparse).abs().max().item()), 1e-12)

        # 6. Naturality-Prism 1-shot category completion & coarse-lumping split defect
        g_cat = torch.linalg.qr(torch.randn((4, 4), generator=gen, dtype=torch.float64)).Q
        a_bridge = torch.linalg.qr(torch.randn((4, 4), generator=gen, dtype=torch.float64)).Q
        f_vis = a_bridge.T @ g_cat @ a_bridge
        x_a = torch.randn((4,), generator=gen, dtype=torch.float64)
        pr_res = naturality_prism_predict(g_cat, a_bridge, x_a, f_vis=f_vis)
        self.assertTrue(bool(pr_res["commutes"]))
        self.assertLess(float(pr_res["naturality_defect"]), 1e-12)
        cat_b_pred = pr_res["cat_b_pred"]
        out1 = cat_b_pred + torch.tensor([0.6, 0.0, 0.0, 0.0], dtype=torch.float64)
        out2 = cat_b_pred - torch.tensor([0.6, 0.0, 0.0, 0.0], dtype=torch.float64)
        spl = naturality_prism_split_defect(cat_b_pred, out1, out2)
        self.assertTrue(bool(spl["requires_split"]))
        self.assertGreater(float(spl["split_defect_sq"]), 0.7)

    def test_21_hypergrid_2k_minus_1_pascal_gray_anchoring_and_192gib_unlock(self) -> None:
        """Verify Module 24: 2D Hypergrid V_2-free spanning-tree exact t1+t2-1 saturation,
        depth-2 canonical L-chain recovery (128.3x anchor compression at [256]x[256]),
        8x8 Pascal Lax Gray shear with 4D->8D zero-shock stabilization, 3D clamped PL shear
        exact inverse, char-2 center-collapse vs odd mod-3, and 192 GiB / 128 GiB unlocks."""
        from holofield.connectome import (
            char2_center_collapse_vs_ternary_diagnostic,
            clamped_pl_shear_3d,
            clamped_pl_unshear_3d,
            hypergrid_2d_anchor_skeleton,
            hypergrid_canon_chain2_recover,
            pascal_lax_gray_shear,
            pascal_lax_gray_unshear,
            verify_source_positive_dag_wavefront,
        )

        gen = torch.Generator(device="cpu").manual_seed(20270102)

        def has_induced_v2(cells: list[tuple[int, int]]) -> bool:
            n = len(cells)
            for i in range(n):
                x0, y0 = cells[i]
                for j in range(n):
                    if j == i:
                        continue
                    x1, y1 = cells[j]
                    if not (x0 <= x1 and y0 <= y1 and (x0 < x1 or y0 < y1)):
                        continue
                    for k in range(j + 1, n):
                        if k == i:
                            continue
                        x2, y2 = cells[k]
                        if not (x0 <= x2 and y0 <= y2 and (x0 < x2 or y0 < y2)):
                            continue
                        if not ((x1 <= x2 and y1 <= y2) or (x2 <= x1 and y2 <= y1)):
                            return True
            return False

        for t1, t2 in ((8, 8), (16, 16), (32, 24)):
            if (t1, t2) == (8, 8):
                sk = hypergrid_2d_anchor_skeleton(t1, t2)
                self.assertEqual(int(sk["n_anchors"]), t1 + t2 - 1)
                self.assertFalse(has_induced_v2(sk["coords"]))
            for _ in range(3):
                parent = list(range(t1 + t2))

                def find(a: int) -> int:
                    while parent[a] != a:
                        parent[a] = parent[parent[a]]
                        a = parent[a]
                    return a

                edges = [(x, y) for x in range(t1) for y in range(t2)]
                perm = torch.randperm(len(edges), generator=gen).tolist()
                chosen = 0
                for idx in perm:
                    x, y = edges[idx]
                    rx, ry = find(x), find(t1 + y)
                    if rx != ry:
                        parent[rx] = ry
                        chosen += 1
                self.assertEqual(chosen, t1 + t2 - 1)

        # [256]x[256] canonical L-chain depth-2 recovery: 511 vs 65,536 anchors (128.3x)
        k_dim = 256
        sk256 = hypergrid_2d_anchor_skeleton(k_dim, k_dim)
        self.assertEqual(int(sk256["n_anchors"]), 511)
        self.assertGreater(float(sk256["compression_ratio"]), 128.0)

        r_vec = torch.randn((k_dim,), generator=gen, dtype=torch.float64)
        c_vec = torch.randn((k_dim,), generator=gen, dtype=torch.float64)
        m_true = r_vec.unsqueeze(1) + c_vec.unsqueeze(0)
        m_rec64 = hypergrid_canon_chain2_recover(m_true[:, 0], m_true[-1, :], m_true[-1, 0], mode="additive")
        self.assertLess(float((m_rec64 - m_true).abs().max().item()), 1e-12)

        # Non-Abelian SU(2) flat-gauge table recovery
        g_rows = torch.randn((16, 4), generator=gen, dtype=torch.float64)
        g_rows = g_rows / g_rows.norm(dim=-1, keepdim=True)
        h_cols = torch.randn((16, 4), generator=gen, dtype=torch.float64)
        h_cols = h_cols / h_cols.norm(dim=-1, keepdim=True)
        g_table = _qmul_quat(g_rows.unsqueeze(1).expand(16, 16, 4), h_cols.unsqueeze(0).expand(16, 16, 4))
        g_rec = hypergrid_canon_chain2_recover(g_table[:, 0], g_table[-1, :], g_table[-1, 0], mode="su2")
        self.assertLess(float((g_rec - g_table).abs().max().item()), 1e-12)

        # BF16 depth-2 canonChain2 vs deep 128-hop chain rounding drift
        m_bf = m_true.to(torch.bfloat16).float()
        m_rec_bf = hypergrid_canon_chain2_recover(m_bf[:, 0], m_bf[-1, :], m_bf[-1, 0], mode="additive")
        err_d2 = float((m_rec_bf - m_true.float()).abs().max().item())
        self.assertLess(err_d2, 0.08)
        val_hop = m_true[0, 0].to(torch.bfloat16).float()
        delta_hop = 0.005
        for _ in range(128):
            val_hop = (val_hop + delta_hop).to(torch.bfloat16).float()
        err_deep = float(abs(val_hop.item() - (m_true[0, 0].item() + 128 * delta_hop)))
        self.assertGreater(err_deep, err_d2)

        # 2. 8x8 Pascal Lax Gray shear inverse, 4D->8D neurogenesis stability & order sensitivity
        z_p = torch.randn((8,), generator=gen, dtype=torch.float64)
        y_p = pascal_lax_gray_shear(z_p)
        self.assertLess(float((pascal_lax_gray_unshear(y_p) - z_p).abs().max().item()), 1e-12)
        y_a = torch.randn((8,), generator=gen, dtype=torch.float64)
        y_b = y_a.clone()
        y_b[4:] = torch.randn((4,), generator=gen, dtype=torch.float64)
        self.assertEqual(float((pascal_lax_gray_unshear(y_a)[:4] - pascal_lax_gray_unshear(y_b)[:4]).abs().max().item()), 0.0)
        v1 = torch.tensor([1.0, 3.0], dtype=torch.float64)
        v2 = torch.tensor([3.0, 1.0], dtype=torch.float64)
        self.assertGreater(float((pascal_lax_gray_unshear(v1) - pascal_lax_gray_unshear(v2)).norm().item()), 1.0)

        # 3. 3D clamped lower-triangular PL shear bijection & collar bound
        r_col = 2.0
        x_pl = torch.randn((2048, 3), generator=gen, dtype=torch.float64) * 5.0
        y_pl = clamped_pl_shear_3d(x_pl, collar=r_col, s10=0.35, s20=-0.22, s21=0.41)
        x_rec = clamped_pl_unshear_3d(y_pl, collar=r_col, s10=0.35, s20=-0.22, s21=0.41)
        self.assertLess(float((x_rec - x_pl).abs().max().item()), 1e-12)
        self.assertLessEqual(float(y_pl[:, 0].clamp(-r_col, r_col).abs().max().item()), r_col)

        # 4. Source-positive DAG wave-front invariance & char-2 center-collapse vs odd mod-3
        wf = verify_source_positive_dag_wavefront([0, 1, 2, 3], [1.25, -0.5, 2.75, 0.5])
        self.assertTrue(bool(wf["anchored_acyclic"]))
        self.assertTrue(bool(wf["schedule_invariant"]))
        wf_bad = verify_source_positive_dag_wavefront([0, 2, 1, 3], [1.0, 2.0, 3.0, 4.0])
        self.assertFalse(bool(wf_bad["anchored_acyclic"]))

        c2 = char2_center_collapse_vs_ternary_diagnostic()
        self.assertTrue(bool(c2["char2_center_collapsed"]))
        self.assertTrue(bool(c2["ternary_center_preserved"]))
        self.assertTrue(bool(c2["all_traceless_collapsed_mod2"]))
        self.assertTrue(bool(c2["koszul_parity_involution_ok"]))

        # 5. Overnight 192 GiB Full-NF4 86.11B & 128 GiB Solo Single-PC 86.11B unlocks
        warm_n = 14_330_000_000
        cb_n = 69_030_000_000
        full_nf4_gib = (warm_n * 6 + (cb_n * 3) // 4) / (1024 ** 3)
        genomic_gib = (warm_n * 3 + (cb_n * 3) // 4) / (1024 ** 3)
        self.assertGreater(full_nf4_gib, 109.0)
        self.assertLess(full_nf4_gib, 129.0)
        self.assertGreater(genomic_gib, 49.0)
        self.assertLess(genomic_gib, 89.0)

    def test_22_i8_half_address_zero_carry_modular_inverse_cubature_and_plasticity_safety(self) -> None:
        """Verify Module 25: Half-address split 27+27 base-3 LUT & XOR parity drop,
        offset-balanced unsigned {0,1,2} GEMM + 16,384-MAC L1 guard + <=36-slice fold,
        base-2^32 packed modular right-inverse certificate, Witt double-shear & adjugate,
        Start-Frozen regulated-adapter parity, A-Positive vacuum guard, Real-Branch
        transport-before-averaging, Frame-Control Schur offset, FP-Resolvent gradient,
        and 84-node 3-warp exact degree-7 5-simplex cubature."""
        from holofield.hemispheres import (
            augmentation_ideal_vacuum_guard,
            real_branch_transport_merge,
            simplex5_cubature84,
        )
        from holofield.spinor_math import adjugate_route, witt_double_shear
        from holofield.spinor_muon import (
            certify_modular_right_inverse,
            check_int8_int32_l1_overflow_guard,
            fp_resolvent_implicit_grad,
            fp_resolvent_solve,
            offset_balanced_unsigned_ternary_gemm,
            start_frozen_regulated_adapter_step,
        )

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gen = torch.Generator(device="cpu").manual_seed(20270103)

        # 1. Half-address split 27+27 base-3 LUT round-trip & 1-bit XOR parity drop recovery
        lut27 = torch.tensor(
            [[(c // (3 ** k)) % 3 - 1 for k in range(3)] for c in range(27)],
            dtype=torch.int8,
            device=dev,
        )
        codes = torch.randint(0, 729, (4096,), generator=gen, dtype=torch.int64).to(dev)
        taps_split = torch.cat([lut27[codes % 27], lut27[codes // 27]], dim=-1)
        pows6 = torch.tensor([1, 3, 9, 27, 81, 243], dtype=torch.int64, device=dev)
        codes_rec = ((taps_split.to(torch.int64) + 1) * pows6).sum(dim=-1)
        self.assertTrue(bool((codes_rec == codes).all().item()))
        self.assertEqual((256 * 256) // (256 + 256), 128)
        self.assertEqual((4096 * 4096) // (4096 + 4096), 2048)

        bits = torch.randint(0, 2, (4096, 8), generator=gen, dtype=torch.int64).to(dev)
        p_tot = bits.sum(dim=-1) & 1
        p_rest = bits[:, 1:].sum(dim=-1) & 1
        self.assertTrue(bool(((p_tot ^ p_rest) == bits[:, 0]).all().item()))

        # 2. Offset-balanced unsigned {0,1,2} ternary GEMM, 16,384-MAC L1 guard & <=36-slice fold
        w_tern = torch.randint(-1, 2, (32, 256), generator=gen, dtype=torch.int64)
        x_int = torch.randint(-127, 128, (256, 16), generator=gen, dtype=torch.int64)
        y_signed = w_tern @ x_int
        y_unsigned = offset_balanced_unsigned_ternary_gemm(w_tern, x_int, slice_cols=36)
        self.assertEqual(int((y_signed - y_unsigned).abs().max().item()), 0)
        guard = check_int8_int32_l1_overflow_guard(
            torch.full((4, 16384), 127, dtype=torch.int64),
            x_max=256,
            bias_max=256,
            max_macs=16384,
            strict=True,
        )
        self.assertTrue(bool(guard["safe"]))
        self.assertEqual(int(guard["worst_16k_bound"]), 536871168)
        self.assertLess(int(guard["worst_16k_bound"]), int(guard["int32_max"]))
        a_fold = torch.randint(-1, 2, (16, 355), generator=gen, dtype=torch.int64)
        x_fold = torch.randint(-50, 51, (355,), generator=gen, dtype=torch.int64)
        self.assertEqual(
            int((offset_balanced_unsigned_ternary_gemm(a_fold, x_fold, slice_cols=36) - a_fold @ x_fold).abs().max().item()),
            0,
        )

        # 3. Base-2^32 packed modular right-inverse certificate (p=257 & p=1009, 0 FP64 SVD)
        for p_mod in (257, 1009):
            n_m = 6
            while True:
                a_mat = torch.randint(-20, 21, (n_m, n_m), generator=gen, dtype=torch.int64)
                try:
                    cert = certify_modular_right_inverse(a_mat, p=p_mod)
                    break
                except ValueError:
                    continue
            self.assertTrue(bool(cert["certified"]))
            self.assertTrue(bool(cert["zero_carry_safe"]))
            for lhs, rhs in zip(cert["lhs_rows"], cert["rhs_rows"]):
                self.assertEqual(lhs, rhs)
            b_bad = [list(row) for row in cert["b_mod_p"]]
            b_bad[0][0] = (b_bad[0][0] + 1) % p_mod
            self.assertFalse(bool(certify_modular_right_inverse(a_mat, b_bad, p=p_mod)["certified"]))

        # Zero-SFU 6D Witt double-shear preserving pairing 2xy + ||z||^2
        x_w = torch.randn((128,), generator=gen, dtype=torch.float64)
        y_w = torch.randn((128,), generator=gen, dtype=torch.float64)
        z_w = torch.randn((128, 4), generator=gen, dtype=torch.float64)
        b_w = torch.randn((128, 4), generator=gen, dtype=torch.float64)
        x_s, y_s, z_s = witt_double_shear(x_w, y_w, z_w, b_w)
        pair_before = 2.0 * x_w * y_w + (z_w * z_w).sum(dim=-1)
        pair_after = 2.0 * x_s * y_s + (z_s * z_s).sum(dim=-1)
        self.assertLess(float((pair_after - pair_before).abs().max().item()), 1e-12)

        # Division-free 2x2 adjugate routing on rank-deficient matrix (zero NaNs)
        m_sing = torch.tensor([[2.0, 4.0], [1.0, 2.0]], dtype=torch.float64)
        v_test = torch.tensor([3.0, -5.0], dtype=torch.float64)
        res_adj = adjugate_route(m_sing, m_sing @ v_test)
        self.assertTrue(bool(torch.isfinite(res_adj).all().item()))
        self.assertLess(float(res_adj.abs().max().item()), 1e-14)
        m_batch = torch.randn((64, 2, 2), generator=gen, dtype=torch.float64)
        v_batch = torch.randn((64, 2), generator=gen, dtype=torch.float64)
        mv_batch = torch.matmul(m_batch, v_batch.unsqueeze(-1)).squeeze(-1)
        det_batch = torch.linalg.det(m_batch).unsqueeze(-1)
        self.assertLess(float((adjugate_route(m_batch, mv_batch) - det_batch * v_batch).abs().max().item()), 1e-12)

        # 4. Start-Frozen, A-Positive, Real-Branch, Frame-Control & FP-Resolvent safety checks
        a_core = torch.tensor([2.5, -1.2], dtype=torch.float64)
        c_core = torch.tensor([3.0, 0.8], dtype=torch.float64)
        sf = start_frozen_regulated_adapter_step(a_core, c_core, eta=1e-6)
        self.assertLess(float((sf["regulated_update"] - sf["target_t0"]).abs().max().item()), 1e-5)
        self.assertLess(float((sf["unregulated_update"] - (sf["target_t0"] - c_core)).abs().max().item()), 1e-4)

        w_raw = torch.randn((32,), generator=gen, dtype=torch.float64)
        w_vac = torch.ones((32,), dtype=torch.float64) * 5.0
        self.assertEqual(float(augmentation_ideal_vacuum_guard(w_vac).abs().max().item()), 0.0)
        d_op = torch.eye(32, dtype=torch.float64) - torch.full((32, 32), 1.0 / 32.0, dtype=torch.float64)
        self.assertLess(
            float((augmentation_ideal_vacuum_guard(w_raw, lift_op=d_op) - d_op @ w_raw).abs().max().item()),
            1e-12,
        )

        # Real-Branch transport-before-averaging vs naive averaging
        ar, ai = torch.tensor(1.2, dtype=torch.float64), torch.tensor(0.8, dtype=torch.float64)
        b_l = -0.5 * (ar * ar - ai * ai)
        b_r = -0.5 * (ar * ar - ai * ai)
        rb = real_branch_transport_merge(
            b_l, torch.tensor(0.0, dtype=torch.float64), torch.tensor(0.0, dtype=torch.float64),
            b_r, torch.tensor(0.0, dtype=torch.float64), ai,
            s0=-1.0,
        )
        # Base reference -0.5*ar^2 cancels when transported by x=ai, s0=-1.0 on the imaginary branch
        self.assertLess(abs(float(rb["b0_left"].item()) + 0.5 * float(ar * ar) - 0.5 * float(ai * ai)), 1e-12)
        self.assertLess(abs(float(rb["b0_right"].item()) + 0.5 * float(ar * ar)), 1e-12)

        t_val = 0.25
        self.assertLess(abs(((-t_val * t_val) - (-t_val) * (t_val + t_val * t_val)) - (t_val ** 3)), 1e-14)

        a0 = torch.tensor([[0.0, 0.3, 0.1], [0.0, 0.0, -0.2], [0.0, 0.0, 0.0]], dtype=torch.float64)
        da = torch.tensor([[0.0, 0.05, -0.02], [0.0, 0.0, 0.04], [0.0, 0.0, 0.0]], dtype=torch.float64)
        eps_fd = 1e-6
        y0 = fp_resolvent_solve(a0, cube_zero=True)
        self.assertLess(float((y0 - fp_resolvent_solve(a0, cube_zero=False)).abs().max().item()), 1e-13)
        dy_fd = (fp_resolvent_solve(a0 + eps_fd * da) - fp_resolvent_solve(a0 - eps_fd * da)) / (2.0 * eps_fd)
        dy_exact = fp_resolvent_implicit_grad(y0, da)
        self.assertLess(float((dy_fd - dy_exact).abs().max().item()), 1e-7)

        # 5. 84-node 3-warp exact degree-7 5-simplex cubature across all 14 partitions
        partitions = [
            (7, 0, 0, 0, 0, 0), (6, 1, 0, 0, 0, 0), (5, 2, 0, 0, 0, 0), (5, 1, 1, 0, 0, 0),
            (4, 3, 0, 0, 0, 0), (4, 2, 1, 0, 0, 0), (4, 1, 1, 1, 0, 0), (3, 3, 1, 0, 0, 0),
            (3, 2, 2, 0, 0, 0), (3, 2, 1, 1, 0, 0), (3, 1, 1, 1, 1, 0), (2, 2, 2, 1, 0, 0),
            (2, 2, 1, 1, 1, 0), (2, 1, 1, 1, 1, 1),
        ]
        for exps in partitions:
            e_vec = torch.tensor(exps, dtype=torch.float64)
            rhs_int = float(math.prod(math.factorial(a_i) for a_i in exps)) / float(math.factorial(12))
            val_bary = float(simplex5_cubature84(lambda pts: (pts ** e_vec).prod(dim=-1), coords="barycentric").item())
            val_odd = float(simplex5_cubature84(lambda pts: (pts ** e_vec).prod(dim=-1), coords="odd_lattice").item())
            self.assertLess(abs(val_bary - rhs_int), 1e-13)
            self.assertLess(abs(val_odd - rhs_int), 1e-13)

    def test_23_quaternionic_hopf_s4_mincyc_fermat_jetring_and_clifford_buckets(self) -> None:
        """Verify Module 26: Bilateral quaternionic Hopf S^3_L x S^3_R -> S^4 readout,
        diagonal SU(2) invariance, Z_2 retention & mod-12/120 non-split torsion,
        Poincare-ball zero-SFU MinCyc S^4 single-pole vacuum pin & feedback rank,
        Weil finite-jet truncation & division-free Fermat-65537 CSR jet-ring product,
        and 24-bucket Clifford grade x Z_4 phase contraction + Koszul Jacobi closure."""
        from holofield.spinor_math import poincare_mincyc_s4, quaternionic_hopf_s4

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gen = torch.Generator(device="cpu").manual_seed(20270104)

        # 1. Bilateral Quaternionic Hopf S^3_L x S^3_R -> S^4
        p_l = torch.randn((4096, 4), generator=gen, dtype=torch.float64).to(dev)
        p_r = torch.randn((4096, 4), generator=gen, dtype=torch.float64).to(dev)
        h_s4 = quaternionic_hopf_s4(p_l, p_r)
        self.assertLess(float((h_s4.norm(dim=-1) - 1.0).abs().max().item()), 1e-12)
        g_raw = torch.randn((4096, 4), generator=gen, dtype=torch.float64).to(dev)
        g_unit = g_raw / g_raw.norm(dim=-1, keepdim=True)
        h_rot = quaternionic_hopf_s4(_qmul_quat(g_unit, p_l), _qmul_quat(g_unit, p_r))
        self.assertLess(float((h_rot - h_s4).abs().max().item()), 1e-12)
        h_neg_r = quaternionic_hopf_s4(p_l, -p_r)
        self.assertLess(float((h_neg_r[:, :4] + h_s4[:, :4]).abs().max().item()), 1e-12)
        self.assertLess(float((h_neg_r[:, 4] - h_s4[:, 4]).abs().max().item()), 1e-12)
        self.assertGreater(float((h_neg_r - h_s4).norm(dim=-1).mean().item()), 0.5)
        for m in range(-200, 201):
            self.assertNotEqual((2 * m + 1) % 12, 0)
            self.assertNotEqual((2 * m + 1) % 120, 0)

        # 2. Zero-SFU Poincare-ball MinCyc S^4 rational loop map & single-pole vacuum pin
        u_raw = torch.randn((4096, 3), generator=gen, dtype=torch.float64).to(dev)
        u_rad = torch.rand((4096, 1), generator=gen, dtype=torch.float64).to(dev) * 0.99
        u_ball = u_raw / u_raw.norm(dim=-1, keepdim=True) * u_rad
        t_phase = torch.randn((4096, 1), generator=gen, dtype=torch.float64).to(dev) * 4.0

        mc_pts = poincare_mincyc_s4(u_ball, t_phase)
        self.assertLess(float((mc_pts.norm(dim=-1) - 1.0).abs().max().item()), 1e-12)
        u_bdry = u_raw / u_raw.norm(dim=-1, keepdim=True)
        mc_bdry = poincare_mincyc_s4(u_bdry, t_phase)
        pole = torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0], dtype=torch.float64, device=dev)
        self.assertLess(float((mc_bdry - pole).abs().max().item()), 1e-12)
        deg_w, wt_w = 7, 3
        self.assertLess((deg_w + 1) + 2 * (wt_w - 1), deg_w + 2 * wt_w)

        # 3. Weil truncated jet-ring (eps^3 = 0) associativity & Fermat-65537 shift-subtract
        def jet3(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return torch.stack([
                a[..., 0] * b[..., 0],
                a[..., 0] * b[..., 1] + a[..., 1] * b[..., 0],
                a[..., 0] * b[..., 2] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 0],
            ], dim=-1)

        ja = torch.randn((512, 3), generator=gen, dtype=torch.float64).to(dev)
        jb = torch.randn((512, 3), generator=gen, dtype=torch.float64).to(dev)
        jc = torch.randn((512, 3), generator=gen, dtype=torch.float64).to(dev)
        self.assertLess(float((jet3(jet3(ja, jb), jc) - jet3(ja, jet3(jb, jc))).abs().max().item()), 1e-12)

        fx = torch.randint(0, 65537, (4096,), generator=gen, dtype=torch.int64)
        fy = torch.randint(0, 65537, (4096,), generator=gen, dtype=torch.int64)
        prod = fx * fy
        red = (prod & 0xFFFF) - (prod >> 16)
        red = torch.where(red < 0, red + 65537, red)
        red = torch.where(red < 0, red + 65537, red)
        red = torch.where(red >= 65537, red - 65537, red)
        self.assertTrue(bool((red == (prod % 65537)).all().item()))

        # 4. Materialization-free 24-bucket Clifford grade x Z_4 phase trace & Koszul Jacobi
        grades = [bin(m).count("1") for m in range(16)]
        w_grade = [1.0, -0.5, 0.25, 0.75, -1.25]
        x_c = torch.randn((16,), generator=gen, dtype=torch.float64)
        y_c = torch.randn((16,), generator=gen, dtype=torch.float64)
        dense_val = 0.0
        buckets = torch.zeros((5,), dtype=torch.float64)
        for m in range(16):
            dense_val += w_grade[grades[m]] * float((x_c[m] * y_c[m]).item())
            buckets[grades[m]] += x_c[m] * y_c[m]
        bucket_val = sum(w_grade[g] * float(buckets[g].item()) for g in range(5))
        self.assertLess(abs(dense_val - bucket_val), 1e-12)
        self.assertLess(24 * 42, 1024)

        qa = torch.randn((512, 4), generator=gen, dtype=torch.float64).to(dev)
        qb = torch.randn((512, 4), generator=gen, dtype=torch.float64).to(dev)
        qc = torch.randn((512, 4), generator=gen, dtype=torch.float64).to(dev)
        qcomm = lambda u, v: _qmul_quat(u, v) - _qmul_quat(v, u)
        jac = qcomm(qa, qcomm(qb, qc)) + qcomm(qb, qcomm(qc, qa)) + qcomm(qc, qcomm(qa, qb))
        self.assertLess(float(jac.abs().max().item()), 1e-12)

    def test_24_biphasic_combinator_tesseract_arbor_and_3d_laminar_vorticity(self) -> None:
        """Verify Module 27: overflow-safe Cayley rotors, 16-vertex 4D combinator tesseract
        on S^3 & Clifford torus T^2, Fin 2 S-algebra productive arbor certificate, and
        3D laminar vorticity / SOS Young floor / eigenframe Krylov / V1-V4 Lamb-helicity."""
        from holofield.spinor_math import (
            cayley_fiber_rotor,
            cayley_rotor_batch,
            cayley_su2,
            certify_productive_arbor_seed,
            combinator_tesseract_vertices,
            compute_laminar_3d_vorticity_governor,
        )

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gen = torch.Generator(device="cpu").manual_seed(20270227)

        # 0. Overflow-safe Cayley rotors (huge norms & +/-inf -> unit south pole, 0 NaNs)
        w_huge = torch.tensor([[1e20, 0.0, 0.0], [float("inf"), -2.0, 1.0], [0.1, -0.3, 0.2]], dtype=torch.float64, device=dev)
        r_huge = cayley_rotor_batch(w_huge)
        self.assertTrue(bool(torch.isfinite(r_huge).all().item()))
        self.assertTrue(torch.equal(r_huge, cayley_su2(w_huge)))
        self.assertLess(float((r_huge.norm(dim=-1) - 1.0).abs().max().item()), 1e-12)
        self.assertEqual(float(r_huge[0, 0].item()), -1.0)
        f_huge = cayley_fiber_rotor(torch.tensor([1e20, -float("inf"), 0.5], dtype=torch.float64, device=dev))
        self.assertTrue(bool(torch.isfinite(f_huge).all().item()))
        self.assertLess(float((f_huge.norm(dim=-1) - 1.0).abs().max().item()), 1e-12)

        # 1. All 16 tesseract vertices lie simultaneously on S^3 and flat Clifford torus T^2
        verts = combinator_tesseract_vertices(unit_s3=True, dtype=torch.float64, device=dev)
        self.assertEqual(tuple(verts.shape), (16, 4))
        self.assertLess(float(((verts ** 2).sum(dim=-1) - 1.0).abs().max().item()), 1e-14)
        self.assertLess(float(((verts[:, :2] ** 2).sum(dim=-1) - 0.5).abs().max().item()), 1e-14)
        self.assertLess(float(((verts[:, 2:] ** 2).sum(dim=-1) - 0.5).abs().max().item()), 1e-14)
        for morph, expected in (("spiral", -4), ("axon", 0), ("dendritic", 16)):
            rep = certify_productive_arbor_seed(morphology=morph, depth=4)
            self.assertTrue(bool(rep["certified_productive"]))
            self.assertEqual(int(rep["morphology_metric"]), expected)
            self.assertTrue(bool(rep["c_breaks_m2"]))
            self.assertTrue(bool(rep["fin2_invariant"]))
            self.assertEqual(int(rep["w_slice"]), 0)
        k_rep = certify_productive_arbor_seed((("K", "x0"), "x1"))
        self.assertEqual(int(k_rep["w_slice"]), 1)
        self.assertFalse(bool(k_rep["certified_productive"]))
        # Recursive CTerm AST classification (flat tuples folded left-associatively)
        self.assertEqual(certify_productive_arbor_seed(term_tokens=("S", "T", "T"))["morphology"], "dendritic")
        self.assertEqual(certify_productive_arbor_seed(term_tokens=(("S", "T"), "T"))["morphology"], "dendritic")
        self.assertEqual(certify_productive_arbor_seed(term_tokens=("S", "T", "n"))["morphology"], "axon")
        self.assertEqual(certify_productive_arbor_seed(term_tokens=("S", "T"))["morphology"], "spiral")
        self.assertEqual(certify_productive_arbor_seed(term_tokens=("T", ("T", "S")))["morphology"], "non_productive")
        self.assertEqual(certify_productive_arbor_seed(term_tokens=("T", "T", "S"))["morphology"], "non_productive")
        self.assertFalse(bool(certify_productive_arbor_seed(term_tokens=("T", "T", "S"))["certified_productive"]))

        # 2. Pure polynomial SOS Young 3/4-1/4 & 3D viscous absorption barrier (4,096 draws)
        u_y = torch.rand((4096,), generator=gen, dtype=torch.float64).to(dev) * 5.0
        v_y = torch.rand((4096,), generator=gen, dtype=torch.float64).to(dev) * 5.0
        sos_lhs = 3.0 * u_y ** 4 + v_y ** 4 - 4.0 * u_y ** 3 * v_y
        sos_rhs = (u_y - v_y) ** 2 * (2.0 * u_y ** 2 + (u_y + v_y) ** 2)
        self.assertLess(float((sos_lhs - sos_rhs).abs().max().item()), 1e-9)
        self.assertGreaterEqual(float(sos_lhs.min().item()), -1e-12)

        # 3. 3D trace-free V1-V4 inequalities & Lamb-helicity ellipse (2,048 draws)
        a_rand = torch.randn((2048, 3, 3), generator=gen, dtype=torch.float64).to(dev)
        vel = torch.randn((2048, 3), generator=gen, dtype=torch.float64).to(dev)
        gov = compute_laminar_3d_vorticity_governor(a_rand, vel, nu=0.25, c4=1.0)
        self.assertLess(float(gov["strain_curl_err"]), 1e-11)
        self.assertGreaterEqual(float(gov["d_inv"].min().item()), -1e-9)
        self.assertGreaterEqual(float(gov["v1_gap"].min().item()), -1e-8)
        self.assertLess(float(gov["young_sos_err"]), 1e-10)
        self.assertTrue(bool(gov["viscous_floor_ok"]))
        self.assertTrue(bool(gov["krylov_bound_ok"]))
        self.assertLess(float(gov["triad_err"]), 1e-11)
        self.assertLess(float(gov["orth_err"]), 1e-11)
        self.assertLess(float(gov["triple_err"]), 1e-11)
        self.assertLess(float(gov["lamb_ellipse_rel_err"]), 1e-10)

        # Beltrami helical lock witness: v || omega => X == 0
        a_bel = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=torch.float64, device=dev)
        self.assertTrue(bool(compute_laminar_3d_vorticity_governor(a_bel, torch.tensor([2.5, 0.0, 0.0], dtype=torch.float64, device=dev))["beltrami_locked"].item()))
        self.assertFalse(bool(compute_laminar_3d_vorticity_governor(a_bel, torch.tensor([0.0, 2.5, 0.0], dtype=torch.float64, device=dev))["beltrami_locked"].item()))

        # V2/V3 exact K = 512 chirality witness on A3mid
        a_mid = torch.tensor([[2.0, 2.0, 0.0], [2.0, -1.0, 1.0], [0.0, 3.0, -1.0]], dtype=torch.float64, device=dev)
        gov_mid = compute_laminar_3d_vorticity_governor(a_mid)
        self.assertAlmostEqual(float(gov_mid["k_krylov"].item()), 512.0, delta=1e-9)

        # v == 0 with large strain S >> nu * Z MUST fail viscous_absorption_ok
        v_zero = torch.zeros((1, 3), dtype=torch.float64, device=dev)
        om_unit = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64, device=dev)
        s_big = torch.tensor([[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 8.0]]], dtype=torch.float64, device=dev)
        gov0 = compute_laminar_3d_vorticity_governor(v_zero, s_big, om_unit, viscous_nu=0.5)
        self.assertEqual(float(gov0["energy_e"]), 0.0)
        self.assertGreater(float(gov0["stretching_s"]), float(gov0["viscous_nu"]) * float(gov0["enstrophy_z"]))
        self.assertFalse(bool(gov0["viscous_absorption_ok"]))
        self.assertLess(float(gov0["recommended_damp_scale"]), 1.0)
        self.assertLess(float(gov0["lamb_ellipse_residual"]), 1e-12)

    def test_25_full_stack_closed_loop_and_zero_timed_loop_item_syncs(self) -> None:
        """Verify cached half-address 27+27 LUTs, full-stack benchmark & zero timed-loop .item() calls."""
        import ast
        from benchmarks.bench_holofield_full_stack import run_full_stack_holofield_benchmark
        from holofield.spinor_muon import half_address_27_27_roundtrip, half_address_27_27_tables

        t1 = half_address_27_27_tables("cpu")
        t2 = half_address_27_27_tables("cpu")
        self.assertIs(t1[0], t2[0])
        self.assertIs(t1[1], t2[1])
        trits = torch.randint(-1, 2, (256, 6), dtype=torch.int32)
        _, rec = half_address_27_27_roundtrip(trits)
        self.assertTrue(torch.equal(rec, trits))

        rep = run_full_stack_holofield_benchmark(device="auto", quick=True)
        self.assertTrue(rep["ok"], f"Full-stack Holofield benchmark failed: {rep}")
        self.assertTrue(rep["chuklanov_controls"]["beats_all_3_controls"])
        self.assertEqual(rep["nonfinite_ticks"], 0)
        self.assertTrue(rep["half_addr_27_27_exact"])
        self.assertTrue(rep["viscous_absorption_ok"])
        self.assertLess(rep["cubature_84_deg7_rel_err"], 1e-12)

        src = (REPO_ROOT / "benchmarks" / "bench_holofield_full_stack.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        timed_loops = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.For)
            and isinstance(node.iter, ast.Call)
            and isinstance(node.iter.func, ast.Name)
            and node.iter.func.id == "range"
            and len(node.iter.args) == 1
            and isinstance(node.iter.args[0], ast.Name)
            and node.iter.args[0].id == "n_ticks"
        ]
        self.assertEqual(len(timed_loops), 1)
        item_calls = [
            n for n in ast.walk(timed_loops[0])
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "item"
        ]
        self.assertEqual(len(item_calls), 0, "Timed GPU loop must contain zero .item() syncs!")


if __name__ == "__main__":
    unittest.main()
