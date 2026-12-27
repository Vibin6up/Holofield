# HolofieldInvariants (Lean 4.14.0)

Self-contained, zero-Mathlib, machine-checked invariant proofs for `Holofield` (`Apache-2.0`, `Copyright 2026 Vibin6up`):

- **`SU2CayleyNorm.lean`**: Euler 4-square identity (`qmul_normSq`), exact zero-SFU Cayley rotor unit-sphere invariance (`cayley_rotor_normSq`, `cayley_step_preserves_scaled_norm`), and right `U(1)` Hopf fiber invariance (`hopf_fiber_normSq`).
- **`JointNullspace.lean`**: `AlphaEdit` rank-1 nullspace zero-interference (`alphaedit_zero_interference`) and Dual `GradMax` exact Step-0 zero-shock birth (`dual_gradmax_zero_step0_shock`).
- **`RNSClockPeriod.lean`**: Exact odd-prime clock product and LCM (`111,546,435`) and full CRT collision-freedom across `[0, 111,546,435)` (`rns_crt_collision_free`).
- **`GudermannianBridge.lean`**: Zero-SFU Gudermannian–Cayley `H^3 -> SU(2)` unit-norm identity (`gc_cayley_normSq`) and strict positive tree-depth bound under `c||y||^2 <= 0.995` (`gc_positive_depth_clamp`).

## Build & Verify Offline

```bash
cd lean/HolofieldInvariants
lake build
```

Zero `sorry`, zero `axiom`, zero `admit`. See `SPEC_LOCK.json` for SHA-256 digests and theorem inventory.
