# Specifications

Written with the small STL evaluator in `src/srm/stl.py`; definitions live in `src/srm/specs.py`.

```
φ_storage  = G ( ⋀_r  q_r(t) ≤ Q̄_r )
φ_recovery = G ( clear(t) → F_[0,τ] ⋀_i n_i(t) ≤ n_crit,i )
φ          = φ_storage ∧ φ_recovery
```

* `q_r`: queue on ramp r; `Q̄_r`: its storage (vehicles before the queue reaches the arterial).
* `clear(t)`: true at the step an incident is cleared (exogenous, known to the evaluator).
* `τ`: allowed recovery time (15 min in the toy config).

## Robustness

Quantitative semantics (Donzé & Maler 2010), in vehicles. `ρ ≥ 0` means satisfied with margin
ρ. Temporal windows that run past the end of the run are truncated, so ignore the last τ steps
or extend the horizon.

## Checking a whole tube at once

Every atom declares `mono="dec"`: its margin shrinks when vehicles or queues grow. STL operators
(min, max, sliding min/max) are monotone in the atom values. So evaluating the formula on the
**upper** trajectory of the embedding gives a lower bound on the robustness of **every**
trajectory in the tube:

```python
rho_lb = spec.rho_lower(lo_traj, hi_traj)[0]   # >= 0  ->  certified for the whole parameter box
```

This one fact is the bridge between Savla's estimator and the formal-methods side of the project.

## Encoding in an optimiser (D4)

* Storage is a safety property: linear constraints `q_hi[k, r] <= Q̄_r` on the upper system.
* Recovery has an "eventually" inside "always": one binary per step of the window (big-M), or
  use `stlpy` (Kurtz & Lin, L-CSS 2022) for an encoding with fewer binaries.
* Report the slack, or the certified ρ, as the controller's certificate at every step.

## Adding a spec

1. Write an `Atom` with the right `mono` flag (check: does the margin shrink as the state grows?).
2. Compose it with `Always`, `Eventually`, `And`, `Or`, `Implies` (antecedent must be a `Flag`).
3. Add a sign test in `tests/test_stl.py` with one satisfying and one violating trajectory.
