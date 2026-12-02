# Model and embedding

Everything here matches `src/srm/ctm.py` and `src/srm/embedding.py`. If you change one, change the other.

## Cell transmission model (CTM)

Line of N cells, time step Δt (10 s in the toy config). State x = (n, q, q_up): vehicles per cell,
on-ramp queues (ramp i merges into cell i), upstream mainline queue. Parameters per cell, in
per-step units: free-flow fraction v = v_f Δt / L, wave fraction w, sending capacity Fs, receiving
capacity Fr (same physical capacity, kept separate on purpose), jam vehicles n̄, off-ramp split β
at the end of the cell. Input u = metering rates (veh/step).

```
S_i   = min(v_i n_i, Fs_i)
R_i   = max(0, min(Fr_i, w_i (n̄_i − n_i)))
r_i   = min(u_i, q_i, R_i)                         ramps have priority at the merge
a_i   = max(R_i − r_i, 0)
φ_i   = min(S_i, a_{i+1} / (1 − β_i)),   φ_{N−1} = min(S_{N−1}, F_out)
g_up  = min(q_up, F_in, a_0)
n_i⁺  = n_i + (1 − β_{i−1}) φ_{i−1} + r_i − φ_i     (cell 0: g_up + r_0 − φ_0)
q_i⁺  = q_i + d_i − r_i,      q_up⁺ = q_up + d_up − g_up
```

Plant only: **capacity drop**. A cell above critical discharges (1 − δ) times its downstream
boundary capacity. This is what makes metering worthwhile in E1.

## Two monotonicity facts

1. **State.** If v_i + w_i ≤ 1 and β_i < 1, x ↦ x⁺ is order-preserving: every partial derivative
   (where it exists) is ≥ 0. The diagonal term for n_i is ≥ 1 − v_i − w_i (outflow grows at rate ≤ v,
   inflow shrinks at rate ≤ w). All cross terms are ≥ 0: more upstream vehicles push more in; more
   downstream vehicles hold more back. `ParamBox.check_monotone` enforces the condition; pick Δt
   small enough.
2. **Parameters.** Each flow is monotone in each lifted parameter:
   * inflow to cell i grows with v_{i−1}, Fs_{i−1}, Fr_i, w_i, F_in and shrinks with β_{i−1};
   * outflow φ_i grows with v_i, Fs_i, Fr_{i+1}, w_{i+1}, β_i, F_out;
   * the ramp release r_i grows with Fr_i, w_i.

Lifting Fs and Fr apart is what makes (2) hold: the same physical capacity enters n_i⁺ with a
plus sign (as receiving capacity) and a minus sign (as sending capacity).

## Four-corner embedding

Because the signs depend only on *inflow vs outflow*, four parameter corners cover every cell at once:

| corner | v, w, Fs, Fr, F_in, F_out | β | used for |
|---|---|---|---|
| A | low | high | smallest inflows |
| B | high | high | largest outflows and releases |
| C | high | low | largest inflows |
| D | low | low | smallest outflows and releases |

```
n⁺_lo = n_lo + inflow(x_lo; A) − φ(x_lo; B)      q⁺_lo = q_lo + d_lo − r(x_lo; B)
n⁺_hi = n_hi + inflow(x_hi; C) − φ(x_hi; D)      q⁺_hi = q_hi + d_hi − r(x_hi; D)
```

**Soundness sketch.** Fix corners A and B. h(x) = n_i + inflow_i(x; A) − φ_i(x; B) is
order-preserving in x (same argument as fact 1, using v_hi + w_hi ≤ 1). For any θ in the box and
x ≥ x_lo: n_i⁺(x, θ) ≥ h(x) ≥ h(x_lo), because inflow_i(x, θ) ≥ inflow_i(x, A) and
φ_i(x, θ) ≤ φ_i(x, B). Same for the upper bound and the queues. Parameters may even change
from step to step inside the box. `tests/test_embedding.py` checks this numerically, with tied
and untied capacities.

This is a *specific* mixed-monotone decomposition for this CTM. Li & Savla (arXiv 2308.05265)
build their own embedding. Comparing the two is part of D1.

## Open items (owners in DELIVERABLES.md)

| id | item | why it matters |
|---|---|---|
| M1 | Capacity drop is not in the embedding | Sound fix: widen the Fs box down to (1 − δ)·boundary capacity for cells that may be congested |
| M2 | Lower bounds are loose near the bottleneck (E2, `tube.png`) | Free-flow and congested regimes split between corners. Try tighter decomposition functions, box splitting, or shorter horizons with measurement updates |
| M3 | Feedback inside the tube | The embedding takes an open-loop u. For a feedback law, bound u over [x_lo, x_hi] first |
| M4 | One-step lag at queues | Ramp and upstream queues release only what was queued at the start of the step. Adds about one step of demand to every queue |
| M5 | LP relaxation in `NominalLPMPC` | The relaxed CTM may plan to hold back mainline flow (mainline metering, which does not exist). The plant ignores that, but the plan's cost is optimistic |
