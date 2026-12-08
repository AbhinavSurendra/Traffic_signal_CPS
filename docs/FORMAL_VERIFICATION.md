# Bounded formal verification of the frozen traffic controller

## Scope and specifications

This is a **local, exact-real verification study**, not new RL training, a CARC
workload, a proof about real roads, or a proof of IEEE-754 execution. It retains
the original isolated two-approach, ten-cell CTM, checkpoint and preprocessing.
The corridor/freeway models and historical class manuscript are unchanged.

We distinguish four obligations:

| ID | Quantified property | Method |
|---|---|---|
| P1 | For all physical initial densities, nonnegative queues/arrivals and discharge caps in `[0, capacity]`, one CTM step preserves `0 <= rho <= jam`, `q >= 0` and exact vehicle conservation. | Negated rational linear-arithmetic SMT queries; induction gives all-step invariance. |
| P2 | Every legal request sequence respects the signal automaton, and each approach receives an actual green service interval within 50 intervals. | Exhaustive reachable phase/clock graph; longest path after deleting service edges. |
| P3 | Every exact-real evaluation of the frozen network over an observation box selects an action in the computed action set. | Rational affine/ReLU interval propagation, preserving the stored weights exactly and rounding bounds outward. |
| P4 | `G_[0,H] (q_A <= 45 and q_B <= 45)` for every initial state, observed-rate value and arrival sequence in a declared bounded domain. | Product of P3's possible actions, the timed automaton and monotone CTM reachable boxes. |

Queue storage refers to the prototype's **virtual source-queue warning threshold**,
not a geometrically validated road-spillback or crash-safety specification.
The service property is an opportunity, not complete discharge or a vehicle's
maximum delay. Its clock is the actual service applied **during** each interval,
not the signal state returned after that interval.

### Assumptions

- The one-second decision/physics step, default triangular fundamental diagram,
  nonconflicting two-approach geometry and signal guards are retained. Exact CFL
  and physical configuration assumptions are checked, without float tolerances.
- Configured decimal numbers are interpreted as rationals. Stored float32 neural
  weights are interpreted as their exact dyadic values. Affine operations and
  ReLUs subsequently use real arithmetic; the original finite `-1e9` mask and
  keep-on-equal-logit tie rule are modeled.
- Each per-step arrival count is in `dt * [rate_lo, rate_hi]`. Observed present
  rates range independently in the same box. This deliberately overapproximates
  their coupling; it does not provide future-arrival information to the policy.
- Actual Poisson counts are **not** deterministically bounded by their intensity.
  P4 therefore does not cover all Poisson realizations. No universal finite queue
  bound is possible under that unbounded-support disturbance model.
- The bounded study uses fixed known physical parameters, uncertain initial
  densities/queues and uncertain arrivals. It does not identify unknown parameters
  or claim an adaptive-MPC or infinite-horizon DQN stability theorem.

## Relation to Savla's work

[Li–Savla, ramp metering, v3 (2025)](https://arxiv.org/html/2308.05265v3)
develops set-membership estimation and mixed-monotone MPC bounds. Its stability
results require controller, terminal-set, horizon and demand conditions; the
analysis assumes constant demand and unbounded ramps. Section 4.2's embedding
distinguishes positive and negative state effects, including capacity drop.
We recreate the known-parameter, zero-metering, two-cell specialization of its
equation (14), with `v=2/5`, `w=1/5`, jam count `15`, capacity `2`, retained
capacity multiplier `alpha=4/5` and **continuing** fraction `beta=9/10`.
Here alpha is not the fraction lost, and beta is not `srm`'s off-ramp split.
The zero metering input satisfies the actual-release-equals-input condition.
We check containment and the first-/second-argument monotonicity obligations
over all physically admissible states for these fixed parameters. This is a
kernel reproduction, **not** reproduction of the complete Set-PC controller,
adaptive estimator, parameter-identification result or paper's figures.

[Li–Savla, signal timing (2025)](https://arxiv.org/html/2503.10934v1)
uses augmented queue bounds, active parameter identification and a one-step MPC
with an input-to-state practical-stability result. Its queue dynamics and
phase-split controls differ from our spatial CTM and keep/switch DQN. This
motivates tracking uncertainty explicitly; its theorem is not imported here.

The abstraction/temporal-logic connection is also developed by
[Coogan, Gol, Arcak and Belta (2016)](https://coogan.ece.gatech.edu/papers/coogan2015trafficltl.html).
That is related work, **not a Savla-authored result**. We verify a prescribed
controller; we do not implement their general LTL synthesis procedure.

## Why the feedback extension is sound

For a fixed served approach, the root CTM is order-preserving. The SMT check
includes source admission, triangular sending/receiving branches and downstream
saturation. Increasing current density, queue and arrivals, or decreasing the
saturation cap, cannot decrease the next state. The supplied parameters allow
`dt*max(v,w) <= dx`; the stronger `dt*(v+w) <= dx` is not needed for this root
triangular CTM. This is not a claim about all merge/diverge/capacity-drop models.

For each reachable `(phase, clock)`:

1. Convert its physical box to an observation box, retaining density scaling,
   clipped queues, rate inputs, one-hot phase and elapsed-green normalization.
2. Bound the final-layer logit **difference directly**, preserving its shared
   affine terms instead of subtracting two independent output intervals.
   If `Q_switch - Q_keep > 0` everywhere, retain
   switch; if it is `<= 0` everywhere, retain keep. Otherwise retain both.
   First certify valid logits exceed the finite mask sentinel. Legal forced
   actions can then be used independently of uncertain preference logits.
   For the initial box only, also encode all frozen affine/ReLU layers in SMT.
   Interval-derived hidden-unit bounds simplify provably active/inactive ReLUs.
   An UNSAT opposite-action query supplies a reusable action certificate only
   for that exact observation box; other boxes still retain all unresolved
   actions. Each query has a five-second solver budget. A SAT midpoint query
   is a valid counterexample to a proposed uniform action, not a proof about
   the rest of the box.
3. Propagate lower and upper physical corners for **each retained action**.
   Round lower bounds downward and upper bounds upward on a `2^-40` lattice.
   Intersect with the already-proved physical invariant.
4. Merge only boxes with the same resulting signal phase/clock, by componentwise
   hull. Never propagate only one nominal DQN trajectory or one state-dependent
   schedule as if it covered the whole domain.

Induction establishes containment: every concrete real-model state belongs to
one abstract box initially; P3 retains its actual action; monotonicity contains
its successor; rounding/intersection and hulls preserve containment. Taking the
largest upper source queue over **all states 0 through H inclusive** proves P4
when its margin is nonnegative. State-dependent schedules need not themselves be
monotone, because their possible actions are explicitly branched.

Intervals overapproximate correlations and can become loose. A negative bound
is not evidence of failure. A box budget or unsupported mask condition yields
`inconclusive`, never `proved` or `refuted`.

## Status and counterexample semantics

- **Proved:** a negated SMT obligation is UNSAT, the finite graph is exhausted,
  or the entire reachable enclosure satisfies the bounded queue specification.
- **Refuted:** a SAT assignment violates the stated algebraic property, or an
  exact concrete frozen-policy trajectory inside the specified domain exceeds
  the queue limit. The latter trace is also replayed against the unmodified
  float64 CTM/float32 PyTorch policy, recording action agreement, state error
  and conservation residuals. Replay is an independent consistency check, not
  a proof that all floating-point executions satisfy the mathematical theorem.
- **Inconclusive:** the sound enclosure crosses the threshold without a concrete
  violation, a solver times out, or an abstraction budget is exhausted.

The capacity-drop negative control asks whether the reproduced freeway map is
ordinarily monotone. Increasing upstream count from `5` to `5.1` crosses the
drop threshold and reduces downstream inflow. A counterexample is expected:
the two-argument embedding, not ordinary state ordering, is needed. Likewise a
deliberately insufficient box budget must return inconclusive.

## Prespecified bounded panel and reproduction

All three domains start in A green at age 8; horizon is 16 one-second steps.
Within a row, each listed interval applies independently to both approaches and
to every road cell. No new checkpoint selection, training or grid expansion is
part of this study.

| Domain | Each density (veh/m) | Each source queue (veh) | Observed rate / bounded arrival (veh/s) |
|---|---|---|---|
| Light | `[0, .005]` | `[0, 1]` | `[.08, .12]` |
| Near storage | `[.025, .035]` | `[43, 44.5]` | `[.2, .3]` |
| Congested | `[.12, .15]` | `[40, 42]` | `[.1, .2]` |

Use a local Python environment; no cluster software is called:

```bash
python -m pip install -r requirements-formal.txt -e './ramp_metering[dev]'
python -m pytest -q tests/test_formal.py
python scripts/formal_verification.py --output outputs/formal-verification-new
python -m pytest -q
```

The output directory must be new. Each run stores standalone negated SMT-LIB
queries, exact enclosure/witness coordinates, network pruning counts, independent
replay checks, checkpoint/source hashes, packages and all fourteen original
snapshot checksums. Recheck a query with `z3 path/to/query.smt2`; UNSAT refers to
that query's assumptions and negated conclusion, not a universal product claim.
The [archived study](../outputs/investigation/formal_verification/README.md)
contains the measured outcomes; `INVESTIGATION.md` §16 records interpretation.

## What this does not verify

We do not prove DQN convergence, optimality, reward alignment, arbitrary-demand
queue stability, end-to-end software or hardware correctness, floating-point
roundoff safety, a PDE discretization error bound, real-road safety, or properties
of the coupled corridor/freeway or unimplemented adaptive MPC. Mathematical
CTM model verification and frozen-policy verification are separate from proving
that RL training necessarily produces a safe controller. A future fruitful step
would be a robust invariant-set/safety-filter construction, but that is outside
this bounded milestone and would change the controller.
