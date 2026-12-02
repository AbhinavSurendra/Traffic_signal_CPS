# Research directions: follow-ups to Prof. Savla's work (Dec 2026)

After the meeting with Prof. Ketan Savla we scoped which follow-up to his work is fastest given
a formal-methods and PDE background. **Recommendation: spillback-safe adaptive ramp metering
from temporal-logic specifications**, built in [`ramp_metering/`](ramp_metering/). This file
records the scoping and how it connects to the signal-control work at the repo root.

## The recommended problem

Extend Li & Savla's output-feedback adaptive MPC for ramp metering
([arXiv 2308.05265](https://arxiv.org/abs/2308.05265)). Their guarantee is bounded queues, under
constant demand and **unbounded on-ramps**. We replace it with a formal specification that holds
for unknown parameters and sparse sensors:

```
φ = G( ⋀_r q_r ≤ Q̄_r )  ∧  G( clear → F_[0,τ] ⋀_i n_i ≤ n_crit,i )
```

The first part means ramp queues never spill onto the arterial. The second means the freeway
returns to free flow within τ of an incident clearing. The mixed-monotone embedding his estimator
already uses gives worst-case bounds. Because every atom of φ is monotone in the state, checking φ
on the upper bound certifies the whole uncertainty set.

Why it is the fastest follow-up:

* It reuses his model and estimator.
* It covers three meeting topics at once: robustness, street–freeway interaction and formal
  specification.
* Field data motivate it: queue override costs about 10% of bottleneck discharge
  ([Kan et al.](https://escholarship.org/uc/item/8vb9g0dn)).

Plan, owners and acceptance criteria: [`ramp_metering/DELIVERABLES.md`](ramp_metering/DELIVERABLES.md)
(D0–D6). First results: [`ramp_metering/README.md`](ramp_metering/README.md).

## Savla's recent work

| Date | Paper | Gap we can use |
|---|---|---|
| Nov 2026 | [Rostomyan, Savla, Ioannou: coupled CBF, deadlock-free conflict resolution](https://arxiv.org/abs/2611.16218) | 2-robot simulations only; not applied to vehicles (on-ramp merging) |
| 2026 | [METRANS PSR-26-18: mixed modes on signalized networks](https://metrans.org/research/traffic-flow-management-for-mixed-modes-on-signalized-networks) | Transit signal priority project starting Jan 2027; model not public yet |
| Mar 2025 | [Li & Savla: adaptive MPC for signal timing, unknown demand and parameters](https://arxiv.org/abs/2503.10934) | Open: time-varying parameters, output feedback, stochastic queues |
| 2023–2025 | [Li & Savla: output-feedback adaptive MPC for ramp metering](https://arxiv.org/abs/2308.05265) | Unbounded on-ramps, constant demand, boundedness as the only goal |
| 2023 | [Pooladsanj, Savla, Ioannou: ramp metering under vehicle safety constraints](https://arxiv.org/abs/2207.02360) | Safety per vehicle; no macroscopic specification |

## Candidate problems, ranked by time to first result

| # | Problem | Builds on | Main risk |
|---|---|---|---|
| 1 | Spillback-safe adaptive ramp metering from STL (**chosen**) | Li & Savla ramp metering | Overlap with Sadraddini & Belta (HSCC 2018); check first |
| 2 | CBF merging control for N vehicles at an on-ramp | Rostomyan, Savla, Ioannou | Microscopic only; little PDE content |
| 3 | LWR (PDE) version of the bounds in #1 | CTM–LWR link; Yu & Krstic adaptive ARZ | Theory may not close in a term |
| 4 | STL transit signal priority | His 2027 transit project; signal MPC | His corridor model is not available yet |
| 5 | Certified lane-change advice | Multi-lane macroscopic models | Far from his recent papers |
| 6 | Quantum airline scheduling (Lidar) | His draft | Blocked until we receive the draft |

## How this connects to the signal-control work in this repo

**1. Certified spillback for fixed signal plans (done on this branch).** `AGENTS.md` notes that the
STL-style monitors are empirical tests, not proof of bounded queues. For a *fixed* schedule the
two-approach CTM in `traffic_cps/core.py` is monotone. Two fluid simulations, one with all-low
and one with all-high inputs, therefore bound every trajectory with per-step arrivals in a rate
envelope and saturation in an interval. Code: `traffic_cps/certify.py`; tests:
`tests/test_certify.py`; run: `python scripts/certify_fixed_time.py`. For the validation-tuned
fixed-time plan (g = 24 s, saturation up to 3% low), the 45-vehicle limit is certified:

| Horizon | ±0% demand | ±5% | ±10% |
|---|---|---|---|
| 300 s (episode length) | 0.415 veh/s | 0.395 | 0.375 |
| 30 min | 0.250 | 0.240 | 0.230 |

Over 300 s, then, the fluid model cannot spill back anywhere in the report's demand range
(0.18–0.29 veh/s). In those episodes spillback comes from Poisson bursts or from the controller,
not from mean demand. The certificate does **not** cover feedback policies (max-pressure, DQN,
closed-loop planner), whose schedule depends on the state, or arrival counts outside the
envelope.

**2. Robust planner (next, small).** `traffic_cps/planner.py` already enumerates every legal
schedule. Scoring each schedule by its *upper-bound* cost and queue, instead of the nominal one,
gives a planner whose committed schedule carries a certificate. That turns item 1 into a
controller.

**3. Model-based baseline for the DQN.** Li & Savla's signal-timing adaptive MPC
(arXiv 2503.10934) learns saturation flows in finite time. It is a principled comparison point
next to max-pressure.

**4. Street–freeway coupling.** The intersection's departures are the demand of an on-ramp in
`ramp_metering/`. Coordinating the signal with the ramp meter under the storage spec is the
"street–freeway interaction" topic from the meeting.

## Sources

* Li & Savla 2023/2025, [arXiv 2308.05265](https://arxiv.org/abs/2308.05265); Li & Savla 2025,
  [arXiv 2503.10934](https://arxiv.org/abs/2503.10934)
* Coogan & Arcak, [Freeway traffic control from LTL specifications](https://coogan.ece.gatech.edu/papers/coogan2014iccps.html), ICCPS 2014
* Mehr et al., [Stochastic predictive ramp metering from STL](https://people.eecs.berkeley.edu/~sseshia/pubs/b2hd-mehr-acc17.html), ACC 2017
* Sadraddini & Belta, [Formal guarantees in data-driven identification and control](https://calinbelta.com/wp-content/uploads/2023/12/formal-guarantees-in-data.pdf), HSCC 2018
* Kan, Lu, Skabardonis, [queue override and merge capacity](https://escholarship.org/uc/item/8vb9g0dn)
* Full bibliography: [`ramp_metering/reports/refs.bib`](ramp_metering/reports/refs.bib)
