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

## Ramp metering at the corridor exit (7 Dec 2026)

The two-intersection corridor (INVESTIGATION.md §12) sends J2's mainline discharge into an
unrestricted sink. In LA such an arterial often ends at a freeway on-ramp; Lankershim Blvd and
US-101, both NGSIM sites, meet at one interchange. `traffic_cps/ramp_corridor.py` replaces the
sink with a metered on-ramp that holds `storage` vehicles. When the ramp is full, J2's mainline
green can discharge only into the space the meter frees. The queue then spills back through A2
to J1, the same downstream-supply mechanism §12 found behind blocked greens and action reversals.

**Setup.** Coordinated fixed time from §12 (24 s green, J2 advanced 48 s); storage 20 vehicles
(about 150 m, one lane); merge capacity 0.5 veh/s; queue override at 80% of storage. The arrival
streams are §12's test streams (seeds 6101–6112, same generator), so results pair with §12.
Without an override, the model is order-preserving for a fixed plan, so a certificate covers
whole demand envelopes. Six new tests (`tests/test_ramp_corridor.py`) check:

* the exact match with `Corridor` when the ramp never binds;
* network mass balance including the ramp;
* the storage bound;
* blocking and release;
* order preservation;
* soundness of the certificate against random arrivals and merge capacity.

Run: `python scripts/ramp_corridor_study.py` → `outputs/investigation/ramp_corridor/`.

**Results.**

* *The spillback chain, timed.* With constant heavy demand (0.23 veh/s per source) and a
  0.15 veh/s meter, the ramp fills at 256 s and J2's green is blocked from the same second. J1's
  green is blocked from 311 s, 55 s later, because A2 has filled. Street vehicle-time rises from
  12,059 to 17,185 vehicle-s over 600 s. (`benchmark.png`)
* *Override protects the street by giving up metering.* On the 12 paired heavy streams:

  | Meter | Extra street vehicle-s vs open sink [95% CI] | J2 / J1 blocked green (s) | Override active (s) | Peak freeway inflow (veh/min) |
  |---|---|---|---|---|
  | 0.10 veh/s | +10,244 [9,558, 10,826] | 117 / 112 | – | 6.0 |
  | 0.10 + override | 0 | 0 / 0 | 129 | 14.6 |
  | 0.15 veh/s | +4,087 [3,419, 4,656] | 64 / 59 | – | 9.0 |
  | 0.15 + override | 0 | 0 / 0 | 75 | 14.5 |
  | 0.20 veh/s | +52 [21, 86] | 3 / 0 | – | 12.0 |
  | No meter | 0 | 0 / 0 | – | 14.6 |

  With override, street cost equals the open sink exactly. The freeway, however, receives the
  same peak inflow as with no meter. That is the field trade-off (Kan et al.) reproduced in your
  corridor. (`tradeoff.png`, `paired.csv`, `means.csv`)
* *A certified street–freeway contract.* For each meter rate, `certificate.png` gives the largest
  mean demand (±10%, merge capacity 0.45–0.5 veh/s) for which the ramp provably never limits J2:

  | Meter (veh/s) | Certified demand, 10 min | Certified demand, 30 min |
  |---|---|---|
  | 0.10 | 0.1150 | 0.0975 |
  | 0.15 | 0.1600 | 0.1425 |
  | 0.20 | 0.2025 | 0.1875 |

  Above about 0.232 veh/s (J2's mainline service under the 24 s plan), no demand can fill the
  ramp. The longer the horizon, the closer the certified demand gets to u/(1+ε). Your heavy regime
  (0.23) therefore admits no meaningful metering under this signal plan without blocking J2; the
  moderate regime (0.16) needs u ≥ 0.15 for 10 minutes.

**What this means.** The corridor's controllers assume an unblocked sink, and the ramp's storage
spec is exactly what guarantees that assumption: an assume–guarantee contract between the street
and the freeway. The certificate says when the contract holds. When demand exceeds it, the excess
must wait somewhere: on the ramp (spillback), on A2 and A1 (blocked greens), or on the freeway
(override). Choosing where is a control and specification question, not a modeling detail.

**Proposed bounded next study (for owner review; nothing here changes the existing scope).**

1. *Signal–meter coordination.* Give J2 (and optionally J1) a ramp-aware rule. For example, when
   the certified margin shrinks, shift green to B2 so that A2 holds the excess instead of the ramp
   overflowing. Compare it with override and with a fixed meter on the same paired streams, using
   three costs: street, ramp and freeway inflow.
2. *Close the freeway loop.* Feed the ramp release into the `ramp_metering/` freeway model, with
   its capacity drop, so that metering has a measurable benefit and the system optimum exists.
3. *Information.* J2's local observation does not include the ramp queue. Repeat §12's matched
   test: identical J2 input, ramp empty vs nearly full, and check whether the frozen policies
   (and §14's augmented observations) respond.
4. *Feedback certificates.* Extend the certificate from fixed plans to the ramp-aware rule by
   bounding its actions over the state envelope.

Stop after items 1 and 2 on the two-junction corridor. Larger networks and training belong to a
later review.

## Sources

* Li & Savla 2023/2025, [arXiv 2308.05265](https://arxiv.org/abs/2308.05265); Li & Savla 2025,
  [arXiv 2503.10934](https://arxiv.org/abs/2503.10934)
* Coogan & Arcak, [Freeway traffic control from LTL specifications](https://coogan.ece.gatech.edu/papers/coogan2014iccps.html), ICCPS 2014
* Mehr et al., [Stochastic predictive ramp metering from STL](https://people.eecs.berkeley.edu/~sseshia/pubs/b2hd-mehr-acc17.html), ACC 2017
* Sadraddini & Belta, [Formal guarantees in data-driven identification and control](https://calinbelta.com/wp-content/uploads/2023/12/formal-guarantees-in-data.pdf), HSCC 2018
* Kan, Lu, Skabardonis, [queue override and merge capacity](https://escholarship.org/uc/item/8vb9g0dn)
* Full bibliography: [`ramp_metering/reports/refs.bib`](ramp_metering/reports/refs.bib)
