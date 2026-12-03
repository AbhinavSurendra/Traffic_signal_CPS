# Verification and follow-up investigation (2 Dec 2026)

This note accompanies [`REPORT.md`](REPORT.md) and does not replace it. `outputs/final/` is the
report's snapshot and is unchanged. New results are in `outputs/investigation/`; code changes are
listed in [`CHANGELOG.md`](CHANGELOG.md). All runs used the CTM, signal rules, demand profiles,
seeds and training budget of the report.

**Summary.**

1. **The snapshot reproduces exactly.** Two defects were found and fixed: rounding in the reduced
   Bellman model, and a stress test that wrote into the snapshot (§1–2).
2. **When positions change the optimal switch.** An exact full-CTM planner answers this. The
   answer is a parameter-free delay rule: wait for a green-side platoon only if it arrives within
   τ\* = n_A(2L + (g_min − n_B/μ)⁺)/(n_A + n_B). Request the switch for a red-side platoon within
   the lost time L of its arrival. The rule matches the exact boundary within 1 s in 97.5% of
   matched states (§3).
3. **What positions are worth in closed loop.**
   * About 5% of total vehicle-time on 150–600 m roads. As a share of signal delay, it is 8–18%
     and grows with road length (§6–7).
   * Planning with the information max-pressure already has gains a further 8–16%.
   * Counting moving vehicles as if queued costs about 20% (§4).
4. **The DQN.**
   * Its advantage over max-pressure is seed-dependent as committed (−11% to +7%).
   * With the arrival-rate features removed it is robust: 10 of 10 seeds better, by 9.7%.
   * It acts like a count-based controller and stays 13.5–22% above the full-state planner (§4–5).
5. **Positions matter only through arrival times (second round).**
   * A rule that sees each road only as a stop-line arrival curve reproduces the exact planner.
     It balances "switch now" against "keep c more seconds" with point queues.
   * It agrees with the planner's action in 99.25% of the matched states and 97% of visited
     decisions.
   * In closed loop it is within 1% of total vehicle-time, or 0.5 s per vehicle, at every road
     length.
   * With random arrivals most of the value is on the green approach. With platoons both
     approaches matter (§6–7).
6. **When positions are worth something.** Across 42 regimes knowing positions saves 2–5 s of
   delay per vehicle (up to 7 s at long lost times). The saving grows with the lost time of a
   switch, with platooned arrivals and with road length. Its share of delay is largest at light
   load: 46–73% at low demand, 10–17% near saturation (§7).
7. **Why the DQN does not use positions: the training signal, not the network.** The DQN's own
   network and inputs were trained by imitation (DAgger) of the exact planner.
   * The student matches the planner: 3,915 vehicle-s against 3,931, or 16.9 against 17.0 s of
     delay per vehicle. It is 18% better than the committed DQN.
   * The same network with positions hidden only reaches the stopped-view planner's level (§8).

## 1. The committed package reproduces

Setup: Python 3.12, torch 2.15, numpy 2.5, pandas 3.1, on a 20-core Apple M1 Ultra.

* **Tests and runs.** The 8 original tests pass, the smoke run works, and the stress test
  reproduces REPORT §7.2: maximum source queues 53.39 and 53.05 vehicles at 0.45 veh/s per approach.
* **Checkpoint re-evaluation.** Re-evaluating `outputs/final/dqn.pt` reproduces
  `episode_metrics.csv` exactly: 72 of 72 rows, zero numeric difference. `baseline_validation.csv`
  is also identical.
* **Paired bootstrap.** It gives the stored intervals within resampling noise: DQN − max-pressure
  −153 vehicle-s, [−325, +27]. Resampling seeds rather than cases (each seed is used with both
  demand profiles) gives [−314, +20].
* **Trace audit** of all 72 held-out episodes:
  * green lasts 8–40 s, yellow 3 s, all-red 2 s;
  * there are no conflicting greens;
  * every policy sees the identical arrival stream.

## 2. Two defects, fixed

* **Reduced Bellman rounding** (`traffic_cps/bellman.py`).
  * *Bug.* The two-queue solver rounded queues to whole vehicles after each 2 s step. The per-step
    arrivals are 0.44 and 0.50 vehicles; numpy rounds half to even, so they were rounded away. A
    red queue at 0, 2 or 10 vehicles stayed there.
  * *Fix.* Exact queues are now the default.
  * *Effect on the report.* No preferred action changes on its 10 × 10 grid; Δ changes by up to
    33.5 vehicle-s (Fig. 4).
  * *Conclusion that does change.* The exact map is the exhaustive (clearing) policy: switch only
    when the green queue is ≤ 0.5 vehicle. This holds for every red queue from 2 to 18 and every
    horizon from 22 to 90 s (`outputs/investigation/bellman/horizon_boundary.csv`). REPORT §7.3's
    statement that the zero contour "moves with horizon" is not supported. Within a queue-only
    model, the decision is "empty the green queue, then switch".
* **`stress_test.py` wrote into `outputs/final/`.** It now writes to `outputs/stress/` unless told
  otherwise. Its output was identical, so the snapshot was not altered.

![Reduced Bellman map](outputs/investigation/figures/fig4_reduced_bellman.png)

## 3. When does vehicle position change the optimal switch? (matched-count counterfactuals)

AGENTS.md asks for finite-horizon first-action values on matched aggregate states with different
spatial profiles, computed directly rather than through a fitted surrogate.

**The planner.** `traffic_cps/planner.py` computes them exactly for deterministic arrivals:
* it enumerates every switching schedule the automaton allows over a horizon H (19,488 schedules
  for H = 60 s from a fresh decision);
* it simulates them all with the environment's own update and cost;
* it takes Q(keep) and Q(switch) as the best schedule starting with each action.

Tests confirm both steps: the simulation matches `env.step` to 1e-12, and the Q values match an
exhaustive search through cloned environments.

**The comparison.** The same planner given the *queue-only view* (each road's vehicles packed
against the stop line, i.e. a vertical queue) shows what a count-based controller would decide.

**Platoon states.** A free-flow platoon at critical density moves exactly one cell per second
(CFL = 1), so "position" is the same as the delay τ before the platoon reaches the stop line.

### 3a. A platoon approaching on the green side: the delay rule

The setup:
* A is green with its stop line empty; n_A vehicles will arrive in τ s and discharge at μ = 0.56 veh/s;
* B, on red, holds n_B vehicles;
* each switch loses L = 5 s (yellow + all-red), and a green lasts at least g_min = 8 s.

Compare two plans:
* **Keep**, serve the platoon, then switch. This delays each of B's vehicles by τ + n_A/μ.
* **Switch now**, give B a green of g_B = max(g_min, n_B/μ), then return. Each of A's vehicles
  waits 2L + g_B − τ.

Switching now is better iff n_B(τ + n_A/μ) > n_A(2L + g_B − τ), that is

  **τ > τ\* = n_A (2L + (g_min − n_B/μ)⁺) / (n_A + n_B).**

The queue-only view sees τ = 0 and never switches away from a green approach that still has
vehicles: the exhaustive rule of §2.

Tested against the exact planner (`scripts/platoon_rule.py`, H = 60 s, 1 s switch grid):
* **Roads and states:** 150 m and 600 m roads; n_A = 1–4; n_B = 2–16; with and without
  background arrivals (0.22 / 0.25 veh/s).
* **Accuracy:** the exact boundary lies within 1 s of τ\* in 97.5% of cases (largest gap 1.2 s). It
  is ⌈τ\*⌉ in 22 of 24 cases on the 600 m road without background arrivals (Fig. 1a).
* **Size of the window:** the formula has no fitted constant. τ\* is at most 2L + g_min = 18 s, so
  position matters only within about v_f τ\* ≤ 270 m of the stop line. In the tested states it was
  15–150 m.
* **The 150 m road of the report:** a platoon of 3 or more vehicles at free flow is longer than the
  road allows beyond τ\*. Flips happen there only for small platoons close to their boundary,
  which is consistent with the report's null 5 × 5 probe (§7.4).

### 3b. A platoon approaching on the red side: lead it by the lost time

With the green approach empty and B's vehicles arriving in τ_B s:
* the exact planner strictly prefers switching now only for τ_B ≤ L = 5 s, for n_B = 2, 4 and 8
  (Fig. 1c);
* for larger τ_B, waiting costs nothing, or is strictly better when vehicles on the green approach
  can still use the green;
* the queue-only view switches at once in every case.

If the green approach still has a standing queue (n_A = 2), neither view switches.

![Platoon rule](outputs/investigation/figures/fig1_platoon_rule.png)

**Mechanism.** Positions change the optimal decision through one quantity: the delay to the stop
line, compared with the lost time 2L of a round trip of switches (plus any unused minimum green).
Spillback did not create flips in these states. Background arrivals shift the boundary by at most
about 1 s.

## 4. Closed-loop value of spatial information

> **Second round.** The percentages in this section are shares of total vehicle-time, which
> includes free-flow travel time. As a share of signal delay, positions are worth 8.4%, 10.9%
> and 17.6% at 150, 300 and 600 m: the value grows with road length rather than staying at a
> steady 5% (§6–7).

`scripts/spatial_value.py` uses the exact planner as a controller (model-predictive control):
* it re-plans every second over 60 s, with later switch times on a 2 s grid;
* it holds the current arrival rate constant, which is the information the DQN observes.

The planner gets four views of the same state:
* **full:** densities and positions;
* **stopline:** every vehicle packed against the stop line, with a matched count;
* **uniform:** each road's vehicles spread evenly;
* **stopped:** only vehicles in congested cells. This is what a stop-line queue detector, or the
  max-pressure baseline, observes.

Fixed-time and max-pressure are re-tuned on the validation seeds for each road length. At 150 m
this gives the report's choice (24 s, margin 8); at 300 m 30 s / 8, and at 600 m 30 s / 5.
Every controller satisfies the queue-capacity and service-window monitors in every case.

Mean vehicle-s per case (24 held-out cases):

| controller | 150 m (report) | 300 m | 600 m |
|---|---:|---:|---:|
| fixed-time | 5,496 | 6,727 | 8,605 |
| max-pressure | 4,939 | 5,979 | 8,402 |
| committed DQN | 4,786 | — | — |
| planner, stopline view | 4,947 | 6,695 | 9,124 |
| planner, uniform view | 4,291 | 5,917 | 8,272 |
| planner, stopped-queue view | 4,148 | 5,340 | 7,693 |
| **planner, full state** | **3,931** | **5,074** | **7,286** |

Paired differences, seed-cluster bootstrap 95%:

| comparison | 150 m | 300 m | 600 m |
|---|---|---|---|
| full − stopped view (value of positions of moving vehicles) | −5.2% [−285, −145], 18/24 | −5.0%, 23/24 | −5.3%, 24/24 |
| stopped-view planner − max-pressure (planning, same information) | −16.0%, 24/24 | −10.7%, 23/24 | −8.4%, 23/24 |
| full − stopline view (counts with the wrong positions) | −20.5%, 24/24 | −24.2%, 24/24 | −20.1%, 24/24 |
| committed DQN − full planner | +21.8% [+723, +974], 0/24 | — | — |

![Spatial value](outputs/investigation/figures/fig2_spatial_value.png)

* **Most of the gap to max-pressure is planning.** A planner that sees only the stopped queues,
  the same information max-pressure uses, already gains 8–16%. It accounts for lost time and
  arrivals; max-pressure compares two numbers with a margin.
* **Positions of moving vehicles are worth a steady 5%** at every road length, in 18 to 24 of 24
  cases. The mechanism is §3.
  * The full-state and stopped-view planners disagree at 10% of the 4,749 decision states visited
    by max-pressure.
  * In 94% of those disagreements, the full-state planner keeps the green while the stopped view
    would switch. In those states a median of 2.6 vehicles is approaching on the green approach,
    against 0.5 over all states. These are the green-side platoons of §3a, arriving within τ\*.
* **Counting moving vehicles as queued is worse than not counting them.** The stopline view
  treats approaching vehicles as ready to discharge, so it holds greens for traffic that is still
  τ seconds away. In 714 of its 716 disagreements with the full planner, the full planner
  switches and the stopline view keeps. It falls to max-pressure's level, or below it.
* **The DQN behaves like a count-based controller.**
  * At the visited decision states it agrees with max-pressure 92.8% of the time and with the
    stopline planner 93.5%, but with the full planner only 83.2%.
  * It requests a switch at 5.6% of those states, against 19.7% for the full planner.
  * The best DQN variant of §5 (rate features zeroed, 10-seed average) costs 13.5% more than the
    full planner (0 of 24 cases better) and 7.6% more than the stopped-view planner.

  The learned policy does not yet use the density field it observes. This is consistent with the
  report's null spatial probe (§7.4), and the probe's result is a property of the learned policy,
  not of the problem.
* **Switch timing beats horizon length.** A 90 s horizon with a 4 s switch grid is 2.4% worse than
  60 s with a 2 s grid.

Scope:
* The planner is certainty-equivalent: it uses the true model, a constant-rate forecast and
  exact state. It is a reference for what the observation allows, not a deployable controller.
* The cost is vehicle-seconds in the modelled system, as in the report.

## 5. How robust is the DQN result? (10 training seeds, two ablations)

`scripts/seed_study.py` retrains the report's recipe (180 episodes × 300 s) with training seeds
513–522. It evaluates every checkpoint on the 24 held-out cases against the report's
validation-selected baselines: max-pressure 4,939 and fixed-time 5,496 vehicle-s per case. The
"fresh run" interval resamples training seeds and then test seeds (hierarchical bootstrap).

| variant | mean vehicle-s | DQN − max-pressure | seeds better than MP | spread over seeds (SD) | fresh-run 95% |
|---|---:|---:|---:|---:|---|
| committed checkpoint | 4,786 | −153 (−3.1%) | — | — | — |
| as committed, retrained | 4,732 | −207 (−4.2%) | 7 of 10 | 289 | [−403, +20] |
| rate features zeroed | **4,462** | **−478 (−9.7%)** | **10 of 10** | 142 | [−610, −335] |
| bootstrap at the time limit | 4,669 | −270 (−5.5%) | 9 of 10 | 223 | [−435, −79] |

* **The committed checkpoint is one draw.** It comes from a recipe whose seeds range from −11% to
  +7% against max-pressure. A fresh run of the same recipe is better on average, but its interval
  still includes zero. The report's caution ("do not claim statistical superiority") stands for
  the recipe as committed.
* **Retraining is not bitwise reproducible.** Seed 513 retrained here gives −272 against −153 for
  the committed file, which was trained under other library versions. This gap is small next to
  the seed-to-seed spread.
* **The information asymmetry is not the source of the advantage.** With the true current Poisson
  intensity removed from the observation (the baselines never see it), the DQN is better and more
  stable: 10 of 10 seeds beat max-pressure, by 9.7% on average. One plausible reason is that the
  rate features jump every 60 s in the "variable" profile and are specific to each case's base
  demand, so the network fits them instead of the traffic state. This explanation was not tested
  further.
* **The time-limit fix helps a little.** Keeping the bootstrap at the time limit moves the
  interval clear of zero (−5.5%).

![Seed study](outputs/investigation/figures/fig3_seed_study.png)

## 6. Positions matter only through arrival times: a rule that reproduces the exact planner

**Hypothesis.** The road state matters for the switch decision only through *when* each
vehicle can reach the stop line. §3 suggests this; §6 tests it.

**Why it should hold in this model.**
* A free-flowing vehicle reaches the stop line after its free-flow travel time (CFL = 1: one
  cell per second).
* A queue discharges at the saturation rate μ wherever its tail is. A discharging jam keeps
  the stop-line cell above μ/v_f, so the CTM discharges at μ until the queue is gone.

Total vehicle-time is therefore a fixed free-flow travel time plus the delay of a point queue
at the stop line, fed with the free-flow arrival curve. This is the vertical-queue equivalence
of kinematic-wave theory (Newell). It is exact while queues do not block the road entrance.

**The rule** (`traffic_cps/arrival_rule.py`, "ADB" for arrival-curve delay balance).

*Input.* The rule turns each approach into a per-second stop-line arrival curve:
* queued vehicles (congested cells) are available now;
* free-flowing vehicles arrive after their travel time;
* the source queue and new arrivals enter at the current mean rate, as for the planner.

*Decision.* It compares plans c = 0, 1, …, g_max − elapsed. Plan c keeps the green c more
seconds and then switches. Afterwards every green is exhaustive: it ends once its queue is
empty and the other approach is waiting, between g_min and g_max. That is the optimal
queue-only policy of §2. The rule switches now iff plan 0 has the lowest point-queue delay
over 60 s.

*No fitted constants.* The rule uses only physical and timing constants (v_f, μ, L, g_min,
g_max) and the planner's horizon. The views of §4 apply unchanged: full, stopped vehicles
only, or every vehicle at the stop line.

*Special case.* For a single platoon it reduces to the τ\* formula of §3a.

**Check 1: matched platoon states of §3.** The rule takes the exact planner's action in 2,382
of 2,400 states (99.25%).
* It agrees in all states without background arrivals.
* The 18 misses are near-ties: |exact Δ| ≤ 4 vehicle-s, all with background arrivals. Eleven
  are on the 150 m road, and 10 have only 2 vehicles on the red approach.
* The same rule on the stop-line view matches the planner on that view in 2,393 of 2,400 states (99.7%).

**Check 2: decisions along the max-pressure trajectories of §4** (4,749 decision states,
150 m).
* The full-state rule takes the full-state planner's action in 97.0% of states.
* In the 477 states where positions change the planner's action, it still matches 97.1%.

**Check 3: closed loop on the 24 held-out cases.** Mean vehicle-seconds; paired differences
with seed-cluster 95% intervals:

| | 150 m | 300 m | 600 m |
|---|---:|---:|---:|
| exact planner, full state | 3,931 | 5,074 | 7,286 |
| **rule, full state** | **3,917** | **5,056** | **7,356** |
| exact planner, stopped view | 4,148 | 5,340 | 7,693 |
| rule, stopped view | 4,102 | 5,346 | 7,662 |
| max-pressure (tuned) | 4,939 | 5,979 | 8,402 |
| rule − planner, full state (vehicle-s, 95%) | −13 [−31, +4] | −17 [−45, +14] | +70 [+28, +114] |

The same results as **signal delay per vehicle**. Delay is total vehicle-time minus the time the
same arrivals would take with no signal conflict, each approach permanently green
(`evaluation.unsignalized_reference`). The report's measure includes free-flow travel time,
which is 4 times longer on the 600 m road, so only delay compares across road lengths.

| signal delay [s per vehicle] | 150 m | 300 m | 600 m |
|---|---:|---:|---:|
| exact planner, full state | 17.0 | 15.7 | 13.6 |
| rule, full state | 16.9 | 15.6 | 14.1 |
| exact planner, stopped view | 18.5 | 17.6 | 16.5 |
| max-pressure (tuned) | 24.2 | 22.2 | 21.6 |
| committed DQN | 23.1 | — | — |
| **value of positions, exact planner** | **1.6 (8.4% of delay)** | **1.9 (10.9%)** | **2.9 (17.6%)** |
| value of positions, rule | 1.3 (7.3%) | 2.1 (11.8%) | 2.2 (13.4%) |

* The rule matches the exact planner within 1% of total vehicle-time at every road length.
  * In delay terms the gap is −0.6% at 150 m and −0.8% at 300 m.
  * At 600 m it is +3.7%, that is 0.5 s per vehicle.
* It costs 0.2 s per 300 s episode on one core, against 4 s (150 m) to 12 s (600 m) for the
  planner.
* All monitors are satisfied.

![Arrival-curve rule](outputs/investigation/figures/fig5_arrival_rule.png)

**Which positions matter: a decomposition.** The rule is given positions on one approach only.
The table shows the share of the full-state rule's gain over the stopped-view rule that each
variant recovers:

| positions given to | 150 m | 300 m | 600 m |
|---|---:|---:|---:|
| both approaches (full-state rule) | 100% | 100% | 100% |
| green approach only | 73% | 51% | 86% |
| red approach only | −57% | −4% | +11% |
| neither (stopped-view rule) | 0% | 0% | 0% |

The value is on the green approach: holding a green for vehicles that will reach the stop line
within τ\* (§3a). Positions on the red approach help only together with green-side positions.
Alone they make the rule switch early for arriving red-side traffic and cut off green-side
platoons it cannot see.

**Correction to §4.** §4 reported that positions are worth "a steady 5% at every road
length". That share was of total vehicle-time, and the denominator grows with road length
through free-flow travel time. As a share of signal delay the value grows with road length:
8.4%, 10.9% and 17.6% at 150, 300 and 600 m (1.6, 1.9 and 2.9 s per vehicle). §7 confirms
this across regimes.

**What this establishes.**
* Within this model, the exact planner's advantage reduces to a delay balance on two arrival
  curves. This holds for both parts of the advantage: planning with stopped queues, and using
  positions.
* "Spatial information" means knowing arrival times at the stop line. Most of its value comes
  from the green approach.

**What it does not establish.**
* The rule uses the model's own parameters and exact densities. In the field, arrival times
  would have to be estimated, for example from advance detectors or connected vehicles.
* The rule is no more optimal under stochastic arrivals than the planner. Both are
  certainty-equivalent.

## 7. When are positions worth something? A regime map

`scripts/regime_sweep.py` measures the value of positions across 42 regimes. The value is the
stopped-view controller's cost minus the full-state controller's, for the exact planner and the
rule alike.

**The factors.**
* **Arrival burstiness:** Poisson arrivals at a constant rate; half or fully platooned
  arrivals from an upstream 60 s fixed-time signal discharging at 0.5 veh/s (new profile
  `"platoon"`). The mean rate is unchanged, and every controller sees only the mean rate.
* **Mean demand:** 0.08–0.24 veh/s per approach. Saturation is about 0.25 at the 40 s maximum
  green.
* **Road length:** 150 m and 600 m.
* **Lost time:** L = 4, 5, 7 and 10 s (all-red 1, 2, 4 and 7 s), at demand 0.16.

**The protocol.**
* New test seeds 3101–3112; 600 s episodes.
* Max-pressure's margin is tuned per regime on validation seeds 1201–1206 over {0, …, 30}. No
  chosen margin is at the edge of the grid.
* Values are reported as signal delay (§6).

**Predictions, written down before the runs.**
* P1: the value grows with burstiness.
* P2: it vanishes near saturation.
* P3: it grows with lost time.
* P4: it is larger on the longer road.

![Regime map](outputs/investigation/figures/fig6_regime_map.png)

**Results** (exact planner; the rule's points lie close to the planner's, Fig. 6):

* **Positions are worth 2–5 s of delay per vehicle almost everywhere.** At L = 5 s the range is
  2.3–4.6 s per vehicle. The 95% interval excludes zero in all 42 regimes, and 9 to 12 of 12
  seeds favour the full state in every regime.
* **P2, refuted as stated.** The share of signal delay falls from 46–73% at demand 0.08 to
  10–17% at 0.24. The cause is growing delay, not a vanishing saving: the saving stays at about
  2.3–3.4 s per vehicle near saturation.
* **P1, supported.** Fully platooned beats Poisson in 5 of 5 demand levels on both roads, by
  both measures. For example, at demand 0.16 the share rises from 25% to 44% (150 m) and from
  33% to 47% (600 m). Platoons mainly lower the full-state planner's delay, which can time
  switches around them; the stopped view cannot.
* **P3, supported in absolute terms.** Seconds saved per vehicle rise monotonically with lost
  time in all four series. From L = 4 to L = 10 they go:
  * 2.3 → 3.6 s (Poisson, 150 m);
  * 3.0 → 5.4 s (platooned, 150 m);
  * 2.6 → 4.2 s (Poisson, 600 m);
  * 2.7 → 7.1 s (platooned, 600 m).

  This is the τ\* mechanism of §3a: τ\* scales with 2L. The share of delay does not rise,
  because delay grows with L too.
* **P4, supported in delay terms.** The value is larger on the 600 m road in 15 of 15 regimes
  as a share of delay, and in 13 of 15 per vehicle. A longer road shows arrivals earlier, and
  the τ\* window, up to 2L + g_min = 18 s, exceeds the 10 s travel time of the 150 m road.
* **The mechanism depends on the arrival pattern** (rule with positions on one approach only):
  * Poisson arrivals: the value is on the green side. Green-only positions recover 39–103%;
    red-only positions recover −25% to +15%.
  * Platooned arrivals on the short road at low demand: the red side dominates. Red-only
    recovers 69–82%, green-only 1–16%. The controller switches about L before a red-side
    platoon arrives (§3b).
  * Elsewhere with platoons neither side alone captures the value. The two interact.
* **Planning value.** Planning with max-pressure's information reduces max-pressure's signal
  delay by 5–60%; the gain grows with demand and burstiness.
  * One exception: on the 150 m road with platooned arrivals at demand 0.08, the stopped-view
    planner is 22% worse than max-pressure. It cannot see platoons coming and replans on the
    mean rate.
* **The rule against the planner.** The rule captures a median 96% of the planner's position
  value (range 63–123%).
  * On the 150 m road it is as good as the planner, or slightly better.
  * On the 600 m road it loses up to 0.75 s per vehicle at low demand. There the planner can
    batch later switches; the rule's continuation, which serves each queue until empty, cannot.
* **Monitors.**
  * No queue-capacity violation occurs in any regime.
  * The 50 s service window fails only at L = 7 and 10 s. Max-pressure fails in 10–12 of 12
    seeds in three of those regimes. The planner and rule fail in at most 2 of 12 seeds
    (platooned, 600 m), because they hold greens for arriving platoons.

**Summary of the regime map.** Knowing positions is worth a roughly constant few seconds per
vehicle. The saving grows with the lost time of a switch, with arrival burstiness and with road
length. Its share of delay is largest when the intersection is lightly loaded.

## 8. Can the DQN's network learn to use positions? (imitation of the exact planner)

§4 found that the committed DQN behaves like a count-based controller. There are two possible
reasons:
* its network or inputs cannot represent position-dependent decisions;
* reinforcement learning on this reward does not find them.

`scripts/distill_planner.py` separates the two.

**The setup.**
* **Network:** the DQN's own (31 inputs, two hidden layers of 64, argmax over the two outputs).
* **Teacher:** the exact full-state planner (MPC-full, §4).
* **Training:** DAgger on the DQN's 180 training cases (seeds 513–692, same profiles).
  * Round 0 labels the teacher's own trajectories.
  * Each of 5 further rounds rolls out the current student on a rotating third of the cases.
    Every decision state it visits gets the teacher's action, and the student is retrained on
    the aggregate. Cross-entropy, 40 epochs.
* **Students:** two, with three initialisation seeds each.
  * DQN inputs: the DQN's observation, unchanged.
  * Positions hidden: the same observation with the density field replaced by the
    stopped-vehicle view.
* **Evaluation:** the report's 24 held-out cases (150 m).

| controller | mean vehicle-s | delay [s/veh] | switches per 300 s |
|---|---:|---:|---:|
| **student, DQN inputs (3 seeds: 3,917 / 3,902 / 3,925)** | **3,915** | **16.9** | 10.7 |
| exact planner, full state (teacher) | 3,931 | 17.0 | 10.7 |
| student, positions hidden (3 seeds: 4,149 / 4,121 / 4,139) | 4,136 | 18.5 | 9.9 |
| exact planner, stopped view | 4,148 | 18.5 | 12.4 |
| DQN, rate features zeroed (10-seed mean, §5) | 4,462 | 20.8 | — |
| committed DQN | 4,786 | 23.1 | 7.7 |
| max-pressure (tuned) | 4,939 | 24.2 | 7.75 |

![Planner imitation](outputs/investigation/figures/fig7_planner_imitation.png)

* **The network can represent position-dependent switching.**
  * With the DQN's inputs the student takes the teacher's action at 98.5% of its own decision
    states after five rounds.
  * In closed loop it matches the teacher (−0.4%) in all three seeds.
  * That is 18.2% better than the committed DQN and 20.7% better than max-pressure.
* **Positions are what make the difference.**
  * With positions hidden, the same network reaches only 92% agreement with the full-state
    teacher.
  * It lands at the stopped-view planner's cost, not the teacher's.
  * Full-input student minus hidden-position student: −221 vehicle-s (−5.4%), 95% [−293, −151],
    better in 21 of 24 cases.
  * This matches the planners' own gap (§4: −5.2%).
* **So the DQN's count-like behaviour comes from its training, not its network or inputs.**
  * Learning from the delay reward with this budget (180 episodes, ε-greedy, 1-step targets)
    does not discover the position-dependent decisions.
  * Those decisions cost or save a few seconds per vehicle, and the outcome comes 10–20 s
    later.
  * The committed DQN switches 7.7 times per episode, about as often as max-pressure. The
    planner switches 10.7 times.

**Scope.** The student is supervised by a model-based planner that knows the model. This
does not show that reinforcement learning *cannot* find these decisions, only that this
recipe does not. Planner-generated targets are a direct way to train a network that uses
the density field. Other possible remedies are untested here:
* longer training;
* n-step or λ-returns that reach the 10–20 s consequences;
* the arrival-curve features of §6 as inputs.
