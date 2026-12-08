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

## 9. Connecting the PDE boundary fluxes, optimal switching, and learned values

This extension uses the same 150 m intersection and the same one-second control clock as the reference. The control question is which legal first action gives less total vehicle-time over the same 40 s horizon. The numerical method, the model reduction, and the learned value estimate each have a separate check.

### Boundary conditions and numerical solution

Let the triangular flux have sending function \(D(\rho)=\min(v_f\rho,Q_{\max})\) and receiving function \(S(\rho)=\min(Q_{\max},w(\rho_{\rm jam}-\rho))\). The Godunov flux inside the link is \(\min(D(\rho_L),S(\rho_R))\). For a time step \(\Delta t\), upstream source queue \(q\), and incoming count \(A\), the entrance flux is
\[
F_{\rm in}=\min((q+A)/\Delta t,S(\rho_{\rm first})),
\qquad q^+=q+A-\Delta t\,F_{\rm in}.
\]
The stop line is a time-dependent downstream supply: \(F_{\rm out}=\min(D(\rho_{\rm last}),\mu)\) on green and zero during red, yellow and all-red. The sink beyond the stop line has unlimited capacity. Yellow has zero discharge in this model. These boundary fluxes and the discrete signal clock define the transition together. Adding both entrance queues to the on-road mass leaves only external arrivals and stop-line departures in the total mass balance.

Independent checks on a 600 m link used 15, 7.5, 3.75 and 1.875 m cells and scaled the PDE time step to maintain the same CFL number:

- With 0.02 veh/m initially and a 0.30 veh/s inflow, a green road stayed at uniform density. On red, the Rankine–Hugoniot speed was \((0-0.30)/(0.15-0.02)=-2.31\) m/s. The integrated density errors against exact cell averages at 30 s were 0.144, 0.179, 0.053 and 0.054 vehicles. The sequence is nonmonotone. Mass residuals were at most \(1.1\times10^{-14}\) vehicles.
- Opening a jammed road released exactly 11.2 vehicles in 20 s. The congested branch predicts a clearing disturbance traveling upstream at 5 m/s. Integrated density error fell from 2.27 to 0.93 vehicles across the same meshes.
- A completely jammed red road admitted zero from the source in the first step. All 0.30 new vehicles stayed in the source queue. A positive source queue alone is insufficient evidence of spillback because a Poisson arrival can exceed entrance capacity even on an empty road.

### One switching problem, three state representations

Write \(x=(\rho,q,\sigma,c)\) for both density fields, source queues, signal mode and clock. Let \(G(x,u,\lambda)\) advance the CTM and automaton one control second for a specified deterministic forecast \(\lambda\). With \(N(x)=\sum_a(q_a+\Delta x\sum_i\rho_{ai})\) and one-second decisions, the undiscounted deterministic Bellman recursion is
\[
V_h(x)=\min_{u\in\mathcal U(\sigma,c)}
\{N(x)+V_{h-1}(G(x,u,\lambda))\},\qquad V_0=0.
\]
At finer meshes the stage cost instead sums pre-step occupancy times the PDE substep within that control second. Enumerating all 972 legal 40 s schedules at the chosen initial green age of 8 s implements this recursion for the frozen forecast. Boundary arrivals and traffic transitions advance on the fine mesh, while phase changes stay on the same one-second clock.

The first-action gap \(\Delta=Q_{\rm switch}-Q_{\rm keep}\) is measured in vehicle-seconds and a negative gap favors a switch. The count-only Bellman model here uses the same 8–40 s green bounds and 5 s clearance, including a one-second point-queue step. It puts the total per-approach counts into point queues. An intermediate model uses ADB's estimated arrivals but exhaustively searches the same legal schedules as CTM. It uses ADB's post-service queue cost, so comparison to ADB isolates the effect of the continuation choice within that point-queue model.

| Test | What the controlled comparison shows |
| --- | --- |
| 42 matched platoon states | The full CTM switched in 19 states. The count-only model kept in all 42. The arrival-curve Bellman model and ADB agreed with the undiscounted CTM on all 42 in this panel. The committed DQN agreed on 27/42, with mean first-action regret of 1.72 vehicle-s under the CTM benchmark. These idealized states are different from the DQN's stochastic training trajectories. |
| 16 matched jam states | Shifting 13.5 congested vehicles on green upstream by 60 m closes the entrance supply from 0.5625 to 0 veh/s. Both placements have identical estimated ADB curves and identical approach counts and source queues. For each tested opposing queue, the CTM gap fell by 84 vehicle-s at 15 m resolution. For example, with 12 vehicles on red, it fell from 98 to 14 vehicle-s. Both remained keep decisions. Optimizing all continuations on the supplied arrival curves still cannot distinguish the pair. |
| Control mesh and discount | All 58 preferred actions agreed across the 15, 7.5 and 3.75 m meshes. The largest 15 m versus 3.75 m gap difference was 1.74 vehicle-s. Applying the DQN's per-second discount of 0.995 to deterministic schedule costs changed two preferred actions. The finite-horizon forecast and the stochastic training task differ even when discounting matches. |

In the jam experiment, moving the dense block changes both access to the entrance and the initial demand at the stop line. The result establishes that the implemented arrival-curve projection loses decision-relevant cost information in these states. It does not isolate a causal effect of entrance blockage by itself.

### Learned value and a controlled training intervention

The DQN learns reward values with reward \(-N(x)/50\), discount 0.995, a legal-action mask, and a stochastic arrival environment. Its action is the larger reward value, which has the opposite sign convention from the cost gap. We compare actions and regret under the deterministic reference instead of treating the two numerical value functions as interchangeable.

The optional eight-step target accumulates eight observed discounted rewards before applying the masked Double-DQN bootstrap. It uses the exploratory behavior trajectory for those rewards. Thus it changes both how far the target looks and how many exploratory actions can enter a target. This is a controlled check of this training recipe, not a test of every multi-step RL method.

Three paired initialization and training seeds used 180 episodes of 300 s each. Both rules used the same simulator and exploration schedule. The fresh evaluation used seeds 4101–4112 crossed with variable and wave demand. The two baseline settings were frozen at the previously selected 24 s and 8 vehicles.

| Training seed | One-step mean cost [vehicle-s] | Eight-step mean cost [vehicle-s] | Eight-step excess |
| --- | ---: | ---: | ---: |
| 513 | 4,785.67 | 5,806.63 | 1,020.96 |
| 913 | 4,417.32 | 5,604.11 | 1,186.79 |
| 1313 | 4,914.05 | 5,309.42 | 395.37 |

The eight-step variant raised mean cost in all three runs. The fixed-time and queue-pressure references averaged 5,938.29 and 5,133.74 vehicle-s, respectively. The committed checkpoint averaged 4,883.40. The eight-step policies requested switches on at most one of the 42 matched platoon states per run, while CTM favored 19. These results provide no evidence that this change improves the policy. They do not establish convergence or identify why training behaved this way.

### Reproduction

Run in the project Python environment using fresh output directories:

```sh
python scripts/physical_chain.py --study learning --output outputs/physical_chain/learning
python scripts/physical_chain.py --output outputs/physical_chain/matched \
  --checkpoint-dir outputs/physical_chain/learning
python -m pytest -q
```

The first command saves the six checkpoints, training traces and held-out episodes. The second writes the boundary tests, both first-action costs, reduced gaps, DQN actions and regrets, and a vector PDF. It also works with the committed checkpoint alone by omitting the checkpoint directory. All new simulations ran locally on CPU. Outputs are under the ignored `outputs/physical_chain/` tree.

Next, construct pairs with the same near-stop-line demand as well as the same counts, varying entrance receiving supply independently. Locate cases where the sign of the gap changes and score them against an anticipatory scheduling baseline. Use trajectory-based arrival curves or a link transmission reduction as the next physical model comparison. The matched results above justify those steps without treating an inaccurate cost gap as a demonstrated control failure.

## 10. Can inlet admission alone reverse the preferred switch?

The previous congested pair changed both entrance supply and the initial stop-line state. The new panel fixes the downstream 45 m of both approaches, per-road mass, source queues, rates, signal mode and elapsed green within each pair. On the green approach a 15 m jam-density slab occupies either [0, 15] m or [45, 60] m from the entrance. The first placement has zero initial receiving supply and the second has free entrance supply. Both put 2.25 vehicles into the same immediate backlog in the implemented arrival-curve projection, so the two projected curves agree exactly up to numerical tolerance.

Relocating the slab also changes when its own vehicles can arrive downstream. To separate that effect from admission, a separate intervention holds the **entire initial density field fixed** and enforces a zero entrance admission cap on the green approach for the first four seconds. Vehicles stay in its source queue during the closure. A dry control sets both demand and source queues to zero and checks that metering has no effect on either cost. The artificial four-second cap measures a boundary-admission effect and is distinct from the endogenous duration of a real queue reaching the inlet.

The 60-case panel crosses green ages 8 and 24 s, current-green stop-line masses 0 and 2 vehicles, red queues of 2–10 vehicles in steps of two, and three upstream conditions. The dry condition has zero demand. The other conditions start with two vehicles in the green source queue and forecast green/red rates of (0.20, 0.22) or (0.30, 0.22) veh/s. Each case computes both first-action costs on the 15 m CTM with the exact one-second legal schedule grid and a 40 s deterministic horizon. Opposite strict preferences are then tested at 7.5 m and 3.75 m and at a 50 s horizon, while retaining the one-second control clock. Only placement reversals that retain their direction in all four checks enter the committed DQN probe. This is a finite set of counterfactuals, with the deterministic forecast and the modeled vehicle-time objective held fixed.

The study checks downstream density equality and per-road mass on setup, compares each winning unmetered schedule against a step-by-step environment replay, audits mass balance, checks equality of the arrival curves and verifies that exhaustive search on those curves reaches cost no higher than ADB's continuation for either first action.

Run from the repository root in the project Python environment. Use the designated remote machine for the numerical work and tests.

```sh
python -m pytest -q
python scripts/inlet_counterfactual.py --output outputs/inlet_run
```

### Remote results

The remote Linux run used Python 3.8.10 and NumPy 1.24.4. All 36 tests passed. The largest mass residual in the independent winning-schedule replays was \(7.1\times 10^{-15}\) vehicles.

| Upstream condition | Placement reversals | Same-density inlet-cap reversals | Inlet-cap reversals surviving mesh and horizon checks |
| --- | ---: | ---: | ---: |
| Dry | 2/20 | 0/20 | 0 |
| Moderate | 1/20 | 1/20 | 0 |
| High | 1/20 | 1/20 | 1 |

All four placement reversals survived the refinement checks. The dry placement reversals occur without inlet traffic and therefore demonstrate an effect of the relocated vehicles themselves. The four-second cap has exactly zero effect in the dry controls. At moderate rates the cap flips the decision at 40 s but both cap settings favor keep at 50 s.

**Admission alone can reverse the decision in this model.** With 24 s already spent on the green, zero stopped vehicles on green, two vehicles at the red stop line, and green/red inflows of 0.30/0.22 veh/s, the 40 s CTM cost gap \(Q_{\rm switch}-Q_{\rm keep}\) changes from **+37.06** to **−8.04 vehicle-s** under the cap, with the same initial road densities. On the 3.75 m mesh and 50 s horizon it changes from **+22.87** to **−8.64 vehicle-s**. This is one robust reversal in a controlled panel. Real inlet blockage can clear at a time that depends on the evolving density and signal, whereas the intervention fixes its duration.

The count-only Bellman and arrival-curve Bellman each give identical values within every placement pair. The committed DQN kept green in all eight states comprising the four robust placement pairs. It agrees with one state of each pair and misses the other, incurring 4.25–8.04 vehicle-s of CTM first-action regret when it misses. These constructed states are a diagnostic and do not establish the policy's behavior under stochastic spillback.

The raw first-action values, refinement checks and DQN probes are in [outputs/investigation/inlet_counterfactual](outputs/investigation/inlet_counterfactual/). The next comparison should replace ADB's capacity-only entrance forecast with a receiving-constrained estimate and use the robust cases to test whether the revised estimate recovers the sign and size of the CTM gap.

## 11. Final comparison of physical theory, optimal CTM actions, and learned values

**Design.** The reference is 150 m, a legal one-second switch grid, a 40 s deterministic horizon, and zero terminal cost. The compact panel contains 42 archived Section 9 states, six admissible age-8 cases selected from the earlier 150 m, no-background, four-vehicle-platoon threshold rows with opposing queues of 4 and 8, and a prespecified 49-state independent panel. The latter uses two vehicles approaching the green at offsets of 0–6 s, red queues of 2, 3, 4, 5, 6, 8 and 10 vehicles, and a green age of 12 s. The six legacy states only sample keep decisions. Their old 60 s values remain separate from the new 40 s comparisons. The 42 saved first-action gaps were independently reproduced to within \(10^{-7}\) vehicle-s.

The reward-trained policies are the committed checkpoint and the first three saved rate-free seeds, with the rate inputs set to zero as in training. The two sets of three DAgger students reuse seeds 513–515 and the original full or stopped-view preprocessing. Their two outputs supply classification scores. Checkpoint paths, hashes, panel metadata, exact density states, action decisions and raw values are archived in the outputs. No networks were retrained.

For visited states, the frozen committed DQN generated variable and wave trajectories on seeds 5101–5104, disjoint from earlier training, validation and test seeds. The first legal choice at or after 40, 100, 160 and 220 s supplied 32 candidates. We selected up to six evenly spaced absolute CTM-margin ranks per CTM/DQN action stratum. The resulting nine-state comparison includes keep/keep, switch/switch and CTM-keep/DQN-switch. The candidate set contained no CTM-switch/DQN-keep states. All candidates and stratum-selection flags remain in the raw file.

**Switching landscapes.** The continuous two-plan theory subtracts the added delay of keeping green, \(n_B(\tau+n_A/\mu)\), from the added delay of switching away and returning, \(n_A\max(0,2L+g_B-\tau)\), where \(g_B=\max(g_{\min},n_B/\mu)\). Its negative gap favors switching. The figure compares this two-plan gap, the optimized deterministic CTM gap, and the DQN output after converting signs and units with \(-50(Q_{\rm reward,\,switch}-Q_{\rm reward,\,keep})\). The objectives and continuations remain distinct. The discrete gap comparison that controls the continuation uses the same two schedules with service durations rounded up to seconds and checks each schedule completes service. Comparing their completion-time costs gives mean/maximum absolute errors of **1.98/4.00 vehicle-s** on the independent panel. The full CTM can optimize later switches, so a gap in magnitude relative to that reference is not a direct test of the two-plan derivation.

| Independent panel, 49 states | Agreement with CTM | Balanced accuracy | Agreement on 23 CTM/count disagreements | Switches | Mean CTM regret [vehicle-s] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Two-plan theory | 47/49 | 95.7% | 21/23 | 21 | 0.06 |
| Count-only Bellman | 26/49 | 50.0% | 0/23 | 0 | 3.53 |
| ADB and exhaustive arrival-curve Bellman | 49/49 | 100% | 23/23 | 23 | 0 |
| Committed reward-trained DQN | 25/49 | 48.3% | 1/23 | 3 | 3.84 |
| Rate-free DQN, three checkpoints | 24–37/49 | 46.4–76.2% | 1–20/23 | 4–42 | 2.21–6.31 |
| Full-input students, three checkpoints | 46–49/49 | 94.2–100% | 23/23 | 23–26 | 0–0.16 |
| Stopped-view students, three checkpoints | 30–33/49 | 63.5–67.0% | 14–23/23 | 21–42 | 2.53–4.59 |

At the six observed crossovers, the first integer CTM switch was within **0.50 s** of the continuous threshold (mean absolute difference 0.24 s). Four matched the first integer *strictly* above the analytical threshold and the other two switched one tick earlier. The 2-vehicle opposing queue censored the seventh crossover. The archived panel retains 42/42 agreement for the two-plan theory and 27/42 for the committed DQN. For the independent panel all discounted CTM actions agree with undiscounted cost; two near-ties change the preferred action on the archived panel. At four vehicles on red the learned gap changes with position but the policy keeps throughout the slice, while CTM and the full-input student switch when the front is at least four seconds away. On the nine stratified visited states, the DQN, count Bellman and ADB agree with CTM on 8, 7 and 9 states, respectively. Both groups of students agree on 9/9 in that small sample. These are comparison panels, not estimates of how often decision errors occur during normal operation.

**Independent learned-value evaluation.** We selected the smallest and largest absolute CTM gap within each available agreement/disagreement stratum of the independent and retained visited states. Each frozen-policy pair starts from clones of the same observation, phase clock, physical densities, source queues, time and demand parameters. We force the two legal first actions, then follow the committed greedy policy. The five visited states use 160 independent common random seeds per state, with the realized arrival vector checked at every second across actions. The seven zero-inflow constructed states evaluate exactly given the frozen policy and horizon. We integrate discounted costs at 40 and 180 relative seconds with zero terminal value, without bootstrapping from the network. The 95% intervals bootstrap paired gaps over 4,000 draws. A meaningful nonzero gap requires the interval to exclude the entire \([-1,1]\) vehicle-s band.

All 12 selected states met this criterion in this sample at both horizons. The output gap had the opposite sign from its frozen-policy return on six of seven constructed states and one of five visited states at both horizons. For the wave seed 5102 decision at 53 s, the network predicted **−9.32** vehicle-s, while switch cost **+3.20** more at 40 s (95% [2.64, 3.65]) and **+7.95** more at 180 s ([5.10, 10.32]). With the frozen deterministic forecast shared by CTM and DQN, the same 40 s frozen continuation gave **+2.76**, compared with full CTM's **+16.34**. Keeping first under the frozen DQN cost 13.59 vehicle-s above the optimized keep continuation, while switching first used an optimal continuation. In the dry two-vehicle/four-vehicle example at 3 s delay, the deterministic CTM optimized gap was **+1.85** with discounting, but the frozen continuation gap was **−71.83** over 40 s. The keep-first continuation accounted for the discrepancy. A DQN decision can therefore disagree with its own forced-action returns, and a frozen continuation can change which first action is better relative to a CTM that optimizes later switches.

Both rollout horizons truncate future cost and can extend past the original 300 s training timeout. The original recipe bootstraps within episodes and drops bootstrapping on timeout, while its observation has no time-to-go. The deterministic planner instead freezes the current arrival rate. Constructed zero-inflow states are outside the training distribution, and the visited pairs were selected diagnostically. The comparison supports a finite-horizon action-value mismatch for these objectives and states, with no claim of a general stochastic optimal-value error or a causal explanation of the network's training behavior.

**Bounded inlet support.** Replaying each minimizing keep-first and switch-first schedule independently recovered every archived cost. Across the 12 demand/horizon/view combinations the actual pre-step cost gap equals the sum over steps of keep-minus-switch cumulative departures to within \(10^{-9}\) vehicle-s. At high demand, the four-second cap changes optimized keep cost from 405.34 to 450.44 vehicle-s while leaving optimized switch cost at 442.40. The optimized first discharge on green falls at step 6 with the inlet open and step 19 under the cap; red begins discharging at step 21 versus 6. In the dry placement relocation, the same first-discharge times shift from steps 6 and 15 to 19 and 6 without incoming traffic. The 50 s moderate metered case instead uses a first keep-branch switch request at 10 s and retains a positive gap of 6.56 vehicle-s. The known-cap arrival-curve test delays admissible source mass and applies free-flow transport, while leaving the original congested-mass projection and optimizing all continuations. It gives **+53.60 vehicle-s** for the robust high-demand metered reversal, missing the CTM's **−8.04**. This one-pass test delineates the limitation of the reduced representation; a schedule-dependent congestion release model is outside the class-project stopping criterion.

### Reproduction and archived evidence

Use the designated remote project environment to rerun the numerical comparisons:

```sh
python scripts/final_diagnostics.py --archived outputs/investigation/section9_evidence/action_values.csv --output outputs/final_diagnostic_rerun
python scripts/final_inlet_audit.py --output outputs/final_inlet_audit_rerun
python -m pytest -q
```

[Final diagnostic data and figures](outputs/investigation/final_diagnostics/) include actual landscapes, all sampled states, the checkpoint manifest, paired returns, deterministic continuation costs, and outlet histories for the two optimal branches. [Section 9 evidence](outputs/investigation/section9_evidence/) preserves the previous boundary and matched-state CSVs and compact learning evidence, with hashes for its locally retained checkpoints. Linux numerical runs completed using Python 3.8.10, NumPy 1.24.4 and PyTorch 2.4.1 CPU. All 36 existing tests pass. See the active manuscript for the core figure and interpretation.

### Scientific questions at the class-project stopping point

- **Q1. Closed-loop control:** the committed DQN is competitive against the tuned references on the documented cases. Selected successful ablations and the weak original margin are both retained.
- **Q2. Necessary information:** at equal counts, platoon delay changes the decision. The independent panel isolates this because the count input is fixed within each delay sweep.
- **Q3. Mechanism:** timing of stop-line service relative to clearance governs the free-flow crossover. The inlet example changes the cost entirely through discharge, with no direct charge for admission.
- **Q4. Reduction:** free-flow point-queue arrival curves recover all decisions on the compact independent panel. Known-cap correction to the current projection alone fails on the congested demonstration.
- **Q5. Learned mechanism:** full-input imitation largely recovers the physical boundary. The reward-trained DQN and its independently evaluated continuation show sizable disagreements on selected states; no new training or general congestion reduction is needed to close this class report.

## 12. Zero-shot transfer to two connected signals

### Corridor, policy inputs and verification

```text
External mainline -> A1 -> [J1] -> A2 (shared link) -> [J2] -> mainline exit
                           ^                           ^
External side 1  -> B1 ---+     External side 2 -> B2 -+
                           -> side 1 exit              -> side 2 exit
```

The four links each use the isolated 150 m, 15 m cell, one-second CTM configuration. Three external queues feed A1, B1 and B2. The single rate \(f_{12}\) is the minimum of A1's sending demand, A2's receiving supply and the signal discharge cap while J1 serves mainline. Both junctions apply their original 8–40 s green bounds and 3 s yellow plus 2 s all-red. All flows use the same pre-step densities. A2 has no duplicate entry buffer. Counting each road and source queue once makes internal transfer cancel from the network mass balance. Vehicle-time uses pre-step occupancy.

The five new regression and coupling tests cover equivalence at both junctions when the relevant boundary is equivalent, exact observation construction and rate masking, conservation with internal flow, receiving blockage and release, order of signal updates, state bounds, and phases. The prior 36 tests were retained. The remote suite passed all **41 tests**. The deterministic benchmarks ran before the paired stochastic evaluation. With an open A2, the pulse crossed J1 at step 0, and its discharge profile reappeared at the J2 mainline exit exactly 10 s later. With A2 initially jammed, J2 started releasing at step 0 but A2 did not admit the waiting J1 pulse until step 10. The response length includes the CTM's numerical release front and a positive-supply detection tolerance; it is not a claim of a sharp backward-wave arrival at 10 s. The mass residual was at most \(3.2\times10^{-15}\) vehicles in these benchmarks and \(2.7\times10^{-14}\) vehicles across stochastic traces. [Deterministic figures and raw traces](outputs/investigation/network_transfer/benchmarks/)

Each checkpoint controls both junctions with its original A/B phase order, density normalization and legal actions. J2's A2 input has a zero external queue feature. The rate-free DQN uses the original zeroed rate channels. The original DQN and full-input students see a causal ten-second mean of completed J1 transfers, padded initially with zeros, for the otherwise undefined A2 rate. The rule-based ADB uses the same causal rate estimate and its original isolated forecast, which omits receiving constraints. A 20 s window tests sensitivity of the original DQN. In heavy traffic, the original DQN's A2 adapter spans 0 to 0.56 veh/s at the 5th and 95th episode-average percentiles, extending above the original variable/wave training support of at most 0.435 veh/s. The study includes the three prespecified rate-free seeds and three full-input students from the prior manifest. All hashes matched. Their checkpoint weights were frozen. Student outputs are classifier scores.

### Paired robustness, congestion and progression

The primary panel uses 12 held-out external arrival seeds (6101–6112) per rate (0.08, 0.16 and 0.23 veh/s per external source). Each of the 13 policy configurations sees the exact same three pre-generated Poisson sequences within a regime/seed, verified by stream hash. Runs start with empty links and source queues, last 600 s, and have no warm-up. Unless a fixed offset is specified both signal clocks start in A-green at zero. For the static timing baseline, four separate validation seeds (6001–6004) per regime select among downstream clock advances of 0, 10, 20, 29, 39 and 48 s. The selected advance was 48 s at each rate, equivalent to a 10 s lag in the 58 s fixed cycle. Both fixed baselines use 24 s green. Both pressure baselines use margin 8 vehicles. The receiving-aware variant subtracts A2's above-critical mass from A1's congestion pressure, with all sink pressures zero. It is a heuristic. A full legal cycle at saturated service limits equal per-movement service to approximately 0.249 veh/s with 40 s greens. The 0.23 loads are close to that ideal single-intersection bound. Finite windows do not establish stability of the coupled controls.

| Frozen policy or reference | Light mean vehicle-s | Moderate mean vehicle-s | Heavy mean vehicle-s |
| --- | ---: | ---: | ---: |
| Fixed, zero offset | 3,941 | 9,565 | 20,540 |
| Fixed, validation offset | 3,678 | 8,690 | 19,045 |
| Queue pressure | 4,436 | 10,236 | 21,082 |
| Receiving-aware pressure | 4,436 | 10,453 | 20,992 |
| ADB | 2,742 | 7,018 | 14,993 |
| Original DQN, 10 s window | 4,327 | 10,267 | 19,793 |
| Original DQN, 20 s window | 4,383 | 10,447 | 19,669 |
| Rate-free DQN, seed 513 | 4,162 | 10,300 | 20,428 |
| Rate-free DQN, seed 514 | 3,228 | 8,388 | 17,794 |
| Rate-free DQN, seed 515 | 3,520 | 8,586 | 18,560 |
| Full-input student, seed 513 | 2,667 | 6,940 | 15,001 |
| Full-input student, seed 514 | 2,617 | 6,963 | 15,046 |
| Full-input student, seed 515 | 2,600 | 6,902 | 15,142 |

Paired 95% percentile intervals resample seed-level differences with 4,000 draws per statistic. The original DQN costs more than coordinated fixed time in all regimes, with heavy difference **+748** [191, 1,359] vehicle-s. Rate-free seed 514 improves light and heavy cost, with heavy difference **−1,251** [−1,650, −901], but the moderate interval crosses zero. Rate-free seed 513 loses to coordinated fixed time in all three regimes. Seed 515 improves light demand; moderate and heavy differences are unresolved. Both ADB and the full-input students reduce cost relative to coordinated fixed time. This supports transfer of the arrival-aware physics and imitation policy on this corridor, and mixed policy-level transfer from isolated reward training. The second causal input window does not resolve the original DQN's shortfall. [Paired differences](outputs/investigation/network_transfer/study/paired_vehicle_time.pdf)

To measure progression, we count mass entering the final A2 cell against whether mainline green is available on its first eligible service step. We also shift actual J1 transfers by the unobstructed travel time of 10 s and measure projected arrival-on-green overlap. The first measure is affected by queue storage and receiving restrictions inside A2. Neither measure alone proves anticipation. A2 delay uses the area between its cumulative admitted mass shifted by 10 s and its actual departures; incomplete cohorts are truncated by the window. Across heavy episodes, coordinated fixed time yields **100%** overlap on both definitions and zero A2 excess time in the tested geometry. ADB's two overlap measures are **87.0% and 66.4%**, with 42.8% of time on downstream main green. Although ADB delays A2 traffic more, it saves roughly **4,052 vehicle-s** network-wide, including less excess time on A1, B1 and B2. Near-perfect mainline progression can coexist with a worse network objective. The original DQN's actual overlap is 87.7% but its free-flow projection is 57.3%, illustrating how congestion can inflate the former relative to the latter.

Blocked green means J1 has positive sending demand and the receiving supply is below its otherwise available discharge. A spill episode requires A2 entrance supply \(\leq 0.05\) veh/s on consecutive sampled seconds. In heavy runs, rate-free seed 513 has about **84 s** blocked green per episode versus **0 s** for the offset reference, even though its A2 entrance never crosses the more severe spill threshold. Queue pressure averages 62.4 blocked seconds and 2.2 spill seconds. The receiving-aware heuristic cuts blocked green by **31.8 s** versus queue pressure (paired interval [−49.0, −14.7]) and lowers A2 delay, but its network cost difference **−90** vehicle-s has an interval of [−1,086, 898]. It shifts waiting upstream on A1. Sink counts, residual occupancy, external queues, per-link delay, signal switches and clearance, observation ranges and sample traces are retained with the episode data. Exit counts over 600 s do not establish recurrence or safety. [Representative heavy traces and episode tables](outputs/investigation/network_transfer/study/)

### Common-state mechanisms and independent coupled optimal control

**Arrival time with open receiving.** At fixed J1 counts (two moving and four opposing vehicles), a green age of 12 s and zero external arrivals, move the platoon to front delays of 0, 2, 3, 4, 5 and 6 s. The independent two-plan rule predicts a crossover at **3.62 s**. It, isolated CTM, ADB and the J1-local optimum with open downstream supply all favor switching at delays of 4 s and above. The original DQN keeps throughout. The full-input student with seed 513 follows the local crossover. The corridor-optimal action conditioned on the same 24 s J2 schedule keeps in all six cases. Its switch-minus-keep gap still falls from **+39.36 to +3.36 vehicle-s** as the platoon moves away. Serving the platoon early can allow it to reach J2 during its current green, so the global benefit of keeping extends beyond the point where locally prioritized service would switch. This case shows what transfers from free-flow theory and where the additional junction changes the objective.

**Receiving supply at identical J1 input.** Holding both J1 density fields, queues, phase, green timer and rate features fixed, vary A2 from empty to uniform 0.09 veh/m to jam. J2 starts with the same green clock and the same prescribed 24 s continuation. Zero exogenous inflows isolate discharge timing. All four prespecified mass pairs reverse from global keep to switch between empty and jammed A2. The full J1 observation was exactly equal across each trio; frozen score gaps were identical as well. These are matched cases of information outside J1's observation. They do not imply every congested state should switch.

The plotted four-vehicle green/two-vehicle red pair gives the largest observed change among the four prespecified pairs. At 40 s, the conditional corridor gap is **+87.92**, **−2.00**, and **−2.00 vehicle-s** at initial A2 supply of 0.5625, 0.30 and 0 veh/s. The exact J1-local optimal gaps are **+56.56**, **+31.82** and **−2.11**. All tested networks keep throughout this trio. In the intermediate case, even a controller with complete network state would prefer keep if it optimized only J1 occupancy. The local and global objectives can differ independently of observation aliasing. The open/jam sign reversal survives 35 and 45 s conditional horizons, CTM refinements to 7.5 and 3.75 m with a fixed one-second control clock, and a restricted 30 s joint search with a two-second switch-duration grid. The main 40 s comparison enumerates 968 schedules for J1 with the same prescribed J2 continuation. These are deterministic conditional or restricted optima.

**Discharge audit.** We independently replayed both minimizing action branches of every main comparison and recovered their costs and the exact cumulative network-exit identity to \(10^{-9}\) vehicle-s. For the plotted open case, the keep branch transfers 3.92 vehicles early, starts the A2 exit at step 10 and starts B1 exit at step 12. The switch branch starts B1 exit at step 5 but loses the later mainline exit opportunity in the horizon. In the jammed case the minimizing keep branch transfers no vehicles, and both actions release the same cumulative A2 mass. Switching serves the two B1 vehicles one second earlier, giving the exact −2 vehicle-s difference. At intermediate density, the minimizing keep branch admits 0.30 vehicles to A2 without increasing the measured network exits. This tracks how receiving supply and release propagation interact with the signal clock. Internal transfer can reduce local occupancy immediately, while network occupancy changes only when vehicles exit. [Matched-state figure and raw histories](outputs/investigation/network_transfer/counterfactuals/)

### Reproduction and stopping point

Use the designated remote Python environment from the repository root:

```sh
python -m pytest -q
python scripts/network_transfer.py benchmarks --output outputs/network_benchmarks
python scripts/network_transfer.py study --workers 10 --output outputs/network_study
python scripts/network_counterfactual.py --output outputs/network_counterfactuals
```

The published [compact evidence](outputs/investigation/network_transfer/) includes the raw paired episodes, checkpoint and source hashes, all intermediate receiving states, candidate action timings and network-exit histories. The deterministic benchmark and the stochastic comparisons reproduce the isolated geometry and use the original checkpoints. The four questions have bounded answers: reward-trained transfer is seed-dependent, progression is measurable and can conflict with system-wide cost, hidden receiving capacity and objective mismatch both limit local transfer, and independently computed physical costs explain specific learned successes and failures under those conditions. The two-junction investigation stops here for review. The class manuscript and isolated snapshots are untouched.

## 13. Predictive free-flow network switching theory — initial independent pilot

### From local service to downstream exit time

Consider dry traffic with a free-flow mainline pulse of mass a, front delay tau, opposing service-ready mass b, J1 age 12 s, empty A2/B2 and no downstream receiving restriction. J2 follows a known 24 s fixed-green schedule and starts in mainline green of age e2. Let T_c = 10 s, mu = 0.56 veh/s and L = 5 s. J1's keep-first and switch-first complete-service plans release A at u_K=tau and u_S=max(tau,2L+max(g_min,b/mu)). B starts at v_K=tau+a/mu+L and v_S=L. Both must obey the green bounds.

Define C2(t)=integral_0^t g2A(s) ds. Because the arriving pulse rate equals the downstream saturation rate, the downstream service clock never starves once its leading edge arrives, until its mass has been served (assuming no other queue and unlimited storage). The exit time for mass label z in (0,a] is the generalized inverse E2(u,z)=C2^{-1}(C2(u+T_c)+z/mu), restricted to times after arrival. This is a first-principles service-window model; no CTM-predicted future flux is an input. For finite H use the clipped exit moment M(a,u)=integral_0^a min(H,E2(u,z)) dz. Evaluate exactly by integrating mu*t on successive usable green windows and assigning H to unserved mass. Side-road exits have the same construction with uninterrupted service starting at v. The network two-plan gap is M(a,u_S)-M(a,u_K) plus the side-road exit-moment difference. When B completes, the latter is -b(tau+a/mu). If downstream mainline is continuously green and all service fits in H, T_c cancels and the original isolated two-plan criterion follows. Otherwise the additional term is the downstream waiting-time difference; it can favor either action.

Also implement a clock-aligned delay/queue model: reverse the initial free-flow A1 cell masses into their ballistic arrival sequence, place b in a ready queue, release each via the legal J1 service signal at min(available,mu), shift J1 transfer by exactly ten steps, and serve the resulting J2 point queue on its green. Compute the objective from cumulative sink exits with the pre-step occupancy convention. This reduction is independent of CTM evolution; a separate CTM solver supplies reference values. Unlimited queues are a deliberate approximation, not a general LWR equivalence.

### Numerical pilot and scope

[Code](traffic_cps/network_theory.py), [reproduction script](scripts/network_theory_study.py), [new tests](tests/test_network_theory.py), [pilot gaps](outputs/investigation/network_theory/pilot_gaps.csv), [summary](outputs/investigation/network_theory/pilot_summary.json).

The local Python sandbox could not clone GitHub or access the designated remote host. The pilot used a stand-alone fixture with the relevant TrafficConfig defaults and the corridor_flux and _patterns implementations copied from 87cd7e3. The actual new theory module passed four unit tests locally. The six archived age-zero 40 s cases exactly reproduce the committed conditional CTM action gaps (39.36,27.36,21.36,15.36,9.36,3.36). The new study script imports the real repository modules when run in the checkout. The full repository test suite and remote run are still required before treating this as a completed integration verification. Compact CSV values were exported to nine significant digits; summary errors refer to unrounded pilot values.

The primary panel has 57 deterministic cases (30 for a=2,b=4 across five J2 ages and six front delays; 27 for three other mass pairs, three ages and three delays). No infeasible pulse placement or J1 blockage was allowed in the intended regime; the CTM recorded zero blocked candidate schedules. Enumerate 968 legal J1 schedules over H=40 s; J2 is fixed. A separate 12-case sensitivity uses H=65 s and a restricted 2 s green-duration grid, retaining immediate switch/forced max and the one-second physical clock; compare against 4002 schedules. This is not joint network optimization or a stochastic policy test.

| Prediction | 40 s agreement | 40 s gap MAE (veh-s) | 65 s agreement | 65 s MAE |
|---|---:|---:|---:|---:|
| Continuous two-plan vs same integer-clock CTM plans | 57/57 | 2.130 | 12/12 | 1.714 |
| Discrete delay queues vs same CTM plans | 57/57 | 1.13e-14 | 12/12 | 1.07e-14 |
| Discrete delay queues vs optimal conditional CTM | 57/57 | 1.36e-14 | 12/12 | 8.29e-15 |
| Continuous two-plan vs optimal conditional CTM | 57/57 | 14.038 | 12/12 | 14.476 |

The primary local and global CTM decisions differ in 29/57 cases; 36/57 global references switch. At tau=3, a=2,b=4, the local gap stays +2 while J2 age 0 gives global +21.36 and age 18 gives -4. The latter network decision also holds at 65 s (restricted grid gap -8; early case +58). With six seconds of downstream green remaining, even the earliest A arrival after 10 s misses the current green. Serving the side queue immediately can be preferable. At 40 s, a next-green window beyond H makes both plans lose mainline departures within the horizon; clipping is necessary. The longer check shows that the reversal is not solely due to that truncation. In such cases a keep-first optimum can simply delay switching by one decision, not complete the whole A-first plan, explaining why continuous two-plan gap magnitudes can substantially exceed optimized gaps. Do not claim universal analytical optimality from perfect sign agreement on this small constructed panel.

Frozen original DQN does not receive J2 phase; its output must remain constant for matched J1 observations while the predicted network optimum varies. This extends the earlier observation-aliasing example to **timing alone, without spillback**. No new checkpoint inference was performed in this pilot. The prior archived DQN keeps on the a=2,b=4 tau=3 state. Verify phase-pair input/output equality in the full checkout. General traffic with new arrivals, pre-existing downstream traffic, variable J2 decisions and downstream supply constraints is outside this pilot.

### Reproduce and stop

Run in the designated remote environment from repository root:

```sh
python -m pytest -q
python -m scripts.network_theory_study --output outputs/network_theory_remote
```

Compare generated full-precision cases and summaries against the compact pilot, replay representative schedules through the real Corridor automata, and add an accessible phase/arrival-delay landscape. Preserve older results and the class manuscript. A bounded independent panel near the downstream green closing boundary and on both sides of the next-green reopening can probe failure of the continuous two-plan approximation. Do not retrain or extend topology merely to improve agreement.

### Remote verification and independent phase-boundary check

The remote run used the complete repository tree at `93e1d3d` with Python 3.8.10, NumPy 1.24.4 and PyTorch 2.4.1 CPU. All **45 tests** at that commit passed. All 69 numerical configurations reproduced the archived pilot to its export precision, with largest difference \(4.29\times10^{-8}\) vehicle-s across the saved gap columns. The six age-zero conditional gaps also matched the separate §12 archive to \(10^{-9}\) vehicle-s. Three further tests cover fixed-cycle offsets during clearance and the opposing green. The full updated suite passed **48 tests**, and all 14 isolated snapshot checksums matched. The original pilot rows were reproduced byte-for-byte after the offset extension.

We tested J2 offsets 7–15 s around closing and 41–49 s around reopening, each crossed with seven J1 platoon-front delays (0–6 s), holding \(a=2\), \(b=4\), J1 green age 12 s, dry demand, 150 m links and a 40 s horizon fixed. Six of the 126 states overlap the archived age-12 row and serve as anchors. The other 120 are new. The clock now expresses J2's known phase as an offset from the start of its 58 s cycle, so the reopening panel can start during a side green or clearance. The continuous service-window construction uses those known windows independently. The CTM still enumerates all 968 legal J1 schedules while J2 follows its prescribed fixed-time schedule. There were zero receiving-blocked candidates. The dotted lines in the [switching landscapes](outputs/investigation/network_theory/remote_verification/boundary_landscapes.pdf) mark where the earliest possible arrival \(\tau+10\) meets the respective window edge. Solid lines interpolate the sampled zero-gap contours.

| Comparison | Closing, 63 states | Reopening, 63 states |
| --- | ---: | ---: |
| Continuous vs CTM with the same two plans, keep on ties | 63/63 | 63/63 |
| Continuous vs optimized CTM, keep on ties | 60/63 | 63/63 |
| Continuous vs optimized CTM, keep/switch/tie separate | 60/63 | 61/63 |
| Continuous gap MAE vs the same CTM plans [vehicle-s] | 2.04 | 1.71 |
| Continuous gap MAE vs optimized CTM [vehicle-s] | 16.68 | 2.84 |
| Discrete optimized gap, maximum absolute error vs CTM [vehicle-s] | \(2.84\times10^{-14}\) | \(4.27\times10^{-14}\) |

The exact discrete agreement is for this dry, initially empty-A2, unblocked reference problem on the same clock, with the same continuation set and pre-step occupancy objective. It does not extend to receiving constraints or general congestion. The continuous gap captures the relative delay of its two complete-service plans. Optimizing future switches can change the gap or its sign, even when the continuous prediction correctly ranks the same two CTM plans. Two reopening cases distinguish a CTM tie from a strict continuous keep preference. There were no opposite strict preferences on reopening.

**Independent minimizers and departure histories.** Seven cases used a separate enumeration that branches on the real J1 automaton's legal-action mask at every step and replays all schedules with the actual `Corridor.step`. Each case yielded 834 keep-first and 134 switch-first schedules, with 6,776 replays in total. Both branch minima, their actual switch times and the two complete-service schedules are recorded. Computing the pre-step gap from cumulative exits reproduced the optimized CTM gaps to \(10^{-9}\) vehicle-s. At \(\tau=3\) the first mainline packet arrives at step 13. With J2 offset 10 the current green serves 0.56 vehicles at that step; at offsets 11 and 12 it has already closed. At offsets 44–46, J2 reopens at steps 14, 13 and 12. The keep-first pulse exits first at 14, 13 and 13, and the CTM gap changes from a tie to +2.00 vehicle-s.

All three opposite strict closing preferences occur with the leading edge due one or two seconds before J2 closes. For example, at \(\tau=2\), J2 offset 11, the continuous theory predicts **−6.89** vehicle-s, and the same two clock-aligned CTM plans give **−8.88**, both favoring an immediate switch. The independent optimized CTM gives **+3.12** vehicle-s and keeps for three seconds before switching. The first 0.56 vehicles exit J2 at step 12, just before closure at 13. Both keep continuations obtain those same mainline exits within the horizon. The shorter keep plan discharges B1 at step 8 instead of 11, saving exactly 12 vehicle-s for the four side-road vehicles. This is a missed partial-service continuation in the two-plan approximation. The departure records establish the mechanism directly.

**Frozen phase-only probe.** Across both grids and the age-0/18 diagnostic pair, we held each delay's full J1 input, causal-rate history and legal-action mask fixed while changing only the J2 clock. For the original DQN and three manifest-verified rate-free checkpoints, the 31 input floats and both reward outputs were identical within each delay/checkpoint group. All actions were unchanged in all 512 evaluations. At \(\tau=3\), the optimized CTM gap moves from **+21.36** at offset 0 to **−4.00** at offset 18, while the original DQN returns approximately \((0.00738,-2.56518)\) for keep and switch and chooses keep in both. Rate-free seed 513 always switches on that pair, while seeds 514 and 515 keep. This is aliasing of downstream timing in the available input, with no change in receiving constraints or trained weights.

[Remote verification artifacts](outputs/investigation/network_theory/remote_verification/) contain full-precision pilot reproduction, boundary cases, independently minimizing schedules and trajectories, checkpoint hashes, frozen outputs, figure and test log. Reproduce on the designated remote environment:

```sh
python -m pytest -q
python -m scripts.network_theory_study --output outputs/network_theory_remote
python -m scripts.network_theory_audit --pilot-run outputs/network_theory_remote --output outputs/service_boundary_audit
```

This completes the bounded two-intersection service-window verification. It leaves the archived class manuscript and existing trained networks intact.

## 14. Physics-guided learning: identify information and objective separately

### Quantified information limitation (archived data reanalysis)

For a set G of states with exactly the same original local observation and the same legal actions, a deterministic memoryless policy must select the same action. Write Delta_i = J_switch - J_keep from the conditional network CTM reference. Under uniform weighting of the sampled states, the minimum achievable mean first-action regret of any such policy is sum_G min(sum_i max(0,-Delta_i), sum_i max(0,Delta_i))/N. The minimum number of strictly wrong actions is sum_G min(n_positive,n_negative), treating ties as either action. The regret-minimizing and error-minimizing policies need not be the same. These are lower bounds relative to the stated deterministic conditional optimizer, not bounds on stochastic closed-loop performance.

Independent reaggregation of the 126 phase-edge states in §13 gives seven local observation groups, 20 unavoidable strictly wrong actions and 0.69206349 vehicle-s mean regret (uniform weights). The 12 receiving-supply states from §12 give four groups, four unavoidable strictly wrong actions and 2.0 vehicle-s mean regret. The phase observations were checked in §13. The supply groups use the exact saved feature vectors. The selection is constructed, not representative of ordinary operation. Reproduce with python -m scripts.network_aliasing_audit. This establishes why improving training on the same observations alone cannot eliminate every error.

### Initial implementation (not yet trained or remotely verified)

New traffic_cps/network_learning.py retains the original rate-free local features, appends per-outgoing-movement causal features for downstream link presence, entrance receiving fraction, occupied storage fraction, free-flow travel time normalized by clearance, downstream phase one-hot and elapsed clock. All four ablation modes have the same 53 input channels; unavailable fields are zero masked. Sink movements use zero features and no internal-link flag. J1's internal flag is constant in all modes. This mapping is for the existing one-way corridor only. No future signal action or future stochastic arrivals enter observations. Instantaneous receiving supply plus storage does not uniquely specify future receiving capacity, and a downstream phase clock does not determine future adaptive actions. In the first controlled task J2 is fixed-time, so its future schedule can be deduced from the clock and known fixed duration.

Two reward choices use the same pre-step occupancy convention: -dt*N_J1/50 or -dt*N_network/50. The new script scripts/network_learning_study.py implements a bounded 2x2 experiment training J1 only with J2 fixed at 24 s greens; same architecture, legal masks, initialization and training budgets, shared episode scenarios and continuing-task bootstrap. The global reward scale can differ in magnitude; this is a potential learning confound to document. No trained results are claimed for this implementation. Three new tests check feature masks and pre-step cost accounting. The actual suite and smoke run must be performed remotely. See ROADMAP.md for evaluation and physical diagnostics. Preserve original checkpoints and report.

### Verified factorial protocol

Only J1 learns. J2 follows 24 s fixed-time greens throughout training, held-out evaluation and the conditional reference. All twelve learners used the same 53-input, two-layer network, masked Double DQN, 180 episodes of 300 s per seed, and the prespecified seeds 513–515. The scenarios drew IID Poisson arrivals at .08, .16 or .23 veh/s per external source and randomized the downstream offset. The matched held-out set used 36 new 600 s streams with 12 per intensity. Report all three seeds. Factorial differences use the same stream within each seed and compare augmentation at fixed objective, objective at fixed information, and their interaction. Percentile intervals resample matched seeds and streams within demand levels and are descriptive with only three training seeds. The local and network rewards use the same divisor. Changing the objective therefore changes reward magnitude as well as which traffic it counts.

The mechanism panel includes 126 archived timing states, the separate offset 0/18 timing pair, 12 archived supply states, and 38 new dry states. The 30 independent timing states combine two new mass pairs, three front delays and five downstream offsets. The eight independent supply states interchange a 0.135 and 0.015 veh/m cell between the ends of A2 at equal total storage and fixed signal clocks. This changes current entrance supply and the spatial configuration that can influence future service. The original supply panel changes both entrance capacity and stored mass. Neither comparison claims to hold future receiving capacity fixed.

The visited panel is separate. Nine ordinary fixed-time trajectories each contribute two legal A-green states after second 100, selected by maximum and minimum available receiving fraction at distinct times. Their A2 inlets all had full instantaneous supply. Three separate asymmetric overload trajectories (.42/.05/.08 veh/s, J1 local ADB, J2 fixed at offsets 0/17/43) supply the first open legal A-green state and first restricted legal A-green state after second 100 with receiving fraction below .70. These visited states use a constant conditional CTM forecast equal to the scenario's known mean rates. Dry states have zero external arrivals. The 40 s, one-second legal J1 schedule search minimizes undiscounted pre-step network occupancy with J2 fixed and no terminal cost. In free flow we also compare the independently derived continuous two-plan theory and discrete queue optimizer. The network outputs are raw discounted reward-score gaps, so only their ranking and decisions are compared with the CTM gaps. First-action regret uses the optimal CTM continuation for each first action. Forced continuations instead follow the corresponding frozen policy after step zero.

### Held-out performance and factorial contrasts

Each entry is mean network vehicle-seconds in a 600 s episode, giving each demand level equal weight.

| J1 observation / reward | Seed 513 | Seed 514 | Seed 515 | Mean |
| --- | ---: | ---: | ---: | ---: |
| Local / local | 10,802 | 10,943 | 10,660 | 10,802 |
| Augmented / local | 11,238 | 11,054 | 10,826 | 11,039 |
| Local / network | 11,293 | 10,844 | 10,986 | 11,041 |
| Augmented / network | 11,076 | 10,956 | 11,343 | 11,125 |

The frozen original DQN averaged 12,095, the three frozen rate-free agents 12,038/11,204/11,322, fixed time 11,337, and local ADB 10,376. Augmented/network reduced cost relative to the original frozen DQN by 969 veh-s (8.0%, paired 95% interval −1,250 to −687 veh-s). Corridor-trained local/local improved on the same checkpoint by 1,293 veh-s (10.7%). Augmented/network cost 324 veh-s more than local/local (+3.0%, paired interval −29 to +686), and 750 more than ADB (+7.2%, +490 to +1,025). Each augmented/network seed had higher average cost than its matched local/local seed. Each learning configuration averaged more than fixed time at .23 veh/s. ADB had the lowest mean cost at each tested rate.

| Intervention | Mean change in network veh-s | Descriptive paired 95% interval |
| --- | ---: | ---: |
| Add observation at fixed local reward | +237 | −17 to +471 |
| Add observation at fixed network reward | +84 | −230 to +401 |
| Change reward at fixed local input | +240 | −99 to +546 |
| Change reward at fixed augmented input | +86 | −285 to +486 |
| Observation main effect | +161 | +5 to +324 |
| Reward main effect | +163 | −105 to +428 |
| Interaction | −153 | −630 to +278 |

Across all demands, augmented/network averaged 258.91 exits, 22.89 vehicles remaining, 19.91 blocked J1 green seconds and 114.78 J1 clearance seconds. Local/local averaged 259.29 exits, 22.51 remaining, 20.88 blocked and 132.45 clearance seconds. Heavy demand accounts for all blocked green time in augmented/network. The largest stepwise mass residual across all held-out policies was 3.29e−14 vehicles. Detailed per-seed, per-demand and paired comparisons are in the archive. The experiment shows no aggregate cost benefit from these physics-guided inputs or the objective change at this budget. [Paired factorial and mechanism figure](outputs/investigation/network_learning/diagnostics/factorial_comparison.pdf)

### Timing, receiving capacity and partial service

**Timing.** The discrete arrival-queue optimum reproduced all 158 free-flow conditional CTM gaps with maximum difference 4.62e−14 veh-s. Across the 30 new timing states, continuous theory had zero opposite strict actions and one tie difference against its own CTM plans. Against optimized CTM it had two opposite strict actions and one tie difference. The same-plan gap MAE was 1.65 veh-s, and the optimized gap MAE was 7.02 veh-s.

In the 126-state archive there are 241 same-upstream pairs with strictly opposite CTM actions. The augmented/network reward-score gap moved in the physically correct direction on 138, 190 and 209 pairs by seed, compared with 110, 82 and 71 under augmented/local. None of the variants chose both actions correctly on any of those 241 pairs. On the independent timing panel, augmented/network moved in the right direction on 8, 22 and 23 of 25 reversal pairs, and chose both actions correctly on 0, 1 and 2. The frozen and local-input controls gave identical scores within each matched group. For the offset 0/18 anchor, the CTM gap changes from +21.36 to −4.00 veh-s. All three augmented/network scores became more favorable to switching but neither seed 513 nor 514 stopped choosing switch and seed 515 kept in both. These pair counts are descriptive. A state can contribute to multiple pairs.

**Receiving.** None of the learned or frozen agents chose both actions correctly on any of the eight strict supply reversals from §12. Under augmented/network, the reward-score direction was correct on 5/8 for seed 513 and 0/8 for seeds 514 and 515. In the four new equal-storage pairs, entrance receiving fell from full capacity to 13.3%. CTM still kept in both states, with its keep advantage shrinking from 26.68–49.60 to 6.36–8.36 veh-s. Augmented/network ordered these four gap pairs correctly on 4/4, 0/4 and 4/4, but changed the selected action on one, two and two pairs respectively. Some sensitivity therefore produced a wrong switch where CTM still preferred to keep. On the six separately sampled overload states, augmented/network averaged 4.40 veh-s regret per state versus 0.57 for local/local and the original frozen DQN. On the 18 ordinary visited states, corresponding averages were 2.98, 1.13 and 0.04 veh-s. These deliberately small samples use a deterministic conditional forecast and do not estimate stochastic population regret.

**Partial service.** In all three archived strict closing reversals, augmented/network seed 515 both kept initially and switched at the CTM-optimal time (2, 3 and 6 s in the order `phase_1_12`, `phase_2_11`, `phase_4_8`). It transferred 0.56, 0.56 and 1.12 vehicles before its first switch, and exactly those volumes exited J2 in its closing green. Both augmented/network seeds 513 and 514 switched immediately in all three cases, yielding zero mainline exits in the current window. In `phase_2_11` all three local/local policies kept initially but continued one or two seconds too long. That allowed extra internal transfer, gained no additional J2 exits, and cost 4–8 more veh-s before the horizon. On this case seed 515's 40 s replay gave 113.20 veh-s versus 116.32 for its forced switch, and its gamma-discounted network-cost difference was +1.87 veh-s. This validates the actual selected continuation in this example. It does not calibrate the learned Q values. Local/local seed 513 and local/network seed 515 also recovered the correct partial-service continuation in `phase_4_8`, and frozen rate-free seed 514 recovered it in `phase_1_12`. The observed mechanism is neither exclusive to augmentation nor consistently learned across seeds. [Cumulative departure comparison](outputs/investigation/network_learning/diagnostics/partial_service_departures.pdf)

### Verification, reproduction and stopping point

The unmodified `0ac3bab` checkout passed 51 remote tests and the two-episode 300 s smoke. The frozen smoke exposed a missing historical adapter flag in the original DQN. The loader now checks the archived SHA-256 and uses the archived rate-aware adapter for that file, while checking the recorded flags when present. The 360 s two-episode smoke passed with all four original checkpoints and six optimizer updates per learning variant. All **53 tests** passed after adding direct checks for all six phase channels and for the local/global cost difference across a conserved internal transfer. All 14 isolated snapshot hashes matched. Each full fit made **13,326 updates**. Initial weights matched across factors for each seed, every fit changed the weights, training-stream hashes and offsets matched across factors, and recorded rewards equaled the intended pre-step cost totals divided by −50. The original and rate-free checkpoints were verified against the committed manifest, and only J1 learned.

[Archived results](outputs/investigation/network_learning/) include all twelve checkpoints and hashes, training logs, held-out rows, contrast intervals, state and score tables, forced continuation traces, figures, source hashes and test/smoke metadata. Reproduce in the designated remote environment from the repository root with the repository import path active:

```sh
export PYTHONPATH=".${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q
python -m scripts.network_aliasing_audit
python -m scripts.network_learning_study --output outputs/learning_smoke --seed 513 --episodes 2
python -m scripts.network_learning_study --output outputs/learning_update_smoke --seed 513 --episodes 2 --horizon 360 \
  --frozen outputs/final/dqn.pt outputs/investigation/seed_study/ckpt/no_rate_obs_s51[345].pt
for seed in 513 514 515; do
  python -m scripts.network_learning_study --output "outputs/factorial/$seed" --seed "$seed" \
    --frozen outputs/final/dqn.pt outputs/investigation/seed_study/ckpt/no_rate_obs_s51[345].pt
done
python scripts/network_learning_diagnostics.py --runs outputs/factorial --output outputs/learning_verified
python -m scripts.network_learning_report --runs outputs/factorial --diagnostics outputs/learning_verified
```

The bounded factorial is complete. Physics supplies observable variables that remove the exact aliases, and it explains why a few learned continuations work. Available inputs and network reward alone yielded inconsistent behavioral changes and higher average cost than the local/local control. The result is specific to training from scratch in this fixed-J2 corridor. The experiment does not establish zero-shot benefits, generalization to adaptive J2, or which individual augmented feature caused a response.

## 15. USC CARC reproduction workflow for freeway ramp metering

The owner authorized cluster job setup on `freeway-ramp-metering` after review of
the bundle at `fdd849d` (base `ec0d0a3`). The downloaded course `HPC-Instructions.md`
files identify Discovery and its Conda/Slurm workflow. Current official CARC
guidance was checked on 2026-12-07; [the run guide](cluster/carc/README.md) links
those sources and gives the complete setup and reproduction commands.

`scripts/carc_jobs.py` submits one-CPU batch presets for the full test suite,
freeway E1/E2, the ramp-corridor study and the isolated fixed-time certificate
sweep. Existing scenario defaults, seeds and model equations are retained. E2
adds an output-directory argument with its historical default unchanged. The
batch path records commands, source/config hashes, Git state, Python/package
versions, Slurm metadata and return codes, and checks original snapshot hashes
before and after each workload. Results and logs go into fresh directories
under `outputs/carc/` by default, separate from archived study outputs.

Local checks passed: 11 offline launcher tests, batch-shell syntax, all five
submission dry runs, Python 3.10 syntax for the changed Python files, whitespace
checks and all 14 historical snapshot hashes. The full pytest command stopped
at `No module named pytest` in the local Python 3.14 environment; numerical
dependencies are also absent. The recorded cluster test remains required.

This is execution infrastructure, not a new numerical result. Local validation
uses mocked scheduler/workload calls and does not launch simulations. No remote
login, environment creation or job submission occurred during preparation. The
next verification step is the recorded `tests` preset on an allocated Discovery
compute node, followed by selected reproduction jobs with successful-test
dependencies. Their logs and manifests must be reviewed before updating any
scientific claims. Adaptive/robust MPC stubs and further training remain outside
this task.

### Remote verification and reproduction

The owner subsequently authenticated a shared SSH session and authorized the
mini-project allocation. A separate private checkout received the branch and
uncommitted execution tooling. The agent runtime's system SSH executable could
not resolve its local UID, so `scripts/carc_mux.py` uses the documented OpenSSH
v4 control protocol to reuse the owner's authenticated socket. It cannot create
or authenticate a new connection. Its four fake-master tests cover descriptor
passing, remote exit codes, unsupported versions, rejection and missing status.
The batch installer is `cluster/carc/setup.sh`.

Two integration issues were repaired before experiments ran. First, activating
Conda set `CONDA_PREFIX` but left the module's Python ahead on `PATH`. The first
installer therefore added 37 new Python 3.12 user-site packages. Both batch
scripts now invoke the project prefix's Python explicitly; installation uses
isolated pip and jobs disable user-site imports. A compute-node rollback backed
up and removed those 37 additions after checking their exact names, versions,
user-site locations and that the original installer had not uninstalled prior
versions. The recovery archive remains in the private remote checkout, with
its SHA-256 in the verification record. Second, the batch-script regression
test inherited CARC's exported `module` shell function, defeating its fake
commands; filtering exported shell functions fixed the test isolation. The
failed test gate's four dependent jobs were canceled before a new gate and
fresh study submissions.

The corrected environment uses Python **3.11.18**, NumPy **2.4.6**, PyTorch
**2.15.0+cpu**, CVXPY **1.9.4** and HiGHS **1.16.1**. The full compute-node suite
passed **93 tests and 10 subtests** (103 JUnit checks). The successful test job
and all four existing reproduction presets exited zero. Each used one CPU
with an 8 GB memory request; the four study jobs finished in 7–57 seconds of
Slurm elapsed time. This is execution provenance, not a controlled speed study.

| Preset | Compared archived evidence | Verification |
| --- | --- | --- |
| `e1` | 15 baseline summary rows | All fields match |
| `e2` | Embedding/estimator Markdown summary | Byte-identical |
| `corridor` | 3 benchmark, 30 certificate, 168 episode, 14 mean and 24 paired rows | Largest numeric difference \(1.78\times10^{-15}\) |
| `certify` | 402 fixed-time certificate rows | All fields match |

Seven CSVs contain **656 matched rows** in total, with no differences outside
the declared comparison tolerance (absolute \(10^{-7}\), relative \(10^{-8}\)).
Every successful run's source/config hashes match the local code, and every
manifest independently reports all 14 original snapshot hashes matching before
and after execution. The local originals also retain their checksums. This
confirms computational reproduction of the archived models; it adds no new
traffic regimes, controller training or physical-validation claim.

[Compact evidence](outputs/investigation/carc_reproduction/) contains the
comparison record, relative source/config hashes and resolved requirements
(editable path normalized to the repository). The full downloaded runs,
manifests, logs, rollback verification and Slurm accounting are under ignored
`outputs/carc/reproduced/`; connection details and job IDs are in ignored
`outputs/carc/access/`. The [CARC guide](cluster/carc/README.md) gives setup,
submission and collection commands. All jobs, including cleanup, are complete.
The next action is owner review, not a new simulation campaign.

## 16. Local formal specifications and bounded frozen-DQN verification

**Authorization and scope (8 December 2026).** The owner requested a new branch
and a Savla-related formal-methods direction, then explicitly prohibited CARC.
The branch is `formal-methods-verification`, from `freeway-ramp-metering` at
`fdd849d`, retaining its uncommitted workflow changes. This entire bounded study
runs locally. No new training, checkpoint selection, larger geometry or class
manuscript revision is included.

[Specifications and proof argument](docs/FORMAL_VERIFICATION.md) distinguish
inductive physical invariants, all-legal timed-signal guarantees, exact-real
frozen-network actions and finite-horizon source-queue bounds. The proof target
is the rational mathematical CTM and the stored ReLU weights interpreted over
the reals, **not** every floating-point execution, the PDE or physical roads.
Bounded arrival counts are an assumption, not a consequence of bounded Poisson
intensity. Virtual source-queue storage is a warning proxy, not collision safety.

### Recreated mechanism and independent proof obligations

Li–Savla's [ramp-metering paper, equation (14)](https://arxiv.org/html/2308.05265v3)
motivates set-valued prediction using a mixed-monotone embedding. We recreate
its two-cell, fixed-known-parameter, zero-metering specialization, with capacity
drop and the paper's continuing-fraction convention. This is not their complete
adaptive estimator/MPC, nor a transfer of its stability theorem to DQN. The
[signal-timing paper](https://arxiv.org/html/2503.10934v1) likewise motivates
augmented bounds, but uses different queue dynamics and phase-split controls.

Seven exact-real counterexample queries are UNSAT: CTM density/queue invariance,
vehicle conservation and monotonicity; and Savla-kernel diagonal consistency
against independently written plant equations, interval containment, M2 and M3.
A deliberately false ordinary-monotonicity claim for the capacity-drop plant
is SAT. At upstream counts 5 and 5.1 with the downstream cell empty, upstream
capacity drop reduces downstream inflow despite the larger upstream state.
This is a negative control motivating the mixed-monotone construction, not an
unexpected defect in either paper or the existing documented plant assumptions.

The independently represented signal graph matches all reachable implementation
edges in the tests: 90 states and 154 legal edges. Removing edges that serve one
approach leaves an acyclic graph whose longest path has 50 intervals, for either
approach. This establishes the tight actual-service opportunity bound, including
the action-triggered yellow interval; it does not guarantee complete service.

### Frozen-policy feedback reachability

Rational affine/ReLU interval propagation bounds the final action gap directly;
the actual finite masking sentinel and keep-on-tie rule are retained. Additional
interval-guided SMT queries prove **keep throughout every initial observation
box** in the three-row panel. Each corresponding uniform-switch proposition has
a midpoint counterexample. These action certificates apply only to the identical
observation boxes. Unresolved future actions are both retained; boxes are merged
only at identical phase/clock states. Monotone corner propagation and outward
dyadic rounding enclose every bounded-arrival real-model continuation.

The panel was fixed before its outcomes: all cells/approaches independently span
the intervals in the specifications, with A green at age 8 and a 16-step horizon.

| Domain | Every density | Each source queue | Arrival/rate interval | Queue specification |
|---|---|---|---|---|
| Light | 0–0.005 veh/m | 0–1 veh | 0.08–0.12 veh/s | Proved; margin 44 veh. |
| Near storage | 0.025–0.035 veh/m | 43–44.5 veh | 0.2–0.3 veh/s | Proved; margin 0.5 veh. |
| Congested | 0.12–0.15 veh/m | 40–42 veh | 0.1–0.2 veh/s | Refuted by an exact concrete trace. |

The congested witness starts at the upper initial corner with constant upper
arrivals. At step 16, source queues are approximately 45.191666 and 45.2 vehicles.
It violates the 45-vehicle warning threshold despite legal signals and bounded
arrivals. This does not prove a learning failure or that another controller could
avoid this transient from the same nearly full state. Both safe boxes also
certify when all legal controllers are admitted: no uniquely learned safety
advantage is claimed. The initial neural proofs remove one branch per case;
later ambiguity is deliberately not hidden. A one-box abstraction-budget negative
control returns `inconclusive`, never a false certificate.

All 48 exact-real corner actions agree with independent replay using the original
float32 PyTorch policy and unmodified float64 CTM. Maximum state discrepancy is
below `4.27e-14`, mass residual below `2.85e-14`. These confirm implementation
consistency on those traces, not uniform floating-point guarantees. All fourteen
original snapshot hashes remain unchanged.

### Reproduction, limitations and stopping point

Run locally, in an environment with `requirements-formal.txt`:

```bash
python -m pytest -q tests/test_formal.py
python scripts/formal_verification.py --output outputs/formal-verification-new
python -m pytest -q
```

[Compact evidence](outputs/investigation/formal_verification/README.md) includes
exact boxes and traces, standalone negated SMT queries, solver/package versions,
neural-action outcomes, graph service witnesses, source/checkpoint/query hashes
and historical snapshot checksums. An existing output directory is refused.
The local environment reuses pre-existing numerical dependencies without modifying
the base environment; missing solver/YAML downloads were hash-verified. DNS
troubles, an initial solver-coercion error, coarse independent-logit bounds and
unrefined neural-query timeouts are recorded in HANDOFF.md; none were reported
as proofs. Final interval-guided queries resolve the three initial action boxes.

This completes a bounded model/guard/frozen-policy milestone, not proof of DQN
convergence, optimality, arbitrary-demand queue stability, finite-ramp adaptive
MPC, infinite-horizon safety or the coupled corridor/freeway system. The next
action is owner review. An invariant-set runtime safety filter would be a
separate controller-changing extension, not an implicit continuation here.

Final local regression passes all 103 tests and 10 subtests, including ten new
focused tests. The fourteen standalone SMT files reproduce their recorded solver
results; all source/query and fourteen original snapshot hashes match. The
pre-existing local fake-socket fixtures required sandbox permission, not real
SSH or cluster access. Whitespace checks pass and the original core, network,
manuscript and numerical snapshots are unchanged. `validation.json` records the
compact final audit without copying personal host/path metadata from local JUnit.
