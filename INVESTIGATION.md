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
3. **What positions are worth in closed loop.** About 5% of total vehicle-time on 150–600 m roads,
   on top of a 8–16% gain from planning with the information max-pressure already has. Counting
   moving vehicles as if queued costs about 20% (§4).
4. **The DQN.**
   * Its advantage over max-pressure is seed-dependent as committed (−11% to +7%).
   * With the arrival-rate features removed it is robust: 10 of 10 seeds better, by 9.7%.
   * It acts like a count-based controller and stays 13.5–22% above the full-state planner (§4–5).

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
