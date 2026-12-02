# Changelog

`outputs/final/` (the report's snapshot) is unchanged throughout. `SHA256SUMS.txt` records the
package as first committed (c91de82): every file under `outputs/final/` still matches it, and
the four source files listed below differ from it on purpose.

## 2026-12-02: verification, fixes and follow-up investigation

Verification of the committed package (Python 3.12, torch 2.15, numpy 2.5, pandas 3.1, on a
20-core Apple M1 Ultra):

* The 8 original tests pass, the smoke run works, and the stress results match REPORT §7.2.
* Re-evaluating `outputs/final/dqn.pt` with `--no-train --eval-seeds 12 --horizon 300` reproduces
  `outputs/final/episode_metrics.csv` exactly (72 of 72 rows, zero numeric difference), and
  `baseline_validation.csv` too.
* The paired bootstrap intervals agree within resampling noise.
* Trace audit: green 8–40 s, yellow 3 s, all-red 2 s, no conflicting greens, and identical arrival
  streams for every policy in all 24 held-out cases.

Fixes. Physics, scenario seeds, training budget and metrics are unchanged.

* **`traffic_cps/bellman.py`: reduced model rounding.**
  * *Bug:* queues were rounded to whole vehicles after every 2 s step. The per-step arrivals (0.44
    and 0.50 vehicles) were rounded away, so a red queue at an even count never grew.
  * *Fix:* the default is now exact queues (`bin_width=None`). `ReducedConfig(bin_width=1.0)`
    reproduces the stored map, and a test checks that.
  * *Effect:* on the report's grid no preferred action changes; Δ changes by up to 33.5
    vehicle-seconds.
* **`stress_test.py`** wrote into `outputs/final/`. It now writes `outputs/stress/stress_results.csv`
  by default and takes `--output`.

New options. Their defaults reproduce the original behaviour.

* `TrafficConfig(observe_rates=False)` zeroes the two arrival-rate features of the observation, for
  an information-parity ablation. The input size is unchanged.
* `train_dqn(..., bootstrap_truncation=True)` keeps the bootstrap term at the time limit (a
  continuing-task target); the checkpoint records the setting.
* `CTMIntersection.demand_rate(t)` queries the mean-rate profile at a future step (planners only).

New code:

* `traffic_cps/planner.py`: exact finite-horizon first-action values on the full CTM state, by
  enumerating every legal switching schedule. Tests check it against `env.step` and against
  exhaustive search.
* Scripts:
  * `scripts/platoon_rule.py`: matched-count counterfactuals and the platoon delay rule;
  * `scripts/spatial_value.py`: closed-loop planner with full vs queue-only state, road lengths
    150–600 m;
  * `scripts/seed_study.py`: 10 training seeds × 3 variants;
  * `scripts/dqn_vs_planner.py`: seed-averaged DQN variants against the exact planner;
  * `scripts/bellman_exact.py`;
  * `scripts/investigation_figures.py`.
* `tests/test_extensions.py`: 8 tests.
* Results: `INVESTIGATION.md`, `outputs/investigation/`.

Documentation:

* REPORT.md has a follow-up note under its status line; its body is unchanged.
* REPORT.pdf has not been regenerated and still matches the original report text.
* README.md and AGENTS.md point to the follow-up.
