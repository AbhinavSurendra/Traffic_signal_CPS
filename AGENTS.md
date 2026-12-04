# Instructions for the local coding/research agent

## Immediate task

Start by reading `README.md` and `REPORT.md`, then inspect `traffic_cps/core.py`, `traffic_cps/rl.py`, `traffic_cps/bellman.py`, and `tests/test_system.py`. The aim is to **run and independently verify the existing implementation** before changing it. This repository is a preliminary CSCI 513 research prototype, not a certified road-signal controller.

## Reproducibility steps

From the repository root in a virtual environment:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python run_experiments.py --train-episodes 8 --eval-seeds 2 --horizon 120 \
  --skip-bellman --output outputs/smoke
python stress_test.py
```

Re-evaluate the committed 180-episode checkpoint **without overwriting the original reported results**:

```bash
mkdir -p outputs/reproduced
cp outputs/final/dqn.pt outputs/reproduced/dqn.pt
python run_experiments.py --no-train --eval-seeds 12 --horizon 300 \
  --output outputs/reproduced
python scripts/paired_bootstrap.py --metrics outputs/reproduced/episode_metrics.csv \
  --output outputs/reproduced/paired_bootstrap.json
```

A fresh full training run uses `--train-episodes 180`, with a **new** output directory, e.g. `outputs/retrained`. Such a run should be compared with—not silently substituted for—the committed `outputs/final` snapshot.

## Core invariants / things to check

1. CTM: admissible CFL time step; bounded road densities; nonnegative upstream queues; conserved vehicle mass (arrivals - departures).
2. Signal: green minimum 8 seconds, maximum 40 seconds; yellow 3 seconds and all-red 2 seconds; never conflicting greens. The code treats yellow as zero discharge as a **modeling simplification**, not as traffic engineering compliance.
3. Learning: only keep/switch requests during legal states; no peek at future stochastic arrivals.
4. Evaluation: identical random demand streams per held-out policy; baseline tuning uses validation seeds disjoint from test seeds; do not select hyperparameters on test seeds.
5. Monitoring: finite-trace STL-*style* monitors are empirical tests, not formal proof of bounded queues for arbitrary arrivals.
6. Bellman: reduced two-point-queue, deterministic finite-horizon solver; **not** an optimal value function for the complete spatial CTM.

## Scientific interpretation / what is NOT established

- The reported DQN advantage over validation-tuned max-pressure is about 3.1% in the committed snapshot, but the paired 95% percentile bootstrap interval crosses zero. Do not claim statistical superiority.
- A 5 x 5 equal-mass spatial-placement probe found no different actions between upstream and downstream placements. Do not claim learned spatial-memory sensitivity.
- Further research goal: independently compute finite-horizon first-action values on matched aggregate queue states with different spatial density profiles. Determine when wave travel times, spillback, arrivals and clearance losses change the optimal switch decision. Prefer direct CTM counterfactual planning / Bellman derivations over a fitted explainability surrogate.
- The pressure baseline is a queue-pressure-inspired single-intersection heuristic, not a formal network max-pressure optimality theorem.
- The cost is vehicle-seconds **in the modeled system**, not pure delay relative to free-flow traffic.

## How to extend responsibly

Make small changes with tests and record changes to scenario seeds, physics parameters, training budget and metrics. Preserve original artifacts in `outputs/final/`. For a paper, add independent CTM validation cases, matched-state counterfactuals, regime sweeps, multiple training seeds and uncertainty analysis. Do not present this as a deployment-ready traffic control system.

## Repository hygiene

Do not commit credentials, raw personal/course files, private classmate work, `.venv/`, or generated `outputs/smoke/`/`outputs/reproduced/` directories. No license has been selected; ask the owner before making the repository public or adding a license.

## Follow-up status (Dec 2026)

[`INVESTIGATION.md`](INVESTIGATION.md) reports:

* the verification;
* the reduced-Bellman rounding fix;
* the exact full-CTM planner (`traffic_cps/planner.py`) and the platoon delay rule;
* closed-loop tests of spatial information;
* the multi-seed DQN study.

[`CHANGELOG.md`](CHANGELOG.md) records every code change. Default behaviour is unchanged except:

* `bellman.py` now uses exact queues (`ReducedConfig(bin_width=1.0)` reproduces the snapshot);
* `stress_test.py` writes to `outputs/stress/`.

Second round (same day, INVESTIGATION.md §6–8):

* `traffic_cps/arrival_rule.py`: an arrival-curve delay-balance rule. It reproduces the exact
  planner in closed loop and shows that positions matter through stop-line arrival times.
* `scripts/regime_sweep.py`: a regime map with the new `profile="platoon"` arrivals.
* `scripts/distill_planner.py`: DAgger imitation of the planner by the DQN's network.
* Compare road lengths on **signal delay**: total vehicle-seconds minus
  `evaluation.unsignalized_reference`. Total vehicle-seconds include free-flow travel time.

## Independent confirmation before publication

The later boundary-flux and Bellman-to-DQN extensions are in INVESTIGATION.md sections 9–10. Section 10 holds initial density fixed while imposing a temporary inlet cap, and separately relocates congestion at fixed counts and stop-line density. One inlet-cap reversal survives mesh and horizon refinement. Use the designated remote resource for future numerical runs, and keep its connection details out of version control. The next task is to test whether a receiving-constrained arrival estimate recovers the CTM action gap on these cases.

The packaging session reproduced the committed reference `episode_metrics.csv` exactly (all 72 policy x demand-case rows equal) by loading `outputs/final/dqn.pt` with `--no-train --eval-seeds 12 --horizon 300`. The 8 automated tests passed, and an 8-episode / 2-seed smoke training run succeeded. These checks verify computational consistency, not physical realism beyond the stated model.
