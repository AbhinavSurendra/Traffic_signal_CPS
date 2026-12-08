# Changelog

## 2026-12-08 — Local bounded formal verification

- Continued on the requested `formal-methods-verification` branch, preserving the uncommitted earlier cluster-workflow changes. This task uses no CARC access, remote compute, new training or checkpoint changes.
- Added precise specifications/assumptions and a known-parameter, zero-metering two-cell specialization of Li–Savla's mixed-monotone capacity-drop embedding. Recreated the kernel, not the adaptive MPC controller or its stability theorem.
- Added exact-rational CTM reachability, exhaustive signal graph/service checks, outward-rounded ReLU bounds and interval-guided SMT action checks for the frozen original DQN. Only UNSAT-proved actions on identical observation boxes prune branches; ambiguous feedback actions remain branched and equal-clock boxes are conservatively hulled.
- Proved CTM invariance, conservation and monotonicity; four Savla-kernel obligations; and initial keep actions across all three prespecified traffic boxes. Exhausted 90 signal states and 154 edges, with tight 50-interval non-service bounds. Two 16-step queue domains certify; a congested upper-corner trace exceeds 45 vehicles and agrees with unmodified CTM/PyTorch replay. The safe domains also certify for all legal controllers, so no unique learned-policy safety benefit is claimed.
- Added ten focused tests, optional Z3 requirements, standalone SMT queries and compact source/checkpoint/snapshot provenance. Recorded limitations for Poisson tails, floating-point execution, larger models and DQN training guarantees. Original manuscript and all historical snapshots remain unchanged.
- Final local regression: 103 tests and 10 subtests pass. All fourteen standalone SMT queries reproduce, all source/query and fourteen snapshot hashes match, and whitespace checks pass. The pre-existing fake-socket tests needed local sandbox permission only; no actual SSH or CARC access occurred.

## 2026-12-07 — Add USC CARC CPU job workflow

- Added Slurm submission and compute-node recording for the existing tests, freeway E1/E2, ramp-corridor and fixed-time certificate studies, with dry runs, success dependencies, configurable allocation/environment paths and separate output directories.
- Record source/config hashes, Git state, Python/packages and workload exit status; check the historical snapshot before/after each job. E2 accepts `--out` so cluster reproduction does not overwrite archived figures.
- Documented transfer, Conda setup, submission, monitoring and result collection in `cluster/carc/README.md`, using current official CARC guidance and the local course workflow. No remote jobs or new numerical experiments have been run during setup.
- Passed 11 offline launcher tests, shell syntax, dry-run presets and original snapshot hash checks. Full pytest awaits the documented compute-node environment; pytest is absent locally.
- Added a tested OpenSSH control-socket client for the agent runtime's UID-lookup failure, and a batch environment installer. After owner authentication and mini-project allocation approval, verified remote access, transferred an isolated checkout and started compute-node setup; no credentials are handled by the helper.
- Repaired CARC module-Python shadowing by using the environment's absolute interpreter, isolated pip and disabled user-site imports; isolated the batch-script test from exported shell functions. All 93 remote tests and 10 subtests passed. All four remote reproduction jobs completed; 656 CSV rows and the E2 summary match the archives. Compact provenance is in `outputs/investigation/carc_reproduction/`.
- Backed up and removed the 37 new Python 3.12 user-site additions from the first misdirected installer. Downloaded the rollback verification, raw runs and Slurm accounting. All original snapshot hashes remain unchanged; no jobs remain active.

## 2026-12-07 — Street–freeway coupling on branch `freeway-ramp-metering` (not merged)

- Rebased the Savla follow-ups onto ec0d0a3. Added `traffic_cps/ramp_corridor.py`, in which the corridor's J2 mainline exit feeds a finite-storage metered on-ramp with optional queue override, and `certify_fixed_time` for order-preserving bounds under fixed plans. Added `scripts/ramp_corridor_study.py` and its outputs in `outputs/investigation/ramp_corridor/`: a deterministic spillback benchmark, a paired meter sweep on the §12 test streams, and a certified demand per meter rate.
- 6 new tests in `tests/test_ramp_corridor.py`; 77 pass locally. No existing module, checkpoint or archived output changed. Results and a bounded proposal are in RESEARCH_DIRECTIONS.md.

## 2026-12-06 — Verify the physics-guided learning factorial

- Verified frozen checkpoint provenance and repaired the original rate-aware checkpoint adapter for historical metadata. Added phase-encoding, internal-transfer cost, optimizer-update and paired-stream checks.
- Ran twelve remote fits and 648 paired evaluation rows, compared timing and receiving responses with conditional CTM and independent arrival-queue theory, and audited partial service from actual departure traces. Published the checkpoints and compact results in outputs/investigation/network_learning/.
- Passed both smoke tests, all 53 tests and all 14 historical snapshot checksum checks. Kept the two-intersection, single-learner scope and archived class report.

## 2026-12-06: Verify downstream service-window theory

- Reproduced the 69 pilot cases in the full remote checkout and verified three additional fixed-cycle phase offsets in unit tests. Published the closing/reopening panel and vector switching landscapes.
- Independently advanced both real signal automata and audited cumulative exits on seven representative states. Identified three closing-window reversals caused by the complete-service restriction in the two-plan rule.
- Verified phase-only invariance of the original and three rate-free frozen policies. All 48 remote tests passed and the historical snapshot checksums matched.

## 2026-12-06: Two-intersection zero-shot transfer

- Added a conservative two-junction corridor, shared Godunov sending and receiving functions, and original-network observation adapters. Verified isolated parity, simultaneous transfer, blockage and release, action legality, and network mass balance on the remote machine.
- Evaluated frozen DQN and imitation checkpoints against five paced or local baselines on paired external arrival streams. Ran conditional coupled-CTM counterfactuals and audited both branches through cumulative network departures.
- Published the two-junction evidence and figures under outputs/investigation/network_transfer/. All 41 tests passed. No checkpoint was retrained and the class manuscript was preserved.

`outputs/final/` (the report's snapshot) is unchanged throughout. `SHA256SUMS.txt` records the
package as first committed (1b56bff): every file under `outputs/final/` still matches it, and
the source and documentation files changed in the entries below differ from it on purpose.

## 2026-12-04: Final theory, CTM and DQN comparison

- Added matched-state switching landscapes, independently evaluated the frozen DQN with paired forced-action returns, and compared its deterministic continuation with optimized CTM. Reused the committed, rate-free and imitation checkpoints.
- Archived the compact Section 9 evidence and audited optimal inlet trajectories using the discrete cumulative-discharge identity. A known-cap correction to the arrival curves missed the robust congested reversal.
- Incorporated the final diagnostics and figures into the editable class manuscript. All 36 tests passed on the remote Linux machine. The original snapshot is unchanged.

## 2026-12-04: Matched inlet and admission intervention

- Added a matched-placement panel and a fixed-density inlet cap to distinguish relocated traffic from delayed admission. Preserved the control clock during mesh and horizon refinement.
- Ran the experiment and all 36 tests on the remote Linux machine. Four placement reversals and one same-density cap reversal survived refinement. Published the raw costs and gated DQN probes under outputs/investigation/inlet_counterfactual/.

## 2026-12-04: Physical boundary and Bellman-to-DQN study

- Added analytical red-shock, green-release, and blocked-inlet checks, and a matched-state study that holds the control clock fixed under PDE mesh refinement. The study compares CTM, count-only Bellman, arrival-curve Bellman, ADB and the trained DQN.
- Added optional physical-time discounting to CTM schedule costs and optional multi-step targets to DQN. The one-step setting remains the default and reproduced the prior weights and logs in a same-environment comparison.
- Ran the paired one-step/eight-step screen and documented its negative result and the arrival-curve limitation in INVESTIGATION.md, section 9, and the report appendix. All 35 tests pass. All 14 reference files match their original checksums.

## 2026-12-04: CSCI 513 final report

- Continued the recovered `report/final_report.tex` and aligned the manuscript with the local course template and rubric. The final PDF uses six new vector figures built from the existing records by `report/make_figures.py`.
- Checked the deterministic planner's schedule grids, the assumptions behind the platoon threshold, and the difference between indication timing and queue guarantees. Corrected the strict integer threshold comparison, the pressure validation endpoints, and the DAgger timing of agreement measurements.
- Reaggregated the stored results and documented their sources and build commands in `report/RESULTS.md`. Ran the 32 repository tests and verified all 14 original snapshot checksums. Simulation and training code are at the existing `78ee170` revision.
- Updated `HANDOFF.md` with the recovered files, verification, and open research questions.

## 2026-12-02 (second round): arrival-curve rule, regime map, planner imitation

`outputs/final/` is unchanged. Re-evaluating `outputs/final/dqn.pt` after these changes still
reproduces `episode_metrics.csv` and `baseline_validation.csv` exactly (72 of 72 rows).
Physics, the report's scenario seeds, training budget and metrics are unchanged.

New options. Their defaults reproduce the original behaviour.

* `CTMIntersection.reset(..., profile="platoon", platoon=dict(burst, cycle, mu_up))`: arrivals from
  an upstream fixed-time signal (60 s cycle, discharge 0.5 veh/s by default) with the same mean
  rate. Controllers see only the mean rate.
  * `arrival_intensity(t)` is the Poisson intensity that `step` now draws from. It equals
    `demand_rate(t)` for every other profile, so their random streams are unchanged; a test
    checks this against the stored metrics.
* `rollout(..., **reset_kw)` passes reset options through.
* `evaluation.unsignalized_reference(cfg, seed, ...)`: vehicle-seconds of the same arrival stream
  with no signal conflict, each approach permanently green. A policy's cost minus this is its
  signal delay. Total vehicle-seconds include free-flow travel time, so only delay compares
  across road lengths. This qualifies INVESTIGATION.md §4's "steady 5%" (see §6).

New code:

* `traffic_cps/arrival_rule.py`: the arrival-curve delay balance (ADB). It is a switching rule
  that sees the road only as per-second stop-line arrival curves. It compares "switch now" with
  "keep c more seconds", with exhaustive service afterwards, using point queues. Views: full,
  stopped, stop-line, or a different view per approach.
* Scripts:
  * `scripts/arrival_rule_eval.py`: the rule against the stored exact-planner results;
  * `scripts/regime_sweep.py`: value of positions across burstiness × demand × road length ×
    lost time, with new test seeds 3101–3112 and validation seeds 1201–1206. It is resumable;
  * `scripts/distill_planner.py`: DAgger imitation of the exact planner by the DQN's network.
* `scripts/investigation_figures.py`: Figs. 5–7.
* `tests/test_arrival_rule.py`: 15 tests.
* Results: `INVESTIGATION.md` §6–8, `outputs/investigation/{arrival_rule,regime,distill}/`.

## 2026-12-02: follow-ups to Prof. Savla's work (branch `freeway-ramp-metering`)

`outputs/final/` and `outputs/investigation/` are unchanged. No existing module changes; default
behaviour is unchanged.

* **New** `traffic_cps/certify.py`: interval bounds for a *fixed* signal schedule under per-step
  arrival-rate and saturation-rate uncertainty. It uses the same flux rules as
  `planner.simulate`, plus the fixed-time served sequence.
* **New** `tests/test_certify.py`: 4 tests. They check agreement with `env.step` and
  `planner.simulate`, soundness over 200 random input sequences, monotonicity, and the sign of the
  spillback margin.
* **New** `scripts/certify_fixed_time.py` writes `outputs/certification/`: certified no-spillback
  demand for fixed-time g = 24 s at 5 min and 30 min horizons. `.gitignore` keeps that folder.
* **New** `ramp_metering/`: self-contained freeway subproject (src layout, 14 tests, experiments
  E1–E2, report templates). Root `pytest` collects its tests; they need `pyyaml`, now in
  `requirements.txt`. `cvxpy` is needed only for its MPC.
* **New** `.github/workflows/ramp_metering.yml`: CI for `ramp_metering/` only.
* **New** `RESEARCH_DIRECTIONS.md`; README and AGENTS.md point to it.
* Verification: 35 tests pass from the repo root (17 existing + 4 + 14).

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
* `tests/test_extensions.py`: 9 tests.
* Results: `INVESTIGATION.md`, `outputs/investigation/`.

Documentation:

* REPORT.md has a follow-up note under its status line; its body is unchanged.
* REPORT.pdf has not been regenerated and still matches the original report text.
* README.md and AGENTS.md point to the follow-up.

- Implemented free-flow two-junction service-window theory, clock-aligned delay model and 69-case stand-alone pilot; four new local unit tests pass. Full checkout/remote verification remains pending. See INVESTIGATION.md §13.

- Added physics-guided observation/reward factorial harness and archived-state aliasing lower bounds (§14); remote tests and training pending.
