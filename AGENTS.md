# Instructions for the local coding/research agent

## Active scientific roadmap — 2026-12-04 (after 849e864)

This section supersedes older "next task" statements below; retain the earlier instructions for reproducibility and scientific safeguards. Read README.md, REPORT.md, INVESTIGATION.md §§1–10, CHANGELOG.md and the current working tree before starting. This is a CSCI 513 class project first, with a possible longer-term research direction. Do not turn a limited final-report project into an open-ended simulation campaign. Preserve the original outputs/final/ snapshot. Use the designated remote compute resource for numerical experiments; never commit access details.

### Scientific questions and established evidence

**Q1 — Can learning improve signal control while respecting the physical and formal constraints?** Established for the tested intersection: LWR/Godunov CTM, virtual source queues, timed automaton, legal-action-masked Double DQN, tuned fixed-time and queue-pressure-inspired baselines, independent finite-trace monitors. The rate-free DQN reduces mean total vehicle-time by 9.7% versus the pressure baseline over ten training seeds. The original checkpoint's 3.1% advantage is uncertain. Do not claim universal safety or superiority.

**Q2 — What information is necessary to decide when to switch?** Aggregate queues are insufficient in general. Reduced Bellman gives an exhaustive-service rule in the corrected tested parameter range, while matched-count full-CTM counterfactuals show that locations and transport times can change the preferred action. Full vs stopped-view comparisons remove both moving-vehicle counts and their locations, so do not interpret the entire closed-loop benefit as pure positional information.

**Q3 — Why do spatial dynamics and boundary conditions affect switching?** Free-flow travel time competes with service and clearance: the two-plan threshold tau* = n_A[2L + max(g_min - n_B/mu, 0)]/(n_A+n_B) matches 78/80 observable boundaries within one second (96 parameter combinations). Section 10 adds four robust congestion-placement reversals, including two dry cases with no inlet arrivals, and one robust same-density artificial four-second inlet-cap reversal (+37.06 to -8.04 vehicle-s at dx=15 m, H=40 s; +22.87375 to -8.6425 at dx=3.75 m, H=50 s). These are controlled deterministic examples, not a prevalence estimate or proof of endogenous spillback. A moderate-demand cap reversal disappears at H=50 s.

**Q4 — Can a first-principles reduced description recover the full PDE control decision?** ADB maps density to a stop-line arrival curve and reduces the subsequent service problem to point queues. It agrees with 99.25% of 2400 earlier controlled platoon states, and is close to full CTM MPC in the tested closed-loop regimes. Sections 9–10 establish that the current projection loses spatially separated congested traffic and inlet-admission information. Exhaustive continuation optimization on identical projected curves cannot restore discarded information. This is the main remaining theoretical question.

**Q5 — Does RL learn the physically relevant switching mechanism?** DAgger with the same architecture matches the planner in the prior test; hiding approaching traffic degrades performance. The original DQN is more count-like, not a demonstration that position is irrelevant. Eight-step exploratory-trajectory targets worsen performance in the three paired runs (new test seeds); do not claim that delayed credit assignment has been identified or ruled out. Further RL tuning is optional, not the immediate task.

### Unifying physical principle (derive before adding models)

For each approach let M = integral rho dx, q = virtual source queue, lambda = external arrival rate, f_in = admitted inlet flux, and f_out = stop-line discharge. The conservation law gives M' = f_in - f_out and q' = lambda - f_in, hence (M+q)' = lambda - f_out. Sum over both approaches. Admission is not a direct cost penalty because source-queue vehicles are already counted. Admission and congestion change cost by changing subsequent discharge opportunities.

For fixed initial total occupancy and identical external arrivals, compare the optimized switch-first and keep-first schedules. With undiscounted continuous-time J = integral_0^H N(t) dt, the first-action cost gap is Delta = J_switch - J_keep = integral_0^H (D_keep(t)-D_switch(t)) dt, where D is total cumulative departures since the decision. Equivalently Delta = integral_0^H (H-t)(f_out_keep(t)-f_out_switch(t)) dt. Negative favors switch. For the actual pre-step CTM occupancy cost with K substeps of duration dt, the exact discrete identity is Delta = dt * sum_{k=0}^{K-1}(D_keep^k-D_switch^k), or dt^2 * sum_{j=0}^{K-1}(K-1-j)(f_keep^j-f_switch^j) with fluxes in veh/s. Do not substitute the continuous quadrature for the discrete check. Discounted costs require the corresponding geometric weights. These identities compare optimized continuations; they do not by themselves predict a switching policy or constitute a new optimality theorem. Recover the earlier two-plan delay balance as a special case, with its restricted assumptions and nonnegative waiting times.

### Immediate implementation priorities (bounded class-project extension)

**P0 — Audit and preserve the evidence.** Inspect sections 9–10, scripts/physical_chain.py, scripts/inlet_counterfactual.py, traffic_cps/planner.py and traffic_cps/arrival_rule.py. Publish compact raw Section 9 results (boundary benchmarks, matched-state costs, learning seed/run summaries, held-out episode metrics, provenance and reproducibility commands), currently described in ignored outputs/physical_chain/. Avoid committing large checkpoints unnecessarily; retain hashes and accessible paths. Verify numerical values from CSVs, not prior narrative. Run existing tests after changes. The inlet study reports 36 passing tests, not independent proof. Ensure exact schedule clock, objective and demand match across comparisons.

**P1 — Explain the inlet result with actual trajectories, not just action labels.** Recover the minimizing keep-first and switch-first schedules for the open, relocated-slab and artificially metered cases. Save time series for both approaches: signal modes, density/space-time fields, f_in, f_out, source queue, on-road mass, cumulative arrivals/departures and integrated cost. Independently audit both winning first-action schedules including the capped case; existing environment replay is only for the globally winning unmetered schedule. Use a separate reference stepper or explicit cap-enabled audited environment with default behavior unchanged. Check the discrete cumulative-discharge identity above to numerical tolerance. Plot a representative dry placement pair, high-demand robust cap pair and moderate-demand horizon-sensitive pair. Show which discharge opportunities change and when. Preserve the one-second control clock under mesh refinement, and include absolute action costs and schedule timings. Distinguish relocation of the slab from artificial admission restriction and from endogenous spillback. Use shared external arrivals and initial states for paired interventions.

**P2 — Repair the physical reduction in stages, without fitted coefficients.** First isolate admission from propagation:
- Compare the original arrival-curve Bellman, a receiving/admission-constrained curve variant and full CTM schedule enumeration under identical horizons, clocks and initial conditions. For the artificial cap the forecast must explicitly know the cap, equally for every model. Do not call that a state-only prediction. Use known closure duration and source-queue mass balance to delay actual admitted traffic; test it on the same-density cap cases.
- Separately address spatially separated congested mass (including the dry reversals). A cap-only correction cannot distinguish dry pairs. Derive a physically motivated release/transport estimate from triangular LWR characteristics or cumulative-count/link-transmission dynamics, including arbitrary initial density. Compare with original curves; do not map all congested vehicles immediately to the stop line.
- For genuine endogenous blockage, inlet receiving supply can depend on the candidate signal schedule. A fixed exogenous curve may be structurally inadequate. If necessary implement a schedule-dependent cumulative-count/link-transmission representation with correct initial-condition terms and free-flow/backward-wave time scales. Do not use full-CTM predicted future arrivals as an ostensibly independent reduced predictor; if used, label it oracle diagnostic only. Do not add fitted inlet penalties.
- Keep optimization separate from representation: compare exhaustive schedule search within each reduced model before restricting its continuation to ADB. Align occupancy cost conventions when comparing magnitudes, accounting for initial mass and travel-time terms. If using point-queue post-service cost, explain which terms cancel and quantify any residual mismatch. Report action gaps, regret and ties, not just agreement. Exact deterministic finite-horizon reference is not exact stochastic Bellman control.

**P3 — Validate and decide whether the reduction is good enough.** Freeze model choices on existing examples; test on a small independent prespecified panel including slab lengths/locations, upstream source counts/rates, cap durations including zero, near-stop-line queues and signal ages not used to develop the model. Include dry, free-flow platoon and congested configurations; distinguish forced ties and strict sign reversals. Refine relevant cases in mesh and horizon, and report all cases including failures. Measure gap error (MAE, maximum), action agreement outside a predeclared near-tie tolerance, CTM first-action regret, and runtime. Report whether the improved model recovers both robust placement and cap reversals, and whether it preserves the earlier free-flow successes. A useful class-project outcome is either a validated improvement OR a clear mechanistic demonstration of why the reduction remains insufficient. Do not tune on the independent panel or claim generality from the four selected pairs. Limit the class extension to one focused pass of P1–P3; if a general congestion-aware reduction requires substantial new work, document it as future research and proceed to the report.

### Class report stopping criterion vs full research story

Class report is already scientifically sufficient with results through 849e864. P0 and P1 are the highest-value final additions; P2–P3 are a bounded extension, not a requirement to finish. Stop extending the experiments once the admission mechanism is traced to departures, the key limitations and evidence are documented, and a coherent manuscript is ready. Do not delay class submission for a general congestion-aware theory, further DQN training, a universal scaling collapse or new network geometries. Verify actual course rubric/format and AI-use requirements with the owner; no comprehensive literature review is required for the current preliminary draft. Preserve the original REPORT.md and outputs/final/ as historical records; revise the active manuscript and provenance rather than silently change the historical snapshot. Report finite-trace safety limits and service-window failures in stress regimes.

For a longer-term scientific paper, Q4 is the main unresolved task: validate a genuinely independent congestion-aware reduction on new controlled cases and representative stochastic closed-loop cases, compare with established anticipatory/link-based controls (verified literature), and establish when a simpler arrival-based model suffices. Add moving-count-only observation ablations before attributing all full-vs-stopped benefit to precise positions. Q5 may be left as a demonstrated learning gap, or investigated separately with controlled training interventions (objective/discount and information alignment, training budget and off-policy targets). A causal explanation of all RL training failures is not necessary for a physical-mechanism paper if claims are scoped. No publication-readiness or novelty claim without literature and independent validation.

### Handoff and deliverables

Record each milestone in INVESTIGATION.md (new numbered section) and CHANGELOG.md. Maintain HANDOFF.md with current branch/commit, completed/running work, exact next action, output locations, reproduction commands, failed approaches and outstanding questions; update during work, not only at session end. If absent, create it locally. Preserve uncommitted work and avoid destructive resets. Document compute/test outcomes, source hashes and independent-case design. Commit small reproducible CSV/JSON and figures for new claims. At the end summarize the answers to Q1–Q5, what changed relative to 849e864, and the remaining class-report vs future-research tasks. Keep the scientific narrative centered on future discharge opportunities under physical transport, boundary admission and signal clearance.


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
