# Instructions for the local coding/research agent

## Current active task — physics-guided learning after 5d77574

The bounded 2x2 observation/reward factorial with J1 learning and J2 fixed is complete. See ROADMAP.md and INVESTIGATION.md §14 for the remote tests, all three seeds, matched held-out evaluation, phase and supply counterfactuals, partial-service replays, and archived checkpoints. Timing score sensitivity improved under joint augmentation and network reward, but correct action reversals were rare and the local/local control had lower average network cost. The next milestone is owner review. Preserve the class manuscript, original snapshots and existing two-intersection scope.

## Current active task — free-flow network service-window theory

The bounded service-window extension and remote verification are complete. INVESTIGATION.md §13 records the 69 reproduced pilot cases, phase-edge panel, independent schedule audit, frozen-policy phase checks and figures. The discrete free-flow reduction matches conditional CTM on the tested panel; the continuous two-plan comparison misses three strict preferences near closing. Further congestion models, training and larger geometries await owner review. Preserve the class manuscript and archived snapshots.

## Active extension — frozen-policy transfer to connected intersections (2026-12-06)

The owner has authorized a bounded new study after completing the isolated-intersection class project at 14373cb. Read [ROADMAP.md](ROADMAP.md) for the active scientific questions, conservative two-intersection setup, frozen checkpoint/observation requirements, paired evaluation, matched downstream-supply counterfactuals, and stopping criteria. This section and ROADMAP.md supersede older immediate-task priorities. The earlier sections are historical scientific guidance, not a request to rerun completed work.

Start with two one-way connected intersections, identical local physical parameters and signal timing. Preserve existing policies and their exact preprocessing/action masks; prioritize rate-free frozen DQN, then original DQN and available imitation checkpoints. Verify conservative shared-link flux and global mass balance. Evaluate fair local and downstream-aware baselines under paired external arrival streams; distinguish local discharge from network exits. Compare the independent physical predictions, coupled CTM first-action values and learned responses on common states. In particular, hold the entire local observation fixed and vary downstream receiving capacity to test observation aliasing. The goal is mechanistic generalization, not a performance-only benchmark or retraining campaign.

Use the designated remote resource for simulations. Maintain HANDOFF.md, INVESTIGATION.md and CHANGELOG.md, commit reproducible compact artifacts, and leave the class submission manuscript and original numerical snapshots intact. Stop at the two-intersection milestone and seek owner review before expanding to larger networks or new training.

## Final class-project priority — close the theory–numerics–RL loop (2026-12-04)

Status: the focused class-project pass is complete. See [INVESTIGATION.md section 11](INVESTIGATION.md#11-final-comparison-of-physical-theory-optimal-ctm-actions-and-learned-values) and the [active manuscript](report/final_report.pdf) for the landscapes, frozen-policy value checks, bounded inlet audit and reproducibility commands. Further congestion-model development and additional RL training belong to a separate research extension.

The project owner's clarified primary goal is **a quantitative match between independently derived physical optimal-control theory and numerical optimal control, followed by a physical interpretation of the reward-trained RL network**. The goal is not to develop the most general traffic model or maximize RL performance. This priority supersedes the order of implementation priorities P0–P3 below, while retaining their scientific safeguards and the question-driven roadmap.

### Required final diagnostic (highest priority)

1. Use a compact, prespecified panel of physically admissible states at the 150 m reference geometry: matched-count free-flow platoons spanning arrival time tau, green platoon mass and opposing queue mass, with one or two legal green ages. Reuse the existing 42-state panel and selected earlier threshold cases; add a modest independent panel and a stratified sample of legal decision states visited by the existing DQN. Include both keep and switch regions, near-boundary states, and states where aggregate and spatial predictions differ. Avoid repeatedly expanding the grid. Use existing checkpoints (original DQN, available rate-free variants and full-input/hidden-input DAgger students); do not retrain solely to fill a plot. Record checkpoint provenance and separate training/validation from independent evaluation.
2. On identical states compare the parameter-free two-plan theory (where valid), original ADB/arrival-curve Bellman, count-only Bellman, full CTM schedule enumeration, reward-trained DQN and available imitation students. Use common physical variables and legal actions, plot actual action-gap landscapes and zero contours, and report agreement, conditional agreement where reference policies differ, class-balanced metrics, switch rates, first-action CTM regret, and errors in the theoretical boundary. For the theory compare gap magnitudes only where cost conventions and candidate continuations are comparable. Do not fit a surrogate to the network or assume its boundary shape. Treat DAgger output as classification scores/actions, not calibrated Q-values. The theory and CTM should be independently computed; systematic disagreement with RL is a valid scientific finding.
3. Use a common cost-minimization sign: Delta_CTM = Q_cost(s,switch)-Q_cost(s,keep), negative favors switch. For DQN reward values use Delta_net = -50*(Q_reward(s,switch)-Q_reward(s,keep)) (reference 1 s step and reward -N/50). This converts units and signs, not objectives. Report the undiscounted deterministic reference and a deterministic reference with gamma=0.995 over the same stated horizon. Explicitly distinguish deterministic forecast, stochastic arrivals, finite horizon, terminal cost, discount and continuation policy. Do not infer value calibration from action agreement or equate full CTM certainty-equivalent MPC with the stochastic optimal value.
4. Independently evaluate the learned policy's first-action gap on a small subset (both agreement and disagreement states, constructed and visited). Clone the exact environment state including time, demand profile parameters, queues and signal clock; force keep or switch for the first legal decision, then follow the frozen DQN policy. Pair identical exogenous arrival realizations across actions (pre-generate streams or audit RNG equivalence). Estimate discounted reward returns and paired confidence intervals; use enough samples to resolve meaningful gaps, declare unresolved near-ties. Use finite-horizon Monte Carlo with a horizon sensitivity check and explicitly report terminal/truncation mismatch with the network's continuing discounted target; no network bootstrap in the independent primary estimate. If feasible also compute deterministic same-horizon discounted DQN continuation costs for the identical forecast used by CTM: this separates continuation-policy regret from forecast/objective differences. A DQN-vs-Monte-Carlo gap diagnoses value-estimation error only within matched objectives; a Monte Carlo policy-vs-optimal-reference gap is not automatically proof of learning failure when tasks differ.
5. Deliver a central manuscript figure with actual theory, CTM and learned switching landscapes on common axes (tau versus opposing queue for fixed green mass/age), a matched-state slice demonstrating sensitivity or insensitivity to arrival time, and a compact independently evaluated value-gap comparison. Include the imitation actions where checkpoints are available, and a comparison on visited states. Explain which physical variables the reward-trained policy responds to, which dependencies it misses, and what the evidence cannot establish. Report uncertainty and negative results. The successful completion criterion is a scientifically interpretable comparison, not forcing RL to match theory.

### Supporting inlet investigation (bounded)

Complete the discharge-history audit (P1 below) and preserve compact raw Section 9 evidence (P0). Use a representative dry placement case and robust same-density cap case, with exact discrete cumulative-discharge checks and common schedules/objectives. If a simple independent receiving-constrained arrival estimate is practical, test it in one focused pass, separately from congestion propagation. The artificial cap is known exogenous information, not an input observed by the original DQN; do not probe a network's ability to distinguish identical observations under hidden interventions as evidence of failure. A general endogenous-spillback/link-transmission reduction and extensive independent regime sweeps are longer-term extensions, not blockers for the class report. Keep the free-flow theory as the primary quantitatively validated mechanism and explicitly delimit its congested-regime failures.

### Stop and write

Prioritize the common-state theory/CTM/RL landscape and independent frozen-policy value evaluation over extensive congestion-model refinement or new RL training. A rough effort allocation for remaining experiments is 50% landscape comparison, 30% value evaluation and 20% inlet audit/refinement, not a mandatory computational budget. If checkpoints or compute access are missing, document the limitation, complete the supported comparisons and proceed. Once these focused diagnostics are complete, update the manuscript, INVESTIGATION.md, CHANGELOG.md and HANDOFF.md, commit compact raw artifacts and figures, run tests, and finish the class report. Do not postpone submission to obtain a universal theory or perfect RL agreement. Keep all original snapshots intact.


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

## Follow-ups to Prof. Savla's work (Dec 2026)

[`RESEARCH_DIRECTIONS.md`](RESEARCH_DIRECTIONS.md) records the scoping. `ramp_metering/` is a
separate subproject with its own `README.md` and `DELIVERABLES.md`.

`traffic_cps/certify.py` proves no-spillback **only** for a fixed signal schedule and for arrivals
inside a per-step rate envelope (fluid model). Do not cite it as a guarantee for max-pressure, the
DQN, the closed-loop planner, or arbitrary Poisson arrival streams.
