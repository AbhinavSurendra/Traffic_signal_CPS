# Traffic Signal CPS handoff

## Physics-guided learning follow-up

- Independently reaggregated archived phase/supply counterfactuals: original local observations impose minimum 20/126 and 4/12 strict errors respectively, uniformly weighted mean first-action regret lower bounds 0.6921 and 2.0 veh-s. See §14 and scripts/network_aliasing_audit.py.
- Added traffic_cps/network_learning.py, tests/test_network_learning.py and scripts/network_learning_study.py for causal features and 2x2 reward/observation experiment. No new training, smoke run or remote tests have been performed by this commit.
- Exact next step: pull, run full tests and aliasing audit, smoke test, then train four variants on three prespecified seeds as described in ROADMAP.md. Verify checkpoint provenance for frozen baselines, evaluate paired scenarios and physical switching/partial-service diagnostics. Stop for review before simultaneous learning or further topology. Preserve all archived results and report.

## Network service-window theory verification

- Follow-up on main, based on 93e1d3d. Reproduced all 69 pilot cases on the designated Linux machine. The final 48-test suite and all isolated snapshot checksum checks passed. The audit compares the shared fields of the compact pilot export to the complete remote output.
- The 126-state panel adds 120 states and six anchors. Discrete optimal gaps match CTM to floating-point precision. Three closing cases expose a limitation of two complete-service plans; actual-automaton enumeration and cumulative exits establish the mechanism. Frozen outputs remain identical when only J2 phase changes.
- See INVESTIGATION.md §13 and outputs/investigation/network_theory/remote_verification/ for the exact commands, archived schedules, checkpoint hashes and common-axis figures. No runs remain active. The next action is owner review of the bounded two-junction extension. No retraining or topology expansion occurred.

## Two-intersection zero-shot extension — 2026-12-06

- Owner approved a zero-shot network-transfer extension after the completed class-project study at 14373cb. See [ROADMAP.md](ROADMAP.md) and the new leading section of AGENTS.md.
- Implemented and verified the corridor on main, based on 1920605. All 41 remote tests passed. The deterministic pulse propagated across A2 in 10 s in open flow, and jammed A2 initially blocked its transfer.
- Completed the paired 468-episode panel. The original DQN lost to coordinated fixed time, rate-free transfer varied across seeds, and ADB and full-input imitation transferred well. Under identical J1 observations, downstream supply reversed the coupled CTM action in four matched examples. The highlighted reversal survived mesh, horizon and restricted joint-search checks.
- Reproduction, caveats and the exact reported numbers are in INVESTIGATION.md §12. Tables, logs and figures are under outputs/investigation/network_transfer/. The class manuscript and original isolated snapshot remain intact.
- No network computations are running. The next action is owner review of the two-intersection results. Larger networks, new training and broader congestion reductions remain paused.

## Final class-project pass

- Fast-forwarded to 6ace5ee and completed the final roadmap: 42 archived, 6 earlier and 49 independent platoon states, 9 stratified DQN-visited states, and 12 independent frozen-policy gap checks. The theory matched 47/49 independent actions and the committed DQN 25/49. Six dry states and one visited state showed opposite network versus return preferences at both horizons.
- Completed the inlet discharge replay, one known-cap reduction check, and the Section 9 evidence archive. No retraining was required. The 36 tests passed on the designated remote resource. The manuscript was compiled remotely and includes the central comparison.
- Results and exact commands are in INVESTIGATION.md section 11 and outputs/investigation/final_diagnostics/. The class-project work stops here. The next administrative step is owner review for submission. A congestion-aware reduction or a new training intervention belongs to a later research study.

## Matched inlet experiment

- Followed the matched-state roadmap in AGENTS.md. All tests and numerical runs for this extension ran on the designated remote machine.
- From 60 cases, four placement reversals and one same-density inlet-cap reversal survived mesh and horizon refinement. The committed DQN missed the switch member of each placement pair. The tested fixed-duration inlet cap isolates admission from density relocation.
- See INVESTIGATION.md section 10 and outputs/investigation/inlet_counterfactual/ for reproduction and results. Next, compare a receiving-constrained arrival estimate against the CTM gaps on the verified reversals, with the moderate horizon-sensitive case as a control.

## Physical boundary and Bellman-to-DQN extension

- **Current branch and base.** Local `main` at `78ee170`, with the report and these changes in the working tree. All extension runs used the local CPU.
- **Completed.** `scripts/physical_chain.py` runs red-shock, green-release and blocked-inlet checks, computes CTM and reduced first-action values on matched states, and compares those actions with trained DQN checkpoints. The 35 tests pass. A one-step DQN parity run reproduced every weight and training log from the prior implementation.
- **Latest results.** All 58 matched actions agree across the three control meshes. A matched jam relocation changes the CTM gap by 84 vehicle-s while preserving the approximate arrival curves. Both placements still favor keep. The committed DQN agrees with CTM on 27 of 42 platoon states. Eight-step targets worsen held-out cost on all three paired seeds.
- **Outputs and reproduction.** [INVESTIGATION.md section 9](INVESTIGATION.md#9-connecting-the-pde-boundary-fluxes-optimal-switching-and-learned-values) gives the equations, results and commands. Results are under `outputs/physical_chain/{matched,learning}/`. Appendix D of the LaTeX report summarizes the study.
- **Next research task.** Build matched states with equal counts, source queues and stop-line demand, varying entrance supply independently. Evaluate whether a revised arrival-curve representation recovers both CTM action values and preferences before another RL training sweep.

## Recovery on 4 December 2026

- **Objective.** Explain when a signal should switch in the modeled intersection, how stop-line arrival timing changes the decision, and what the learned policy does with that information. Finish the CSCI 513 manuscript using existing results.
- **Git.** `main` at `78ee1709e9a7e4d69edd864011cf8166fe568aa1`, matching the local `origin/main` reference. The index and tracked working tree were clean at recovery. The untracked `report/` directory contained a 651-line manuscript, bibliography, 22-page PDF and TeX build files. No project experiment or TeX build was running.
- **Completed before recovery.** `REPORT.md` describes the original snapshot and `INVESTIGATION.md` documents the completed Bellman correction, CTM planner, matched-state and closed-loop tests, multiple DQN seeds, arrival-curve rule, regime sweep, and DAgger imitation. The CSVs, JSONs, checkpoints and plots are present under `outputs/final/` and `outputs/investigation/`. The prior checkpoint verification reproduced all 72 reference rows. Regime and imitation logs show completed runs.
- **Interrupted work.** The latest local work was preparing and compiling `report/final_report.tex` at about 13:00 Pacific. The resulting PDF carries a draft label. The source and bibliography are substantial, but the draft still has overbroad interpretation, two administrative placeholders, and build warnings. The pre-resume `report/` is backed up in ignored `outputs/report-recovery.hjMHdL/report/`.
- **Work completed on resumption.** The existing LaTeX manuscript has been audited and compiled as [report/final_report.pdf](report/final_report.pdf). The editable files are [final_report.tex](report/final_report.tex) and [references.bib](report/references.bib). Six figures in `report/figures/` are regenerated by [make_figures.py](report/make_figures.py). [RESULTS.md](report/RESULTS.md) maps the figures, tables and numerical claims to their source rows and records their denominators and bootstrap units. Historical report artifacts and all simulation results are intact.
- **Course materials.** Found `CSCI_513_Final_Report_Template.pdf` and `CSCI_513_Final_Report_Rubric.pdf` in `~/Downloads`. The draft follows their section order. Neither specifies a page limit or a disclosure format. The rubric assigns 35 points each to rigor and results, 20 to context and novelty, and 10 to writing.
- **Latest verified results.** All 32 tests pass and all 14 reference files match their original SHA-256 checksums. The paired snapshot DQN advantage over pressure remains 3.1%, with an interval crossing zero. The reduced Bellman correction changes values by up to 33.52 vehicle-s with no coarse-grid action flips. The strict integer platoon prediction matches 21/24 long-road no-background boundaries, and 78/80 observed boundaries are within one second. ADB and the CTM planner agree in 2,382/2,400 matched-count states. Across the 42 regimes, the 5 s clearance slice saves 2.26–4.59 s per arrival with full state, relative to the stopped view. Four regimes select a pressure margin of zero. The full-input student costs 221.46 fewer vehicle-s per case than the stopped-input student. The 98.5% agreement measures training rollouts before the fifth refit, and the reported held-out costs use the final refit.
- **Current work and next task.** The manuscript deliverables are complete locally. The next task is the owner’s course-submission review, including confirming the author line inherited from the draft. A next research experiment, if the project continues, is to vary upstream blockage at matched counts and forecast, then compare ADB and deterministic CTM first-action values on the same states and schedule grid.
- **Open scientific questions.** Whether the position benefit persists under strong spillback and imperfect sensing, whether alternative RL recipes find the mechanism, and how well deterministic planning transfers to stochastic optimal control.
- **Local commands.** From the root, `.venv/bin/python -m pytest -q` checks the implementation and `.venv/bin/python report/make_figures.py` regenerates the figures. Then `cd report && latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build final_report.tex` rebuilds the PDF. [RESULTS.md](report/RESULTS.md) gives the preserved checkpoint re-evaluation commands. [CHANGELOG.md](CHANGELOG.md) records the local completion.
