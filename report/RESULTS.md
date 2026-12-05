# Numerical results and provenance

The [final manuscript](final_report.tex) uses the simulation code and stored results at commit 78ee170. Its audit recomputed results from the saved rows and generated six vector figures from the completed experiments.

## Build and verification

From the repository root, in the project Python environment:

```sh
python -m pytest -q
awk '$2 ~ /^outputs\/final\//' SHA256SUMS.txt | shasum -a 256 -c
python report/make_figures.py
cd report
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build final_report.tex
```

The generated PDF is `report/build/final_report.pdf`. [The report PDF in the source directory](final_report.pdf) is the reviewed build. The figure script reads the stored results and writes to `report/figures/`. The architecture and signal automaton are drawn in LaTeX.

To repeat the historical checkpoint evaluation, create a fresh output directory and load the committed policy:

```sh
repro_dir=$(mktemp -d outputs/reproduced.XXXXXX)
cp outputs/final/dqn.pt "$repro_dir/dqn.pt"
python run_experiments.py --no-train --eval-seeds 12 --horizon 300 --output "$repro_dir"
python scripts/paired_bootstrap.py --metrics "$repro_dir/episode_metrics.csv" \
  --output "$repro_dir/paired_bootstrap.json"
```

The follow-up scripts can write into `outputs/investigation/`. Run them in a disposable checkout of 78ee170 if new numerical results are needed. The historical command list and dependencies are in the [project README](../README.md).

## Aggregation

- The reference case key is `(profile, seed)` with two profiles per seed. Pair policies by this key before subtracting their costs. The regime case key is `(n_cells, burst, level, all_red, seed)`. Match the no-conflict reference and competing policies within each case.
- Vehicle-time is the pre-step occupancy integral over the evaluation window. Signal delay per arrival is the mean difference from the matched no-conflict vehicle-time divided by the mean number of arrivals. The stopped-to-full saving divides the mean paired cost difference by mean arrivals, and the corresponding percentage uses the stopped policy's mean signal delay as denominator.
- The snapshot interval resamples 24 individual cases. The follow-up paired intervals for variable and wave traffic resample the 12 seed blocks, preserving both profiles. The DQN recipe intervals resample training seeds and test-seed blocks to estimate recipe means. The regime intervals are pointwise across 12 seeds per regime and hold normalization denominators fixed.
- For the two imitation inputs, average across three initializations within each held-out case before forming paired differences. Agreement in `dagger.csv` is evaluated during the student-driven training rollout before refitting at that round. Held-out costs come from the checkpoint after round five.

## Figure and table sources

| Report result | Inputs and calculation |
| --- | --- |
| Table 1 and overload checks in section 6.6 | `outputs/final/episode_metrics.csv` has 72 rows and gives policy means, sample SDs, switches, monitor results and residuals. `outputs/final/paired_bootstrap.json` gives paired percentiles and wins. The selected timings and seeds are in `experiment_config.json` and `baseline_validation.csv` in the same directory. `stress_results.csv` gives the source-queue maxima and margins. |
| Fig. 3 and recipe results in section 6.2 | `outputs/investigation/seed_study/episodes.csv` and `summary.json`. Average each training seed over 24 cases after subtracting the same-case MP cost. The field `ci95_fresh_run` contains the hierarchical interval for the recipe mean. |
| Fig. 4 and reduced switch boundary in section 6.3 | `outputs/investigation/bellman/delta_original.csv`, `delta_exact.csv` and `horizon_boundary.csv`. Subtract the maps and compare strict-negative entries cell by cell. The blank 60 s / two-vehicle red entry in the boundary scan means no strictly preferred switch on that green-queue grid. |
| Table 2 and planner behavior in section 6.3 | Combine `outputs/investigation/spatial_value/episodes.csv` and `outputs/investigation/arrival_rule/episodes.csv`, then pivot by length and case. They supply reference policies, ADB and `Unsignalized` runs with arrival counts. `arrival_rule/summary.json` records the paired comparisons. `spatial_value/agreement.csv` supplies the 4,749 MP-visited states and their actions. |
| Fig. 5 and analytical threshold in section 6.4 | `outputs/investigation/platoon_rule/case_G.csv` and `case_R.csv`. Set each boundary to the minimum tested `tau` with `switch_full` true for a given length, demand pair and vehicle counts. The continuous strict inequality predicts the first integer strictly larger than the threshold. The 5 × 5 DQN diagnostic uses `upstream` and `downstream` in `outputs/final/04_rl_spatial_projection.npz`. |
| Fig. 6 and ADB agreement in section 6.4 | `outputs/investigation/arrival_rule/platoon_states.csv` provides the 2,400 pairs of first-action values and binary actions. Its `agreement.csv` gives the 4,749 MP-visited comparisons. `summary.json` supplies the delay per arrival at three lengths and the fraction recovered by each one-sided view. |
| Fig. 7 and Table 3 | `outputs/investigation/regime/{episodes,tuning,summary}.csv`. The raw table has 42 regimes × 12 seeds × eight entries including the no-conflict reference. Validation has 42 × six seeds × ten margins. The plot uses the paired 10,000-resample seed bootstrap from the raw costs for its seconds-per-arrival bars, with seed 513 as in `scripts/regime_sweep.py`. The percentage intervals are in the summary. The 94% median retention is the ratio of the two absolute savings per arrival. |
| Fig. 8 and Table 4 | `outputs/investigation/distill/{episodes.csv,dagger.csv,summary.json}` provides 144 held-out rows and 30 training agreement rows. Use the 150 m no-conflict cost and arrival counts for signal delay per arrival. Reference DQN and planner values come from the spatial and seed studies. `spatial_value/dqn_vs_planner.json` compares the seed-averaged DQN recipes with the planners. |
| Table 5 | The proofs follow the updates in `traffic_cps/core.py`, and the monitors are in `traffic_cps/evaluation.py`. The 72-case timing and arrival-stream audit is recorded in `INVESTIGATION.md` section 1. |

## Checks from 4 December 2026

- The 32 repository tests passed and all 14 snapshot checksums matched.
- Reaggregation confirmed the snapshot means (4,786.23 DQN, 4,939.37 MP, 5,496.40 fixed-time vehicle-s) and wins (16/24 against MP, 20/24 against fixed-time). The historical checkpoint replay in `CHANGELOG.md` matched all 72 rows.
- The reduced grid retains all coarse-grid action signs and changes values by up to 33.52 vehicle-s. The 600 m, no-background crossover agrees with the strict integer prediction in 21/24 cases. Across all 80 observed boundaries, 78 are within one second.
- The 42 regime summaries agree with paired raw rows. Four validation selections use margin 0. The L = 5 full-state saving is 2.26–4.59 s per arrival, and the absolute benefit persists at the highest tested demand.
- Final imitation costs favor full inputs by 221.46 vehicle-s per case. The 98.5% and 91.9% agreement rates refer to training rollouts before the fifth refit.

## Physical boundary and Bellman-to-DQN appendix

[Investigation section 9](../INVESTIGATION.md#9-connecting-the-pde-boundary-fluxes-optimal-switching-and-learned-values) describes the controlled study and its two commands. In the new matched-study directory, red_shock.csv and green_release.csv contain the boundary test results. action_values.csv supplies the first-action costs across meshes and models, and dqn_actions.csv supplies the agreement and CTM regret. The appendix embeds a copy of the study's physical_chain.pdf. The paired RL results are in outputs/physical_chain/learning/held_out.csv alongside the six checkpoints and reward logs.

## Final theory, CTM and learned-policy diagnostics

[Investigation §11](../INVESTIGATION.md#11-final-comparison-of-physical-theory-optimal-ctm-actions-and-learned-values) gives panel design, verification, findings and reproducibility commands. [Final diagnostic outputs](../outputs/investigation/final_diagnostics/) provide:

- `landscape.csv` and `policy_actions.csv` for matched states and raw action gaps, including the visited-sample selection flags.
- `boundaries.csv` and `metrics.csv` for the crossover and class-balanced comparisons.
- `paired_returns.csv` and `value_gaps.csv` for common-arrival evaluations and paired confidence intervals.
- `deterministic_continuation.csv` for frozen and optimized first-action costs under the same deterministic forecast.
- `inlet_audit.csv` and `inlet_trajectories.csv` for the independent discharge replay and the known-cap point-queue comparison.
- `run.json` for settings and checkpoint hashes.

The manuscript copies `landscape.pdf` to `figures/final_landscape.pdf` and includes `inlet_departures.pdf` in its appendix. These were generated by the remote diagnostics scripts. The [Section 9 evidence archive](../outputs/investigation/section9_evidence/) preserves the earlier compact results under version control. Neither reproduction requires training.
