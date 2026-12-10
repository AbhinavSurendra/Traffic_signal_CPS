# Slides vs report consistency check

Task-board item: **References and final editing** (check consistency). Checked by Dhruvi Jodhawat, 2026-12-11.
Sources: `Traffic Signal PPT.pptx` (16 slides) against branch `class-report/final-revision` of
`hcheng85/Traffic_signal_CPS` (commit `fff52cb`, `report/final_report_csci513.tex` and the files it inputs).
This is a list of findings only. No teammate's text was edited.

## Needs a decision by the group

| # | Where | Finding | Suggested fix |
|---|---|---|---|
| 1 | Report title block (`\ReportAuthors`, `pdfauthor`) | Lists **Hao Cheng, Saurav Sharma** only. Slide 1 lists all five members. | Use the same five names in both. |
| 2 | Slide 15 "Real demand: Zurich replay" | The 129-window Zurich result (DQN 18.1 s vs logged plan 26.7 s, 43/43 days) is **not in the report**. Neither "Zurich" nor Genser et al. (2023) appears in any section or in `references.bib`. The report's observed-demand material uses NGSIM instead. | Add a short subsection or appendix paragraph, sourced from `DASHBOARD_REPORT.md` on `interactive-dashboard`, plus the Genser et al. citation. Or label the slide as an extension that is not in the report. |
| 3 | Slide 15 caption | Credits "Abhinav's interactive-dashboard branch", but that branch is not in the report's reproducibility appendix. | Add a line to the appendix if the slide stays. |

## Checked and consistent

| Slide | Claim | Report location |
|---|---|---|
| 6 | τ* = 3.62 s for n_A = 2, n_B = 4, L = 5 s, g_min = 8 s, μ = 0.56 (recomputed: 2·(10 + 0.857)/6 = 3.619) | methods_algorithms |
| 9, 14 | Capacity limit 0.498 veh/s | methods_algorithms, formal_reasoning, appendix |
| 11 | 47/49 states; first switch within 0.5 s, mean 0.24 s; count-only model misses 23/23 | experimental_results |
| 12 | −12.9% [−1004, −428] veh·s vs fixed; −3.1% [−329, +24] vs pressure | experimental_results (table) |
| 13 | DQN agrees in 25 of 49 states | experimental_results |
| 14 | 90 automaton states; peak 45.2 in the congested corner; 9,000 sampled runs; 3 SMT boxes | experimental_results, appendix; rerun of `scripts/formal_verification.py` gives the same 90 states, 45.2 and three boxes |
| 15 | Corridor gap +21.36 → −4.00 veh·s | corridor_extension_draft |

## Changes made to the slides (a copy, the original is untouched)

`Traffic Signal PPT - with captures.pptx` replaces the four "PLACEHOLDER · SIMULATION / TEST CAPTURE" boxes:

- **Slide 3:** CTM density space-time plot, one Double DQN episode (held-out seed 2101), from `dashboard/sim_view.run_episode`.
- **Slide 12:** fixed time vs DQN on the same arrivals (seed 2101). Fixed time is 4,090 veh·s, identical to
  `outputs/final/episode_metrics.csv`; the DQN is 3,472.
- **Slide 14:** terminal output of `scripts/formal_verification.py` (formal-methods-verification branch), run locally.
- **Slide 15:** per-day Zurich replay from `outputs/real_data/benchmark.csv`.

A one-line source note was added to each of those slides' speaker notes. The slide 14 fade-in animation was kept.

## Optional: SUMO cross-check

`report/contributions/sumo_crosscheck.tex` is a ready-to-`\input` subsection for Experimental Results (see the
comment at the top of that file). It needs one figure and two BibTeX entries, both included there.
