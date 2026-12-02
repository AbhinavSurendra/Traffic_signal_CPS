# Deliverables

Assumes an 8-week project and a team of two or three. **Shift the weeks to your course calendar**
(the deadline was still open when this was written). Roles:

* **FM** — formal-methods lead: specs, robust MPC, guarantees.
* **MOD** — modeling/PDE lead: CTM and embedding, PeMS calibration, continuum (LWR) stretch goal.
* **SIM** — simulation lead: baselines, experiment runs, figures, VISSIM (optional).

| ID | Deliverable | Week | Owner | Course checkpoint |
|---|---|---|---|---|
| D0 | One-page problem description sent to Prof. Savla | 1 | all | Proposal |
| D1 | Baseline testbed + Li & Savla reproduction | 3 | SIM, MOD | Midterm |
| D2 | PeMS-calibrated freeway stretch | 4 | MOD | Midterm |
| D3 | Robust spec checker (embedding + estimator + STL bound) | 5 | FM, MOD | Midterm |
| D4 | Spec-constrained adaptive MPC with its guarantee | 6 | FM | Final |
| D5 | Spec-feasible demand region | 7 | FM, MOD | Final |
| D6 | Final report, slides, tagged repo | 8 | all | Final |

## D0 — Problem description (week 1)
* **Artifact:** `reports/proposal/proposal.pdf` (build from `proposal.tex`).
* **Done when:** sent to Prof. Savla with the open questions; scope confirmed or revised in writing;
  Li & Savla code availability known.

## D1 — Baseline testbed and reproduction (week 3)
* **Artifacts:** `make e1` → `results/E1_baselines/`; `src/srm/controllers/li_savla.py` implemented.
* **Done when:**
  - [ ] all tests pass in CI;
  - [ ] E1 table regenerated on the toy line *and* on the D2 stretch;
  - [ ] Li & Savla controller reproduces their qualitative claim (stays stable with few mainline
        sensors and time-varying demand where the benchmark does not), or the difference is explained;
  - [ ] one paragraph comparing their embedding with ours (`docs/model.md`).
* **Already there:** CTM with capacity drop, ALINEA (+ queue override, + queue management),
  storage-constrained nominal LP-MPC, metrics, E1. Current result: at demand scale ≥ 1.0 no
  baseline meets both specs (see README).

## D2 — PeMS-calibrated stretch (week 4)
* **Artifacts:** `configs/pems_<route>.yaml`, `notebooks/02_calibration.ipynb`, validation figure.
* **Done when:**
  - [ ] stretch chosen: about 4–8 miles, at least two metered on-ramps, mainline detectors in at least half the cells;
  - [ ] one triangular fundamental diagram per station (`srm.pems.fit_triangular_fd`), with fit plots;
  - [ ] ramp storage estimated from ramp length and lanes (state the vehicle spacing used);
  - [ ] demand profiles for one weekday peak built from detector counts;
  - [ ] simulated vs measured speed contour side by side; flow error at detectors reported
        (target: under 15% mean absolute percentage error on 5-minute flows).

## D3 — Robust spec checker (week 5)
* **Artifacts:** `make e2` → `results/E2_embedding/`; certified robustness added to E1 table.
* **Done when:**
  - [ ] embedding soundness test also passes on the D2 stretch;
  - [ ] open item M1 (capacity drop in the embedding) resolved or bounded;
  - [ ] for each E1 controller: certified lower bound on ρ(φ) under a ±5% parameter box;
  - [ ] sensor-placement result from E2 repeated on the D2 stretch.

## D4 — Spec-constrained adaptive MPC (week 6)
* **Artifacts:** `src/srm/controllers/robust_stl_mpc.py`, `experiments/e3_robust_mpc.py`,
  a written guarantee (lemma + proof sketch) in `reports/final/`.
* **Done when:**
  - [ ] zero storage violations over 50 randomized runs (parameters drawn from a ±5% box,
        demand ±5%, sparse sensors);
  - [ ] recovery spec met wherever D5 says it is feasible;
  - [ ] total time spent within 10% of the nominal MPC with perfect knowledge (or the gap explained);
  - [ ] statement: if the optimisation is feasible at time k, the storage spec holds over the
        horizon for every parameter in the current box (plus a recursive-feasibility argument or its limits).

## D5 — Spec-feasible demand region (week 7)
* **Artifacts:** `experiments/e4_feasible_region.py`, region plot, theorem or computable test.
* **Done when:**
  - [ ] for the toy line: the set of peak ramp demands (ramp A × ramp B) for which some metering
        policy meets φ for every parameter in the box, computed on a grid;
  - [ ] compared with the bounded-queue throughput region from Li & Savla;
  - [ ] a sufficient (ideally necessary) analytical condition, checked against the grid.
* **Stretch (MOD):** the same bounds for the LWR PDE with an interval fundamental diagram.

## D6 — Final package (week 8)
* **Artifacts:** `reports/final/main.pdf` (6 pages, IEEE conference format), 10-minute slides,
  repo tag `v1.0`.
* **Done when:** `make all` on a fresh clone regenerates every figure and table in the report.

## Midterm check-in (suggested, week 4–5)
Use `reports/midterm/progress.md`: D1–D3 status, one figure each, risks, plan for D4–D5.
