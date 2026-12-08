# Spillback-safe adaptive ramp metering from temporal-logic specifications

CPS course project, USC. Follow-up to Li & Savla, *Output-feedback adaptive MPC for ramp
metering: a set-membership approach* ([arXiv 2308.05265](https://arxiv.org/abs/2308.05265)).

**Question.** Can a ramp meter *guarantee* that its queue never spills onto the arterial and
that the freeway recovers within τ minutes of an incident, when the traffic parameters are
unknown and only a few mainline detectors exist?

```
φ = G( ⋀_r q_r ≤ Q̄_r )  ∧  G( clear → F_[0,τ] ⋀_i n_i ≤ n_crit,i )
```

This folder is a self-contained subproject of `Traffic_signal_CPS`. The signal-control work at
the repo root and this freeway work meet at the on-ramp: an arterial signal feeds the ramp
this controller meters. See `../RESEARCH_DIRECTIONS.md` for how the two lines connect.

## Quickstart

```bash
cd ramp_metering
python -m venv .venv && source .venv/bin/activate
make setup          # pip install -e ".[dev]"
make test           # 14 tests, incl. soundness of the interval bounds
make results        # E1 baselines + E2 embedding -> results/
```

Python ≥ 3.10. The LP-MPC uses cvxpy with the HiGHS solver (installed as a dependency).

For USC Discovery CPU jobs, follow [the CARC guide](../cluster/carc/README.md).
The `e1` and `e2` job presets write into new per-job directories rather than the
archived `results/` folders. Both experiments accept `--out` for manual reruns.

## Where things stand

| Piece | File | Status |
|---|---|---|
| CTM with metered ramps, finite storage, off-ramps, capacity drop | `src/srm/ctm.py` | working, tested |
| Four-corner mixed-monotone embedding (interval bounds) | `src/srm/embedding.py` | working, soundness tested |
| Set-membership state estimator, parameter falsification | `src/srm/estimation.py` | working, tested |
| STL with robustness + certified lower bound on a tube | `src/srm/stl.py`, `specs.py` | working, tested |
| ALINEA, + queue override, + queue management | `controllers/alinea.py` | working |
| Storage-constrained nominal LP-MPC | `controllers/mpc_lp.py` | working |
| PeMS 5-minute reader, triangular FD fit | `src/srm/pems/` | working, tested on synthetic data |
| Li & Savla adaptive MPC (reproduction) | `controllers/li_savla.py` | **stub: D1** |
| Robust spec-constrained MPC (our contribution) | `controllers/robust_stl_mpc.py` | **stub with plan: D4** |
| Spec-feasible demand region | `experiments/e4_feasible_region.py` | **stub: D5** |

## First results (toy line, `configs/toy_line.yaml`)

**E1 — no baseline meets both specs at full demand.** At 95% of peak demand every controller
passes. At 100%: ALINEA without storage handling keeps the bottleneck almost healthy but its
ramp queue reaches 6× storage (≈250 veh·h on the arterial); the controllers that respect storage
(queue override, queue management, storage-constrained MPC) let the bottleneck break down and
miss the 15-minute recovery spec by about 80 vehicles. Table: `results/E1_baselines/summary.md`.

**E2 — the interval bounds are sound but widen fast, and sensor placement matters.** All 100
sampled trajectories stay inside the bounds. Open-loop width at a 5-minute horizon grows from 10
vehicles (demand uncertainty only) to 120 vehicles (±5% parameters); critical is 46. With
measurement updates, four sensors that include the merge cell keep every interval under 19
vehicles, while five sensors that skip it reach 94. Details: `results/E2_embedding/summary.md`.

Both point at the project's two questions: is φ even feasible at this demand (D5), and can a
controller certify it with sparse sensors (D4)?

## Layout

```
configs/        network + scenario YAML (toy_line.yaml; pems_template.yaml for D2)
src/srm/        package: network, ctm, embedding, estimation, stl, specs, scenario, sim, metrics
  controllers/  ALINEA variants, nominal LP-MPC, stubs for Li & Savla and robust STL-MPC
  pems/         PeMS readers and fundamental-diagram calibration
experiments/    e1_baselines, e2_embedding (working); e3_robust_mpc, e4_feasible_region (stubs)
tests/          pytest suite (CI runs it when ramp_metering/ changes)
docs/           model.md (math, soundness sketch, open items M1–M5), specs.md
reports/        proposal (D0), midterm template, final IEEE skeleton (D6), refs.bib
results/        experiment outputs (committed: small CSV/PNG used in reports)
data/           PeMS downloads (git-ignored; see data/README.md)
```

## Working agreements

* `main` stays green: open a pull request, CI runs the tests, one teammate reviews.
* Branches: `d1-li-savla`, `d2-pems-i210`, `d4-robust-mpc`, ... (deliverable first).
* Every figure in a report comes from a script in `experiments/` writing to `results/`; no
  hand-made numbers.
* Units inside the package are vehicles and time steps; physical units only in configs.
* If you change `ctm.py`, update `embedding.py`, `docs/model.md` and the soundness test together.

## Roles and deliverables

See [DELIVERABLES.md](DELIVERABLES.md): D0–D6 with owners, weeks and acceptance criteria.

## Optional tools

* [immrax](https://github.com/gtfactslab/immrax): JAX interval and mixed-monotone reachability
  (useful for M2, tighter bounds).
* [stlpy](https://github.com/vincekurtz/stlpy): STL to mixed-integer constraints (D4 recovery spec).
* PTV VISSIM: final validation only, if a license is available.
