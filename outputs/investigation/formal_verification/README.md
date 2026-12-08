# Local bounded verification — 8 December 2026

See [specifications, assumptions and proof argument](../../../docs/FORMAL_VERIFICATION.md).
This is an exact-real model study, **not** a deployed-software or arbitrary-demand
safety certificate. All work ran locally; no CARC access or training was used.

## Results

| Obligation | Result |
|---|---|
| CTM physical invariance, exact conservation, monotone state/arrival/saturation ordering | Three UNSAT counterexample queries: proved for the declared rational model. |
| Li–Savla two-cell known-parameter/zero-metering kernel: diagonal consistency, interval containment, M2, M3 | Four UNSAT queries: proved. |
| Ordinary monotonicity of that capacity-drop plant | SAT: refuted, as expected; this motivates a mixed-monotone embedding. |
| Signal automaton | Exhausted 90 states / 154 edges; maximum consecutive non-service intervals is 50 for either approach. |
| Frozen DQN first action over each entire initial box | Keep proved in all three boxes by UNSAT opposite-action queries; a midpoint witnesses that uniform switch is false. |
| Deliberately insufficient abstraction budget | Inconclusive, not a false safety certificate. |

The physical panel is specified in the linked document, not selected using
these outcomes. Every domain starts in A green, age 8, and runs for 16 steps.

| Domain | Bounded queue specification | Certified queue margin (veh) | Concrete upper-corner maximum queue (veh) |
|---|---|---:|---:|
| Light | Proved | 44 | 1 |
| Near storage | Proved | 0.5 | 44.5 |
| Congested | Refuted by exact concrete trace | approximately -0.20000000001 | 45.2 |

The congested witness starts with every road cell at jam density, both source
queues at 42 vehicles, and constant 0.2 veh/s arrivals per approach. At step 16,
the source queues are approximately 45.191666 and 45.2 vehicles. This is a
bounded-arrival, already-congested initial condition, not a Poisson-tail example
or proof that DQN training failed. The experiment does not establish whether a
different controller could avoid the violation.

Both safe domains are also certified when **all legal actions** are allowed.
The three initial neural-action proofs each remove one abstract branch; the
remaining ambiguous future states are conservatively branched. Thus the safe
queue outcomes do not establish a unique safety benefit from the learned
policy. This distinction is important: the learned action is checked, but the
safe traffic envelope here is principally a model/guard guarantee.

Exact-real corner actions agree with the original float32 PyTorch controller
throughout all 48 replay steps. The largest physical-state discrepancy is
`4.27e-14`, and the largest float conservation residual is `2.85e-14` (rounded
up). These are replay consistency results, not uniform floating-point proofs.
All fourteen historical snapshot checksums remain unchanged.

## Evidence and reproduction

- `results.json`: full configurations/domains, exact rational tubes and concrete
  traces, action-query outcomes, graph service witnesses, solver/package versions,
  checkpoint and source hashes, SMT-file hashes and snapshot checksums.
- `smt/*.smt2`: standalone negated proof obligations and neural-action queries.
  UNSAT proves only the corresponding declared mathematical property. SAT neural
  midpoint queries refute uniform switch, not traffic safety.
- `validation.json`: 103 local tests and 10 subtests passed, all fourteen
  standalone solver results reproduced, and source/query/snapshot hash checks
  passed. The raw JUnit file remains local and ignored.

```bash
python -m pip install -r requirements-formal.txt -e './ramp_metering[dev]'
python -m pytest -q tests/test_formal.py
python scripts/formal_verification.py --output outputs/formal-verification-new
python -m pytest -q
z3 outputs/formal-verification-new/smt/ctm_invariant.smt2
```

The output directory must not already exist. Exit zero means that the bounded
study completed with the expected algebraic checks; **it does not mean all
traffic domains were safe**. Read the per-case `status` and witnesses.

The local run used Python 3.13.12, NumPy 2.4.4, PyTorch 2.11.0 and Z3 4.16.0.0.
The ignored `.venv/formal` environment reuses installed local numerical packages;
missing solver/YAML wheels were downloaded from official PyPI, hash-verified and
installed only into that environment. Broken OS DNS required a per-download
TLS-preserving address override; no network settings or base environment changed.
Initial solver-adapter and coarse-bound attempts remain in ignored
`outputs/formal-verification-*` directories, not substituted for this final run.
