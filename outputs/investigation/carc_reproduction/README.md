# CARC reproduction record — 2026-12-07

The `freeway-ramp-metering` branch at `fdd849d` plus the execution-tooling changes
was reproduced on USC Discovery using an owner-authorized allocation. See
[Investigation §15](../../../INVESTIGATION.md#15-usc-carc-reproduction-workflow-for-freeway-ramp-metering)
and [the job guide](../../../cluster/carc/README.md).

- `verification.json`: successful run metadata, seven CSV comparisons (656 rows),
  E2 summary equality, snapshot checks and environment-repair verification.
- `source_sha256.json`: relative source/config hashes recorded at run start.
- `requirements-resolved.txt`: the successful project environment's pip freeze;
  its editable path is normalized to `./ramp_metering`. Install CPU PyTorch as
  documented before resolving these requirements.

All 93 tests and 10 subtests passed. All four reproduction jobs completed.
Largest CSV difference: 1.78e-15; E2 summary: byte-identical. Every successful
run checked all 14 original snapshot hashes before and after its workload.

Raw downloaded results and operational logs remain in ignored
`outputs/carc/reproduced/`. Account, host, environment and socket settings stay
in the ignored operational access record. The initial installer and test-gate
repairs are documented in Investigation §15; the 37 new user-site additions
were backed up and removed. No new scientific regimes or training were added.
