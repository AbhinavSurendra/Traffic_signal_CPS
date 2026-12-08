# Run freeway-ramp-metering jobs on USC CARC

This workflow runs the existing Python CTM studies on **Discovery** using CPU batch jobs.
It follows the SSH/OnDemand → Conda → Slurm workflow in the course's `HPC-Instructions.md`.
The job presets use one CPU, 8 GB RAM and a two-hour limit; these are starting requests,
not measured runtime or memory requirements. Each study is serial. Independent studies
can run as separate jobs.

The launcher is `scripts/carc_jobs.py`; `cluster/carc/job.sh` activates the environment
on the compute node. There is no remote connection or submission during installation.
Your NetID, allocation and environment paths are supplied at use time.

## 1. Connect and transfer the branch

On your laptop, connect to USC's network or Research VPN, then use SSH or
[CARC OnDemand](https://ondemand.carc.usc.edu/). Discovery's access and transfer
options are documented in [Getting Started with Discovery](https://www.carc.usc.edu/user-guides/hpc-systems/discovery/getting-started-discovery).

The bundle has already been imported locally as `freeway-ramp-metering`. From that
branch's repository root on your laptop, copy the working tree, Git metadata and
archived test fixtures to a dedicated directory:

```bash
export CARC_LOGIN='YOUR_NETID@discovery.usc.edu'
ssh "$CARC_LOGIN" 'mkdir -p ~/Traffic_signal_CPS'
rsync -az --exclude='*.bundle' --exclude='.venv/' --exclude='venv/' \
  --exclude='__pycache__/' --exclude='.pytest_cache/' --exclude='.ruff_cache/' \
  --exclude='.env' --exclude='.env.*' --exclude='outputs/carc/' \
  ./ "$CARC_LOGIN:Traffic_signal_CPS/"
ssh "$CARC_LOGIN"
```

This includes uncommitted changes, so the new launcher is transferred before it is
committed or pushed. Use a dedicated ordinary checkout, not a linked Git worktree
whose `.git` points elsewhere. The transfer does not delete remote files. Do not
resync or edit the checkout while jobs are queued or running: jobs read the checkout
when they start. Use a separate checkout/destination for subsequent revisions.

## 2. Choose the allocation and directories

On Discovery, inspect the allocations available to your account:

```bash
myaccount
cd ~/Traffic_signal_CPS
git branch --show-current
git status --short
export CARC_ACCOUNT='YOUR_PROJECT_ID_FROM_MYACCOUNT'
export CARC_ENV_PREFIX="$HOME/.conda/envs/freeway-ramp-metering"
export CARC_OUTPUT_ROOT="$HOME/Traffic_signal_CPS/outputs/carc"
```

The launcher requires an explicit allocation via `CARC_ACCOUNT` or `--account`.
Choose an allocation you are authorized to charge; the course account in the old
CARLA guide is not assumed here. Do not place private code in the class's shared
project directory.

By default, outputs go to `outputs/carc/` in the checkout, which Git ignores. For
I/O-intensive runs you can instead set `CARC_OUTPUT_ROOT` to an authorized project
directory or `/scratch1/$USER/traffic-ramp-runs`. Copy scratch results back after
completion: scratch is temporary storage. See CARC's
[file-system guidance](https://www.carc.usc.edu/user-guides/hpc-systems/discovery/getting-started-discovery#file-systems).
Re-export these three variables in each new login shell; optionally keep the
settings in your own shell configuration, outside the repository.

## 3. Install a separate Python environment once

Request an interactive CPU node to install and validate the environment. These
commands follow CARC's [Conda guidance](https://www.carc.usc.edu/user-guides/hpc-systems/software/conda).
Python 3.11 supports both the root project and the freeway package (Python ≥ 3.10).

```bash
salloc --account="$CARC_ACCOUNT" --partition=main --nodes=1 --ntasks=1 \
  --cpus-per-task=1 --mem=8G --time=01:00:00
module purge
module load conda
eval "$(conda shell.bash hook)"
conda create --prefix "$CARC_ENV_PREFIX" python=3.11 pip -c conda-forge -y
conda activate "$CARC_ENV_PREFIX"
export PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME
cd ~/Traffic_signal_CPS
"$CARC_ENV_PREFIX/bin/python" -m pip --isolated install torch --index-url https://download.pytorch.org/whl/cpu
"$CARC_ENV_PREFIX/bin/python" -m pip --isolated install -r requirements.txt -e './ramp_metering[dev]'
"$CARC_ENV_PREFIX/bin/python" -m pip check
"$CARC_ENV_PREFIX/bin/python" scripts/carc_jobs.py run tests
exit
```

The CPU PyTorch wheel is sufficient for the existing frozen-policy tests; see
[PyTorch installation](https://pytorch.org/get-started/locally/). The freeway
package installation includes CVXPY and HiGHS for E1. Each batch job activates
this environment by absolute prefix without reading or modifying `.bashrc`.
Both batch scripts invoke its Python by absolute path and disable user-site
packages. On the verified CARC setup, activation set `CONDA_PREFIX` correctly
but left the module's Python ahead on `PATH`; relying on plain `python` selected
the wrong interpreter. The scripts and the installation commands above avoid
that failure. Existing coursework environments are not reused.
No CARLA server, CUDA, or container is needed by these CTM presets.

`run tests` uses the interactive allocation's Slurm job ID and the same recording
path as a batch job. Repeating the same preset inside the same allocation refuses
to overwrite that run directory; request a new allocation for another recorded run.

Alternatively, install the same environment as a batch job from the checkout:

```bash
mkdir -p "$CARC_OUTPUT_ROOT/logs"
export CARC_ENV_PREFIX
sbatch --account="$CARC_ACCOUNT" --partition=main --nodes=1 --ntasks=1 \
  --cpus-per-task=1 --mem=8G --time=01:00:00 --job-name=ramp-setup \
  --output="$CARC_OUTPUT_ROOT/logs/setup-%j.log" --export=ALL cluster/carc/setup.sh
```

Wait for setup to complete successfully before submitting the test preset. The
script reuses only the prefix you selected and installs the dependencies listed
above. Do not reinstall into an environment used by queued/running experiments.

## 4. Preview and submit batch jobs

Back on the login node, activate the environment so that the launcher uses Python 3.11:

```bash
module purge
module load conda
eval "$(conda shell.bash hook)"
conda activate "$CARC_ENV_PREFIX"
cd ~/Traffic_signal_CPS
python scripts/carc_jobs.py submit e2 --dry-run
```

`--dry-run` prints a shell-quoted submission command without calling Slurm or
creating output directories. It can also run on your laptop with Python ≥ 3.10
and `--account YOUR_PROJECT_ID`; its default environment path will then be local,
so perform the actual submission on Discovery.

Available presets reproduce existing studies with their original defaults:

| Preset | Workload | Files under the run's `results/` |
| --- | --- | --- |
| `tests` | Entire repository pytest suite, including freeway tests | `junit.xml` |
| `e1` | Five baseline controllers at demand scales 0.95, 1.00 and 1.05 | CSV/Markdown summary and queue/density figures |
| `e2` | Interval bounds and sensor-placement study | Markdown summary and three figures |
| `corridor` | Spillback benchmark, paired 12-seed meter sweep and fixed-plan certificates | CSVs, `run.json` and figures |
| `certify` | Fixed-time isolated-intersection demand-envelope sweep | Certificate CSV, Markdown summary and figure |

Submit tests first, then make the experiments depend on their success:

```bash
test_job=$(python scripts/carc_jobs.py submit tests)
python scripts/carc_jobs.py submit e1 --afterok "$test_job"
python scripts/carc_jobs.py submit e2 --afterok "$test_job"
python scripts/carc_jobs.py submit corridor --afterok "$test_job"
python scripts/carc_jobs.py submit certify --afterok "$test_job"
```

Submit only the presets you need. Each invocation returns its numeric job ID on
stdout and reports log/output paths on stderr. Logs are created under
`$CARC_OUTPUT_ROOT/logs/` before submission, so Slurm can open them immediately.
The default `main` partition can be changed with `--partition`; allocation,
environment prefix, output root, memory and time can also be overridden:

```bash
python scripts/carc_jobs.py submit corridor --time 04:00:00 --mem 4G
python scripts/carc_jobs.py submit --help
```

Resource requests and dependencies follow CARC's
[Running Jobs guide](https://www.carc.usc.edu/user-guides/hpc-systems/using-our-hpc-systems/running-jobs).
E3/E4 and the robust/adaptive MPC controllers remain development stubs and have
no job presets. These jobs perform reproduction, not additional RL training.

## 5. Monitor, inspect, and collect results

```bash
squeue --me
sacct -j JOB_ID --format=JobID,State,ExitCode,Elapsed,MaxRSS
tail -f "$CARC_OUTPUT_ROOT/logs/ramp-e1-JOB_ID.log"
scancel JOB_ID
```

Replace `JOB_ID` with the returned ID and `e1` with the submitted preset. A failed
test job leaves its `afterok` dependents waiting; cancel those dependent jobs,
fix the failure and submit a fresh test job before resubmitting experiments.

Each run has this structure:

```text
outputs/carc/
  logs/ramp-e1-JOB_ID.log
  e1-JOB_ID/
    manifest.json
    packages.txt
    results/
```

The manifest records the start/end time, command, Python version, source/config
SHA-256 hashes, Git commit and working-tree status, selected Slurm resource fields
and subprocess exit code. `packages.txt` records resolved pip package versions;
dependencies are not otherwise version-locked. Numerical-library thread counts
are limited to one and plotting uses a noninteractive backend.

The wrapper checks all original `outputs/final/` hashes before and after the
workload, refuses archived output roots and refuses to reuse a run directory.
A normal exception or nonzero workload exit produces a failed manifest and a
nonzero batch exit. Slurm cancellation, timeout or node failure can interrupt
recording; use `sacct` as the authority if the manifest still says `running`.

From your laptop, retrieve default-location results:

```bash
rsync -az "$CARC_LOGIN:Traffic_signal_CPS/outputs/carc/" outputs/carc/
```

If you changed `CARC_OUTPUT_ROOT`, use that remote path as the rsync source.
Keep the logs, manifest and package list alongside results. Confirm successful
Slurm exit and inspect the numerical outputs before adding any research claims.

## Verification status

The original 11 offline launcher tests passed during preparation, covering quoting,
dependencies, output protection, source hashes and failed-workload recording.
Shell syntax, all five dry-run presets and the 14 historical snapshot checks
also passed. The full repository suite could not run locally because pytest
and numerical dependencies are absent. Shell syntax and the launcher can
be checked without numerical dependencies:

```bash
bash -n cluster/carc/job.sh
python3 -m unittest discover -s tests -p test_carc.py -v
```

The subsequent live verification completed on Discovery: **93 tests and 10
subtests passed**, then all four reproduction presets exited successfully. Seven
CSV tables (656 rows) match the archived results to floating-point precision;
the E2 Markdown summary is byte-identical. See [Investigation §15](../../INVESTIGATION.md#15-usc-carc-reproduction-workflow-for-freeway-ramp-metering)
and the [compact verification record](../../outputs/investigation/carc_reproduction/verification.json).
Raw downloaded runs/logs are under ignored `outputs/carc/reproduced/`. The
recorded test/experiment manifests verify all 14 original snapshot hashes
before and after each workload.

Official CARC pages were consulted on 2026-12-07. Local course instructions are
reference material only and are not copied into the repository.

## Optional authenticated-session handoff

The owner can authenticate once in a local terminal and let an agent reuse the
connection. If macOS cannot resolve Discovery while the USC VPN is connected,
CARC documents a login-node IP and DNS troubleshooting in
[its macOS VPN note](https://www.carc.usc.edu/user-guides/quick-start-guides/anyconnect-vpn-setup#note-to-macos-users).
Use that same destination for all commands sharing the socket:

```bash
ssh -M -S "$HOME/.ssh/carc-control" -o ControlPersist=2h -fN YOUR_NETID@YOUR_CARC_HOST
ssh -S "$HOME/.ssh/carc-control" YOUR_NETID@YOUR_CARC_HOST 'bash -lc "hostname; myaccount"'
```

The owner enters the password/authentication in their own terminal. Keep the
VPN connected; this does not provide permanent access. Close the shared
connection when finished:

```bash
ssh -S "$HOME/.ssh/carc-control" -O exit YOUR_NETID@YOUR_CARC_HOST
```

If an agent runtime cannot start `ssh` because its local UID lookup fails,
`scripts/carc_mux.py` is a limited noninteractive client for an already-running
OpenSSH v4 master. It follows the documented
[OpenSSH control protocol](https://github.com/openssh/openssh-portable/blob/master/PROTOCOL.mux),
requires an owner-only socket belonging to the current UID, forwards command
streams, and preserves remote exit status. It cannot authenticate, read keys,
start a master, allocate a TTY, or fall back to a fresh network connection.

```bash
python3 scripts/carc_mux.py --socket "$HOME/.ssh/carc-control" \
  'bash -lc "hostname; myaccount"'
python3 -m unittest discover -s tests -p 'test_carc*.py' -v
```

Its four tests use a local fake master and Unix descriptor passing; a sandbox
may require approval for local sockets. `--input FILE` and `--output NEW_FILE`
support streamed file transfers through remote commands without overwriting an
existing local output file. Actual connection/allocation settings and job logs
belong in ignored local operational records, not committed documentation.
