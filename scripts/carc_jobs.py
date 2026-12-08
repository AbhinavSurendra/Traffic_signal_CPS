"""Submit and record the existing CPU experiments on USC CARC Discovery."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
JOBS = ("tests", "e1", "e2", "corridor", "certify")


def output_root(value):
    path = Path(value).expanduser().resolve()
    protected = ("outputs/final", "outputs/investigation", "outputs/certification",
                 "ramp_metering/results", "report")
    if any(path.is_relative_to((ROOT / name).resolve()) for name in protected):
        raise ValueError("Choose an output root outside the archived results and manuscript")
    return path


def job_command(kind, results):
    commands = {
        "tests": ["-m", "pytest", "-q", f"--junitxml={results / 'junit.xml'}"],
        "e1": ["ramp_metering/experiments/e1_baselines.py", "--out", str(results)],
        "e2": ["ramp_metering/experiments/e2_embedding.py", "--out", str(results)],
        "corridor": ["scripts/ramp_corridor_study.py", "--output", str(results)],
        "certify": ["scripts/certify_fixed_time.py", "--output", str(results)],
    }
    return [sys.executable, *commands[kind]]


def positive_job_id(value):
    if not value.isascii() or not value.isdigit() or int(value) < 1:
        raise argparse.ArgumentTypeError("Expected a positive numeric Slurm job ID")
    return value


def submit(args):
    if not args.account:
        raise ValueError("Set CARC_ACCOUNT or pass --account (see myaccount on Discovery)")
    prefix = Path(args.env_prefix).expanduser().resolve()
    destination = output_root(args.output_root)
    logs = destination / "logs"
    command = [
        "sbatch", "--parsable", f"--account={args.account}",
        f"--partition={args.partition}", "--nodes=1", "--ntasks=1", "--cpus-per-task=1",
        f"--mem={args.mem}", f"--time={args.time}", f"--job-name=ramp-{args.job}",
        f"--chdir={ROOT}", f"--output={logs}/%x-%j.log", "--export=ALL",
    ]
    if args.afterok:
        command.append(f"--dependency=afterok:{args.afterok}")
    command.extend([str(ROOT / "cluster/carc/job.sh"), args.job])
    settings = {"CARC_ENV_PREFIX": str(prefix), "CARC_OUTPUT_ROOT": str(destination)}
    if args.dry_run:
        print(shlex.join(["env", *(f"{key}={value}" for key, value in settings.items()), *command]))
        return 0
    if shutil.which("sbatch") is None:
        raise ValueError("sbatch is unavailable; submit on Discovery or use --dry-run locally")
    if not (prefix / "bin/python").is_file():
        raise ValueError(f"Python environment is missing: {prefix}; follow cluster/carc/README.md")
    logs.mkdir(parents=True, exist_ok=True)
    submitted = subprocess.run(command, env={**os.environ, **settings}, check=True,
                               text=True, capture_output=True)
    if submitted.stderr:
        print(submitted.stderr, end="", file=sys.stderr)
    job_id = positive_job_id(submitted.stdout.strip().split(";")[0])
    print(job_id)
    print(f"Log: {logs}/ramp-{args.job}-{job_id}.log", file=sys.stderr)
    print(f"Run: {destination}/{args.job}-{job_id}", file=sys.stderr)
    return 0


def git_output(*arguments):
    return subprocess.check_output(["git", "-C", str(ROOT), *arguments], text=True).rstrip("\n")


def source_hashes():
    names = subprocess.check_output(
        ["git", "-C", str(ROOT), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        text=True,
    ).split("\0")
    hashes = {}
    for name in sorted(set(names) - {""}):
        path = ROOT / name
        if path.is_file() and (path.suffix in {".py", ".sh", ".yaml", ".yml", ".toml"}
                               or path.name in {"requirements.txt", "Makefile", "SHA256SUMS.txt"}):
            hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def verify_snapshot():
    checked = 0
    for line in (ROOT / "SHA256SUMS.txt").read_text().splitlines():
        if not line.strip():
            continue
        expected, name = line.split(maxsplit=1)
        name = name.lstrip("*")
        if name.startswith("outputs/final/"):
            if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Historical snapshot checksum mismatch: {name}")
            checked += 1
    if not checked:
        raise ValueError("No historical snapshot checksums found")
    return checked


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def run(args):
    job_id = positive_job_id(os.environ.get("SLURM_JOB_ID", ""))
    destination = output_root(args.output_root) / f"{args.job}-{job_id}"
    destination.mkdir(parents=True, exist_ok=False)
    results = destination / "results"
    results.mkdir()
    os.environ.update({name: "1" for name in (
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
    )})
    os.environ.update(MPLBACKEND="Agg", PYTHONUNBUFFERED="1",
                      MPLCONFIGDIR=str(destination / "matplotlib"),
                      PYTHONPATH=os.pathsep.join([str(ROOT), str(ROOT / "ramp_metering/src")]))
    command = job_command(args.job, results)
    record = dict(job=args.job, slurm_job_id=job_id, started_utc=utc_now(), status="running",
                  command=command, cwd=str(ROOT), python=sys.version, executable=sys.executable,
                  platform=platform.platform(), commit=git_output("rev-parse", "HEAD"),
                  branch=git_output("rev-parse", "--abbrev-ref", "HEAD"),
                  working_tree=git_output("status", "--porcelain"), source_sha256=source_hashes(),
                  slurm={key: os.environ.get(key) for key in (
                      "SLURM_JOB_NODELIST", "SLURM_CPUS_PER_TASK", "SLURM_JOB_ACCOUNT",
                      "SLURM_JOB_PARTITION", "SLURM_MEM_PER_NODE",
                  )})
    manifest = destination / "manifest.json"
    manifest.write_text(json.dumps(record, indent=2) + "\n")
    print(f"Run directory: {destination}", flush=True)
    print(shlex.join(command), flush=True)
    returncode = 1
    try:
        record["snapshot_files_before"] = verify_snapshot()
        with (destination / "packages.txt").open("w") as packages:
            subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=packages, check=True)
        returncode = subprocess.run(command, cwd=ROOT, check=False).returncode
    except Exception as error:
        record["error"] = str(error)
        print(str(error), file=sys.stderr)
    finally:
        try:
            record["snapshot_files_after"] = verify_snapshot()
        except Exception as error:
            record["snapshot_error"] = str(error)
            print(str(error), file=sys.stderr)
            returncode = 1
        record.update(finished_utc=utc_now(), returncode=returncode,
                      status="completed" if returncode == 0 else "failed")
        manifest.write_text(json.dumps(record, indent=2) + "\n")
    return returncode


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    submit_parser = actions.add_parser("submit", help="Submit a CPU job, or preview with --dry-run")
    run_parser = actions.add_parser("run", help="Compute-node entry point used by the batch script")
    for action_parser in (submit_parser, run_parser):
        action_parser.add_argument("job", choices=JOBS)
        action_parser.add_argument("--output-root", default=os.environ.get(
            "CARC_OUTPUT_ROOT", str(ROOT / "outputs/carc")))
    submit_parser.add_argument("--account", default=os.environ.get("CARC_ACCOUNT"))
    submit_parser.add_argument("--partition", default="main")
    submit_parser.add_argument("--env-prefix", default=os.environ.get(
        "CARC_ENV_PREFIX", str(Path.home() / ".conda/envs/freeway-ramp-metering")))
    submit_parser.add_argument("--time", default="02:00:00")
    submit_parser.add_argument("--mem", default="8G")
    submit_parser.add_argument("--afterok", type=positive_job_id)
    submit_parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        return submit(args) if args.action == "submit" else run(args)
    except subprocess.CalledProcessError as error:
        parser.exit(1, f"{(error.stderr or str(error)).rstrip()}\n")
    except (ValueError, argparse.ArgumentTypeError, OSError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    sys.exit(main())
