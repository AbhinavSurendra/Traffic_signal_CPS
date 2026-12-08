"""Exercise job submission and failure recording without a cluster or simulations."""
from contextlib import redirect_stderr, redirect_stdout
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import carc_jobs


class CarcJobsTests(unittest.TestCase):
    def test_dry_run_quotes_paths_and_does_not_submit_or_create_outputs(self):
        with TemporaryDirectory() as directory:
            destination = Path(directory).resolve() / "run outputs"
            stdout = io.StringIO()
            with patch.object(carc_jobs.subprocess, "run") as launch, redirect_stdout(stdout):
                result = carc_jobs.main([
                    "submit", "e2", "--account", "test_account", "--env-prefix", directory,
                    "--output-root", str(destination), "--afterok", "123", "--dry-run",
                ])
            self.assertEqual(result, 0)
            launch.assert_not_called()
            self.assertFalse(destination.exists())
            command = shlex.split(stdout.getvalue())
            self.assertIn(f"CARC_OUTPUT_ROOT={destination}", command)
            self.assertIn("--dependency=afterok:123", command)
            self.assertIn("--cpus-per-task=1", command)
            self.assertIn(f"--chdir={carc_jobs.ROOT}", command)
            self.assertEqual(command[-1], "e2")
            self.assertFalse(any("gpu" in argument for argument in command))

    def test_missing_account_fails_before_submission(self):
        with patch.dict(os.environ, {"CARC_ACCOUNT": ""}), redirect_stderr(io.StringIO()):
            with patch.object(carc_jobs.subprocess, "run") as launch:
                with self.assertRaises(SystemExit):
                    carc_jobs.main(["submit", "tests", "--dry-run"])
                launch.assert_not_called()

    def test_submission_exports_environment_and_returns_job_id(self):
        with TemporaryDirectory() as directory:
            prefix = Path(directory).resolve() / "env"
            (prefix / "bin").mkdir(parents=True)
            (prefix / "bin/python").touch()
            destination = Path(directory).resolve() / "runs"
            stdout = io.StringIO()
            with patch.object(carc_jobs.shutil, "which", return_value="/bin/sbatch"):
                with patch.object(carc_jobs.subprocess, "run", return_value=SimpleNamespace(
                    stdout="456;discovery\n", stderr="", returncode=0,
                )) as launch, redirect_stdout(stdout), redirect_stderr(io.StringIO()):
                    result = carc_jobs.main([
                        "submit", "tests", "--account", "test_account", "--env-prefix", str(prefix),
                        "--output-root", str(destination),
                    ])
            self.assertEqual(result, 0)
            self.assertEqual(stdout.getvalue().strip(), "456")
            self.assertTrue((destination / "logs").is_dir())
            self.assertEqual(launch.call_args.kwargs["env"]["CARC_ENV_PREFIX"], str(prefix))
            self.assertEqual(launch.call_args.kwargs["env"]["CARC_OUTPUT_ROOT"], str(destination))
            self.assertIn("--export=ALL", launch.call_args.args[0])

    def test_all_jobs_redirect_results(self):
        destination = Path("/tmp/new-results")
        for kind in carc_jobs.JOBS:
            with self.subTest(kind=kind):
                command = carc_jobs.job_command(kind, destination)
                self.assertTrue(any(str(destination) in argument for argument in command))
                self.assertFalse(any("outputs/investigation" in argument for argument in command))

    def test_batch_scripts_ignore_a_shadowing_python_on_path(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            prefix = root / "project-env"
            fake_bin = root / "module-bin"
            (prefix / "bin").mkdir(parents=True)
            fake_bin.mkdir()
            scripts = {
                fake_bin / "module": "#!/bin/bash\nexit 0\n",
                fake_bin / "conda": "#!/bin/bash\nexit 0\n",
                fake_bin / "python": "#!/bin/bash\nexit 99\n",
                prefix / "bin/python": '#!/bin/bash\nprintf "project-python %s\\n" "$*"\n',
            }
            for path, content in scripts.items():
                path.write_text(content)
                path.chmod(0o755)
            inherited = {key: value for key, value in os.environ.items() if not key.startswith("BASH_FUNC_")}
            environment = {**inherited, "PATH": f"{fake_bin}:/usr/bin:/bin", "SLURM_JOB_ID": "123",
                           "CARC_ENV_PREFIX": str(prefix), "CARC_OUTPUT_ROOT": str(root / "runs")}
            environment.pop("BASH_ENV", None)
            for name in ("job.sh", "setup.sh"):
                with self.subTest(script=name):
                    result = subprocess.run(["bash", str(carc_jobs.ROOT / "cluster/carc" / name), "tests"],
                                            env=environment, capture_output=True, text=True, check=True)
                    self.assertIn("project-python", result.stdout)

    def test_scheduler_rejection_reports_the_slurm_error(self):
        with TemporaryDirectory() as directory:
            prefix = Path(directory) / "env"
            (prefix / "bin").mkdir(parents=True)
            (prefix / "bin/python").touch()
            stderr = io.StringIO()
            failure = subprocess.CalledProcessError(
                1, ["sbatch"], stderr="sbatch: error: Invalid account or account/partition combination\n",
            )
            with patch.object(carc_jobs.shutil, "which", return_value="/bin/sbatch"):
                with patch.object(carc_jobs.subprocess, "run", side_effect=failure):
                    with redirect_stderr(stderr), self.assertRaises(SystemExit):
                        carc_jobs.main([
                            "submit", "e1", "--account", "invalid", "--env-prefix", str(prefix),
                            "--output-root", str(Path(directory) / "runs"),
                        ])
            self.assertIn("Invalid account", stderr.getvalue())

    def test_archived_output_roots_and_symlinks_are_refused(self):
        with TemporaryDirectory() as directory, patch.object(carc_jobs, "ROOT", Path(directory)):
            archive = Path(directory) / "outputs/final"
            archive.mkdir(parents=True)
            alias = Path(directory) / "alias"
            alias.symlink_to(archive, target_is_directory=True)
            for path in (archive, archive / "nested", alias):
                with self.subTest(path=path), self.assertRaises(ValueError):
                    carc_jobs.output_root(path)

    def test_runner_records_failure_and_preserves_exit_code(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            args = SimpleNamespace(job="e2", output_root=str(root / "runs"))
            with patch.object(carc_jobs, "ROOT", root), patch.dict(os.environ, {"SLURM_JOB_ID": "789"}):
                with patch.object(carc_jobs, "git_output", return_value="revision"), patch.object(
                    carc_jobs.platform, "platform", return_value="test-platform",
                ):
                    with patch.object(carc_jobs, "source_hashes", return_value={"source.py": "hash"}):
                        with patch.object(carc_jobs, "verify_snapshot", return_value=14) as verify:
                            with patch.object(carc_jobs.subprocess, "run", side_effect=[
                                SimpleNamespace(returncode=0), SimpleNamespace(returncode=7),
                            ]) as launch, redirect_stdout(io.StringIO()):
                                result = carc_jobs.run(args)
            record = json.loads((root / "runs/e2-789/manifest.json").read_text())
            self.assertEqual(result, 7)
            self.assertEqual(record["returncode"], 7)
            self.assertEqual(record["status"], "failed")
            self.assertEqual(record["source_sha256"], {"source.py": "hash"})
            self.assertEqual(record["snapshot_files_after"], 14)
            self.assertIn("finished_utc", record)
            self.assertEqual(verify.call_count, 2)
            self.assertEqual(launch.call_args.kwargs["cwd"], root)
            self.assertTrue((root / "runs/e2-789/packages.txt").exists())

    def test_runner_refuses_existing_run_and_missing_allocation(self):
        with TemporaryDirectory() as directory:
            args = SimpleNamespace(job="tests", output_root=directory)
            existing = Path(directory) / "tests-123"
            existing.mkdir()
            marker = existing / "keep.txt"
            marker.write_text("existing result")
            with patch.dict(os.environ, {"SLURM_JOB_ID": "123"}):
                with self.assertRaises(FileExistsError):
                    carc_jobs.run(args)
            self.assertEqual(marker.read_text(), "existing result")
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(argparse.ArgumentTypeError) as error:
                    carc_jobs.run(args)
                self.assertIn("Slurm job ID", str(error.exception))

    def test_source_hashes_include_new_code_and_configs(self):
        with TemporaryDirectory() as directory, patch.object(carc_jobs, "ROOT", Path(directory)):
            root = Path(directory)
            (root / "new.py").write_text("print('new source')\n")
            (root / "config.yaml").write_text("dt_s: 10\n")
            (root / "image.png").write_bytes(b"image")
            with patch.object(carc_jobs.subprocess, "check_output", return_value=(
                "new.py\0config.yaml\0image.png\0missing.py\0"
            )):
                hashes = carc_jobs.source_hashes()
            self.assertEqual(set(hashes), {"new.py", "config.yaml"})
            self.assertEqual(hashes["new.py"], hashlib.sha256((root / "new.py").read_bytes()).hexdigest())

    def test_snapshot_verification_detects_modified_archive(self):
        with TemporaryDirectory() as directory, patch.object(carc_jobs, "ROOT", Path(directory)):
            root = Path(directory)
            archive = root / "outputs/final/reference.csv"
            archive.parent.mkdir(parents=True)
            archive.write_text("original\n")
            checksum = hashlib.sha256(archive.read_bytes()).hexdigest()
            (root / "SHA256SUMS.txt").write_text(f"{checksum}  outputs/final/reference.csv\n")
            self.assertEqual(carc_jobs.verify_snapshot(), 1)
            archive.write_text("changed\n")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                carc_jobs.verify_snapshot()

    def test_snapshot_failure_prevents_workload_execution(self):
        with TemporaryDirectory() as directory:
            args = SimpleNamespace(job="e1", output_root=directory)
            with patch.dict(os.environ, {"SLURM_JOB_ID": "321"}):
                with patch.object(carc_jobs, "git_output", return_value="revision"):
                    with patch.object(carc_jobs, "source_hashes", return_value={}):
                        with patch.object(carc_jobs.platform, "platform", return_value="test-platform"):
                            with patch.object(carc_jobs, "verify_snapshot", side_effect=ValueError("changed")):
                                with patch.object(carc_jobs.subprocess, "run") as launch:
                                    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                                        result = carc_jobs.run(args)
            launch.assert_not_called()
            record = json.loads((Path(directory) / "e1-321/manifest.json").read_text())
            self.assertEqual(result, 1)
            self.assertEqual(record["status"], "failed")
            self.assertEqual(record["snapshot_error"], "changed")


if __name__ == "__main__":
    unittest.main()
