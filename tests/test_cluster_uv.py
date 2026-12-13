"""Tests for pinned uv projects in cluster submissions."""

import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import yaml
from typer.testing import CliRunner

from experiment import main as cli
from experiment.cluster.slurm import submit_slurm_job
from experiment.cluster.ssh import SSHError, rsync_from_cluster


@pytest.fixture
def submission(tmp_path, monkeypatch):
    root = tmp_path / "submission"
    experiment = root / "experiments" / "bell"
    experiment.mkdir(parents=True)
    (experiment / "config.yaml").write_text("script: run task.py\nshots: [1, 2]\n")
    (experiment / "run task.py").write_text("print('entry script')\n")
    (root / "helper.py").write_text("shots = 2\n")
    project = root / "dependencies"
    project.mkdir()
    (project / "pyproject.toml").write_text("[project]\nname = 'bell'\nversion = '0.1.0'\n")
    (project / "uv.lock").write_text("version = 1\n")

    config = {
        "ssh": {"host": "cluster", "remote_base_dir": "/remote/test runs"},
        "uv": {"project": "dependencies"},
        "sync": {"project_files": ["helper.py"]},
    }

    def write_config():
        (root / "cluster.yaml").write_text(yaml.safe_dump(config))

    write_config()
    monkeypatch.chdir(root)
    return experiment, config, write_config


def test_uv_dry_run_stages_snapshot_and_never_uses_ssh(submission):
    experiment, _, _ = submission
    with patch.object(cli, "create_remote_directory") as create, patch.object(
        cli, "rsync_to_cluster"
    ) as sync, patch.object(cli, "submit_slurm_job") as submit:
        result = CliRunner().invoke(cli.app, ["cluster-submit", "bell", "--dry-run"])

    assert result.exit_code == 0, result.output
    create.assert_not_called()
    sync.assert_not_called()
    submit.assert_not_called()
    run_dir, = (path.parent for path in experiment.glob("*/cluster_job.sh"))
    files = sorted(path.relative_to(run_dir).as_posix() for path in (run_dir / "project").rglob("*") if path.is_file())
    assert files == [
        "project/dependencies/pyproject.toml",
        "project/dependencies/uv.lock",
        "project/experiments/bell/run task.py",
        "project/helper.py",
    ]
    assert "project/dependencies/uv.lock" in result.output
    assert "Would run uv sync --locked on login" in result.output
    setup = (run_dir / "cluster_uv_setup.sh").read_text()
    assert "uv sync --locked --project project/dependencies" in setup
    assert 'UV_PROJECT_ENVIRONMENT="$PWD/.venv"' in setup
    assert "mkdir -p -- exp_{1..2}" in setup
    task = (run_dir / "cluster_job.sh").read_text()
    assert "cd '/remote/test runs/bell/" in task
    assert (
        "../.venv/bin/python -u '../project/experiments/bell/run task.py' "
        '"${PARAMS[@]}"'
    ) in task
    (experiment / "run task.py").write_text("print('edited after staging')\n")
    assert (run_dir / "project/experiments/bell/run task.py").read_text() == "print('entry script')\n"


@pytest.mark.parametrize("setup", ["login", "slurm"])
def test_uv_submit_stages_once_and_orders_setup_before_array(submission, setup):
    _, config, write_config = submission
    config["uv"]["setup"] = setup
    write_config()
    with patch.object(cli, "create_remote_directory"), patch.object(
        cli, "rsync_to_cluster"
    ) as sync, patch.object(cli, "execute_remote_command", return_value=(0, "")) as ssh, patch.object(
        cli, "submit_slurm_job", side_effect=["14", "15"] if setup == "slurm" else ["15"]
    ) as submit:
        events = Mock()
        events.attach_mock(sync, "sync")
        events.attach_mock(ssh, "ssh")
        events.attach_mock(submit, "submit")
        result = CliRunner().invoke(cli.app, ["cluster-submit", "bell"])

    assert result.exit_code == 0, result.output
    sync.assert_called_once()
    assert "/project/***" in sync.call_args.kwargs["patterns"]
    assert "cluster_uv_setup.sh" in sync.call_args.kwargs["patterns"]
    task = submit.call_args_list[-1]
    assert "../.venv/bin/python" in task.args[0]
    if setup == "slurm":
        assert [event[0] for event in events.mock_calls] == ["sync", "submit", "submit"]
        assert submit.call_args_list[0].kwargs["script_name"] == "cluster_uv_setup.sh"
        assert task.kwargs["dependency_job_id"] == "14"
    else:
        assert [event[0] for event in events.mock_calls] == ["sync", "ssh", "submit"]
        assert ssh.call_args.args[2].startswith("bash ")
        assert task.kwargs["dependency_job_id"] is None

    metadata_path, = Path(".experiment_runs").glob("*.json")
    metadata = json.loads(metadata_path.read_text())["cluster"]
    assert metadata["slurm_job_id"] == "15"
    assert metadata["setup_job_id"] == ("14" if setup == "slurm" else None)


def test_failed_login_setup_prevents_array_submission(submission):
    with patch.object(cli, "create_remote_directory"), patch.object(
        cli, "rsync_to_cluster"
    ), patch.object(
        cli, "execute_remote_command", return_value=(1, "lockfile is stale")
    ), patch.object(cli, "submit_slurm_job") as submit:
        result = CliRunner().invoke(cli.app, ["cluster-submit", "bell"])

    assert result.exit_code == 1
    assert "lockfile is stale" in result.output
    submit.assert_not_called()


def test_failed_array_submission_cancels_setup_job(submission):
    _, config, write_config = submission
    config["uv"]["setup"] = "slurm"
    write_config()
    with patch.object(cli, "create_remote_directory"), patch.object(
        cli, "rsync_to_cluster"
    ), patch.object(
        cli, "submit_slurm_job", side_effect=["14", SSHError("array rejected")]
    ), patch.object(cli, "cancel_job") as cancel:
        result = CliRunner().invoke(cli.app, ["cluster-submit", "bell"])

    assert result.exit_code == 1
    assert "array rejected" in result.output
    cancel.assert_called_once_with("14", "cluster", None, verbose=False)


def test_uv_requires_lockfile_before_upload(submission):
    (Path("dependencies") / "uv.lock").unlink()
    with patch.object(cli, "create_remote_directory") as create:
        result = CliRunner().invoke(cli.app, ["cluster-submit", "bell"])

    assert result.exit_code == 1
    assert "dependencies/uv.lock" in result.output
    create.assert_not_called()


@pytest.mark.parametrize("bad_path", ["missing.py", "../outside.py"])
def test_invalid_project_files_fail_before_upload(submission, bad_path):
    _, config, write_config = submission
    config["sync"]["project_files"] = [bad_path]
    write_config()
    with patch.object(cli, "create_remote_directory") as create:
        result = CliRunner().invoke(cli.app, ["cluster-submit", "bell"])

    assert result.exit_code == 1
    assert bad_path in result.output
    create.assert_not_called()


def test_legacy_submission_keeps_shared_script_and_skips_setup(submission):
    _, config, write_config = submission
    del config["uv"]
    write_config()
    with patch.object(cli, "create_remote_directory"), patch.object(
        cli, "rsync_to_cluster"
    ) as sync, patch.object(cli, "execute_remote_command") as ssh, patch.object(
        cli, "submit_slurm_job", return_value="15"
    ) as submit:
        result = CliRunner().invoke(cli.app, ["cluster-submit", "bell"])

    assert result.exit_code == 0, result.output
    assert sync.call_count == 2
    assert sync.call_args_list[0].kwargs["patterns"] == ["run task.py"]
    assert "/project/***" not in sync.call_args_list[1].kwargs["patterns"]
    ssh.assert_not_called()
    assert "python -u '../../run task.py'" in submit.call_args.args[0]


def test_array_dependency_is_sent_to_slurm():
    with patch("experiment.cluster.slurm.execute_remote_command") as ssh:
        ssh.side_effect = [(0, ""), (0, ""), (0, "Submitted batch job 15")]
        job_id = submit_slurm_job(
            "#!/bin/bash\ntrue\n", "/remote/test runs/bell", "cluster", None,
            dependency_job_id="14",
        )

    assert job_id == "15"
    assert ssh.call_args.args[2] == (
        "sbatch --dependency=afterok:14 --kill-on-invalid-dep=yes "
        "'/remote/test runs/bell/cluster_job.sh'"
    )


def test_results_sync_includes_parent_directories(tmp_path):
    with patch("experiment.cluster.ssh.subprocess.run", return_value=Mock(returncode=0)) as run:
        rsync_from_cluster(
            "/remote/run", str(tmp_path),
            ["exp_*/results.json", "exp_*/logs/**", "slurm_*.out"], "cluster", None,
        )

    args = run.call_args.args[0]
    includes = [args[i + 1] for i, arg in enumerate(args) if arg == "--include"]
    assert set(includes) == {"exp_*/", "exp_*/results.json", "exp_*/logs/", "exp_*/logs/**", "slurm_*.out"}
