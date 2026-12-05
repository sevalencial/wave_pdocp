"""Contratos nuevos de ensamblaje, auditoría y comandos consolidados."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from wave_pdocp.config import load_sweep_config
from wave_pdocp.dataset import audit_persistence, read_dataset
from wave_pdocp.experiments import ParameterSweepExperiment
from wave_pdocp.quadrature_checks import lyapunov_reference

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def config_file(tmp_path):
    raw = yaml.safe_load(
        (
            ROOT
            / "configs/local_control_linear_target_damping10_moving_smooth_sinc.yaml"
        ).read_text()
    )
    raw["discretization"]["n_interior"] = 6
    raw["domain"]["final_time"] = 0.5
    raw["gramian"]["sinc"].update(n=64, max_n=128, strip_half_width=float(np.pi / 2))
    raw["parameter_space"]["n_samples"] = 3
    path = tmp_path / "case.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def command(script, *arguments):
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / script), *map(str, arguments)],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )


def test_lyapunov_assembly_does_not_evaluate_any_gramian(config_file, monkeypatch):
    experiment = ParameterSweepExperiment(load_sweep_config(config_file), ROOT)

    def forbidden(*args, **kwargs):
        raise AssertionError("La auditoría no debe recalcular otro backend")

    monkeypatch.setattr("wave_pdocp.fom.assemble_gramian", forbidden)
    physical = experiment.solver.assemble(experiment.family(0.2))
    reference, check = lyapunov_reference(physical)
    assert check["lyapunov_relative_residual"] < 1e-10
    assert reference.final_adjoint.shape == (12,)


def test_case_command_legacy_alias_and_overwrite_guard(config_file, tmp_path):
    output = tmp_path / "case"
    args = ["--config", config_file, "--mu", 0.2, "--output-dir", output, "--no-plots"]
    result = command("run_case.py", *args)
    assert result.returncode == 0, result.stderr
    assert (output / "metrics.json").exists()
    before = (output / "metrics.json").read_bytes()
    repeated = command("run_local_control_linear_target.py", *args)
    assert repeated.returncode != 0
    assert (output / "metrics.json").read_bytes() == before


def test_sweep_without_training_and_persistence_command(config_file, tmp_path):
    output = tmp_path / "sweep"
    result = command(
        "run_parameter_sweep.py",
        "--config",
        config_file,
        "--output-dir",
        output,
        "--no-plots",
        "--no-training-dataset",
    )
    assert result.returncode == 0, result.stderr
    assert not (output / "training_dataset.h5").exists()
    samples, metadata, splits = read_dataset(output / "validated_snapshots.h5")
    assert not splits
    result = command(
        "validate_results.py", "--archive", output / "validated_snapshots.h5"
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["samples"] == 3
    table = pd.read_csv(output / "metrics.csv")
    table.loc[0, "mu"] += 0.01
    with pytest.raises(AssertionError):
        audit_persistence(samples, metadata, table)


def test_variable_example_alias_keeps_its_physics(tmp_path):
    result = command("run_single_mu.py", "--output-dir", tmp_path / "variable")
    assert result.returncode == 0, result.stderr
    data = json.loads((tmp_path / "variable/metrics.json").read_text())
    x = np.asarray(data["x"])
    np.testing.assert_allclose(
        data["fields"]["wave_speed"], 1 + 0.2 * np.sin(2 * np.pi * x)
    )
    np.testing.assert_allclose(
        data["fields"]["damping"], 0.1 + 0.05 * np.cos(2 * np.pi * x)
    )
    assert data["gramian"]["method"] == "van_loan"
