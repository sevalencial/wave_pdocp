from pathlib import Path

import numpy as np
import pytest
import yaml

from wave_pdocp.config import load_sweep_config
from wave_pdocp.dataset import read_dataset
from wave_pdocp.diagnostics import ValidationConfig, validate_fom
from wave_pdocp.experiments import ParameterSweepExperiment
from wave_pdocp.fom import FOMSolver
from wave_pdocp.gramian import GramianConfig
from wave_pdocp.quadrature_checks import compare_gramian_solutions

ROOT = Path(__file__).resolve().parents[2]


def local_config(tmp_path, gramian):
    raw = yaml.safe_load(
        (ROOT / "configs/local_control_linear_target.yaml").read_text()
    )
    raw["discretization"]["n_interior"] = 12
    raw["parameter_space"]["n_samples"] = 3
    raw["mesh_refinement"].update(enabled=False, anchor_parameters=[])
    raw["gramian"] = gramian
    raw["outputs"] = {
        key: f"simpson/{Path(value).name}" for key, value in raw["outputs"].items()
    }
    path = tmp_path / "simpson.yaml"
    path.write_text(yaml.safe_dump(raw))
    return load_sweep_config(path)


def test_old_yaml_uses_identical_van_loan_default():
    config = load_sweep_config(ROOT / "configs/local_control_linear_target.yaml")
    assert config.gramian.method == "van_loan"
    experiment = ParameterSweepExperiment(config, ROOT)
    grid = experiment.grid.__class__(1.0, 8)
    default = FOMSolver(grid, 2.0, 100.0).solve(experiment.family(0.2))
    explicit = FOMSolver(grid, 2.0, 100.0, GramianConfig()).solve(
        experiment.family(0.2)
    )
    np.testing.assert_array_equal(default.gramian, explicit.gramian)
    np.testing.assert_array_equal(default.final_adjoint, explicit.final_adjoint)


def test_real_yaml_reaches_solver_and_preserves_affine_boundary(tmp_path):
    config = local_config(
        tmp_path,
        {
            "method": "simpson",
            "simpson": {
                "n_subintervals": 320,
                "convergence_check": False,
            },
        },
    )
    experiment = ParameterSweepExperiment(config, tmp_path)
    parameter = experiment.family(0.2)
    candidate = experiment.solver.solve(parameter)
    reference = FOMSolver(experiment.grid, 2.0, 100.0).solve(parameter)
    error = compare_gramian_solutions(candidate, reference)
    assert error["gramian_relative_operator_error"] < 1e-5
    assert error["adjoint_relative_error_h"] < 1e-5
    coarse_config = config.gramian.model_copy(
        update={
            "simpson": config.gramian.simpson.model_copy(update={"n_subintervals": 80})
        }
    )
    coarse = FOMSolver(experiment.grid, 2.0, 100.0, coarse_config).solve(parameter)
    coarse_error = compare_gramian_solutions(coarse, reference)
    assert (
        error["gramian_relative_operator_error"]
        < coarse_error["gramian_relative_operator_error"] / 100
    )
    assert (
        error["adjoint_relative_error_h"]
        < coarse_error["adjoint_relative_error_h"] / 100
    )
    assert candidate.gramian_info.method == "simpson"
    assert candidate.gramian_info.effective_subintervals == 320
    np.testing.assert_array_equal(candidate.affine_response, reference.affine_response)
    np.testing.assert_array_equal(
        candidate.control_operator, reference.control_operator
    )
    assert candidate.right_boundary_final_value == 1
    assert error["algebraic_relative_residual_h"] < 1e-10
    assert (
        coarse_error["reference_relative_residual_h"]
        > coarse_error["algebraic_relative_residual_h"] * 1e4
    )


def test_simpson_campaign_persists_backend_and_protects_existing_files(tmp_path):
    config = local_config(
        tmp_path,
        {
            "method": "simpson",
            "simpson": {
                "n_subintervals": 80,
                "max_subintervals": 640,
                "convergence_rtol": 1e-5,
            },
        },
    )
    config = config.model_copy(
        update={
            "mesh_refinement": config.mesh_refinement.model_copy(
                update={
                    "enabled": True,
                    "sizes": [6, 12, 24],
                    "representative_samples": 1,
                }
            )
        }
    )
    historical = tmp_path / "outputs/local_control_linear_target/sentinel.txt"
    historical.parent.mkdir(parents=True)
    historical.write_text("preserve historical outputs")
    result = ParameterSweepExperiment(config, tmp_path).run(make_plots=False)
    samples, metadata, _ = read_dataset(result.snapshots_path)
    assert metadata["gramian"]["method"] == "simpson"
    records = metadata["gramian_diagnostics"]
    assert len(records) == 3
    assert all(row["gramian_effective_subintervals"] >= 160 for row in records)
    assert all(row["gramian_convergence_status"] == "converged" for row in records)
    assert set(result.diagnostics.gramian_method) == {"simpson"}
    assert set(result.refinement.gramian_method) == {"simpson"}
    assert all(
        row["gramian_method"] == "simpson"
        for row in metadata["gramian_mesh_diagnostics"]
    )
    assert len(samples["mu"]) == 3
    assert historical.read_text() == "preserve historical outputs"
    with pytest.raises(FileExistsError):
        ParameterSweepExperiment(config, tmp_path).run(make_plots=False)


@pytest.mark.parametrize(
    "options",
    [
        {"method": "unknown"},
        {"method": "simpson", "simpson": {"n_subintervals": 3}},
        {"simpson": {"n_subintervals": 0}},
        {"simpson": {"n_subintervals": True}},
        {"simpson": {"max_subintervals": 5}},
        {"simpson": {"n_subintervals": 80, "max_subintervals": 40}},
        {"simpson": {"convergence_rtol": float("nan")}},
        {"simpson": {"convergence_rtol": 0}},
    ],
)
def test_invalid_yaml_gramian_config_is_rejected(tmp_path, options):
    with pytest.raises(ValueError):
        local_config(tmp_path, options)


def test_exhausted_quadrature_is_a_warning(tmp_path):
    config = local_config(
        tmp_path,
        {
            "method": "simpson",
            "simpson": {
                "n_subintervals": 4,
                "max_subintervals": 4,
            },
        },
    )
    experiment = ParameterSweepExperiment(config, tmp_path)
    solution = experiment.solver.solve(experiment.family(0.2))
    result = validate_fom(solution, ValidationConfig())
    assert result.status != "PASS"
    assert "gramian_quadrature_not_converged" in result.reasons


def test_d10_yaml_reaches_state_operator_and_dataset_metadata(tmp_path):
    raw = yaml.safe_load(
        (ROOT / "configs/local_control_linear_target_simpson.yaml").read_text()
    )
    assert raw["problem_data"]["damping"] == 10.0
    raw["discretization"]["n_interior"] = 12
    raw["parameter_space"]["n_samples"] = 3
    raw["mesh_refinement"].update(enabled=False, anchor_parameters=[])
    raw["gramian"]["simpson"].update(
        n_subintervals=80, max_subintervals=1280, convergence_rtol=1e-5
    )
    path = tmp_path / "d10.yaml"
    path.write_text(yaml.safe_dump(raw))
    experiment = ParameterSweepExperiment(load_sweep_config(path), tmp_path)
    solution = experiment.solver.solve(experiment.family(0.2))
    np.testing.assert_array_equal(solution.fields.damping, 10.0)
    np.testing.assert_array_equal(solution.state_operator[12:, 12:], -10.0 * np.eye(12))
    result = experiment.run(make_plots=False)
    samples, metadata, _ = read_dataset(result.snapshots_path)
    np.testing.assert_array_equal(samples["damping"], np.full((3, 12), 10.0))
    assert metadata["parameterization_formulas"]["d"] == "10.0"
    assert (
        metadata["physical_bounds"]["d_min"]
        == metadata["physical_bounds"]["d_max"]
        == 10.0
    )
    assert metadata["problem_data"]["damping"] == 10.0


@pytest.mark.parametrize("damping", [-1.0, np.nan, np.inf])
def test_invalid_constant_damping_is_rejected(tmp_path, damping):
    config = local_config(tmp_path, {"method": "van_loan"}).model_dump()
    config["problem_data"]["damping"] = damping
    path = tmp_path / "invalid_damping.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError):
        load_sweep_config(path)
