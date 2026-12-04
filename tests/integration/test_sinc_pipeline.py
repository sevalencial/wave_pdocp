from pathlib import Path

import numpy as np
import pytest
import yaml

from wave_pdocp.diagnostics.gramian import (
    compare_campaign_snapshots,
    compare_gramian_solutions,
    lyapunov_reference,
)
from wave_pdocp.domain.gramian import GramianConfig
from wave_pdocp.fom.solver import FOMSolver
from wave_pdocp.io.config import SweepConfig, load_sweep_config
from wave_pdocp.io.dataset_io import read_dataset
from wave_pdocp.orchestration.parameter_sweep import ParameterSweepExperiment
from wave_pdocp.orchestration.sinc_benchmark import SincBenchmark

ROOT = Path(__file__).resolve().parents[2]


def small_config():
    raw = yaml.safe_load(
        (ROOT / "configs/local_control_linear_target_damping10_sinc.yaml").read_text()
    )
    raw["domain"]["final_time"] = 0.5
    raw["discretization"]["n_interior"] = 6
    raw["parameter_space"]["n_samples"] = 3
    raw["mesh_refinement"].update(enabled=False, anchor_parameters=[])
    raw["gramian"]["sinc"].update(
        n=64,
        max_n=256,
        gramian_rtol=1e-7,
        adjoint_rtol=1e-7,
        strip_half_width=np.pi / 2,
        convergence_check=True,
    )
    return SweepConfig.model_validate(raw)


def test_sibling_yamls_have_identical_physics_and_preserve_old_backends():
    sinc = load_sweep_config(
        ROOT / "configs/local_control_linear_target_damping10_sinc.yaml"
    )
    van_loan = load_sweep_config(
        ROOT / "configs/local_control_linear_target_damping10_van_loan.yaml"
    )
    for name in (
        "domain",
        "discretization",
        "optimal_control",
        "parameter_space",
        "problem_data",
    ):
        assert getattr(sinc, name) == getattr(van_loan, name)
    assert sinc.problem_data.damping == 10.0
    assert sinc.gramian.method == "sinc" and van_loan.gramian.method == "van_loan"
    assert SweepConfig().gramian.method == "van_loan"
    assert (
        load_sweep_config(
            ROOT / "configs/local_control_linear_target_simpson.yaml"
        ).gramian.method
        == "simpson"
    )


def test_sinc_fixed_n_checks_adjoint_and_preserves_affine_problem(tmp_path):
    config = small_config()
    experiment = ParameterSweepExperiment(config, tmp_path)
    parameter = experiment.family(0.2)
    solution = experiment.solver.solve(parameter)
    reference = FOMSolver(experiment.grid, 0.5, 100.0).solve(parameter)
    metrics = compare_gramian_solutions(solution, reference)
    assert metrics["gramian_relative_operator_error"] < 1e-7
    assert metrics["adjoint_relative_error_h"] < 1e-7
    assert solution.gramian_info.sinc_n == 64
    assert solution.gramian_info.sinc_node_count == 130
    assert solution.gramian_info.sinc_refinement_ns == "64;128;256"
    assert solution.gramian_info.convergence_status == "converged"
    np.testing.assert_array_equal(solution.fields.damping, 10.0)
    np.testing.assert_array_equal(solution.affine_response, reference.affine_response)
    np.testing.assert_array_equal(solution.rhs, reference.rhs)
    without_check = GramianConfig.model_validate(
        {"method": "sinc", "sinc": {"n": 64, "convergence_check": False}}
    )
    fixed = FOMSolver(experiment.grid, 0.5, 100.0, without_check).solve(parameter)
    np.testing.assert_array_equal(solution.gramian, fixed.gramian)
    independent, diagnostics = lyapunov_reference(reference)
    assert diagnostics["lyapunov_relative_residual"] < 1e-10
    assert (
        compare_gramian_solutions(independent, reference)[
            "gramian_relative_operator_error"
        ]
        < 1e-9
    )


def test_sinc_yaml_roundtrip_metadata_and_no_implicit_overwrite(tmp_path):
    config = small_config()
    result = ParameterSweepExperiment(config, tmp_path).run(make_plots=False)
    samples, metadata, _ = read_dataset(result.snapshots_path)
    assert samples["final_adjoint"].shape == (3, 12)
    assert metadata["gramian"]["method"] == "sinc"
    assert metadata["problem_data"]["damping"] == 10.0
    assert all(row["gramian_sinc_n"] == 64 for row in metadata["gramian_diagnostics"])
    assert all(
        row["gramian_sinc_node_count"] == 130 for row in metadata["gramian_diagnostics"]
    )
    with pytest.raises(FileExistsError):
        ParameterSweepExperiment(config, tmp_path).run(make_plots=False)


@pytest.mark.parametrize(
    "options",
    [
        {"n": 0},
        {"n": True},
        {"n": 1.5},
        {"strip_half_width": 0},
        {"strip_half_width": np.pi},
        {"strip_half_width": np.nan},
        {"gramian_rtol": 0},
        {"adjoint_rtol": np.inf},
        {"n": 64, "max_n": 32},
        {"refinement_factors": [2, 4]},
        {"refinement_factors": [1, 4, 2]},
        {"refinement_factors": [True, 2]},
        {"exponential_action": "unknown"},
    ],
)
def test_invalid_sinc_yaml_is_rejected(options):
    with pytest.raises(ValueError):
        GramianConfig.model_validate({"method": "sinc", "sinc": options})


def test_sinc_max_n_limit_records_warning_without_changing_n(tmp_path):
    raw = small_config().model_dump()
    raw["gramian"]["sinc"].update(n=4, max_n=4)
    result = ParameterSweepExperiment(SweepConfig.model_validate(raw), tmp_path).run(
        make_plots=False
    )
    assert set(result.diagnostics.gramian_sinc_n) == {4}
    assert set(result.diagnostics.gramian_convergence_status) == {"not_converged"}
    assert result.diagnostics.reasons.str.contains(
        "gramian_quadrature_not_converged"
    ).all()


def test_small_sinc_study_qualifies_before_campaign_and_checks_physics(tmp_path):
    config = small_config()
    reference = config.model_copy(update={"gramian": GramianConfig()})
    output = tmp_path / "benchmark"
    summary = SincBenchmark(config, reference, tmp_path, output).run(make_plots=False)
    assert summary["phase_a_independent_checks_passed"]
    assert summary["phase_b_independent_checks_passed"]
    assert summary["full_campaign_permitted"]
    assert (output / "convergence_mu_0.2000.csv").exists()
    with pytest.raises(FileExistsError):
        SincBenchmark(config, reference, tmp_path, output).run(make_plots=False)
    different = reference.model_copy(
        update={
            "problem_data": reference.problem_data.model_copy(update={"damping": 1.0})
        }
    )
    with pytest.raises(ValueError, match="problem_data"):
        SincBenchmark(config, different, tmp_path, output)


def test_same_physics_campaign_comparison_supports_sinc_labels(tmp_path):
    config = small_config()
    (tmp_path / "sinc").mkdir()
    (tmp_path / "vl").mkdir()
    candidate = ParameterSweepExperiment(config, tmp_path / "sinc").run(
        make_plots=False
    )
    reference_config = config.model_copy(update={"gramian": GramianConfig()})
    reference = ParameterSweepExperiment(reference_config, tmp_path / "vl").run(
        make_plots=False
    )
    a, _, _ = read_dataset(reference.snapshots_path)
    b, _, _ = read_dataset(candidate.snapshots_path)
    table, summary = compare_campaign_snapshots(
        reference.diagnostics,
        candidate.diagnostics,
        a,
        b,
        ParameterSweepExperiment(config, tmp_path).grid,
        candidate_name="sinc",
    )
    assert "status_sinc" in table
    assert summary["max_adjoint_relative_difference_h"] < 1e-7
