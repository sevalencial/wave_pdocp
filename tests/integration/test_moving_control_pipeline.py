from pathlib import Path

import numpy as np
import pytest

from wave_pdocp.diagnostics.control_lipschitz import audit_adjoint_snapshot
from wave_pdocp.diagnostics.gramian import lyapunov_reference
from wave_pdocp.io.config import SweepConfig, load_sweep_config
from wave_pdocp.io.dataset_io import dataset_acceptance_decision, read_dataset
from wave_pdocp.orchestration.moving_control_benchmark import MovingControlBenchmark
from wave_pdocp.orchestration.parameter_sweep import ParameterSweepExperiment

ROOT = Path(__file__).resolve().parents[2]


def small_config():
    config = load_sweep_config(
        ROOT / "configs/local_control_linear_target_damping10_moving_smooth_sinc.yaml"
    )
    raw = config.model_dump()
    raw["domain"]["final_time"] = 0.5
    raw["discretization"]["n_interior"] = 8
    raw["parameter_space"]["n_samples"] = 3
    raw["gramian"]["sinc"].update(n=64, max_n=128, strip_half_width=np.pi / 2)
    return SweepConfig.model_validate(raw)


def test_moving_archive_provenance_and_coverage_gate(tmp_path):
    config = small_config()
    experiment = ParameterSweepExperiment(config, tmp_path)
    result = experiment.run(make_plots=False)
    samples, metadata, splits = read_dataset(result.snapshots_path)
    assert samples["control_mask"].shape == (3, 8)
    assert metadata["control"]["lipschitz_B"] == 18.75
    np.testing.assert_allclose(samples["a_mu"], [0.25, 0.2875, 0.325])
    np.testing.assert_allclose(samples["eps"], 0.05)
    assert all(samples["control_mode"] == "moving_smooth")
    assert not splits
    assert not result.dataset_path.exists()
    assert not result.summary["dataset_decision"]["create_dataset"]
    assert result.summary["dataset_path"] is None
    reference, _ = lyapunov_reference(experiment.solver.solve(experiment.family(0.0)))
    audit = audit_adjoint_snapshot(
        samples["final_adjoint"][0], samples["final_state"][0], reference
    )
    assert audit["adjoint_relative_error_h"] < 1e-8
    bad = audit_adjoint_snapshot(
        samples["final_adjoint"][0] + 1, samples["final_state"][0], reference
    )
    assert bad["reference_relative_residual_h"] > 1e-3
    with pytest.raises(FileExistsError):
        experiment.run(make_plots=False)


def test_coverage_policy_rejects_biased_pass_subset_but_allows_distributed_passes():
    metadata = {
        "config": {
            "dataset": {"acceptance_policy": "parameter_coverage"},
            "parameter_space": {"n_samples": 100},
        },
        "parameter_space": {"lower": [0.0], "upper": [0.3]},
    }
    samples = {
        "mu": np.linspace(0, 0.3, 100)[:, None],
        "status": np.full(100, "WARNING", dtype="U7"),
    }
    samples["status"][:60] = "PASS"
    assert not dataset_acceptance_decision(samples, metadata)["create_dataset"]
    samples["status"][:] = "WARNING"
    samples["status"][::2] = "PASS"
    samples["status"][-1] = "PASS"
    assert dataset_acceptance_decision(samples, metadata)["create_dataset"]


def test_small_moving_qualification_checks_new_physics_before_campaign(tmp_path):
    config = small_config()
    result = MovingControlBenchmark(
        config, tmp_path, tmp_path / "benchmark", ns=(32, 64, 128)
    ).qualify(make_plots=False)
    assert result["representative_passed"]
    assert result["smoke_passed"]
    assert result["full_campaign_permitted"]
    assert (tmp_path / "benchmark/parameter_lipschitz/pairs.csv").exists()
    with pytest.raises(FileExistsError):
        MovingControlBenchmark(
            config, tmp_path, tmp_path / "benchmark", ns=(32, 64, 128)
        ).qualify(make_plots=False)


def test_budget_exhaustion_does_not_qualify_campaign(tmp_path):
    config = small_config()
    result = MovingControlBenchmark(
        config, tmp_path, tmp_path / "limited", ns=(64,)
    ).qualify(make_plots=False)
    assert not result["representative_passed"]
    assert not result["full_campaign_permitted"]
