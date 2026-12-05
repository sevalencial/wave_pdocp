"""Recheck all persisted moving-control snapshots without repeating Sinc."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from wave_pdocp.config import load_sweep_config
from wave_pdocp.dataset import FIELD_NAMES, audit_persistence, read_dataset
from wave_pdocp.experiments import ParameterSweepExperiment
from wave_pdocp.fom import FOMSolver
from wave_pdocp.quadrature_checks import lyapunov_reference
from wave_pdocp.results import save_json, save_table
from wave_pdocp.sensitivity import audit_adjoint_snapshot


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=root
        / "configs/local_control_linear_target_damping10_moving_smooth_sinc.yaml",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Guardar la auditoría fuera de los resultados originales",
    )
    args = parser.parse_args()
    config = load_sweep_config(args.config)
    experiment = ParameterSweepExperiment(config, root)
    if config.control.mode != "moving_smooth":
        raise ValueError("Se requiere la campaña móvil suave")
    output = (
        args.output_dir
        or root / Path(config.outputs.summary).parent / "quadrature_benchmark"
    )
    csv = output / "independent_campaign_adjoint_check.csv"
    summary_path = output / "independent_campaign_adjoint_check.json"
    if not args.overwrite and (csv.exists() or summary_path.exists()):
        raise FileExistsError("Ya existe la auditoría; use --overwrite explícitamente")
    samples, metadata, splits = read_dataset(experiment.paths["snapshots"])
    if metadata["config"] != config.model_dump(mode="json"):
        raise ValueError("El YAML no coincide con el de la campaña persistida")
    table = pd.read_csv(experiment.paths["metrics"]).set_index("sample_id")
    audit_persistence(samples, metadata, table.reset_index())
    solver = FOMSolver(
        experiment.grid, config.domain.final_time, config.optimal_control.beta
    )
    rows = []
    for j, sample_id in enumerate(samples["sample_id"]):
        mu = float(samples["mu"][j, 0])
        baseline = solver.assemble(experiment.family(mu))
        for name in FIELD_NAMES:
            np.testing.assert_array_equal(
                samples[name][j], getattr(baseline.fields, name)
            )
        for name, value in experiment.family.moving_control.sample_record(mu).items():
            if isinstance(value, str):
                assert samples[name][j] == value
            else:
                np.testing.assert_allclose(samples[name][j], value, rtol=0, atol=1e-15)
        assert table.loc[sample_id, "status"] == samples["status"][j]
        np.testing.assert_allclose(table.loc[sample_id, "mu"], mu, rtol=0, atol=1e-15)
        reference, check = lyapunov_reference(baseline)
        rows.append(
            {
                "sample_id": int(sample_id),
                "mu": mu,
                **audit_adjoint_snapshot(
                    samples["final_adjoint"][j], samples["final_state"][j], reference
                ),
                "lyapunov_relative_residual": check["lyapunov_relative_residual"],
                "finite_horizon_relative_residual": check[
                    "finite_horizon_relative_residual"
                ],
            }
        )
    result = pd.DataFrame(rows)
    summary = {
        "number_of_samples": len(result),
        "archive_samples": len(samples["sample_id"]),
        "max_adjoint_relative_error_h": float(result.adjoint_relative_error_h.max()),
        "max_adjoint_error_h": float(result.adjoint_error_h.max()),
        "max_reference_relative_residual_h": float(
            result.reference_relative_residual_h.max()
        ),
        "max_lyapunov_relative_residual": float(
            result.lyapunov_relative_residual.max()
        ),
        "max_finite_horizon_relative_residual": float(
            result.finite_horizon_relative_residual.max()
        ),
        "max_terminal_state_difference_h": float(
            result.terminal_state_difference_h.max()
        ),
        "all_adjoint_checks_passed": bool(
            len(result) == config.parameter_space.n_samples
            and (
                result.adjoint_relative_error_h <= config.gramian.sinc.adjoint_rtol
            ).all()
            and (
                result.reference_relative_residual_h <= config.gramian.sinc.adjoint_rtol
            ).all()
            and (result.lyapunov_relative_residual <= 1e-9).all()
            and (result.finite_horizon_relative_residual <= 1e-9).all()
        ),
        "full_gramian_error_checked_for_every_sample": False,
        "fields_statuses_and_actuator_provenance_verified": True,
        "archive_config_sha256": metadata["config_sha256"],
        "archive_source_sha256": metadata["source_sha256"],
        "archive_has_splits": bool(splits),
        "dataset_decision": metadata["dataset_decision"],
    }
    save_table(result, csv)
    save_json(summary, summary_path)
    print(summary)
    if not summary["all_adjoint_checks_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
