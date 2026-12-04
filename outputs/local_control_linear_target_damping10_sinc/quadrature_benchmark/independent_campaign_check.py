"""Reproducible audit of stored adjoints; does not recompute the Sinc Gramian."""

import argparse
from dataclasses import replace
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from wave_pdocp.data.schema import FIELD_NAMES
from wave_pdocp.diagnostics.gramian import compare_gramian_solutions, lyapunov_reference
from wave_pdocp.io.config import load_sweep_config
from wave_pdocp.io.dataset_io import read_dataset
from wave_pdocp.io.metrics_io import save_json, save_table
from wave_pdocp.orchestration.parameter_sweep import ParameterSweepExperiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    output = Path(__file__).resolve().parent
    csv_path = output / "independent_campaign_adjoint_check.csv"
    json_path = output / "independent_campaign_adjoint_check.json"
    if not args.overwrite and (csv_path.exists() or json_path.exists()):
        raise FileExistsError("La auditoría ya existe; use --overwrite explícitamente")
    sinc = load_sweep_config(root / "configs/local_control_linear_target_damping10_sinc.yaml")
    config = load_sweep_config(root / "configs/local_control_linear_target_damping10_van_loan.yaml")
    experiment = ParameterSweepExperiment(config, root)
    archive = root / sinc.outputs.snapshots
    samples, metadata, _ = read_dataset(archive)
    rows = []
    for index, mu in enumerate(samples["mu"]):
        baseline = experiment.solver.solve(experiment.family(mu))
        for name in FIELD_NAMES:
            np.testing.assert_array_equal(samples[name][index], getattr(baseline.fields, name))
        independent, check = lyapunov_reference(baseline)
        # W is deliberately the reference: only stored P and its reference
        # residual are checked here. No error for W_Sinc is inferred.
        candidate = replace(independent, final_adjoint=samples["final_adjoint"][index])
        metrics = compare_gramian_solutions(candidate, independent)
        rows.append({
            "sample_id": int(samples["sample_id"][index]), "mu": float(mu[0]),
            "adjoint_error_h": metrics["adjoint_error_h"],
            "adjoint_relative_error_h": metrics["adjoint_relative_error_h"],
            "reference_relative_residual_h": metrics["reference_relative_residual_h"],
            "lyapunov_relative_residual": check["lyapunov_relative_residual"],
        })
    table = pd.DataFrame(rows)
    tolerance = sinc.gramian.sinc.adjoint_rtol
    summary = {
        "number_of_samples": len(table), "adjoint_rtol": tolerance,
        "max_adjoint_relative_error_h": float(table.adjoint_relative_error_h.max()),
        "max_adjoint_error_h": float(table.adjoint_error_h.max()),
        "max_reference_relative_residual_h": float(table.reference_relative_residual_h.max()),
        "max_lyapunov_relative_residual": float(table.lyapunov_relative_residual.max()),
        "all_adjoint_checks_passed": bool(
            (table.adjoint_relative_error_h <= tolerance).all()
            and (table.reference_relative_residual_h <= tolerance).all()
            and (table.lyapunov_relative_residual < 1e-9).all()
        ),
        "scope": "Stored adjoints and independent residuals; not a full-matrix quadrature bound",
        "source_sha256": metadata["source_sha256"],
        "input_archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "audit_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    save_table(table, csv_path)
    save_json(summary, json_path)
    print(summary)


if __name__ == "__main__":
    main()
