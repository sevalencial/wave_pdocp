"""Compare the new Simpson campaign with the preserved local Van Loan outputs."""

import argparse
from pathlib import Path

import pandas as pd

from wave_pdocp.diagnostics.gramian import compare_campaign_snapshots
from wave_pdocp.domain.grid import SpatialGrid
from wave_pdocp.io.dataset_io import read_dataset
from wave_pdocp.io.metrics_io import save_json, save_table


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    output = root / "outputs/local_control_linear_target_simpson/quadrature_benchmark"
    csv_path, summary_path = (
        output / "campaign_comparison.csv",
        output / "campaign_comparison.json",
    )
    if not args.overwrite and (csv_path.exists() or summary_path.exists()):
        raise FileExistsError(
            "La comparación ya existe; use --overwrite explícitamente"
        )
    reference, old_metadata, _ = read_dataset(
        root / "outputs/local_control_linear_target/validated_snapshots.h5"
    )
    candidate, metadata, _ = read_dataset(
        root / "outputs/local_control_linear_target_simpson/validated_snapshots.h5"
    )
    for name in ("domain_length", "grid_size", "final_time", "beta", "problem_data"):
        if old_metadata[name] != metadata[name]:
            raise ValueError(f"Las campañas no comparten {name}")
    old_table = pd.read_csv(
        root / "outputs/metrics/fom_local_control_linear_target.csv"
    )
    new_table = pd.read_csv(
        root / "outputs/metrics/fom_local_control_linear_target_simpson.csv"
    )
    table, summary = compare_campaign_snapshots(
        old_table,
        new_table,
        reference,
        candidate,
        SpatialGrid(metadata["domain_length"], metadata["grid_size"]),
    )
    accepted, _, splits = read_dataset(
        root / "data/datasets/wave_pdocp_fom_local_control_linear_target_simpson.h5"
    )
    summary.update(
        gramian=metadata["gramian"],
        snapshot_count=len(candidate["mu"]),
        accepted_count=len(accepted["mu"]),
        split_counts={name: len(value) for name, value in splits.items()},
        accepted_mu_interval=[float(accepted["mu"].min()), float(accepted["mu"].max())]
        if len(accepted["mu"])
        else None,
    )
    save_table(table, csv_path)
    save_json(summary, summary_path)
    print(summary)


if __name__ == "__main__":
    main()
