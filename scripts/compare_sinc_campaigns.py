"""Compare preserved, same-physics d=10 Van Loan/Sinc campaign snapshots."""

import argparse
from pathlib import Path

import pandas as pd

from wave_pdocp.diagnostics.gramian import compare_campaign_snapshots
from wave_pdocp.domain.grid import SpatialGrid
from wave_pdocp.io.config import load_sweep_config
from wave_pdocp.io.dataset_io import read_dataset
from wave_pdocp.io.metrics_io import save_json, save_table


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    config = load_sweep_config(
        root / "configs/local_control_linear_target_damping10_sinc.yaml"
    )
    reference_config = load_sweep_config(
        root / "configs/local_control_linear_target_damping10_van_loan.yaml"
    )
    output = root / Path(config.outputs.summary).parent / "quadrature_benchmark"
    paths = output / "campaign_comparison.csv", output / "campaign_comparison.json"
    if any(path.exists() for path in paths) and not args.overwrite:
        raise FileExistsError(
            "La comparación ya existe; use --overwrite explícitamente"
        )
    reference, old_meta, _ = read_dataset(root / reference_config.outputs.snapshots)
    candidate, meta, _ = read_dataset(root / config.outputs.snapshots)
    for name in ("domain_length", "grid_size", "final_time", "beta", "problem_data"):
        if old_meta[name] != meta[name]:
            raise ValueError(f"Las campañas no comparten {name}")
    table, summary = compare_campaign_snapshots(
        pd.read_csv(root / reference_config.outputs.metrics),
        pd.read_csv(root / config.outputs.metrics),
        reference,
        candidate,
        SpatialGrid(meta["domain_length"], meta["grid_size"]),
        candidate_name="sinc",
    )
    accepted, _, splits = read_dataset(root / config.outputs.dataset)
    summary.update(
        gramian=meta["gramian"],
        snapshot_count=len(candidate["mu"]),
        accepted_count=len(accepted["mu"]),
        split_counts={name: len(ids) for name, ids in splits.items()},
        accepted_mu_interval=[float(accepted["mu"].min()), float(accepted["mu"].max())]
        if len(accepted["mu"])
        else None,
        interpretation="Van Loan agreement is reported with its known d=10 reference limitation; see independent Sinc qualification",
    )
    save_table(table, paths[0])
    save_json(summary, paths[1])
    print(summary)


if __name__ == "__main__":
    main()
