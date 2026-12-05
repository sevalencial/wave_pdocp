"""Compara campañas históricas de la misma física; no resuelve ni entrena."""

import argparse
from pathlib import Path

import pandas as pd

from wave_pdocp.config import load_sweep_config
from wave_pdocp.dataset import read_dataset
from wave_pdocp.problem import SpatialGrid
from wave_pdocp.quadrature_checks import compare_campaign_snapshots
from wave_pdocp.results import save_json, save_table


def main(argv=None, *, default_method="sinc"):
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("sinc", "simpson"), default=default_method)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.method == "sinc":
        old_name = "local_control_linear_target_damping10_van_loan"
        new_name = "local_control_linear_target_damping10_sinc"
    else:
        old_name = "local_control_linear_target"
        new_name = "local_control_linear_target_simpson_variable_damping"
    old = load_sweep_config(root / "configs" / f"{old_name}.yaml")
    new = load_sweep_config(root / "configs" / f"{new_name}.yaml")
    output = (
        args.output_dir
        or root / Path(new.outputs.summary).parent / "quadrature_benchmark"
    )
    csv, summary_path = (
        output / "campaign_comparison.csv",
        output / "campaign_comparison.json",
    )
    if not args.overwrite and (csv.exists() or summary_path.exists()):
        raise FileExistsError(
            "La comparación ya existe; use --output-dir o --overwrite"
        )
    reference, old_meta, _ = read_dataset(root / old.outputs.snapshots)
    candidate, meta, _ = read_dataset(root / new.outputs.snapshots)
    for name in ("domain_length", "grid_size", "final_time", "beta", "problem_data"):
        if old_meta[name] != meta[name]:
            raise ValueError(f"Las campañas no comparten {name}")
    table, summary = compare_campaign_snapshots(
        pd.read_csv(root / old.outputs.metrics),
        pd.read_csv(root / new.outputs.metrics),
        reference,
        candidate,
        SpatialGrid(meta["domain_length"], meta["grid_size"]),
        candidate_name=args.method,
    )
    accepted, _, splits = read_dataset(root / new.outputs.dataset)
    summary.update(
        gramian=meta["gramian"],
        snapshot_count=len(candidate["mu"]),
        accepted_count=len(accepted["mu"]),
        split_counts={k: len(v) for k, v in splits.items()},
        accepted_mu_interval=[float(accepted["mu"].min()), float(accepted["mu"].max())]
        if len(accepted["mu"])
        else None,
    )
    if args.method == "sinc":
        summary["interpretation"] = (
            "Van Loan retains its known d=10 reference limitation; independent Sinc qualification is separate"
        )
    save_table(table, csv)
    save_json(summary, summary_path)
    print(summary)


if __name__ == "__main__":
    main()
