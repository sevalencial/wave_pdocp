"""Auditoría de persistencia HDF5/CSV: solo lectura, sin solves ni splits."""

import argparse
import json
from pathlib import Path

import pandas as pd

from wave_pdocp.dataset import audit_persistence, read_dataset

ROOT = Path(__file__).resolve().parents[1]
MAIN_ARCHIVE = (
    ROOT
    / "outputs/local_control_linear_target_damping10_moving_smooth_sinc/validated_snapshots.h5"
)


def main(argv=None, *, default_archive=MAIN_ARCHIVE, default_metrics=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", "--dataset", dest="archive", type=Path, default=default_archive
    )
    parser.add_argument("--metrics", type=Path, default=default_metrics)
    args = parser.parse_args(argv)
    samples, metadata, splits = read_dataset(args.archive)
    metrics = args.metrics or ROOT / metadata["config"]["outputs"]["metrics"]
    result = audit_persistence(samples, metadata, pd.read_csv(metrics))
    result["split_counts"] = {name: len(values) for name, values in splits.items()}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
