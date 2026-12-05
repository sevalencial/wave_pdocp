"""Alias de la auditoría histórica del HDF5 filtrado global."""

from pathlib import Path

from validate_results import main

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    main(
        default_archive=root / "data/datasets/wave_pdocp_fom.h5",
        default_metrics=root / "outputs/metrics/fom_parameter_sweep.csv",
    )
