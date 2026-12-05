import argparse
import json
from pathlib import Path

from wave_pdocp.config import OutputConfig, load_sweep_config
from wave_pdocp.experiments import ParameterSweepExperiment


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Barrido FOM, validación, refinamiento y dataset"
    )
    parser.add_argument(
        "--config", type=Path, default=root / "configs/parameter_sweep.yaml"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Redirigir todas las salidas a una carpeta nueva",
    )
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument(
        "--no-training-dataset",
        action="store_true",
        help="Solo archivo completo; no crear filtrado ni splits",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Reemplazar explícitamente resultados y splits existentes",
    )
    args = parser.parse_args()
    config = load_sweep_config(args.config)
    if args.output_dir is not None:
        output = args.output_dir.resolve()
        config = config.model_copy(
            update={
                "outputs": OutputConfig(
                    dataset=str(output / "training_dataset.h5"),
                    snapshots=str(output / "validated_snapshots.h5"),
                    metrics=str(output / "metrics.csv"),
                    refinement=str(output / "mesh_refinement.csv"),
                    summary=str(output / "summary.json"),
                    figures=str(output / "figures"),
                )
            }
        )
    result = ParameterSweepExperiment(config, root).run(
        overwrite=args.overwrite,
        make_plots=not args.no_plots,
        write_training_dataset=not args.no_training_dataset,
    )
    print(json.dumps(result.summary, indent=2, default=str))
    print(
        f"Dataset: {result.summary['dataset_path']}\nSnapshots: {result.snapshots_path}\nDiagnósticos: {result.metrics_path}\nResumen: {result.summary_path}"
    )
    if "FAIL" in result.statuses:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
