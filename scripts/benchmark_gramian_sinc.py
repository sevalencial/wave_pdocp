"""Sinc convergence and four-parameter qualification before any full sweep."""

import argparse
import json
from pathlib import Path

from wave_pdocp.io.config import load_sweep_config
from wave_pdocp.orchestration.parameter_sweep import ParameterSweepExperiment
from wave_pdocp.orchestration.sinc_benchmark import SincBenchmark


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=root / "configs/local_control_linear_target_damping10_sinc.yaml",
    )
    parser.add_argument(
        "--reference-config",
        type=Path,
        default=root / "configs/local_control_linear_target_damping10_van_loan.yaml",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--run-campaign", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    config = load_sweep_config(args.config)
    reference = load_sweep_config(args.reference_config)
    output = (
        args.output_dir
        or root / Path(config.outputs.summary).parent / "quadrature_benchmark"
    )
    summary = SincBenchmark(config, reference, root, output).run(
        overwrite=args.overwrite
    )
    print(
        json.dumps(
            {
                key: value
                for key, value in summary.items()
                if key not in ("metadata", "van_loan_reference_config")
            },
            indent=2,
        )
    )
    if args.run_campaign:
        if not summary["full_campaign_permitted"]:
            raise SystemExit("La campaña no cumple los chequeos numéricos y de costo")
        if config.gramian.sinc.n != summary["first_qualified_tested_n"]:
            raise SystemExit(
                "Actualice n del YAML al valor calificado antes de la campaña"
            )
        for campaign in (reference, config):
            result = ParameterSweepExperiment(campaign, root).run(
                overwrite=args.overwrite
            )
            print(json.dumps(result.summary, indent=2))
    if not summary["full_campaign_permitted"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
