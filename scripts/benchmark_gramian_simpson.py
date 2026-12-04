"""Study M at mu=0.2, then validate a common M at four fixed parameters."""

import argparse
import json
from pathlib import Path

from wave_pdocp.io.config import load_sweep_config
from wave_pdocp.orchestration.gramian_benchmark import GramianBenchmark


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=root / "configs/local_control_linear_target_simpson.yaml",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    config = load_sweep_config(args.config)
    output = (
        args.output_dir
        or root / Path(config.outputs.summary).parent / "quadrature_benchmark"
    )
    summary = GramianBenchmark(config, root, output).run(overwrite=args.overwrite)
    print(
        json.dumps(
            {
                k: summary[k]
                for k in (
                    "phase_a_passed",
                    "phase_b_passed",
                    "first_tested_subintervals_meeting_reference_tolerance",
                    "common_smoke_test_subintervals",
                    "full_campaign_permitted",
                    "runtime_seconds",
                )
            },
            indent=2,
        )
    )
    if not summary["full_campaign_permitted"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
