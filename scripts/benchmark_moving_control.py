import argparse
from pathlib import Path

from wave_pdocp.io.config import load_sweep_config
from wave_pdocp.orchestration.moving_control_benchmark import MovingControlBenchmark


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Cuadratura, sensibilidad y malla del control móvil"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=root
        / "configs/local_control_linear_target_damping10_moving_smooth_sinc.yaml",
    )
    parser.add_argument(
        "--phase", choices=("qualification", "spatial"), default="qualification"
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    benchmark = MovingControlBenchmark(load_sweep_config(args.config), root)
    result = (
        benchmark.qualify(overwrite=args.overwrite)
        if args.phase == "qualification"
        else benchmark.spatial(overwrite=args.overwrite)
    )
    print(result)
    passed = result.get(
        "full_campaign_permitted", result.get("all_nine_cases_quadrature_qualified")
    )
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
