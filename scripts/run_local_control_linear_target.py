import argparse
from dataclasses import asdict
from pathlib import Path

from wave_pdocp.diagnostics.fom import compute_fom_diagnostics
from wave_pdocp.diagnostics.fom_validation import validate_fom
from wave_pdocp.io.config import load_sweep_config
from wave_pdocp.io.metrics_io import campaign_metadata, save_json
from wave_pdocp.io.reports import save_fom_report
from wave_pdocp.orchestration.parameter_sweep import ParameterSweepExperiment
from wave_pdocp.visualization.local_case_plots import plot_local_control_case


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Resolver el caso representativo con control interior local"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=root / "configs/local_control_linear_target.yaml",
    )
    parser.add_argument("--mu", type=float, default=0.2)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    config = load_sweep_config(args.config)
    experiment = ParameterSweepExperiment(config, root)
    parameter = experiment.family([args.mu])
    result_dir = root / Path(config.outputs.summary).parent / f"mu_{args.mu:.4f}"
    if result_dir.exists() and any(result_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Ya existen resultados en {result_dir}; use --overwrite")
    result_dir.mkdir(parents=True, exist_ok=True)

    solution = experiment.solver.solve(parameter)
    validation = validate_fom(solution, config.validation)
    diagnostics = compute_fom_diagnostics(solution, config.validation.safe_epsilon)
    save_fom_report(solution, diagnostics, result_dir / "metrics.json")
    save_json(
        {
            "experiment": config.experiment.name,
            "mu": args.mu,
            "status": validation.status,
            "reasons": validation.reasons,
            "control_region": config.problem_data.control_region,
            "metadata": campaign_metadata(config,root),
            "control": (
                experiment.family.moving_control.sample_record(args.mu)
                if experiment.family.moving_control is not None
                else {"control_mode": "fixed_binary"}
            ),
            "right_boundary_ramp": "smoothstep",
            "right_boundary_final_value": config.problem_data.right_boundary_final_value,
            "initial_displacement": config.problem_data.initial_displacement,
            "target_displacement": config.problem_data.target_displacement,
            "diagnostics": validation.metrics,
            "gramian": asdict(solution.gramian_info),
        },
        result_dir / "validation.json",
    )
    plot_local_control_case(solution, result_dir / "figures")

    print(f"mu={args.mu:.6f} | {validation.status}")
    for name, value in validation.metrics.items():
        print(f"{name}: {value:.6e}")
    if validation.reasons:
        print("Motivos: " + "; ".join(validation.reasons))
    print(f"Resultados: {result_dir}")
    if validation.status == "FAIL":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
