"""Resuelve un caso; por defecto, el benchmark Sinc móvil vigente."""

import argparse
from dataclasses import asdict
from pathlib import Path

from wave_pdocp.config import load_sweep_config
from wave_pdocp.diagnostics import (
    ValidationConfig,
    compute_fom_diagnostics,
    validate_fom,
)
from wave_pdocp.experiments import ParameterSweepExperiment
from wave_pdocp.fom import FOMSolver
from wave_pdocp.problem import SpatialGrid, variable_coefficient_parameter
from wave_pdocp.results import campaign_metadata, save_fom_report, save_json

ROOT = Path(__file__).resolve().parents[1]
MAIN_CONFIG = (
    ROOT / "configs/local_control_linear_target_damping10_moving_smooth_sinc.yaml"
)


def main(
    argv=None, *, default_config=MAIN_CONFIG, default_example=None, default_plots=True
):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=default_config)
    parser.add_argument("--mu", type=float, default=0.2)
    parser.add_argument(
        "--example",
        choices=["variable"],
        default=default_example,
        help="Ejemplo histórico fijo, homogéneo y con control global",
    )
    parser.add_argument(
        "--output-dir", type=Path, help="Ruta nueva; evita tocar resultados históricos"
    )
    parser.add_argument(
        "--plots", action=argparse.BooleanOptionalAction, default=default_plots
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    config = None
    if args.example:
        if args.mu != 0.2:
            parser.error(
                "El ejemplo histórico tiene mu=0.2 fijo; use --config para variar mu"
            )
        solver = FOMSolver(SpatialGrid(1.0, 100), 2.0, 100.0)
        parameter = variable_coefficient_parameter()
        output = args.output_dir or ROOT / "outputs/single_mu_variable"
    else:
        config = load_sweep_config(args.config)
        experiment = ParameterSweepExperiment(config, ROOT)
        solver, parameter = experiment.solver, experiment.family(args.mu)
        output = (
            args.output_dir
            or ROOT / Path(config.outputs.summary).parent / f"mu_{args.mu:.4f}"
        )
    if output.exists() and any(output.iterdir()) and not args.overwrite:
        raise FileExistsError(
            f"Ya existe {output}; elija --output-dir o use --overwrite"
        )
    solution = solver.solve(parameter)
    validation_config = config.validation if config else ValidationConfig()
    validation = validate_fom(solution, validation_config)
    diagnostics = compute_fom_diagnostics(solution, validation_config.safe_epsilon)
    save_fom_report(solution, diagnostics, output / "metrics.json")
    save_json(
        {
            "experiment": config.experiment.name if config else "single_mu_variable",
            "mu": args.mu,
            "status": validation.status,
            "reasons": validation.reasons,
            "control_region": config.problem_data.control_region
            if config
            else [0.0, 1.0],
            "metadata": campaign_metadata(config, ROOT) if config else {},
            "control": experiment.family.moving_control.sample_record(args.mu)
            if config and experiment.family.moving_control is not None
            else {"control_mode": "fixed_binary"},
            "right_boundary_ramp": "smoothstep",
            "right_boundary_final_value": solution.right_boundary_final_value,
            "initial_displacement": config.problem_data.initial_displacement
            if config
            else "zero",
            "target_displacement": config.problem_data.target_displacement
            if config
            else "sine_mode",
            "diagnostics": validation.metrics,
            "gramian": asdict(solution.gramian_info),
        },
        output / "validation.json",
    )
    if args.plots:
        from wave_pdocp.plots import plot_local_control_case, plot_variable_case

        if args.example:
            plot_variable_case(solution, output)
        else:
            plot_local_control_case(solution, output / "figures")
    print(f"mu={args.mu:.6f} | {validation.status}")
    for name, value in validation.metrics.items():
        print(f"{name}: {value:.6e}")
    if validation.reasons:
        print("Motivos: " + "; ".join(validation.reasons))
    print(f"Resultados: {output}")
    if validation.status == "FAIL":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
