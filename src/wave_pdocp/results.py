"""Informes JSON/CSV y procedencia de resultados; sin fórmulas del solver."""

import hashlib
import json
import subprocess
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .diagnostics import FOMDiagnostics
from .fom import FOMSolution

# metrics io


def save_table(table: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)


def save_json(value: dict, path: Path) -> None:
    def clean(item):
        if isinstance(item, dict):
            return {key: clean(v) for key, v in item.items()}
        if isinstance(item, (list, tuple)):
            return [clean(v) for v in item]
        if isinstance(item, (float, np.floating)) and not np.isfinite(item):
            return None
        if isinstance(item, np.generic):
            return item.item()
        return item

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(clean(value), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def campaign_metadata(config, root: Path) -> dict:
    def git(*args):
        process = subprocess.run(
            ["git", *args], cwd=root, text=True, capture_output=True, check=False
        )
        return process.stdout.strip() if process.returncode == 0 else None

    source_hash = hashlib.sha256()
    for path in sorted(
        [*root.joinpath("src").rglob("*.py"), *root.joinpath("scripts").glob("*.py")]
    ):
        source_hash.update(str(path.relative_to(root)).encode())
        source_hash.update(path.read_bytes())
    raw = config.model_dump(mode="json")
    amplitude = max(abs(config.parameter_space.min), abs(config.parameter_space.max))
    target_formula = (
        "(x, 0)"
        if config.problem_data.target_displacement == "linear_x"
        else "(sin(pi*x/L), 0)"
    )
    initial_formula = (
        "(sin(pi*x/L), 0)"
        if config.problem_data.initial_displacement == "sine_pi"
        else "(0, 0)"
    )
    control_formula = (
        list(config.problem_data.control_region)
        if config.problem_data.control_region is not None
        else "(0, L)"
    )
    damping = config.problem_data.damping
    actuator = config.control.actuator()
    control = config.control.model_dump(mode="json")
    if actuator is not None:
        control.update(
            a_formula="a0 + rho*(mu[0]-reference_mu)",
            b_formula="b0 + rho*(mu[0]-reference_mu)",
            mask_formula="theta((x-a)/eps)*theta((b-x)/eps)",
            theta="0 for s<=0; 6*s^5-15*s^4+10*s^3 for 0<s<1; 1 for s>=1",
            lipschitz_B=actuator.lipschitz_bound,
            epsilon_fixed_across_parameters_and_meshes=True,
        )
        control_formula = control["mask_formula"]
    return {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
        "source_sha256": source_hash.hexdigest(),
        "config_sha256": hashlib.sha256(
            json.dumps(raw, sort_keys=True).encode()
        ).hexdigest(),
        "config": raw,
        "problem_data": config.problem_data.model_dump(mode="json"),
        "control": control,
        "gramian": config.gramian.model_dump(mode="json"),
        "gramian_quadrature_interpretation": (
            "optional successive-refinement indicator, not a rigorous certificate; "
            "continuous-time state dynamics and affine boundary response unchanged"
        ),
        "sinc_quadrature_interpretation": (
            "fixed n, 2*n+2 logit nodes with k=-n,...,n+1; optional refinements "
            "check W and P without changing returned n; strip_half_width is not damping; "
            "root-exponential theory at fixed spatial grid, no rigorous computed certificate"
        ),
        "grid_size": config.discretization.n_interior,
        "domain_length": config.domain.length,
        "final_time": config.domain.final_time,
        "beta": config.optimal_control.beta,
        "parameter_dimension": 1,
        "parameter_space": {
            "lower": [config.parameter_space.min],
            "upper": [config.parameter_space.max],
        },
        "parameterization_name": config.parameter_space.parameterization,
        "parameterization_formulas": {
            "c": "1 + mu[0]*sin(2*pi*x/L)",
            "d": "0.1 + 0.05*cos(2*pi*x/L)" if damping is None else str(damping),
            "target": target_formula,
            "initial": initial_formula,
            "control": control_formula,
            "left_boundary": "0",
            "right_boundary": "b*(3*(t/T)^2 - 2*(t/T)^3)",
        },
        "physical_bounds": {
            "c_min": 1 - amplitude,
            "c_max": 1 + amplitude,
            "d_min": 0.05 if damping is None else damping,
            "d_max": 0.15 if damping is None else damping,
            "lipschitz_c": 1.0,
        },
        "dataset_version": config.dataset.version,
        "role": "validated_snapshot_archive",
        "relative_metrics_epsilon": config.validation.safe_epsilon,
        "split_interpretation": "random interpolation within parameter interval; no extrapolation claim",
    }


# reports


def save_fom_report(
    solution: FOMSolution, diagnostics: FOMDiagnostics, path: Path
) -> None:
    """Save the sampled inputs alongside diagnostics so the case is identifiable."""
    report = {
        "grid": {"length": solution.grid.length, "n_interior": solution.grid.n},
        "final_time": solution.final_time,
        "beta": solution.beta,
        "gramian": asdict(solution.gramian_info),
        "boundary_condition": {
            "left": "y(0,t)=0",
            "right_ramp": "b*(3*(t/T)^2 - 2*(t/T)^3)",
            "right_final_value": solution.right_boundary_final_value,
        },
        "x": solution.grid.interior_points.tolist(),
        "x_half": solution.grid.half_points.tolist(),
        "affine_boundary_response": solution.affine_response.tolist(),
        "boundary_lift_final": solution.boundary_lift_final.tolist(),
        "fields": {
            name: value.tolist() for name, value in asdict(solution.fields).items()
        },
        "diagnostics": asdict(diagnostics),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
