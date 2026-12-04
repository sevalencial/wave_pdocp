import json
from dataclasses import asdict
from pathlib import Path

from ..diagnostics.fom import FOMDiagnostics
from ..fom.solution import FOMSolution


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
