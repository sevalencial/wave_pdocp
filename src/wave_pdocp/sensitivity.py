"""Sensibilidad en mu y diferencias entre mallas. Indicadores empíricos separados de las cotas teóricas."""

import itertools

import numpy as np
import pandas as pd
from scipy.linalg import cholesky

from .diagnostics import ValidationConfig
from .fom import reconstruct_final_state
from .operators import build_Q_h_matrix
from .problem import SpatialGrid
from .quadrature_checks import gramian_difference

# refinement


def compare_adjoint_meshes(
    coarse: np.ndarray,
    coarse_grid: SpatialGrid,
    fine: np.ndarray,
    fine_grid: SpatialGrid,
    safe_epsilon=1e-15,
) -> float:
    """Linear interpolation with homogeneous endpoint values, norm on fine H_h.

    Both components use the homogeneous boundary convention of the smooth
    Dirichlet-wave snapshots in this campaign. Grids need not be nested.
    """
    if coarse_grid.length != fine_grid.length or coarse_grid.n >= fine_grid.n:
        raise ValueError("Se requiere el mismo dominio y una malla más fina")
    xp = np.r_[0.0, coarse_grid.interior_points, coarse_grid.length]
    interpolated = np.concatenate(
        [
            np.interp(fine_grid.interior_points, xp, np.r_[0.0, component, 0.0])
            for component in np.split(coarse, 2)
        ]
    )
    C = cholesky(build_Q_h_matrix(fine_grid))
    return float(
        np.linalg.norm(C @ (fine - interpolated))
        / (np.linalg.norm(C @ fine) + safe_epsilon)
    )


def compare_adjoint_meshes_l2(
    coarse: np.ndarray,
    coarse_grid: SpatialGrid,
    fine: np.ndarray,
    fine_grid: SpatialGrid,
    safe_epsilon=1e-15,
) -> float:
    """Relative displacement/velocity snapshot difference in discrete L2."""
    if coarse_grid.length != fine_grid.length or coarse_grid.n >= fine_grid.n:
        raise ValueError("Se requiere el mismo dominio y una malla más fina")
    xp = np.r_[0.0, coarse_grid.interior_points, coarse_grid.length]
    interpolated = np.concatenate(
        [
            np.interp(fine_grid.interior_points, xp, np.r_[0.0, component, 0.0])
            for component in np.split(coarse, 2)
        ]
    )
    difference = fine - interpolated
    fine_norm = np.sqrt(fine_grid.h) * np.linalg.norm(fine)
    difference_norm = np.sqrt(fine_grid.h) * np.linalg.norm(difference)
    return float(difference_norm / (fine_norm + safe_epsilon))


def errors_decrease(
    errors: list[float], factor_tolerance=1.05, absolute_floor=1e-8
) -> bool:
    if len(errors) < 2 or not np.all(np.isfinite(errors)):
        return False
    return all(
        b <= max(absolute_floor, a / factor_tolerance)
        for a, b in itertools.pairwise(errors)
    )


# parametric


def add_local_diagnostics(
    table: pd.DataFrame, snapshots: dict, grid: SpatialGrid, config: ValidationConfig
) -> None:
    """Compare consecutive grid points only; never bridge a failed sample.

    The two interval metrics are attached to the right-hand sample. The first
    row and intervals touching failures are missing, not artificial zeros.
    """
    C = cholesky(build_Q_h_matrix(grid))
    sensitivity = np.full(len(table), np.nan)
    change = sensitivity.copy()
    for j in range(1, len(table)):
        left, right = table.iloc[j - 1], table.iloc[j]
        a, b = int(left.sample_id), int(right.sample_id)
        if (
            a not in snapshots
            or b not in snapshots
            or "FAIL" in (left.status, right.status)
        ):
            continue
        p, q = snapshots[a]["final_adjoint"], snapshots[b]["final_adjoint"]
        distance = abs(float(right.mu) - float(left.mu))
        if distance <= 0:
            raise ValueError("Los parámetros deben estar ordenados y ser distintos")
        delta = float(np.linalg.norm(C @ (q - p)))
        sensitivity[j] = delta / distance
        change[j] = delta / (float(np.linalg.norm(C @ p)) + config.safe_epsilon)
    table["local_parameter_lipschitz_indicator"] = sensitivity
    table["relative_snapshot_change"] = change
    finite = sensitivity[np.isfinite(sensitivity)]
    if finite.size:
        limit = config.sensitivity_outlier_factor * max(
            float(np.median(finite)), config.safe_epsilon
        )
        for j in np.flatnonzero(sensitivity > limit):
            if table.at[j, "status"] == "PASS":
                table.at[j, "status"] = "WARNING"
            table.at[j, "reasons"] = (
                table.at[j, "reasons"] + "; local_sensitivity_outlier"
            ).strip("; ")


def select_representative_samples(table: pd.DataFrame, count: int) -> list[int]:
    usable = table[table.status != "FAIL"]
    if usable.empty:
        return []
    chosen = []

    def add(sample_id):
        sample_id = int(sample_id)
        if sample_id not in chosen and len(chosen) < count:
            chosen.append(sample_id)

    for idx in [usable.index[0], usable.index[-1], usable.index[len(usable) // 2]]:
        add(usable.at[idx, "sample_id"])
    for metric in [
        "system_condition_number",
        "terminal_error",
        "control_energy",
        "local_parameter_lipschitz_indicator",
    ]:
        values = usable[metric].dropna()
        if not values.empty:
            add(usable.at[values.idxmax(), "sample_id"])
    for sample_id in usable.loc[usable.status == "WARNING", "sample_id"]:
        add(sample_id)
    # Fill duplicate extrema with points farthest from those already selected.
    while len(chosen) < min(count, len(usable)):
        candidates = usable[~usable.sample_id.isin(chosen)]
        selected_mu = usable.loc[usable.sample_id.isin(chosen), "mu"].to_numpy()
        distances = np.min(
            np.abs(candidates.mu.to_numpy()[:, None] - selected_mu), axis=1
        )
        add(candidates.iloc[int(np.argmax(distances))].sample_id)
    return sorted(chosen)


def summarize_campaign(
    table: pd.DataFrame, refinement: pd.DataFrame, runtime: float
) -> dict:
    def aggregate(column, method):
        values = table[column].dropna()
        return float(getattr(values, method)()) if not values.empty else None

    summary = {
        "number_of_samples": len(table),
        "status_counts": {
            name: int((table.status == name).sum())
            for name in ("PASS", "WARNING", "FAIL")
        },
        "total_runtime_seconds": runtime,
        "mean_fom_runtime_seconds": aggregate("runtime_seconds", "mean"),
        "max_relative_residual": aggregate("relative_residual", "max"),
        "median_relative_residual": aggregate("relative_residual", "median"),
        "max_optimality_error": aggregate("optimality_error", "max"),
        "max_optimality_relative_error": aggregate("optimality_relative_error", "max"),
        "max_terminal_error": aggregate("terminal_error", "max"),
        "min_relative_terminal_error": aggregate("relative_terminal_error", "min"),
        "max_relative_terminal_error": aggregate("relative_terminal_error", "max"),
        "min_gramian_eigenvalue": aggregate("gramian_min_eigenvalue", "min"),
        "max_gramian_eigenvalue": aggregate("gramian_max_eigenvalue", "max"),
        "max_gramian_condition_number": aggregate("gramian_condition_number", "max"),
        "max_system_condition_number": aggregate("system_condition_number", "max"),
        "max_local_parameter_sensitivity": aggregate(
            "local_parameter_lipschitz_indicator", "max"
        ),
        "max_control_energy": aggregate("control_energy", "max"),
        "min_cost_reduction": aggregate("cost_reduction", "min"),
        "mesh_representative_count": int(refinement.sample_id.nunique())
        if not refinement.empty
        else 0,
        "mesh_all_converged": bool(refinement.convergence_decreases.all())
        if not refinement.empty
        else None,
        "flagged_samples": table.loc[
            table.status != "PASS", ["sample_id", "mu", "status", "reasons"]
        ].to_dict("records"),
    }
    summary["campaign_validated"] = bool(
        (table.status == "PASS").all() and summary["mesh_all_converged"]
    )
    return summary


# control lipschitz


def family_lipschitz_bounds(
    grid,
    final_time,
    beta,
    mu_interval,
    actuator,
    initial,
    lifted_target,
    damping=10.0,
    boundary_value=1.0,
):
    """Valid conservative bounds for the sine-speed family, fixed nonnegative d.

    H_mu=diag(-h*L_mu,hI) is dissipative. Comparison with Q gives S_T.
    L'=-D.T diag((c^2)') D/h^2 gives L_A<=4*c_max/h.
    Forcing bounds use the prescribed cubic trace and the mean-value bound
    on the conservative divergence applied to x/L. See the results report.
    Not a mesh-uniform bound for A, W or P, nor a quadrature certificate.
    """
    if damping < 0 or not np.isfinite(damping):
        raise ValueError("La cota energética requiere damping constante no negativo")
    alpha = max(abs(float(mu)) for mu in mu_interval)
    if not 0 <= alpha < 1:
        raise ValueError("Se requiere |mu|<1")
    T, length = final_time, grid.length
    if T <= 0 or beta <= 0:
        raise ValueError("T y beta deben ser positivos")
    cmax, cmin = 1 + alpha, 1 - alpha
    semigroup = cmax / cmin
    la = 4 * cmax / grid.h
    lb_control = actuator.lipschitz_bound
    scale = abs(boundary_value) * np.sqrt(length)
    fmax = scale * (6 / T**2 + 1.5 * damping / T + 4 * np.pi * cmax * alpha / length**2)
    lf = scale * 4 * np.pi * (1 + 2 * alpha) / length**2
    C = cholesky(build_Q_h_matrix(grid))
    norm0 = float(np.linalg.norm(C @ initial))
    normt = float(np.linalg.norm(C @ lifted_target))
    lw = T**2 * semigroup**3 * la + 2 * T * semigroup**2 * lb_control
    lq = T * semigroup * lf + T**2 / 2 * semigroup**2 * la * fmax
    lb_rhs = beta * (T * semigroup**2 * la * norm0 + lq)
    bmax = beta * (semigroup * norm0 + T * semigroup * fmax + normt)
    return {
        "S_T": semigroup,
        "B_max": 1.0,
        "L_A_h": la,
        "L_B": lb_control,
        "F_max_h": fmax,
        "L_F_h": lf,
        "L_q_h": lq,
        "L_W_h": lw,
        "L_rhs_h": lb_rhs,
        "rhs_max_h": bmax,
        "L_P_h": lb_rhs + beta * lw * bmax,
    }


def parameter_pair_indicators(mu, nu, solution, other, error_p=0.0, other_error_p=0.0):
    """Finite sampled ratios, with empirical reference-error contamination.

    error_p values are absolute H_h discrepancies to an independent check;
    their sum / |mu-nu| is an indicator, NOT a rigorous error bound.
    """
    distance = abs(float(mu) - float(nu))
    if distance == 0:
        raise ValueError("Las razones requieren parámetros distintos")
    if solution.grid != other.grid:
        raise ValueError("Las razones requieren la misma malla")
    Q = build_Q_h_matrix(solution.grid)
    C = cholesky(Q)
    w_error = gramian_difference(solution.gramian, other.gramian, Q)
    return {
        "mu": float(mu),
        "nu": float(nu),
        "distance": distance,
        "D_B": float(
            np.max(np.abs(solution.fields.control_mask - other.fields.control_mask))
        )
        / distance,
        "D_W": w_error["gramian_operator_error"] / distance,
        "D_P": float(np.linalg.norm(C @ (solution.final_adjoint - other.final_adjoint)))
        / distance,
        "empirical_D_P_contamination": (error_p + other_error_p) / distance,
    }


def transition_node_counts(actuator, mu, grid):
    a, b = actuator.interval(mu)
    x, eps = grid.interior_points, actuator.transition_width
    return {
        "left_transition_nodes": int(np.sum((x > a) & (x < a + eps))),
        "right_transition_nodes": int(np.sum((x > b - eps) & (x < b))),
        "transition_width": eps,
        "h": grid.h,
    }


def audit_adjoint_snapshot(adjoint, final_state, reference):
    """Check a persisted P against independent W; does not reconstruct Sinc W."""
    C = cholesky(build_Q_h_matrix(reference.grid))
    error = float(np.linalg.norm(C @ (adjoint - reference.final_adjoint)))
    residual = (
        np.eye(len(adjoint)) + reference.beta * reference.gramian
    ) @ adjoint - reference.rhs
    return {
        "adjoint_error_h": error,
        "adjoint_relative_error_h": error
        / (np.linalg.norm(C @ reference.final_adjoint) + 1e-15),
        "reference_relative_residual_h": float(
            np.linalg.norm(C @ residual) / (np.linalg.norm(C @ reference.rhs) + 1e-15)
        ),
        "terminal_state_difference_h": float(
            np.linalg.norm(C @ (final_state - reconstruct_final_state(reference)))
        ),
    }
