"""Comprobaciones de cuadratura y referencia independiente por Lyapunov; comparación de campañas."""

from dataclasses import fields, replace
from itertools import pairwise

import numpy as np
import pandas as pd
from scipy.linalg import cholesky, eigvals, solve, solve_continuous_lyapunov

from .fom import FOMSolution, FOMSystem, reconstruct_final_state
from .gramian import GramianInfo
from .operators import (
    build_Q_h_matrix,
    from_weighted_coordinates,
    to_weighted_coordinates,
)

# gramian


def relative_error(error, reference, epsilon=1e-15):
    return float(error / (reference + epsilon))


def lyapunov_reference(solution):
    """Referencia de horizonte finito para A estable; no es un backend.

    Acepta un FOMSystem sin Gramiano o una solución ya calculada. Para una
    auditoría basta FOMSolver.assemble: no se recalcula Van Loan ni Sinc.
    """
    Q = build_Q_h_matrix(solution.grid)
    C = cholesky(Q)
    A = to_weighted_coordinates(solution.state_operator, C)
    abscissa = float(np.max(eigvals(A).real))
    if abscissa >= 0:
        raise ValueError("La comprobación por Lyapunov requiere A estable")
    G = to_weighted_coordinates(solution.control_operator @ solution.control_adjoint, C)
    infinite = solve_continuous_lyapunov(A, -G)
    S = to_weighted_coordinates(solution.semigroup_T, C)
    weighted = infinite - S @ infinite @ S.T
    matrix = from_weighted_coordinates(weighted, C)
    p = solve(np.eye(len(solution.rhs)) + solution.beta * matrix, solution.rhs)
    residual = (np.eye(len(p)) + solution.beta * matrix) @ p - solution.rhs
    diagnostics = {
        "method": "finite_horizon_lyapunov_check",
        "state_spectral_abscissa": abscissa,
        "lyapunov_relative_residual": float(
            np.linalg.norm(A @ infinite + infinite @ A.T + G)
            / (np.linalg.norm(G) + 1e-15)
        ),
        "finite_horizon_relative_residual": float(
            np.linalg.norm(A @ weighted + weighted @ A.T - (S @ G @ S.T - G))
            / (np.linalg.norm(S @ G @ S.T - G) + 1e-15)
        ),
    }
    if not np.all(np.isfinite(matrix)) or not np.all(np.isfinite(p)):
        raise FloatingPointError("Referencia de Lyapunov no finita")
    physical = {f.name: getattr(solution, f.name) for f in fields(FOMSystem)}
    return FOMSolution(
        **physical,
        gramian=matrix,
        final_adjoint=p,
        residual=residual,
        weighted_residual_norm=float(np.linalg.norm(C @ residual)),
        gramian_info=GramianInfo(method="lyapunov_check"),
    ), diagnostics


def gramian_difference(matrix, reference, Q):
    C = cholesky(Q)
    transformed = to_weighted_coordinates(matrix - reference, C)
    baseline = to_weighted_coordinates(reference, C)
    absolute = float(np.linalg.norm(transformed, ord=2))
    frobenius = float(np.linalg.norm(transformed, ord="fro"))
    return {
        "gramian_operator_error": absolute,
        "gramian_relative_operator_error": relative_error(
            absolute, np.linalg.norm(baseline, ord=2)
        ),
        "gramian_frobenius_error": frobenius,
        "gramian_relative_frobenius_error": relative_error(
            frobenius, np.linalg.norm(baseline, ord="fro")
        ),
    }


def compare_gramian_solutions(solution, reference):
    """Use reference W also for the independent forward state/control energy."""
    if (
        solution.grid != reference.grid
        or solution.beta != reference.beta
        or solution.final_time != reference.final_time
    ):
        raise ValueError("La comparación requiere la misma malla, beta y tiempo final")
    for name in (
        "state_operator",
        "control_operator",
        "rhs",
        "affine_response",
        "boundary_lift_final",
        "state_adjoint",
        "control_adjoint",
    ):
        if not np.array_equal(getattr(solution, name), getattr(reference, name)):
            raise ValueError(f"Los métodos cambiaron datos ajenos al Gramiano: {name}")
    Q = build_Q_h_matrix(solution.grid)
    C = cholesky(Q)

    def norm(vector):
        return float(np.linalg.norm(C @ vector))

    p, pref = solution.final_adjoint, reference.final_adjoint
    delta = p - pref
    identity = np.eye(len(p))
    alg = (identity + solution.beta * solution.gramian) @ p - solution.rhs
    ref = (identity + reference.beta * reference.gramian) @ p - reference.rhs
    own_state = reconstruct_final_state(solution)
    reference_state = reconstruct_final_state(reference)
    independent_state = reconstruct_final_state(
        replace(solution, gramian=reference.gramian)
    )
    target = np.r_[solution.fields.target_displacement, solution.fields.target_velocity]
    control_energy = float(p @ Q @ reference.gramian @ p)
    control_difference = float(np.sqrt(max(0.0, delta @ Q @ reference.gramian @ delta)))
    reference_control_norm = float(
        np.sqrt(max(0.0, pref @ Q @ reference.gramian @ pref))
    )
    return {
        **gramian_difference(solution.gramian, reference.gramian, Q),
        "adjoint_error_h": norm(delta),
        "adjoint_relative_error_h": relative_error(norm(delta), norm(pref)),
        "algebraic_residual_h": norm(alg),
        "algebraic_relative_residual_h": relative_error(norm(alg), norm(solution.rhs)),
        "reference_residual_h": norm(ref),
        "reference_relative_residual_h": relative_error(norm(ref), norm(reference.rhs)),
        "terminal_state_difference_h": norm(own_state - reference_state),
        "independent_terminal_state_difference_h": norm(
            independent_state - reference_state
        ),
        "control_difference_l2_time_u": control_difference,
        "control_relative_difference_l2_time_u": relative_error(
            control_difference, reference_control_norm
        ),
        "independent_control_energy": control_energy,
        "independent_terminal_error_h": norm(independent_state - target),
        "independent_optimal_cost": 0.5 * control_energy
        + 0.5 * solution.beta * norm(independent_state - target) ** 2,
    }


def add_quadrature_orders(rows, matrices, Q):
    """Order from ||W_M-W_2M|| / ||W_2M-W_4M||, attached to the M row."""
    table = pd.DataFrame(rows)
    table["successive_gramian_operator_difference"] = np.nan
    table["successive_gramian_relative_difference"] = np.nan
    table["observed_order_successive"] = np.nan
    for i in range(len(matrices) - 1):
        metrics = gramian_difference(matrices[i], matrices[i + 1], Q)
        table.at[i, "successive_gramian_operator_difference"] = metrics[
            "gramian_operator_error"
        ]
        table.at[i, "successive_gramian_relative_difference"] = metrics[
            "gramian_relative_operator_error"
        ]
    for i in range(len(matrices) - 2):
        first = table.at[i, "successive_gramian_operator_difference"]
        second = table.at[i + 1, "successive_gramian_operator_difference"]
        if first > 0 and second > 0:
            table.at[i, "observed_order_successive"] = np.log2(first / second)
    return table


def compare_campaign_snapshots(
    reference_table,
    candidate_table,
    reference_samples,
    candidate_samples,
    grid,
    candidate_name="simpson",
):
    """Compare persisted cases by stable IDs, preserving both status policies."""
    table = reference_table.merge(
        candidate_table,
        on="sample_id",
        suffixes=("_van_loan", f"_{candidate_name}"),
        validate="one_to_one",
    ).copy()  # Consolidate wide metadata tables before adding comparison columns.
    if len(table) != len(reference_table) or len(table) != len(candidate_table):
        raise ValueError("Las campañas no contienen los mismos sample_id")
    np.testing.assert_allclose(
        table.mu_van_loan, table[f"mu_{candidate_name}"], rtol=0, atol=1e-15
    )
    reference_index = {int(i): j for j, i in enumerate(reference_samples["sample_id"])}
    candidate_index = {int(i): j for j, i in enumerate(candidate_samples["sample_id"])}
    C = cholesky(build_Q_h_matrix(grid))
    adjoint_errors, adjoint_relative, state_errors = [], [], []
    for sample_id in table.sample_id:
        if sample_id not in reference_index or sample_id not in candidate_index:
            adjoint_errors.append(np.nan)
            adjoint_relative.append(np.nan)
            state_errors.append(np.nan)
            continue
        i, j = reference_index[sample_id], candidate_index[sample_id]
        for name in (
            "wave_speed",
            "wave_speed_half",
            "damping",
            "control_mask",
            "initial_displacement",
            "initial_velocity",
            "target_displacement",
            "target_velocity",
        ):
            np.testing.assert_array_equal(
                reference_samples[name][i], candidate_samples[name][j]
            )
        reference = reference_samples["final_adjoint"][i]
        difference = candidate_samples["final_adjoint"][j] - reference
        error = float(np.linalg.norm(C @ difference))
        adjoint_errors.append(error)
        adjoint_relative.append(relative_error(error, np.linalg.norm(C @ reference)))
        state_errors.append(
            float(
                np.linalg.norm(
                    C
                    @ (
                        candidate_samples["final_state"][j]
                        - reference_samples["final_state"][i]
                    )
                )
            )
        )
    table["adjoint_difference_h"] = adjoint_errors
    table["adjoint_relative_difference_h"] = adjoint_relative
    table["terminal_state_difference_h"] = state_errors
    summary = {
        "number_of_samples": len(table),
        "max_adjoint_relative_difference_h": float(
            table.adjoint_relative_difference_h.max()
        ),
        "max_adjoint_difference_h": float(table.adjoint_difference_h.max()),
        "max_terminal_state_difference_h": float(
            table.terminal_state_difference_h.max()
        ),
        "status_transitions": {
            f"{left}->{right}": int(count)
            for (left, right), count in table.groupby(
                ["status_van_loan", f"status_{candidate_name}"]
            )
            .size()
            .items()
        },
        "max_absolute_metric_changes": {},
        "mean_runtime_seconds": {},
    }
    for name in (
        "terminal_error",
        "displacement_l2_error",
        "control_energy",
        "optimal_cost",
        "system_condition_number",
    ):
        summary["max_absolute_metric_changes"][name] = float(
            np.max(
                np.abs(table[f"{name}_{candidate_name}"] - table[f"{name}_van_loan"])
            )
        )
    for method in ("van_loan", candidate_name):
        summary["mean_runtime_seconds"][method] = float(
            table[f"runtime_seconds_{method}"].mean()
        )
    return table, summary


# sinc


def sinc_refinement_table(rows, solutions):
    table = pd.DataFrame(rows)
    for name in (
        "next_n",
        "successive_gramian_relative_error",
        "successive_adjoint_relative_error",
    ):
        table[name] = np.nan
    if not solutions:
        return table
    Q = build_Q_h_matrix(solutions[0].grid)
    C = cholesky(Q)
    for _, group in table.groupby("gramian_sinc_strip_half_width", sort=False):
        ids = group.sort_values("gramian_sinc_n").index.to_list()
        for left, right in pairwise(ids):
            coarse, fine = solutions[left], solutions[right]
            table.at[left, "next_n"] = fine.gramian_info.sinc_n
            table.at[left, "successive_gramian_relative_error"] = gramian_difference(
                coarse.gramian, fine.gramian, Q
            )["gramian_relative_operator_error"]
            table.at[left, "successive_adjoint_relative_error"] = float(
                np.linalg.norm(C @ (coarse.final_adjoint - fine.final_adjoint))
                / (np.linalg.norm(C @ fine.final_adjoint) + 1e-15)
            )
    return table


def sinc_acceptable(row, gramian_rtol, adjoint_rtol):
    return bool(
        row["status"] != "FAIL"
        and row["lyapunov_gramian_relative_operator_error"] <= gramian_rtol
        and row["lyapunov_adjoint_relative_error_h"] <= adjoint_rtol
        and row["lyapunov_reference_relative_residual_h"]
        <= max(gramian_rtol, adjoint_rtol)
    )
