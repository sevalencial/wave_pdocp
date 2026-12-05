"""Métricas y validación del FOM: residuos, seguimiento, costo, espectro y clasificación."""

from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.linalg import cholesky, eigvals, eigvalsh, solve_triangular

from .fom import FOMSolution, reconstruct_final_state
from .operators import build_Q_h_matrix

# fom


@dataclass(frozen=True)
class FOMDiagnostics:
    weighted_residual_norm: float
    relative_residual_norm: float
    terminal_error_norm: float
    relative_terminal_error: float
    displacement_max_error: float
    displacement_l2_error: float
    relative_displacement_l2_error: float
    velocity_max_error: float
    terminal_optimality_error_norm: float
    control_energy: float
    objective_value: float
    uncontrolled_objective_value: float
    gramian_relative_asymmetry: float
    gramian_min_eigenvalue: float
    gramian_condition_number: float
    system_condition_number: float
    state_max_real_eigenvalue: float
    terminal_optimality_relative_error: float
    gramian_weighted_symmetry_error: float
    gramian_max_eigenvalue: float
    state_spectral_radius: float
    adjoint_norm: float
    cost_reduction: float


def _relative(value: float, reference: float, safe_epsilon: float = 1e-15) -> float:
    return value / (reference + safe_epsilon)


def compute_fom_diagnostics(
    solution: FOMSolution, safe_epsilon: float = 1e-15
) -> FOMDiagnostics:
    """Use the fixed H_h metric, including for spectra and conditioning.

    Gramian eigenvalues refer to the symmetric part of C W C^{-1}; its
    asymmetry is reported separately, never silently corrected in the solve.
    Control energy is P_T^T Q W P_T, without temporal quadrature.
    """
    fields = solution.fields
    Q = build_Q_h_matrix(solution.grid)
    C = cholesky(Q)  # Q = C.T @ C
    target = np.concatenate([fields.target_displacement, fields.target_velocity])
    initial = np.concatenate([fields.initial_displacement, fields.initial_velocity])
    error = reconstruct_final_state(solution) - target
    terminal_error = float(np.linalg.norm(C @ error))
    displacement_error_l2 = float(
        np.sqrt(solution.grid.h) * np.linalg.norm(error[: solution.grid.n])
    )
    target_displacement_l2 = float(
        np.sqrt(solution.grid.h) * np.linalg.norm(fields.target_displacement)
    )
    residual_vector = (
        np.eye(Q.shape[0]) + solution.beta * solution.gramian
    ) @ solution.final_adjoint - solution.rhs
    residual = float(np.linalg.norm(C @ residual_vector))
    optimality_error = solution.final_adjoint - solution.beta * error
    control_energy = float(
        solution.final_adjoint @ Q @ solution.gramian @ solution.final_adjoint
    )
    free_error = (
        solution.semigroup_T @ initial
        + solution.affine_response
        + solution.boundary_lift_final
        - target
    )

    # Right solve for C W C^{-1}; W itself need not be Euclidean-symmetric.
    W_e = solve_triangular(C.T, (C @ solution.gramian).T, lower=True).T
    W_sym = (W_e + W_e.T) / 2.0
    system_e = np.eye(W_e.shape[0]) + solution.beta * W_e
    eigenvalues_W = eigvalsh(W_sym)
    eigenvalues_A = eigvals(solution.state_operator)
    adjoint_norm = float(np.linalg.norm(C @ solution.final_adjoint))
    optimality_norm = float(np.linalg.norm(C @ optimality_error))
    objective = 0.5 * control_energy + 0.5 * solution.beta * terminal_error**2
    zero_cost = 0.5 * solution.beta * float(np.linalg.norm(C @ free_error)) ** 2
    QW = Q @ solution.gramian
    return FOMDiagnostics(
        weighted_residual_norm=residual,
        relative_residual_norm=_relative(
            residual, float(np.linalg.norm(C @ solution.rhs)), safe_epsilon
        ),
        terminal_error_norm=terminal_error,
        relative_terminal_error=_relative(
            terminal_error, float(np.linalg.norm(C @ target)), safe_epsilon
        ),
        displacement_max_error=float(np.max(np.abs(error[: solution.grid.n]))),
        displacement_l2_error=displacement_error_l2,
        relative_displacement_l2_error=_relative(
            displacement_error_l2, target_displacement_l2, safe_epsilon
        ),
        velocity_max_error=float(np.max(np.abs(error[solution.grid.n :]))),
        terminal_optimality_error_norm=optimality_norm,
        control_energy=control_energy,
        objective_value=objective,
        uncontrolled_objective_value=zero_cost,
        gramian_relative_asymmetry=_relative(
            float(np.linalg.norm(W_e - W_e.T)), float(np.linalg.norm(W_e)), safe_epsilon
        ),
        gramian_min_eigenvalue=float(eigenvalues_W[0]),
        gramian_condition_number=float(np.linalg.cond(W_e)),
        system_condition_number=float(np.linalg.cond(system_e)),
        state_max_real_eigenvalue=float(np.max(eigenvalues_A.real)),
        terminal_optimality_relative_error=_relative(
            optimality_norm,
            max(adjoint_norm, solution.beta * terminal_error),
            safe_epsilon,
        ),
        gramian_weighted_symmetry_error=_relative(
            float(np.linalg.norm(QW - QW.T)), float(np.linalg.norm(QW)), safe_epsilon
        ),
        gramian_max_eigenvalue=float(eigenvalues_W[-1]),
        state_spectral_radius=float(np.max(np.abs(eigenvalues_A))),
        adjoint_norm=adjoint_norm,
        cost_reduction=(zero_cost - objective) / (zero_cost + safe_epsilon),
    )


# fom validation


@dataclass(frozen=True)
class ValidationConfig:
    safe_epsilon: float = 1e-15
    relative_residual_tolerance: float = 1e-9
    optimality_tolerance: float = 1e-9
    weighted_symmetry_tolerance: float = 1e-9
    positivity_tolerance: float = 1e-10
    cost_tolerance: float = 1e-10
    spectral_tolerance: float = 1e-9
    gramian_condition_warning: float = 1e10
    system_condition_warning: float = 1e8
    near_zero_eigenvalue_warning: float = 1e-12
    control_energy_warning: float = 1e6
    relative_terminal_error_warning: float = 0.1
    runtime_warning_seconds: float = 10.0
    sensitivity_outlier_factor: float = 10.0

    def __post_init__(self):
        if any(not np.isfinite(v) or v <= 0 for v in asdict(self).values()):
            raise ValueError("Las tolerancias deben ser positivas y finitas")


@dataclass
class ValidationResult:
    status: str
    reasons: list[str] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)


def classify_metrics(
    metrics: dict, config: ValidationConfig, numerical_warnings=()
) -> ValidationResult:
    m, c = metrics, config
    failures, warnings = [], list(numerical_warnings)
    # A singular Gramian can have infinite condition number without invalidating K.
    if any(
        not np.isfinite(v) for k, v in m.items() if k != "gramian_condition_number"
    ) or np.isnan(m["gramian_condition_number"]):
        failures.append("nonfinite_diagnostic")
    for metric, tolerance in (
        ("relative_residual", c.relative_residual_tolerance),
        ("optimality_relative_error", c.optimality_tolerance),
        ("gramian_weighted_symmetry_error", c.weighted_symmetry_tolerance),
    ):
        if m[metric] >= tolerance:
            failures.append(metric)
    spectral_scale = max(1.0, abs(m["gramian_max_eigenvalue"]))
    if m["gramian_min_eigenvalue"] < -c.positivity_tolerance * spectral_scale:
        failures.append("gramian_not_positive")
    elif m["gramian_min_eigenvalue"] <= c.near_zero_eigenvalue_warning * spectral_scale:
        warnings.append("gramian_near_singular")
    cost_scale = max(1.0, abs(m["zero_control_cost"]))
    if m["optimal_cost"] > m["zero_control_cost"] + c.cost_tolerance * cost_scale:
        failures.append("optimal_cost_exceeds_zero_control")
    if min(m["control_energy"], m["optimal_cost"]) < -c.cost_tolerance * cost_scale:
        failures.append("negative_energy_or_cost")
    if m["state_spectral_abscissa"] > c.spectral_tolerance * max(
        1.0, m["state_spectral_radius"]
    ):
        failures.append("unstable_dissipative_family")
    for metric, limit in (
        ("gramian_condition_number", c.gramian_condition_warning),
        ("system_condition_number", c.system_condition_warning),
        ("control_energy", c.control_energy_warning),
        ("relative_terminal_error", c.relative_terminal_error_warning),
    ):
        if m[metric] > limit:
            warnings.append(metric)
    return ValidationResult(
        "FAIL" if failures else "WARNING" if warnings else "PASS",
        failures + warnings,
        m,
    )


def validate_fom(
    solution: FOMSolution, config: ValidationConfig, numerical_warnings=()
) -> ValidationResult:
    arrays = [
        getattr(solution, name)
        for name in (
            "state_operator",
            "control_operator",
            "state_adjoint",
            "control_adjoint",
            "gramian",
            "semigroup_T",
            "affine_response",
            "boundary_lift_final",
            "rhs",
            "final_adjoint",
            "residual",
        )
    ]
    arrays.extend(asdict(solution.fields).values())
    if not all(np.all(np.isfinite(a)) for a in arrays):
        return ValidationResult("FAIL", ["nonfinite_array", *numerical_warnings])
    if not np.all(np.isfinite(reconstruct_final_state(solution))):
        return ValidationResult("FAIL", ["nonfinite_final_state", *numerical_warnings])
    d = compute_fom_diagnostics(solution, config.safe_epsilon)
    metrics = {
        "absolute_residual": d.weighted_residual_norm,
        "relative_residual": d.relative_residual_norm,
        "optimality_error": d.terminal_optimality_error_norm,
        "optimality_relative_error": d.terminal_optimality_relative_error,
        "terminal_error": d.terminal_error_norm,
        "relative_terminal_error": d.relative_terminal_error,
        "max_displacement_error": d.displacement_max_error,
        "displacement_l2_error": d.displacement_l2_error,
        "relative_displacement_l2_error": d.relative_displacement_l2_error,
        "max_velocity_error": d.velocity_max_error,
        "control_energy": d.control_energy,
        "optimal_cost": d.objective_value,
        "zero_control_cost": d.uncontrolled_objective_value,
        "cost_reduction": d.cost_reduction,
        "gramian_min_eigenvalue": d.gramian_min_eigenvalue,
        "gramian_max_eigenvalue": d.gramian_max_eigenvalue,
        "gramian_condition_number": d.gramian_condition_number,
        "system_condition_number": d.system_condition_number,
        "gramian_weighted_symmetry_error": d.gramian_weighted_symmetry_error,
        "gramian_energy_coordinate_symmetry_error": d.gramian_relative_asymmetry,
        "state_spectral_abscissa": d.state_max_real_eigenvalue,
        "state_spectral_radius": d.state_spectral_radius,
        "adjoint_norm": d.adjoint_norm,
    }
    result = classify_metrics(metrics, config, numerical_warnings)
    if solution.gramian_info.convergence_status == "not_converged":
        if result.status == "PASS":
            result.status = "WARNING"
        result.reasons.append("gramian_quadrature_not_converged")
    if solution.gramian_info.propagation_relative_drift > 1e-9:
        if result.status == "PASS":
            result.status = "WARNING"
        result.reasons.append("gramian_propagation_drift")
    if np.any(solution.fields.damping < 0):
        result.status = "FAIL"
        result.reasons.append("negative_damping_outside_campaign")
    return result
