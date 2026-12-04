"""Analytical finite-mesh bounds and sampled indicators, kept distinct."""

import numpy as np
from scipy.linalg import cholesky

from ..discretization.inner_products import build_Q_h_matrix
from ..fom.reconstruction import reconstruct_final_state
from .gramian import gramian_difference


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
