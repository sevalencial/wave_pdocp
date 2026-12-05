"""Cuadratura Simpson de la integral del Gramiano; la dinámica del FOM sigue en tiempo continuo."""

import numpy as np
from scipy.linalg import expm, solve, solve_triangular

from .operators import (
    from_weighted_coordinates,
    to_weighted_coordinates,
    validate_gramian_inputs,
)

# gramian simpson


def validate_simpson_inputs(A, B, Q, R, final_time, n_subintervals):
    if (
        isinstance(n_subintervals, (bool, np.bool_))
        or not isinstance(n_subintervals, (int, np.integer))
        or n_subintervals < 2
        or n_subintervals % 2
    ):
        raise ValueError("n_subintervals debe ser un entero par >= 2")
    return validate_gramian_inputs(A, B, Q, R, final_time)


def simpson_weight(j, n_subintervals):
    return 1 if j in (0, n_subintervals) else 4 if j % 2 else 2


def compute_gramian_simpson_direct(A, B, Q, R, final_time, n_subintervals):
    """Independent small-problem reference: exponentials at every node."""
    A, B, Q, R, _, _ = validate_simpson_inputs(A, B, Q, R, final_time, n_subintervals)
    A_adj, B_adj = solve(Q, A.T @ Q), solve(R, B.T @ Q)
    gramian = np.zeros_like(A)
    delta = final_time / n_subintervals
    for j in range(n_subintervals + 1):
        time = j * delta
        gramian += simpson_weight(j, n_subintervals) * (
            expm(time * A) @ B @ B_adj @ expm(time * A_adj)
        )
    gramian *= delta / 3
    if not np.all(np.isfinite(gramian)):
        raise FloatingPointError("Gramiano Simpson directo no finito")
    return gramian


def compute_gramian_simpson(
    A, B, Q, R, final_time, n_subintervals, *, return_drift=False
):
    """Accumulate positive weighted outer products with one propagation expm.

    R=L L.T, Q=C.T C. X0=C B L^{-T}; Xj=(C exp(dt A) C^{-1})^j X0.
    Only Xj and the Gramian accumulator are retained. The endpoint is also
    evaluated independently to monitor drift of repeated propagation.
    """
    A, B, _, _, C, L = validate_simpson_inputs(A, B, Q, R, final_time, n_subintervals)
    delta = final_time / n_subintervals
    X0 = C @ solve_triangular(L, B.T, lower=True).T
    # Removing exactly zero factor columns preserves X R^{-1} X.T for any SPD R.
    X0 = X0[:, np.any(X0 != 0, axis=0)]
    step = to_weighted_coordinates(expm(delta * A), C)
    X = X0.copy()
    weighted = np.zeros_like(A)
    for j in range(n_subintervals + 1):
        weighted += simpson_weight(j, n_subintervals) * (X @ X.T)
        if j < n_subintervals:
            X = step @ X
    weighted *= delta / 3
    gramian = from_weighted_coordinates(weighted, C)
    endpoint = to_weighted_coordinates(expm(final_time * A), C) @ X0
    drift = float(np.linalg.norm(X - endpoint) / (np.linalg.norm(endpoint) + 1e-15))
    if not np.all(np.isfinite(gramian)) or not np.isfinite(drift):
        raise FloatingPointError("Gramiano Simpson o propagación no finitos")
    return (gramian, drift) if return_drift else gramian
