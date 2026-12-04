"""Shared weighted coordinates and input validation for Gramian quadratures."""

import numpy as np
from scipy.linalg import cholesky, solve_triangular


def validate_gramian_inputs(A, B, Q, R, final_time):
    if not np.isfinite(final_time) or final_time <= 0:
        raise ValueError("final_time debe ser positivo y finito")
    arrays = []
    for name, raw in zip(("A", "B", "Q", "R"), (A, B, Q, R), strict=True):
        if np.iscomplexobj(raw):
            raise ValueError(f"{name} debe ser real")
        value = np.asarray(raw, dtype=float)
        if value.ndim != 2 or not np.all(np.isfinite(value)):
            raise ValueError(f"{name} debe ser una matriz finita")
        arrays.append(value)
    A, B, Q, R = arrays
    n = A.shape[0]
    if n == 0 or A.shape != (n, n) or B.shape[0] != n or B.shape[1] == 0:
        raise ValueError("Dimensiones incompatibles de A y B")
    if Q.shape != (n, n) or R.shape != (B.shape[1], B.shape[1]):
        raise ValueError("Dimensiones incompatibles de Q o R")
    for name, metric in (("Q", Q), ("R", R)):
        if not np.allclose(metric, metric.T, rtol=1e-12, atol=1e-14):
            raise ValueError(f"{name} debe ser simétrica definida positiva")
    try:
        C, L = cholesky(Q), cholesky(R, lower=True)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Q y R deben ser definidas positivas") from exc
    return A, B, Q, R, C, L


def from_weighted_coordinates(matrix, C):
    """C^{-1} matrix C, using a triangular solve, never an inverse."""
    return solve_triangular(C, matrix @ C)


def to_weighted_coordinates(matrix, C):
    """C matrix C^{-1}, using a right triangular solve."""
    return solve_triangular(C.T, (C @ matrix).T, lower=True).T


def weighted_control_factor(B, C, L):
    factor = C @ solve_triangular(L, B.T, lower=True).T
    return factor[:, np.any(factor != 0, axis=0)]
