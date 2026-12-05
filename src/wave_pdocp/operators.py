"""Operadores espaciales conservativos, métricas Q/R y adjuntos ponderados. Funciones matemáticas sin estado."""

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import cholesky, solve, solve_triangular

from .problem import ParameterFields, SpatialGrid

# inner products

Array = NDArray[np.float64]


def build_K_h_matrix(grid: SpatialGrid) -> Array:
    n = grid.n
    h = grid.h
    K = np.zeros((n, n))

    np.fill_diagonal(K, 2.0)
    k = np.arange(n - 1)
    K[k, k + 1] = -1.0
    K[k + 1, k] = -1.0

    return K / h


def build_Q_h_matrix(grid: SpatialGrid) -> Array:
    n = grid.n
    h = grid.h

    K = build_K_h_matrix(grid)
    M = h * np.eye(n)

    Q = np.block([[K, np.zeros((n, n))], [np.zeros((n, n)), M]])
    return Q


def build_R_h_matrix(grid: SpatialGrid) -> Array:
    return grid.h * np.eye(grid.n)


# finite differences


def build_diffusion_matrix(wave_speed_half: Array, grid: SpatialGrid) -> Array:
    """Conservative Dirichlet operator using c at the N+1 half-grid points."""
    n = grid.n
    h = grid.h

    if wave_speed_half.shape != (n + 1,):
        raise ValueError("wave_speed_half debe contener N+1 valores en semipuntos")

    a_half = wave_speed_half**2
    L = np.zeros((n, n))

    for k in range(n):
        a_left = a_half[k]
        a_right = a_half[k + 1]
        L[k, k] = -(a_left + a_right) / h**2

        if k > 0:
            L[k, k - 1] = a_left / h**2

        if k < n - 1:
            L[k, k + 1] = a_right / h**2
    return L


def build_damping_matrix(damping: Array, grid: SpatialGrid) -> Array:
    if damping.shape != (grid.n,):
        raise ValueError("damping debe contener N valores nodales")
    return np.diag(damping)


def build_control_matrix(control: Array, grid: SpatialGrid) -> Array:
    if control.shape != (grid.n,):
        raise ValueError("control debe contener N valores nodales")
    return np.diag(control)


# assembly


def build_state_operator(L: Array, D: Array) -> Array:

    n = L.shape[0]

    zero = np.zeros((n, n))
    identity = np.eye(n)

    A = np.block([[zero, identity], [L, -D]])
    return A


def build_control_operator(C: Array) -> Array:
    n = C.shape[0]
    zero = np.zeros((n, n))

    return np.vstack([zero, C])


# adjoints


def A_adjoint(A: Array, Q: Array) -> Array:
    return solve(Q, A.T @ Q, assume_a="pos")


def B_adjoint(B: Array, Q: Array, R: Array) -> Array:
    return solve(R, B.T @ Q, assume_a="pos")


def assemble_operators(fields: ParameterFields, grid: SpatialGrid):
    """Devuelve A, B, Q, R, A_dagger y B_dagger en ese orden.

    Estado [y, v] de tamaño 2N; control de tamaño N. La difusión utiliza
    c(x_half)^2 y la máscara C puede ser fraccionaria: BB_dagger usa C^2.
    Se conserva el orden de ensamblaje del FOM original.
    """
    L = build_diffusion_matrix(fields.wave_speed_half, grid)
    D = build_damping_matrix(fields.damping, grid)
    C = build_control_matrix(fields.control_mask, grid)
    A = build_state_operator(L, D)
    B = build_control_operator(C)
    Q = build_Q_h_matrix(grid)
    R = build_R_h_matrix(grid)
    return A, B, Q, R, A_adjoint(A, Q), B_adjoint(B, Q, R)


# gramian utils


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
