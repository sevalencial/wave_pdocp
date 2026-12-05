"""Elevación de Dirichlet y respuesta afín por exponencial aumentada, en tiempo continuo."""

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import expm

from .operators import build_diffusion_matrix
from .problem import SpatialGrid

# boundary forcing

Array = NDArray[np.float64]


def build_smoothstep_boundary_forcing_coefficients(
    wave_speed_half: Array,
    damping: Array,
    grid: SpatialGrid,
    final_time: float,
    right_boundary_final_value: float,
) -> Array:
    """Return coefficients of the lifted acceleration forcing in powers of t.

    The right trace is ``b * (3 (t/T)^2 - 2 (t/T)^3)`` and the left trace is
    zero. The linear spatial lift is ``x/L``. Each returned row is one full
    first-order state forcing coefficient for ``1, t, t**2, t**3``.
    """
    n, h, length = grid.n, grid.h, grid.length
    if wave_speed_half.shape != (n + 1,):
        raise ValueError("wave_speed_half debe contener N+1 valores en semipuntos")
    if damping.shape != (n,):
        raise ValueError("damping debe contener N valores nodales")
    if not np.all(np.isfinite(wave_speed_half)) or np.any(wave_speed_half <= 0):
        raise ValueError("wave_speed_half debe ser positivo y finito")
    if not np.all(np.isfinite(damping)):
        raise ValueError("damping debe ser finito")
    if not np.isfinite(final_time) or final_time <= 0:
        raise ValueError("final_time debe ser positivo y finito")
    if not np.isfinite(right_boundary_final_value):
        raise ValueError("right_boundary_final_value debe ser finito")

    psi = grid.interior_points / length
    if right_boundary_final_value == 0.0:
        return np.zeros((4, 2 * n), dtype=np.float64)

    diffusion = build_diffusion_matrix(wave_speed_half, grid)
    boundary_load = np.zeros(n, dtype=np.float64)
    boundary_load[-1] = wave_speed_half[-1] ** 2 / h**2
    diffusion_of_lift = diffusion @ psi + boundary_load

    scale = float(right_boundary_final_value)
    displacement_forcing = scale * np.stack(
        [
            -6.0 * psi / final_time**2,
            12.0 * psi / final_time**3 - 6.0 * damping * psi / final_time**2,
            6.0 * damping * psi / final_time**3
            + 3.0 * diffusion_of_lift / final_time**2,
            -2.0 * diffusion_of_lift / final_time**3,
        ]
    )
    zero = np.zeros((4, n), dtype=np.float64)
    return np.concatenate([zero, displacement_forcing], axis=1)


def compute_polynomial_forcing_response(
    state_operator: Array, forcing_coefficients: Array, final_time: float
) -> Array:
    """Integrate ``z' = A z + sum_k f_k t**k`` exactly by augmentation.

    A finite-dimensional matrix exponential of an augmented system is used;
    the FOM dynamics remain continuous in time and are not time-stepped.
    """
    n = state_operator.shape[0]
    if state_operator.shape != (n, n):
        raise ValueError("state_operator debe ser cuadrada")
    if forcing_coefficients.ndim != 2 or forcing_coefficients.shape[1] != n:
        raise ValueError("forcing_coefficients debe tener forma (degree+1, n_state)")
    if not np.all(np.isfinite(state_operator)) or not np.all(
        np.isfinite(forcing_coefficients)
    ):
        raise ValueError("Los operadores y coeficientes deben ser finitos")
    if not np.isfinite(final_time) or final_time <= 0:
        raise ValueError("final_time debe ser positivo y finito")
    if not np.any(forcing_coefficients):
        return np.zeros(n, dtype=np.float64)

    degree = forcing_coefficients.shape[0] - 1
    polynomial_size = degree + 1
    augmented = np.zeros((n + polynomial_size, n + polynomial_size))
    augmented[:n, :n] = state_operator
    augmented[:n, n:] = forcing_coefficients.T
    for power in range(1, polynomial_size):
        augmented[n + power, n + power - 1] = power

    initial_polynomial = np.zeros(polynomial_size)
    initial_polynomial[0] = 1.0
    initial = np.concatenate([np.zeros(n), initial_polynomial])
    return (expm(final_time * augmented) @ initial)[:n]


def build_terminal_boundary_lift(
    grid: SpatialGrid, right_boundary_final_value: float
) -> Array:
    """Return the first-order spatial lift at T; smoothstep has zero T slope."""
    if not np.isfinite(right_boundary_final_value):
        raise ValueError("right_boundary_final_value debe ser finito")
    lift = np.zeros(2 * grid.n, dtype=np.float64)
    lift[: grid.n] = right_boundary_final_value * grid.interior_points / grid.length
    return lift
