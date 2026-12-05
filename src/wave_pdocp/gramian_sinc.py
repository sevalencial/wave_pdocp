"""Cuadratura Sinc del Gramiano continuo: nodos logísticos y suma de factores ponderados positivos."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm
from scipy.sparse.linalg import expm_multiply
from scipy.special import expit

from .operators import (
    from_weighted_coordinates,
    to_weighted_coordinates,
    validate_gramian_inputs,
    weighted_control_factor,
)

# gramian sinc


@dataclass(frozen=True)
class SincRule:
    indices: np.ndarray
    nodes: np.ndarray
    weights: np.ndarray
    sigma: float
    rounded_left_nodes: int
    rounded_right_nodes: int
    zero_weights: int


def sinc_rule(final_time, n, strip_half_width=np.pi / 2):
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("n debe ser un entero >= 1")
    if not np.isfinite(final_time) or final_time <= 0:
        raise ValueError("final_time debe ser positivo y finito")
    if not np.isfinite(strip_half_width) or not 0 < strip_half_width < np.pi:
        raise ValueError("strip_half_width debe satisfacer 0 < d_strip < pi")
    sigma = float(np.sqrt(2 * np.pi * strip_half_width / n))
    indices = np.arange(-n, n + 2, dtype=np.int64)
    s = indices * sigma
    nodes = final_time * expit(s)
    # exp(-|s|)/(1+exp(-|s|))^2 retains right-tail weights even if expit(s)=1.
    tail = np.exp(-np.abs(s))
    weights = (sigma * final_time) * tail / (1 + tail) ** 2
    if not np.all(np.isfinite(nodes)) or not np.all(np.isfinite(weights)):
        raise FloatingPointError("Nodos o pesos Sinc no finitos")
    return SincRule(
        indices,
        nodes,
        weights,
        sigma,
        int(np.count_nonzero(nodes == 0)),
        int(np.count_nonzero(nodes == final_time)),
        int(np.count_nonzero(weights == 0)),
    )


def compute_gramian_sinc(
    A,
    B,
    Q,
    R,
    final_time,
    n,
    strip_half_width=np.pi / 2,
    *,
    exponential_action="expm",
    return_diagnostics=False,
):
    """Positive weighted factor sum; each distinct nonuniform node is evaluated.

    R=L L.T and Q=C.T C. The accumulator is sum w_k X_k X_k.T,
    X_k=exp(t_k C A C^{-1}) C B L^{-T}. No time-stepping is used.
    Coincident floating-point nodes share an exponential; all weights remain
    included and endpoint/underflow counts are recorded.
    """
    rule = sinc_rule(final_time, n, strip_half_width)
    A, B, _, _, C, L = validate_gramian_inputs(A, B, Q, R, final_time)
    if exponential_action not in ("expm", "expm_multiply"):
        raise ValueError(f"Acción exponencial Sinc desconocida: {exponential_action}")
    generator = to_weighted_coordinates(A, C)
    factor = weighted_control_factor(B, C, L)
    nodes, inverse = np.unique(rule.nodes, return_inverse=True)
    weights = np.zeros(len(nodes))
    np.add.at(weights, inverse, rule.weights)
    weighted = np.zeros_like(A)
    evaluations = 0
    for time, weight in zip(nodes, weights, strict=True):
        if weight == 0 or factor.shape[1] == 0:
            continue
        if time == 0:
            action = factor
        elif exponential_action == "expm":
            action = expm(time * generator) @ factor
            evaluations += 1
        else:
            action = expm_multiply(
                time * generator, factor, traceA=time * np.trace(generator)
            )
            evaluations += 1
        if not np.all(np.isfinite(action)):
            raise FloatingPointError("Acción exponencial Sinc no finita")
        weighted += weight * (action @ action.T)
    matrix = from_weighted_coordinates(weighted, C)
    if not np.all(np.isfinite(matrix)):
        raise FloatingPointError("Gramiano Sinc no finito")
    diagnostics = {
        "sinc_n": int(n),
        "sinc_node_count": 2 * int(n) + 2,
        "sinc_strip_half_width": float(strip_half_width),
        "sinc_sigma": rule.sigma,
        "sinc_exponential_action": exponential_action,
        "sinc_exponential_evaluations": evaluations,
        "sinc_rounded_left_nodes": rule.rounded_left_nodes,
        "sinc_rounded_right_nodes": rule.rounded_right_nodes,
        "sinc_zero_weights": rule.zero_weights,
    }
    return (matrix, diagnostics) if return_diagnostics else matrix
