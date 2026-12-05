"""Opciones y ensamblaje del Gramiano. Sinc, Simpson y Van Loan conservan sus convenciones y refinamientos."""

from dataclasses import asdict, dataclass
from math import pi
from time import perf_counter
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator
from scipy.linalg import cholesky, expm, solve

from .gramian_simpson import compute_gramian_simpson
from .gramian_sinc import compute_gramian_sinc
from .operators import to_weighted_coordinates

# gramian


class SimpsonConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    n_subintervals: int = Field(default=320, strict=True, ge=2)
    convergence_check: bool = True
    convergence_rtol: float = Field(default=1e-8, gt=0)
    max_subintervals: int = Field(default=2560, strict=True, ge=2)

    @model_validator(mode="after")
    def valid_sizes(self):
        if self.n_subintervals % 2 or self.max_subintervals % 2:
            raise ValueError("Los subintervalos de Simpson deben ser pares")
        if self.max_subintervals < self.n_subintervals:
            raise ValueError("max_subintervals debe ser >= n_subintervals")
        return self


class SincConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    n: int = Field(default=32, strict=True, ge=1)
    strip_half_width: float = Field(default=pi / 2, gt=0, lt=pi)
    convergence_check: bool = True
    refinement_factors: tuple[StrictInt, ...] = (1, 2, 4)
    gramian_rtol: float = Field(default=1e-8, gt=0)
    adjoint_rtol: float = Field(default=1e-8, gt=0)
    max_n: int = Field(default=512, strict=True, ge=1)
    exponential_action: Literal["expm", "expm_multiply"] = "expm"

    @model_validator(mode="after")
    def valid_refinements(self):
        factors = self.refinement_factors
        if (
            len(factors) < 2
            or factors[0] != 1
            or tuple(sorted(set(factors))) != factors
            or any(factor < 1 for factor in factors)
        ):
            raise ValueError("refinement_factors debe comenzar en 1 y ser creciente")
        if self.max_n < self.n:
            raise ValueError("max_n debe ser >= n")
        return self


class GramianConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    method: Literal["van_loan", "simpson", "sinc"] = "van_loan"
    simpson: SimpsonConfig = Field(default_factory=SimpsonConfig)
    sinc: SincConfig = Field(default_factory=SincConfig)


# gramian

Array = NDArray[np.float64]


def compute_gramian(
    A: Array,
    B: Array,
    A_adj: Array,
    B_adj: Array,
    final_time: float,
    *,
    method: str = "van_loan",
    Q: Array | None = None,
    R: Array | None = None,
    n_subintervals: int = 320,
    sinc_n: int = 32,
    strip_half_width: float = np.pi / 2,
    exponential_action: str = "expm",
) -> Array:
    """Backward-compatible matrix API; Van Loan remains the default."""
    if method == "sinc":
        from .gramian_sinc import compute_gramian_sinc

        if Q is None or R is None:
            raise ValueError("Sinc requiere los productos internos Q y R")
        return compute_gramian_sinc(
            A,
            B,
            Q,
            R,
            final_time,
            sinc_n,
            strip_half_width,
            exponential_action=exponential_action,
        )
    if method == "simpson":
        from .gramian_simpson import compute_gramian_simpson

        if Q is None or R is None:
            raise ValueError("Simpson requiere los productos internos Q y R")
        return compute_gramian_simpson(A, B, Q, R, final_time, n_subintervals)
    if method != "van_loan":
        raise ValueError(f"Método de Gramiano desconocido: {method}")
    return compute_gramian_van_loan(A, B, A_adj, B_adj, final_time)


def compute_gramian_van_loan(
    A: Array, B: Array, A_adj: Array, B_adj: Array, final_time: float
) -> Array:
    n_state = A.shape[0]

    G = B @ B_adj
    zero = np.zeros_like(A)

    block_matrix = np.block([[A, G], [zero, -A_adj]])

    E = expm(final_time * block_matrix)

    upper_right = E[:n_state, n_state:]
    exp_adj = expm(final_time * A_adj)

    W = upper_right @ exp_adj

    return W


# gramian assembly


@dataclass(frozen=True)
class GramianInfo:
    method: str = "van_loan"
    requested_subintervals: int = 0
    effective_subintervals: int = 0
    delta_t_q: float = 0.0
    convergence_check: bool = False
    convergence_rtol: float = 0.0
    convergence_status: str = "not_applicable"
    relative_refinement_error: float | None = None
    propagation_relative_drift: float = 0.0
    assembly_seconds: float = 0.0
    sinc_n: int = 0
    sinc_node_count: int = 0
    sinc_strip_half_width: float = 0.0
    sinc_sigma: float = 0.0
    sinc_exponential_action: str = ""
    sinc_exponential_evaluations: int = 0
    sinc_total_exponential_evaluations: int = 0
    sinc_rounded_left_nodes: int = 0
    sinc_rounded_right_nodes: int = 0
    sinc_zero_weights: int = 0
    sinc_refinement_ns: str = ""
    sinc_max_n: int = 0
    adjoint_rtol: float = 0.0
    relative_refinement_adjoint_error: float | None = None

    def as_record(self):
        return {f"gramian_{key}": value for key, value in asdict(self).items()}


def assemble_gramian(
    A,
    B,
    A_adj,
    B_adj,
    Q,
    R,
    final_time,
    config: GramianConfig,
    *,
    beta=None,
    rhs=None,
):
    started = perf_counter()
    if config.method == "van_loan":
        matrix = compute_gramian(A, B, A_adj, B_adj, final_time)
        return matrix, GramianInfo(assembly_seconds=perf_counter() - started)
    if config.method == "sinc":
        return _assemble_sinc(A, B, Q, R, final_time, config.sinc, beta, rhs, started)
    if config.method != "simpson":
        raise ValueError(f"Método de Gramiano desconocido: {config.method}")
    options = config.simpson
    n = options.n_subintervals
    matrix, drift = compute_gramian_simpson(
        A, B, Q, R, final_time, n, return_drift=True
    )
    error = None
    status = "not_checked"
    if options.convergence_check:
        status = "not_converged"
        C = cholesky(Q)
        while 2 * n <= options.max_subintervals:
            fine, fine_drift = compute_gramian_simpson(
                A, B, Q, R, final_time, 2 * n, return_drift=True
            )
            difference = to_weighted_coordinates(fine - matrix, C)
            scale = np.linalg.norm(to_weighted_coordinates(fine, C), ord=2)
            error = float(np.linalg.norm(difference, ord=2) / (scale + 1e-15))
            n, matrix, drift = 2 * n, fine, max(drift, fine_drift)
            if error <= options.convergence_rtol:
                status = "converged"
                break
    return matrix, GramianInfo(
        method="simpson",
        requested_subintervals=options.n_subintervals,
        effective_subintervals=n,
        delta_t_q=final_time / n,
        convergence_check=options.convergence_check,
        convergence_rtol=options.convergence_rtol,
        convergence_status=status,
        relative_refinement_error=error,
        propagation_relative_drift=drift,
        assembly_seconds=perf_counter() - started,
    )


def _assemble_sinc(A, B, Q, R, final_time, options, beta, rhs, started):
    """Fixed n, diagnostic refinements only; the returned matrix is always W_n."""
    if options.convergence_check and (
        beta is None
        or not np.isfinite(beta)
        or beta <= 0
        or rhs is None
        or np.shape(rhs) != (A.shape[0],)
        or not np.all(np.isfinite(rhs))
    ):
        raise ValueError("El chequeo Sinc del adjunto requiere beta y rhs válidos")
    matrix, details = compute_gramian_sinc(
        A,
        B,
        Q,
        R,
        final_time,
        options.n,
        options.strip_half_width,
        exponential_action=options.exponential_action,
        return_diagnostics=True,
    )
    checked = [options.n]
    total = details["sinc_exponential_evaluations"]
    error_w = error_p = None
    status = "not_checked"
    if options.convergence_check:
        C = cholesky(Q)
        identity = np.eye(A.shape[0])
        p = solve(identity + beta * matrix, rhs)
        errors_w, errors_p = [], []
        for factor in options.refinement_factors[1:]:
            n = options.n * factor
            if n > options.max_n:
                break
            fine, fine_details = compute_gramian_sinc(
                A,
                B,
                Q,
                R,
                final_time,
                n,
                options.strip_half_width,
                exponential_action=options.exponential_action,
                return_diagnostics=True,
            )
            p_fine = solve(identity + beta * fine, rhs)
            errors_w.append(
                float(
                    np.linalg.norm(to_weighted_coordinates(matrix - fine, C), ord=2)
                    / (np.linalg.norm(to_weighted_coordinates(fine, C), ord=2) + 1e-15)
                )
            )
            errors_p.append(
                float(
                    np.linalg.norm(C @ (p - p_fine))
                    / (np.linalg.norm(C @ p_fine) + 1e-15)
                )
            )
            total += fine_details["sinc_exponential_evaluations"]
            checked.append(n)
        error_w = max(errors_w) if errors_w else None
        error_p = max(errors_p) if errors_p else None
        converged = (
            len(checked) == len(options.refinement_factors)
            and error_w is not None
            and error_w <= options.gramian_rtol
            and error_p is not None
            and error_p <= options.adjoint_rtol
        )
        status = "converged" if converged else "not_converged"
    return matrix, GramianInfo(
        method="sinc",
        convergence_check=options.convergence_check,
        convergence_rtol=options.gramian_rtol,
        convergence_status=status,
        relative_refinement_error=error_w,
        relative_refinement_adjoint_error=error_p,
        adjoint_rtol=options.adjoint_rtol,
        sinc_refinement_ns=";".join(map(str, checked)),
        sinc_total_exponential_evaluations=total,
        sinc_max_n=options.max_n,
        assembly_seconds=perf_counter() - started,
        **details,
    )
