"""Backend selection and optional quadrature refinement, outside FOMSolver."""

from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np
from scipy.linalg import cholesky, solve

from ..domain.gramian import GramianConfig
from .gramian import compute_gramian
from .gramian_simpson import compute_gramian_simpson, to_weighted_coordinates
from .gramian_sinc import compute_gramian_sinc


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
