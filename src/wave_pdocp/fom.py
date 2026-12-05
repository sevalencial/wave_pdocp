"""FOM de ondas: ensamblar, calcular W, resolver P_T y reconstruir control/estado. Sin pasos de tiempo."""

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import expm, solve

from .boundary import (
    build_smoothstep_boundary_forcing_coefficients,
    build_terminal_boundary_lift,
    compute_polynomial_forcing_response,
)
from .gramian import GramianConfig, GramianInfo, assemble_gramian
from .operators import assemble_operators
from .problem import ParameterFields, SpatialGrid, WaveParameter, evaluate_parameter

# solution

Array = NDArray[np.float64]


@dataclass(frozen=True)
class FOMSystem:
    """Datos físicos ensamblados, sin calcular ningún Gramiano.

    Estado [y,v] de 2N entradas y B de forma (2N,N). A y Q son (2N,2N),
    R es (N,N). q(T) y ell(T) se conservan por separado. Esta estructura
    permite comprobar por Lyapunov sin resolver antes otro backend.
    """

    grid: SpatialGrid
    fields: ParameterFields
    final_time: float
    beta: float
    rhs: Array
    state_operator: Array
    control_operator: Array
    state_adjoint: Array
    control_adjoint: Array
    semigroup_T: Array
    affine_response: Array
    boundary_lift_final: Array
    right_boundary_final_value: float
    state_metric: Array
    control_metric: Array


@dataclass(frozen=True)
class FOMSolution(FOMSystem):
    """Sistema físico y solución: P_T de 2N entradas y W de forma (2N,2N)."""

    final_adjoint: Array
    gramian: Array
    residual: Array
    weighted_residual_norm: float
    gramian_info: GramianInfo = field(default_factory=GramianInfo)


# solver


class FOMSolver:
    """Resuelve (I + beta W) P_T = beta (S_T Y0 + q - (YT - ell))."""

    def __init__(
        self,
        grid: SpatialGrid,
        final_time: float,
        beta: float,
        gramian: GramianConfig | None = None,
    ) -> None:
        if final_time <= 0:
            raise ValueError("tiempo final debe ser positivo")

        if beta <= 0:
            raise ValueError("beta debe ser positivo")

        self.grid = grid
        self.final_time = final_time
        self.beta = beta
        self.gramian_config = gramian or GramianConfig()

    def assemble(self, mu: WaveParameter) -> FOMSystem:
        """Construye dinámica y RHS afín; no ejecuta Sinc, Simpson ni Van Loan."""
        # 1. Campos nodales/semipuntos y operadores en las métricas fijas.
        fields = evaluate_parameter(mu, self.grid)
        A, B, Q_h, R_h, A_adj, B_adj = assemble_operators(fields, self.grid)

        # 2. Evolución libre y respuesta exacta del forzamiento de frontera.
        S_T = expm(A * self.final_time)

        forcing_coefficients = build_smoothstep_boundary_forcing_coefficients(
            fields.wave_speed_half,
            fields.damping,
            self.grid,
            self.final_time,
            mu.right_boundary_final_value,
        )
        affine_response = compute_polynomial_forcing_response(
            A, forcing_coefficients, self.final_time
        )
        boundary_lift_final = build_terminal_boundary_lift(
            self.grid, mu.right_boundary_final_value
        )

        # 3. El target ya está en tiempo final: no se propaga con S_T.
        Y0 = np.concatenate([fields.initial_displacement, fields.initial_velocity])

        YT = np.concatenate([fields.target_displacement, fields.target_velocity])
        target_homogeneous = YT - boundary_lift_final

        rhs = self.beta * (S_T @ Y0 + affine_response - target_homogeneous)

        return FOMSystem(
            grid=self.grid,
            fields=fields,
            final_time=self.final_time,
            beta=self.beta,
            rhs=rhs,
            state_operator=A,
            control_operator=B,
            state_adjoint=A_adj,
            control_adjoint=B_adj,
            semigroup_T=S_T,
            affine_response=affine_response,
            boundary_lift_final=boundary_lift_final,
            right_boundary_final_value=mu.right_boundary_final_value,
            state_metric=Q_h,
            control_metric=R_h,
        )

    def solve(self, mu: WaveParameter) -> FOMSolution:
        physical = self.assemble(mu)
        # 4. Integral del Gramiano en tiempo continuo, por el método del YAML.
        W, gramian_info = assemble_gramian(
            physical.state_operator,
            physical.control_operator,
            physical.state_adjoint,
            physical.control_adjoint,
            physical.state_metric,
            physical.control_metric,
            self.final_time,
            self.gramian_config,
            beta=self.beta,
            rhs=physical.rhs,
        )
        # 5. (I + beta W) P_T = b: resolver sin formar una inversa explícita.
        system = np.eye(2 * self.grid.n) + self.beta * W
        P_T = solve(system, physical.rhs)
        residual = system @ P_T - physical.rhs
        residual_norm = float(np.sqrt(residual.T @ physical.state_metric @ residual))
        return FOMSolution(
            **vars(physical),
            final_adjoint=P_T,
            gramian=W,
            residual=residual,
            weighted_residual_norm=residual_norm,
            gramian_info=gramian_info,
        )


# reconstruction


def reconstruct_control(
    solution: FOMSolution, n_time: int = 200
) -> tuple[Array, Array]:
    """Muestrea u(t) = -B† exp((T-t) A†) P_T solo para visualización.

    Devuelve tiempos (n_time,) y control (n_time,N). n_time no modifica
    el FOM ni W: estas muestras no constituyen integración temporal.
    """
    if not isinstance(n_time, (int, np.integer)) or n_time < 2:
        raise ValueError("n_time debe ser un entero mayor o igual a 2")
    t = np.linspace(0.0, solution.final_time, n_time)
    control = np.empty((n_time, solution.control_adjoint.shape[0]))
    for i, ti in enumerate(t):
        adjoint = expm((solution.final_time - ti) * solution.state_adjoint)
        control[i] = -solution.control_adjoint @ (adjoint @ solution.final_adjoint)
    return t, control


def reconstruct_final_state(solution: FOMSolution) -> Array:
    """Reconstruct the physical final state, including an affine boundary lift."""
    fields = solution.fields
    initial = np.concatenate([fields.initial_displacement, fields.initial_velocity])
    return (
        solution.semigroup_T @ initial
        + solution.affine_response
        - solution.gramian @ solution.final_adjoint
        + solution.boundary_lift_final
    )
