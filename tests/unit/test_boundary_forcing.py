import numpy as np
from scipy.integrate import quad_vec
from scipy.linalg import expm

from wave_pdocp.domain.grid import SpatialGrid
from wave_pdocp.domain.parameters import WaveParameter
from wave_pdocp.fom.reconstruction import reconstruct_final_state
from wave_pdocp.fom.solver import FOMSolver
from wave_pdocp.operators.boundary_forcing import (
    build_smoothstep_boundary_forcing_coefficients,
    compute_polynomial_forcing_response,
)


def test_smoothstep_lift_coefficients_for_constant_speed_and_zero_damping():
    grid = SpatialGrid(1.0, 8)
    final_time = 2.0
    psi = grid.interior_points / grid.length
    coefficients = build_smoothstep_boundary_forcing_coefficients(
        np.ones(grid.n + 1),
        np.zeros(grid.n),
        grid,
        final_time,
        1.0,
    )

    np.testing.assert_array_equal(coefficients[:, : grid.n], 0.0)
    np.testing.assert_allclose(
        coefficients[0, grid.n :], -6.0 * psi / final_time**2
    )
    np.testing.assert_allclose(
        coefficients[1, grid.n :], 12.0 * psi / final_time**3
    )
    np.testing.assert_allclose(coefficients[2:, grid.n :], 0.0, atol=2e-14)


def test_polynomial_forcing_response_integrates_exactly_when_A_is_zero():
    coefficients = np.array([[1.0, -2.0], [0.5, 1.0], [-1.0, 0.25]])
    final_time = 0.7
    response = compute_polynomial_forcing_response(
        np.zeros((2, 2)), coefficients, final_time
    )
    powers = np.array(
        [final_time ** (k + 1) / (k + 1) for k in range(coefficients.shape[0])]
    )
    np.testing.assert_allclose(response, powers @ coefficients)


def test_polynomial_forcing_response_matches_independent_convolution_integral():
    state_operator = np.array([[-0.2, 1.0], [-2.0, -0.1]])
    coefficients = np.array([[0.2, -0.4], [0.5, 0.3], [-0.1, 0.2]])
    final_time = 0.6

    def integrand(time):
        forcing = sum(
            coefficient * time**power
            for power, coefficient in enumerate(coefficients)
        )
        return expm((final_time - time) * state_operator) @ forcing

    reference, _ = quad_vec(integrand, 0.0, final_time, epsabs=1e-12, epsrel=1e-12)
    response = compute_polynomial_forcing_response(
        state_operator, coefficients, final_time
    )
    np.testing.assert_allclose(response, reference, rtol=1e-11, atol=1e-12)


def test_solver_includes_smooth_boundary_ramp_in_terminal_rhs_and_state():
    grid = SpatialGrid(1.0, 12)
    mu = WaveParameter(
        wave_speed=lambda x: 1.0 + 0.1 * np.sin(2 * np.pi * x),
        damping=0.1,
        initial_displacement=lambda x: np.sin(np.pi * x),
        target_displacement=lambda x: x,
        right_boundary_final_value=1.0,
    )
    solution = FOMSolver(grid, final_time=2.0, beta=10.0).solve(mu)

    np.testing.assert_allclose(
        solution.boundary_lift_final[: grid.n], grid.interior_points
    )
    np.testing.assert_array_equal(solution.boundary_lift_final[grid.n :], 0.0)
    assert np.linalg.norm(solution.affine_response) > 0.0
    np.testing.assert_allclose(
        solution.rhs,
        solution.beta
        * (
            solution.semigroup_T
            @ np.concatenate(
                [solution.fields.initial_displacement, solution.fields.initial_velocity]
            )
            + solution.affine_response
            - (
                np.concatenate(
                    [solution.fields.target_displacement, solution.fields.target_velocity]
                )
                - solution.boundary_lift_final
            )
        ),
        atol=1e-12,
    )
    assert np.linalg.norm(solution.residual) < 1e-9
    assert np.all(np.isfinite(reconstruct_final_state(solution)))
