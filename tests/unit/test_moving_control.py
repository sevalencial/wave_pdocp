from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import cholesky, solve_triangular

from wave_pdocp.diagnostics.control_lipschitz import family_lipschitz_bounds
from wave_pdocp.diagnostics.fom import compute_fom_diagnostics
from wave_pdocp.diagnostics.gramian import compare_gramian_solutions
from wave_pdocp.discretization.inner_products import build_Q_h_matrix
from wave_pdocp.domain.control import (
    MovingSmoothActuator,
    smoothstep,
    smoothstep_prime,
    smoothstep_second,
)
from wave_pdocp.domain.gramian import GramianConfig
from wave_pdocp.domain.grid import SpatialGrid
from wave_pdocp.domain.parameter_space import ParameterSpace
from wave_pdocp.domain.parameterization import (
    WaveSpeedAmplitudeFamily,
    evaluate_parameter,
)
from wave_pdocp.fom.reconstruction import reconstruct_control
from wave_pdocp.fom.solver import FOMSolver
from wave_pdocp.io.config import SweepConfig, load_sweep_config

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ACTUATOR = MovingSmoothActuator()


def family(actuator=DEFAULT_ACTUATOR):
    return WaveSpeedAmplitudeFamily(
        ParameterSpace((0.0,), (0.3,)),
        damping=10.0,
        moving_control=actuator,
        initial_displacement=lambda x: np.sin(np.pi * x),
        target_displacement=lambda x: x,
        right_boundary_final_value=1.0,
    )


def test_quintic_c2_values_bounds_and_exact_derivatives():
    x = np.linspace(-1, 2, 1001)
    assert np.all((smoothstep(x) >= 0) & (smoothstep(x) <= 1))
    assert np.max(smoothstep_prime(x)) <= 15 / 8
    np.testing.assert_array_equal(smoothstep([0, 1]), [0, 1])
    np.testing.assert_array_equal(smoothstep_prime([0, 1]), [0, 0])
    np.testing.assert_array_equal(smoothstep_second([0, 1]), [0, 0])
    assert smoothstep_prime(0.5) == 15 / 8
    z = np.linspace(0.01, 0.99, 50)
    np.testing.assert_allclose(smoothstep_prime(z), 30 * z**4 - 60 * z**3 + 30 * z**2)
    np.testing.assert_allclose(smoothstep_second(z), 120 * z**3 - 180 * z**2 + 60 * z)
    # Both polynomial derivatives meet their constant extensions at both ends.
    for endpoint in (0.0, 1.0):
        assert smoothstep_prime(endpoint) == smoothstep_second(endpoint) == 0


@pytest.mark.parametrize(
    "mu,expected", [(0.0, (0.25, 0.65)), (0.2, (0.3, 0.7)), (0.3, (0.325, 0.725))]
)
def test_moving_interval_support_plateau_and_fractional_edges(mu, expected):
    law = MovingSmoothActuator()
    a, b = law.interval(mu)
    np.testing.assert_allclose((a, b), expected)
    x = np.linspace(0, 1, 10001)
    mask = law.mask(x, mu)
    np.testing.assert_array_equal(mask[(x <= a) | (x >= b)], 0.0)
    np.testing.assert_array_equal(mask[(x >= a + 0.05) & (x <= b - 0.05)], 1.0)
    assert np.any((mask > 0) & (mask < 1))
    assert np.all((mask >= 0) & (mask <= 1))


def test_weighted_operator_norm_and_global_lipschitz_including_node_crossings():
    law = MovingSmoothActuator()
    rng = np.random.default_rng(42)
    pairs = [*rng.uniform(0, 0.3, (150, 2)), (0, 0.3), (0.2, 0.2), (0.2, 0.2 + 1e-10)]
    for n in (8, 35, 100):
        grid = SpatialGrid(1.0, n)
        x = grid.interior_points
        crossings = 0.2 + (x - 0.3) / 0.25
        pairs_n = pairs + [
            (v - 1e-9, v + 1e-9) for v in crossings if 1e-8 < v < 0.3 - 1e-8
        ]
        for mu, nu in pairs_n:
            delta = law.mask(x, mu) - law.mask(x, nu)
            # Q velocity block = R = hI: the weighted norm is max|delta|.
            assert np.max(np.abs(delta)) <= law.lipschitz_bound * abs(mu - nu) + 2e-13
        # Direct SVD in weighted coordinates verifies the identity independently.
        C = cholesky(build_Q_h_matrix(grid))
        delta = law.mask(x, 0.0) - law.mask(x, 0.3)
        B = np.vstack([np.zeros((n, n)), np.diag(delta)])
        transformed = C @ B / np.sqrt(grid.h)
        assert np.linalg.norm(transformed, 2) == pytest.approx(np.max(abs(delta)))
    stationary = MovingSmoothActuator(shift_per_unit_mu=0.0)
    assert stationary.lipschitz_bound == 0
    np.testing.assert_array_equal(stationary.mask(x, 0), stationary.mask(x, 0.3))


def test_weighted_adjoint_squared_mask_and_boundary_response_independent_of_control():
    grid = SpatialGrid(1.0, 12)
    solver = FOMSolver(grid, 0.5, 100.0)
    smooth = solver.solve(family()(0.2))
    binary = solver.solve(replace(family()(0.2), control_mask=None))
    mask = smooth.fields.control_mask
    assert np.any((mask > 0) & (mask < 1))
    assert smooth.control_operator.shape == (24, 12)
    np.testing.assert_allclose(
        smooth.control_adjoint, np.hstack([np.zeros((12, 12)), np.diag(mask)])
    )
    expected = np.diag(np.r_[np.zeros(12), mask**2])
    np.testing.assert_allclose(
        smooth.control_operator @ smooth.control_adjoint, expected
    )
    assert not np.allclose(mask**2, mask)
    for name in ("state_operator", "rhs", "affine_response", "boundary_lift_final"):
        np.testing.assert_array_equal(getattr(smooth, name), getattr(binary, name))
    t, u = reconstruct_control(smooth, n_time=5)
    np.testing.assert_array_equal(u[:, mask == 0], 0.0)
    np.testing.assert_allclose(u[-1], -mask * smooth.final_adjoint[12:])
    assert t[-1] == 0.5
    diag = compute_fom_diagnostics(smooth)
    assert diag.relative_residual_norm < 1e-12
    assert diag.terminal_optimality_relative_error < 1e-12
    assert diag.gramian_relative_asymmetry < 1e-10
    assert diag.gramian_min_eigenvalue > -1e-12


@pytest.mark.parametrize("method", ["sinc", "simpson"])
def test_all_backends_accept_fractional_masks(method):
    grid = SpatialGrid(1.0, 8)
    parameter = family()(0.2)
    reference = FOMSolver(grid, 0.3, 100.0).solve(parameter)
    config = GramianConfig.model_validate(
        {
            "method": method,
            "sinc": {"n": 128, "max_n": 512, "convergence_check": False},
            "simpson": {
                "n_subintervals": 1024,
                "max_subintervals": 1024,
                "convergence_check": False,
            },
        }
    )
    solution = FOMSolver(grid, 0.3, 100.0, config).solve(parameter)
    error = compare_gramian_solutions(solution, reference)
    assert error["gramian_relative_operator_error"] < 1e-8
    assert error["adjoint_relative_error_h"] < 1e-8


def test_explicit_finite_mesh_bounds_cover_dynamics_forcing_gramian_and_adjoint():
    grid = SpatialGrid(1.0, 8)
    fam = family()
    a, b = [FOMSolver(grid, 0.5, 100.0).solve(fam(mu)) for mu in (0.1, 0.2)]
    bounds = family_lipschitz_bounds(
        grid,
        0.5,
        100.0,
        (0.0, 0.3),
        MovingSmoothActuator(),
        np.r_[a.fields.initial_displacement, a.fields.initial_velocity],
        np.r_[a.fields.target_displacement, a.fields.target_velocity]
        - a.boundary_lift_final,
    )
    C = cholesky(build_Q_h_matrix(grid))

    def opnorm(matrix):
        return np.linalg.norm(solve_triangular(C.T, (C @ matrix).T, lower=True).T, 2)

    assert opnorm(a.state_operator - b.state_operator) / 0.1 <= bounds["L_A_h"]
    assert opnorm(a.gramian - b.gramian) / 0.1 <= bounds["L_W_h"]
    assert (
        np.linalg.norm(C @ (a.affine_response - b.affine_response)) / 0.1
        <= bounds["L_q_h"]
    )
    assert np.linalg.norm(C @ (a.rhs - b.rhs)) / 0.1 <= bounds["L_rhs_h"]
    assert (
        np.linalg.norm(C @ (a.final_adjoint - b.final_adjoint)) / 0.1 <= bounds["L_P_h"]
    )
    assert opnorm(a.semigroup_T) <= bounds["S_T"]


@pytest.mark.parametrize(
    "options",
    [
        {"transition_width": 0},
        {"transition_width": 0.2},
        {"shift_per_unit_mu": float("inf")},
        {"base_interval": [0.7, 0.3]},
        {"reference_mu": float("nan")},
        {"parameter_component": 1},
        {"parameter_component": True},
        {"shift_per_unit_mu": 10},
        {"shift_per_unit_mu": -10},
        {"base_interval": [0.05, 0.7]},  # touches x=0 at the parameter endpoint
    ],
)
def test_invalid_moving_yaml_rejected_on_whole_parameter_box(options):
    with pytest.raises(ValueError):
        SweepConfig.model_validate(
            {"control": {"mode": "moving_smooth", "moving_smooth": options}}
        )


def test_new_config_and_historical_mask_are_compatible():
    old = load_sweep_config(
        ROOT / "configs/local_control_linear_target_damping10_sinc.yaml"
    )
    new = load_sweep_config(
        ROOT / "configs/local_control_linear_target_damping10_moving_smooth_sinc.yaml"
    )
    assert old.control.mode == "fixed_binary"
    assert new.control.actuator().lipschitz_bound == 18.75
    grid = SpatialGrid(1.0, 100)
    legacy = replace(family(None), control_region=(0.3, 0.7))
    mask = evaluate_parameter(legacy(0.2), grid).control_mask
    tolerance = 8 * np.finfo(float).eps
    np.testing.assert_array_equal(
        mask,
        (
            (grid.interior_points > 0.3 + tolerance)
            & (grid.interior_points < 0.7 - tolerance)
        ).astype(float),
    )
    smooth = evaluate_parameter(family()(0.2), grid).control_mask
    assert not np.array_equal(mask, smooth)
