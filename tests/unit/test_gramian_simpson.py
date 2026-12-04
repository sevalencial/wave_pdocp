import numpy as np
import pytest
from scipy.linalg import cholesky

from wave_pdocp.diagnostics.gramian import gramian_difference
from wave_pdocp.domain.gramian import GramianConfig
from wave_pdocp.operators.adjoints import A_adjoint, B_adjoint
from wave_pdocp.operators.gramian import compute_gramian
from wave_pdocp.operators.gramian_assembly import assemble_gramian
from wave_pdocp.operators.gramian_simpson import (
    compute_gramian_simpson,
    compute_gramian_simpson_direct,
    to_weighted_coordinates,
)


def weighted_example():
    A = np.array([[-0.3, 1.2], [-1.1, -0.4]])
    B = np.array([[0.2, 0.1], [1.0, -0.3]])
    Q = np.array([[2.0, 0.5], [0.5, 1.3]])
    R = np.array([[1.7, -0.2], [-0.2, 0.8]])
    return A, B, Q, R


def test_zero_generator_is_exact_with_nontrivial_metrics():
    A, B, Q, R = weighted_example()
    A[:] = 0
    expected = 1.7 * B @ np.linalg.solve(R, B.T @ Q)
    actual = compute_gramian_simpson(A, B, Q, R, 1.7, 10)
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-14)


def test_scalar_exponential_has_fourth_order_quadrature_error():
    A = np.array([[-0.7]])
    unit = np.ones((1, 1))
    expected = -np.expm1(-1.4 * 1.3) / 1.4
    errors = [
        abs(compute_gramian_simpson(A, unit, unit, unit, 1.3, m)[0, 0] - expected)
        for m in (4, 8, 16, 32)
    ]
    orders = np.log2(np.array(errors[:-1]) / errors[1:])
    assert np.all((orders > 3.9) & (orders < 4.1))


def test_zero_control_for_both_backends():
    A, B, Q, R = weighted_example()
    B[:] = 0
    for method in ("van_loan", "simpson"):
        actual = compute_gramian(
            A,
            B,
            A_adjoint(A, Q),
            B_adjoint(B, Q, R),
            0.7,
            method=method,
            Q=Q,
            R=R,
            n_subintervals=20,
        )
        np.testing.assert_array_equal(actual, np.zeros_like(A))


def test_weighted_symmetry_positivity_and_direct_reference():
    A, B, Q, R = weighted_example()
    optimized, drift = compute_gramian_simpson(A, B, Q, R, 0.9, 80, return_drift=True)
    direct = compute_gramian_simpson_direct(A, B, Q, R, 0.9, 80)
    np.testing.assert_allclose(optimized, direct, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(Q @ optimized, optimized.T @ Q, atol=1e-12)
    weighted = to_weighted_coordinates(optimized, cholesky(Q))
    assert np.linalg.eigvalsh(weighted).min() > 0
    assert drift < 1e-12
    assert not np.allclose(optimized, optimized.T)
    reference = compute_gramian(A, B, A_adjoint(A, Q), B_adjoint(B, Q, R), 0.9)
    assert (
        gramian_difference(optimized, reference, Q)["gramian_relative_operator_error"]
        < 1e-8
    )


@pytest.mark.parametrize("m", [-2, 0, 1, 3, 2.5, True])
def test_invalid_quadrature_size_is_rejected(m):
    with pytest.raises(ValueError, match="entero par"):
        compute_gramian_simpson(*weighted_example(), 1.0, m)


@pytest.mark.parametrize("time", [0, -1, np.inf, np.nan])
def test_invalid_final_time_is_rejected(time):
    with pytest.raises(ValueError, match="final_time"):
        compute_gramian_simpson(*weighted_example(), time, 4)


@pytest.mark.parametrize(
    "index, value",
    [
        (0, np.ones((2, 3))),
        (1, np.ones((3, 1))),
        (2, np.eye(3)),
        (3, np.eye(3)),
        (0, np.full((2, 2), np.nan)),
        (1, np.full((2, 2), np.inf)),
        (2, -np.eye(2)),
        (3, np.array([[1.0, 0.2], [0.0, 1.0]])),
    ],
)
def test_invalid_operators_or_metrics_are_rejected(index, value):
    inputs = list(weighted_example())
    inputs[index] = value
    with pytest.raises(ValueError):
        compute_gramian_simpson(*inputs, 1.0, 4)


def test_unknown_method_and_missing_metrics_are_rejected():
    A, B, Q, R = weighted_example()
    args = A, B, A_adjoint(A, Q), B_adjoint(B, Q, R), 1.0
    with pytest.raises(ValueError, match="desconocido"):
        compute_gramian(*args, method="other")
    with pytest.raises(ValueError, match="Q y R"):
        compute_gramian(*args, method="simpson")


def test_adaptive_refinement_records_effective_size_and_limit():
    A, B, Q, R = weighted_example()
    config = GramianConfig.model_validate(
        {
            "method": "simpson",
            "simpson": {
                "n_subintervals": 4,
                "max_subintervals": 128,
                "convergence_rtol": 1e-7,
            },
        }
    )
    matrix, info = assemble_gramian(
        A, B, A_adjoint(A, Q), B_adjoint(B, Q, R), Q, R, 0.9, config
    )
    assert info.convergence_status == "converged"
    assert info.effective_subintervals > 4
    assert info.relative_refinement_error <= 1e-7
    reference = compute_gramian(A, B, A_adjoint(A, Q), B_adjoint(B, Q, R), 0.9)
    assert (
        gramian_difference(matrix, reference, Q)["gramian_relative_operator_error"]
        < 1e-7
    )
    limited = config.model_copy(
        update={"simpson": config.simpson.model_copy(update={"max_subintervals": 4})}
    )
    _, info = assemble_gramian(
        A, B, A_adjoint(A, Q), B_adjoint(B, Q, R), Q, R, 0.9, limited
    )
    assert info.convergence_status == "not_converged"
    assert info.relative_refinement_error is None
    assert info.method == "simpson"  # no fallback
