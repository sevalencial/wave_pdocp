import numpy as np
import pytest
from scipy.linalg import cholesky

from wave_pdocp.operators.adjoints import A_adjoint, B_adjoint
from wave_pdocp.operators.gramian import compute_gramian
from wave_pdocp.operators.gramian_sinc import compute_gramian_sinc, sinc_rule
from wave_pdocp.operators.gramian_utils import to_weighted_coordinates


@pytest.mark.parametrize("n", [1, 4, 16, 32])
def test_rule_indices_positive_weights_and_interior_nodes(n):
    rule = sinc_rule(2.0, n)
    np.testing.assert_array_equal(rule.indices, np.arange(-n, n + 2))
    assert len(rule.nodes) == len(rule.weights) == 2 * n + 2
    assert np.all(np.diff(rule.nodes) > 0)
    assert np.all((rule.nodes > 0) & (rule.nodes < 2))
    assert np.all(rule.weights > 0)
    assert rule.sigma == pytest.approx(np.pi / np.sqrt(n))


def test_constant_integral_and_zero_generator_converge_not_exact_at_small_n():
    B = np.array([[1.0, 0.2], [-0.3, 0.7]])
    Q, R = np.array([[2.0, 0.4], [0.4, 1.0]]), np.array([[1.0, 0.2], [0.2, 1.5]])
    exact = 1.7 * B @ np.linalg.solve(R, B.T @ Q)
    errors, weight_errors = [], []
    for n in (4, 16, 64):
        rule = sinc_rule(1.7, n)
        matrix = compute_gramian_sinc(np.zeros((2, 2)), B, Q, R, 1.7, n)
        errors.append(np.linalg.norm(matrix - exact))
        weight_errors.append(abs(rule.weights.sum() - 1.7))
    assert errors[0] > 1e-6
    assert errors[0] > errors[1] > errors[2]
    assert weight_errors[0] > weight_errors[1] > weight_errors[2]
    assert errors[-1] < 1e-9


def test_scalar_damped_exact_gramian_converges():
    A = np.array([[-0.7]])
    unit = np.ones((1, 1))
    exact = -np.expm1(-1.4 * 1.3) / 1.4
    errors = [
        abs(compute_gramian_sinc(A, unit, unit, unit, 1.3, n)[0, 0] - exact)
        for n in (4, 16, 64)
    ]
    assert errors[0] > errors[1] > errors[2]
    assert errors[-1] < 1e-9


def test_zero_control_is_zero_for_any_n():
    for n in (1, 32, 512):
        np.testing.assert_array_equal(
            compute_gramian_sinc(
                -np.eye(2), np.zeros((2, 1)), np.eye(2), np.eye(1), 1.0, n
            ),
            np.zeros((2, 2)),
        )


def test_weighted_gramian_and_two_exponential_actions_agree():
    A, B = np.array([[-0.3, 1.2], [-1.1, -0.4]]), np.array([[0.2], [1.0]])
    Q, R = np.array([[2.0, 0.5], [0.5, 1.3]]), np.array([[1.7]])
    result = compute_gramian_sinc(A, B, Q, R, 0.9, 64)
    action = compute_gramian_sinc(
        A, B, Q, R, 0.9, 64, exponential_action="expm_multiply"
    )
    np.testing.assert_allclose(result, action, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(Q @ result, result.T @ Q, atol=1e-13)
    assert (
        np.linalg.eigvalsh(to_weighted_coordinates(result, cholesky(Q))).min() >= -1e-13
    )
    assert not np.allclose(result, result.T)
    reference = compute_gramian(A, B, A_adjoint(A, Q), B_adjoint(B, Q, R), 0.9)
    np.testing.assert_allclose(result, reference, rtol=1e-9, atol=1e-10)
    dispatched = compute_gramian(
        A,
        B,
        A_adjoint(A, Q),
        B_adjoint(B, Q, R),
        0.9,
        method="sinc",
        Q=Q,
        R=R,
        sinc_n=64,
    )
    np.testing.assert_array_equal(result, dispatched)


def test_extreme_logit_arguments_keep_resolvable_weights_and_report_rounding():
    rule = sinc_rule(2.0, 512)
    assert np.all(np.isfinite(rule.nodes)) and np.all(np.isfinite(rule.weights))
    assert rule.rounded_right_nodes > 0
    assert np.all(rule.weights[rule.nodes == 2.0] > 0)
    assert rule.zero_weights == 0


@pytest.mark.parametrize("n", [0, -1, 2.5, True])
def test_invalid_n_is_rejected(n):
    with pytest.raises(ValueError, match="entero"):
        sinc_rule(1.0, n)


@pytest.mark.parametrize("strip", [0.0, -1.0, np.pi, 4.0, np.nan, np.inf])
def test_invalid_strip_is_rejected(strip):
    with pytest.raises(ValueError, match="strip_half_width"):
        sinc_rule(1.0, 4, strip)


@pytest.mark.parametrize("time", [0.0, -1.0, np.nan, np.inf])
def test_invalid_time_is_rejected(time):
    with pytest.raises(ValueError, match="final_time"):
        sinc_rule(time, 4)


def test_invalid_operator_and_unknown_action_are_rejected():
    with pytest.raises(ValueError, match="A"):
        compute_gramian_sinc(
            np.array([[np.nan]]), np.ones((1, 1)), np.eye(1), np.eye(1), 1.0, 4
        )
    with pytest.raises(ValueError, match="Q o R"):
        compute_gramian_sinc(np.eye(2), np.ones((2, 1)), np.eye(1), np.eye(1), 1.0, 4)
    with pytest.raises(ValueError, match="desconocida"):
        compute_gramian_sinc(
            -np.eye(1),
            np.eye(1),
            np.eye(1),
            np.eye(1),
            1.0,
            4,
            exponential_action="other",
        )
    with pytest.raises(ValueError, match="Q y R"):
        compute_gramian(np.eye(1), np.eye(1), np.eye(1), np.eye(1), 1.0, method="sinc")
