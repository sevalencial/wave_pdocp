"""Qualification by weighted W/P errors, with explicit independent reference."""

from itertools import pairwise

import numpy as np
import pandas as pd
from scipy.linalg import cholesky

from ..discretization.inner_products import build_Q_h_matrix
from .gramian import gramian_difference


def sinc_refinement_table(rows, solutions):
    table = pd.DataFrame(rows)
    for name in (
        "next_n",
        "successive_gramian_relative_error",
        "successive_adjoint_relative_error",
    ):
        table[name] = np.nan
    if not solutions:
        return table
    Q = build_Q_h_matrix(solutions[0].grid)
    C = cholesky(Q)
    for _, group in table.groupby("gramian_sinc_strip_half_width", sort=False):
        ids = group.sort_values("gramian_sinc_n").index.to_list()
        for left, right in pairwise(ids):
            coarse, fine = solutions[left], solutions[right]
            table.at[left, "next_n"] = fine.gramian_info.sinc_n
            table.at[left, "successive_gramian_relative_error"] = gramian_difference(
                coarse.gramian, fine.gramian, Q
            )["gramian_relative_operator_error"]
            table.at[left, "successive_adjoint_relative_error"] = float(
                np.linalg.norm(C @ (coarse.final_adjoint - fine.final_adjoint))
                / (np.linalg.norm(C @ fine.final_adjoint) + 1e-15)
            )
    return table


def sinc_acceptable(row, gramian_rtol, adjoint_rtol):
    return bool(
        row["status"] != "FAIL"
        and row["lyapunov_gramian_relative_operator_error"] <= gramian_rtol
        and row["lyapunov_adjoint_relative_error_h"] <= adjoint_rtol
        and row["lyapunov_reference_relative_residual_h"]
        <= max(gramian_rtol, adjoint_rtol)
    )
