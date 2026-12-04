"""Explicit scientific studies for the moving actuator, outside normal CI."""

from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from ..diagnostics.control_lipschitz import (
    family_lipschitz_bounds,
    parameter_pair_indicators,
    transition_node_counts,
)
from ..diagnostics.fom import compute_fom_diagnostics
from ..diagnostics.fom_validation import validate_fom
from ..diagnostics.gramian import compare_gramian_solutions, lyapunov_reference
from ..diagnostics.refinement import compare_adjoint_meshes, compare_adjoint_meshes_l2
from ..domain.gramian import GramianConfig
from ..domain.grid import SpatialGrid
from ..fom.solver import FOMSolver
from ..io.metrics_io import campaign_metadata, save_json, save_table
from ..io.reports import save_fom_report
from .parameter_sweep import ParameterSweepExperiment


class MovingControlBenchmark:
    def __init__(
        self, config, root: Path, output_dir: Path | None = None, ns=(1024, 2048, 4096)
    ):
        if config.control.mode != "moving_smooth" or config.gramian.method != "sinc":
            raise ValueError("Este estudio requiere control moving_smooth y Sinc")
        if config.problem_data.damping != 10.0:
            raise ValueError("Este benchmark requiere damping constante 10")
        self.config, self.root = config, root
        self.output = output_dir or root / Path(config.outputs.summary).parent
        self.experiment = ParameterSweepExperiment(config, root)
        self.ns = tuple(sorted({n for n in ns if n <= config.gramian.sinc.max_n}))
        if not self.ns or min(self.ns) < 1:
            raise ValueError("Sin valores n válidos dentro del presupuesto max_n")
        self.cache, self.references = {}, {}

    def _solve(self, mu, n, size=None):
        size = size or self.experiment.grid.n
        key = (float(mu), int(n), size)
        if key not in self.cache:
            options = self.config.gramian.sinc.model_dump()
            options.update(n=n, convergence_check=False)
            solver = FOMSolver(
                SpatialGrid(self.config.domain.length, size),
                self.config.domain.final_time,
                self.config.optimal_control.beta,
                GramianConfig.model_validate({"method": "sinc", "sinc": options}),
            )
            started = perf_counter()
            solution = solver.solve(self.experiment.family(mu))
            self.cache[key] = solution, perf_counter() - started
        return self.cache[key]

    def _reference(self, mu, size):
        key = (float(mu), size)
        if key not in self.references:
            vl = FOMSolver(
                SpatialGrid(self.config.domain.length, size),
                self.config.domain.final_time,
                self.config.optimal_control.beta,
            ).solve(self.experiment.family(mu))
            independent, check = lyapunov_reference(vl)
            self.references[key] = vl, independent, check
        return self.references[key]

    def _row(self, mu, n, size=None):
        solution, elapsed = self._solve(mu, n, size)
        size = solution.grid.n
        vl, reference, check = self._reference(mu, size)
        validation = validate_fom(solution, self.config.validation)
        metrics = compare_gramian_solutions(solution, reference)
        row = {
            "mu": mu,
            "n_interior": size,
            "n": n,
            "runtime_seconds": elapsed,
            "status": validation.status,
            "reasons": "; ".join(validation.reasons),
            **self.experiment.family.moving_control.sample_record(mu),
            **solution.gramian_info.as_record(),
            **validation.metrics,
            **{f"lyapunov_{k}": v for k, v in metrics.items()},
            "van_loan_gramian_relative_error": compare_gramian_solutions(solution, vl)[
                "gramian_relative_operator_error"
            ],
            "van_loan_independent_gramian_relative_error": compare_gramian_solutions(
                vl, reference
            )["gramian_relative_operator_error"],
            "lyapunov_check_relative_residual": check["lyapunov_relative_residual"],
            "lyapunov_finite_horizon_relative_residual": check[
                "finite_horizon_relative_residual"
            ],
            **transition_node_counts(
                self.experiment.family.moving_control, mu, solution.grid
            ),
        }
        options = self.config.gramian.sinc
        row["independent_tolerance_passed"] = bool(
            metrics["gramian_relative_operator_error"] <= options.gramian_rtol
            and metrics["adjoint_relative_error_h"] <= options.adjoint_rtol
            and metrics["reference_relative_residual_h"] <= options.adjoint_rtol
            and check["lyapunov_relative_residual"] <= 1e-9
            and check["finite_horizon_relative_residual"] <= 1e-9
            and validation.status != "FAIL"
        )
        print(
            f"[moving] mu={mu:.8f} N={size} n={n} | "
            f"W_ind={metrics['gramian_relative_operator_error']:.3e} "
            f"P_ind={metrics['adjoint_relative_error_h']:.3e} | "
            f"qualified={row['independent_tolerance_passed']} | {elapsed:.3f}s",
            flush=True,
        )
        return row

    def _refinement_rows(self, mu, ns, size=None):
        rows = [self._row(mu, n, size) for n in ns]
        options = self.config.gramian.sinc
        for i, row in enumerate(rows):
            row["successive_gramian_relative_error"] = None
            row["successive_adjoint_relative_error"] = None
            row["qualified_with_finer_n"] = False
            if i + 1 < len(rows):
                candidate, _ = self._solve(mu, row["n"], size)
                fine, _ = self._solve(mu, rows[i + 1]["n"], size)
                diff = compare_gramian_solutions(candidate, fine)
                row.update(
                    successive_gramian_relative_error=diff[
                        "gramian_relative_operator_error"
                    ],
                    successive_adjoint_relative_error=diff["adjoint_relative_error_h"],
                    qualified_with_finer_n=bool(
                        row["independent_tolerance_passed"]
                        and rows[i + 1]["independent_tolerance_passed"]
                        and diff["gramian_relative_operator_error"]
                        <= options.gramian_rtol
                        and diff["adjoint_relative_error_h"] <= options.adjoint_rtol
                    ),
                )
        return rows

    def qualify(self, overwrite=False, make_plots=True):
        path = self.output / "quadrature_benchmark"
        if path.exists() and any(path.iterdir()) and not overwrite:
            raise FileExistsError(path)
        started = perf_counter()
        rows = self._refinement_rows(0.2, self.ns)
        save_table(pd.DataFrame(rows), path / "convergence_mu_0.2000.csv")
        n = self.config.gramian.sinc.n
        requested = next((r for r in rows if r["n"] == n), None)
        representative_ok = bool(requested and requested["qualified_with_finer_n"])
        smoke, selected = [], {}
        if representative_ok and 2 * n <= self.config.gramian.sinc.max_n:
            for mu in (0.0, 0.1, 0.2, 0.3):
                pair = self._refinement_rows(mu, (n, 2 * n))
                smoke.extend(pair)
                selected[mu] = self._solve(mu, n)[0]
        smoke_table = pd.DataFrame(smoke)
        save_table(smoke_table, path / "smoke_test.csv")
        candidates = (
            smoke_table[smoke_table.n == n] if len(smoke_table) else smoke_table
        )
        smoke_ok = bool(
            len(candidates) == 4 and candidates.qualified_with_finer_n.all()
        )
        cost_ok = bool(
            smoke_ok
            and candidates.runtime_seconds.max()
            <= self.config.validation.runtime_warning_seconds
        )
        if smoke_ok:
            for mu in (0.200001, 0.2001):
                self._row(mu, n)
                selected[mu] = self._solve(mu, n)[0]
            pairs = self._pair_table(selected)
            save_table(pairs, self.output / "parameter_lipschitz/pairs.csv")
        else:
            pairs = pd.DataFrame()
        solution = self._solve(0.2, n)[0] if n in self.ns else None
        bounds = None
        if solution is not None:
            fields = solution.fields
            bounds = family_lipschitz_bounds(
                solution.grid,
                solution.final_time,
                solution.beta,
                (self.config.parameter_space.min, self.config.parameter_space.max),
                self.experiment.family.moving_control,
                np.r_[fields.initial_displacement, fields.initial_velocity],
                np.r_[fields.target_displacement, fields.target_velocity]
                - solution.boundary_lift_final,
                damping=10.0,
                boundary_value=solution.right_boundary_final_value,
            )
            save_fom_report(
                solution, compute_fom_diagnostics(solution), path / "sinc_case.json"
            )
            vl, reference, check = self._reference(0.2, solution.grid.n)
            save_json(check, path / "lyapunov_check.json")
            np.savez_compressed(
                path / "comparison_snapshots.npz",
                gramian_sinc=solution.gramian,
                gramian_van_loan=vl.gramian,
                gramian_lyapunov=reference.gramian,
                adjoint_sinc=solution.final_adjoint,
                adjoint_lyapunov=reference.final_adjoint,
            )
        if make_plots and smoke_ok:
            from ..visualization.moving_control_plots import plot_moving_study

            plot_moving_study(
                self.experiment.family.moving_control,
                {mu: selected[mu] for mu in (0.0, 0.1, 0.2, 0.3)},
                pairs,
                pd.DataFrame(rows),
                self.output / "parameter_lipschitz/figures",
            )
        summary = {
            "metadata": campaign_metadata(self.config, self.root),
            "representative_passed": representative_ok,
            "smoke_passed": smoke_ok,
            "cost_passed": cost_ok,
            "full_campaign_permitted": representative_ok and smoke_ok and cost_ok,
            "requested_n": n,
            "tested_ns": self.ns,
            "max_n": self.config.gramian.sinc.max_n,
            "bounds_fixed_mesh": bounds,
            "empirical_contamination_is_not_a_certificate": True,
            "runtime_seconds": perf_counter() - started,
        }
        save_json(summary, path / "summary.json")
        return summary

    def _pair_table(self, selected):
        rows = []
        for mu, nu in combinations(sorted(selected), 2):
            a, b = selected[mu], selected[nu]
            ea = compare_gramian_solutions(a, self._reference(mu, a.grid.n)[1])[
                "adjoint_error_h"
            ]
            eb = compare_gramian_solutions(b, self._reference(nu, b.grid.n)[1])[
                "adjoint_error_h"
            ]
            rows.append(parameter_pair_indicators(mu, nu, a, b, ea, eb))
        return pd.DataFrame(rows)

    def spatial(self, overwrite=False, make_plots=True):
        output = self.output / "spatial_benchmark"
        if output.exists() and any(output.iterdir()) and not overwrite:
            raise FileExistsError(output)
        rows, comparisons = [], []
        options = self.config.gramian.sinc
        for mu in (0.0, 0.2, 0.3):
            previous = None
            for size in (50, 100, 200):
                ns = [options.n, 2 * options.n]
                ns = [n for n in ns if n <= options.max_n]
                checks = self._refinement_rows(mu, ns, size)
                if (
                    not checks[-1]["independent_tolerance_passed"]
                    and 4 * options.n <= options.max_n
                ):
                    ns.append(4 * options.n)
                    checks = self._refinement_rows(mu, ns, size)
                qualified = [r for r in checks if r["qualified_with_finer_n"]]
                if not qualified and checks[-1]["independent_tolerance_passed"]:
                    qualified = [checks[-1]]
                chosen = qualified[0] if qualified else None
                for row in checks:
                    row["selected_for_spatial_comparison"] = row is chosen
                    rows.append(row)
                if chosen:
                    solution, _ = self._solve(mu, chosen["n"], size)
                    comparison = {
                        "mu": mu,
                        "n_interior": size,
                        "n": chosen["n"],
                        **transition_node_counts(
                            self.experiment.family.moving_control, mu, solution.grid
                        ),
                        "quadrature_independent_tolerance_passed": True,
                        "quadrature_successive_tolerance_passed": chosen[
                            "qualified_with_finer_n"
                        ],
                        "relative_adjoint_difference_h": None,
                        "relative_adjoint_difference_l2": None,
                        "terminal_error": chosen["terminal_error"],
                        "displacement_l2_error": chosen["displacement_l2_error"],
                        "status": chosen["status"],
                        "reasons": chosen["reasons"],
                    }
                    if previous is not None:
                        comparison.update(
                            relative_adjoint_difference_h=compare_adjoint_meshes(
                                previous.final_adjoint,
                                previous.grid,
                                solution.final_adjoint,
                                solution.grid,
                            ),
                            relative_adjoint_difference_l2=compare_adjoint_meshes_l2(
                                previous.final_adjoint,
                                previous.grid,
                                solution.final_adjoint,
                                solution.grid,
                            ),
                        )
                    previous = solution
                    comparisons.append(comparison)
                else:
                    previous = None
        save_table(pd.DataFrame(rows), output / "quadrature_by_mesh.csv")
        table = pd.DataFrame(comparisons)
        save_table(table, output / "spatial_differences.csv")
        summary = {
            "metadata": campaign_metadata(self.config, self.root),
            "all_nine_cases_quadrature_qualified": len(comparisons) == 9,
            "mesh_uniform_claim": False,
            "epsilon_fixed": True,
        }
        save_json(summary, output / "summary.json")
        if make_plots and len(table):
            from ..visualization.moving_control_plots import plot_moving_spatial

            plot_moving_spatial(table, output / "figures")
        return summary
