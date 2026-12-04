"""Sinc fixed-grid convergence, same-physics Van Loan and independent check."""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from ..diagnostics.fom import compute_fom_diagnostics
from ..diagnostics.fom_validation import validate_fom
from ..diagnostics.gramian import compare_gramian_solutions, lyapunov_reference
from ..diagnostics.sinc import sinc_acceptable, sinc_refinement_table
from ..domain.gramian import GramianConfig
from ..fom.solver import FOMSolver
from ..io.metrics_io import campaign_metadata, save_json, save_table
from ..io.reports import save_fom_report
from .gramian_benchmark import timed_solve
from .parameter_sweep import ParameterSweepExperiment


class SincBenchmark:
    def __init__(self, config, reference_config, root: Path, output_dir: Path):
        for name in (
            "domain",
            "discretization",
            "optimal_control",
            "parameter_space",
            "problem_data",
            "control",
        ):
            if getattr(config, name) != getattr(reference_config, name):
                raise ValueError(f"Los YAML no comparten {name}")
        if (
            config.gramian.method != "sinc"
            or reference_config.gramian.method != "van_loan"
        ):
            raise ValueError("Se requieren los YAML Sinc y Van Loan")
        if config.problem_data.damping != 10.0:
            raise ValueError("Este benchmark requiere damping físico 10")
        self.config, self.reference_config = config, reference_config
        self.root, self.output_dir = root, output_dir
        self.experiment = ParameterSweepExperiment(config, root)
        self.van_loan = ParameterSweepExperiment(reference_config, root)

    def _solver(self, n, strip, action="expm"):
        options = self.config.gramian.sinc.model_dump()
        options.update(
            n=n,
            max_n=max(n, options["max_n"]),
            strip_half_width=strip,
            convergence_check=False,
            exponential_action=action,
        )
        gramian = GramianConfig.model_validate({"method": "sinc", "sinc": options})
        return FOMSolver(
            self.experiment.grid,
            self.config.domain.final_time,
            self.config.optimal_control.beta,
            gramian,
        )

    def _row(self, solution, reference, independent, mu, elapsed, peak):
        validation = validate_fom(solution, self.config.validation)
        return {
            "mu": mu,
            "status": validation.status,
            "reasons": "; ".join(validation.reasons),
            "total_solve_seconds": elapsed,
            "peak_tracemalloc_bytes": peak,
            **solution.gramian_info.as_record(),
            **validation.metrics,
            **compare_gramian_solutions(solution, reference),
            **{
                f"lyapunov_{key}": value
                for key, value in compare_gramian_solutions(
                    solution, independent
                ).items()
            },
        }

    def run(self, overwrite=False, make_plots=True):
        output, options = self.output_dir, self.config.gramian.sinc
        if output.exists() and any(output.iterdir()) and not overwrite:
            raise FileExistsError(f"Ya existe {output}; use --overwrite explícitamente")
        output.mkdir(parents=True, exist_ok=True)
        started = perf_counter()
        parameter = self.experiment.family(0.2)
        reference, ref_time, ref_peak = timed_solve(self.van_loan.solver, parameter)
        independent, check = lyapunov_reference(reference)
        save_json(check, output / "lyapunov_check.json")
        save_json(
            self._row(reference, reference, independent, 0.2, ref_time, ref_peak),
            output / "van_loan_reference.json",
        )
        reference_dir = (
            self.root / Path(self.reference_config.outputs.summary).parent / "mu_0.2000"
        )
        if (reference_dir / "metrics.json").exists() and not overwrite:
            raise FileExistsError(reference_dir / "metrics.json")
        save_fom_report(
            reference,
            compute_fom_diagnostics(reference),
            reference_dir / "metrics.json",
        )
        rows, solutions = [], []
        strips = [np.pi / 2]
        if options.strip_half_width != strips[0]:
            strips.append(options.strip_half_width)
        for strip in strips:
            n, successful = 4, 0
            limit = (
                min(512, options.max_n)
                if strip != options.strip_half_width
                else options.max_n
            )
            while n <= limit:
                solution, elapsed, peak = timed_solve(self._solver(n, strip), parameter)
                row = self._row(solution, reference, independent, 0.2, elapsed, peak)
                acceptable = sinc_acceptable(
                    row, options.gramian_rtol, options.adjoint_rtol
                )
                row["meets_independent_tolerance"] = acceptable
                row["meets_van_loan_tolerance"] = (
                    row["gramian_relative_operator_error"] <= options.gramian_rtol
                    and row["adjoint_relative_error_h"] <= options.adjoint_rtol
                )
                rows.append(row)
                solutions.append(solution)
                print(
                    f"[sinc] strip={strip:.6g} n={n} nodes={2 * n + 2} | "
                    f"W_VL={row['gramian_relative_operator_error']:.3e} "
                    f"W_ind={row['lyapunov_gramian_relative_operator_error']:.3e} "
                    f"P_ind={row['lyapunov_adjoint_relative_error_h']:.3e} "
                    f"time={elapsed:.3f}s | {row['status']}",
                    flush=True,
                )
                successful = successful + 1 if acceptable else 0
                if successful >= 2:
                    break
                n *= 2
        table = sinc_refinement_table(rows, solutions)
        table["qualified_with_finer_n"] = (
            table.meets_independent_tolerance
            & (table.successive_gramian_relative_error <= options.gramian_rtol)
            & (table.successive_adjoint_relative_error <= options.adjoint_rtol)
        )
        save_table(table, output / "convergence_mu_0.2000.csv")
        qualified = table[
            (table.gramian_sinc_strip_half_width == options.strip_half_width)
            & table.qualified_with_finer_n
        ]
        chosen = int(qualified.gramian_sinc_n.min()) if len(qualified) else None
        method_rows = []
        for action in ("expm", "expm_multiply"):
            solution, elapsed, peak = timed_solve(
                self._solver(32, options.strip_half_width, action), parameter
            )
            method_rows.append(
                self._row(solution, reference, independent, 0.2, elapsed, peak)
            )
        save_table(
            pd.DataFrame(method_rows), output / "exponential_action_comparison.csv"
        )
        smoke_rows = []
        selected = None
        if chosen is not None:
            for mu in (0.0, 0.1, 0.2, 0.3):
                parameter = self.experiment.family(mu)
                vl, vl_time, _ = timed_solve(self.van_loan.solver, parameter)
                lyap, lyap_check = lyapunov_reference(vl)
                candidate, elapsed, peak = timed_solve(
                    self._solver(chosen, options.strip_half_width), parameter
                )
                fine, _, _ = timed_solve(
                    self._solver(2 * chosen, options.strip_half_width), parameter
                )
                row = self._row(candidate, vl, lyap, mu, elapsed, peak)
                successive = compare_gramian_solutions(candidate, fine)
                row.update(
                    successive_gramian_relative_error=successive[
                        "gramian_relative_operator_error"
                    ],
                    successive_adjoint_relative_error=successive[
                        "adjoint_relative_error_h"
                    ],
                    lyapunov_check_relative_residual=lyap_check[
                        "lyapunov_relative_residual"
                    ],
                    van_loan_total_solve_seconds=vl_time,
                )
                row["qualified_with_finer_n"] = (
                    sinc_acceptable(row, options.gramian_rtol, options.adjoint_rtol)
                    and row["successive_gramian_relative_error"] <= options.gramian_rtol
                    and row["successive_adjoint_relative_error"] <= options.adjoint_rtol
                    and lyap_check["lyapunov_relative_residual"] < 1e-9
                )
                smoke_rows.append(row)
                print(
                    f"[smoke Sinc] mu={mu:g} n={chosen} | "
                    f"W_ind={row['lyapunov_gramian_relative_operator_error']:.3e} "
                    f"P_ind={row['lyapunov_adjoint_relative_error_h']:.3e} "
                    f"qualified={row['qualified_with_finer_n']} | {row['status']}",
                    flush=True,
                )
                if mu == 0.2:
                    selected = candidate
        smoke = pd.DataFrame(smoke_rows)
        save_table(smoke, output / "smoke_test.csv")
        a_passed = chosen is not None and check["lyapunov_relative_residual"] < 1e-9
        b_passed = bool(len(smoke) == 4 and smoke.qualified_with_finer_n.all())
        cost_passed = bool(
            b_passed
            and smoke.total_solve_seconds.max()
            <= self.config.validation.runtime_warning_seconds
        )
        summary = {
            "metadata": campaign_metadata(self.config, self.root),
            "van_loan_reference_config": self.reference_config.model_dump(mode="json"),
            "first_qualified_tested_n": chosen,
            "strip_half_width": options.strip_half_width,
            "phase_a_independent_checks_passed": bool(a_passed),
            "phase_b_independent_checks_passed": b_passed,
            "cost_check_passed": cost_passed,
            "full_campaign_permitted": bool(a_passed and b_passed and cost_passed),
            "van_loan_tolerance_passed": bool(
                chosen is not None and qualified.meets_van_loan_tolerance.all()
            ),
            "acceptance_reference": "explicit stable Lyapunov check and successive Sinc refinements; Van Loan reported separately",
            "cost_limit_seconds": self.config.validation.runtime_warning_seconds,
            "lyapunov_check": check,
            "runtime_seconds": perf_counter() - started,
        }
        if selected is not None:
            save_fom_report(
                selected, compute_fom_diagnostics(selected), output / "sinc_case.json"
            )
            np.savez_compressed(
                output / "comparison_snapshots.npz",
                gramian_sinc=selected.gramian,
                gramian_van_loan=reference.gramian,
                gramian_lyapunov=independent.gramian,
                adjoint_sinc=selected.final_adjoint,
                adjoint_van_loan=reference.final_adjoint,
                adjoint_lyapunov=independent.final_adjoint,
            )
        if make_plots:
            from ..visualization.sinc_plots import plot_sinc_benchmark

            plot_sinc_benchmark(
                table, reference, independent, selected, output / "figures"
            )
        save_json(summary, output / "summary.json")
        return summary
