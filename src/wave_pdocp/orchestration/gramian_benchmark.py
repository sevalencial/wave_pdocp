"""Reproducible fixed-N quadrature study and multiparameter smoke test."""

import tracemalloc
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from ..diagnostics.fom import compute_fom_diagnostics
from ..diagnostics.fom_validation import validate_fom
from ..diagnostics.gramian import add_quadrature_orders, compare_gramian_solutions
from ..discretization.inner_products import build_Q_h_matrix
from ..domain.gramian import GramianConfig
from ..fom.solver import FOMSolver
from ..io.metrics_io import campaign_metadata, save_json, save_table
from ..io.reports import save_fom_report
from .parameter_sweep import ParameterSweepExperiment


def timed_solve(solver, parameter):
    """Python/NumPy traced peak, not total process or LAPACK workspace RSS."""
    tracemalloc.start()
    started = perf_counter()
    try:
        solution = solver.solve(parameter)
        elapsed = perf_counter() - started
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return solution, elapsed, peak


class GramianBenchmark:
    def __init__(self, config, root: Path, output_dir: Path):
        self.config, self.root, self.output_dir = config, root, output_dir
        self.experiment = ParameterSweepExperiment(config, root)

    def _solver(self, method, subintervals=20):
        options = self.config.gramian.simpson.model_dump()
        options.update(n_subintervals=subintervals, convergence_check=False)
        gramian = GramianConfig.model_validate({"method": method, "simpson": options})
        return FOMSolver(
            self.experiment.grid,
            self.config.domain.final_time,
            self.config.optimal_control.beta,
            gramian,
        )

    def _row(self, solution, reference, mu, elapsed, peak):
        validation = validate_fom(solution, self.config.validation)
        return {
            "mu": mu,
            "n_subintervals": solution.gramian_info.effective_subintervals,
            "status": validation.status,
            "reasons": "; ".join(validation.reasons),
            "total_solve_seconds": elapsed,
            "peak_tracemalloc_bytes": peak,
            **solution.gramian_info.as_record(),
            **validation.metrics,
            **compare_gramian_solutions(solution, reference),
        }

    def _acceptable(self, row):
        tolerance = self.config.gramian.simpson.convergence_rtol
        return bool(
            row["status"] != "FAIL"
            and row["gramian_relative_operator_error"] <= tolerance
            and row["adjoint_relative_error_h"] <= tolerance
            and row["reference_relative_residual_h"] <= tolerance
            and row["gramian_propagation_relative_drift"] <= 1e-9
        )

    def run(self, overwrite=False):
        output = self.output_dir
        if output.exists() and any(output.iterdir()) and not overwrite:
            raise FileExistsError(f"Ya existe {output}; use --overwrite explícitamente")
        if self.config.gramian.method != "simpson":
            raise ValueError("El benchmark requiere una configuración Simpson")
        if self.config.gramian.simpson.max_subintervals < 20:
            raise ValueError(
                "El estudio comienza en M=20; max_subintervals debe ser >= 20"
            )
        if (
            output.resolve()
            == (self.root / "outputs/local_control_linear_target").resolve()
        ):
            raise ValueError("El benchmark no puede sobrescribir la campaña histórica")
        output.mkdir(parents=True, exist_ok=True)
        started = perf_counter()
        mu = 0.2
        parameter = self.experiment.family(mu)
        reference, ref_time, ref_peak = timed_solve(self._solver("van_loan"), parameter)
        reference_row = self._row(reference, reference, mu, ref_time, ref_peak)
        rows, matrices, accepted, candidate = [], [], None, None
        n, limit = 20, self.config.gramian.simpson.max_subintervals
        while n <= limit:
            candidate, elapsed, peak = timed_solve(
                self._solver("simpson", n), parameter
            )
            row = self._row(candidate, reference, mu, elapsed, peak)
            row["meets_reference_tolerance"] = self._acceptable(row)
            rows.append(row)
            matrices.append(candidate.gramian)
            print(
                f"[quadrature] mu={mu:g} M={n} | W={row['gramian_relative_operator_error']:.3e} "
                f"P={row['adjoint_relative_error_h']:.3e} r_ref={row['reference_relative_residual_h']:.3e} "
                f"time={elapsed:.3f}s | {row['status']}",
                flush=True,
            )
            if row["meets_reference_tolerance"]:
                accepted = n
                break
            n *= 2
        table = add_quadrature_orders(rows, matrices, build_Q_h_matrix(reference.grid))
        save_table(table, output / "convergence_mu_0.2000.csv")
        save_json(reference_row, output / "van_loan_reference.json")
        smoke_rows, smoke_passed, common_n = [], False, accepted
        if accepted is not None:
            references = {0.2: reference}
            while common_n <= limit:
                attempt = []
                for value in (0.0, 0.1, 0.2, 0.3):
                    parameter = self.experiment.family(value)
                    if value not in references:
                        references[value], _, _ = timed_solve(
                            self._solver("van_loan"), parameter
                        )
                    solution, elapsed, peak = timed_solve(
                        self._solver("simpson", common_n), parameter
                    )
                    row = self._row(solution, references[value], value, elapsed, peak)
                    row["meets_reference_tolerance"] = self._acceptable(row)
                    attempt.append(row)
                    print(
                        f"[smoke] mu={value:g} M={common_n} | W={row['gramian_relative_operator_error']:.3e} "
                        f"P={row['adjoint_relative_error_h']:.3e} | {row['status']}",
                        flush=True,
                    )
                    if value == 0.2:
                        candidate = solution
                smoke_rows.extend(attempt)
                if all(row["meets_reference_tolerance"] for row in attempt):
                    smoke_passed = True
                    break
                common_n *= 2
        import pandas as pd

        save_table(pd.DataFrame(smoke_rows), output / "smoke_test.csv")
        save_fom_report(
            reference,
            compute_fom_diagnostics(reference),
            output / "reference_case.json",
        )
        if candidate is not None:
            save_fom_report(
                candidate,
                compute_fom_diagnostics(candidate),
                output / "simpson_case.json",
            )
            np.savez_compressed(
                output / "comparison_snapshots.npz",
                gramian_van_loan=reference.gramian,
                gramian_simpson=candidate.gramian,
                adjoint_van_loan=reference.final_adjoint,
                adjoint_simpson=candidate.final_adjoint,
                mu=mu,
                n_subintervals=candidate.gramian_info.effective_subintervals,
            )
            from ..visualization.gramian_plots import plot_gramian_benchmark

            plot_gramian_benchmark(table, reference, candidate, output / "figures")
        summary = {
            "metadata": campaign_metadata(self.config, self.root),
            "first_tested_subintervals_meeting_reference_tolerance": accepted,
            "common_smoke_test_subintervals": common_n if smoke_passed else None,
            "phase_a_passed": accepted is not None,
            "phase_b_passed": smoke_passed,
            "full_campaign_permitted": accepted is not None and smoke_passed,
            "reference_tolerance": self.config.gramian.simpson.convergence_rtol,
            "reference": reference_row,
            "accepted_mu_0_2": rows[-1],
            "selected_simpson_info": asdict(candidate.gramian_info)
            if candidate
            else None,
            "runtime_seconds": perf_counter() - started,
            "memory_measurement": "tracemalloc peak; excludes some native workspaces; not process RSS",
            "interpretation": "fixed N; reference and refinement indicators, not a rigorous error certificate",
        }
        save_json(summary, output / "summary.json")
        return summary
