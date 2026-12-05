"""Figuras para los estudios de cuadratura Sinc y Simpson."""

from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .fom import reconstruct_control, reconstruct_final_state

# gramian plots


def plot_gramian_benchmark(table, reference, candidate, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    sizes = table.n_subintervals.to_numpy()
    for metric, name, label in (
        (
            "gramian_relative_operator_error",
            "gramian_error_vs_M",
            r"$\|W_M-W_{VL}\|_{H_h\to H_h}/\|W_{VL}\|$",
        ),
        (
            "adjoint_relative_error_h",
            "adjoint_error_vs_M",
            r"$\|P_M-P_{VL}\|_{H_h}/\|P_{VL}\|_{H_h}$",
        ),
    ):
        fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
        ax.loglog(sizes, table[metric], "o-", label="Simpson / Van Loan")
        anchor = max(0, len(table) - 3)
        guide = (
            float(table[metric].iloc[anchor])
            * (sizes[anchor] / sizes.astype(float)) ** 4
        )
        ax.loglog(sizes, guide, "--", color="#888888", label=r"Referencia $M^{-4}$")
        ax.set(
            xlabel="Subintervalos de cuadratura M",
            ylabel=label,
            title="Convergencia con N fijo, mu=0.2",
        )
        ax.grid(alpha=0.25, which="both")
        ax.legend()
        fig.savefig(output_dir / f"{name}.png", dpi=160)
        plt.close(fig)
    x, n = reference.grid.interior_points, reference.grid.n
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True, constrained_layout=True)
    for k, ax in enumerate(axes):
        ax.plot(x, reference.final_adjoint[k * n : (k + 1) * n], label="Van Loan", lw=2)
        ax.plot(
            x,
            candidate.final_adjoint[k * n : (k + 1) * n],
            "--",
            label=f"Simpson M={candidate.gramian_info.effective_subintervals}",
        )
        ax.set_ylabel(f"p{k + 1}")
        ax.grid(alpha=0.2)
        ax.legend()
    axes[-1].set_xlabel("x")
    fig.suptitle("Adjunto terminal, mu=0.2")
    fig.savefig(output_dir / "adjoint_simpson_vs_van_loan.png", dpi=160)
    plt.close(fig)

    states = [reconstruct_final_state(s) for s in (reference, candidate)]
    independent = reconstruct_final_state(replace(candidate, gramian=reference.gramian))
    targets = (reference.fields.target_displacement, reference.fields.target_velocity)
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True, constrained_layout=True)
    for k, ax in enumerate(axes):
        ax.plot(x, targets[k], "--", color="#333333", label="Target físico")
        for state, label in zip(states, ("Van Loan", "Simpson"), strict=True):
            ax.plot(x, state[k * n : (k + 1) * n], label=label)
        ax.plot(
            x,
            independent[k * n : (k + 1) * n],
            ":",
            label="Control Simpson evaluado con W de referencia",
        )
        ax.set_ylabel("desplazamiento" if k == 0 else "velocidad")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    axes[-1].set_xlabel("x")
    fig.suptitle("Estado físico final: rampa y respuesta afín conservadas")
    fig.savefig(output_dir / "terminal_state_simpson_vs_van_loan.png", dpi=160)
    plt.close(fig)

    times, control_ref = reconstruct_control(reference, n_time=81)
    _, control_simpson = reconstruct_control(candidate, n_time=81)
    difference = control_simpson - control_ref
    limit = max(float(np.max(np.abs(control_ref))), 1e-15)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), constrained_layout=True)
    for ax, values, title, bound in zip(
        axes,
        (control_ref, control_simpson, difference),
        ("Control Van Loan", "Control Simpson", "Diferencia Simpson - Van Loan"),
        (limit, limit, max(float(np.max(np.abs(difference))), 1e-15)),
        strict=True,
    ):
        mesh = ax.pcolormesh(
            x, times, values, shading="auto", cmap="RdBu_r", vmin=-bound, vmax=bound
        )
        ax.set(xlabel="x", ylabel="t", title=title)
        fig.colorbar(mesh, ax=ax)
    fig.savefig(output_dir / "control_simpson_vs_van_loan.png", dpi=160)
    plt.close(fig)


# sinc plots


def plot_sinc_benchmark(table, reference, independent, candidate, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    for error, title, filename in (
        (
            "gramian_relative_operator_error",
            "Error operatorial relativo del Gramiano",
            "sinc_gramian_error_vs_n",
        ),
        (
            "adjoint_relative_error_h",
            "Error relativo del adjunto en H_h",
            "sinc_adjoint_error_vs_n",
        ),
    ):
        fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
        for strip, rows in table.groupby("gramian_sinc_strip_half_width"):
            n = rows.gramian_sinc_n.to_numpy(dtype=float)
            ax.loglog(n, rows[error], "o--", label=f"Van Loan; d_strip={strip:.5g}")
            line = ax.loglog(
                n,
                rows[f"lyapunov_{error}"],
                "o-",
                label=f"Lyapunov; d_strip={strip:.5g}",
            )
            if len(rows) >= 3 and rows[f"lyapunov_{error}"].iloc[-1] < 1e-8:
                anchor = len(rows) - 3
                fine_n = n[anchor:]
                scale = float(rows[f"lyapunov_{error}"].iloc[anchor])
                guide = scale * np.exp(
                    -np.sqrt(2 * np.pi * strip * fine_n)
                    + np.sqrt(2 * np.pi * strip * fine_n[0])
                )
                ax.loglog(
                    fine_n,
                    guide,
                    ":",
                    color=line[0].get_color(),
                    alpha=0.7,
                    label=f"Guía raíz-exponencial, régimen fino; d_strip={strip:.5g}",
                )
        ax.set(
            xlabel="Truncamiento Sinc n (2n+2 nodos)",
            ylabel=title,
            title="N=100, mu=0.2, damping físico=10",
        )
        ax.grid(alpha=0.2, which="both")
        ax.legend(fontsize=8)
        fig.savefig(output_dir / f"{filename}.png", dpi=160)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    for strip, rows in table.groupby("gramian_sinc_strip_half_width"):
        ax.loglog(
            rows.gramian_assembly_seconds,
            rows.lyapunov_gramian_relative_operator_error,
            "o-",
            label=f"d_strip={strip:.5g}",
        )
    ax.set(
        xlabel="Tiempo de ensamblaje W (s)",
        ylabel="Error relativo W frente al chequeo Lyapunov",
        title="Costo y precisión de Sinc",
    )
    ax.legend()
    ax.grid(alpha=0.2, which="both")
    fig.savefig(output_dir / "sinc_time_vs_error.png", dpi=160)
    plt.close(fig)
    if candidate is None:
        return
    n = reference.grid.n
    x = reference.grid.interior_points
    for attribute, filename, title in (
        ("adjoint", "sinc_vs_van_loan_adjoint", "Adjunto terminal"),
        ("state", "sinc_vs_van_loan_terminal_state", "Estado físico terminal"),
    ):
        fig, axes = plt.subplots(
            2, 1, figsize=(9, 7), sharex=True, constrained_layout=True
        )
        for solution, label, style in (
            (reference, "Van Loan", "-"),
            (independent, "Chequeo Lyapunov", ":"),
            (candidate, "Sinc", "--"),
        ):
            values = (
                solution.final_adjoint
                if attribute == "adjoint"
                else reconstruct_final_state(solution)
            )
            for k, ax in enumerate(axes):
                ax.plot(x, values[k * n : (k + 1) * n], style, label=label)
                ax.set_ylabel(f"componente {k + 1}")
                ax.grid(alpha=0.2)
                ax.legend()
        axes[-1].set_xlabel("x")
        fig.suptitle(f"{title}, mu=0.2, damping=10")
        fig.savefig(output_dir / f"{filename}.png", dpi=160)
        plt.close(fig)
