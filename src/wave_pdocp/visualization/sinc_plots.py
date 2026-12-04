from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ..fom.reconstruction import reconstruct_final_state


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
                    fine_n, guide, ":", color=line[0].get_color(), alpha=0.7,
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
