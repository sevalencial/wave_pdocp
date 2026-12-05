"""Figuras de casos y campañas a partir de soluciones o snapshots existentes."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .fom import FOMSolution, reconstruct_control, reconstruct_final_state

# parametric plots


def plot_representative_final_states(
    samples, grid, selected, output_path: Path
) -> None:
    """Compare stored controlled states with their targets, separately from adjoints."""
    snapshot_index = {int(i): j for j, i in enumerate(samples["sample_id"])}
    indices = [
        snapshot_index[i]
        for i in selected
        if i in snapshot_index and samples["status"][snapshot_index[i]] != "FAIL"
    ]
    if not indices:
        return

    fig, axes = plt.subplots(
        2, 1, figsize=(10, 8), sharex=True, constrained_layout=True
    )
    colors = plt.cm.viridis(np.linspace(0.05, 0.95, len(indices)))
    for k, (ax, target_name, ylabel) in enumerate(
        zip(
            axes,
            ("target_displacement", "target_velocity"),
            (r"Desplazamiento $y_\mu^*(T,x)$", r"Velocidad $v_\mu^*(T,x)$"),
            strict=True,
        )
    ):
        control_points = grid.interior_points[samples["control_mask"][indices[0]] > 0.0]
        common_mask = np.all(
            samples["control_mask"][indices] == samples["control_mask"][indices[0]]
        )
        if control_points.size and common_mask:
            ax.axvspan(
                control_points[0],
                control_points[-1],
                color="#9aabb8",
                alpha=0.13,
                label="soporte del control",
                zorder=0,
            )
        targets = samples[target_name][indices]
        common_target = np.all(targets == targets[0])
        target_symbol = "y" if k == 0 else "v"
        if common_target:
            ax.plot(
                grid.interior_points,
                targets[0],
                "--",
                color="#252525",
                lw=2.4,
                zorder=5,
                label=rf"Target común ${target_symbol}^T(x)$",
            )
        for j, color in zip(indices, colors, strict=True):
            mu_label = f"{samples['mu'][j, 0]:.4f}"
            ax.plot(
                grid.interior_points,
                samples["final_state"][j, k * grid.n : (k + 1) * grid.n],
                color=color,
                lw=1.7,
                label=rf"Estado $\mu={mu_label}$",
            )
            if not common_target:
                ax.plot(
                    grid.interior_points,
                    samples[target_name][j],
                    color=color,
                    ls="--",
                    lw=2,
                    label=rf"Target $\mu={mu_label}$",
                )
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.2)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if k == 0:
            ax.legend(ncols=3 if common_target else 2, fontsize=8, loc="lower center")
        else:
            ax.legend(
                ncols=3 if common_target else 2,
                fontsize=8,
                loc="upper center",
                bbox_to_anchor=(0.5, -0.16),
            )
    axes[1].set_xlabel("x")
    axes[1].ticklabel_format(axis="y", style="sci", scilimits=(-3, 3))
    fig.suptitle(
        "Estados finales bajo control frente al target\nParámetros representativos",
        fontsize=14,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_campaign(table, samples, grid, refinement, selected, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("adjoint_norm", r"$\|P^T\|_{H_h}$", False),
        ("terminal_error", "Error terminal en H_h", False),
        ("displacement_l2_error", "Error de desplazamiento en L2_h", False),
        ("control_energy", "Energía del control", False),
        ("optimal_cost", "Costo óptimo", False),
        ("gramian_condition_number", "Condición del Gramiano en H_h", True),
        ("system_condition_number", "Condición del sistema en H_h", True),
        ("gramian_min_eigenvalue", "Autovalor mínimo del Gramiano", False),
        ("state_spectral_abscissa", "Máxima parte real de espectro de A", False),
        (
            "local_parameter_lipschitz_indicator",
            "Sensibilidad local del adjunto",
            False,
        ),
        ("relative_snapshot_change", "Cambio relativo entre adjuntos", False),
        ("relative_residual", "Residual algebraico relativo", True),
        ("optimality_relative_error", "Error relativo de optimalidad", True),
    ]
    n_rows = int(np.ceil(len(specs) / 3))
    fig, axes = plt.subplots(
        n_rows, 3, figsize=(14, 3.3 * n_rows), constrained_layout=True
    )
    for ax, (key, title, logarithmic) in zip(axes.flat, specs):
        values = table[key].to_numpy(dtype=float).copy()
        values[~np.isfinite(values)] = np.nan
        ax.plot(table.mu, values, color="#286db0", lw=1.6)
        for status, color, marker in [
            ("WARNING", "#d27c13", "o"),
            ("FAIL", "#ba3030", "x"),
        ]:
            mask = table.status == status
            ax.scatter(
                table.loc[mask, "mu"], values[mask], color=color, marker=marker, s=28
            )
        if logarithmic and np.any(values > 0):
            ax.set_yscale("log")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(r"$\mu$")
        ax.grid(alpha=0.2)
        ax.tick_params(labelsize=8)
    for ax in axes.flat[len(specs) :]:
        ax.set_visible(False)
    counts = table.status.value_counts()
    fig.suptitle(
        f"Barrido de amplitud de c(x) — PASS {counts.get('PASS', 0)}, WARNING {counts.get('WARNING', 0)}, FAIL {counts.get('FAIL', 0)}",
        fontsize=15,
    )
    fig.savefig(output_dir / "diagnostics_vs_mu.png", dpi=160)
    plt.close(fig)

    if len(samples["sample_id"]) > 0:
        snapshot_index = {int(i): j for j, i in enumerate(samples["sample_id"])}
        first = next(iter(snapshot_index.values()))
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
        axes[0].plot(
            grid.interior_points,
            samples["initial_displacement"][first],
            color="#286db0",
        )
        axes[0].set(title="Desplazamiento inicial", xlabel="x")
        axes[1].plot(
            grid.interior_points,
            samples["target_displacement"][first],
            color="#eb6834",
        )
        axes[1].set(title="Target de desplazamiento", xlabel="x")
        axes[2].step(
            grid.interior_points,
            samples["control_mask"][first],
            where="mid",
            color="#477c58",
        )
        axes[2].set(title="Máscara de control", xlabel="x", ylim=(-0.05, 1.1))
        for ax in axes:
            ax.grid(alpha=0.2)
        fig.savefig(output_dir / "initial_target_control_region.png", dpi=160)
        plt.close(fig)

        fields = np.full((len(table), 2 * grid.n), np.nan)
        for j, row in table.iterrows():
            if row.sample_id in snapshot_index and row.status != "FAIL":
                fields[j] = samples["final_adjoint"][snapshot_index[row.sample_id]]
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
        for k, ax in enumerate(axes):
            data = fields[:, k * grid.n : (k + 1) * grid.n]
            finite = data[np.isfinite(data)]
            vmax = max(float(np.max(np.abs(finite))) if finite.size else 0.0, 1e-15)
            mesh = ax.pcolormesh(
                grid.interior_points,
                table.mu,
                np.ma.masked_invalid(data),
                shading="auto",
                cmap="RdBu_r",
                vmin=-vmax,
                vmax=vmax,
            )
            fig.colorbar(mesh, ax=ax, label=f"p{k + 1}")
            ax.set(
                xlabel="x",
                ylabel=r"$\mu$",
                title=f"Componente p{k + 1} del adjunto terminal",
            )
        fig.savefig(output_dir / "adjoint_manifold.png", dpi=160)
        plt.close(fig)

        fig, axes = plt.subplots(
            2, 1, figsize=(9, 7), sharex=True, constrained_layout=True
        )
        for i, color in zip(
            selected,
            plt.cm.viridis(np.linspace(0.05, 0.95, len(selected))),
            strict=True,
        ):
            if i not in snapshot_index:
                continue
            j = snapshot_index[i]
            for k, ax in enumerate(axes):
                ax.plot(
                    grid.interior_points,
                    samples["final_adjoint"][j, k * grid.n : (k + 1) * grid.n],
                    color=color,
                    label=f"mu={samples['mu'][j, 0]:.4f}",
                )
                ax.set_ylabel(f"p{k + 1}")
                ax.grid(alpha=0.2)
        axes[0].legend(ncols=2, fontsize=8)
        axes[1].set_xlabel("x")
        fig.suptitle("Adjuntos de los parámetros representativos")
        fig.savefig(output_dir / "representative_adjoints.png", dpi=160)
        plt.close(fig)

        plot_representative_final_states(
            samples,
            grid,
            selected,
            output_dir / "representative_final_states_vs_target.png",
        )

    if not refinement.empty:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
        for _, rows in refinement.groupby("sample_id"):
            for ax, column, ylabel in (
                (axes[0], "relative_adjoint_difference", "Diferencia relativa en H_h"),
                (
                    axes[1],
                    "relative_adjoint_difference_l2",
                    "Diferencia relativa en L2_h",
                ),
            ):
                valid = rows.dropna(subset=[column])
                if not valid.empty:
                    ax.loglog(
                        valid.n_interior,
                        valid[column],
                        "o-",
                        label=f"mu={valid.mu.iloc[0]:.4f}",
                    )
                ax.set(xlabel="N de la malla fina", ylabel=ylabel)
                ax.grid(alpha=0.25, which="both")
        axes[0].set_title("Refinamiento del adjunto en H_h")
        axes[1].set_title("Refinamiento del adjunto en L2_h")
        axes[0].legend(ncols=2, fontsize=8)
        axes[1].legend(ncols=2, fontsize=8)
        fig.savefig(output_dir / "mesh_refinement.png", dpi=160)
        plt.close(fig)


# local case plots


def plot_local_control_case(solution: FOMSolution, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    grid, fields, n = solution.grid, solution.fields, solution.grid.n
    x = grid.interior_points
    support = x[fields.control_mask > 0.0]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    axes[0].plot(x, fields.initial_displacement, color="#286db0", lw=2)
    axes[0].set(title="Desplazamiento inicial", xlabel="x", ylabel=r"$y^0(x)$")
    axes[1].plot(x, fields.target_displacement, color="#eb6834", lw=2)
    axes[1].set(title="Desplazamiento objetivo", xlabel="x", ylabel=r"$y^T(x)$")
    axes[2].step(x, fields.control_mask, where="mid", color="#477c58", lw=2)
    axes[2].set(
        title="Control distribuido localizado",
        xlabel="x",
        ylabel=r"$m(x)$",
        ylim=(-0.05, 1.1),
    )
    for ax in axes:
        ax.set_xlim(0, grid.length)
        ax.grid(alpha=0.2)
    fig.savefig(output_dir / "initial_target_control_region.png", dpi=160)
    plt.close(fig)

    boundary_times = np.linspace(0.0, solution.final_time, 201)
    tau = boundary_times / solution.final_time
    right_trace = solution.right_boundary_final_value * (3.0 * tau**2 - 2.0 * tau**3)
    fig, ax = plt.subplots(figsize=(8, 3.5), constrained_layout=True)
    ax.plot(boundary_times, right_trace, color="#7a4e9b", lw=2, label=r"$y(L,t)$")
    ax.plot(
        boundary_times,
        np.zeros_like(boundary_times),
        color="#777777",
        ls="--",
        label=r"$y(0,t)$",
    )
    ax.set(xlabel="t", ylabel="valor de frontera", title="Trazas de Dirichlet")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    fig.savefig(output_dir / "boundary_trace.png", dpi=160)
    plt.close(fig)

    final_state = reconstruct_final_state(solution)
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True, constrained_layout=True)
    axes[0].plot(x, fields.target_displacement, "--", color="#eb6834", label="target")
    axes[0].plot(x, final_state[:n], color="#286db0", label="estado final")
    axes[0].set_ylabel("desplazamiento")
    axes[1].plot(x, fields.target_velocity, "--", color="#eb6834", label="target")
    axes[1].plot(x, final_state[n:], color="#286db0", label="estado final")
    axes[1].set(xlabel="x", ylabel="velocidad")
    for ax in axes:
        if support.size:
            ax.axvspan(support[0], support[-1], color="#9aabb8", alpha=0.15)
        ax.grid(alpha=0.2)
        ax.legend(frameon=False)
    fig.suptitle("Estado final controlado frente al target")
    fig.savefig(output_dir / "final_state_vs_target.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
    ax.plot(x, solution.final_adjoint[:n], label=r"$p_1^T$", color="#286db0")
    ax.plot(x, solution.final_adjoint[n:], label=r"$p_2^T$", color="#eb6834")
    ax.set(xlabel="x", ylabel=r"$P_T$", title="Adjunto terminal")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    fig.savefig(output_dir / "final_adjoint.png", dpi=160)
    plt.close(fig)

    times, control = reconstruct_control(solution)
    vmax = max(float(np.max(np.abs(control))), 1e-15)
    fig, ax = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
    mesh = ax.pcolormesh(
        x, times, control, shading="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax
    )
    if support.size:
        ax.axvspan(support[0], support[-1], color="#b5c4ce", alpha=0.2)
    ax.set(xlabel="x", ylabel="t", title="Control reconstruido")
    fig.colorbar(mesh, ax=ax, label="u(t,x)")
    fig.savefig(output_dir / "control_u.png", dpi=160)
    plt.close(fig)


def plot_coefficients(solution: FOMSolution, out_path: str) -> None:
    grid = solution.grid
    fields = solution.fields
    fig, axes = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
    axes[0].plot(
        grid.half_points,
        fields.wave_speed_half,
        color="#2a78d6",
        label="c(x), semipuntos",
    )
    axes[0].set_ylabel("velocidad c(x)")
    axes[1].plot(
        grid.interior_points, fields.damping, color="#eb6834", label="d(x), nodos"
    )
    axes[1].set_ylabel("amortiguamiento d(x)")
    axes[1].set_xlabel("x")
    for ax in axes:
        ax.set_xlim(0.0, grid.length)
        ax.legend(frameon=False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("Coeficientes espaciales del caso evaluado")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_variable_case(solution: FOMSolution, output_dir: Path) -> None:
    """Figuras del ejemplo histórico; reutiliza la reconstrucción general."""
    plot_local_control_case(solution, output_dir)
    (output_dir / "final_adjoint.png").replace(output_dir / "p_t.png")
    plot_coefficients(solution, output_dir / "coefficients.png")
