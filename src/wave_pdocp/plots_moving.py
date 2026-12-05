"""Figuras del actuador móvil: máscaras, controles, sensibilidad y resolución espacial."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .fom import reconstruct_control

# moving control plots


def plot_moving_study(actuator, solutions, pairs, convergence, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    x = np.linspace(0, 1, 2001)
    for ax, (mu, solution) in zip(axes.flat, solutions.items(), strict=True):
        a, b = actuator.interval(mu)
        ax.plot(x, actuator.mask(x, mu), label=rf"$\mu={mu:g}$")
        ax.scatter(solution.grid.interior_points, solution.fields.control_mask, s=8)
        ax.axvspan(
            a + actuator.transition_width,
            b - actuator.transition_width,
            alpha=0.12,
            color="green",
            label="meseta",
        )
        ax.axvline(a, color="gray", ls="--")
        ax.axvline(b, color="gray", ls="--")
        ax.set(
            xlabel="x",
            ylabel=r"$m_\mu^\varepsilon(x)$",
            ylim=(-0.05, 1.08),
            title=f"a={a:.3f}, b={b:.3f}",
        )
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    fig.savefig(output / "moving_masks.png", dpi=160)
    plt.close(fig)

    mus = np.linspace(0, 0.3, 201)
    fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
    heat = np.stack([actuator.mask(x, mu) for mu in mus])
    mesh = ax.pcolormesh(x, mus, heat, shading="auto", vmin=0, vmax=1, cmap="viridis")
    ax.set(
        xlabel="x",
        ylabel=r"$\mu$",
        title=rf"Máscara móvil; $\varepsilon={actuator.transition_width:g}$",
    )
    fig.colorbar(mesh, ax=ax, label="m")
    fig.savefig(output / "mask_parameter_heatmap.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    for ax, key in zip(axes, ("D_B", "D_W", "D_P"), strict=True):
        ax.scatter(pairs.distance, pairs[key], s=28)
        ax.set(xscale="log", xlabel=r"$|\mu-\nu|$", ylabel=key)
        ax.grid(alpha=0.2)
    axes[0].axhline(
        actuator.lipschitz_bound,
        ls="--",
        color="red",
        label=f"cota B={actuator.lipschitz_bound:g}",
    )
    axes[0].legend(fontsize=8)
    axes[2].scatter(
        pairs.distance,
        pairs.empirical_D_P_contamination,
        marker="x",
        label="contaminación estimada",
    )
    axes[2].set_yscale("log")
    axes[2].legend(fontsize=8)
    fig.savefig(output / "parameter_lipschitz_ratios.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    controls = {
        mu: reconstruct_control(solution, n_time=51)
        for mu, solution in solutions.items()
    }
    vmax = max(np.max(np.abs(values)) for _, values in controls.values())
    for ax, (mu, solution) in zip(axes.flat, solutions.items(), strict=True):
        times, u = controls[mu]
        # These are samples of exact exponentials, not a time integration scheme.
        mesh = ax.pcolormesh(
            solution.grid.interior_points,
            times,
            u,
            shading="auto",
            cmap="RdBu_r",
            vmin=-vmax,
            vmax=vmax,
        )
        a, b = actuator.interval(mu)
        ax.axvline(a, color="black", ls="--", lw=0.8)
        ax.axvline(b, color="black", ls="--", lw=0.8)
        ax.set(
            xlabel="x", ylabel="t", title=rf"$\mu={mu:g}$; soporte $({a:.3f},{b:.3f})$"
        )
    fig.colorbar(mesh, ax=axes, label="u(t,x)")
    fig.savefig(output / "moving_controls.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, key, label in zip(
        axes,
        (
            "lyapunov_gramian_relative_operator_error",
            "lyapunov_adjoint_relative_error_h",
        ),
        ("W", "P"),
        strict=True,
    ):
        ax.loglog(convergence.n, convergence[key], "o-", label="Lyapunov")
        ax.axhline(1e-8, color="red", ls="--", label="tolerancia")
        ax.set(
            xlabel="n Sinc",
            ylabel=f"error relativo {label}",
            title=f"Convergencia {label}",
        )
        ax.grid(alpha=0.2)
        ax.legend()
    fig.savefig(output / "sinc_convergence.png", dpi=160)
    plt.close(fig)


def plot_moving_spatial(table, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    for mu, rows in table.groupby("mu"):
        for ax, key in zip(
            axes[:2],
            ("relative_adjoint_difference_h", "relative_adjoint_difference_l2"),
            strict=True,
        ):
            valid = rows.dropna(subset=[key])
            ax.plot(valid.n_interior, valid[key], "o-", label=f"mu={mu:g}")
        axes[2].plot(
            rows.n_interior, rows.left_transition_nodes, "o-", label=f"izq mu={mu:g}"
        )
        axes[2].plot(
            rows.n_interior, rows.right_transition_nodes, "x--", label=f"der mu={mu:g}"
        )
    for ax, title in zip(
        axes,
        (
            "Diferencia espacial H_h",
            "Diferencia espacial L2_h",
            "Nodos en cada transición",
        ),
        strict=True,
    ):
        ax.set(xlabel="N", title=title)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=7)
    fig.savefig(output / "spatial_refinement.png", dpi=160)
    plt.close(fig)
