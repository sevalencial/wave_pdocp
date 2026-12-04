from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ..fom.reconstruction import reconstruct_control, reconstruct_final_state
from ..fom.solution import FOMSolution


def plot_local_control_case(solution: FOMSolution, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    grid, fields, n = solution.grid, solution.fields, solution.grid.n
    x = grid.interior_points
    support = x[fields.control_mask > 0.0]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    axes[0].plot(x, fields.initial_displacement, color="#286db0", lw=2)
    axes[0].set(title="Desplazamiento inicial", xlabel="x", ylabel=r"$y^0(x)$")
    axes[1].plot(x, fields.target_displacement, color="#eb6834", lw=2)
    axes[1].set(title="Target lineal", xlabel="x", ylabel=r"$y^T(x)$")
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
    ax.plot(boundary_times, np.zeros_like(boundary_times), color="#777777", ls="--", label=r"$y(0,t)$")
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
