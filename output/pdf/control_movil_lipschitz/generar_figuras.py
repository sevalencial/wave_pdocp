"""Figuras del informe, a partir de artefactos existentes; no repite campañas.

Ejecutar desde el repositorio con su .venv. Los controles se vuelven a
muestrear solo para visualización, usando los adjuntos Sinc ya almacenados.
Las figuras PDF y datos quedan junto al fuente LaTeX para compilarlo aparte.
"""

import hashlib
import json
import shutil
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from wave_pdocp.fom.reconstruction import reconstruct_control
from wave_pdocp.fom.solver import FOMSolver
from wave_pdocp.io.config import load_sweep_config
from wave_pdocp.io.dataset_io import read_dataset
from wave_pdocp.orchestration.parameter_sweep import ParameterSweepExperiment

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = ROOT / "outputs/local_control_linear_target_damping10_moving_smooth_sinc"
EXTRA = ROOT / "outputs/local_control_linear_target_damping10_moving_smooth_eps025_sinc"
FIG = HERE / "figuras"
DATA = HERE / "datos"
FIG.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5,
    "axes.titlesize": 10, "axes.labelsize": 9.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True,
    "grid.alpha": .18, "lines.linewidth": 1.6,
    "pdf.fonttype": 42, "savefig.facecolor": "white",
})
COLORS = ["#21618C", "#148F77", "#C17A16", "#8E447B"]
SOURCES = {}


def source(path):
    SOURCES[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return path


def table(path, name):
    source(path)
    shutil.copyfile(path, DATA / name)
    return pd.read_csv(path)


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=.04)
    fig.savefig(FIG / f"{name}.png", dpi=150, bbox_inches="tight", pad_inches=.04)
    plt.close(fig)


samples, metadata, _ = read_dataset(source(BASE / "validated_snapshots.h5"))
metrics = table(ROOT / "outputs/metrics/fom_local_control_linear_target_damping10_moving_smooth_sinc.csv", "campana_100.csv")
conv = table(BASE / "quadrature_benchmark/convergence_mu_0.2000.csv", "convergencia.csv")
pairs = table(BASE / "parameter_lipschitz/pairs.csv", "pares_eps005.csv")
pairs2 = table(EXTRA / "parameter_lipschitz/pairs.csv", "pares_eps0025.csv")
spatial = table(BASE / "spatial_benchmark/spatial_differences.csv", "diferencias_espaciales.csv")
quadmesh = table(BASE / "spatial_benchmark/quadrature_by_mesh.csv", "cuadratura_por_malla.csv")
smoke = table(BASE / "quadrature_benchmark/smoke_test.csv", "cuatro_parametros.csv")
for path, name in [
    (BASE / "summary.json", "resumen_campana.json"),
    (BASE / "quadrature_benchmark/independent_campaign_adjoint_check.json", "auditoria_independiente.json"),
    (BASE / "quadrature_benchmark/smooth_vs_fixed_binary.json", "comparacion_binaria.json"),
    (BASE / "quadrature_benchmark/summary.json", "calificacion.json"),
    (EXTRA / "quadrature_benchmark/summary.json", "calificacion_eps0025.json"),
]:
    source(path)
    shutil.copyfile(path, DATA / name)

config_path = ROOT / "configs/local_control_linear_target_damping10_moving_smooth_sinc.yaml"
config = load_sweep_config(source(config_path))
experiment = ParameterSweepExperiment(config, ROOT)
law = config.control.actuator()
mus = (0., .1, .2, .3)
indices = [int(np.argmin(abs(samples["mu"][:, 0] - mu))) for mu in mus]
x = experiment.grid.interior_points
xx = np.linspace(0, 1, 1501)

# Geometría: curva analítica y valores nodales ya guardados.
fig, axes = plt.subplots(2, 2, figsize=(7.3, 3.9), layout="constrained")
for ax, mu, j, color in zip(axes.flat, mus, indices, COLORS, strict=True):
    a, b = law.interval(mu)
    ax.plot(xx, law.mask(xx, mu), color=color)
    ax.scatter(x, samples["control_mask"][j], s=7, color=color, zorder=3)
    ax.axvspan(a+.05, b-.05, color=color, alpha=.09)
    ax.axvline(a, color="gray", ls="--", lw=.8)
    ax.axvline(b, color="gray", ls="--", lw=.8)
    ax.set(xlabel="x", ylabel="m(x)", ylim=(-.04, 1.08),
           title=rf"$\mu={mu:g}$: $a={a:.3f}$, $b={b:.3f}$")
save(fig, "mascaras")

fig, ax = plt.subplots(figsize=(7.3, 2.1), layout="constrained")
im = ax.pcolormesh(x, samples["mu"][:, 0], samples["control_mask"],
                   shading="auto", cmap="viridis", vmin=0, vmax=1, rasterized=True)
ax.plot(samples["a_mu"], samples["mu"][:, 0], "w--", lw=.9)
ax.plot(samples["b_mu"], samples["mu"][:, 0], "w--", lw=.9)
ax.set(xlabel="x", ylabel=r"$\mu$")
fig.colorbar(im, ax=ax, label="m")
save(fig, "mapa_mascara")

# A y B se ensamblan con el FOM existente. Se usa exclusivamente P Sinc
# archivado, sustituyendo el P de la solución auxiliar Van Loan.
control_file = DATA / "controles_para_visualizacion.npz"
if control_file.exists():
    controls = np.load(control_file)["controls"]
    times = np.load(control_file)["times"]
else:
    controls = []
    for j in indices:
        mu = float(samples["mu"][j, 0])
        solution = FOMSolver(experiment.grid, 2., 100.).solve(experiment.family(mu))
        np.testing.assert_allclose(solution.fields.control_mask, samples["control_mask"][j], atol=1e-14)
        solution = replace(solution, final_adjoint=samples["final_adjoint"][j])
        times, u = reconstruct_control(solution, n_time=51)
        assert np.all(u[:, samples["control_mask"][j] == 0] == 0)
        controls.append(u)
    controls = np.stack(controls)
    np.savez_compressed(control_file, controls=controls, times=times, x=x, mu=samples["mu"][indices, 0])
fig, axes = plt.subplots(2, 2, figsize=(7.3, 4.3), layout="constrained")
vmax = float(np.max(abs(controls)))
for ax, mu, u in zip(axes.flat, mus, controls, strict=True):
    im = ax.pcolormesh(x, times, u, cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                       shading="auto", rasterized=True)
    a, b = law.interval(mu)
    ax.axvline(a, color="#333333", ls="--", lw=.8)
    ax.axvline(b, color="#333333", ls="--", lw=.8)
    ax.set(xlabel="x", ylabel="t", title=rf"$\mu={mu:g}$")
    ax.grid(False)
fig.colorbar(im, ax=axes, label="u(t,x)", shrink=.88)
save(fig, "controles")

fig, axes = plt.subplots(1, 2, figsize=(7.3, 2.7), layout="constrained")
for k, ax in enumerate(axes):
    values = samples["final_adjoint"][:, k*100:(k+1)*100]
    vmax = np.max(abs(values))
    im = ax.pcolormesh(x, samples["mu"][:, 0], values, cmap="RdBu_r",
                       vmin=-vmax, vmax=vmax, shading="auto", rasterized=True)
    ax.set(xlabel="x", ylabel=r"$\mu$", title=f"Componente p{k+1}")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label=f"p{k+1}")
save(fig, "mapa_adjuntos")

fig, axes = plt.subplots(1, 2, figsize=(7.3, 2.6), layout="constrained")
for k, ax in enumerate(axes):
    for mu, j, color in zip(mus, indices, COLORS, strict=True):
        ax.plot(x, samples["final_adjoint"][j, k*100:(k+1)*100], color=color, label=rf"$\mu={mu:g}$")
    ax.set(xlabel="x", ylabel=f"p{k+1}")
    ax.legend(ncols=2)
save(fig, "perfiles_adjuntos")

fig, axes = plt.subplots(2, 1, figsize=(7.3, 3.8), sharex=True, layout="constrained")
axes[0].plot(x, x, "k--", label="objetivo y=x", lw=1.7)
axes[1].axhline(0, color="black", ls="--", label="objetivo v=0", lw=1.7)
for mu, j, color in zip(mus, indices, COLORS, strict=True):
    for k, ax in enumerate(axes):
        ax.plot(x, samples["final_state"][j, k*100:(k+1)*100], color=color, label=rf"$\mu={mu:g}$")
axes[0].set(ylabel="y(T,x)")
axes[1].set(xlabel="x", ylabel="v(T,x)")
for ax in axes:
    ax.legend(ncols=5, loc="upper left", fontsize=7.5)
save(fig, "estados_finales")

fig, axes = plt.subplots(1, 2, figsize=(7.3, 2.6), layout="constrained")
for ax, key, symbol in zip(axes,
    ["lyapunov_gramian_relative_operator_error", "lyapunov_adjoint_relative_error_h"],
    ["W", "P"], strict=True):
    ax.loglog(conv.n, conv[key], "o-", color=COLORS[0], label="vs. Lyapunov")
    ax.axhline(1e-8, color=COLORS[2], ls="--", label="tolerancia 1e-8")
    ax.set(xlabel="n Sinc", ylabel=f"Error relativo de {symbol}")
    ax.set_xticks([1024, 2048, 4096], ["1024", "2048", "4096"])
    ax.minorticks_off()
    ax.legend(fontsize=7.5)
save(fig, "convergencia_sinc")

specs = [
    ("adjoint_norm",r"$\|P^T\|_{H_h}$"),
    ("terminal_error",r"Error terminal $H_h$"),
    ("displacement_l2_error",r"Error desplazamiento $L_h^2$"),
    ("control_energy","Energía del control"),
    ("optimal_cost","Costo óptimo"),
    ("cost_reduction","Reducción de costo (%)"),
]
fig, axes = plt.subplots(2, 3, figsize=(7.3, 4.1), layout="constrained")
for ax, (key, label) in zip(axes.flat, specs, strict=True):
    y = metrics[key] * (100 if key == "cost_reduction" else 1)
    ax.plot(metrics.mu, y, color=COLORS[0])
    ax.set(xlabel=r"$\mu$", title=label)
    ax.ticklabel_format(axis="y", style="plain", useOffset=False)
save(fig, "desempeno")

specs = [
    ("gramian_condition_number",r"$\kappa(W)$",True),
    ("system_condition_number",r"$\kappa(I+\beta W)$",False),
    ("gramian_min_eigenvalue",r"$\lambda_{\min}(W)$",False),
    ("state_spectral_abscissa",r"$\max\operatorname{Re}\lambda(A)$",False),
]
fig, axes = plt.subplots(2, 2, figsize=(7.3, 3.5), layout="constrained")
for ax, (key, label, log) in zip(axes.flat, specs, strict=True):
    ax.plot(metrics.mu, metrics[key], color=COLORS[0])
    if log:
        ax.set_yscale("log")
    ax.set(xlabel=r"$\mu$", title=label)
save(fig, "condicionamiento")

fig, axes = plt.subplots(1, 2, figsize=(7.3, 1.9), layout="constrained")
for ax, key, title in zip(axes, ["relative_residual","optimality_relative_error"],
                          ["Residual algebraico", "Identidad de optimalidad"], strict=True):
    ax.semilogy(metrics.mu, metrics[key], color=COLORS[0])
    ax.axhline(1e-9, ls="--", color=COLORS[2], label="umbral 1e-9")
    ax.set(xlabel=r"$\mu$", title=title)
    ax.legend(fontsize=7)
save(fig, "residuos")

fig, axes = plt.subplots(1, 3, figsize=(7.3, 2.5), layout="constrained")
for ax, key in zip(axes, ["D_B","D_W","D_P"], strict=True):
    ax.scatter(pairs.distance, pairs[key], s=20, color=COLORS[0])
    ax.set(xscale="log", xlabel=r"$|\mu-\nu|$", ylabel=key)
axes[0].axhline(18.75, ls="--", color=COLORS[2], label="cota 18.75")
axes[0].legend(fontsize=7)
save(fig, "sensibilidad")

fig, axes = plt.subplots(1, 3, figsize=(7.3, 2.5), layout="constrained")
for ax, key in zip(axes, ["D_B","D_W","D_P"], strict=True):
    ax.scatter(pairs.distance, pairs[key], s=22, color=COLORS[0], label="eps=0.05")
    ax.scatter(pairs2.distance, pairs2[key], s=25, color=COLORS[2], marker="x", label="eps=0.025")
    ax.set(xscale="log", xlabel=r"$|\mu-\nu|$", ylabel=key)
    ax.legend(fontsize=6.8)
save(fig, "comparacion_eps")

fig, axes = plt.subplots(1, 3, figsize=(7.3, 2.5), layout="constrained")
for mu, color in zip((0., .2, .3), COLORS, strict=False):
    rows = spatial[spatial.mu == mu]
    for ax, key in zip(axes[:2], ["relative_adjoint_difference_h", "relative_adjoint_difference_l2"], strict=True):
        valid = rows.dropna(subset=[key])
        ax.plot(valid.n_interior, valid[key], "o-", color=color, label=rf"$\mu={mu:g}$")
    axes[2].plot(rows.n_interior, rows.left_transition_nodes, "o-", color=color, label=rf"$\mu={mu:g}$ izq.")
    axes[2].plot(rows.n_interior, rows.right_transition_nodes, "x--", color=color)
for ax, title in zip(axes, ["Diferencia relativa H", "Diferencia relativa L2", "Nodos por transición"], strict=True):
    ax.set(xlabel="N de malla fina", title=title)
    ax.set_xticks([100,200] if ax is not axes[2] else [50,100,200])
    ax.legend(fontsize=6.8)
save(fig, "refinamiento")

for path in [
    "docs/RESULTADOS_CONTROL_MOVIL_LIPSCHITZ.md",
    "src/wave_pdocp/domain/control.py",
    "src/wave_pdocp/diagnostics/control_lipschitz.py",
    "src/wave_pdocp/reduction/__init__.py",
    "src/wave_pdocp/surrogates/__init__.py",
    "src/wave_pdocp/certification/__init__.py",
]:
    source(ROOT / path)

(DATA / "procedencia.json").write_text(json.dumps({
    "fecha_informe":"2026-11-12", "fecha_resultados":"2026-11-11",
    "fuente_campana_sha256":metadata["source_sha256"],
    "configuracion_sha256":metadata["config_sha256"],
    "sha256_archivos_fuente":SOURCES,
    "nota":"Figuras redibujadas desde CSV/HDF5 existentes. El nuevo muestreo de controles es solo visual; no se repitieron campañas ni se modificaron sus artefactos."
}, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
print(f"{len(list(FIG.glob('*.pdf')))} figuras vectoriales; datos y procedencia guardados.")
