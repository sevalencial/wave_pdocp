# Wave-PDOCP

Control óptimo paramétrico de ondas 1D, semidiscreto en espacio y continuo en
tiempo. El caso principal usa **control interior móvil suave y Gramiano Sinc**:
[`local_control_linear_target_damping10_moving_smooth_sinc.yaml`](configs/local_control_linear_target_damping10_moving_smooth_sinc.yaml).
La formulación está en [el contexto matemático](docs/WAVE_PDOCP_CONTEXT.md),
los resultados científicos en [el informe de control móvil](docs/RESULTADOS_CONTROL_MOVIL_LIPSCHITZ.md)
y la reorganización del código en [el informe de refactorización](docs/REFACTORIZACION_WAVE_PDOCP.md).

## Instalar y comprobar

Desde la raíz del repositorio, con Python 3.11 o superior:

```bash
uv sync --locked --extra dev
.venv/bin/python -m pytest -q
.venv/bin/python -m ruff check src scripts tests
```

También se puede instalar con `python -m pip install -e '.[dev]'` en un entorno
propio; `uv` permite reproducir las versiones de `uv.lock`. Las dependencias de
ejecución son NumPy, SciPy, pandas, Matplotlib, h5py, PyYAML y Pydantic.
Las herramientas de desarrollo están en el extra `dev`.

## Resolver un caso Sinc móvil

Este comando **resuelve** un caso y **escribe** métricas y figuras en una carpeta
nueva. El YAML principal es el valor por defecto de `run_case.py`.

```bash
MPLBACKEND=Agg .venv/bin/python scripts/run_case.py \
  --mu 0.2 --output-dir /tmp/wave_caso_nuevo
```

Se generan `metrics.json`, `validation.json` y `figures/`. Con `--no-plots` se
omiten las figuras. Para otro YAML, añadir `--config configs/archivo.yaml`.
Los comandos rechazan salidas existentes; `--overwrite` permite sustituirlas
explícitamente. Conviene usar siempre una carpeta nueva para los ensayos.

La configuración principal fija `N=100`, `L=1`, `T=2`, `beta=100` y `d(x)=10`.
Varía `c_mu(x)=1+mu*sin(2*pi*x/L)` con `mu` en `[0,0.3]`. Parte de
`(sin(pi*x),0)` y busca `(x,0)`, con frontera derecha
`g(t)=3*(t/T)^2-2*(t/T)^3`. El soporte se desplaza entre parámetros:
`a(mu)=0.3+0.25*(mu-0.2)`, `b(mu)=0.7+0.25*(mu-0.2)`, con transición quíntica
C2 de ancho físico `eps=0.05`; permanece fijo durante cada solve.

Sinc usa `n=2048`, banda `pi/64` y 4098 nodos de cuadratura.
`convergence_check=false` se apoya en los estudios externos de esta configuración;
no implica precisión garantizada para otras mallas. Los nodos integran el
Gramiano: no son pasos de tiempo del FOM.

## Leer y comprobar los resultados existentes

Este comando **solo lee** el archivo principal y su CSV. Comprueba esquema,
identificadores, parámetros, estados y correspondencia entre ambos archivos;
no recalcula la solución ni modifica los splits.

```bash
.venv/bin/python scripts/validate_results.py
```

Para comprobar los 100 adjuntos frente a Lyapunov, el siguiente comando **lee**
los snapshots, **ensambla** la física y la referencia independiente y **escribe**
un informe nuevo. No vuelve a ejecutar Sinc ni Van Loan.

```bash
.venv/bin/python scripts/audit_moving_control_campaign.py \
  --output-dir /tmp/wave_auditoria_nueva
```

Para regenerar las figuras de campaña, **solo se leen** HDF5/CSV y **se escriben**
PNG en la carpeta indicada; no hay solves nuevos:

```bash
MPLBACKEND=Agg .venv/bin/python scripts/plot_parameter_sweep.py \
  --archive outputs/local_control_linear_target_damping10_moving_smooth_sinc/validated_snapshots.h5 \
  --output-dir /tmp/wave_figuras_nuevas
```

Los datos vigentes son:

- [Archivo completo: 100 snapshots](outputs/local_control_linear_target_damping10_moving_smooth_sinc/validated_snapshots.h5).
- [CSV de diagnósticos](outputs/metrics/fom_local_control_linear_target_damping10_moving_smooth_sinc.csv).
- [Resumen de campaña](outputs/local_control_linear_target_damping10_moving_smooth_sinc/summary.json).

Los 100 casos conservan `WARNING` por el Gramiano localizado; no hay `FAIL`.
El archivo completo sirve como evidencia científica. La política actual no ha
admitido un dataset de entrenamiento: no hay splits y `campaign_validated=false`.
El residuo del sistema terminal, el error respecto al target y el acuerdo con
Lyapunov miden aspectos diferentes; un residuo pequeño no elimina esos avisos.

## Ejecutar de nuevo los 100 parámetros

Este comando **resuelve** los 100 casos y **escribe** un archivo completo y sus
informes en otra carpeta. `--no-training-dataset` evita crear un filtrado o splits;
no modifica la política de admisión del proyecto.

```bash
MPLBACKEND=Agg .venv/bin/python scripts/run_parameter_sweep.py \
  --config configs/local_control_linear_target_damping10_moving_smooth_sinc.yaml \
  --output-dir /tmp/wave_campana_nueva --no-plots --no-training-dataset
```

`--output-dir` redirige todas las salidas del YAML. Sin él se usan sus rutas
originales y se rechaza sobrescribir resultados existentes. El comando histórico
`run_parameter_sweep.py` sin `--config` conserva su YAML global anterior;
para la campaña móvil hay que indicar la configuración anterior explícitamente.

## Dónde cambiar cada dato

| Dato | Lugar |
|---|---|
| Un valor de `mu` | `run_case.py --mu`; en Python, `experiment.family(mu)` |
| Intervalo y cantidad de parámetros | YAML: `parameter_space` |
| Amortiguamiento físico | YAML: `problem_data.damping` |
| Malla, dominio, tiempo y penalización | YAML: `discretization`, `domain`, `optimal_control` |
| Soporte móvil y transición | YAML: `control.moving_smooth` |
| Backend, n y banda Sinc | YAML: `gramian`; la banda no es el damping |
| Fórmula de `c_mu` y máscara C2 | [`problem.py`](src/wave_pdocp/problem.py): `WaveSpeedAmplitudeFamily`, `MovingSmoothActuator` |
| Condiciones de admisión y avisos | YAML: `validation`, `dataset`; sus valores se conservan en esta refactorización |

`WaveParameter.wave_speed` y `.damping` aceptan constantes o funciones
vectorizadas de `x`. La familia principal evalúa `c` en nodos y semipuntos;
`operators.py` usa `c(x_half)**2` para el flujo conservativo. Se validan forma,
valores finitos y positividad de `c`. Para nuevas familias, empezar en
`problem.py` y conservar esos contratos.

## Recorrido del código

El paquete es plano. Para entender una solución basta seguir estos archivos:

1. [`problem.py`](src/wave_pdocp/problem.py): malla, campos y máscara.
2. [`operators.py`](src/wave_pdocp/operators.py): `assemble_operators` construye
   A/B, Q/R y adjuntos ponderados; [`boundary.py`](src/wave_pdocp/boundary.py)
   calcula respuesta afín y elevación de frontera.
3. [`gramian.py`](src/wave_pdocp/gramian.py): `assemble_gramian` selecciona el
   backend; [`gramian_sinc.py`](src/wave_pdocp/gramian_sinc.py) contiene Sinc.
4. [`fom.py`](src/wave_pdocp/fom.py): `FOMSolver.assemble` reúne la física;
   `.solve` calcula W y resuelve P. `reconstruct_control` y
   `reconstruct_final_state` recuperan control y estado físico.
5. [`experiments.py`](src/wave_pdocp/experiments.py): coordina casos y campañas;
   [`diagnostics.py`](src/wave_pdocp/diagnostics.py) valida y
   [`dataset.py`](src/wave_pdocp/dataset.py) persiste/lee HDF5.

El estado se ordena `[y,v]` y tiene `2N` entradas; el control tiene `N`.
`Q_h=diag(K_h,hI)`, `R_h=hI`, A/W son `(2N,2N)` y B es `(2N,N)`.
Se usa `A_dagger=solve(Q_h,A.T@Q_h)` y
`B_dagger=solve(R_h,B.T@Q_h)`. Para la máscara suave, `BB_dagger` contiene
el **cuadrado** de la máscara. La ecuación con frontera no homogénea es

```text
(I + beta W) P_T = beta (exp(T A) Y0 + q(T) + ell(T) - YT)
u(t) = -B_dagger exp((T-t) A_dagger) P_T
Y(T) = exp(T A) Y0 + q(T) - W P_T + ell(T)
```

Ejemplo ejecutable desde la raíz, una vez instalado el paquete; resuelve un
caso en memoria y no escribe archivos:

```python
from pathlib import Path
from wave_pdocp.config import load_sweep_config
from wave_pdocp.experiments import ParameterSweepExperiment
from wave_pdocp.fom import reconstruct_control, reconstruct_final_state

config = load_sweep_config(
    Path("configs/local_control_linear_target_damping10_moving_smooth_sinc.yaml")
)
experiment = ParameterSweepExperiment(config, Path.cwd())
solution = experiment.solver.solve(experiment.family(0.2))
times, control = reconstruct_control(solution, n_time=51)
final_state = reconstruct_final_state(solution)
print(solution.final_adjoint.shape, control.shape, final_state.shape)
# (200,) (51, 100) (200,)
```

## Capacidades secundarias y resultados históricos

Simpson y Van Loan conservan sus implementaciones y pruebas. Los comandos
`benchmark_gramian_sinc.py`, `benchmark_gramian_simpson.py` y
`benchmark_moving_control.py` ejecutan estudios costosos: consultar `--help`
y usar salidas nuevas. No hace falta repetirlos para leer la campaña vigente.

`compare_historical_campaigns.py --method sinc|simpson --output-dir ...`
compara campañas guardadas, sin nuevos solves. `compare_sinc_campaigns.py` y
`compare_gramian_campaigns.py` son sus alias para las parejas históricas.
La comparación con Van Loan a damping 10 conserva la limitación documentada
sobre su precisión como referencia.

`run_local_control_linear_target.py` es alias de `run_case.py` y conserva el YAML
localizado antiguo por defecto; acepta `--config` para elegir Sinc móvil.
`run_single_mu.py` y `plot_control_reconstruction.py` conservan el ejemplo global
heterogéneo anterior, con `--example variable`; el primero omite figuras por
defecto. `validate_parameter_sweep.py` conserva el archivo global antiguo.
`build_dataset.py` mantiene la creación explícita del filtrado/splits con su
política original; no es un paso de esta refactorización.

Los informes [Simpson](docs/RESULTADOS_GRAMIANO_SIMPSON_LOCAL.md),
[damping 10](docs/BENCHMARK_LOCAL_DAMPING_10.md) y
[Sinc fijo](docs/RESULTADOS_CUADRATURA_SINC_GRAMIANO.md) describen campañas
anteriores, diferentes de la móvil actual. Sus cifras y artefactos se conservan.
Los scripts de generación archivados dentro de resultados pueden usar los
imports antiguos: son evidencia de la versión que los generó. La
[tabla de migración](docs/REFACTORIZACION_WAVE_PDOCP.md) indica los imports actuales.

La normalización del error terminal, la admisión de WARNING, POD y entrenamiento
quedan como trabajos posteriores. No se han cambiado durante esta reorganización.
