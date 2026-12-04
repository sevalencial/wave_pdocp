# Wave-PDOCP

FOM de control óptimo para la ecuación de ondas 1D, semidiscreto en espacio y
continuo en tiempo. La formulación y las decisiones de la tesis están en
[`docs/WAVE_PDOCP_CONTEXT.md`](docs/WAVE_PDOCP_CONTEXT.md).

El hito de control interior móvil suave, su prueba de dependencia Lipschitz
y los estudios numéricos están en
[`docs/RESULTADOS_CONTROL_MOVIL_LIPSCHITZ.md`](docs/RESULTADOS_CONTROL_MOVIL_LIPSCHITZ.md).
Su configuración principal es
[`configs/local_control_linear_target_damping10_moving_smooth_sinc.yaml`](configs/local_control_linear_target_damping10_moving_smooth_sinc.yaml).

## Coeficientes constantes o funciones

`WaveParameter.wave_speed` y `WaveParameter.damping` aceptan números o funciones
vectorizadas de `x`. La función recibe un vector NumPy y devuelve otro de la misma
forma, o un escalar si representa un campo constante. Por ejemplo:

```python
import numpy as np
from wave_pdocp.domain.parameters import WaveParameter

mu = WaveParameter(
    wave_speed=lambda x: 1.0 + 0.2 * np.sin(2.0 * np.pi * x),
    damping=lambda x: 0.1 + 0.05 * np.cos(2.0 * np.pi * x),
    control_center=0.5,
    control_length=1.0,
    target_amplitude=1.0,
    target_mode=1,
)

# También se admiten constantes y combinaciones de constante y función:
mu_constante = WaveParameter(wave_speed=1.0, damping=0.0)
```

`c(x)` se evalúa en los N nodos y en los N+1 semipuntos; el operador conservativo
usa directamente `c(x_half)**2`. `d(x)` se evalúa en los nodos. Se comprueban forma,
valores finitos y positividad de `c` en los puntos evaluados. Las funciones deben
ser deterministas; no se evalúan mediante integración temporal.

El target es `target_amplitude * sin(target_mode * pi * x / L)`, con modo entero
positivo. El estado inicial y la velocidad objetivo siguen siendo cero. Un
`damping` negativo está permitido para estudios de antidamping, pero introduce
crecimiento en vez de disipación.

## Ejecutar un único caso

Desde la raíz del repositorio, con el entorno del proyecto:

```bash
.venv/bin/python scripts/run_single_mu.py
.venv/bin/python scripts/plot_control_reconstruction.py
```

Ambos scripts usan `SingleMuExperiment.variable_coefficient_example()`: un solo
mu con los campos del ejemplo anterior, `L=1`, `N=100`, `T=2`, `beta=100`, control
global y target `(sin(pi*x), 0)`. Los campos se definen en
`src/wave_pdocp/domain/examples.py`; malla, tiempo y penalización se configuran en
`src/wave_pdocp/orchestration/experiment.py`.

Los resultados quedan en `outputs/single_mu_variable/`:

- `metrics.json`: configuración, campos evaluados y diagnósticos;
- `final_state_vs_target.png`: desplazamiento y velocidad finales;
- `control_u.png`: control óptimo muestreado para visualización;
- `p_t.png`: componentes del adjunto terminal;
- `coefficients.png`: velocidad de propagación y amortiguamiento espaciales.

Para ejecutar sin interfaz gráfica:

```bash
MPLBACKEND=Agg .venv/bin/python scripts/plot_control_reconstruction.py
```

El número de muestras del control solo afecta la figura: el FOM y su Gramiano
se calculan mediante exponenciales matriciales, sin pasos de tiempo.

## Interpretación y validación

Se resuelve `(I + beta W) P_T = beta (S(T) Y0 - YT)`. El objetivo penaliza el error
terminal y el esfuerzo del control; con beta finito no se exige alcanzar el target
exactamente. El residual del sistema y el error respecto al target son medidas
distintas.

Los diagnósticos usan el producto interno fijo `Q_h`, también con coeficientes
variables. El espectro y el condicionamiento se calculan en coordenadas
`C W C^{-1}`, donde `Q_h = C.T @ C`, usando solves y sin inversas explícitas.
La asimetría del Gramiano se reporta separadamente. El esfuerzo se calcula como
`P_T.T @ Q_h @ W @ P_T`, sin cuadratura temporal.

En el caso anterior se obtuvo un error terminal relativo en `H_h` de **1.096 %**,
un residual relativo de **3.18e-14** y `cond_H_h(I + beta W)` de **2.23**. Es una
validación individual del problema semidiscreto. La campaña descrita a
continuación añade comparaciones entre mallas para ocho parámetros representativos.

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m ruff check src scripts tests
```

Las pruebas incluyen una solución modal analítica con distintos beta y datos
iniciales, control reconstruido, flujo variable con solución manufacturada,
identidades de adjuntos, disipación de energía y optimalidad del caso variable.

## Primera campaña paramétrica

Se varía únicamente `mu` en `c_mu(x) = 1 + mu*sin(2*pi*x/L)`, con
`mu in [0, 0.3]`. Permanecen fijos `d(x)=0.1+0.05*cos(2*pi*x/L)`, control global,
datos iniciales cero, target `(sin(pi*x/L), 0)`, `L=1`, `T=2`, `beta=100` y `N=100`.
`ParameterSpace` representa los parámetros con un eje de dimensión explícito:
el arreglo de esta campaña tiene forma `(100, 1)`.

La configuración completa, incluidas tolerancias y rutas, está en
[`configs/parameter_sweep.yaml`](configs/parameter_sweep.yaml).

```bash
MPLBACKEND=Agg .venv/bin/python scripts/run_parameter_sweep.py --config configs/parameter_sweep.yaml
```

La ejecución resuelve 100 FOM, clasifica cada caso, analiza la sensibilidad local,
refina ocho parámetros con `N=50,100,200`, genera figuras y exporta los resultados.
Una ruta de salida existente detiene la ejecución; para reemplazar explícitamente
la campaña se añade `--overwrite`. La semilla 42 y los índices se guardan en HDF5;
no se recrean splits silenciosamente al leer el dataset.

Los archivos principales son:

- `data/datasets/wave_pdocp_fom.h5`: solo muestras `PASS` y splits `75/15/10`;
- `outputs/parameter_sweep/validated_snapshots.h5`: archivo de auditoría con
  snapshots finitos, incluidos `WARNING` y `FAIL` cuando existe solución;
- `outputs/metrics/fom_parameter_sweep.csv`: todas las muestras y motivos de estado,
  incluidas excepciones sin solución;
- `outputs/metrics/fom_mesh_refinement.csv`: resultados por parámetro y malla;
- `outputs/parameter_sweep/summary.json`: resumen y configuración;
- `outputs/parameter_sweep/figures/`: diagnósticos, mapas de adjuntos, curvas
  representativas, comparación de estados finales con el target y refinamiento.

`representative_adjoints.png` representa `P_T=(p1,p2)`.
`representative_final_states_vs_target.png` representa los estados finales bajo
control junto a sus targets guardados. En esta campaña el target es común:
`y^T(x)=sin(pi*x)` y `v^T(x)=0`, dibujado con línea negra discontinua.
Para regenerar las figuras usando los snapshots existentes, sin repetir solves
ni modificar el dataset o sus splits:

```bash
MPLBACKEND=Agg .venv/bin/python scripts/plot_parameter_sweep.py
```

Los HDF5 almacenan `/metadata`, `/samples` y `/splits`. Cada muestra incluye
`sample_id`, `mu`, `status`, los campos físicos (también `wave_speed_half`),
`final_adjoint` y `final_state`. No se almacenan matrices FOM por muestra.
La metadata contiene fecha, configuración, fórmulas, cotas físicas, versión,
commit Git cuando existe y hashes de código/configuración.

Para auditar la persistencia sin repetir los solves:

```bash
.venv/bin/python scripts/validate_parameter_sweep.py
```

Para construir otro dataset a partir del archivo ya validado:

```bash
.venv/bin/python scripts/build_dataset.py --output data/datasets/wave_pdocp_fom_copy.h5
```

La primera campaña produjo **100 PASS, 0 WARNING, 0 FAIL** y splits de
**75/15/10**. El error terminal relativo quedó entre **1.065 % y 1.133 %**;
las diferencias entre mallas decrecieron en los ocho casos estudiados.
Consultar [`docs/PARAMETER_SWEEP_RESULTS.md`](docs/PARAMETER_SWEEP_RESULTS.md)
para resultados y criterios de interpretación.

## Control localizado, estado inicial seno y target lineal

Este segundo experimento conserva la ecuación, el dominio, la familia de
velocidades, el damping y la formulación continua en tiempo. Cambia el soporte
del control distribuido a `0.3 < x < 0.7`, usa `y0(x)=sin(pi*x)` y
`yT(x)=x`, con velocidades inicial y objetivo nulas. La frontera izquierda es
cero; la derecha sigue `g(t)=3*(t/T)^2 - 2*(t/T)^3`, de cero a uno. La rampa
cúbica tiene derivada cero en ambos extremos temporales, compatible con las
velocidades inicial y objetivo nulas. La configuración está en
[`configs/local_control_linear_target.yaml`](configs/local_control_linear_target.yaml).

Resolver primero el caso representativo `mu=0.2` y guardar sus figuras y
diagnósticos:

```bash
MPLBACKEND=Agg .venv/bin/python scripts/run_local_control_linear_target.py
```

Después ejecutar los 100 parámetros y el refinamiento espacial:

```bash
MPLBACKEND=Agg .venv/bin/python scripts/run_parameter_sweep.py \
  --config configs/local_control_linear_target.yaml
```

Los resultados se guardan en `outputs/local_control_linear_target/`,
`outputs/metrics/fom_local_control_linear_target*.csv` y
`data/datasets/wave_pdocp_fom_local_control_linear_target.h5`, separados de la
campaña anterior. Para reemplazar resultados de esta nueva configuración se
debe indicar `--overwrite` explícitamente.

El efecto de la frontera no homogénea se incorpora mediante una elevación
espacial y un forzamiento polinómico en tiempo, integrado con una exponencial
matricial aumentada; no se usa time stepping. Al tiempo final, la rampa alcanza
el valor del target en `x=L`. En las coordenadas de frontera homogénea, el
target transformado es cero y el error terminal pertenece a `H_0^1`; se sigue
reportando también el error de desplazamiento `L2_h`.

La ejecución actual resolvió los 100 parámetros: 18 quedaron `PASS`, 82
`WARNING` y ninguno `FAIL`. Para `mu=0.2`, el error terminal relativo fue
`0.351 %` en `H_h`, el error de desplazamiento fue `1.89 %` relativo en `L2_h`,
y el costo bajó `98.44 %` frente al caso sin control. Los nueve representantes
superaron el criterio de decrecimiento de las diferencias entre mallas. La
campaña global todavía lleva `campaign_validated=false` por el mal
condicionamiento del Gramiano; el HDF5 conserva solo los 18 casos `PASS` para
auditoría. El historial y los detalles están en
[`docs/PLAN_TRABAJO_FOM_CONTROL_LOCAL_TARGET_LINEAL.md`](docs/PLAN_TRABAJO_FOM_CONTROL_LOCAL_TARGET_LINEAL.md).

## Gramiano seleccionable: Van Loan o Simpson

Los YAML existentes siguen usando Van Loan. La sección opcional `gramian`
permite seleccionar Simpson compuesto para evaluar únicamente el Gramiano;
la dinámica permanece continua en tiempo y la respuesta afín de la rampa
conserva su exponencial aumentada.

```yaml
gramian:
  method: simpson
  simpson:
    n_subintervals: 10240
    convergence_check: true
    convergence_rtol: 1.0e-8
    max_subintervals: 40960
```

El chequeo duplica `M` hasta que la diferencia operatorial ponderada entre
refinamientos cumple la tolerancia, o se agota el límite. Se registra el `M`
efectivo; agotar el límite genera una advertencia y no cambia a Van Loan.
Con `convergence_check: false` se usa exactamente el `M` solicitado. El
chequeo es un indicador numérico, no una cota certificada.

```bash
# Convergencia en M para mu=0.2 y smoke test de cuatro parámetros
MPLBACKEND=Agg .venv/bin/python scripts/benchmark_gramian_simpson.py \
  --config configs/local_control_linear_target_simpson_variable_damping.yaml

# Caso localizado individual con selección por YAML
MPLBACKEND=Agg .venv/bin/python scripts/run_local_control_linear_target.py \
  --config configs/local_control_linear_target_simpson_variable_damping.yaml

# Campaña Simpson en rutas separadas
MPLBACKEND=Agg .venv/bin/python scripts/run_parameter_sweep.py \
  --config configs/local_control_linear_target_simpson_variable_damping.yaml

# Comparación de las campañas guardadas
.venv/bin/python scripts/compare_gramian_campaigns.py
```

Estos resultados ya existen; reemplazarlos requiere `--overwrite` explícito.
El estudio encontró `M=10240` como primer valor ensayado que cumple `1e-8`
frente a Van Loan. La campaña con chequeo automático devolvió `M=20480` en los
100 casos y mantuvo **18 PASS, 82 WARNING, 0 FAIL**. La diferencia relativa
máxima entre adjuntos fue `1.78e-11`; persisten los avisos del Gramiano y
`campaign_validated=false`. Simpson fue más costoso a esta precisión.

La configuración de esos resultados, con amortiguamiento variable, es
[`configs/local_control_linear_target_simpson_variable_damping.yaml`](configs/local_control_linear_target_simpson_variable_damping.yaml).
El informe detalla normas, dos residuos, tiempos, memoria, figuras y límites:
[`docs/RESULTADOS_GRAMIANO_SIMPSON_LOCAL.md`](docs/RESULTADOS_GRAMIANO_SIMPSON_LOCAL.md).
La suite actual reúne 111 tests y Ruff pasa.

## Benchmark localizado actual: amortiguamiento constante 10

[`configs/local_control_linear_target_simpson.yaml`](configs/local_control_linear_target_simpson.yaml)
ahora fija `problem_data.damping: 10.0`. El amortiguamiento constante se propaga
por la parametrización; los otros YAML conservan su amortiguamiento variable
por defecto. Las salidas nuevas usan el sufijo `simpson_d10`.

```bash
MPLBACKEND=Agg .venv/bin/python scripts/run_local_control_linear_target.py \
  --config configs/local_control_linear_target_simpson.yaml --mu 0.2 --overwrite

# Barrido de 100 parámetros y refinamiento espacial
MPLBACKEND=Agg .venv/bin/python scripts/run_parameter_sweep.py \
  --config configs/local_control_linear_target_simpson.yaml --overwrite
```

El caso individual está ejecutado y Simpson converge por refinamiento. La
comparación con Van Loan se estabiliza alrededor de `4e-7`, por encima de la
tolerancia `1e-8`; una verificación independiente por Lyapunov coincide mucho
mejor con Simpson. El barrido de 100 parámetros se ejecutó con **0 PASS,
100 WARNING y 0 FAIL** tras el refinamiento. Todos los chequeos internos de
Simpson convergieron; el archivo completo conserva 100 snapshots y el
filtrado por PASS está vacío, sin splits. La campaña sigue marcada
`campaign_validated=false`. Los detalles están en
[`docs/BENCHMARK_LOCAL_DAMPING_10.md`](docs/BENCHMARK_LOCAL_DAMPING_10.md).
La suite actual pasa 118 tests y Ruff.

## Gramiano por cuadratura Sinc

El backend `sinc` usa una transformación logística y `2n+2` nodos con pesos
positivos. Van Loan sigue siendo el default y Simpson continúa disponible.
La configuración operativa está en
[`configs/local_control_linear_target_damping10_sinc.yaml`](configs/local_control_linear_target_damping10_sinc.yaml),
con `d_mu=10`, `n=2048`, banda Sinc `pi/64` y malla fija `N=100`.
La banda de cuadratura y el damping físico son parámetros diferentes.

```bash
# Convergencia en n, comparación de acciones y cuatro parámetros
MPLBACKEND=Agg .venv/bin/python scripts/benchmark_gramian_sinc.py

# Caso individual con Sinc
MPLBACKEND=Agg .venv/bin/python scripts/run_local_control_linear_target.py \
  --config configs/local_control_linear_target_damping10_sinc.yaml --mu 0.2

# Campañas explícitas después de la calificación
MPLBACKEND=Agg .venv/bin/python scripts/run_parameter_sweep.py \
  --config configs/local_control_linear_target_damping10_sinc.yaml

# Comparación de los resultados guardados
.venv/bin/python scripts/compare_sinc_campaigns.py
```

Los resultados de estudio/campaña ya existen y requieren `--overwrite` para
reemplazarlos. El comando del benchmark acepta `--run-campaign` para ejecutar
primero el estudio y luego los 100 casos de ambos métodos si pasan los
criterios explícitos. `convergence_check=true` comprueba W/P con niveles finos
sin cambiar el n devuelto; la configuración operativa usa un estudio externo.

Con `mu=0.2`, el error relativo frente al chequeo independiente fue `3.41e-10`
en W y `6.36e-11` en P. La auditoría de los 100 adjuntos dio un máximo relativo
de `9.80e-11`. La comparación con Van Loan conserva la meseta de error conocida
con damping 10; se informa separadamente y no se oculta.

Las dos campañas nuevas, a N=100 sin refinamiento espacial adicional, terminaron
con **2 PASS, 98 WARNING y 0 FAIL** por método. El archivo completo Sinc guarda
100 snapshots; el filtrado guarda dos PASS, sin splits. La campaña permanece
`campaign_validated=false`. El código pasa **161 tests** y Ruff.
El informe detalla teoría, precisión, costo, rutas y limitaciones:
[`docs/RESULTADOS_CUADRATURA_SINC_GRAMIANO.md`](docs/RESULTADOS_CUADRATURA_SINC_GRAMIANO.md).
