# Benchmark localizado con amortiguamiento constante d(x)=10

**Fecha:** 23 de octubre de 2026.

Se cambió el último benchmark localizado con Simpson a **`d_mu(x)=10`** para
todos los nodos y parámetros. El YAML principal es
[`configs/local_control_linear_target_simpson.yaml`](../configs/local_control_linear_target_simpson.yaml).
El caso anterior conserva su configuración en
[`local_control_linear_target_simpson_variable_damping.yaml`](../configs/local_control_linear_target_simpson_variable_damping.yaml)
y sus resultados originales.

**Barrido completo ejecutado:** 100 parámetros, **0 PASS / 100 WARNING /
0 FAIL** tras el refinamiento espacial. El archivo completo conserva los 100
snapshots; el filtrado por PASS está vacío. Los resultados se detallan en la
sección «Barrido completo de 100 parámetros».

## Cambio físico y configuración

```yaml
problem_data:
  damping: 10.0
  initial_displacement: sine_pi
  target_displacement: linear_x
  control_region: [0.3, 0.7]
  right_boundary_final_value: 1.0
```

Se mantienen `L=1`, `T=2`, `beta=100`, `N=100`,
`c_mu(x)=1+mu*sin(2*pi*x/L)`, el rango `[0,0.3]`, el control interior
distribuido y la rampa de frontera. La ecuación usa ahora `10*y_t` y la matriz
de damping es `10*I`. La respuesta afín de la elevación se recalcula con ese
damping mediante el mismo método continuo en tiempo.

`ProblemDataConfig.damping` admite una constante finita no negativa. Si se
omite, se conserva el perfil anterior `0.1+0.05*cos(2*pi*x/L)`. La familia
paramétrica recibe el campo desde la configuración y la metadata registra la
fórmula `10.0` y cotas `d_min=d_max=10.0`. El solver no contiene una constante
física hardcodeada.

## Ejecución del caso mu=0.2

```bash
MPLBACKEND=Agg MPLCONFIGDIR=/tmp/wave_pdocp_mpl .venv/bin/python scripts/run_local_control_linear_target.py \
  --config configs/local_control_linear_target_simpson.yaml --mu 0.2
```

Los resultados ya existen; repetirlos requiere añadir `--overwrite`.
Se guardan bajo
[`outputs/local_control_linear_target_simpson_d10/mu_0.2000/`](../outputs/local_control_linear_target_simpson_d10/mu_0.2000/).

| Indicador | Resultado d=10 |
|---|---:|
| Damping evaluado | 10.0 en los 100 nodos |
| M solicitado / efectivo | 10240 / 20480 |
| Chequeo interno de cuadratura | converged |
| Diferencia relativa entre refinamientos W | `4.808e-9` |
| Residual algebraico relativo | `1.216e-13` |
| Optimalidad relativa | `3.755e-13` |
| Error terminal absoluto H_h | `0.16494266` |
| Error de desplazamiento L2_h | `0.03352985` |
| Energía del control | `4.21769661` |
| Costo óptimo / sin control | `3.46915232 / 13.02552783` |
| Reducción de costo | `73.3665 %` |
| Condición del Gramiano | `5.406e17` |
| Condición del sistema I+beta W | `8.08846` |
| Estado | WARNING: casi singularidad y condición de W |

El aumento de damping cambia el problema físico y sus resultados; los avisos
del Gramiano localizado permanecen. Se mantiene la definición existente del
error terminal relativo, con su pendiente de normalización del target lineal.

## Comparación de Gramianos y límite de la referencia

También se ejecutó:

```bash
MPLBACKEND=Agg MPLCONFIGDIR=/tmp/wave_pdocp_mpl .venv/bin/python scripts/benchmark_gramian_simpson.py \
  --config configs/local_control_linear_target_simpson.yaml
```

El estudio ensayó `M=20,40,...,40960`. La diferencia relativa con Van Loan se
estabilizó aproximadamente en `3.966e-7` para W y `3.501e-7` para el adjunto,
por encima de `1e-8`. El script registró `phase_a_passed=false` y terminó con
código 1. No se relajó la tolerancia ni se sustituyó silenciosamente la
referencia. En esa primera etapa no se ejecutó el barrido completo. Después
se realizó el barrido solicitado con Simpson y su chequeo interno, conservando
el resultado negativo de esta comparación con Van Loan y sus limitaciones.

Para identificar el origen de la discrepancia se realizó una comprobación
independiente en coordenadas ponderadas. Para A estable se resolvió

\[
A_e W_\infty+W_\infty A_e^T=-G_e,
\qquad W_e(T)=W_\infty-S_e(T)W_\infty S_e(T)^T,
\]

con `scipy.linalg.solve_continuous_lyapunov`, sin inversas. Es una comprobación
adicional; no se añadió un tercer backend al FOM.

Para `mu=0.2`, la ecuación de Lyapunov tuvo residual relativo `8.529e-14`.
La diferencia operatorial relativa fue `3.203e-10` para Simpson con `M=20480`,
frente a `3.966e-7` para Van Loan. Esta evidencia apunta a pérdida de precisión
de la referencia Van Loan bajo el damping alto. La meseta frente a Van Loan
no debe interpretarse como falta de convergencia de Simpson.

Los detalles se guardan en
[`independent_lyapunov_check.json`](../outputs/local_control_linear_target_simpson_d10/quadrature_benchmark/independent_lyapunov_check.json).
También se compararon los cuatro valores `mu=0,0.1,0.2,0.3` con esta referencia
independiente en
[`smoke_independent_reference.csv`](../outputs/local_control_linear_target_simpson_d10/quadrature_benchmark/smoke_independent_reference.csv).
Los CSV y figuras del estudio original contra Van Loan permanecen en la misma
carpeta, con su estado de aceptación negativo.

## Barrido completo de 100 parámetros

Se ejecutaron los 100 valores uniformes de `mu` en `[0,0.3]`, con la malla base
`N=100`, `d(x)=10`, `T=2`, `beta=100` y la configuración física anterior.
El barrido también refinó nueve representantes en `N=50,100,200`.

```bash
MPLBACKEND=Agg MPLCONFIGDIR=/tmp/wave_pdocp_mpl .venv/bin/python scripts/run_parameter_sweep.py \
  --config configs/local_control_linear_target_simpson.yaml
```

Los archivos ya existen; añadir `--overwrite` permite repetir explícitamente
la campaña en sus rutas `simpson_d10`.

| Indicador | Resultado |
|---|---:|
| Parámetros ejecutados | 100 |
| PASS / WARNING / FAIL finales | **0 / 100 / 0** |
| Residual algebraico relativo máximo | `3.515e-13` |
| Optimalidad relativa máxima | `1.034e-12` |
| Error terminal absoluto H_h | `0.119940–0.192019` |
| Error de desplazamiento L2_h | `0.025990–0.037029` |
| Costo óptimo | `1.852263–4.650364` |
| Reducción mínima del costo frente al control nulo | `70.7366 %` |
| Condición máxima de W | `2.775e18` |
| Condición máxima de I+beta W | `9.85709` |
| M efectivo en los 100 solves base | **20480** |
| Chequeos internos de cuadratura sin convergencia | 0 |
| Representantes con diferencias espaciales decrecientes | 9 de 9 |
| Tiempo total, con refinamiento y figuras | `250.41 s` |
| campaign_validated | **false** |

Antes del refinamiento hubo 2 PASS y 98 WARNING. Los dos PASS correspondían a
`mu=0` y `mu=0.0030303`; ambos pasaron a WARNING por los diagnósticos del
refinamiento. En la tabla final se registran 98 avisos de condición del
Gramiano, 94 de casi singularidad y nueve de validación en mallas refinadas;
las razones se solapan entre casos.

Todos los chequeos de Simpson convergieron. En `N=50` y `N=100` se utilizó
`M=20480`; en `N=200`, `M=40960`. Los máximos indicadores de diferencia
relativa entre refinamientos de cuadratura fueron `6.706e-10`, `5.117e-9` y
`2.493e-9`, respectivamente, por debajo de `1e-8`. Las nueve ejecuciones de
`N=200` también superaron el umbral de tiempo de 10 s, con máximo `14.81 s`;
es una advertencia de rendimiento registrada aparte del error numérico.

Los dos archivos HDF5 tienen propósitos distintos:

- [Archivo completo de snapshots](../outputs/local_control_linear_target_simpson_d10/validated_snapshots.h5):
  **100 muestras finitas**, todas WARNING, con adjuntos de forma `(100,200)`
  y damping igual a 10 en todos los nodos.
- [Archivo filtrado por PASS](../data/datasets/wave_pdocp_fom_local_control_linear_target_simpson_d10.h5):
  **0 muestras**, sin splits de entrenamiento/validación/test. No se aceptaron
  automáticamente los casos con advertencias.

Se verificó la persistencia, la correspondencia de estados/parámetros con el
CSV y la metadata del damping. El
[resumen JSON](../outputs/local_control_linear_target_simpson_d10/summary.json),
los CSV de métricas y malla, `run.log` y las figuras conservan el resultado de
esta ejecución. La convergencia interna de Simpson y el decrecimiento de las
diferencias espaciales no eliminan las advertencias del Gramiano ni convierten
la comparación previa con Van Loan en una referencia validada.

## Verificación

- **118 tests aprobados**; Ruff sin errores.
- Se comprueba que cambiar el damping no cambia los otros campos físicos.
- Un test de integración verifica el YAML, el bloque `-10*I` del operador,
  los campos guardados en HDF5 y la fórmula/cotas de metadata.
- Los **75 artefactos de resultados preexistentes** conservan su SHA-256;
  el manifiesto está bajo `outputs/local_control_linear_target_simpson_d10/`.

La campaña completa añadió sus archivos con el sufijo `simpson_d10`. Los
**99 artefactos que existían justo antes del barrido** se conservaron sin
cambios; su manifiesto está en
[`full_sweep_historical_artifact_verification.json`](../outputs/local_control_linear_target_simpson_d10/full_sweep_historical_artifact_verification.json).
