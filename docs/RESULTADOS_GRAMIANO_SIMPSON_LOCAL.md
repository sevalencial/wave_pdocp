# Gramiano por Simpson: implementación y benchmark localizado

**Fecha:** 23 de octubre de 2026. Implementación del bloque definido en
[TAREAS_GRAMIANO_SIMPSON_BENCHMARK_LOCAL.md](TAREAS_GRAMIANO_SIMPSON_BENCHMARK_LOCAL.md).

**Alcance histórico:** estas cifras corresponden a
`d(x)=0.1+0.05*cos(2*pi*x/L)`. Su configuración se conserva en
[`local_control_linear_target_simpson_variable_damping.yaml`](../configs/local_control_linear_target_simpson_variable_damping.yaml).
El YAML principal ahora usa `d(x)=10`; ese cambio y sus resultados están en
[BENCHMARK_LOCAL_DAMPING_10.md](BENCHMARK_LOCAL_DAMPING_10.md).

## Alcance y conclusión del estudio de cuadratura

Se añadió Simpson compuesto como segundo backend del Gramiano. Van Loan sigue
siendo el método por defecto para código y YAML anteriores. El caso localizado
con `mu=0.2`, `N=100`, control interior y rampa prescrita conserva exactamente
los operadores, productos internos, respuesta afín, datos iniciales y target.

Simpson converge al Gramiano y al adjunto terminal de Van Loan. El primer valor
**ensayado** que cumple la tolerancia relativa `1e-8` para ambos es `M=10240`.
No es un mínimo absoluto ni un valor universal para otras mallas. Ese mismo `M`
también cumple la tolerancia en `mu={0,0.1,0.2,0.3}`. Las advertencias de casi
singularidad y condicionamiento del Gramiano localizado persisten.

En este problema y con esta precisión, Simpson resulta más costoso que Van Loan.
Su utilidad en esta entrega es disponer de una evaluación independiente,
seleccionable y con convergencia medida.

## 1. Interfaces y arquitectura

La inspección previa identificó el flujo existente:

`load_sweep_config` → `ParameterSweepExperiment` → `FOMSolver.solve`
→ `operators/gramian.py` → diagnósticos → CSV/HDF5/JSON.

Los cambios se distribuyeron así:

| Archivo/módulo | Responsabilidad |
|---|---|
| `domain/gramian.py` | Modelos Pydantic inmutables `GramianConfig` y `SimpsonConfig`. |
| `operators/gramian.py` | API compatible `compute_gramian(...)`; despacho de backend; fórmula Van Loan conservada. |
| `operators/gramian_simpson.py` | Simpson directo de referencia y acumulación eficiente en coordenadas ponderadas. |
| `operators/gramian_assembly.py` | Selección, duplicación opcional de `M` y resultado `GramianInfo`. |
| `fom/solver.py` | Recibe `gramian: GramianConfig | None`; usa el mismo solve terminal y el mismo forzamiento de frontera. |
| `diagnostics/gramian.py` | Normas de errores de Gramiano/adjunto, residuos independientes, orden y comparación de campañas. |
| `orchestration/gramian_benchmark.py` | Coordina el estudio fijo en `N` y el smoke test de cuatro parámetros. |
| `visualization/gramian_plots.py` | Convergencia, adjuntos, estados y controles. |

El barrido propaga la configuración también a los solves de refinamiento
espacial. `FOMSolution.gramian_info` conserva método, `M` solicitado/efectivo,
`Delta t_q`, tolerancia, estado del chequeo, diferencia de refinamientos,
deriva de propagación y tiempo de ensamblaje.

Esos campos se guardan en CSV y en los informes individuales. Los HDF5 conservan
el esquema de muestras anterior y añaden a la metadata `gramian`,
`gramian_diagnostics` por muestra y `gramian_mesh_diagnostics` por malla.
La lectura de los archivos históricos no exige esos campos nuevos.

## 2. Contrato YAML y chequeo de convergencia

La ausencia de `gramian` equivale a:

```yaml
gramian:
  method: van_loan
```

La configuración ejecutable de la campaña nueva está en
[`configs/local_control_linear_target_simpson_variable_damping.yaml`](../configs/local_control_linear_target_simpson_variable_damping.yaml):

```yaml
gramian:
  method: simpson
  simpson:
    n_subintervals: 10240
    convergence_check: true
    convergence_rtol: 1.0e-8
    max_subintervals: 40960
```

`n_subintervals` y `max_subintervals` deben ser enteros pares, al menos dos,
con máximo no menor que el inicial. Métodos desconocidos, valores no finitos,
formas incompatibles y métricas que no sean simétricas definidas positivas se
rechazan con errores explícitos.

Con `convergence_check: false` se usa exactamente el `M` solicitado y se registra
`not_checked`. Con `true` se calculan `M,2M,4M,...` sin superar el máximo y se
acepta el último refinamiento cuando

\[
\frac{\|W_{2M}-W_M\|_{H_h\to H_h}}
{\|W_{2M}\|_{H_h\to H_h}+10^{-15}}\le\texttt{convergence\_rtol}.
\]

Se devuelve la matriz más fina efectivamente calculada, con estado `converged`
o `not_converged`. Agotar el límite genera `gramian_quadrature_not_converged`
en la validación, sin fallback a Van Loan. Una deriva de propagación relativa
mayor que `1e-9` también se registra como advertencia. Estos indicadores no
constituyen una cota rigurosa del error de cuadratura.

## 3. Método matemático y restricciones preservadas

Para `Q=C.T C`, `R=L L.T`, se acumula

\[
X_0=CBL^{-T},\quad E=C\exp((T/M)A)C^{-1},\quad X_{j+1}=EX_j,
\qquad
\widetilde W_M=\frac{T}{3M}\sum_{j=0}^M a_jX_jX_j^T,
\]

con pesos `a_j=1,4,2,...,4,1`. Se recupera `W_M=C^{-1} W_tilde C`
mediante solves triangulares. Las columnas exactamente nulas del factor se
omiten y solo se mantienen el factor actual y el acumulador. La exponencial
de propagación se calcula una vez por resolución de cuadratura; otra
exponencial independiente en `T` mide la deriva del producto repetido.

La suma usa pesos positivos y factores ponderados, de modo que preserva
autoadjunción ponderada y semidefinitud hasta redondeo. No se sustituye
`B B†` por `B B.T`, no se forma ninguna inversa explícita y no se simetriza
el Gramiano original con `(W+W.T)/2`. La implementación directa calcula las
dos exponenciales en cada nodo y sirve como referencia para problemas pequeños.

`T/M` es el espaciado de la **cuadratura del Gramiano**. La dinámica del estado,
el semigrupo y la respuesta afín de la rampa siguen siendo continuos en tiempo.
No se añadieron pasos de integración temporal de la ecuación de ondas.

Para `F(t)=exp(tA) B B† exp(tA†)`, la cota formal a `N` fijo es

\[
\|W-W_M\|_{H_h\to H_h}
\le\frac{T^5}{180M^4}\max_{0\le t\le T}\|F^{(4)}(t)\|_{H_h\to H_h}.
\]

Si se conociera una cota `D4` de esa derivada, sería suficiente escoger un
entero par `M >= (T^5 D4/(180 epsilon_abs))^(1/4)`. Aquí no se estimó `D4`:
se eligió `M` mediante comparación con Van Loan y refinamiento. La constante
depende de `N`, `mu`, `T` y los operadores. La positividad da además
`||P_M-P||_H <= beta ||W_M-W||_(H→H) ||P||_H`.

## 4. Fase A: caso `mu=0.2`, `N=100`

Se conservaron `L=1`, `T=2`, `beta=100`,
`c_mu=1+mu sin(2 pi x)`, `d=0.1+0.05 cos(2 pi x)`, control estricto en
`(0.3,0.7)`, estado inicial `(sin(pi x),0)`, target `(x,0)` y
`g(t)=3(t/T)^2-2(t/T)^3` en la frontera derecha.

La referencia Van Loan se volvió a resolver en una ruta nueva. Reprodujo las
métricas históricas: error terminal absoluto `0.0351364485`, error de
desplazamiento `L2_h=0.0108063175`, energía `7.38125376` y costo `3.75235538`.

Los errores relativos de Gramiano usan la norma operatorial
`||C (W_M-W_VL) C^{-1}||_2 / ||C W_VL C^{-1}||_2`; los del adjunto usan `H_h`.
El CSV también incluye errores absolutos y Frobenius ponderados.

| M | Error relativo W | Error relativo P | Residual algebraico relativo | Residual con W de referencia | Tiempo W (s) |
|---:|---:|---:|---:|---:|---:|
| 20 | `6.156e-1` | `1.927e-1` | `2.733e-13` | `1.163e-1` | 0.0045 |
| 40 | `6.096e-1` | `1.304e-1` | `2.078e-13` | `7.173e-2` | 0.0050 |
| 80 | `3.594e-1` | `4.878e-2` | `3.129e-13` | `2.291e-2` | 0.0070 |
| 160 | `1.216e-1` | `8.354e-3` | `5.486e-14` | `8.806e-4` | 0.0105 |
| 320 | `6.775e-3` | `1.299e-5` | `6.928e-14` | `2.082e-6` | 0.0185 |
| 640 | `6.117e-5` | `5.229e-7` | `8.953e-14` | `8.930e-8` | 0.0337 |
| 1280 | `3.075e-6` | `3.066e-8` | `7.947e-14` | `5.269e-9` | 0.0656 |
| 2560 | `1.830e-7` | `1.887e-9` | `8.179e-14` | `3.248e-10` | 0.1278 |
| 5120 | `1.130e-8` | `1.172e-10` | `6.651e-14` | `2.033e-11` | 0.2524 |
| **10240** | **`7.054e-10`** | **`7.856e-12`** | `8.493e-14` | `3.562e-12` | 0.5049 |

El residual algebraico de la tabla se recalcula explícitamente. Puede diferir
levemente del diagnóstico equivalente guardado por el orden de evaluación de
las operaciones matriciales; ambos están próximos al redondeo del solve.

El orden obtenido de diferencias sucesivas `M,2M,4M` fue `4.328`, `4.074` y
`4.018` para los triples que comienzan en `M=640,1280,2560`. Las mallas de
cuadratura más gruesas aún no están en el régimen asintótico. No se interpreta
como orden cuatro la totalidad de la tabla.

Con `M=10240`:

- Error absoluto del adjunto: `2.760e-11` en `H_h`.
- Diferencia relativa de controles en `L2(0,T;U_h)`: `4.101e-12`, evaluada con
  el Gramiano de referencia, sin cuadratura temporal del control.
- Diferencia del estado final independiente: `7.650e-12` en `H_h`, evaluando
  el control de Simpson con `W_VL` y la misma respuesta afín/rampa.
- Simetría ponderada: error relativo `9.435e-17`; autovalor mínimo
  `-4.373e-16`, compatible con redondeo.
- Deriva relativa de propagación: `6.824e-13`.
- `kappa(W_M)=4.281e16`, frente a `1.354e16` de Van Loan;
  `kappa(I+beta W_M)=86.774`, prácticamente igual a la referencia.
- Estado `WARNING` por casi singularidad y condición del Gramiano.

La condición de una matriz casi singular es muy sensible al redondeo; cambios
grandes de `kappa(W)` entre métodos no implican diferencias grandes en el
adjunto ni una mejora de controlabilidad.

El ensamblaje Van Loan tomó `0.0078 s`, frente a `0.5049 s` de Simpson con ese
`M`. El solve total tomó `0.0141 s` frente a `0.5092 s`. El pico observado por
`tracemalloc` fue aproximadamente `15.37 MB` y `6.30 MB`, respectivamente.
Son mediciones locales con instrumentación: el pico trazado no incluye todos
los espacios de trabajo nativos ni equivale al RSS del proceso.

## 5. Fase B: smoke test con un M común

Todos estos casos usaron `M=10240` fijo y tolerancia `1e-8`:

| mu | Error relativo W | Error relativo P | Residual relativo de referencia | Estado |
|---:|---:|---:|---:|---|
| 0.0 | `5.184e-10` | `1.125e-11` | `4.753e-12` | PASS |
| 0.1 | `3.519e-10` | `6.431e-12` | `1.086e-12` | WARNING |
| 0.2 | `7.054e-10` | `7.856e-12` | `3.562e-12` | WARNING |
| 0.3 | `4.627e-10` | `1.774e-11` | `3.472e-12` | WARNING |

Superar estas comparaciones de cuadratura permite ejecutar la fase C; no
elimina los avisos físicos/numéricos del Gramiano localizado. La nueva campaña
parte del `M` aceptado y habilita la comparación con refinamientos más finos,
registrando el `M` efectivo de cada caso y cada malla.

## 6. Fase C: campaña localizada completa

Las fases A/B pasaron antes de iniciar los 100 parámetros. Se ejecutó el YAML
nuevo con `M` inicial `10240`, chequeo de refinamiento activo y límite `40960`.
Los **100 casos devolvieron M efectivo 20480** y estado de cuadratura
`converged`. No hubo agotamientos del límite ni avisos de deriva excesiva.

| Indicador | Van Loan histórico | Simpson nuevo |
|---|---:|---:|
| PASS / WARNING / FAIL | 18 / 82 / 0 | **18 / 82 / 0** |
| Residual algebraico relativo máximo | `3.177e-13` | `3.416e-13` |
| Optimalidad relativa máxima | `1.933e-11` | `2.077e-11` |
| Error terminal absoluto máximo `H_h` | `0.0378361108430` | `0.0378361108432` |
| Condición máxima de W | `1.635e18` | `7.604e17` |
| Condición máxima del sistema terminal | `114.03229` | `114.03229` |
| Reducción mínima del costo | `98.4303 %` | `98.4303 %` |
| Tiempo medio por caso, solve y diagnóstico | `0.0283 s` | `1.2508 s` |
| Tiempo total guardado, con refinamiento/figuras | `5.63 s` | `179.55 s` |
| `mesh_all_converged` | true | true |
| `campaign_validated` | **false** | **false** |

Los tiempos de las campañas provienen de ejecuciones distintas; no son una
comparación controlada de rendimiento. La referencia y Simpson medidos en el
estudio A también muestran que Simpson necesita más tiempo a esta precisión.

La comparación por identificador de los 100 snapshots comprobó igualdad exacta
de coeficientes, máscara, datos iniciales y targets. Los cambios máximos fueron:

- Adjunto: `6.708e-11` absoluto en `H_h`, `1.776e-11` relativo.
- Estado final almacenado: `9.287e-13` en `H_h`.
- Error terminal absoluto: `3.234e-13`.
- Error de desplazamiento `L2_h`: `1.155e-13`.
- Energía del control: `7.328e-11`; costo óptimo: `3.782e-11`.
- Condición del sistema terminal: `2.529e-9`.

Los nueve representantes usaron `N=50,100,200`; las diferencias espaciales
decrecieron en `H_h` y `L2_h`. Cada solve de esas mallas también devolvió
`M=20480` con chequeo de cuadratura satisfactorio. Los máximos indicadores
relativos de cuadratura entre refinamientos fueron `6.776e-11`, `6.602e-10` y
`5.136e-9`, respectivamente. Esto comprueba el criterio configurado; no es una
certificación uniforme del error espacial ni de cuadratura.

Las razones finales de advertencia coinciden con las de la campaña histórica:
81 casos registran condición elevada de W, 74 casi singularidad y nueve avisos
de validación en mallas refinadas, con solapamientos entre esas razones.
Todos los estados individuales se conservaron: `18 PASS→PASS` y
`82 WARNING→WARNING`. La sustitución de backend no resuelve los modos poco
controlables del problema localizado.

El HDF5 completo conserva **100 snapshots** en `[0,0.3]`. El filtrado contiene
**18 PASS**, splits **13/3/2**, y cubre únicamente
`[0.0030303,0.0545455]`. Aunque mantiene el rol técnico `training_dataset`, es
un subconjunto de auditoría de una campaña que sigue sin validarse globalmente.

La comparación reproducible está en
[campaign_comparison.json](../outputs/local_control_linear_target_simpson/quadrature_benchmark/campaign_comparison.json)
y su CSV; el [resumen de campaña](../outputs/local_control_linear_target_simpson/summary.json)
registra configuración, estados y conteos del `M` efectivo.

## 7. Separación de errores y limitaciones

Los archivos guardan dos residuos diferentes:

\[
r_{alg}=(I+\beta W_M)P_M-b,\qquad
r_{ref}=(I+\beta W_{VL})P_M-b.
\]

Con `M=20`, el primero es del orden de `1e-13` relativo, pero el segundo vale
`0.1163`. Por tanto, un solve algebraico preciso no prueba que la cuadratura
sea adecuada. La identidad terminal y el costo calculados con `W_M` tampoco
son comprobaciones independientes de esa cuadratura; por eso se reportan
además estado, energía y costo evaluados con `W_VL`.

El estudio de Simpson mantiene `N` fijo. Las diferencias entre `N=50,100,200`
pertenecen a otro estudio, el de semidiscretización espacial. El error de
seguimiento del target con `beta` finito es otra cantidad distinta.

Se mantiene pendiente la normalización del error terminal relativo del target
lineal: el denominador basado en `Q_h` aplicado al target físico escala como
`sqrt(N)`. No se cambió el funcional ni esa definición; aquí se priorizan
errores terminales absolutos, `L2_h` y diferencias ponderadas de adjuntos.

## 8. Reproducción y artefactos

Desde la raíz del proyecto:

```bash
# Estudio de cuadratura y smoke test; no ejecuta la campaña completa
MPLBACKEND=Agg MPLCONFIGDIR=/tmp/wave_pdocp_mpl .venv/bin/python scripts/benchmark_gramian_simpson.py --config configs/local_control_linear_target_simpson_variable_damping.yaml

# Caso individual, seleccionando el backend desde el YAML real
MPLBACKEND=Agg MPLCONFIGDIR=/tmp/wave_pdocp_mpl .venv/bin/python scripts/run_local_control_linear_target.py --config configs/local_control_linear_target_simpson_variable_damping.yaml

# Campaña completa, después de verificar las fases A/B
MPLBACKEND=Agg MPLCONFIGDIR=/tmp/wave_pdocp_mpl .venv/bin/python scripts/run_parameter_sweep.py --config configs/local_control_linear_target_simpson_variable_damping.yaml

# Comparación con los artefactos históricos, sin nuevos solves
.venv/bin/python scripts/compare_gramian_campaigns.py

# Persistencia del dataset filtrado
.venv/bin/python scripts/validate_parameter_sweep.py --dataset data/datasets/wave_pdocp_fom_local_control_linear_target_simpson.h5 --metrics outputs/metrics/fom_local_control_linear_target_simpson.csv

# Pruebas rápidas y lint
.venv/bin/python -m pytest
.venv/bin/python -m ruff check src scripts tests
```

Los scripts rechazan archivos ya existentes sin `--overwrite`; ese flag se
usa solo sobre las nuevas rutas Simpson. La configuración anterior y sus
artefactos permanecen separados.

El [directorio del benchmark](../outputs/local_control_linear_target_simpson/quadrature_benchmark/)
contiene CSV de convergencia y smoke test, referencia Van Loan, informes de los
dos casos, matrices/adjuntos seleccionados en NPZ, resumen con metadata/hashes y
cinco figuras: error del Gramiano, error del adjunto, perfiles del adjunto,
estado final y control. Los archivos de campaña se especifican en el YAML
nuevo; sus nombres incluyen `simpson`.

## 9. Validación final y conservación de resultados

| Comprobación | Resultado |
|---|---|
| Suite rápida completa | **111 passed** |
| Ruff sobre `src scripts tests` | **All checks passed** |
| Persistencia del HDF5 Simpson filtrado frente a CSV | 18 muestras, splits `13/3/2` |
| Lectura validada del archivo completo y del filtrado | Correcta, backend Simpson en metadata |
| Chequeos de cuadratura de la campaña y sus mallas | Todos convergieron; cero agotamientos |
| Caso individual desde `--config` real | Ejecutado con rampa, soporte interior y `M=20480` |
| Artefactos históricos | **32 archivos con SHA-256 idéntico** al anterior a la campaña |

Las pruebas nuevas cubren `A=0`, caso escalar de orden cuatro, `B=0`, métricas
SPD no triviales, Simpson directo frente a propagación, entradas inválidas,
YAML anterior y nuevo, convergencia/agotamiento, residuos diferenciados,
preservación de frontera y máscara, propagación del backend a refinamiento,
persistencia y protección contra sobrescritura. Las campañas extensas quedan
fuera de la suite normal.

El manifiesto de conservación está en
[historical_artifact_verification.json](../outputs/local_control_linear_target_simpson/historical_artifact_verification.json).
También se conservan los logs de campaña y del caso individual bajo la carpeta
Simpson. Se inspeccionaron las figuras de convergencia y comparación del estado;
las curvas coinciden a la precisión observada numéricamente.
