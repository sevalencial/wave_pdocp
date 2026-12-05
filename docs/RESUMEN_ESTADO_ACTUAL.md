# Wave-PDOCP: resumen del estado actual

**Estado de la organización: 4 de diciembre de 2026.** El paquete se simplificó
a 20 módulos y un `__init__.py`, sin subpaquetes. El recorrido actual y los
comandos están en el [README](../README.md); la tabla de migración, limpieza y
evidencia de equivalencia están en
[REFACTORIZACION_WAVE_PDOCP.md](REFACTORIZACION_WAVE_PDOCP.md).
La campaña principal sigue siendo Sinc móvil, con 100 WARNING, sin splits ni
dataset de entrenamiento y `campaign_validated=false`. Se conserva la política
de validación. POD, entrenamiento y cambios de normalización/admisión quedan
pendientes. Las secciones siguientes son contexto histórico: sus árboles,
imports y conteos de pruebas corresponden a sus fechas.

La refactorización pasa 189 pruebas y Ruff. Los tres casos de referencia
coinciden exactamente en P, W, estado y control; la nueva campaña temporal
de 100 parámetros coincide exactamente en adjuntos, estados y métricas
comparadas. La auditoría de los 100 adjuntos originales frente a Lyapunov
conserva error relativo máximo `4.13e-11`. Los 282 archivos protegidos no
cambiaron; cargan los nueve YAML y los 13 HDF5 con sus splits originales.

**Fecha de revisión histórica:** 23 de octubre de 2026.

**Hito de control móvil, 11 de noviembre de 2026:** se incorporó una máscara
suave quintica con soporte afín en mu y eps fijo. La demostración de Lipschitz
de B, W y P para malla fija, el contrato YAML y las validaciones están en
[RESULTADOS_CONTROL_MOVIL_LIPSCHITZ.md](RESULTADOS_CONTROL_MOVIL_LIPSCHITZ.md).
Los YAML históricos siguen utilizando su máscara binaria fija.
Se completaron 100 parámetros (0 PASS, 100 WARNING, 0 FAIL), auditoría
independiente de todos los adjuntos y nueve casos espaciales. No se creó
dataset filtrado/splits. Pasan 185 pruebas y se preservaron 163 archivos
históricos. Para N=200, mu=.3, el chequeo de W requirió n=4096.

**Actualización del 11 de noviembre de 2026:** se implementó Sinc como tercer
backend del Gramiano y se completaron los estudios y campañas de 100 casos a
N=100 fijo. El informe actual es
[RESULTADOS_CUADRATURA_SINC_GRAMIANO.md](RESULTADOS_CUADRATURA_SINC_GRAMIANO.md).

**Hito anterior:** el benchmark localizado pasó a usar damping
constante `d(x)=10`. Su ejecución y la limitación de la referencia Van Loan se
documentan en [BENCHMARK_LOCAL_DAMPING_10.md](BENCHMARK_LOCAL_DAMPING_10.md).

**Actualización posterior a esta revisión:** se implementó y ejecutó el bloque
Simpson del Gramiano. La sección 9 resume ese avance; las secciones anteriores
conservan el contexto que sirvió de base al benchmark. El informe completo está
en [RESULTADOS_GRAMIANO_SIMPSON_LOCAL.md](RESULTADOS_GRAMIANO_SIMPSON_LOCAL.md).

Este resumen describe el árbol de trabajo actual, incluidos los cambios locales
que ya existían antes de la revisión. Se contrastaron documentación, código,
configuraciones, pruebas, CSV, JSON, HDF5 y figuras representativas. Las cifras de
las campañas provienen de los artefactos guardados; no se repitieron los barridos
completos de 100 parámetros durante esta revisión.

## 1. Qué estamos construyendo y dónde estamos

La tesis estudia control óptimo paramétrico de la ecuación de ondas 1D. Su
objetivo posterior es aprender el mapa de los campos físicos al **adjunto óptimo
terminal** `P_T`, comparando reducción lineal con modelos neuronales. Desde ese
adjunto se reconstruye el control óptimo y se obtiene el estado final alcanzado.

Actualmente tenemos una implementación funcional del **FOM**, con discretización
espacial, tiempo continuo, validación numérica, barridos paramétricos,
refinamiento de malla, visualizaciones y persistencia de datasets.

Hay dos campañas disponibles: una con control global que supera los criterios
configurados, y otra con control localizado y frontera no homogénea que mantiene
advertencias del Gramiano. **POD/RB, redes neuronales y certificación del
surrogate todavía no están implementados.**

## 2. Formulación matemática vigente

La ecuación física es

\[
\partial_{tt}y_\mu-\partial_x(c_\mu^2(x)\partial_xy_\mu)
+d_\mu(x)\partial_ty_\mu=\chi_\omega(x)u_\mu(x,t).
\]

El funcional combina esfuerzo de control y error terminal:

\[
J_\mu(u)=\frac12\int_0^T\|u(t)\|_U^2\,dt
+\frac\beta2\|Y_\mu(T)-Y_\mu^T\|_H^2.
\]

Con `N` nodos interiores y `h=L/(N+1)`, el estado tiene dimensión `2N` y el
control distribuido dimensión `N`. Las decisiones que se conservan son:

- Diferencias finitas conservativas para `d/dx(c_mu^2 dy/dx)`, evaluando `c_mu`
  directamente en los `N+1` semipuntos.
- Producto interno fijo `Q_h = diag(K_h, h I)` para el estado y `R_h = h I`
  para el control; `K_h` es la rigidez de la norma `H_0^1`.
- Adjuntos ponderados `A† = Q_h^{-1} A.T Q_h` y
  `B† = R_h^{-1} B.T Q_h`, calculados mediante solves.
- Semigrupo `S(t)=exp(tA)` y Gramiano mediante exponencial de bloques tipo
  Van Loan. El bloque del Gramiano tiene dimensión `4N × 4N`.
- Resolución de sistemas lineales sin formar inversas explícitas.
- Tiempo continuo: las muestras temporales del control sirven para dibujarlo;
  no definen pasos de evolución del FOM.

Para frontera homogénea, la ecuación central es

\[
(I+\beta W_{\mu,h}(T))P_{\mu,h}^T
=\beta\bigl(e^{TA_{\mu,h}}Y_{\mu,h}^0-Y_{\mu,h}^T\bigr).
\]

El target ya está definido en tiempo final. El control se reconstruye como
`u*(t) = -B† exp((T-t)A†) P_T`. La energía de control se calcula mediante
`P_T.T @ Q_h @ W @ P_T`, sin cuadratura temporal.

### Extensión actual para la frontera derecha

El experimento localizado prescribe

\[
y(0,t)=0,\qquad y(L,t)=g(t),\qquad
g(t)=3(t/T)^2-2(t/T)^3.
\]

La rampa cumple `g(0)=0`, `g(T)=1` y derivada cero en ambos extremos temporales.
Es un dato de frontera; el control sigue siendo una fuente interior distribuida.

Se usa la elevación `y=z+g(t)x/L`. El estado transformado satisface un sistema
afín con forzamiento polinómico. Su respuesta `q(T)` se obtiene con una
exponencial matricial aumentada. La ecuación terminal queda

\[
(I+\beta W)P^T=\beta\bigl(S(T)Z^0+q(T)-Z^T\bigr),
\]

donde `Z^0=Y^0` y `Z^T=Y^T-(x/L,0)`. El estado físico final suma respuesta
libre, respuesta afín y elevación, y resta `W P_T`. La rampa no modifica `W`
para unos mismos `A` y `B`.

## 3. Arquitectura implementada

El paquete está en `src/wave_pdocp/`. Se usan clases para configuración y
coordinación, y funciones para las operaciones matemáticas.

| Capa | Responsabilidad actual |
|---|---|
| `domain/` | `SpatialGrid`, `WaveParameter`, campos evaluados, `ParameterSpace`, familia paramétrica y perfiles iniciales/objetivo. |
| `discretization/` | Operador conservativo, damping, máscara diagonal y productos internos `K_h`, `Q_h`, `R_h`. |
| `operators/` | Ensamblaje de `A/B`, adjuntos ponderados, semigrupo, Gramiano y forzamiento de frontera. |
| `fom/` | `FOMSolver`, resultado `FOMSolution`, reconstrucción del control y del estado terminal. |
| `diagnostics/` | Optimalidad, residuos, costo, espectros, condicionamiento, clasificación, sensibilidad y comparación de mallas. |
| `orchestration/` | `SingleMuExperiment` y `ParameterSweepExperiment`; ejecución coordinada de los flujos. |
| `data/` | Esquema de muestras, extracción/apilado de snapshots y splits reproducibles. |
| `io/` | YAML validado con Pydantic, HDF5, CSV, JSON y metadata de reproducibilidad. |
| `visualization/` | Figuras por caso y campaña, mapas de adjuntos y refinamiento. |

`reduction/`, `surrogates/`, `certification/`, `metrics/` y `utils/` solo
contienen sus `__init__.py`. Los diagnósticos efectivos están en
`diagnostics/`. `notebooks/`, `data/raw/` y `data/processed/` están vacíos.

`WaveParameter` permite constantes o funciones espaciales para coeficientes y
datos iniciales/terminales. La familia del barrido varía únicamente la amplitud
de la velocidad. `ParameterSpace` conserva un eje paramétrico explícito `(M,p)`,
pero el muestreo uniforme, la configuración y el barrido implementados son 1D.

La reconstrucción disponible devuelve el control muestreado y el estado
terminal; todavía no hay una API dedicada para reconstruir toda la trayectoria
del estado.

## 4. Experimentos y resultados disponibles

Las dos campañas usan `L=1`, `T=2`, `beta=100`, malla base `N=100`,
100 parámetros uniformes `mu ∈ [0,0.3]` y los coeficientes

\[
c_\mu(x)=1+\mu\sin(2\pi x/L),\qquad
d_\mu(x)=0.1+0.05\cos(2\pi x/L).
\]

Así, `0.7 ≤ c_mu ≤ 1.3` y `0.05 ≤ d_mu ≤ 0.15`.

| Característica | Control global | Control localizado vigente |
|---|---|---|
| Configuración | `configs/parameter_sweep.yaml` | `configs/local_control_linear_target.yaml` |
| Soporte del control | `(0,1)` | `(0.3,0.7)`, extremos excluidos |
| Estado inicial | `(0,0)` | `(sin(pi x),0)` |
| Target físico | `(sin(pi x),0)` | `(x,0)` |
| Fronteras | Homogéneas | Izquierda cero; derecha con rampa a uno |
| PASS / WARNING / FAIL | **100 / 0 / 0** | **18 / 82 / 0** |
| Residual relativo máximo | `4.61e-14` | `3.18e-13` |
| Optimalidad relativa máxima | `4.28e-12` | `1.93e-11` |
| Error terminal relativo reportado en `H_h` | `1.0653–1.1329 %` | `0.3485–0.3784 %` |
| Condición máxima del Gramiano en `H_h` | `3.445` | `1.64e18` |
| Condición máxima de `I+beta W` en `H_h` | `3.400` | `114.03` |
| Reducción mínima de costo frente a control nulo | `98.893 %` | `98.430 %` |
| Representantes con refinamiento `N=50,100,200` | 8 | 9, incluyendo `mu=0.2` |
| Diferencias de adjuntos decrecientes | Sí | Sí |
| `campaign_validated` guardado | **true** | **false** |
| Muestras en el HDF5 filtrado | 100 | 18 |
| Split train / validation / test | `75 / 15 / 10` | `13 / 3 / 2` |

Fuentes numéricas: [resumen global](../outputs/parameter_sweep/summary.json),
[resumen local](../outputs/local_control_linear_target/summary.json) y tablas
de [métricas](../outputs/metrics/).

### Casos individuales

El ejemplo de coeficientes variables con control global y `mu=0.2` conserva
resultados en `outputs/single_mu_variable/`: residual relativo `3.18e-14`,
error terminal relativo `1.096 %`, condición del sistema `2.231` y costo
`2.67434`, frente a `246.72022` sin control.

Para el caso localizado vigente `mu=0.2`, los resultados están en
`outputs/local_control_linear_target/mu_0.2000/`:

- Residual relativo: `6.54e-14`; optimalidad relativa: `4.11e-12`.
- Error terminal absoluto en `H_h`: `0.0351364`; relativo reportado: `0.3514 %`.
- Error de desplazamiento en `L2_h`: `0.0108063`, equivalente a `1.8857 %`.
- Energía del control: `7.38125`; costo óptimo: `3.75236`, frente a `240.51923`
  con control nulo y la misma frontera prescrita.
- Condición del Gramiano: `1.35e16`; condición del sistema: `86.774`.
- Estado `WARNING`, por `gramian_near_singular` y `gramian_condition_number`.

Las diferencias relativas de adjuntos entre `50→100` y `100→200` nodos son
`0.05808→0.02489` en `H_h` y `0.13568→0.05258` en `L2_h`.

La primera versión del experimento localizado mantenía frontera homogénea y
un target lineal incompatible con ella. Sus cifras de **12 PASS / 88 WARNING**
son históricas. La rampa y los artefactos actuales las reemplazan; el historial
se conserva en el [plan del experimento](PLAN_TRABAJO_FOM_CONTROL_LOCAL_TARGET_LINEAL.md).

## 5. Datos, validación y reproducibilidad

Cada campaña guarda un HDF5 completo de snapshots finitos y otro filtrado por
estado `PASS`. El archivo completo puede conservar soluciones `WARNING` e
incluso `FAIL` finitas para auditoría; las excepciones sin solución quedan
registradas en CSV.

Los HDF5 contienen `/metadata`, `/samples` y `/splits`. Por muestra se guardan
parámetro, identificador, estado, campos físicos, coeficientes en semipuntos,
adjunto final y estado físico final. Para la malla base:

- `mu`: `(M,1)`; campos nodales: `(M,100)`; `wave_speed_half`: `(M,101)`.
- `final_adjoint` y `final_state`: `(M,200)`.
- No se almacenan las matrices FOM por muestra.

La metadata incluye configuración, fórmulas, cotas físicas, fecha, versión,
semilla 42, hashes de código/configuración y commit cuando pudo recuperarse.
Los splits son aleatorios, disjuntos, persistidos y reproducibles. Evalúan
interpolación dentro del rango disponible; no demuestran extrapolación.

| Artefacto | Campaña global | Campaña localizada |
|---|---|---|
| HDF5 filtrado | `data/datasets/wave_pdocp_fom.h5` | `data/datasets/wave_pdocp_fom_local_control_linear_target.h5` |
| Snapshots completos | `outputs/parameter_sweep/validated_snapshots.h5` | `outputs/local_control_linear_target/validated_snapshots.h5` |
| CSV del barrido | `outputs/metrics/fom_parameter_sweep.csv` | `outputs/metrics/fom_local_control_linear_target.csv` |
| CSV de malla | `outputs/metrics/fom_mesh_refinement.csv` | `outputs/metrics/fom_local_control_linear_target_mesh_refinement.csv` |
| Resumen, log y figuras | `outputs/parameter_sweep/` | `outputs/local_control_linear_target/` |

Los diagnósticos comprueban finitud, residual, identidad terminal del adjunto,
simetría ponderada y positividad del Gramiano, espectro disipativo, energía y
`J(u*) ≤ J(0)`. También monitorean condicionamiento, seguimiento del target,
tiempo de ejecución y sensibilidad local. Los umbrales están en los YAML.
El refinamiento puede elevar una muestra a `WARNING` tras el solve inicial.

## 6. Límites y pendientes identificados

1. **Validación de la campaña localizada.** Las advertencias se concentran en
   la condición/casi singularidad del Gramiano, también en mallas refinadas.
   El sistema realmente resuelto tiene condición mucho menor. Hay que estudiar
   esta diferencia y los modos de alta frecuencia antes de considerar validado
   todo el benchmark. `mesh_all_converged=true` solo expresa que las diferencias
   entre mallas superan el criterio configurado; no es una certificación.

2. **Cobertura del dataset localizado.** El archivo completo tiene 100
   snapshots, pero los 18 `PASS` del HDF5 filtrado cubren únicamente
   `mu ∈ [0.0030303,0.0545455]`. Aunque su metadata usa el rol
   `training_dataset`, debe interpretarse como un subconjunto de auditoría de
   una campaña aún no validada, sin cobertura de todo `[0,0.3]`.

3. **Normalización del error relativo del target lineal.** Por inspección de
   `diagnostics/fom.py`, el denominador usa el target físico nodal con `Q_h`.
   Para `L=1`, `Y_T=(x,0)`, esta norma es `sqrt(N)`: vale `7.071`, `10` y
   `14.142` para `N=50,100,200`. El error terminal sí tiene traza homogénea tras
   la elevación, pero ese denominador depende de la malla. Por ello, la bajada
   del porcentaje relativo no prueba convergencia ni permite comparar
   directamente los porcentajes de ambos benchmarks. En `mu=0.2`, el error
   absoluto cambia mucho menos: `0.035363→0.035136→0.035024`. Conviene revisar
   la normalización antes de interpretar nuevos estudios; aquí no se cambió
   el funcional ni el código.

4. **Compatibilidad de figuras con resultados antiguos.** Los CSV globales
   guardados no incluyen `displacement_l2_error` ni
   `relative_adjoint_difference_l2`, columnas que el graficador actual consulta
   directamente. La lectura de HDF5 y la auditoría de persistencia pasan, pero
   la regeneración de figuras antiguas requiere atender esa compatibilidad.

5. **Reducción, aprendizaje y certificación.** Faltan el análisis POD/SVD/RB,
   preparación de tensores y normalización para ML, entrenamiento e inferencia
   de U-Net 1D y estimadores de error del surrogate. La entrada propuesta usa
   campos físicos y la salida dos canales del adjunto. PyTorch y las demás
   dependencias instaladas todavía no implican un pipeline de entrenamiento.

6. **Escala y alcance paramétrico.** La implementación usa matrices densas y
   exponenciales completas. El muestreo multidimensional y los splits
   bloqueados/de extrapolación siguen pendientes. El residual pequeño valida
   el sistema discreto; el seguimiento con `beta` finito y la convergencia
   espacial deben analizarse por separado.

## 7. Verificación realizada en esta revisión

Con el entorno local del proyecto:

| Comprobación | Resultado |
|---|---|
| `.venv/bin/python -m pytest` | **75 passed**, en 2.20 s |
| `.venv/bin/python -m ruff check src scripts tests` | **All checks passed** |
| Auditoría del dataset global frente al CSV | 100 muestras; splits `75/15/10` |
| Auditoría del dataset localizado frente al CSV | 18 muestras; splits `13/3/2` |
| Lectura con validación del esquema de los cuatro HDF5 | Correcta |

Las pruebas incluyen solución modal analítica, flujo variable manufacturado,
dualidad ponderada, disipación, optimalidad, soporte del control, respuesta
polinómica de frontera, persistencia, splits y campañas pequeñas de integración.
Los recuentos de 67, 71 y 74 pruebas presentes en documentos anteriores son
históricos; el árbol revisado reúne 75 casos.

## 8. Puntos de entrada para continuar

Los comandos se ejecutan desde la raíz del repositorio, con `.venv` disponible:

```bash
# Caso variable con control global
.venv/bin/python scripts/run_single_mu.py

# Caso localizado representativo
MPLBACKEND=Agg .venv/bin/python scripts/run_local_control_linear_target.py

# Campañas completas
MPLBACKEND=Agg .venv/bin/python scripts/run_parameter_sweep.py --config configs/parameter_sweep.yaml
MPLBACKEND=Agg .venv/bin/python scripts/run_parameter_sweep.py --config configs/local_control_linear_target.yaml

# Auditorías sin repetir los solves
.venv/bin/python scripts/validate_parameter_sweep.py
.venv/bin/python scripts/validate_parameter_sweep.py --dataset data/datasets/wave_pdocp_fom_local_control_linear_target.h5 --metrics outputs/metrics/fom_local_control_linear_target.csv
```

Los resultados de las campañas y del caso localizado ya existen; esos scripts
requieren `--overwrite` explícito para reemplazarlos. También hay scripts para
reconstruir/graficar el caso global, construir otro dataset desde snapshots y
regenerar figuras, con la salvedad de compatibilidad del punto 6.4.

El stack declarado es Python `>=3.11`, NumPy, SciPy, Matplotlib, h5py, pandas,
YAML/Pydantic, pytest y herramientas de desarrollo; `uv.lock` fija las
dependencias. PyTorch, scikit-learn y TensorBoard están declarados para las
etapas posteriores.

Para continuar el desarrollo, las referencias principales son
[AGENTS.md](../AGENTS.md), el [contexto matemático](WAVE_PDOCP_CONTEXT.md)
—en particular sus secciones 42–44—, las
[tareas del barrido FOM](PARAMETER_SWEEP_FOM_TASKS.md), los
[resultados globales](PARAMETER_SWEEP_RESULTS.md) y el
[plan del experimento localizado](PLAN_TRABAJO_FOM_CONTROL_LOCAL_TARGET_LINEAL.md),
especialmente su sección 10. Varias secciones iniciales describen etapas ya
superadas; este resumen distingue esas etapas de la implementación vigente.

## 9. Actualización: backend Simpson implementado y verificado

El Gramiano ahora admite `van_loan` y `simpson`, seleccionables por YAML y
`FOMSolver`; los YAML anteriores usan Van Loan por defecto. Simpson conserva
los productos internos, adjuntos ponderados, control distribuido, rampa,
respuesta afín y dinámica continua en tiempo. Su chequeo opcional duplica los
subintervalos y registra método, `M` efectivo, diferencia y estado de convergencia.

En `mu=0.2`, `N=100`, el primer `M` ensayado que cumple `1e-8` para Gramiano
y adjunto fue `10240`. El smoke test de cuatro parámetros también pasó.
La nueva campaña de 100 parámetros, con chequeo automático, usó `M=20480`;
todos los chequeos de cuadratura y el decrecimiento de diferencias espaciales
pasaron. Se mantienen 18 `PASS`, 82 `WARNING`, 0 `FAIL` y
`campaign_validated=false` por el Gramiano. La diferencia relativa máxima de
adjuntos respecto a Van Loan fue `1.78e-11`.

Las salidas están en `outputs/local_control_linear_target_simpson/` y en nuevos
CSV/HDF5 con sufijo Simpson. El archivo completo tiene 100 snapshots y el
filtrado 18, splits `13/3/2`, con la misma cobertura limitada. Se verificaron
32 artefactos históricos sin cambios. La suite pasa ahora **111 tests** y Ruff.
Simpson fue más costoso a la tolerancia estudiada; Van Loan conserva su lugar
como default. Los límites sobre entrenamiento y normalización siguen vigentes.

## 10. Actualización: amortiguamiento constante 10

El YAML principal del benchmark localizado con Simpson fija ahora
`problem_data.damping: 10.0`, con nuevas rutas `simpson_d10`. La configuración
anterior, con damping variable, está archivada como
`configs/local_control_linear_target_simpson_variable_damping.yaml`.

El caso `mu=0.2` ya se ejecutó: Simpson converge internamente con `M=20480`,
residual relativo `1.22e-13` y condición del sistema terminal `8.08846`.
Persisten los avisos del Gramiano. La comparación con Van Loan se estabiliza
en torno a `4e-7`, superior a la tolerancia `1e-8`, mientras una referencia
independiente por Lyapunov coincide con Simpson a `3.2e-10` en el Gramiano.
La campaña de 100 parámetros se ejecutó posteriormente con sus advertencias;
los resultados están en la sección 11.

Se aprobaron 118 tests y Ruff. Los 75 artefactos de resultados anteriores
conservan su SHA-256. El informe detallado del cambio es
`docs/BENCHMARK_LOCAL_DAMPING_10.md`.

## 11. Barrido completo de 100 parámetros con damping 10

La campaña con `d(x)=10` terminó con **0 PASS, 100 WARNING y 0 FAIL** después
del refinamiento espacial. Todos los chequeos internos de Simpson convergieron:
`M=20480` en la malla base y `M=40960` para `N=200`. Las diferencias espaciales
decrecieron en los nueve representantes, con máximo residual relativo
`3.52e-13`. El tiempo total fue `250.41 s`.

Los avisos del Gramiano y del refinamiento se mantienen, junto con avisos de
rendimiento en las mallas más finas. `campaign_validated` sigue siendo `false`.
El HDF5 completo conserva los 100 snapshots; el filtrado por PASS tiene cero
muestras y no contiene splits de entrenamiento. Se verificó la persistencia
y se conservaron sin cambios los 99 artefactos que existían antes del barrido.
El informe actualizado es `docs/BENCHMARK_LOCAL_DAMPING_10.md`.

## 12. Actualización: cuadratura Sinc del Gramiano

El FOM admite ahora Van Loan, Simpson y Sinc por YAML. Van Loan es el default;
Sinc conserva adjuntos ponderados, tiempo continuo, lifting y RHS afín.
Para el caso d_mu=10 y N=100, la elección operativa fue n=2048, 4098 nodos y
banda Sinc pi/64. La banda pi/2 se estudió como selección inicial y no alcanzó
la precisión objetivo en n<=512.

El estudio individual y los cuatro parámetros pasaron los chequeos
independientes bajo 1e-8. Se ejecutaron 100 casos por método: 2 PASS,
98 WARNING, 0 FAIL para Sinc y Van Loan a N=100 fijo. La auditoría de los 100
adjuntos Sinc dio error relativo máximo 9.80e-11 frente a Lyapunov. La referencia
Van Loan conserva su limitación de precisión, registrada por separado.

Los archivos completos tienen 100 muestras; los filtrados tienen dos PASS,
sin splits. Se mantiene campaign_validated=false. Se aprobaron 161 tests y
Ruff y se preservaron 116 artefactos/configuraciones anteriores. La campaña
Sinc no es un nuevo estudio de convergencia espacial. El informe detallado
está en `docs/RESULTADOS_CUADRATURA_SINC_GRAMIANO.md`.
