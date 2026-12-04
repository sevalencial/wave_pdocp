# Cuadratura Sinc del Gramiano: implementación y resultados

**Fecha del hito: 11 de noviembre de 2026.** Implementación de
[TAREAS_CUADRATURA_SINC_GRAMIANO.md](TAREAS_CUADRATURA_SINC_GRAMIANO.md).

## Resultado del estudio individual y de cuatro parámetros

Se implementó `gramian.method: sinc`, preservando Van Loan por defecto y
Simpson. El método usa la transformación logística single-exponential y los
índices exactos `k=-n,...,n+1`, con `2n+2` pesos positivos.

Para el benchmark localizado con damping físico constante 10, `N=100`, `T=2`,
`beta=100` y `mu=0.2`, la banda inicial `d_strip=pi/2` no alcanzó precisión
suficiente hasta `n=512`. Una banda más estrecha, `pi/64`, permitió alcanzar
errores relativos de **`3.41e-10` en W y `6.36e-11` en P** con `n=2048`
frente al chequeo independiente por Lyapunov. El refinamiento a `n=4096`
confirmó esa precisión. El mismo `n=2048` pasó los cuatro parámetros
`mu=0,0.1,0.2,0.3`.

Se completaron después **100 casos Sinc y 100 Van Loan**, ambos a N=100 fijo:
**2 PASS, 98 WARNING, 0 FAIL** por método. La auditoría independiente de los
100 adjuntos Sinc dio un error relativo máximo de **`9.80e-11`**. Las
advertencias del Gramiano persisten y `campaign_validated=false`.

La discrepancia conocida de Van Loan con damping 10 permanece visible: para
`mu=0.2`, el error de Sinc respecto a Van Loan se estabiliza cerca de `3.97e-7`.
**La tolerancia frente a Van Loan no pasó.** La calificación independiente usa
explícitamente Lyapunov y refinamientos Sinc; no es un fallback del backend ni
una certificación rigurosa del error. Ambos criterios se registran por separado.

## 1. Integración y contrato de configuración

La configuración del nuevo experimento está en
[local_control_linear_target_damping10_sinc.yaml](../configs/local_control_linear_target_damping10_sinc.yaml).
Su hermana Van Loan es
[local_control_linear_target_damping10_van_loan.yaml](../configs/local_control_linear_target_damping10_van_loan.yaml).
Comparten exactamente dominio, malla, datos físicos, región de control,
estado inicial, target y rampa. `problem_data.damping: 10.0` reutiliza la opción
ya implementada; no se introdujo una constante física dentro del solver.

```yaml
gramian:
  method: sinc
  sinc:
    n: 2048
    strip_half_width: 0.04908738521234052  # pi/64, banda Sinc
    convergence_check: false             # estudio explícito en el benchmark
    refinement_factors: [1, 2, 4]
    gramian_rtol: 1.0e-8
    adjoint_rtol: 1.0e-8
    max_n: 8192
    exponential_action: expm
problem_data:
  damping: 10.0                          # amortiguamiento físico
```

Los defaults de `SincConfig` son `n=32`, banda `pi/2`, chequeo activo y
`max_n=512`. Son valores iniciales; no garantizan precisión para cualquier
matriz. El YAML operativo refleja las mediciones de este problema.

**Política de convergencia:** Sinc devuelve siempre el `n` solicitado.
Con `convergence_check=true`, calcula las matrices y adjuntos de los niveles
`n*refinement_factors`, dentro de `max_n`, y reporta el mayor error del nivel
base frente a los niveles finos. Solo informa `converged` si se completaron
todos los niveles y se cumplieron ambas tolerancias. Si falta presupuesto o
precisión, informa `not_converged` y la validación añade un WARNING.
Con `false`, informa `not_checked`; la calificación externa queda en los CSV
y JSON del benchmark. No se eleva `n` silenciosamente.

Para calcular los errores de P, el ensamblador recibe `beta` y el mismo RHS
afín ya calculado por el FOM. La fórmula de ese RHS y la reconstrucción no
cambian. Los checks opcionales resuelven sistemas auxiliares con los Gramianos
finos; el solve devuelto usa el Gramiano base.

`GramianInfo`, CSV y metadata HDF5 registran `n`, nodos, banda, sigma, acción
exponencial, evaluaciones realmente realizadas, redondeos en los extremos,
pesos subdesbordados, niveles comprobados, errores W/P, tolerancias y tiempo.
La lectura de HDF5 anteriores conserva compatibilidad.

## 2. Método numérico y estructura de Hilbert

Se implementan

\[
\sigma_n=\sqrt{2\pi d_{strip}/n},\quad
t_k=T\operatorname{sigmoid}(k\sigma_n),\quad
w_k=\sigma_n T\frac{e^{-|k\sigma_n|}}{(1+e^{-|k\sigma_n|})^2},
\qquad k=-n,\ldots,n+1.
\]

La fórmula de pesos evita restar `1-sigmoid(s)` cuando la sigmoid ya redondea
a uno. Se registran nodos que redondean a 0/T y pesos que subdesbordan. Los
nodos coincidentes en aritmética flotante comparten una exponencial y suman
todos sus pesos; no se eliminan contribuciones.

Para `Q=C.T C`, `R=L L.T`, se usa el factor `X0=C B L^{-T}` y

\[
\widetilde W_n=\sum_k w_k X_kX_k^T,
\qquad X_k=\exp(t_k C A C^{-1})X_0.
\]

Se recupera W con solves triangulares. Así se usa el adjunto ponderado
correcto y se preserva positividad/simetría hasta redondeo. No se calculan
inversas explícitas ni se simetriza W en coordenadas originales.

Cada nodo no uniforme se evalúa mediante `expm` o `expm_multiply`; no se usa
la recurrencia uniforme de Simpson. Ambas acciones se contrastaron en tests
y mediciones. La API de tiempos múltiples de `expm_multiply` usa puntos
equiespaciados, por lo que aquí se evalúa cada tiempo distinto por separado.
[Documentación de SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.expm_multiply.html).

El tiempo de la dinámica permanece continuo. Los nodos pertenecen a la
cuadratura de W, sin time stepping del estado o de la respuesta afín.

## 3. Cotas teóricas y alcance

Se conservaron las fórmulas de la especificación, que remite a Lund–Bowers,
capítulo 3, §3.2, teoremas 3.7–3.8. La referencia bibliográfica es
[Sinc Methods for Quadrature and Differential Equations, SIAM](https://epubs.siam.org/doi/book/10.1137/1.9781611971637).
El PDF mencionado en el plan no está en el árbol revisado; estas ecuaciones
se documentan a partir de la especificación, sin atribuir una lectura de ese PDF.

Con `H(s)=F(psi(s))*psi'(s)`, se distingue el error de la suma infinita:

\[
\|W-W_\sigma^\infty\|
\le \mathcal N_{\mu,h,d}
\frac{e^{-2\pi d/\sigma}}{1-e^{-2\pi d/\sigma}},
\]

del error de truncamiento, con colas izquierda `k<=-n-1` y derecha `k>=n+2`:

\[
\|W_\sigma^\infty-W_n\|
\le C_0\sigma\frac{e^{-(n+1)\sigma}+e^{-(n+2)\sigma}}{1-e^{-\sigma}}
\le2C_0e^{-n\sigma}.
\]

Si `sigma<=2*pi*d/log(2)`, ambas expresiones permiten escribir

\[
\|W-W_n\|\le K_{\mu,h,d}e^{-\sqrt{2\pi dn}},
\qquad K=2(\mathcal N_{\mu,h,d}+C_0).
\]

Para la banda operativa `pi/64`, la condición de simplificación se cumple
desde `n>=2`; el estudio comienza en 4. Para `pi/2` se cumple desde n=1.
La positividad da

\[
\|P_n-P\|_{H_h}\le\beta\|W_n-W\|_{H_h\to H_h}\|P\|_{H_h}.
\]

Una cota suficiente formal para error relativo epsilon es
`n >= log(beta*K/epsilon)^2/(2*pi*d)` cuando `beta*K>epsilon`, comprobando
también la condición de sigma. K no se estimó numéricamente aquí; por tanto,
no se presenta esa fórmula como un selector certificado de n.

La tasa es raíz-exponencial a `mu,N,d_strip` fijos. La relación asintótica
`n=O(log(1/epsilon)^2)` no es una tasa logarítmica de convergencia. Las
constantes pueden crecer con las altas frecuencias y la banda; el resultado
con `pi/2,n=512` muestra por qué la fórmula no garantiza pocos nodos en este
problema. Tampoco se infiere uniformidad al refinar la malla espacial.

## 4. Estudio de n en mu=0.2

Todas las mediciones usan `N=100`, `T=2`, `beta=100`, `d_mu=10`, control
distribuido estricto en `(0.3,0.7)`, estado inicial seno, target lineal y la
misma rampa derecha. Las comparaciones verifican igualdad exacta de A, B,
adjuntos, RHS, respuesta afín y lifting entre métodos.

La referencia independiente resuelve, para A estable, la ecuación de Lyapunov
en coordenadas ponderadas y recupera el horizonte finito mediante
`W(T)=W_inf-S(T) W_inf S(T).T` en esas coordenadas. Su residual relativo fue
`8.53e-14`. Es un diagnóstico adicional, no un cuarto backend seleccionable.

Con banda inicial `pi/2`, los errores relativos de W frente a ese chequeo
fueron `0.6973, 0.6183, 0.5554, 0.4891, 0.3463, 0.2880, 0.1966, 0.1334`
para `n=4,8,16,32,64,128,256,512`. No se alcanzó el objetivo `1e-8` en ese rango.

Para `d_strip=pi/64`:

| n | Nodos | Error relativo W, Lyapunov | Error relativo P, Lyapunov | Error relativo W, Van Loan | Tiempo W (s) |
|---:|---:|---:|---:|---:|---:|
| 32 | 66 | `5.926e-1` | `1.146e-1` | `5.926e-1` | 0.0684 |
| 64 | 130 | `2.646e-1` | `3.732e-2` | `2.646e-1` | 0.1317 |
| 128 | 258 | `5.361e-2` | `9.050e-3` | `5.361e-2` | 0.2494 |
| 256 | 514 | `4.899e-3` | `7.121e-4` | `4.899e-3` | 0.4724 |
| 512 | 1026 | `9.720e-5` | `1.811e-5` | `9.729e-5` | 0.9014 |
| 1024 | 2050 | `5.354e-7` | `9.977e-8` | `7.209e-7` | 1.7393 |
| **2048** | **4098** | **`3.411e-10`** | **`6.356e-11`** | `3.966e-7` | **3.3869** |
| 4096 | 8194 | `6.924e-14` | `1.703e-13` | `3.966e-7` | 6.2238 |

El primer n ensayado que cumple ambas tolerancias y coincide con el nivel
siguiente es **2048**. Las diferencias relativas `2048 vs 4096` fueron
`3.411e-10` en W y `6.356e-11` en P. No se afirma minimalidad absoluta.
La curva es compatible con la guía raíz-exponencial en el régimen fino;
en `n=4096` ya pesa el redondeo, por lo que no se ajustó un exponente empírico.

Para n=2048, el residual algebraico relativo fue `1.24e-13`; el residual
independiente con W de Lyapunov, `4.33e-11`. El error terminal absoluto fue
`0.16494266`, el de desplazamiento L2_h `0.03352985`, la energía `4.21769661`
y el costo `3.46915232`. El estado sigue WARNING por el Gramiano; la condición
del sistema terminal fue `8.08846`. Los dos componentes de P y el estado
terminal se comparan en las figuras.

La diferencia de W con Van Loan se estabiliza alrededor de `3.97e-7`, igual
que la discrepancia ya observada con Simpson y damping alto. El JSON marca
`van_loan_tolerance_passed=false`. La aceptación independiente se documenta
explícitamente mediante Lyapunov y diferencias sucesivas, sin bajar tolerancias.

## 5. Acciones exponenciales, costo y smoke test

A `n=32`, banda `pi/64` y la misma matriz densa de 200 estados, el tiempo
medido de W fue `0.0673 s` con `expm` y `5.0441 s` con `expm_multiply`.
Las acciones dan resultados equivalentes en los tests; se eligió `expm`
por esta medición local. No se generaliza a sistemas grandes o dispersos.
Las mediciones incluyen instrumentación; no son un benchmark de hardware.

Con n=2048 y banda pi/64:

| mu | Error relativo W, Lyapunov | Error relativo P, Lyapunov | Tiempo solve (s) | Estado |
|---:|---:|---:|---:|---|
| 0.0 | `4.835e-10` | `9.800e-11` | 3.3466 | PASS |
| 0.1 | `4.135e-10` | `8.201e-11` | 3.3240 | WARNING |
| 0.2 | `3.411e-10` | `6.356e-11` | 3.3978 | WARNING |
| 0.3 | `2.730e-10` | `4.654e-11` | 3.3869 | WARNING |

Los cuatro también coinciden con n=4096 bajo `1e-8`. El criterio operativo
de costo usa el umbral configurado de 10 s por solve de la malla base: todos
quedaron por debajo. Esto permitió iniciar las dos campañas de 100 parámetros.

Las campañas nuevas se mantienen a **N=100 fijo**, con
`mesh_refinement.enabled=false` en los dos YAML. La calificación es de
cuadratura para esa malla. Los estudios espaciales anteriores se conservan;
esta ejecución no demuestra convergencia espacial de Sinc ni permite usar
n=2048 universalmente en otras mallas. Los archivos base mantienen la misma
física y RHS; la opción desactivada corresponde a diagnósticos adicionales.

## 6. Pruebas y compatibilidad

Baseline antes de editar: **118 tests**, Ruff limpio. Tras implementar:
**161 tests**, Ruff limpio. Los 43 tests nuevos cubren función constante y
A=0 con convergencia no exacta, caso escalar analítico, B=0, métricas SPD,
positividad/simetría, dos acciones exponenciales, nodos/pesos y límites,
YAML, flujo afín d=10, chequeos W/P con n fijo, agotamiento, persistencia,
comparación de campañas y protección contra sobrescritura.

El modelo sigue usando solves, adjuntos con Q/R y diferencias finitas
conservativas. Los YAML antiguos conservan Van Loan; Simpson sigue disponible.
Los campos nuevos de metadata no son obligatorios al leer archivos anteriores.

## 7. Comandos y rutas

```bash
# Estudio de n y cuatro parámetros, sin iniciar 100 casos por defecto
MPLBACKEND=Agg MPLCONFIGDIR=/tmp/wave_pdocp_mpl .venv/bin/python scripts/benchmark_gramian_sinc.py

# Estudio y campañas solo si pasan los chequeos explícitos
MPLBACKEND=Agg MPLCONFIGDIR=/tmp/wave_pdocp_mpl .venv/bin/python scripts/benchmark_gramian_sinc.py --run-campaign

# Casos individuales de la misma física y distintos métodos
MPLBACKEND=Agg .venv/bin/python scripts/run_local_control_linear_target.py --config configs/local_control_linear_target_damping10_sinc.yaml --mu 0.2
MPLBACKEND=Agg .venv/bin/python scripts/run_local_control_linear_target.py --config configs/local_control_linear_target_damping10_van_loan.yaml --mu 0.2

# Campañas explícitas después de la calificación
MPLBACKEND=Agg .venv/bin/python scripts/run_parameter_sweep.py --config configs/local_control_linear_target_damping10_van_loan.yaml
MPLBACKEND=Agg .venv/bin/python scripts/run_parameter_sweep.py --config configs/local_control_linear_target_damping10_sinc.yaml

# Comparación de los archivos guardados
.venv/bin/python scripts/compare_sinc_campaigns.py

# Validación del dataset filtrado
.venv/bin/python scripts/validate_parameter_sweep.py --dataset data/datasets/wave_pdocp_fom_local_control_linear_target_damping10_sinc.h5 --metrics outputs/metrics/fom_local_control_linear_target_damping10_sinc.csv

.venv/bin/python -m pytest
.venv/bin/python -m ruff check src scripts tests
```

Las rutas existentes requieren `--overwrite` explícito para reemplazarlas.
La referencia Van Loan individual ya está guardada como `metrics.json`; el
script individual requiere ese flag al volver a resolverla y generar figuras.

Los resultados nuevos usan
`outputs/local_control_linear_target_damping10_{sinc,van_loan}/`, CSV y HDF5
con esos identificadores. Bajo Sinc, `quadrature_benchmark/` contiene
convergencia, smoke test, comparación de acciones, referencia, chequeo Lyapunov,
NPZ de matrices/adjuntos, resumen y figuras. El runtime y la memoria trazada se
guardan; `tracemalloc` no representa el RSS total ni todos los espacios nativos.

## 8. Inventario de implementación

Nuevos: `operators/gramian_sinc.py`, `operators/gramian_utils.py`,
`diagnostics/sinc.py`, `orchestration/sinc_benchmark.py`,
`visualization/sinc_plots.py`, los dos YAML hermanos,
`scripts/benchmark_gramian_sinc.py`, `scripts/compare_sinc_campaigns.py`,
`tests/unit/test_gramian_sinc.py` y `tests/integration/test_sinc_pipeline.py`.

Extendidos: `domain/gramian.py`, el despacho y ensamblaje de Gramiano,
el uso de utilidades compartidas de Simpson, `FOMSolver`,
`diagnostics/gramian.py`, metadata y resumen de barridos. Se reusaron las
estructuras de solución, dataset y validación. El solver solo pasa el RHS
ya calculado al ensamblador para los checks opcionales.

## 9. Campañas completas, datos y auditoría

Las fases de calificación independiente y costo pasaron antes de ejecutar los
100 parámetros uniformes de cada método. El criterio de costo quedó explícito
en el JSON: máximo 10 s por solve de N=100, de acuerdo con el umbral configurado.
La limitación de Van Loan permaneció marcada y no se modificaron los umbrales
de clasificación para aumentar los PASS.

| Indicador | Van Loan d=10 | Sinc d=10 |
|---|---:|---:|
| PASS / WARNING / FAIL | 2 / 98 / 0 | **2 / 98 / 0** |
| Malla | N=100 fijo | N=100 fijo |
| n / nodos Sinc | No aplica | 2048 / 4098 |
| Residual algebraico relativo máximo | `7.93e-13` | `6.82e-13` |
| Optimalidad relativa máxima | `2.38e-12` | `2.03e-12` |
| Error terminal absoluto máximo H_h | `0.1920191281` | `0.1920191252` |
| Máximo cond(W) | `5.86e16` | `5.24e18` |
| Máximo cond(I+beta W) | `9.85709` | `9.85709` |
| Reducción mínima del costo | `70.7366 %` | `70.7366 %` |
| Tiempo medio por caso, con diagnósticos | `0.0220 s` | `3.2505 s` |
| Tiempo total, incluidas figuras | `3.51 s` | `326.54 s` |
| campaign_validated | false | false |

La diferencia relativa máxima entre adjuntos Sinc y Van Loan fue `2.12e-6`;
el cambio absoluto máximo del costo fue `8.20e-7`. La limitación numérica de
Van Loan explica por qué ese acuerdo no debe tratarse como el error verdadero
de Sinc. El condicionamiento de W es extremadamente sensible a redondeo y no
se interpreta como una mejora o deterioro de controlabilidad por sí solo.

Se auditó además cada adjunto almacenado contra el chequeo de Lyapunov de su
mismo problema físico, sin recalcular la cuadratura Sinc:

- Error relativo máximo del adjunto: **`9.80e-11`**.
- Error absoluto máximo H_h: `1.18e-9`.
- Residual relativo máximo usando el Gramiano independiente: `7.82e-11`.
- Residual máximo de la ecuación de Lyapunov: `1.20e-13`.
- Los 100 casos cumplieron los criterios independientes `1e-8`.

Esta auditoría verifica P y el residual independiente. No calcula una cota de
error de toda la matriz W para los 100 casos. El estudio de matrices completo
corresponde al caso individual y al smoke test. En el CSV de campaña,
`gramian_convergence_status=not_checked` refleja honestamente que no se activó
el chequeo interno por muestra; la calificación y auditoría externas quedan
guardadas aparte.

El archivo completo Sinc contiene **100 snapshots** de forma `(100,200)` para
P y estado final, con los campos físicos y d=10. El filtrado contiene **dos
muestras PASS**, `mu=0` y `mu=0.0030303`, y **no tiene splits** porque se
requieren al menos tres muestras. Es un subconjunto de auditoría, insuficiente
para el entrenamiento previsto. Los 98 WARNING se conservan en el archivo
completo. Los dos PASS frente a los cero del estudio Simpson con refinamiento
espacial no constituyen una mejora: son protocolos diagnósticos distintos.

Resultados principales:

- [Resumen Sinc](../outputs/local_control_linear_target_damping10_sinc/summary.json).
- [Resumen Van Loan](../outputs/local_control_linear_target_damping10_van_loan/summary.json).
- [Comparación de campañas](../outputs/local_control_linear_target_damping10_sinc/quadrature_benchmark/campaign_comparison.json).
- [Auditoría independiente de los 100 adjuntos](../outputs/local_control_linear_target_damping10_sinc/quadrature_benchmark/independent_campaign_adjoint_check.json).
- [Archivo completo Sinc](../outputs/local_control_linear_target_damping10_sinc/validated_snapshots.h5).
- [Filtrado PASS Sinc](../data/datasets/wave_pdocp_fom_local_control_linear_target_damping10_sinc.h5).

La auditoría se puede repetir con:

```bash
.venv/bin/python outputs/local_control_linear_target_damping10_sinc/quadrature_benchmark/independent_campaign_check.py
```

Repetirla requiere `--overwrite` si sus CSV/JSON ya existen. La persistencia
del filtrado y su correspondencia con CSV se verificaron. Los logs, figuras,
configuraciones, hashes y metadata permanecen en los namespaces nuevos.

Los **116 artefactos/configuraciones que existían antes de implementar Sinc**
conservan su SHA-256. El manifiesto es
`outputs/local_control_linear_target_damping10_sinc/historical_artifact_verification.json`.
El estado exacto del código/configuraciones al generar las campañas está en
`source_at_campaign_generation.zip`, con su manifiesto JSON y el hash de
fuente que figura en los HDF5. Después se consolidaron columnas de la tabla de
comparación para evitar un aviso de rendimiento de pandas y se limitó la guía
visual raíz-exponencial al régimen fino observado; los operadores y datos de
las campañas se conservaron.

## 10. Límites y seguimiento

La implementación y los estudios están completos para el alcance fijo N=100.
Sinc mostró convergencia al refinar n con la banda ajustada, pero fue más
costoso que Van Loan a esta precisión. La referencia Van Loan continúa con
su limitación de redondeo bajo damping 10; no se afirma que cumpla el objetivo
1e-8 frente a Sinc. El criterio independiente es explícito y no equivale a una
certificación con constantes calculadas.

Queda por estudiar una selección de banda/n apropiada para otras mallas y,
si se busca escalar, otras acciones exponenciales o representaciones del
operador. No se extrapola la elección n=2048 a N=200. La normalización relativa
del target lineal, los modos poco controlables, la revisión de WARNING y los
splits para un dataset de entrenamiento siguen como pendientes separados.
No se añadieron redes, reducción o certificación del surrogate.
