# Simplificación de Wave-PDOCP

Fecha: **4 de diciembre de 2026**. Rama de trabajo:
`refactor/simplify-wave-pdocp`.
Encargo: [SIMPLIFICAR_WAVE_PDOCP.md](SIMPLIFICAR_WAVE_PDOCP.md).

Se reorganizó el código para seguir el caso **Sinc móvil suave** desde sus
parámetros hasta sus resultados. Se conservaron las fórmulas, los YAML, los
backends y la política de validación. El [README](../README.md) abre ahora con
ese caso y distingue lectura de datos, solves y escritura de archivos.

La evidencia de esta intervención está en
[`outputs/refactor_simplification_20261204/`](../outputs/refactor_simplification_20261204/).
Los resultados científicos anteriores permanecen en sus rutas originales.

## Estructura y recorrido

El paquete pasó de **61 archivos Python y 14 subpaquetes** a **21 archivos
Python, incluido `__init__.py`, y cero subpaquetes**. Los 46 módulos anteriores
con contenido se agruparon en 20 módulos. El mayor tiene 410 líneas; no se
concentró todo en un único solver o ejecutor. Esta reducción mide fragmentación,
no una promesa de reducir en igual proporción las líneas de código.

```text
src/wave_pdocp/
    __init__.py
    problem.py              # Malla, parámetros, campos y actuador
    operators.py            # A/B, Q/R, adjuntos, coordenadas ponderadas
    boundary.py             # Respuesta afín y elevación de frontera
    gramian.py              # Configuración, selección y evaluación de W
    gramian_sinc.py
    gramian_simpson.py
    fom.py                  # Sistema, solución, control y estado
    diagnostics.py          # Métricas y clasificación
    quadrature_checks.py    # Lyapunov y comparaciones de cuadratura
    sensitivity.py          # Malla, sensibilidad y cotas Lipschitz
    dataset.py              # Snapshots, HDF5, admisión y splits
    config.py               # Esquema YAML
    results.py              # CSV/JSON e informes
    experiments.py          # Coordinación de casos/campañas
    benchmark_sinc.py
    benchmark_simpson.py
    benchmark_moving.py
    plots.py
    plots_quadrature.py
    plots_moving.py
```

Lectura recomendada: **`problem → operators → gramian_sinc → fom → experiments`**.
`boundary.py` explica el término afín cuando se sigue la frontera no homogénea.
Los estudios y figuras quedan fuera del solver.

`FOMSolver.assemble` construye un `FOMSystem` sin Gramiano. `solve` añade W y
resuelve el adjunto terminal para devolver `FOMSolution`. Esta separación permite
auditar mediante Lyapunov sin calcular antes un Gramiano Van Loan o Sinc que no
se utilizaría. Las funciones de reconstrucción permanecen independientes.

Se revisó la organización de
[HenKlei/PDOCP, commit 1f0aa8a3a91f148113713ff265067abae1c0a5af](https://github.com/HenKlei/PDOCP/tree/1f0aa8a3a91f148113713ff265067abae1c0a5af).
Se adoptó la claridad de nombres y poca profundidad de su árbol. No se copió su
código ni se incorporó su discretización temporal o sus ejemplos de difusión.

## Correspondencia de módulos

En esta tabla las rutas son relativas a `src/wave_pdocp/`; `.py` se omite en las
columnas agrupadas. El [mapa completo de imports](../outputs/refactor_simplification_20261204/module_mapping.json)
permite buscar un módulo anterior por su nombre exacto.

| Módulos anteriores | Destino actual |
|---|---|
| `domain/grid`, `parameters`, `parameter_space`, `control`, `parameterization`, `profiles`, `examples` | `problem.py` |
| `discretization/inner_products`, `finite_differences`; `operators/assembly`, `adjoints`, `gramian_utils` | `operators.py` |
| `operators/semigroup` | Llamada directa a `scipy.linalg.expm` en `fom.py`; wrapper retirado |
| `operators/boundary_forcing` | `boundary.py` |
| `domain/gramian`; `operators/gramian`, `gramian_assembly` | `gramian.py` |
| `operators/gramian_sinc` | `gramian_sinc.py` |
| `operators/gramian_simpson` | `gramian_simpson.py` |
| `fom/solution`, `solver`, `reconstruction` | `fom.py` |
| `diagnostics/fom`, `fom_validation` | `diagnostics.py` |
| `diagnostics/gramian`, `sinc` | `quadrature_checks.py` |
| `diagnostics/refinement`, `parametric`, `control_lipschitz` | `sensitivity.py` |
| `data/schema`, `splitting`, `generator`; `io/dataset_io` | `dataset.py` |
| `io/config` | `config.py` |
| `io/metrics_io`, `reports` | `results.py` |
| `orchestration/parameter_sweep` | `experiments.py` |
| `orchestration/experiment` | Ejemplo en `problem.py`; coordinación común en `scripts/run_case.py`; `SingleMuExperiment` retirado |
| `orchestration/gramian_benchmark` | `benchmark_simpson.py` |
| `orchestration/sinc_benchmark` | `benchmark_sinc.py` |
| `orchestration/moving_control_benchmark` | `benchmark_moving.py` |
| `visualization/parametric_plots`, `local_case_plots` | `plots.py` |
| `visualization/gramian_plots`, `sinc_plots` | `plots_quadrature.py` |
| `visualization/moving_control_plots` | `plots_moving.py` |

Los imports del código activo, scripts y pruebas usan estos destinos. Los
scripts archivados dentro de los resultados científicos conservan sus imports
originales: documentan el código que produjo esos resultados. Para reejecutar
esa versión se utiliza su archivo de código; para el código actual se consulta
esta tabla. No hay una segunda implementación bajo `legacy/` o `backup/`.

## Limpieza y contratos de comandos

Se verificaron referencias en imports, scripts, pruebas, configuraciones y
README antes de retirar envoltorios. Las eliminaciones justificadas fueron:

| Elemento | Motivo y conservación de capacidad |
|---|---|
| Los 14 directorios de paquetes anteriores y sus `__init__.py` vacíos | Consolidación en el árbol plano; los módulos con contenido se trasladaron |
| `certification/`, `reduction/`, `surrogates/`, `metrics/`, `utils/` | Solo eran marcadores vacíos, sin funcionalidad activa |
| `SingleMuExperiment` | Repetía coordinación y presentación; `run_case.py` reúne el caso YAML y el ejemplo anterior |
| `compute_semigroup` | Wrapper de una llamada a `expm`; se conserva el cálculo y la validación positiva de T del solver |
| Funciones repetidas en `plot_control_reconstruction.py` | Se usa la visualización común; se conserva el ejemplo y sus figuras, incluido `p_t.png` |
| Implementaciones repetidas de comparadores y validadores CLI | Comandos comunes con alias breves y valores históricos por defecto |
| `.DS_Store`, `outputs/.DS_Store`, `outputs/single_mu_variable/.DS_Store` | Archivos de Finder sin contenido científico |
| Cachés Python/de herramientas | Se retiraron cachés generadas y se amplió `.gitignore` |

No se encontró otra copia redundante cuya eliminación estuviera justificada.
Los archivos científicos, ZIP de código archivado, informes históricos y
capacidades matemáticas secundarias se conservaron. No se borró ningún archivo
de función incierta ni se tocó `.git`, `.venv` o una fuente sincronizada.

Los ejecutores canónicos son `run_case.py`, `run_parameter_sweep.py`,
`validate_results.py` y `compare_historical_campaigns.py`. Los alias
`run_single_mu.py`, `plot_control_reconstruction.py`,
`run_local_control_linear_target.py`, `validate_parameter_sweep.py`,
`compare_sinc_campaigns.py` y `compare_gramian_campaigns.py` conservan los casos
históricos por defecto. Se mantienen los tres backends y los estudios extensos.

`--output-dir` permite ensayos separados del archivo científico.
`--no-training-dataset` omite la construcción del filtrado y sus splits en una
nueva ejecución; su valor por defecto conserva el comportamiento anterior.
`validate_results.py` añade una auditoría de correspondencia HDF5/CSV por
`sample_id`, mu y estado, sin escribir en los archivos leídos.

No se cambió ningún valor por defecto de YAML, tolerancia, backend de
`GramianConfig` o criterio de admisión. El nuevo comando `run_case.py` elige el
YAML móvil Sinc; los comandos históricos mantienen su selección anterior.
Las salidas y JSON auxiliares de los ejecutores consolidados pueden incorporar
proveniencia adicional. El esquema HDF5 y las rutas guardadas se conservan.

## Dependencias

Quedaron siete dependencias de ejecución: `h5py`, `matplotlib`, `numpy`,
`pandas`, `pydantic`, `pyyaml` y `scipy`. `pytest`, `ruff` y `mypy` están en el
extra `dev`. Se retiraron las declaraciones sin imports activos de `torch`,
`scikit-learn`, `tensorboard` y `tqdm`; el entrenamiento es una etapa posterior.

`uv.lock` pasó de 77 a 36 entradas de paquete/versión. Las versiones de los
paquetes que permanecen son las mismas que antes; se comprobó el lock con
`uv lock --check --offline`. No se sincronizó ni alteró el entorno de trabajo.

## Protocolo de equivalencia

Antes del cambio se registraron rama, estado Git, inventario, configuración
efectiva, suite y hashes. La suite inicial dio **185 pruebas correctas** y Ruff
correcto. Se guardaron tres casos calculados con el código anterior y el mismo
entorno Python 3.11.14: `mu=0,0.2,0.3`, con P, W, estado final, control muestreado
en 51 tiempos, campos, operadores, métricas y RHS afín.

Para la comparación se fijaron **rtol=1e-10 y atol=1e-12**. Se comprueba
`error <= atol + rtol*norma_referencia`, usando:

- P y estado final: norma `||C delta||_2`, con `Q=C.T C`.
- W: norma operatorial `||C deltaW C^{-1}||_2`, mediante solves.
- Control: máximo de la norma R en los 51 tiempos; no es un nuevo esquema temporal.
- Campos, A/B, adjuntos ponderados, Q/R, q, elevación y RHS: igualdad exacta.

Los tres casos produjeron **diferencias exactamente cero** en P, W, estado y
control; también coinciden exactamente las entradas. Los tres conservan WARNING.
La evidencia está en
[three_case_comparison.json](../outputs/refactor_simplification_20261204/three_case_comparison.json)
y los NPZ previos guardados junto a ella.

Se conservan float64, diferencias conservativas en semipuntos, Q/R fijos,
adjuntos ponderados, máscara al cuadrado en BB-dagger, respuesta afín y
elevación. No se introducen inversas explícitas, pasos de tiempo ni simetrización
de W en las coordenadas originales. Las pruebas matemáticas anteriores no se
relajaron: sus cambios son imports y formato.

## Auditoría independiente de los 100 adjuntos originales

Se leyeron los 100 snapshots y se contrastaron con el CSV, los campos y la
proveniencia del actuador. Se ensambló la física y se calculó la referencia de
horizonte finito por Lyapunov en coordenadas ponderadas, comprobando estabilidad
de A y ambos residuos de la referencia. No se repitió ninguna campaña Van Loan.

| Comprobación | Máximo |
|---|---:|
| Error relativo del adjunto en H_h | `4.12567e-11` |
| Residuo relativo usando W de referencia | `3.91386e-11` |
| Residuo relativo de Lyapunov infinito | `1.21106e-13` |
| Residuo relativo de la identidad de horizonte finito | `1.21283e-13` |
| Diferencia de estado final en H_h | `6.36568e-12` |

Los 100 pasan los umbrales `1e-8` para adjunto/residuo independiente y `1e-9`
para la calidad de la referencia. Esto no cambia los estados de validación ni
constituye una certificación rigurosa uniforme en malla. Se comprueba P en los
100 casos; no se declara una comparación de W completo en cada uno.
Datos: [auditoría JSON](../outputs/refactor_simplification_20261204/original_campaign_audit/independent_campaign_adjoint_check.json)
y [CSV](../outputs/refactor_simplification_20261204/original_campaign_audit/independent_campaign_adjoint_check.csv).

## Nueva campaña completa

Se ejecutaron de nuevo los **100 parámetros**, con el YAML móvil original,
`--no-plots` y `--no-training-dataset`, en:

```text
/var/folders/8j/c8n6f5y54498cxntgvc7fr6m0000gn/T/wave_pdocp_refactor_wdnixnhx/campaign_after/
```

La ejecución completa tardó **318.82 s**; este tiempo incluye trabajo concurrente
de comprobación y no constituye un nuevo estudio de rendimiento. La comparación
contra el HDF5 vigente se hizo por `sample_id`, sin depender del orden de filas.

| Comparación Sinc antes/después, 100 casos | Resultado máximo |
|---|---:|
| Diferencia de P en H_h, absoluta y relativa | `0` |
| Diferencia de estado final en H_h, absoluta y relativa | `0` |
| Cambios en energía de control y costo óptimo | `0` |
| Cambios en error terminal, condición del sistema y norma de P | `0` |
| Campos, mu, máscara, posición/ancho del actuador y estados | Igualdad exacta |

La nueva campaña conserva **0 PASS, 100 WARNING, 0 FAIL** y
`campaign_validated=false`. No creó filtrado ni splits. El máximo residuo
algebraico relativo es `3.75811e-13` y la condición máxima del sistema terminal,
`9.69645`. Los avisos siguen siendo `gramian_near_singular` y
`gramian_condition_number`. No se exige igualdad de los valores extremos de
W al nivel de redondeo ni de sus números de condición. El W completo se comparó
en los tres casos de referencia; el HDF5 histórico no almacena los 100 W.

La evidencia permanente conserva el
[CSV por identificador](../outputs/refactor_simplification_20261204/campaign_comparison.csv),
[resumen comparativo](../outputs/refactor_simplification_20261204/campaign_comparison.json),
[CSV de la ejecución nueva](../outputs/refactor_simplification_20261204/campaign_after_metrics.csv),
[resumen nuevo](../outputs/refactor_simplification_20261204/campaign_after_summary.json)
y log. El HDF5 recalculado permanece en la carpeta temporal, separado del original.
El manifiesto de fuentes ejecutadas se contrastó al finalizar y no cambió.

## Pruebas, comandos y conservación

La suite final pasa **189 pruebas en 4.47 s, sin warnings de pytest**, y Ruff pasa.
Se añadieron cuatro pruebas de integración para los contratos que cambiaron:
ensamblaje/auditoría sin ejecutar backend, caso/alias y protección de salidas,
barrido separado sin splits y validación de persistencia, y conservación del
ejemplo global antiguo. Los 185 tests matemáticos/de regresión anteriores siguen
presentes. Sus assertions no se debilitaron.

Se comprobaron `--help` de los 16 scripts. Además se ejecutaron:

| Comando o capacidad | Verificación |
|---|---|
| `run_case.py --mu 0.2 --output-dir ...` | Caso Sinc móvil completo y cinco figuras; estado WARNING |
| `validate_results.py` | Lectura de 100 snapshots/CSV, sin escritura ni splits |
| `audit_moving_control_campaign.py --output-dir ...` | Auditoría independiente completa de los 100 adjuntos originales |
| `run_parameter_sweep.py --config ... --output-dir ... --no-plots --no-training-dataset` | Campaña completa anterior |
| `plot_parameter_sweep.py --archive ... --output-dir ...` | Cinco figuras desde el archivo móvil, sin solves |
| `compare_sinc_campaigns.py --output-dir ...` | Comparación de los dos archivos históricos fijos con damping 10 |
| `compare_gramian_campaigns.py --output-dir ...` | Comparación histórica Simpson/Van Loan con damping variable |
| Ejemplo Python del README | Ejecutado: formas `(200,) (51,100) (200,)` |
| Alias de caso, ejemplo global y redirección/sobrescritura | Pruebas de integración y ayuda CLI |

Los comparadores históricos solo leyeron campañas existentes. Su acuerdo o
meseta de error original se conserva; no se mezclan sus muestras con la familia
móvil ni se ejecutó otra campaña Van Loan. Se inspeccionaron visualmente una
figura de estado final del caso individual y el panel de diagnósticos de campaña;
las curvas, títulos y ejes se generan correctamente.

Se verificaron **9 YAML con configuración efectiva idéntica** y **13 HDF5** con
los mismos tamaños, roles y splits almacenados. Los hashes SHA-256 de los
**282 archivos protegidos** coinciden: datos, resultados, configuraciones,
fuentes archivadas e informes científicos no editables. Solo se actualizaron
los documentos de organización/contexto previstos; el encargo original del
usuario no se modificó.

Los manifiestos anterior/posterior y el resultado están en
[preservation_check.json](../outputs/refactor_simplification_20261204/preservation_check.json),
[protected_files.json](../outputs/refactor_simplification_20261204/protected_files.json)
y los archivos `compatibility_*.json`. Los nuevos archivos de evidencia ocupan
aproximadamente 1.9 MB; no son una segunda copia del proyecto.

## Alcance y pendientes

No queda pendiente una comprobación de equivalencia requerida por este encargo.
No se repitieron los estudios históricos extensos de malla o cuadratura: se
mantienen sus pruebas y artefactos. Leer un HDF5 antiguo no significa haber
regenerado todas sus figuras o revalidado científicamente cada campaña antigua.

Continúan como trabajos posteriores la normalización del error terminal y una
política explícita de admisión de WARNING. No se modificaron para conseguir
igualdad antes/después. Las advertencias del Gramiano y las limitaciones de
referencia Van Loan a damping 10 permanecen documentadas. La precisión Sinc
calificada en N=100 no se extrapola a cualquier N o eps.

No se entrenaron modelos, no se añadió POD, no se regeneraron splits y no se
cambió de rama. El trabajo queda local, sin commit, push, publicación ni fusión.

