# Simplificar Wave PDOCP conservando sus resultados

## Encargo

Reorganiza y limpia el repositorio Wave-PDOCP en la rama de refactorización que preparará el usuario. El objetivo principal es que Sergio pueda leer el código, reconocer las fórmulas de su tesis y entender cómo se ejecuta el caso actual. Reduce la fragmentación y las capas que obligan a recorrer muchos archivos para seguir una operación sencilla.

Ejecuta la reorganización, comprueba su equivalencia numérica y actualiza la documentación. Este encargo corresponde a una refactorización y limpieza. El entrenamiento de redes y la incorporación de POD quedan para el siguiente trabajo.

Trabaja sobre el repositorio y la rama reales. La auditoría previa se hizo sobre una copia de un ZIP: comprueba primero si existen cambios posteriores. Conserva cualquier modificación del usuario y evita cambiar de rama, resetear o sobrescribir trabajo ajeno. Si la rama preparada aún no está disponible, puedes inspeccionar y preparar el plan, pero espera para modificar el repositorio principal.

## Referencia de organización

Revisa [HenKlei/PDOCP](https://github.com/HenKlei/PDOCP). La versión examinada como referencia corresponde al commit `1f0aa8a3a91f148113713ff265067abae1c0a5af`.

Su paquete `pdocp/` reúne responsabilidades reconocibles en módulos como `pde.py`, `problems.py`, `control.py`, `datasets.py`, `training.py` y `eval.py`. Interesan sus nombres directos, la poca profundidad del árbol y el recorrido visible desde el problema hasta el resultado. En la copia auditada, Wave-PDOCP tiene 14 subcarpetas dentro del paquete, varias de ellas vacías, y unas 60 unidades Python: revisa qué separaciones ayudan realmente a comprender el programa.

Adopta esa claridad como criterio. Conserva nuestra formulación: el repositorio de referencia contiene ejemplos de difusión 2D y utiliza discretización temporal. Wave-PDOCP resuelve ondas 1D semidiscretas en espacio y continuas en tiempo. Tampoco reproduzcas su concentración de responsabilidades en `pdocp/experiments.py`, que en la versión examinada supera las mil líneas.

## Caso principal que debe seguir funcionando

La referencia operativa de este trabajo es la última campaña completa con **control móvil suave y cuadratura Sinc**:

| Dato | Valor |
|---|---|
| Configuración | `configs/local_control_linear_target_damping10_moving_smooth_sinc.yaml` |
| Malla y dominio | `N=100`, `L=1` |
| Horizonte y penalización | `T=2`, `beta=100` |
| Parámetros | 100 valores uniformes de `mu` en `[0, 0.3]` |
| Velocidad | `c_mu(x)=1+mu*sin(2*pi*x/L)` |
| Amortiguamiento físico | `d_mu=10` |
| Estado inicial | `(sin(pi*x), 0)` |
| Target físico | `(x, 0)` |
| Frontera derecha | `g(t)=3*(t/T)^2-2*(t/T)^3` |
| Actuador | `a(mu)=0.3+0.25*(mu-0.2)`, `b(mu)=0.7+0.25*(mu-0.2)` |
| Suavización | Transición quíntica C2, `eps=0.05` |
| Cuadratura | Sinc, `n=2048`, banda `pi/64`, 4098 nodos |
| Comprobación interna de refinamiento | `convergence_check=false`; existen estudios externos |

Los archivos vigentes de esta campaña son:

- `outputs/local_control_linear_target_damping10_moving_smooth_sinc/validated_snapshots.h5`.
- `outputs/metrics/fom_local_control_linear_target_damping10_moving_smooth_sinc.csv`.
- `outputs/local_control_linear_target_damping10_moving_smooth_sinc/summary.json`.
- Los estudios de cuadratura, sensibilidad y malla dentro de esa carpeta.

La auditoría de estos 100 adjuntos encontró error relativo máximo cercano a `4.1e-11` frente a Lyapunov y condición máxima del sistema terminal cercana a `9.70`. Todos conservan estado WARNING por casi singularidad y condición del Gramiano. No hay splits ni HDF5 de entrenamiento de esta familia y `campaign_validated=false`. El ensayo `eps=0.025` es un estudio complementario; no debe confundirse con otra campaña completa de 100 muestras.

**Estos son los datos que se utilizarán en la siguiente etapa.** No generar entrenamiento con datos Van Loan ni incluir su recálculo como tarea de esta limpieza. La ausencia de uso para entrenamiento tampoco demuestra que su implementación, utilizada por pruebas o estudios históricos, sea código muerto.

## Invariantes matemáticos y numéricos

La nueva estructura debe permitir localizar estas operaciones con facilidad y conservarlas:

1. Tiempo continuo. Mantener exponenciales matriciales y cuadratura de integrales; no introducir pasos de tiempo ni copiar los esquemas temporales del repositorio de referencia.
2. Diferencias finitas conservativas de `d/dx(c_mu^2 dy/dx)`, con coeficientes evaluados en los semipuntos.
3. Métricas `Q_h=diag(K_h,hI)` y `R_h=hI`. Conservar `A_dagger=solve(Q_h,A.T@Q_h)` y `B_dagger=solve(R_h,B.T@Q_h)`. Evitar inversas explícitas.
4. Para la máscara suave, `B=[0;C_mu]`, `B_dagger=[0,C_mu]` y `B B_dagger=diag(0,C_mu^2)`. Mantener el cuadrado de la máscara.
5. Posición del actuador fija durante cada solve, con variación entre parámetros. Mantener `eps` como ancho físico independiente de la malla.
6. Respuesta afín de frontera `q(T)` y elevación `ell(T)`. La ecuación terminal es `(I+beta*W) P_T = beta*(S(T)Y0+q(T)+ell(T)-YT)`.
7. Reconstrucción del control `u(t)=-B_dagger*exp((T-t)A_dagger)*P_T` y del estado físico, incluyendo la frontera.
8. Simetría y positividad en la métrica correcta. Usar coordenadas `C W C^{-1}`, con `Q=C.T C`; no simetrizar W en coordenadas originales para ocultar defectos.
9. Precisión float64, pesos y nodos Sinc, convenciones de orden de componentes y formas de los arrays. Separar amortiguamiento físico, banda Sinc, ancho de transición y tamaño de malla.
10. Distinción entre residuo interno, discrepancia con referencia independiente, seguimiento del target y cambio de malla. Mantener la posibilidad de comprobar con Lyapunov, cuando A es estable.

## Estructura que queremos conseguir

El lector debería poder seguir este recorrido:

```text
parámetros y máscara
        ↓
operadores y métricas
        ↓
Gramiano Sinc
        ↓
adjunto terminal
        ↓
control y estado
        ↓
diagnósticos y archivos de resultados
```

Propón y aplica una estructura pequeña, mayormente plana, dentro de `src/wave_pdocp/`. Este árbol sirve como punto de partida:

```text
src/wave_pdocp/
    __init__.py
    problem.py       # Malla, parámetros, perfiles y actuador móvil
    operators.py     # Ensamblaje, Q/R, adjuntos y respuesta de frontera
    gramian.py       # Cuadraturas y datos de su evaluación
    fom.py           # Solución terminal y reconstrucción
    diagnostics.py   # Métricas y criterios de validación
    dataset.py       # Lectura/escritura HDF5 y particiones existentes
    config.py        # Lectura y validación de configuración
    experiments.py   # Ejecución de casos y campañas
    benchmarks.py    # Estudios de cuadratura, malla y sensibilidad
    plots.py         # Figuras
configs/
scripts/
tests/
docs/
data/
outputs/
```

Adapta los nombres y separa algún módulo cuando eso facilite su lectura. Evita convertir el árbol en una cuota rígida o crear archivos enormes por aplanarlo mecánicamente. Si cuadraturas o estudios necesitan dos o tres módulos con nombres específicos, es preferible a un archivo difícil de recorrer.

Usa funciones para las operaciones matemáticas y dataclasses o clases sencillas donde mantengan juntos datos relacionados. Conserva clases útiles como una solución FOM o una configuración si reducen el esfuerzo de lectura. Retira envoltorios que únicamente reenvían llamadas, jerarquías sin necesidad actual y paquetes vacíos para posibles funcionalidades futuras.

El solver debe mostrar el procedimiento matemático con claridad. El ejecutor de experimentos debe coordinarlo sin duplicar sus fórmulas. Evita registros de plugins, contenedores de dependencias, fábricas genéricas y nuevos frameworks. No añadas capas para anticipar futuras redes o métodos de reducción.

Los nombres de archivo, clases y funciones pueden mantenerse en inglés para conservar consistencia. Las explicaciones del flujo y de las decisiones deben ser claras para Sergio; documenta en español el recorrido principal y explica las dimensiones y convenciones junto a las fórmulas.

## Limpieza de archivos y dependencias

Antes de borrar, identifica referencias desde imports, scripts, pruebas, configuraciones y documentación. Registra brevemente qué se elimina y por qué. Ejecuta las eliminaciones justificadas como parte del trabajo.

| Tipo de archivo | Tratamiento |
|---|---|
| `.DS_Store`, `__pycache__`, `.pyc` y cachés de herramientas versionadas | Retirar del seguimiento y corregir `.gitignore` |
| Carpetas de funcionalidades futuras que solo contienen archivos vacíos | Eliminar si no tienen un uso real que conservar |
| Scripts duplicados y funciones sin llamadas o uso documentado | Consolidar o eliminar tras verificar sus referencias y cobertura |
| Copias de respaldo y archivos temporales | Eliminar cuando sean redundantes y no contengan resultados únicos |
| Código matemático, configuraciones o pruebas de casos históricos | Conservar si siguen verificando una capacidad real; agrupar y documentar como secundarios |
| HDF5, CSV, informes y evidencia científica | Preservar; antigüedad y WARNING no los convierten en basura |

No elimines `.git`, el entorno de trabajo ni resultados únicos. Respeta los archivos sincronizados de solo lectura, especialmente `sources/` si existe. Los datos y resultados vigentes deben permanecer byte a byte iguales. Mantén sus rutas durante esta refactorización para evitar romper metadatos y referencias históricas.

No crees una segunda copia del proyecto dentro de `legacy/`, `backup/` o carpetas equivalentes. Git ya permite recuperar versiones anteriores. Ante un archivo de función incierta, consérvalo y explica la duda en la entrega; continúa con la limpieza que sí está justificada.

Revisa `pyproject.toml`: conserva las dependencias de ejecución necesarias y separa las herramientas de desarrollo cuando corresponda. Retira dependencias sin uso comprobado. La referencia tiene cuatro dependencias principales, pero nuestro uso de YAML y HDF5 puede justificar otras; no impongas el mismo número. Conserva validaciones de entrada útiles aunque simplifiques cómo se organizan.

## Compatibilidad y alcance de los cambios

- Los YAML vigentes deben seguir cargando con el mismo significado. No cambiar silenciosamente valores por defecto, tolerancias, selección de backend, rutas o política de admisión.
- Los HDF5 existentes deben seguir leyéndose: conservar metadatos, arrays, `sample_id`, estados y splits guardados. No reescribir archivos para adaptarlos a la nueva organización.
- Los comandos actuales del caso Sinc y las capacidades ya probadas deben seguir funcionando. Puedes consolidar ejecutores y actualizar los ejemplos. Usa alias breves para comandos vigentes cuando sea necesario; evita conservar todo el árbol antiguo como una segunda implementación.
- Los imports internos pueden cambiar. Actualiza sus consumidores y las pruebas, sin mantener capas antiguas únicamente para aparentar compatibilidad interna.
- Conserva las capacidades comprobadas de Sinc, Simpson y Van Loan que continúen en uso por pruebas o estudios. Presenta Sinc móvil como el recorrido principal en el README y deja los otros casos en una sección secundaria.
- No relajes, elimines ni sustituyas pruebas matemáticas para conseguir que la reorganización pase.

La corrección de la normalización del error terminal y la nueva política de admisión de WARNING son trabajos numéricos posteriores. Regístralos como pendientes y conserva el comportamiento actual durante esta refactorización para que la comparación antes/después sea interpretable. Tampoco conviertas `campaign_validated` a true ni aceptes automáticamente todos los WARNING.

## Orden de ejecución y verificación

### 1. Establecer la referencia anterior al cambio

Lee `AGENTS.md`, el contexto matemático y el informe del control móvil. Comprueba el estado real de la rama. Ejecuta la suite y las comprobaciones de calidad existentes; en la copia auditada pasaban 185 tests, pero registra el resultado real de esta rama.

Obtén un inventario de módulos y comandos, sus dependencias y los archivos candidatos a limpieza. Guarda hashes de los datos y resultados protegidos. Identifica qué ruta de código resuelve el Sinc móvil actual.

En un directorio temporal separado, calcula antes del cambio los casos Sinc `mu=0,0.2,0.3`, con el YAML vigente. Guarda P, W, estado final, control muestreado y diagnósticos suficientes para comparar. Conserva los datos de entrada y opciones efectivos. Usa el mismo entorno para las comparaciones.

### 2. Reorganizar por bloques comprensibles

Presenta brevemente la estructura elegida y ejecuta la refactorización. Consolida primero responsabilidades, actualiza imports y ejecutores, y retira después lo que quedó redundante. Verifica cada bloque sin mantener dos versiones completas del núcleo.

Actualiza `AGENTS.md` y la documentación del estado actual para que describan la organización final. Conserva las restricciones matemáticas y elimina instrucciones de arquitectura que obliguen a reconstruir las capas retiradas. Mantén los informes históricos identificados como tales; no alteres sus resultados para hacerlos coincidir con la nueva estructura.

### 3. Comprobar el funcionamiento después del cambio

1. Ejecuta la suite completa y Ruff. Corrige las regresiones de la reorganización. Añade solo las pruebas necesarias para los contratos que hayan cambiado, como lectura de archivos o comandos consolidados.
2. Repite los tres casos Sinc con las mismas entradas. Como criterio orientativo, exige diferencias relativas en Q de P y del estado inferiores a `1e-10`, con una tolerancia absoluta declarada para referencias próximas a cero. Para W usa norma operatorial ponderada. Compara también el control en R. Ante una discrepancia, investiga su causa y no aumentes tolerancias para ocultarla.
3. Comprueba la lectura de los 100 snapshots actuales y su correspondencia con el CSV. Revalida los 100 adjuntos frente a Lyapunov, con umbral relativo `1e-8`, verificando también el residuo independiente y la calidad de la referencia.
4. Ejecuta una campaña Sinc de los 100 parámetros con el código reorganizado en una carpeta temporal diferente. Compárala por `sample_id` con la campaña vigente. No sobrescribas los resultados originales. Si existe un impedimento real para terminarla, informa qué falta verificar y evita declarar equivalencia completa.
5. Comprueba la compatibilidad de todos los HDF5 y YAML conservados. Las pruebas de otros backends siguen siendo pruebas de regresión; sus datos no entran al entrenamiento siguiente.
6. Confirma que los hashes de los archivos protegidos no cambiaron. Los tiempos, hashes del código nuevo y metadatos de una ejecución nueva pueden variar; no exijas igualdad de archivos regenerados ni del número de condición de W cuando sus autovalores mínimos están al nivel de redondeo.

No es necesario repetir todos los estudios históricos extensos. Completa los controles anteriores y los que una modificación concreta justifique.

### 4. Dejar una guía que Sergio pueda seguir

El README debe abrir con el caso Sinc móvil vigente y mostrar:

- Cómo instalar el proyecto y ejecutar un caso, validar los datos y generar las figuras.
- Qué archivo abrir para cambiar mu, damping, máscara, cuadratura o tamaño de malla.
- Qué función construye A/B, cuál calcula W y cuál resuelve P.
- Cómo se obtiene el control y el estado desde el adjunto.
- Dónde se guardan las entradas y resultados, y cómo evitar sobrescribirlos.

Incluye un ejemplo corto y ejecutable de ese recorrido. Separa claramente los comandos que solo leen datos de los que ejecutan solves o escriben resultados. Mantén las capacidades secundarias en una sección breve con enlaces; evita abrir el README con una cronología de todas las campañas.

## Entrega y criterios de finalización

Entrega la reorganización terminada en la rama, junto con un resumen breve que incluya:

1. Árbol final y recorrido de lectura recomendado de pocos archivos.
2. Tabla de correspondencias entre módulos antiguos y nuevos.
3. Archivos eliminados y justificación; archivos inciertos conservados.
4. Resultado de pruebas y comparación numérica del caso Sinc, incluyendo los 100 parámetros.
5. Comandos finales verificados y confirmación de conservación de datos.
6. Limitaciones o comprobaciones pendientes, si existen.

El éxito se evalúa por la facilidad de seguir el procedimiento, la reducción real de capas y duplicación, y la conservación demostrada del comportamiento. El usuario debe poder explicar el recorrido principal después de leer el README y unos pocos módulos.

No entrenes modelos, regeneres splits, publiques cambios, hagas push ni fusiones la rama como parte de este encargo. Deja el trabajo listo para revisión local.
