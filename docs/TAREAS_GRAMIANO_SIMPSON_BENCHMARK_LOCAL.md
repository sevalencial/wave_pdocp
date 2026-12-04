# Wave-PDOCP — tareas actuales: Gramiano por Simpson y benchmark localizado

**Destino recomendado:** `docs/TAREAS_GRAMIANO_SIMPSON_BENCHMARK_LOCAL.md`  
**Documento base:** `RESUMEN_ESTADO_ACTUAL.md` (revisión del 23 de octubre de 2026).  
**Alcance:** añadir un segundo método de cálculo del Gramiano, seleccionable desde YAML, y verificarlo en `local_control_linear_target`. 

**Ejecución completada — 23 de octubre de 2026:** backend, YAML, estudio de
cuadratura, smoke test, campaña de 100 parámetros y refinamiento ejecutados.
111 tests y Ruff pasan. El informe y las limitaciones están en
[RESULTADOS_GRAMIANO_SIMPSON_LOCAL.md](RESULTADOS_GRAMIANO_SIMPSON_LOCAL.md).

> **Instrucción inicial a Codex.** Leer primero `AGENTS.md`, `docs/RESUMEN_ESTADO_ACTUAL.md`, `docs/WAVE_PDOCP_CONTEXT.md` (especialmente las partes de Gramiano y frontera), el esquema de YAML/Pydantic, el módulo existente de Gramiano y el flujo del FOM. Los nombres de funciones y módulos de este documento son propuestas; respetar las interfaces reales del repositorio y evitar duplicaciones. Antes de editar, identificar exactamente dónde se construye `W`, cómo llega la configuración al `FOMSolver` y dónde se persisten los diagnósticos.

---

## 1. Estado vigente que debe preservarse

El resumen documenta que ya existen:

- FOM de ondas 1D con **diferencias finitas espaciales conservativas** y semigrupo matricial continuo en el tiempo.
- Productos internos discretos `Q_h = diag(K_h, h I)` y `R_h = h I`; adjuntos ponderados calculados mediante sistemas lineales.
- Gramiano actual mediante exponencial de bloques tipo **Van Loan**; `A` tiene dimensión `2N × 2N` y la exponencial por bloques `4N × 4N`.
- Reconstrucción del control y del estado terminal; caso con frontera derecha no homogénea resuelto mediante **levantamiento** y una forzante afín con respuesta `q(T)`.
- Barridos de 100 valores de `mu`, diagnósticos, refinamiento espacial, visualizaciones, CSV, HDF5, JSON y configuración YAML validada con Pydantic.
- **75 tests aprobados** y `ruff` sin errores en la revisión del resumen (repetirlos al implementar; no asumir que siguen pasando sin comprobarlo).

**Restricción:** la opción `simpson` sustituye **solo** la evaluación del Gramiano. **No cambia** `A_mu,h`, `B_mu,h`, los productos internos, la solución de la forzante de frontera `q(T)`, el target, el funcional, la reconstrucción del estado/control ni el tratamiento de las condiciones de contorno.

**Retrocompatibilidad obligatoria:** un YAML antiguo que no tenga sección `gramian` debe continuar usando `van_loan` y reproduciendo el comportamiento anterior.

---

## 2. Objetivo y resultados verificables

Se debe poder ejecutar el mismo FOM con cualquiera de estos backends:

```yaml
gramian:
  method: van_loan
```

```yaml
gramian:
  method: simpson
  simpson:
    n_subintervals: 320
    convergence_check: true
    convergence_rtol: 1.0e-8
    max_subintervals: 2560
```

**Esquema propuesto**, por ajustar a las convenciones reales de Pydantic. `320` es **un valor inicial de ejemplo**, no un número que garantice precisión. Codex debe documentar el esquema final con ejemplos ejecutables.

**Entregables:**

- [ ] Backend `simpson` para el Gramiano, sin eliminar Van Loan.
- [ ] Selección por YAML/Pydantic desde scripts, orquestadores y `FOMSolver`.
- [ ] Cálculo del error de cuadratura contra Van Loan y/o refinamiento `M,2M,4M`.
- [ ] Comparación de Gramianos y adjuntos terminales para el caso localizado con `mu=0.2`.
- [ ] Smoke test para varios `mu` de esa misma familia.
- [ ] Tests matemáticos, de integración, YAML, persistencia y regresión.
- [ ] Resultados, figuras y metadata en **rutas nuevas**, sin sobrescribir campañas existentes.
- [ ] Informe de resultados indicando si el método converge, con qué `M`, y si los `WARNING` del benchmark localizado persisten.

---

## 3. Formulación matemática del método nuevo

Para cada `mu` y malla espacial fija con `N` nodos interiores, la dinámica sigue siendo

\[
\dot Y_{\mu,h}(t)=A_{\mu,h}Y_{\mu,h}(t)+B_{\mu,h}u_{\mu,h}(t),
\]

con

\[
A_{\mu,h}\in\mathbb R^{2N\times 2N},\qquad
B_{\mu,h}\in\mathbb R^{2N\times N}.
\]

Este es el caso **de control distribuido interior**, tanto para soporte global como localizado. Su matriz de control no se vuelve `2N × 1` por el hecho de que el soporte sea un intervalo pequeño.

Los adjuntos son

\[
A^\dagger=Q_h^{-1}A^TQ_h,\qquad
B^\dagger=R_h^{-1}B^TQ_h,
\]

con implementación mediante `solve`, no inversas explícitas.

El Gramiano exacto **del problema semidiscreto** es

\[
\boxed{
W_{\mu,h}(T)=\int_0^T
 e^{tA_{\mu,h}}
 B_{\mu,h}B_{\mu,h}^{\dagger}
 e^{tA_{\mu,h}^{\dagger}}\,dt.}
\]

Definir

\[
F_{\mu,h}(t)=e^{tA_{\mu,h}}B_{\mu,h}B_{\mu,h}^\dagger e^{tA_{\mu,h}^\dagger}.
\]

Para `M` **par y mayor o igual a 2**, sean

\[
\Delta t_q=T/M,\qquad t_j=j\Delta t_q\quad (j=0,\dots,M).
\]

La aproximación por **Simpson compuesto** es

\[
\boxed{
W_{\mu,h}^{(M)}(T)=\frac{\Delta t_q}{3}
\left[F(0)+F(T)+4\!\!\sum_{\substack{1\le j<M\\j\text{ impar}}}F(t_j)
+2\!\!\sum_{\substack{2\le j<M\\j\text{ par}}}F(t_j)\right].
}
\]

Los pesos son positivos, por lo que en aritmética exacta

\[
W_M^\dagger=W_M,\qquad
\langle W_Mz,z\rangle_{H_h}=\sum_j\omega_j\|B^\dagger e^{t_jA^\dagger}z\|_{U_h}^2\ge0.
\]

En coordenadas, **autoadjunción ponderada** significa

\[
Q_hW_M=W_M^TQ_h,
\]

**no** necesariamente `W_M == W_M.T`.

### 3.1 Error del Gramiano y del adjunto

Para `mu` y `N` fijos, el integrando es suave y Simpson compuesto cumple

\[
\|W(T)-W_M(T)\|_{H_h\to H_h}
\le \frac{T^5}{180M^4}
\max_{0\le t\le T}\|F^{(4)}(t)\|_{H_h\to H_h}.
\]

La condición terminal del modelo con Simpson será

\[
(I+\beta W_M(T))P_{\mu,h}^{T,(M)}=b_{\mu,h}.
\]

De la positividad de `W_M` se deduce

\[
\|P_{\mu,h}^{T,(M)}-P_{\mu,h}^{T}\|_{H_h}
\le \beta\|W_M-W\|_{H_h\to H_h}\|P_{\mu,h}^T\|_{H_h}.
\]

El error de cuadratura y el del adjunto son `O(M^{-4})` **solo a `N` fijo**, en el régimen asintótico y mientras no dominen los errores de redondeo/exponenciación. La constante de error depende de `mu`, `N`, `T` y los operadores.

**No imponer un `M` universal.** Documentar la cota suficiente formal, pero elegirlo operacionalmente por estudio de convergencia y, cuando sea posible, referencia Van Loan. **Una diferencia pequeña entre dos refinamientos es un indicador, no una certificación rigurosa por sí sola.**

### 3.2 Tres errores diferentes

Documentar y reportar por separado:

1. **Error algebraico** del sistema resuelto con `W_M`: `(I + beta W_M) @ P_M - rhs`.
2. **Error de cuadratura** de `W_M` respecto a Van Loan o un refinamiento más fino.
3. **Error espacial** al cambiar `N` (ya existe validación por refinamiento de malla).

Un residual algebraico `~1e-13` **no demuestra** que Simpson aproximó bien el Gramiano.

---

## 4. Diseño del algoritmo Simpson

### 4.1 Implementación directa de referencia

Primero implementar y probar la expresión matemática

\[
W_M=\sum_{j=0}^M\omega_j e^{t_jA}BB^\dagger e^{t_jA^\dagger}.
\]

Es útil para tests pequeños y para detectar errores de índices/pesos.

### 4.2 Implementación eficiente recomendada

Como los nodos son equiespaciados, calcular **una sola vez**

\[
E_\Delta=e^{\Delta t_qA}.
\]

En lugar de calcular `expm(t_j A)` para cada nodo, evolucionar

\[
X_0=B,\qquad X_{j+1}=E_\Delta X_j,
\]

de modo que `X_j = exp(t_j A) B`. Entonces

\[
F(t_j)=X_jR_h^{-1}X_j^TQ_h,
\]

y

\[
\boxed{W_M=\sum_{j=0}^{M}\omega_j X_jR_h^{-1}X_j^TQ_h.}
\]

**Evitar inversas explícitas.** Usar `scipy.linalg.solve`, factorizaciones reutilizables o una representación euclídea ponderada con Cholesky. No almacenar todos los `X_j` si basta un acumulador. Monitorizar la acumulación de error de propagación por productos sucesivos.

Opcionalmente, si `Q_h = C^T C`, acumular el operador transformado

\[
\widetilde W_M=\sum_j\omega_j(CX_j)R_h^{-1}(CX_j)^T
\]

para preservar mejor simetría euclídea y positividad. Convertir entre representaciones mediante solves triangulares; **no simetrizar indiscriminadamente el Gramiano original con `(W + W.T)/2`**.

### 4.3 Comportamiento ante errores

- Rechazar `M` impar, cero o negativo con error claro.
- Verificar `T>0`, dimensiones de `A`, `B`, `Q_h`, `R_h` y finitud de entradas/salidas.
- No suprimir `RuntimeWarning` de overflow/invalid sin diagnosticar.
- No hacer un fallback implícito a Van Loan si se solicitó Simpson.
- Definir qué significa `convergence_check` y si calcula solo diagnósticos o permite elevar automáticamente `M`. Si hay modo adaptativo, registrar el `M` **efectivo**.

---

## 5. Integración en configuración y arquitectura existente

### Contrato YAML propuesto

**Caso A, compatibilidad:**

```yaml
# Ausencia de sección gramian en YAML antiguo
# equivale a method: van_loan
```

**Caso B, explícito Van Loan:**

```yaml
gramian:
  method: van_loan
```

**Caso C, Simpson:**

```yaml
gramian:
  method: simpson
  simpson:
    n_subintervals: 320    # entero par >= 2
    convergence_check: true
    convergence_rtol: 1.0e-8
    max_subintervals: 2560  # para refinamiento, no límite de N espacial
```

La forma definitiva debe ajustarse al esquema Pydantic real. `max_subintervals` no obliga a implementar adaptividad automática desde la primera entrega: se acepta **`M` fijo + herramienta de estudio de refinamiento**, siempre que se documente claramente y no se prometa una tolerancia sin verificarla.

### Responsabilidades (reusar módulos si ya existen)

| Capa | Cambios |
|---|---|
| `operators/` | Función Simpson y despacho `van_loan/simpson`. Mantener Van Loan intacto. |
| `io/` / Pydantic | Validación YAML, default `van_loan`, carga de parámetros de Simpson. |
| `fom/` | Recibir backend sin cambiar `rhs`, `q(T)`, solve o reconstrucción. |
| `orchestration/` | Propagar selección del YAML en caso individual y barridos; estudio `M,2M,4M`. |
| `diagnostics/` | Norma ponderada de diferencias `W`, `P_T`, residuales separados, condición/espectro. |
| `visualization/` | Gráficas de convergencia en `M` y comparación Van Loan/Simpson. |
| Persistencia `io/` / `data/` | Registrar método, `M`, tolerancias, error alcanzado, estado y hashes sin romper esquemas anteriores. |
| `tests/` | Tests analíticos, de método, de YAML, integración y regresión. |

Mantener estilo arquitectónico actual: funciones matemáticas puras, orquestador para el flujo, configuraciones y resultados en objetos existentes cuando sea posible. No construir un segundo `FOMSolver` específico para Simpson.

---

## 6. Benchmark que debe ejecutarse: `local_control_linear_target`

**Usar exactamente el experimento vigente del resumen**, no una reinterpretación. Datos:

\[
L=1,\quad T=2,\quad \beta=100,\quad N=100,\quad \mu\in[0,0.3].
\]

\[
c_\mu(x)=1+\mu\sin(2\pi x/L),\qquad
 d_\mu(x)=0.1+0.05\cos(2\pi x/L).
\]

- Control interior distribuido, localizado en `omega=(0.3,0.7)` **con extremos excluidos**.
- Estado inicial físico: `Y0 = (sin(pi*x), 0)`.
- Target físico: `YT = (x, 0)`.
- Dirichlet izquierda: `y(0,t)=0`.
- Frontera derecha **prescrita**: `y(L,t)=g(t)`, donde

\[
g(t)=3(t/T)^2-2(t/T)^3.
\]

La frontera derecha **no es el control**. La fuente interior sigue siendo `chi_omega(x) u(x,t)`.

El código usa el levantamiento `y=z+g(t)x/L` y calcula una respuesta afín `q(T)` mediante una exponencial aumentada. **No cambiar este cálculo** en el nuevo benchmark: Simpson es solo para el Gramiano.

La ecuación que debe resolverse con Simpson es

\[
\boxed{(I+\beta W_M(T))P_M^T
=\beta\big(S(T)Z^0+q(T)-Z^T\big),}
\]

donde el resumen especifica `Z0=Y0` y `ZT=YT-(x/L,0)`.

### Datos históricos Van Loan que sirven como referencia

**Campaña de 100 parámetros:** 18 `PASS`, 82 `WARNING`, 0 `FAIL`; `campaign_validated=false`, máximo `kappa(W)≈1.64e18`, máximo `kappa(I+beta W)≈114.03`. El control localizado causa Gramianos casi singulares, aun con solve terminal estable.

**Caso individual `mu=0.2`:**

| Métrica | Resultado guardado |
|---|---:|
| Residual relativo | `6.54e-14` |
| Optimalidad relativa | `4.11e-12` |
| Error terminal absoluto en `H_h` | `0.0351364` |
| Error de desplazamiento en `L2_h` | `0.0108063` |
| Energía del control | `7.38125` |
| Costo óptimo | `3.75236` |
| Costo sin control (con la misma rampa) | `240.51923` |
| `kappa(W)` | `1.35e16` |
| `kappa(I+beta W)` | `86.774` |
| Estado | `WARNING` por casi singularidad/condición del Gramiano |

**No exigir que Simpson convierta esos `WARNING` en `PASS`:** parte de esas advertencias parece inherente al soporte localizado y los modos poco controlables, no necesariamente al backend de integración.

### Advertencia sobre error relativo en el target lineal

El resumen señala que el porcentaje de error terminal calculado usando la norma de `Q_h` aplicada al target físico `(x,0)` tiene un denominador que escala como `sqrt(N)`. Es inadecuado para interpretar convergencia entre mallas en un espacio con traza homogénea. **No modificar ahora el funcional ni corregirlo silenciosamente**; para comparar métodos, priorizar error terminal **absoluto** consistente tras levantamiento, error `L2_h` del desplazamiento y diferencias ponderadas del adjunto. Dejar anotado el pendiente sobre normalización.

---

## 7. Plan de experimentos obligatorio

### Fase A — Estudio de cuadratura del caso `mu=0.2`

- [ ] Ejecutar Van Loan con exactamente la configuración física vigente (referencia, no alterar outputs guardados).
- [ ] Ejecutar Simpson para `M = 20, 40, 80, 160, 320, 640, 1280,...` (solo valores pares; continuar hasta alcanzar precisión o límite razonable).
- [ ] Para cada `M` medir tiempo de ensamblaje de `W`, tiempo total y memoria si es posible.
- [ ] Medir error de `W_M` frente a Van Loan en **norma operatorial de `H_h`** (y Frobenius ponderada como métrica secundaria si sirve).
- [ ] Medir error de `P_T,M` respecto al adjunto de Van Loan en `H_h`, absoluto y relativo.
- [ ] Verificar autoadjunción ponderada, semidefinitud y `kappa(W_M)` y `kappa(I+beta W_M)`; incluir valor mínimo espectral, sin confundir negativos de redondeo con indefinición significativa.
- [ ] Separar residual algebraico de Simpson de residual frente a referencia/independiente.
- [ ] Comparar reconstrucción de control y estado terminal **manteniendo `q(T)` y la rampa**.
- [ ] Comparar energía del control, costo, error terminal absoluto, error `L2_h` y estatus `PASS/WARNING/FAIL` con razones.
- [ ] Graficar error de Gramiano vs `M`, error de adjunto vs `M`, y perfiles de las dos componentes del adjunto para ambos métodos.
- [ ] Estimar orden experimental para refinamientos consecutivos

\[
p_M=\log_2\!\left(
\frac{\|W_M-W_{2M}\|}{\|W_{2M}-W_{4M}\|}
\right).
\]

Esperar orden cercano a 4 **en régimen asintótico**; no exigirlo para cada valor `M` o cuando domine la precisión de máquina. Guardar el primer `M` ensayado que cumple tolerancia y los errores realmente observados. No declararlo mínimo absoluto.

### Fase B — Smoke test multiparamétrico

- [ ] Probar, como mínimo, `mu ∈ {0.0, 0.1, 0.2, 0.3}`.
- [ ] Verificar que un mismo `M` aceptado para `mu=0.2` también es adecuado (o no) para el resto; ajustar si hace falta.
- [ ] Verificar que la selección de backend funciona desde **YAML real** y que los archivos resultantes registran el método usado.

### Fase C — Nueva campaña localizada completa (solo si A/B pasan)

- [ ] Ejecutar el barrido de 100 `mu` usando un **nuevo** YAML y **nuevos** nombres/rutas de resultados.
- [ ] Comparar `PASS/WARNING/FAIL`, tiempo, error terminal, costo, condición del Gramiano y del sistema con la campaña Van Loan.
- [ ] Verificar cobertura paramétrica y mantener diferencias entre HDF5 completo/auditoría y HDF5 filtrado `PASS`.
- [ ] No afirmar `campaign_validated=true` si persisten advertencias o problemas de convergencia no resueltos.

---

## 8. Métricas y diagnósticos nuevos

Si `Q_h=C^TC` (Cholesky), medir la norma inducida por `H_h` como

\[
\|E\|_{H_h\to H_h}=\|CEC^{-1}\|_2.
\]

Para Van Loan `W_VL` y Simpson `W_M`:

\[
E_W(M)=\frac{\|W_M-W_{VL}\|_{H_h\to H_h}}
{\|W_{VL}\|_{H_h\to H_h}},
\]

\[
E_P(M)=\frac{\|P_M^T-P_{VL}^T\|_{H_h}}
{\|P_{VL}^T\|_{H_h}},
\]

con política segura de denominador nulo. También registrar diferencias sucesivas `M` contra `2M` **sin** Van Loan.

**Dos residuos distintos:**

\[
r_{\rm alg}^{(M)}=(I+\beta W_M)P_M^T-b,
\]

\[
r_{\rm ref}^{(M)}=(I+\beta W_{VL})P_M^T-b
=r_{\rm alg}^{(M)}+\beta(W_{VL}-W_M)P_M^T.
\]

Si el solve de Simpson es perfecto pero la cuadratura es mala, `r_alg` puede ser diminuto mientras `r_ref` no lo es. **No usar solo `r_alg` para declarar convergencia.**

Además: guardar esquema y método, `M` solicitado/efectivo, `Delta t_q`, tolerancia, `converged` o `not_converged`, tiempo, condición del Gramiano, condición del sistema, espectro y razones de advertencia.

---

## 9. Tests que se deben incorporar

### Unitarios del backend de Simpson

- [ ] `A=0`: `W(T)=T B B^dagger` exactamente; Simpson reproduce hasta redondeo.
- [ ] Caso escalar `A=-a`, `B=1`, `Q=R=1`, `a>0`: `W(T)=(1-exp(-2aT))/(2a)`; verificar convergencia y orden ≈4 antes de llegar al régimen de redondeo.
- [ ] `B=0`: ambos backends devuelven matriz nula.
- [ ] Caso con `Q_h,R_h` simétricas definidas positivas y no triviales: comprobar adjuntos, autoadjunción ponderada y positividad del Gramiano.
- [ ] Dimensiones de `W_M`; inputs finitos y validaciones de `M` par ≥2 y `T>0`.
- [ ] Comparación directa de implementación de Simpson con sumatorio y optimización de propagación en un ejemplo pequeño.
- [ ] `method` desconocido genera error comprensible.
- [ ] No hay inversas explícitas en el método nuevo.

### Integración y regresión

- [ ] Cargar YAML anterior sin `gramian`: sigue utilizando Van Loan.
- [ ] Cargar YAML Simpson: el método llega al FOM real, no solo a una función aislada.
- [ ] Para malla pequeña, `W_M` converge a `W_VL`, `P_M` converge a `P_VL`.
- [ ] Verificar el caso localizado con rampa sin cambiar `q(T)` ni la máscara interna de control.
- [ ] Verificar registro del backend y `M` en resultados/metadata.
- [ ] Verificar que los archivos históricos no se sobrescriben.
- [ ] Ejecutar suite existente y linter; conservar las pruebas de dualidad ponderada y respuesta afín.

**No incluir ejecuciones de 100 casos ni `M` enorme en CI normal**; esas serán campañas explícitas y reproducibles.

---

## 10. Archivos y rutas sugeridos

No duplicar módulos ya existentes. Adaptar la propuesta al árbol real:

```text
src/wave_pdocp/
  operators/       # gramian_simpson y despacho junto a Van Loan existente
  fom/             # pasar la configuración sin cambiar la formulación
  io/              # YAML/Pydantic + metadata/persistencia
  diagnostics/     # errores de cuadratura, comparación y convergencia
  orchestration/   # estudio de M y campañas
  visualization/   # gráficos de M y comparación P_T

configs/
  local_control_linear_target_simpson.yaml

scripts/
  # script de convergencia para mu=0.2, o ampliar uno existente

docs/
  TAREAS_GRAMIANO_SIMPSON_BENCHMARK_LOCAL.md
  RESULTADOS_GRAMIANO_SIMPSON_LOCAL.md  # generar tras ejecutar

outputs/
  local_control_linear_target_simpson/
    convergence_mu_0.2000.csv
    summary.json
    figures/
      gramian_error_vs_M.png
      adjoint_error_vs_M.png
      adjoint_simpson_vs_van_loan.png
      terminal_state_simpson_vs_van_loan.png

data/datasets/
  wave_pdocp_fom_local_control_linear_target_simpson.h5  # solo si hay campaña completa
```

Si se generan CSV globales, darles también nombres específicos de Simpson. **No sobrescribir**:

- `configs/local_control_linear_target.yaml`;
- `outputs/local_control_linear_target/`;
- `data/datasets/wave_pdocp_fom_local_control_linear_target.h5`;
- tablas históricas de `outputs/metrics/`.

Conservar la política actual de `--overwrite` explícito, limitado a los outputs Simpson.

---

## 11. Comandos de validación

Los siguientes son puntos de entrada **existentes según el resumen**, para ejecutar en la raíz del repo:

```bash
.venv/bin/python -m pytest
.venv/bin/python -m ruff check src scripts tests

MPLBACKEND=Agg .venv/bin/python scripts/run_local_control_linear_target.py
MPLBACKEND=Agg .venv/bin/python scripts/run_parameter_sweep.py --config configs/local_control_linear_target.yaml
```

Para ejecutar Simpson, Codex debe integrar el método en la interfaz YAML real y **verificar si el script individual acepta `--config`**. Si no lo acepta, añadirlo de forma retrocompatible o usar una herramienta dedicada. Comando objetivo **una vez implementado**, no asumir que ya funciona:

```bash
MPLBACKEND=Agg .venv/bin/python scripts/run_parameter_sweep.py \
  --config configs/local_control_linear_target_simpson.yaml
```

El estudio de `M` para `mu=0.2` debe disponer de un punto de entrada reproducible (script o subcomando) documentado en el informe de resultados.

---

## 12. Orden de trabajo para Codex

- [ ] **Paso 1 — Inspección:** leer el código y documentar las firmas/archivos reales, además de `AGENTS.md` y resumen.
- [ ] **Paso 2 — Simpson:** implementar y probar la cuadratura de `W_M` con pesos y adjuntos correctos.
- [ ] **Paso 3 — Selección por YAML:** Pydantic + default Van Loan + propagación end-to-end.
- [ ] **Paso 4 — Diagnóstico de convergencia:** implementar métricas ponderadas de `W`, `P_T`, orden, referencias y residuos diferenciados.
- [ ] **Paso 5 — Benchmark local `mu=0.2`:** ejecutar `M,2M,4M,...`, comparar contra Van Loan, documentar `M` satisfactorio.
- [ ] **Paso 6 — Smoke test:** comprobar `mu={0,0.1,0.2,0.3}`.
- [ ] **Paso 7 — Campaña completa:** solo si los pasos anteriores cumplen tolerancia y son computacionalmente viables; usar rutas nuevas.
- [ ] **Paso 8 — Regresión y documentación:** tests, Ruff, informes, figuras, metadata y limitaciones.

---

## 13. Criterios de aceptación

- [ ] El usuario puede escoger `van_loan` o `simpson` desde YAML.
- [ ] Los YAML existentes siguen usando Van Loan y pasan sus tests.
- [ ] Simpson usa `BB^dagger` y el producto interno correcto, no `BB.T` salvo transformación justificada.
- [ ] `W_M` tiene dimensión correcta, simetría ponderada y positividad semidefinida dentro de tolerancia numérica.
- [ ] Se verifica empíricamente orden cuatro en tests adecuados y convergencia del Gramiano/refinamiento en el caso localizado.
- [ ] Se verifica que el **adjunto terminal calculado** converge hacia una referencia.
- [ ] `local_control_linear_target` **preserva el control interior** y la rampa de frontera derecha.
- [ ] Los warnings heredados del Gramiano se investigan y reportan, no se ocultan; no se declara validada la campaña sin evidencia.
- [ ] El reporte separa claramente error algebraico, de cuadratura y espacial.
- [ ] CSV/HDF5/JSON nuevos registran método y `M`, respetan esquemas históricos y no pisan outputs previos.
- [ ] Tests rápidos y lint pasan; los tests extensos quedan reproducibles fuera de CI.
- [ ] Queda un informe `docs/RESULTADOS_GRAMIANO_SIMPSON_LOCAL.md` con tablas de error, tiempos, `M` elegido, fallos/advertencias y comandos exactos.

### Fuera del alcance

No implementar U-Net, FNO, POD/RB o certificación del surrogate. No redefinir el funcional ni transformar el experimento localizado en un problema de control de frontera. No cambiar silenciosamente la definición de error relativo del target lineal (pendiente separado detectado en el resumen).

**Criterio científico final:** la sustitución de Van Loan por Simpson solo estará justificada cuando exista evidencia cuantitativa de convergencia del **Gramiano y del adjunto terminal**, no simplemente de un residual pequeño del sistema lineal aproximado.
