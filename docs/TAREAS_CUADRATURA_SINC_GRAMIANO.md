# Wave-PDOCP — Plan de implementación de cuadratura Sinc para el Gramiano

> **Uso:** especificación de tareas para Codex en VS Code. Guardar en `docs/TAREAS_CUADRATURA_SINC_GRAMIANO.md` y referenciar desde `AGENTS.md` durante este hito.
>
> **Documentos base:** `docs/RESUMEN_ESTADO_ACTUAL.md` (o el resumen actualizado correspondiente), `docs/WAVE_PDOCP_CONTEXT.md`, propuesta de tesis y Lund–Bowers, *Sinc Methods for Quadrature and Differential Equations*, cap. 3, §3.2, **teoremas 3.7 y 3.8 (páginas impresas 69–71; páginas 80–82 del PDF cargado)**.
>
> **Estado:** plan; **no** supone que el método Sinc ya esté programado ni que produzca una mejora de rendimiento comprobada.

> **Implementación ejecutada — 11 de noviembre de 2026:** backend, tests,
> estudio de n/banda, cuatro parámetros y campañas completas a N=100 fijo.
> El criterio frente a Van Loan conserva una limitación de precisión; los
> chequeos independientes y refinamientos se informan por separado. Resultados
> y alcance en [RESULTADOS_CUADRATURA_SINC_GRAMIANO.md](RESULTADOS_CUADRATURA_SINC_GRAMIANO.md).

## 1. Objetivo y límites

Implementar en Wave-PDOCP un **tercer backend opcional** para el cálculo del Gramiano de controlabilidad, mediante **cuadratura Sinc transformada (single-exponential/logit)**. El usuario debe poder seleccionar el método desde YAML, sin alterar la ecuación de optimalidad. **Decisión actual del usuario:** para el nuevo benchmark `local_control_linear_target` con Sinc, fijar el **amortiguamiento físico constante** `d_mu(x) = 10` en todo el dominio. Mantener intactos los demás ingredientes físicos. La configuración histórica anterior queda preservada como experimento diferente.

- `van_loan`: backend original, **predeterminado** para YAML existentes.
- `sinc`: backend nuevo.
- `simpson`: **solo mantener como opción si ya está implementado**; no es el objetivo de este hito. No romperlo si existe.

El FOM mantiene **discretización espacial por diferencias finitas** y tiempo continuo. Los nodos de Sinc sirven exclusivamente para integrar el Gramiano: **no son una malla temporal de evolución de la PDE**.

**Fuera de alcance:** redes neuronales, POD/RB, certificación del surrogate, cambios físicos distintos de **fijar `d_mu(x)=10` en el nuevo benchmark**, cambios del funcional de control, reescritura del solver, solución matrix-free completa y nuevas discretizaciones espaciales.

## 2. Revisar el estado real antes de editar

1. Leer `AGENTS.md`, `docs/RESUMEN_ESTADO_ACTUAL.md` y el módulo actual de Gramiano.
2. Identificar las firmas reales de `FOMSolver`, constructores de adjuntos, configuración Pydantic/YAML, orquestadores, diagnósticos y persistencia.
3. Identificar los puntos donde el método de Van Loan se invoca, sin asumir nombres de funciones no inspeccionados.
4. Reutilizar las convenciones del repositorio (clases para configuración/orquestación; funciones para operadores matemáticos).
5. Registrar el baseline local con `pytest` y `ruff` antes de modificar código. El resumen del **23/10/2026** reporta **75 tests pasando** y `ruff` limpio, pero Codex debe verificarlos en el árbol actual.
6. Comprobar si Simpson ya está en el árbol; este documento no autoriza borrarlo ni sustituirlo automáticamente.

---

## 3. Formulación matemática que debe conservarse

Para cada parámetro `mu`, el sistema semidiscreto es

\[
\dot Y_{\mu,h}(t)=A_{\mu,h}Y_{\mu,h}(t)+B_{\mu,h}u_{\mu,h}(t).
\]

En el control **interior distribuido** actual,

\[
A_{\mu,h}\in\mathbb R^{2N\times2N},\qquad B_{\mu,h}\in\mathbb R^{2N\times N}.
\]

Los productos internos discretos son

\[
\langle Y,Z\rangle_{H_h}=Y^TQ_hZ,\qquad
\langle u,v\rangle_{U_h}=u^TR_hv,
\]

con `Q_h`, `R_h` simétricas definidas positivas, y los adjuntos correctos son

\[
A_{\mu,h}^{\dagger}=Q_h^{-1}A_{\mu,h}^TQ_h,\qquad
B_{\mu,h}^{\dagger}=R_h^{-1}B_{\mu,h}^TQ_h.
\]

**No reemplazar los adjuntos por transpuestas simples.** Evitar inversas explícitas en código (`solve`, Cholesky, solves triangulares).

El Gramiano semidiscreto exacto es

\[
\boxed{
W_{\mu,h}(T)=\int_0^T e^{tA_{\mu,h}}B_{\mu,h}B_{\mu,h}^{\dagger}
 e^{tA_{\mu,h}^{\dagger}}\,dt.
}
\]

La ecuación terminal general, cuando no hay forzante afín, es

\[
(I+\beta W_{\mu,h}(T))P_{\mu,h}^T
=\beta(e^{TA_{\mu,h}}Y_{\mu,h}^0-Y_{\mu,h}^T).
\]

La cuadratura **solo** modifica `W`, manteniendo el lado derecho de cada problema intacto.

---

## 4. Transformación conforme logarítmica

Para abreviar, escribir `A=A_mu,h`, `B=B_mu,h`, `G=BB^dagger` y

\[
F(t)=e^{tA}Ge^{tA^\dagger}.
\]

Usar la transformación del intervalo `(0,T)` a toda la recta real:

\[
\phi(t)=\log\frac{t}{T-t},\qquad
\psi(s)=\phi^{-1}(s)=\frac{T e^s}{1+e^s}=T\operatorname{sigmoid}(s).
\]

Su derivada:

\[
\psi'(s)=\frac{T e^s}{(1+e^s)^2}=\frac{\psi(s)(T-\psi(s))}{T}.
\]

Por cambio de variable,

\[
\boxed{
W(T)=\int_{-\infty}^{\infty}H(s)\,ds,
\qquad H(s)=F(\psi(s))\psi'(s).
}
\]

Las fórmulas del libro para funciones escalares se trasladan a nuestro integrando matricial por dualidad: para vectores unitarios `x,y` en `H_h`, aplicar el teorema a `⟨H(s)x,y⟩` y tomar supremo. No asumir que una constante escalar de una entrada basta por sí sola para controlar la norma de toda la matriz.

### 4.1. Nodos y pesos que deben implementarse

Fijar una semianchura de banda `d` con `0 < d < pi` (propuesta inicial: `d=pi/2`), y un entero `n>=1`. Definir el **paso Sinc** (no confundirlo con el `h` espacial):

\[
\boxed{\sigma_n=\sqrt{\frac{2\pi d}{n}}.}
\]

Usar los índices prescritos para el decaimiento simétrico:

\[
\boxed{k=-n,-n+1,\dots,n,n+1.}
\]

Hay **`2n+2` nodos**. Definir

\[
s_k=k\sigma_n,\qquad
 t_k=\psi(s_k),\qquad
 w_k=\sigma_n\psi'(s_k)>0.
\]

El Gramiano numérico es

\[
\boxed{
W_{\mu,h}^{\mathrm{Sinc},n}(T)
=\sum_{k=-n}^{n+1} w_k
 e^{t_k A_{\mu,h}}B_{\mu,h}B_{\mu,h}^{\dagger}
 e^{t_k A_{\mu,h}^{\dagger}}.
}
\]

**Estabilidad numérica:** calcular `sigmoid(s)` de forma estable para `s` grande en valor absoluto (por ejemplo `scipy.special.expit`), y `psi'(s)` como `T*sigmoid(s)*(1-sigmoid(s))` o fórmula estable equivalente; evitar overflow de `exp(s)` y cancelación en los extremos. Registrar si algún nodo/peso pierde resolución por redondeo a 0 o `T`.

### 4.2. Factorización ponderada para computar términos

Tomar

\[
X_k=e^{t_kA}B.
\]

Entonces

\[
\boxed{W_n=\sum_{k=-n}^{n+1}w_k X_k R_h^{-1}X_k^TQ_h.}
\]

En coordenadas euclídeas energéticas, con Cholesky `Q_h=C^T C`,

\[
\widetilde W_n=C W_n C^{-1}
=\sum_{k=-n}^{n+1}w_k (CX_k)R_h^{-1}(CX_k)^T.
\]

Esto permite acumular una matriz simétrica positiva semidefinida hasta redondeo, sin simetrizar erróneamente `W_n` por `(W_n+W_n.T)/2` en coordenadas originales. Recuperar `W_n` mediante solves triangulares cuando el FOM existente lo requiera.

Los nodos `t_k` **no** son uniformes; por tanto, no usar indiscriminadamente la recurrencia de paso temporal constante que servía para Simpson. Evaluar opciones `scipy.linalg.expm` vs `scipy.sparse.linalg.expm_multiply` **mediante mediciones**, sin asumir que Sinc será más rápido que Van Loan.

---

## 5. Teoría y cotas que deben respetarse (no mezclar errores)

### 5.1. Analiticidad y decaimiento

Para malla espacial fija, `F(z)=exp(zA)G exp(zA^dagger)` es una función matricial entera. La transformación logística `psi(z)` tiene polos en `z=(2m+1)pi*i`; por tanto, `H(z)=F(psi(z))*psi'(z)` es analítica en toda banda `|Im z|<d<pi`.

En el eje real, para una constante `C0` independiente de `n`,

\[
\|H(s)\|_{H_h\to H_h}\le C_0 e^{-|s|}.
\]

Una elección suficiente es

\[
C_0=T\max_{0\le t\le T}\|F(t)\|_{H_h\to H_h}.
\]

Al estimar la integral sobre los bordes de la banda, definir una cota `N_{mu,h,d}` tal que

\[
\mathcal N_{\mu,h,d}=\int_{\mathbb R}
(\|H(x+id)\|+\|H(x-id)\|)\,dx<\infty.
\]

Explicitar que las constantes pueden depender de `mu`, malla espacial `h`, `T`, matrices `A/B`, productos internos y `d`, **pero no del parámetro de truncamiento `n`**, si esos datos se mantienen fijos.

### 5.2. Error de la suma Sinc *infinita*: conservar la cota del libro

Para

\[
W_\sigma^\infty=\sigma\sum_{k=-\infty}^{\infty}H(k\sigma),
\]

el teorema 3.7 da la forma

\[
\boxed{
\|W-W_\sigma^\infty\|
\le\frac{\mathcal N_{\mu,h,d}}{2\sinh(\pi d/\sigma)}
 e^{-\pi d/\sigma}
=\mathcal N_{\mu,h,d}\frac{e^{-2\pi d/\sigma}}{1-e^{-2\pi d/\sigma}}.
}
\]

**No presentar directamente** `C exp(-2*pi*d/sigma)` como si fuera la ecuación literal del libro. Se puede simplificar si `sigma <= 2*pi*d/log(2)`, de modo que `1/(1-e^{-2*pi*d/sigma}) <= 2`.

### 5.3. Error de truncamiento: colas asimétricas correctas

Si `W_n = sigma * sum_{k=-n}^{n+1}H(k*sigma)`, la diferencia frente a la suma infinita contiene exactamente:

- **cola izquierda:** `k <= -n-1`;
- **cola derecha:** `k >= n+2`.

Por lo tanto,

\[
\boxed{
\|W_\sigma^\infty-W_n\|
\le C_0\sigma\,
\frac{e^{-(n+1)\sigma}+e^{-(n+2)\sigma}}{1-e^{-\sigma}}
\le 2C_0e^{-n\sigma}.
}
\]

La primera expresión es la suma geométrica **correcta**; la segunda es una cota menos fina válida porque `sigma/(e^sigma-1)<=1`. **No confundir la cola izquierda con la derecha.**

### 5.4. Equilibrio y convergencia raíz-exponencial

Escoger

\[
\sigma_n=\sqrt{\frac{2\pi d}{n}}
\]

para equilibrar los exponentes `2*pi*d/sigma` y `n*sigma`. Siempre comprobar la condición de simplificación de 5.2 o usar la forma hiperbólica exacta.

Para un `n` suficientemente grande,

\[
\boxed{
\|W-W_n\|_{H_h\to H_h}
\le K_{\mu,h,d}e^{-\sqrt{2\pi d n}},
\qquad K_{\mu,h,d}=2(\mathcal N_{\mu,h,d}+C_0).
}
\]

Para `d=pi/2`, `sigma_n=pi/sqrt(n)` y la tasa es `e^{-pi*sqrt(n)}`. Este **orden raíz-exponencial** implica la relación asintótica `n = O(log(1/epsilon)^2)` bajo una constante independiente de `n`; **no** lo denominar «orden logarítmico» sin especificar la interpretación.

### 5.5. Propagación al adjunto terminal

El adjunto semidiscreto exacto `P` satisface `(I+beta W)P=b`; el aproximado `P_n` satisface `(I+beta W_n)P_n=b`. Como los pesos Sinc son positivos,

\[
W_n^\dagger=W_n,\quad W_n\succeq0,
\quad \|(I+\beta W_n)^{-1}\|_{H_h\to H_h}\le1.
\]

Luego

\[
\boxed{
\|P_n-P\|_{H_h}
\le\beta\|W_n-W\|_{H_h\to H_h}\|P\|_{H_h}
\le\beta K_{\mu,h,d}e^{-\sqrt{2\pi dn}}\|P\|_{H_h}.
}
\]

Para error relativo objetivo `epsilon`, si `P!=0`, basta teóricamente

\[
\boxed{
n\ge\frac{1}{2\pi d}
\left[\log\!\left(\frac{\beta K_{\mu,h,d}}{\epsilon}\right)\right]^2
}
\]

si `beta*K>epsilon`; en caso contrario, la cota ya es menor que `epsilon`. Redondear `n` hacia arriba y verificar la condición sobre `sigma`. **No confundir esta cota suficiente conservadora con el `n` requerido en la práctica.**

**Advertencia de alcance:** lo anterior es para `mu,h` fijos. No se ha demostrado una cota uniforme al refinar `h`; las constantes pueden crecer por las altas frecuencias de la semidiscretización de ondas. Una campaña de convergencia en `n` no sustituye el estudio de refinamiento espacial.

---

## 6. Configuración YAML y compatibilidad

### Propuesta de interfaz (ajustar al esquema Pydantic existente)

```yaml
gramian:
  method: sinc                  # van_loan | sinc (| simpson, si ya existe)
  sinc:
    n: 32                       # nodos efectivos: 2*n + 2
    strip_half_width: 1.5707963267948966  # semiancho Sinc d_strip = pi/2; 0 < d_strip < pi
    convergence_check: true
    refinement_factors: [1, 2, 4]
    gramian_rtol: 1.0e-8
    adjoint_rtol: 1.0e-8
    max_n: 512
```

Para Van Loan:

```yaml
gramian:
  method: van_loan
```

**Contrato funcional:**

1. YAML anterior **sin** `gramian` conserva exactamente el método predeterminado `van_loan`.
2. `method: sinc` selecciona Sinc en el `FOMSolver`, incluido el flujo afín del caso localizado.
3. Validar con Pydantic `n>=1`, `0<d<pi`, tolerancias positivas, `max_n>=n`, y método admitido.
4. Documentar si `convergence_check` solo reporta convergencia o también modifica `n`. **No cambiar `n` silenciosamente**; proponer inicialmente `n` fijo + estudio explícito `n,2n,4n`.
5. Registrar método, `n`, `2n+2` nodos, `d_strip` (banda Sinc), **`d_mu=10` (amortiguamiento físico)**, `sigma_n`, tolerancias, tiempos y criterio de aceptación en la metadata.
6. El selector debe estar en un único punto del flujo (despachador del Gramiano). No duplicar fórmulas del control ni condiciones sobre el método en múltiples scripts.
7. Si el usuario solicita método desconocido, producir error explícito; no hacer fallback a Van Loan.
8. Si Simpson está implementado y expuesto, preservarlo; **Sinc reemplaza la tarea futura de Simpson**, no necesariamente su código existente.

---

## 7. Benchmark obligatorio: `local_control_linear_target` con amortiguamiento físico `d_mu(x)=10`

**Decisión del usuario que prevalece sobre la parametrización histórica:** el nuevo experimento debe conservar la física y configuración de `local_control_linear_target` **salvo el amortiguamiento**, que se fija en todo el dominio como

\[
\boxed{d_\mu(x)\equiv 10 \quad \text{para todo } x\in(0,L) \text{ y } \mu\in[0,0.3].}
\]

Se trata del **amortiguamiento físico de la PDE**, no del parámetro geométrico de la cuadratura Sinc `strip_half_width` (o `d_strip`). Este último permanece en `pi/2` como selección inicial y debe satisfacer `0 < d_strip < pi`.

**No editar ni sobrescribir el experimento histórico:** se debe crear un **nuevo caso/configuración derivado** del caso localizado existente. El benchmark compara Van Loan y Sinc **ambos con `d_mu(x)=10`**. Todos los demás elementos deben conservarse, según `RESUMEN_ESTADO_ACTUAL.md`:

\[
L=1,\quad T=2,\quad\beta=100,\quad N=100,\quad\mu\in[0,0.3],
\]

\[
c_\mu(x)=1+\mu\sin(2\pi x/L),
\quad \boxed{d_\mu(x)\equiv 10}.
\]

- Control **interior localizado** en `omega=(0.3,0.7)`, excluyendo extremos. `B` sigue siendo el operador de control distribuido, **no un control escalar de frontera**.
- Estado inicial físico `Y0=(sin(pi*x), 0)`.
- Target físico `YT=(x, 0)`.
- Condición derecha prescrita `y(L,t)=g(t)` con `g(t)=3(t/T)^2-2(t/T)^3` e izquierda `y(0,t)=0`.
- El levantamiento es `y=z+g(t)*x/L`; su forzante afín termina en la respuesta `q(T)` **ya implementada**.

La ecuación exacta del sistema terminal para este caso es

\[
\boxed{
(I+\beta W)P^T
=\beta(e^{TA}Z^0+q(T)-Z^T),
\quad Z^T=Y^T-(x/L,0).
}
\]

Entre las **dos ejecuciones del nuevo benchmark**, la única diferencia debe ser el método de Gramiano: con Sinc sustituir **solamente** `W` por `W_n`; usar el **mismo `A` con `d_mu=10`** y los mismos `B`, `q(T)`, `Z0`, `ZT`, lifting, target y región de control. Respecto del benchmark histórico, el cambio físico deliberado es `d_mu` de su perfil anterior a la constante `10`.

### Configuración física nueva (obligatoria)

Codex debe inspeccionar la parametrización real del proyecto e implementar **una opción explícita de amortiguamiento constante** desde la configuración. Ejemplo conceptual, **no asumir que ya existe este esquema**:

```yaml
# En una nueva configuración derivada; adaptar nombres al YAML/Pydantic real
parameterization:
  damping:
    kind: constant
    value: 10.0

gramian:
  method: sinc
  sinc:
    n: 32
    strip_half_width: 1.5707963267948966  # d_strip = pi/2, DISTINTO del damping
```

La implementación de `evaluate_parameter` debe producir `damping` como arreglo de `N` entradas iguales a `10.0`, sin hardcodearlo dentro de `FOMSolver`. Verificar por test `np.allclose(fields.damping, 10.0)` para todo `mu` del conjunto; `D_mu,h = 10 I_N` en la parte de amortiguamiento de `A_mu,h`. Conservar el manejo correcto de la forzante de frontera `q(T)`, que debe recalcularse para el nuevo `A` amortiguado.

Preparar **dos configuraciones hermanas** con el mismo damping `10.0` y los mismos parámetros físicos, una con `gramian.method: van_loan` y otra con `gramian.method: sinc`. La comparación entre métodos solo es válida con **datos físicos idénticos**.

### Resultados históricos: solo contexto, NO referencias cuantitativas válidas para `d_mu=10`

Según el resumen del **23/10/2026**, el caso localizado de 100 parámetros bajo Van Loan tiene **18 PASS / 82 WARNING / 0 FAIL**, `campaign_validated=false`, `cond(W)` máxima `1.64e18` y `cond(I+beta*W)` máxima `114.03`.

Para `mu=0.2` y el **perfil de damping histórico** `0.1+0.05 cos(2πx/L)`, el resumen registra aproximadamente:

| Métrica | Van Loan histórico |
|---|---:|
| Residual relativo | `6.54e-14` |
| Optimalidad relativa | `4.11e-12` |
| Error terminal absoluto `H_h` | `0.0351364` |
| Energía de control | `7.38125` |
| Costo óptimo | `3.75236` |
| Costo sin control, misma frontera prescrita | `240.51923` |
| `cond(W)` | `1.35e16` |
| `cond(I+beta*W)` | `86.774` |
| Estado | `WARNING` (Gramiano casi singular / condición elevada) |

**Estos números históricos NO son criterios de aceptación del nuevo caso `d_mu=10`:** sus operadores, Gramianos, estados y costos serán diferentes. Primero se debe ejecutar **Van Loan con `d_mu=10`**, guardar su nueva referencia, y solo entonces compararla con Sinc al mismo `mu,N,T,beta`. No pretender que Sinc elimine automáticamente el condicionamiento físico-numérico. La calidad del adjunto y la de la matriz terminal deben evaluarse por separado del número de condición del Gramiano.

**Limitación de diagnóstico existente:** el error terminal relativo del target físico lineal usa una normalización con `Q_h` que depende de `N`; no reinterpretarlo como un error de convergencia espacial válido. Comparar prioritariamente error terminal **absoluto**, error de desplazamiento `L2_h`, costo, energía, adjunto y sistemas terminales. No corregir silenciosamente ese denominador durante este hito.

---

## 8. Experimentos en orden (no empezar con 100 FOM)

### Fase A — Tests matemáticos y benchmark individual

1. Resolver el **nuevo caso con `d_mu(x)=10`**, `mu=0.2, N=100, T=2, beta=100`, usando **Van Loan** como referencia numérica del nuevo problema; guardar los resultados en ruta nueva, sin sobrescribir el experimento histórico con damping variable.
2. Calcular Sinc sobre **el mismo operador amortiguado `A` con `d_mu=10`**, para `n = 4, 8, 16, 32, 64, 128, ...`, y aumentar si es necesario hasta precisión y costo aceptables; cada `n` implica `2n+2` evaluaciones.
3. Para cada `n` guardar:
   - `n`, cantidad de nodos, `d_strip` (banda Sinc), `sigma_n`, tiempos de construcción de `W` y FOM completo;
   - error de `W_n` vs Van Loan en norma **operatorial ponderada**;
   - error del adjunto `P_n` vs `P_VL` en norma `H_h`;
   - comparaciones sin referencia `W_n` vs `W_{2n}` y `P_n` vs `P_{2n}`;
   - error de simetría ponderada `||QW-W.T Q||`, mínimo autovalor de la representación simétrica, `cond(W)` y `cond(I+beta W)`;
   - residual algebraico de `(I+beta W_n)P_n=b` **y residual independiente** construido con `W_VL` o reconstrucción fiable;
   - estado terminal, costo, energía y `PASS/WARNING/FAIL`, con razones.
4. Registrar si los errores disminuyen y si el comportamiento es compatible con una tasa raíz-exponencial. **No forzar una estimación empírica del exponente si domina el redondeo/condicionamiento**.
5. Graficar errores vs `n` y error vs costo temporal; comparación de las dos componentes de `P_T` en `mu=0.2`.
6. Proponer un `n` operativo **para ese caso** y tolerancia explícita; evitar declararlo universal para otros `mu`/`N`.

### Fase B — Pequeña campaña paramétrica

Probar al menos

\[
\mu\in\{0,0.1,0.2,0.3\},\qquad N=100.
\]

Con el `n` adoptado (y un refinamiento adicional si hay dudas), comprobar precisión, estabilidad, tiempos y clasificación. Confirmar que el método es utilizable en el conjunto de parámetros, no solo en uno.

### Fase C — Campaña completa, condicionada a A y B

Solo si la convergencia de Sinc y el coste resultan aceptables, ejecutar los 100 parámetros del **nuevo YAML localizado con `d_mu=10`**. **Guardar en namespace nuevo**; nunca reemplazar HDF5, CSV, JSON ni figuras de Van Loan. Comparar estadísticas y distribución `PASS/WARNING/FAIL` sin bajar umbrales para conseguir un resultado favorable.

---

## 9. Tests unitarios y de integración obligatorios

### Casos analíticos

- [ ] **Matriz nula `A=0`**: `W(T)=T BB^dagger`. A diferencia de Simpson, **Sinc truncado no reproduce esta integral exactamente para cualquier `n`**; verificar convergencia de `sum(w_k)` a `T` y luego de `W_n` a `T BB^dagger`.
- [ ] **Caso escalar `A=-a`, `B=1`, `Q=R=1`, `a>0`**: `W(T)=(1-exp(-2aT))/(2a)`. Comparar con fórmula exacta para varios `n`.
- [ ] **Caso `B=0`**: `W_n=0` para todo `n`, dentro de precisión de máquina.
- [ ] **Caso ponderado `Q,R` SPD no triviales**: `QW_n≈W_n.T Q` y `z.T Q W_n z>=-tol` para muestras aleatorias; idealmente verificar autovalores en coordenadas energéticas.
- [ ] Nodos estrictamente interiores y ordenados, pesos estrictamente positivos para valores moderados de `n`; consistencia dimensional de `t_k`, `w_k`, `W_n`.
- [ ] `sum(w_k)` converge a `T` (test de la función constante transformada).
- [ ] Rechazar `n<=0`, `d<=0`, `d>=pi`, `T<=0` y valores no finitos. Probar estabilidad numérica de `psi` para argumentos grandes.
- [ ] Validar que los índices son exactamente `-n,...,n+1` y la suma de colas en la teoría no confunde límites.

### Flujo del repositorio

- [ ] YAML antiguo sin sección `gramian` conserva Van Loan y pasa tests previos.
- [ ] YAML nuevo con `method: sinc` llega efectivamente al backend Sinc de Gramiano y al `FOMSolver`.
- [ ] El benchmark `d_mu=10` genera el campo de amortiguamiento constante y el bloque de damping `D_mu,h=10 I_N`; el solver reutiliza ese campo sin hardcodear.
- [ ] La variante `local_control_linear_target` **con `d_mu=10`** conserva lifting, `q(T)` recalculado con el nuevo `A`, control interior y condición derecha prescrita.
- [ ] Van Loan y Sinc se comparan **solo entre ejecuciones con el mismo `d_mu=10`**; los resultados históricos con damping variable se etiquetan como antecedentes no comparables.
- [ ] Comparación de `W` y `P_T` contra Van Loan para malla pequeña, además del caso grande exploratorio.
- [ ] El residual algebraico pequeño **no** se utiliza como sustituto de verificación de cuadratura.
- [ ] Todos los resultados incluyen metadata de método, `n`, `d`, `sigma`, criterio de convergencia y rutas propias.
- [ ] Persistencia y lectura HDF5/CSV/JSON funcionan sin romper datos anteriores.
- [ ] Tests rápidos usan `N` pequeño; los refinamientos costosos y campañas de 100 FOM quedan en scripts explícitos, no CI ordinario.

---

## 10. Cambios de arquitectura sugeridos

**Adaptar nombres y firmas al repositorio real tras inspeccionarlo.** No crear carpetas redundantes.

| Ubicación | Tarea |
|---|---|
| `src/wave_pdocp/operators/` | Función pura de Gramiano Sinc y despacho de métodos; preservar Van Loan. |
| `src/wave_pdocp/io/` | Configuración YAML/Pydantic, validación de `n`, `d`, tolerancias; metadata. |
| `src/wave_pdocp/fom/` | Pasar el backend seleccionado al Gramiano, sin tocar `rhs` ni control. |
| `src/wave_pdocp/diagnostics/` | Errores de cuadratura, convergencia en `n`, propiedades ponderadas y comparación de adjuntos. |
| `src/wave_pdocp/orchestration/` | Experimento de refinamiento de `n` y ejecución parametrizada. |
| `src/wave_pdocp/visualization/` | Gráficas de error y tiempo vs `n`, comparación de adjuntos, diagnósticos. |
| `src/wave_pdocp/io/`/persistencia | Registro de método, convergencia, parámetros y resultados. |
| `configs/` | Dos YAML nuevos `local_control_linear_target_damping10_van_loan.yaml` y `local_control_linear_target_damping10_sinc.yaml`, conservando intacto el histórico. |
| `scripts/` | Punto de entrada reproducible al estudio de convergencia y campaña Sinc. |
| `tests/` | Unitarios, integración, regresión y YAML. |

### Resultados separados propuestos

```text
configs/local_control_linear_target_damping10_van_loan.yaml
configs/local_control_linear_target_damping10_sinc.yaml
outputs/local_control_linear_target_damping10_van_loan/
outputs/local_control_linear_target_damping10_sinc/
    convergence_mu_0.2000.csv
    summary.json
    figures/
        sinc_gramian_error_vs_n.png
        sinc_adjoint_error_vs_n.png
        sinc_time_vs_error.png
        sinc_vs_van_loan_adjoint.png
outputs/metrics/fom_local_control_linear_target_damping10_sinc.csv
data/datasets/wave_pdocp_fom_local_control_linear_target_damping10_sinc.h5
```

La campaña de 100 parámetros es opcional hasta confirmar que el método es computacionalmente viable. Proteger salidas anteriores y no activar `--overwrite` por defecto.

---

## 11. Comandos de comprobación conocidos

Ejecutar desde la raíz con el entorno del repositorio:

```bash
.venv/bin/python -m pytest
.venv/bin/python -m ruff check src scripts tests

# Referencia Van Loan HISTÓRICA con damping variable (solo prueba de regresión):
MPLBACKEND=Agg .venv/bin/python scripts/run_local_control_linear_target.py
MPLBACKEND=Agg .venv/bin/python scripts/run_parameter_sweep.py --config configs/local_control_linear_target.yaml
```

El **comando concreto del nuevo benchmark Sinc deberá definirse tras inspeccionar el CLI real**. No afirmar que un `--config` está soportado en un script individual sin comprobarlo. Preferir reutilizar el orquestador o añadir soporte compatible:

```bash
# Ejemplo de interfaz esperada, pendiente de validar/implementar:
MPLBACKEND=Agg .venv/bin/python scripts/run_parameter_sweep.py \
  --config configs/local_control_linear_target_damping10_sinc.yaml
```

**No iniciar el barrido completo hasta completar el estudio de `n` en un solo `mu` y el smoke test paramétrico.**

---

## 12. Criterios de aceptación

- [ ] Configuración permite `van_loan` y `sinc`; opciones previas intactas; Van Loan por defecto.
- [ ] Se implementan exactamente nodos `t_k`, pesos positivos `w_k`, `sigma_n` y truncamiento `k=-n,...,n+1`.
- [ ] La fórmula usa `B^dagger` y el producto interno ponderado, sin inversas explícitas.
- [ ] Tests analíticos y de autoadjunción/positividad pasan.
- [ ] Los errores del Gramiano y del adjunto **disminuyen al refinar `n`** y se documentan tolerancias, tiempos y régimen observado.
- [ ] La variante `local_control_linear_target` con **`d_mu(x)=10`**, `mu=0.2`, se evalúa con Sinc y Van Loan **bajo exactamente la misma física y RHS afín**, incluyendo `q(T)` recalculado; no se compara cuantitativamente contra el damping variable histórico.
- [ ] Se comprueban al menos cuatro parámetros representativos antes de cualquier campaña de 100.
- [ ] Se distinguen error algebraico, error de cuadratura y errores espaciales.
- [ ] No se promete que Sinc resuelva la casi singularidad del Gramiano localizado ni que sea más rápido sin pruebas.
- [ ] `PASS/WARNING/FAIL` conserva razones y umbrales configurados, sin eliminar los warnings históricos.
- [ ] YAML, persistencia, gráficas y pruebas previas conservan compatibilidad.
- [ ] Se documenta explícitamente la distinción entre **amortiguamiento físico `d_mu(x)=10`** y **semiancho de banda Sinc `d_strip=pi/2`**.
- [ ] No se sobrescriben salidas históricas.
- [ ] La entrega incluye informe de resultados y recomendación de `n` **con criterio numérico explícito**.

## 13. Qué debe devolver Codex al terminar

1. Inventario de archivos modificados y nuevos.
2. Configuración YAML definitiva, defaults y comando probado para ambos métodos.
3. Resultado de `pytest` y `ruff` con recuento real.
4. Tabla de convergencia de `W_n` y `P_n` para `mu=0.2`, y tiempos.
5. Gráficas de error vs `n` y costo vs precisión, más comparación con Van Loan.
6. Evaluación en `mu=0,0.1,0.2,0.3`.
7. Estado final del benchmark: convergente/no convergente, `PASS/WARNING/FAIL`, limitaciones y `n` recomendado para la tolerancia observada.
8. Rutas de salidas nuevas, confirmación de no sobrescritura y lista de pendientes.

**Principio rector:** integrar con Sinc no basta. Hay que demostrar experimentalmente que el Gramiano y el adjunto terminal son consistentes con el FOM existente, respetan las estructuras de Hilbert discretas y que **Van Loan y Sinc comparan exactamente el mismo nuevo caso físico `d_mu=10`**, sin confundirlo con los registros históricos de damping variable.
