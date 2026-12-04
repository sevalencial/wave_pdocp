# Wave-PDOCP — Plan de trabajo para Codex: control interior móvil con dependencia Lipschitz

**Estado:** bloque principal implementado y ejecutado el 11 de noviembre de 2026. Ver [RESULTADOS_CONTROL_MOVIL_LIPSCHITZ.md](RESULTADOS_CONTROL_MOVIL_LIPSCHITZ.md). Se conservan los WARNING científicos; no se creó dataset de entrenamiento.  
**Destino en el repositorio:** `docs/TAREAS_CONTROL_MOVIL_LIPSCHITZ.md`.  
**Fecha de referencia:** 11 de noviembre de 2026.  
**Objetivo:** extender el benchmark `local_control_linear_target` con amortiguamiento físico constante `d_mu(x)=10` para que **la región de actuación se traslade con el parámetro** y, al mismo tiempo, el operador de control y el adjunto terminal dependan de manera **Lipschitz continua** del parámetro, para cada malla espacial fija. La estrategia principal será una **máscara de control suave**, no una característica binaria que salta al cruzar nodos.

> **Instrucción para Codex:** leer primero `AGENTS.md`, `docs/RESUMEN_ESTADO_ACTUAL.md`, `docs/RESULTADOS_CUADRATURA_SINC_GRAMIANO.md`, `docs/BENCHMARK_LOCAL_DAMPING_10.md` y el código real de parametrización, configuración YAML/Pydantic, `FOMSolver`, Gramiano, diagnósticos y persistencia. Este documento fija la matemática, el comportamiento y los criterios de aceptación. Los nombres de funciones/campos nuevos son propuestas: integrarlos en la arquitectura existente sin romper APIs, YAML antiguos ni resultados históricos.

---

## 1. Decisiones matemáticas y límites del trabajo

- [x] **Principal:** actuador **interior distribuido**, de soporte móvil en función de `mu`, con máscara espacial suave `m_mu^eps(x)` y anchura de transición **fija y positiva** `eps`.
- [x] **Obligatorio:** demostrar matemáticamente `||B_mu,h-B_nu,h||_{U_h->H_h} <= L_B |mu-nu|` y la consecuente regularidad Lipschitz del Gramiano y del adjunto, para `h` fijo; añadir verificaciones computacionales, sin confundirlas con una demostración.
- [x] Mantener sin cambios: PDE de ondas, semidiscretización espacial conservativa, tiempo continuo, espacios de Hilbert ponderados, levantamiento de frontera, target, funcional, control óptimo, Gramiano y elección por YAML de sus backends.
- [x] Seguir usando `gramian.method: sinc` en el nuevo experimento; conservar `van_loan` y `simpson` disponibles. El valor `n=2048`, banda `pi/64`, fue validado en el benchmark **binario fijo**, pero debe revalidarse para las máscaras suaves móviles.
- [x] No considerar `d_strip` (semiancho analítico Sinc) como el amortiguamiento físico `d_mu(x)`, que permanecerá **igual a 10**.
- [x] Mantener un **espacio de control fijo** `U_h=R^N`, con `R_h=h I_N`, aunque el actuador se desplace. Esto es esencial para comparar directamente operadores `B_mu,h` para diferentes `mu`.
- [x] La posición del actuador depende de `mu` entre problemas paramétricos; **NO se mueve durante el tiempo de un solve**. Una ley `omega(t,mu)` sería otro problema y exigiría un Gramiano de dos tiempos.
- [ ] La máscara característica binaria móvil podrá estudiarse opcionalmente en un benchmark independiente para ilustrar sus saltos discretos, pero **NO** satisface la hipótesis Lipschitz principal en la norma operatorial con la discretización nodal habitual. **Opcional: no se ejecutó este experimento; el informe documenta su limitación matemática.**
- [x] No implementar todavía redes neuronales, POD/RB ni certificación del surrogate. No reescribir el FOM ni cambiar sus tres backends de cuadratura.

### Estado real comprobado en los archivos adjuntos

El backend Sinc ya está implementado, junto a Van Loan y Simpson. El benchmark fijo localizado con `N=100`, `T=2`, `beta=100` y `d_mu=10` alcanzó, con `n=2048` y `d_strip=pi/64`, errores relativos frente al chequeo de Lyapunov de aproximadamente `3.41e-10` en Gramiano y `6.36e-11` en el adjunto para `mu=0.2`; se completaron 100 solves Sinc y 100 Van Loan, con clasificación `2 PASS / 98 WARNING / 0 FAIL` en cada campaña. La diferencia Sinc–Van Loan se estabilizó cerca de `3.97e-7` bajo damping alto; **Van Loan no debe tomarse como referencia infalible**. El nuevo modelo suave móvil es *físicamente distinto* del binario fijo: estas cifras son antecedentes, no resultados esperados idénticos.

---

## 2. Benchmark físico de partida (preservar)

Usar

\[
L=1,\qquad T=2,\qquad \beta=100,\qquad N=100,\qquad
\mathcal P=[0,0.3].
\]

Coeficientes

\[
c_\mu(x)=1+\mu\sin(2\pi x),\qquad d_\mu(x)\equiv10.
\]

Ecuación con máscara móvil suave

\[
\boxed{
\partial_{tt}y_\mu-\partial_x(c_\mu^2\partial_xy_\mu)
+10\partial_ty_\mu=m_\mu^\varepsilon(x)u_\mu(x,t).
}
\]

Datos físicos:

\[
 y_\mu(x,0)=\sin(\pi x),\quad y_{\mu,t}(x,0)=0,
 \qquad Y_\mu^T=(x,0).
\]

Frontera prescrita, que **NO** es control de frontera:

\[
y_\mu(0,t)=0,\quad y_\mu(1,t)=g(t),\quad
 g(t)=3(t/T)^2-2(t/T)^3.
\]

Conservar el levantamiento `y=z+g(t)*x` y el forzamiento afín correspondiente. Los datos transformados son

\[
Z_\mu^0=(\sin(\pi x_i),0),\qquad
Z_\mu^T=(0,0),
\]

porque `g(0)=g'(0)=0`, `g(T)=1` y `g'(T)=0`.

### Ley de movimiento propuesta (configurable)

La longitud del soporte se mantiene en `0.4` y su posición depende afínmente de `mu`:

\[
\boxed{
a(\mu)=0.3+\rho(\mu-\mu_*),\quad
b(\mu)=0.7+\rho(\mu-\mu_*),
\quad\mu_*=0.2,\quad\rho=0.25.
}
\]

Para `mu in [0,0.3]`:

| `mu` | `a(mu)` | `b(mu)` | longitud |
|---:|---:|---:|---:|
| 0.0 | 0.250 | 0.650 | 0.400 |
| 0.2 | 0.300 | 0.700 | 0.400 |
| 0.3 | 0.325 | 0.725 | 0.400 |

Las pruebas de configuración deben comprobar `0<a(mu)<b(mu)<L` para **todo el intervalo paramétrico**, no solo para muestras elegidas. Para funciones afines basta revisar los extremos de `mu`.

---

## 3. Construcción principal de la máscara móvil Lipschitz

### 3.1 Función de transición

Utilizar de forma predeterminada el `smoothstep` quintico

\[
\boxed{
\vartheta(s)=
\begin{cases}
0,&s\le0,\\
6s^5-15s^4+10s^3,&0<s<1,\\
1,&s\ge1.
\end{cases}}
\]

Es `C^2(R)`, cumple `0<=theta<=1` y

\[
\vartheta'(s)=30s^2(1-s)^2\quad(0<s<1),
\qquad \boxed{\|\vartheta'\|_\infty=15/8}.
\]

Las derivadas primera y segunda se anulan en los puntos de empalme `0` y `1`. Implementar esta función y su derivada en funciones matemáticas puras y con tests de bordes, continuidad, cotas y valores finitos.

### 3.2 Máscara suave de soporte móvil

Con `eps>0` constante respecto de `mu`, definir

\[
\boxed{
m_\mu^\varepsilon(x)=
\vartheta\!\left(\frac{x-a(\mu)}{\varepsilon}\right)
\vartheta\!\left(\frac{b(\mu)-x}{\varepsilon}\right).
}
\]

Propiedades que deben comprobarse:

- `0 <= m_mu^eps(x) <= 1`.
- `m_mu^eps(x)=0` fuera de `(a(mu),b(mu))` y en los extremos.
- `m_mu^eps(x)=1` en `[a(mu)+eps,b(mu)-eps]` si `2 eps <= b(mu)-a(mu)`.
- El intervalo de **soporte** se traslada, y la zona central de control pleno también.
- `eps` se mantiene **constante al variar mu** durante el barrido. Si se hace depender de `h`, hay que estudiar aparte la uniformidad de las constantes al refinar malla.

**Configuración inicial sugerida:** `eps=0.05` (máximo admisible `<0.2` en este ejemplo). Esto aporta cerca de cinco espacios de malla a la capa de transición cuando `N=100`; verificar su resolución en `N=50,100,200` antes de declarar convergencia espacial. `eps=0.05` es una decisión numérica inicial, **no** una constante obtenida de un teorema.

### 3.3 Prueba matemática de Lipschitz de la máscara

Supongamos que `a,b` son Lipschitz:

\[
|a(\mu)-a(\nu)|\le L_a|\mu-\nu|,\qquad
|b(\mu)-b(\nu)|\le L_b^{\mathrm{edge}}|\mu-\nu|.
\]

Escribamos

\[
\alpha_\mu(x)=\vartheta((x-a(\mu))/\varepsilon),\quad
\gamma_\mu(x)=\vartheta((b(\mu)-x)/\varepsilon).
\]

Como `0<=alpha,gamma<=1`,

\[
\begin{aligned}
|m_\mu^\varepsilon-m_\nu^\varepsilon|
&=|\alpha_\mu\gamma_\mu-\alpha_\nu\gamma_\nu|\\
&\le|\alpha_\mu-\alpha_\nu|+|\gamma_\mu-\gamma_\nu|\\
&\le\frac{\|\vartheta'\|_\infty}{\varepsilon}
\big(|a(\mu)-a(\nu)|+|b(\mu)-b(\nu)|\big).
\end{aligned}
\]

Por consiguiente,

\[
\boxed{
\|m_\mu^\varepsilon-m_\nu^\varepsilon\|_{L^\infty(0,L)}
\le\frac{15}{8\varepsilon}(L_a+L_b^{\mathrm{edge}})|\mu-\nu|.
}
\]

Para la ley propuesta, `L_a=L_b^{edge}=|rho|`:

\[
\boxed{
L_m\le\frac{15|\rho|}{4\varepsilon}.
}
\]

Con `rho=0.25` y `eps=0.05`, la cota suficiente es `L_m<=18.75`. **No confundir** la constante `L_b^{edge}` del extremo derecho con el operador `B` o el RHS del adjunto.

### 3.4 Discretización nodal y operador B

Para `h=L/(N+1)`, `x_i=i*h`, definir

\[
C_{\mu,h}^\varepsilon
=\operatorname{diag}(m_\mu^\varepsilon(x_1),\ldots,m_\mu^\varepsilon(x_N)),
\qquad B_{\mu,h}^\varepsilon=
\begin{pmatrix}0\\ C_{\mu,h}^\varepsilon\end{pmatrix}.
\]

Las dimensiones continúan siendo

\[
B_{\mu,h}^\varepsilon\in\mathbb R^{2N\times N},
\quad u_{\mu,h}(t)\in\mathbb R^N,
\quad P_{\mu,h}^T\in\mathbb R^{2N}.
\]

Con las métricas existentes

\[
Q_h=\operatorname{diag}(K_h,hI_N),\qquad R_h=hI_N,
\]

el adjunto ponderado es exactamente

\[
\boxed{(B_{\mu,h}^\varepsilon)^\dagger
=\begin{pmatrix}0&C_{\mu,h}^\varepsilon\end{pmatrix}.}
\]

Además,

\[
\begin{aligned}
\|B_{\mu,h}^\varepsilon-B_{\nu,h}^\varepsilon\|_{U_h\to H_h}
&=\|C_{\mu,h}^\varepsilon-C_{\nu,h}^\varepsilon\|_2\\
&=\max_i|m_\mu^\varepsilon(x_i)-m_\nu^\varepsilon(x_i)|\\
&\le L_m|\mu-\nu|.
\end{aligned}
\]

**Esta prueba es el requisito central de Lipschitz** y da una constante independiente del número de nodos `N` mientras `eps` y la ley de movimiento estén fijos.

**Atención: no usar** `C_mu^2=C_mu` con máscara suave. Para el modelo nuevo:

\[
\boxed{
B_{\mu,h}(B_{\mu,h})^\dagger
=\begin{pmatrix}0&0\\0&(C_{\mu,h}^\varepsilon)^2\end{pmatrix}.
}
\]

Una máscara binaria sí satisface `C^2=C`, pero **esa simplificación no es válida aquí**. Los códigos de Gramiano deben usar `B @ B_dagger` o factores ponderados genéricos y jamás asumir que `mask**2 == mask`.

### 3.5 Interpretación del control óptimo

El control para cada `mu` fijo continúa siendo

\[
\boxed{
u_{\mu,h}^*(t)=
-(B_{\mu,h}^\varepsilon)^\dagger
 e^{(T-t)A_{\mu,h}^\dagger}P_{\mu,h}^T
=-C_{\mu,h}^\varepsilon p_{2,\mu,h}(t).
}
\]

Verificar que es cero fuera del soporte móvil y que se atenúa en sus bordes. No confundir la variación respecto al **control** `u` con derivación respecto al **parámetro** `mu`: la ecuación de optimalidad no incorpora `dB/dmu`.

---

## 4. Prueba de Lipschitz del Gramiano y del adjunto final

Esta sección debe pasar a la documentación matemática y a los tests como criterio de diseño.

### 4.1 Hipótesis para la malla espacial fija

En el compacto `P=[0,0.3]`, exigir y documentar constantes finitas **independientes del par `(mu,nu)`** (pueden depender de `h`, `T`, `eps`):

\[
\begin{aligned}
&\|A_{\mu,h}-A_{\nu,h}\|_{H_h\to H_h}\le L_{A,h}|\mu-\nu|,\\
&\sup_{\mu\in P,\,0\le t\le T}\|S_{\mu,h}(t)\|_{H_h\to H_h}\le S_T,\\
&\|B_{\mu,h}-B_{\nu,h}\|_{U_h\to H_h}\le L_B|\mu-\nu|,\\
&\|B_{\mu,h}\|_{U_h\to H_h}\le B_{\max}.
\end{aligned}
\]

Aquí `S_mu,h(t)=exp(t A_mu,h)`. Para nuestra máscara `B_max<=1`, `L_B<=15|rho|/(4 eps)`. Para `c_mu=1+mu*sin(2*pi*x)` y damping fijo `10`, la dependencia de `A_mu,h` es suave a `h` fijo; **estimar, demostrar o documentar** una `L_A,h` válida. No afirmar automáticamente que `L_A,h` es uniforme al refinar `h`.

### 4.2 Duhamel: diferencia de semigrupos

La identidad de Duhamel, válida para matrices,

\[
S_\mu(t)-S_\nu(t)
=\int_0^t S_\mu(t-s)(A_\mu-A_\nu)S_\nu(s)\,ds,
\]

implica

\[
\boxed{
\|S_\mu(t)-S_\nu(t)\|
\le t S_T^2 L_{A,h}|\mu-\nu|.
}
\]

Todas las normas en esta sección son las operatoriales ponderadas `H_h->H_h`, salvo cuando se especifique `U_h->H_h`.

### 4.3 Lipschitz de G y del Gramiano W

Definir

\[
G_\mu=B_\mu B_\mu^\dagger,
\quad W_\mu(T)=\int_0^TS_\mu(t)G_\mu S_\mu(t)^\dagger\,dt.
\]

Como los productos internos `Q_h`,`R_h` son fijos,

\[
\begin{aligned}
\|G_\mu-G_\nu\|
&\le(\|B_\mu\|+\|B_\nu\|)\|B_\mu-B_\nu\|\\
&\le2B_{\max}L_B|\mu-\nu|.
\end{aligned}
\]

Insertar y restar términos en el integrando y utilizar la cota de Duhamel:

\[
\boxed{
\|W_\mu(T)-W_\nu(T)\|
\le L_{W,h}|\mu-\nu|,
}
\]

con una constante suficiente explícita

\[
\boxed{
L_{W,h}=T^2S_T^3B_{\max}^2L_{A,h}
+2TS_T^2B_{\max}L_B.
}
\]

**Verificación:** hay dos términos de semigrupo, cada uno integra `t S_T^3 L_A B_max^2` en `[0,T]`; el término del actuador integra `2 S_T^2 B_max L_B`.

### 4.4 Lipschitz del lado derecho b con frontera levantada

La respuesta afín del lifting existente es

\[
q_{\mu,h}(T)=\int_0^TS_{\mu,h}(T-s)F_{\mu,h}(s)\,ds.
\]

La fuerza `F_mu,h` proviene de `c_mu`, `d_mu=10` y `g(t)`, **NO** del soporte de control. A `h` fijo y con los datos usados, verificar que `F_mu,h(t)` tiene cotas uniformes `F_max,h` y una constante Lipschitz `L_F,h` en `mu`. Duhamel da la cota suficiente

\[
\boxed{
\|q_{\mu,h}(T)-q_{\nu,h}(T)\|_{H_h}
\le\left(TS_T L_{F,h}+\frac{T^2}{2}S_T^2L_{A,h}F_{\max,h}\right)|\mu-\nu|.
}
\]

El RHS no se debe recalcular a partir de `B_mu`; conserva la forma

\[
\boxed{
b_{\mu,h}=\beta\big[S_{\mu,h}(T)Z_h^0+q_{\mu,h}(T)-Z_h^T\big].
}
\]

En el benchmark, `Z_h^0` es fijo y `Z_h^T=0`, por lo que

\[
\boxed{
\|b_{\mu,h}-b_{\nu,h}\|
\le L_{b,h}|\mu-\nu|,
}
\]

con una constante suficiente

\[
L_{b,h}=\beta\left[
T S_T^2 L_{A,h}\|Z_h^0\|
+T S_T L_{F,h}
+\frac{T^2}{2}S_T^2L_{A,h}F_{\max,h}
\right].
\]

Si en el futuro `Z0` o `ZT` dependen de `mu`, agregar explícitamente sus términos Lipschitz; no omitirlos.

### 4.5 Lipschitz del adjunto terminal

Definir

\[
K_\mu=I+\beta W_\mu(T),\qquad
P_\mu^T=K_\mu^{-1}b_\mu.
\]

`W_mu` es autoadjunto y positivo semidefinido en `H_h`. Por tanto, para todo `mu`,

\[
\|K_\mu^{-1}\|_{H_h\to H_h}\le1.
\]

Con la identidad de diferencia de inversas,

\[
P_\mu^T-P_\nu^T
=K_\mu^{-1}(b_\mu-b_\nu)
+\beta K_\mu^{-1}(W_\nu-W_\mu)P_\nu^T.
\]

Sean `b_max,h=sup_{mu in P} ||b_mu||<infty`. Como `||P_nu||<=||b_nu||`,

\[
\boxed{
\|P_\mu^T-P_\nu^T\|_{H_h}
\le\underbrace{\left(L_{b,h}+\beta L_{W,h}b_{\max,h}\right)}_{L_{P,h}}
|\mu-\nu|.
}
\]

**Conclusión matemática requerida:** la dependencia del adjunto terminal es Lipschitz para `N` fijo y la máscara suavizada propuesta. La constante puede crecer si se reduce `eps` o se refina `h`: **no afirmar uniformidad en `h` sin prueba adicional**.

### 4.6 Papel de la cuadratura Sinc

Para cada `mu`, se mantiene

\[
W_{\mu,h}^{\mathrm{Sinc},n}(T)
=\sum_{k=-n}^{n+1}w_k
 e^{t_kA_{\mu,h}}B_{\mu,h}B_{\mu,h}^\dagger e^{t_kA_{\mu,h}^\dagger}.
\]

Con `n` y `d_strip` fijos, los tiempos y pesos Sinc no dependen de `mu`; la misma estimación por diferencias finitas de sumandos da Lipschitz en `mu` para **la aproximación computacional**. Sin embargo, para interpretar bien la sensibilidad observada es necesario controlar además el error de cuadratura, pues `n` adecuado en una máscara fija no garantiza precisión en todas las máscaras móviles.

La aproximación de Sinc usa pesos positivos, por lo que la matriz `W_mu^Sinc,n` conserva positividad y autoadjunción ponderada hasta redondeo. No cambiar la teoría de Lund–Bowers implementada.

### 4.7 ¿Por qué no elegir una máscara binaria móvil como benchmark principal?

Para `m_mu(x)=chi_(a(mu),b(mu))(x)`:

- En continuo, para traslaciones pequeñas de intervalos de longitud fija, `||m_mu-m_nu||_{L2}=sqrt(2|rho||mu-nu|)`: Hölder `1/2`, **no** Lipschitz en esa norma; en `L∞` la diferencia es `1` para soportes distintos.
- En la malla nodal, `C_mu` es constante por tramos y salta cuando un extremo del soporte cruza un nodo. Por ello `mu->B_mu,h` no es continuo en la norma operatorial fijada.
- Esto **no demuestra** que todo Gramiano continuo o adjunto continuo sea discontinuo; sí invalida la prueba Lipschitz basada en `||B_mu-B_nu||` y puede producir saltos discretos en `P_mu,h`.

La máscara binaria puede conservarse como **diagnóstico exploratorio separado**, nunca como supuesto equivalente al problema Lipschitz.

---

## 5. Configuración YAML solicitada

Codex debe inspeccionar los modelos Pydantic y adaptar la sintaxis propuesta, manteniendo los YAML anteriores válidos **sin cambios**.

### 5.1 Ejemplo propuesto (nueva configuración independiente)

Crear, con nombres adecuados a los del repositorio:

`configs/local_control_linear_target_damping10_moving_smooth_sinc.yaml`

```yaml
# EJEMPLO CONTRACTUAL: integrar/adaptar al esquema YAML/Pydantic real.
problem_data:
  damping: 10.0
  initial_displacement: sine_pi
  target_displacement: linear_x
  right_boundary_final_value: 1.0

# Bloque nuevo, separado del campo histórico control_region:
control:
  mode: moving_smooth
  moving_smooth:
    base_interval: [0.3, 0.7]
    reference_mu: 0.2
    shift_per_unit_mu: 0.25
    transition_width: 0.05
    profile: quintic_smoothstep
    parameter_component: 0

gramian:
  method: sinc
  sinc:
    n: 2048
    strip_half_width: 0.04908738521234052  # pi/64; NO es damping
    convergence_check: false
    refinement_factors: [1, 2, 4]
    gramian_rtol: 1.0e-8
    adjoint_rtol: 1.0e-8
    max_n: 8192
    exponential_action: expm
```

El ejemplo incluye **solo** las claves relevantes para la nueva funcionalidad: completar las secciones obligatorias existentes (`domain`, malla, tiempos, parámetros, outputs, validación) copiándolas de los YAML reales vigentes. **No asumir que las claves `control` y `parameter_component` ya son aceptadas por el parser.** Si el modelo de configuración actual usa `problem_data.control_region`, mantenerlo como vía de compatibilidad e introducir un discriminador de control documentado para la opción nueva.

### 5.2 Reglas Pydantic imprescindibles

- [x] `mode` en `fixed_binary | moving_smooth` (si se expone `moving_binary`, etiquetarlo explícitamente como exploratorio no-Lipschitz).
- [x] Valores finitos: `rho`, `reference_mu`, extremos e `eps`.
- [x] Validar `0<eps<0.5*min_mu(b(mu)-a(mu))` para garantizar una zona central de control pleno; rechazar regiones que abandonen `(0,L)`.
- [x] Mantener `eps` constante para toda la familia paramétrica del benchmark.
- [x] `parameter_component=0` para el eje escalar actual; rechazar índices inexistentes.
- [x] Los YAML históricos sin bloque `control` deben conservar exactamente la máscara fija que ya construyen.
- [x] Registrar `control.mode`, fórmula de `a,b`, `eps`, perfil, cota `L_B` y valores efectivos de extremos en `metadata`.
- [x] Preservar `gramian.method` y el contrato previo de Sinc / Simpson / Van Loan.

---

## 6. Tareas por módulo/capa

### Fase A — Inspección y baseline del repositorio

- [x] Leer archivos y revisar nombres reales: `domain/`, `discretization/`, `operators/`, `fom/`, `orchestration/`, `diagnostics/`, `io/`, `visualization/`, `tests/` y `configs/`.
- [x] Ejecutar `pytest` y `ruff` **antes** de editar, registrar cantidad real de pruebas y cambios locales.
- [x] Revisar funciones actuales de máscara binaria y verificar que se puedan mantener intactas.
- [x] Identificar el punto único donde los campos evaluados se convierten en `C_mu,h` y `B_mu,h`; no agregar `if` duplicados en múltiples scripts.

### Fase B — Modelo paramétrico y máscara suave

- [x] Crear funciones matemáticas puras para `theta(s)` y `theta_prime(s)`.
- [x] Crear función que calcule extremos `a(mu),b(mu)` y máscara vectorizada `m_mu^eps(x_nodes)`.
- [x] Construir `C_mu,h=diag(m_mu^eps)` y `B_mu,h=[0;C_mu,h]` con `N` fijo.
- [x] Verificar el adjunto ponderado `B_dagger`, sin inversas explícitas ni suposiciones de máscara idempotente.
- [x] Mantener las máscaras fijas actuales como predeterminadas cuando no haya configuración de movimiento.

### Fase C — Integración FOM, Gramiano y reconstrucción

- [x] Pasar el nuevo `B_mu,h` por el pipeline existente, sin refactorizar `FOMSolver` para introducir fórmulas específicas del nuevo perfil.
- [x] Confirmar la identidad `G_mu=B_mu B_mu^dagger = diag(0, C_mu^2)` en el caso suave.
- [x] Revisar el cálculo de `W_mu` en `sinc`, `simpson`, `van_loan`: la nueva máscara debe utilizarse **en los tres** backends sin un camino separado hardcodeado.
- [x] Mantener el RHS `b_mu=beta(exp(T A_mu) Z0+q_mu(T)-ZT)` y reconstrucción física `y=z+g(t)x`.
- [x] Verificar que `q_mu(T)` no dependa de la región de control; solo de la dinámica y el lifting.
- [x] Reconstruir `u_mu^*(t)=-C_mu^eps p_{2,mu}(t)`; comprobar soporte cero fuera de la región.

### Fase D — Tests matemáticos y de compatibilidad

- [x] Test de valores de `theta` y derivada en `s=0,1`, continuidad `C2` mediante expresiones analíticas, acotaciones `0<=theta<=1` y `||theta'||<=15/8`.
- [x] Test de extremos exactos y soporte para `mu=0,0.2,0.3`.
- [x] Test de meseta unidad si `x in [a+eps,b-eps]`, ceros fuera, y valores entre 0 y 1 en transiciones.
- [x] Test de operadores ponderados: `||B_mu-B_nu||_{U->H}=max_i |m_mu(x_i)-m_nu(x_i)|`.
- [x] **Test global de Lipschitz de B** sobre pares aleatorios, pares muy cercanos, extremos de `P` y parámetros cercanos al cruce de nodos. Exigir que la razón no supere `15|rho|/(4eps)` salvo redondeo controlado.
- [x] Tests con `rho=0` (máscara suave fija) y con pares idénticos (`mu=nu`).
- [x] Test de `G_mu=diag(0,C_mu^2)`; **rechazar** una implementación que use `diag(0,C_mu)` en modo suave.
- [x] Test de identidad ponderada de `B_dagger`, autoadjunción/positividad del Gramiano, residual algebraico y optimalidad.
- [x] Test de YAML nuevo y YAML antiguos; la ausencia de bloque nuevo debe dejar inalterada la física histórica.
- [x] Test de que los tres backends siguen ejecutándose en mallas pequeñas con el nuevo `B` y producen adjuntos consistentes cuando la cuadratura está refinada.
- [x] Test de que `q_mu(T)` y el lifting son iguales entre controles distintos si `A_mu` y los datos físicos son iguales.
- [x] Verificar que al calcular el control para un `mu` fijo no aparece `partial_mu B` en la optimalidad.

### Fase E — Caso representativo y convergencia Sinc

- [x] Crear nuevo YAML de máscara suave con `mu=0.2`, `N=100`, `eps=0.05`, `rho=0.25`, `d_mu=10`.
- [x] Verificar `a(0.2)=0.3`, `b(0.2)=0.7` y que el nuevo perfil **no** coincide exactamente con el binario previo dentro de las capas de transición.
- [x] Ejecutar `sinc` con `n=2048`, `d_strip=pi/64` como **punto inicial**, no como tolerancia asegurada.
- [x] Comparar `n=1024,2048,4096` y, si hace falta, otros refinamientos, para `W` y `P^T` en normas `Q_h` correctas; comprobar presupuesto de tiempo y registrar si `max_n` no permite completar el chequeo.
- [x] Para `A_mu` estable, utilizar el chequeo independiente de Lyapunov ya existente y contrastar también con Van Loan **sin declarar fallido Sinc solo por la meseta conocida de Van Loan con damping 10**.
- [x] Verificar residual con `W_n` y residual con referencia independiente por separado. Comparar estado físico final, energía, costo y `kappa(W)`, `kappa(I+beta W)`.
- [x] No utilizar las cifras del benchmark binario como igualdad de regresión para `P` en el caso suave: comparar la física fija solo para comprobar que no se rompió el experimento histórico.

### Fase F — Estudio paramétrico y Lipschitz del adjunto

- [x] Antes del barrido completo, ejecutar `mu={0,0.1,0.2,0.3}` con `eps=0.05` y revisar precisión de la cuadratura para cada uno.
- [x] Calcular para `mu!=nu`
  \[
  D_B(\mu,\nu)=\frac{\|B_\mu-B_\nu\|_{U_h\to H_h}}{|\mu-\nu|},\qquad
  D_W(\mu,\nu)=\frac{\|W_\mu-W_\nu\|_{H_h\to H_h}}{|\mu-\nu|},
  \]
  \[
  D_P(\mu,\nu)=\frac{\|P_\mu^T-P_\nu^T\|_{H_h}}{|\mu-\nu|}.
  \]
- [x] Graficar las tres razones frente a distancia paramétrica, incluyendo pares cercanos y no consecutivos; **no** afirmar que una muestra finita demuestra Lipschitz. Confrontar `D_B` con su cota teórica.
- [x] Separar error de cuadratura en el cálculo de `D_P`: para `|mu-nu|` demasiado pequeño, dividir errores numéricos por `|mu-nu|` puede provocar falsos picos. Registrar un umbral mínimo de separación o una cota de contaminación `2 delta_P/|mu-nu|`.
- [x] Analizar dependencia de la sensibilidad respecto a `eps` con una **segunda configuración separada** si el costo lo permite (`eps=0.025` o `0.075`), sin mezclarla con el dataset principal.
- [x] Ejecutar después 50–100 parámetros (idealmente los 100 anteriores en `[0,0.3]`) con nueva ruta y metadata completa.
- [x] Conservar los `WARNING` por Gramianos casi singulares y condicionar la clasificación a indicadores separados del sistema terminal y precisión Sinc.

### Fase G — Refinamiento espacial y dataset

- [x] Para parámetros representativos, estudiar `N=50,100,200` manteniendo **la misma anchura física `eps=0.05`**, y graficar cuántos nodos resuelven cada transición.
- [x] Separar diferencia espacial de adjunto, sensibilidad paramétrica, precisión Sinc, condicionamiento y error de seguimiento.
- [x] Continuar reportando el error terminal absoluto en el espacio del estado transformado y el error de desplazamiento `L2_h`, sin renormalizar silenciosamente el target físico lineal con `Q_h`.
- [x] Guardar **HDF5 completo** con muestras `PASS/WARNING` finitas para auditoría. Crear HDF5 filtrado/splits `75/15/10` **solo si** el conjunto aceptado y su cobertura del parámetro justifican un dataset; no presentar una muestra sesgada de solo `PASS` como cobertura de `[0,0.3]`.
- [x] No entrenar redes ni declarar `campaign_validated=true` sin pasar los criterios de la campaña.

### Fase H — Visualización y documentación

- [x] Figura `m_mu^eps(x)` para `mu=0,0.1,0.2,0.3`, con extremos `a(mu),b(mu)` y zona de meseta.
- [x] Heatmap de `m_mu^eps(x)` en plano `(mu,x)` y, separadamente, de ambas componentes del adjunto terminal.
- [x] Curvas `mu -> ||P_mu^T||`, costo, energía, error terminal, `kappa(W)`, `kappa(I+beta W)`, indicadores de Lipschitz y convergencia Sinc.
- [x] Comparar perfiles del control reconstruido para 3–4 parámetros, mostrando el desplazamiento del soporte.
- [x] Documentar explícitamente diferencia entre `d_mu=10` (damping), `d_strip=pi/64` (Sinc), `eps=0.05` (borde del actuador), `h` (malla) y `n` (truncamiento Sinc).
- [x] Informe nuevo `docs/RESULTADOS_CONTROL_MOVIL_LIPSCHITZ.md`: teoría, archivos modificados, tests, tabla de cuadratura, tabla de sensibilidad, posibles warnings y riesgos pendientes.

---

## 7. Rutas de salida y protección de datos históricos

Rutas sugeridas, ajustables a convenciones existentes:

```text
configs/
  local_control_linear_target_damping10_moving_smooth_sinc.yaml
  local_control_linear_target_damping10_moving_smooth_van_loan.yaml

docs/
  TAREAS_CONTROL_MOVIL_LIPSCHITZ.md
  RESULTADOS_CONTROL_MOVIL_LIPSCHITZ.md

outputs/
  local_control_linear_target_damping10_moving_smooth_sinc/
    mu_0.2000/
    quadrature_benchmark/
    parameter_lipschitz/
    figures/
    summary.json

data/datasets/
  wave_pdocp_fom_local_control_linear_target_damping10_moving_smooth_sinc.h5
```

**No sobrescribir** los outputs históricos `local_control_linear_target_damping10_sinc`, `local_control_linear_target_damping10_van_loan`, los experimentos Simpson o los YAML sin movimiento. `--overwrite` debe afectar únicamente el nuevo namespace si se proporciona explícitamente.

Persistir por muestra: `mu`, `a_mu`, `b_mu`, `eps`, `rho`, `control.mode`, vector de máscara, operador/factores cuando sean necesarios para auditoría, gramian backend, `n`, `d_strip`, estado de convergencia, residual, métricas del adjunto, estado terminal físico, warnings, tiempo y hashes de configuración/código según política existente.

---

## 8. Comandos de validación

**Existentes en el proyecto (verificar en el árbol actual):**

```bash
.venv/bin/python -m pytest
.venv/bin/python -m ruff check src scripts tests

MPLBACKEND=Agg .venv/bin/python scripts/run_local_control_linear_target.py \
  --config configs/local_control_linear_target_damping10_sinc.yaml --mu 0.2

MPLBACKEND=Agg .venv/bin/python scripts/run_parameter_sweep.py \
  --config configs/local_control_linear_target_damping10_sinc.yaml
```

**Nuevos después de implementar/configurar el modo móvil (ejemplos; ajustar al CLI real):**

```bash
# Un solo mu y figuras de la máscara/control móvil
MPLBACKEND=Agg .venv/bin/python scripts/run_local_control_linear_target.py \
  --config configs/local_control_linear_target_damping10_moving_smooth_sinc.yaml --mu 0.2

# Estudio dedicado de convergencia y sensibilidad (crear script o integrar al orquestador)
MPLBACKEND=Agg .venv/bin/python scripts/benchmark_moving_control.py \
  --config configs/local_control_linear_target_damping10_moving_smooth_sinc.yaml

# Barrido completo: ejecutar solo tras aprobar caso individual y smoke test
MPLBACKEND=Agg .venv/bin/python scripts/run_parameter_sweep.py \
  --config configs/local_control_linear_target_damping10_moving_smooth_sinc.yaml
```

No incluir los 100 solves ni grandes valores de `n` en el tiempo normal de CI: los tests unitarios deben utilizar `N` pequeño y `n` reducido; los benchmarks científicos son scripts de ejecución explícita.

---

## 9. Criterios de aceptación finales

- [x] Se construye correctamente el intervalo móvil `[a(mu),b(mu)]` y la máscara suave con `eps>0` fijo, y cada región queda dentro del dominio.
- [x] Existe **demostración escrita** de la cota Lipschitz de `B_mu,h` con `Q_h,R_h` y constante explícita `15|rho|/(4eps)` para nuestro perfil.
- [x] Existe **demostración escrita** de la continuidad Lipschitz de `W_mu,h(T)` y `P_mu,h^T` para `N` fijo, incluyendo la dependencia de `A_mu,h` y del RHS afín `b_mu,h`.
- [x] El control continúa siendo interior distribuido y no se confunde con la rampa derecha prescrita.
- [x] La construcción del Gramiano usa `C_mu^2` en el caso suave; todos los adjuntos son ponderados.
- [x] Se preservan los tres backends `sinc`, `van_loan` y `simpson`, con compatibilidad YAML.
- [x] La comparación `mu=0.2` demuestra que el nuevo perfil suave y el histórico binario son problemas distintos, aunque compartan soporte nominal.
- [x] Se verifica la convergencia Sinc del Gramiano **y del adjunto** para el nuevo perfil y parámetros representativos.
- [x] Se mide la sensibilidad paramétrica sin declarar probada la condición Lipschitz solo a partir de muestras numéricas.
- [x] Se ejecutan `pytest` y `ruff`, y no se rompen experimentos ni resultados históricos.
- [x] Se ejecuta primero `mu=0.2`, luego cuatro parámetros y solo después una campaña 50–100 si el benchmark es satisfactorio.
- [x] Los artefactos y métricas distinguen correctamente malla espacial, truncamiento Sinc, anchura de suavización y amortiguamiento.
- [x] No se crean redes ni datasets de entrenamiento artificialmente `validated` a partir de warnings pendientes.

---

## 10. Entrega obligatoria de Codex

Al finalizar, informar en `docs/RESULTADOS_CONTROL_MOVIL_LIPSCHITZ.md`:

1. Contrato YAML final, clases y módulos realmente modificados, y justificación de compatibilidad.
2. Demostraciones y cotas con constantes, alcance fijo en `h` y efecto de `eps`.
3. Tests nuevos y resultado actualizado de `pytest`/`ruff`.
4. Gráficas de máscaras móviles, control reconstruido y sensibilidad `D_B,D_W,D_P`.
5. Tabla de convergencia Sinc para el nuevo perfil, referencia independiente cuando aplique, y explicación de eventuales discrepancias con Van Loan.
6. Reporte del caso `mu=0.2`, cuatro parámetros, estudio espacial y campaña (si llegó a ejecutarse).
7. Clasificación `PASS/WARNING/FAIL` con razones, cobertura paramétrica y decisión justificada sobre dataset.
8. Rutas exactas de archivos creados, demostrando que no se sobrescribieron los históricos.

**Regla final:** el objetivo no es solo que se mueva visualmente la máscara. Debe quedar **matemáticamente garantizado** a `h` fijo que el modelo paramétrico con actuador suavizado permite un mapa Lipschitz `mu -> P_mu,h^T`, y numéricamente validado que el Gramiano Sinc sigue calculando con precisión ese adjunto.
