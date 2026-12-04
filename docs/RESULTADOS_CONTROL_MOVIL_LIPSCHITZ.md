# Control interior móvil suave: implementación y resultados

Hito del 11 de noviembre de 2026. Implementación de
[TAREAS_CONTROL_MOVIL_LIPSCHITZ.md](TAREAS_CONTROL_MOVIL_LIPSCHITZ.md).

Se implementó la máscara móvil y se demostraron cotas Lipschitz para B, W y
P a malla fija. Se ejecutaron caso individual, cuatro parámetros, 100 casos,
auditoría independiente, nueve casos espaciales y una segunda anchura.
**185 pruebas pasan; la campaña conserva 100 WARNING y 0 FAIL.** No se creó
dataset de entrenamiento. En N=200, mu=.3, fue necesario aumentar n a 4096
para controlar también el error de W.

## 1. Problema y contrato implementado

Se conserva el FOM semidiscreto espacial y continuo en tiempo, con `L=1`,
`T=2`, `beta=100`, `c_mu=1+mu*sin(2*pi*x)`, damping físico constante 10,
estado inicial `(sin(pi*x),0)`, target físico `(x,0)` y frontera derecha
prescrita `g(t)=3(t/T)^2-2(t/T)^3`. El control sigue siendo una fuente
interior; la rampa es un dato de frontera. Para cada solve la posición del
actuador es constante en tiempo. El parámetro cambia entre solves.

El YAML principal nuevo es
[local_control_linear_target_damping10_moving_smooth_sinc.yaml](../configs/local_control_linear_target_damping10_moving_smooth_sinc.yaml).
Tiene una configuración hermana Van Loan y una configuración separada
`moving_smooth_eps025_sinc` para el segundo ancho de transición.

```yaml
control:
  mode: moving_smooth
  moving_smooth:
    base_interval: [0.3, 0.7]
    reference_mu: 0.2
    shift_per_unit_mu: 0.25
    transition_width: 0.05
    profile: quintic_smoothstep
    parameter_component: 0
problem_data:
  damping: 10.0
  initial_displacement: sine_pi
  target_displacement: linear_x
  right_boundary_final_value: 1.0
gramian:
  method: sinc
  sinc:
    n: 2048
    strip_half_width: 0.04908738521234052  # pi/64
    max_n: 8192
    convergence_check: false
dataset:
  acceptance_policy: parameter_coverage
```

El YAML completo contiene las tolerancias, el dominio, muestreo y rutas.
`convergence_check: false` conserva el estado interno `not_checked`; los
estudios externos de cuadratura se guardan con sus propios criterios.
No se convierte ese campo artificialmente a `converged`.

Sin bloque `control`, se conserva `fixed_binary` y la construcción histórica
de `problem_data.control_region`, incluidos sus extremos abiertos y tolerancia
de redondeo. En modo móvil, `base_interval` define el intervalo de referencia;
el campo histórico `control_region` no determina la máscara. Pydantic rechaza
modos/perfiles desconocidos, valores no finitos, índices distintos de cero,
`eps<=0`, `eps>=(b-a)/2` y soportes que toquen o abandonen `(0,L)` en algún
extremo del intervalo paramétrico. La comprobación de ambos extremos es
suficiente para la ley afín, también con `rho<0`.

| Símbolo/configuración | Significado | Valor principal |
|---|---|---:|
| `problem_data.damping` | Amortiguamiento físico | 10 |
| `strip_half_width` | Semiancho usado por Sinc | pi/64 |
| `transition_width`, eps | Ancho físico de cada borde del actuador | 0.05 |
| h | Espaciado espacial `L/(N+1)` | 1/101 |
| n | Truncamiento de la suma Sinc | 2048 |
| `2n+2` | Número solicitado de nodos de cuadratura | 4098 |
| rho | Desplazamiento del soporte por unidad de mu | 0.25 |

## 2. Demostración de Lipschitz de B

Definimos la transición con extensiones constantes fuera de `[0,1]`:

\[
\theta(s)=6s^5-15s^4+10s^3\quad(0<s<1),\qquad
\theta'(s)=30s^2(1-s)^2,\quad
\theta''(s)=60s(1-s)(1-2s).
\]

Las derivadas primera y segunda valen cero en ambos empalmes. Así,
`theta` es C2, toma valores en `[0,1]` y `sup|theta'|=15/8`, alcanzado en
`s=1/2`. El código evalúa el polinomio usando su simetría alrededor de 1/2
para evitar cancelación y pequeños valores mayores que uno cerca de la meseta.

\[
a(\mu)=0.3+0.25(\mu-0.2),\quad
b(\mu)=0.7+0.25(\mu-0.2),\quad
m_\mu(x)=\theta((x-a(\mu))/\varepsilon)
          \theta((b(\mu)-x)/\varepsilon).
\]

La máscara vale cero fuera de `(a,b)` y en sus extremos, y uno en
`[a+eps,b-eps]`. Sean `alpha_mu` y `gamma_mu` sus dos factores. Al estar
ambos acotados por uno,

\[
|m_\mu-m_\nu|\le|\alpha_\mu-\alpha_\nu|
                       +|\gamma_\mu-\gamma_\nu|
\le\frac{15}{8\varepsilon}
       (|a(\mu)-a(\nu)|+|b(\mu)-b(\nu)|).
\]

Como ambos extremos son Lipschitz con constante `|rho|`, obtenemos la cota
suficiente, sin afirmar que sea óptima,

\[
\boxed{\|m_\mu-m_\nu\|_\infty
\le L_B|\mu-\nu|,\qquad L_B=\frac{15|\rho|}{4\varepsilon}=18.75.}
\]

El espacio de control es siempre `U_h=R^N`, con `R_h=hI`. Para
`C_mu=diag(m_mu(x_i))`, `B_mu=[0;C_mu]`, `Q_h=diag(K_h,hI)`:

\[
B_\mu^\dagger=R_h^{-1}B_\mu^TQ_h=[0,C_\mu],\qquad
B_\mu B_\mu^\dagger=\operatorname{diag}(0,C_\mu^2).
\]

El cociente de normas al aplicar `B_mu-B_nu` a un control es el de una
matriz diagonal en la métrica `hI`; por ello

\[
\boxed{\|B_\mu-B_\nu\|_{U_h\to H_h}
=\max_i|m_\mu(x_i)-m_\nu(x_i)|\le L_B|\mu-\nu|.}
\]

Esta constante es independiente de N cuando eps y la ley de movimiento
permanecen fijos. Se tiene además `||B_mu||<=1`. Los Gramianos existentes
usan productos/factores genéricos: no simplifican `C_mu^2` a `C_mu`.

Para cada mu fijo, la optimalidad respecto a u da
`u*(t)=-B_mu^dagger exp((T-t)A_mu^dagger)P_mu^T=-C_mu p_2(t)`.
No aparece una derivada de B respecto a mu en esa ecuación.

## 3. Cotas para A, semigrupo y forzamiento de frontera

Todas las normas siguientes son ponderadas por Q/R. La prueba es para una
malla fija. Definimos `alpha=max|mu|=0.3`, `c_min=1-alpha`, `c_max=1+alpha`.
Sea D la matriz de diferencias de nodos incluyendo los dos extremos
homogéneos, sin dividir por h. El operador conservativo y la rigidez son

\[
L_\mu=-h^{-2}D^T\operatorname{diag}(c_{\mu,1/2}^2)D,
\qquad K_h=h^{-1}D^TD.
\]

`||D||_2<=2` y `||D K_h^{-1/2}||_2=sqrt(h)`. Como
`sup|partial_mu c_mu^2|<=2*c_max`, el único bloque variable de A satisface

\[
\|A_\mu-A_\nu\|_{H_h\to H_h}
\le\boxed{L_{A,h}|\mu-\nu|,\quad L_{A,h}=4c_{max}/h.}
\]

En la energía `H_mu=diag(-h L_mu,hI)`, la dinámica homogénea es disipativa
porque el damping es 10. Además,
`c_min^2 Q_h <= H_mu <= c_max^2 Q_h`, puesto que `c_min<=1<=c_max`.
Esto proporciona la cota válida para todos los tiempos

\[
\boxed{\|S_\mu(t)\|_{H_h\to H_h}\le S_T=c_{max}/c_{min}=13/7.}
\]

Para la elevación `psi_i=x_i/L`, la aceleración forzada es

\[
f_\mu(t)=-g''(t)\psi-10g'(t)\psi
  +g(t)\frac{c_\mu^2(x_i+h/2)-c_\mu^2(x_i-h/2)}{hL}.
\]

Este cociente incluye la carga del extremo derecho. No depende de B.
Para la rampa de amplitud `b_boundary`,
`|g|<=|b_boundary|`, `|g'|<=1.5|b_boundary|/T`,
`|g''|<=6|b_boundary|/T^2`. Por el teorema del valor medio,

\[
|\partial_x c_\mu^2|\le4\pi c_{max}\alpha/L,
\quad |\partial_x\partial_\mu c_\mu^2|
\le4\pi(1+2\alpha)/L.
\]

Como `sqrt(hN)<=sqrt(L)`, para `F_mu=(0,f_mu)` sirven las cotas explícitas

\[
F_{max,h}=|b_{boundary}|\sqrt L
\left(\frac6{T^2}+\frac{15}{T}
                 +\frac{4\pi c_{max}\alpha}{L^2}\right),\qquad
L_{F,h}=|b_{boundary}|\sqrt L\frac{4\pi(1+2\alpha)}{L^2}.
\]

La expresión del término de damping se generaliza en el helper a
`1.5*damping/T` para cualquier constante fija no negativa. Estas cotas se
refieren a esta familia de velocidad y a esta elevación, con datos iniciales
y target transformado independientes de mu.

## 4. Demostración de Lipschitz de W y P

La identidad matricial de Duhamel implica

\[
S_\mu(t)-S_\nu(t)=\int_0^tS_\mu(t-s)(A_\mu-A_\nu)S_\nu(s)\,ds,
\quad\|S_\mu(t)-S_\nu(t)\|\le tS_T^2L_{A,h}|\mu-\nu|.
\]

Con `G_mu=B_mu B_mu^dagger`,
`||G_mu-G_nu||<=2 B_max L_B |mu-nu|` y `B_max=1`.
Insertando y restando productos en `S_mu G_mu S_mu^dagger`, los dos términos
de diferencia de semigrupos contribuyen cada uno
`t*S_T^3*B_max^2*L_A,h`; el cambio de G contribuye
`2*S_T^2*B_max*L_B`. Al integrar,

\[
\boxed{\|W_\mu(T)-W_\nu(T)\|\le L_{W,h}|\mu-\nu|,\quad
L_{W,h}=T^2S_T^3B_{max}^2L_{A,h}+2TS_T^2B_{max}L_B.}
\]

Para `q_mu(T)=integral_0^T S_mu(T-s)F_mu(s) ds`, el cambio de fuerza y el
del semigrupo proporcionan

\[
L_{q,h}=TS_TL_{F,h}+\frac{T^2}{2}S_T^2L_{A,h}F_{max,h}.
\]

El RHS existente sigue siendo `b_mu=beta*(S_mu(T)Z0+q_mu(T)-ZT)`, con
`ZT=0` en este benchmark. En consecuencia son suficientes

\[
L_{b,h}=\beta\left(TS_T^2L_{A,h}\|Z^0\|+L_{q,h}\right),\qquad
b_{max,h}=\beta\left(S_T\|Z^0\|+TS_TF_{max,h}+\|Z^T\|\right).
\]

W es positivo semidefinido y autoadjunto en H_h; por ello
`||(I+beta W_mu)^(-1)||<=1` y `||P_mu^T||<=||b_mu||`.
Restando ambos sistemas terminales,

\[
P_\mu^T-P_\nu^T=(I+\beta W_\mu)^{-1}
\left[b_\mu-b_\nu+\beta(W_\nu-W_\mu)P_\nu^T\right].
\]

Se obtiene la conclusión requerida:

\[
\boxed{\|P_\mu^T-P_\nu^T\|_{H_h}
\le L_{P,h}|\mu-\nu|,\quad
L_{P,h}=L_{b,h}+\beta L_{W,h}b_{max,h}.}
\]

Las inversas se usan aquí como notación de la demostración; el código utiliza
sistemas lineales. Las cotas no requieren invertir W. Pueden ser muy
conservadoras y crecer con `1/h` o `1/eps`; no demuestran uniformidad de P
al refinar malla. Si Z0 o ZT dependieran de mu habría que añadir sus términos.

Para `N=100`, las cotas evaluadas son `L_A,h=525.2`, `S_T=1.85714`,
`L_B=18.75`, `F_max,h=13.9009`, `L_F,h=20.1062`,
`L_q,h=50434.9`, `L_W,h=13714.8`, `L_b,h=5.84824e6`,
`b_max,h=5575.72`, `L_P,h=7.65285e9`.
Son cotas analíticas suficientes, distintas de las sensibilidades observadas.

Para Sinc con n y banda fijos, nodos y pesos no dependen de mu. La suma finita
positiva es Lipschitz con constante suficiente

\[
L_{W,h}^{n}=\sum_k w_k
\left(2t_k S_T^3B_{max}^2L_{A,h}+2S_T^2B_{max}L_B\right).
\]

Conserva positividad y autoadjunción hasta redondeo; se aplica la misma prueba
del sistema terminal con esta constante. Esta regularidad de la aproximación
no sustituye el control del error de cuadratura frente al Gramiano integral.

La característica binaria móvil tiene, para traslaciones pequeñas,
`||chi_mu-chi_nu||_L2=sqrt(2|rho||mu-nu|)` y diferencia L-infinito igual a
uno cuando los soportes difieren. En nodos salta al cruzar un extremo. Por eso
no cumple la hipótesis de B usada arriba. Esto no demuestra discontinuidad
de todo Gramiano o adjunto del problema continuo.

## 5. Arquitectura, pruebas y compatibilidad

| Archivo/capa | Cambio |
|---|---|
| `domain/control.py` | Funciones puras de theta y derivadas; ley afín, máscara y cota de B. |
| `domain/parameters.py`, `parameterization.py` | Máscara opcional y familia móvil; vía binaria histórica preservada. |
| `io/config.py` | Bloque discriminado y validación del soporte sobre todo el intervalo. |
| `diagnostics/control_lipschitz.py` | Cotas teóricas, razones de pares, nodos de transición y auditoría de P. |
| `orchestration/parameter_sweep.py` | Coordenadas/proveniencia por muestra y decisión de dataset. |
| `orchestration/moving_control_benchmark.py` | Coordina convergencia, cuatro mu, sensibilidad y mallas. |
| `io/metrics_io.py`, `data/generator.py`, `data/schema.py` | Fórmulas, cota, geometría y campos HDF5/CSV. |
| `io/dataset_io.py` | Criterio de cobertura antes de crear filtrado/splits. |
| `visualization/moving_control_plots.py` | Máscaras, soporte de controles, convergencia y sensibilidad. |
| Figuras locales/paramétricas | Soporte nodal con máscara positiva; no se sombrea un soporte común si cambia entre muestras. |
| `orchestration/sinc_benchmark.py` | Rechaza comparar YAML con controles distintos como si tuvieran la misma física. |
| Scripts nuevos | `benchmark_moving_control.py`, `audit_moving_control_campaign.py`. |

El solver, la semidiscretización conservativa, adjuntos, lifting y fórmulas
de los tres backends no necesitaron un camino especial para la máscara.
La reconstrucción existente ya multiplica por B-dagger y atenúa sus bordes.

Baseline: **161 pruebas**, Ruff limpio; árbol con modificaciones locales y
resultados anteriores sin commit. Después: **185 pruebas**, Ruff limpio.
Los 24 casos nuevos cubren C2/derivadas/cotas, soporte y meseta, pares aleatorios
y cercanos/cruces de nodos, rho cero, identidad de norma ponderada,
`C^2`, optimalidad, positividad/simetría, independencia de q/lifting, los tres
backends, cotas de A/W/q/b/P, YAML inválidos y compatibilidad, cobertura,
persistencia/proveniencia, auditoría y agotamiento del presupuesto Sinc.
Las pruebas usan mallas pequeñas; las campañas científicas se ejecutan aparte.

## 6. Convergencia, sensibilidad y resultados ejecutados

### Caso representativo y convergencia Sinc

Se ejecutó primero el estudio para `mu=0.2`, después los cuatro parámetros y
solo tras aprobar los criterios se inició el barrido de 100 casos. Con
`d_strip=pi/64`, `N=100` y el nuevo perfil:

| n | Nodos | Error relativo W, Lyapunov | Error relativo P, Lyapunov | Residual relativo con W propio | Residual relativo con W independiente | Tiempo solve (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 2050 | 5.652e-7 | 4.865e-8 | 9.45e-14 | 3.53e-8 | 1.629 |
| **2048** | **4098** | **3.601e-10** | **3.100e-11** | **6.23e-14** | **2.25e-11** | **3.170** |
| 4096 | 8194 | 6.713e-14 | 9.945e-14 | 1.29e-13 | 1.34e-13 | 5.786 |

El n=2048 coincide con 4096 bajo las tolerancias de W y P `1e-8`. El nivel
1024 no alcanza esa precisión. `max_n=8192` dejó presupuesto para esos
refinamientos; no fue necesario agotarlo en N=100. Lyapunov se usa como
chequeo independiente para A estable y sus residuos se guardan. No es un
cuarto backend ni una certificación rigurosa del error.

Van Loan conserva una discrepancia relativa de W de `3.880e-7` frente al
chequeo independiente para este caso. No se usa esa meseta como un fallo de
Sinc. El registro distingue la comparación con Van Loan de la aceptación
independiente. Las diferencias finas de Sinc llegan al régimen de redondeo.

| mu | a(mu) | b(mu) | Error relativo W, n=2048 | Error relativo P, n=2048 | Refinamiento 2048/4096 |
|---:|---:|---:|---:|---:|---|
| 0 | .250 | .650 | 4.835e-10 | 4.126e-11 | Aprobado |
| .1 | .275 | .675 | 4.347e-10 | 3.256e-11 | Aprobado |
| .2 | .300 | .700 | 3.601e-10 | 3.100e-11 | Aprobado |
| .3 | .325 | .725 | 2.780e-10 | 3.213e-11 | Aprobado |

Los cuatro solves base quedaron por debajo del límite configurado de 10 s.
La fase completa, incluidos controles/figuras y pares cercanos, tardó 45.50 s.
En los CSV, `qualified_with_finer_n=false` en el último nivel solo indica
que no se calculó otro nivel más fino; `independent_tolerance_passed`
informa separadamente el resultado positivo frente a Lyapunov.

En el caso individual `mu=0.2`, el residual relativo fue `5.91e-14`, la
optimalidad relativa `2.07e-13`, error terminal absoluto `0.17947508`,
error de desplazamiento L2_h `0.03779385`, energía `4.47668511` y costo
`3.84890778`, frente a `13.02552783` sin control. La condición del sistema
terminal fue `7.71410`, frente a `1.32e17` del Gramiano; el estado es WARNING
por casi singularidad/condición de W. Las diferencias de últimos dígitos
entre ejecuciones son compatibles con redondeo.

El perfil suave y el binario histórico coinciden en soporte nominal a
`mu=0.2`, pero la diferencia máxima entre máscaras nodales es `0.978598`.
La diferencia de adjuntos en H_h es `2.12561` y los costos son `3.84891`
y `3.46915`, respectivamente. Se verificó igualdad exacta de velocidad,
damping, datos iniciales/target, respuesta afín y elevación. Son dos actuadores
físicamente distintos: esas diferencias no son errores de cuadratura.
El detalle está en `quadrature_benchmark/smooth_vs_fixed_binary.json`.

### Sensibilidad paramétrica medida

Se compararon los cuatro parámetros y dos adicionales, `0.200001` y `0.2001`,
incluyendo todos los pares no consecutivos. Las matrices se comparan en
norma operatorial de H_h, los adjuntos en norma H_h y B en U_h->H_h.

| mu, nu | Distancia | D_B | D_W | D_P | Contaminación empírica de D_P |
|---|---:|---:|---:|---:|---:|
| 0, .1 | .1 | 7.92659 | .332968 | 39.78399 | 1.16e-8 |
| 0, .3 | .3 | 3.33333 | .281840 | 39.76521 | 4.20e-9 |
| .1, .3 | .2 | 4.99803 | .387714 | 41.27239 | 5.85e-9 |
| .2, .3 | .1 | 7.91281 | .546888 | 43.47377 | 1.19e-8 |
| .2, .2001 | 1e-4 | 9.28644 | .517009 | 41.80690 | 1.11e-5 |
| .2, .200001 | 1e-6 | 9.28517 | .516940 | 41.80531 | 1.11e-3 |

Todos los D_B observados están por debajo de 18.75. La muestra finita no
demuestra Lipschitz: esa conclusión procede de las secciones 2–4. Los pares
usaron separación mínima `1e-6`. La columna de contaminación es
`(delta_P(mu)+delta_P(nu))/|mu-nu|`, donde delta_P es la diferencia absoluta
con Lyapunov. Si se usara un máximo común sería `2*delta_P/distancia`.
Es un indicador empírico, no una cota rigurosa; evita interpretar falsos picos
por amplificación de errores como pérdida de regularidad.

### Campaña completa de 100 parámetros

Se completaron los 100 valores uniformes de `[0,0.3]`, con N=100 y n=2048:
**0 PASS, 100 WARNING y 0 FAIL**. Todos los avisos corresponden a
`gramian_near_singular` y `gramian_condition_number`. No se relajaron umbrales.
El barrido base no ejecuta refinamiento interno; el estudio espacial separado
se describe más adelante y no cambia silenciosamente los estados de esta tabla.

| Indicador | Resultado |
|---|---:|
| Residual algebraico relativo máximo | 3.758e-13 |
| Optimalidad relativa máxima | 1.147e-12 |
| Error terminal absoluto H_h | 0.151148–0.198113 |
| Error de desplazamiento L2_h | 0.0328224–0.0397654 |
| Norma H_h del adjunto | 15.1148–19.8113 |
| Energía del control | 2.44225–5.80744 |
| Costo óptimo | 2.36342–4.86615 |
| Reducción mínima de costo frente a control nulo | 62.6610 % |
| Máximo cond(W), coordenadas ponderadas | 4.361e19 |
| Condición del sistema terminal | 6.0000–9.69645 |
| Máxima sensibilidad local del adjunto, pares consecutivos | 45.9453 |
| Tiempo medio por solve y diagnósticos | 3.10760 s |
| Tiempo total de campaña y figuras | 312.068 s |
| `campaign_validated` | false |

W tiene direcciones débilmente controlables mientras `I+beta W` conserva
condición moderada. Un residual pequeño del sistema terminal no elimina esos
avisos ni implica seguimiento exacto con beta finito. Los pequeños autovalores
negativos del orden de `1e-17` son compatibles con redondeo y no sobrepasan
el umbral de positividad; el enorme cond(W) tampoco permite comparar con
fiabilidad sus últimos dígitos entre métodos.

Se auditó cada adjunto y estado persistido usando el Gramiano independiente
de su mismo problema, sin repetir los 100 solves Sinc:

| Chequeo de las 100 muestras | Máximo |
|---|---:|
| Error relativo del adjunto H_h frente a Lyapunov | 4.126e-11 |
| Error absoluto del adjunto H_h | 6.365e-10 |
| Residual relativo con W independiente | 3.914e-11 |
| Residual de la ecuación de Lyapunov | 1.211e-13 |
| Diferencia del estado físico final H_h | 6.366e-12 |

Todos esos chequeos pasaron. Se verificaron también campos, estados CSV/HDF5,
parámetros y proveniencia del actuador. Esta auditoría comprueba P y el estado;
no mide el error de la matriz W completa en cada uno de los 100 parámetros.
El estudio completo de matrices corresponde al caso representativo y cuatro mu.

El HDF5 completo tiene **100 snapshots**, P y estado de forma `(100,200)`,
con todos los campos y máscara móvil. No se escribió ningún HDF5 filtrado
ni splits: hay cero PASS. El resumen registra `dataset_path=null` y la razón
`insufficient_accepted_parameter_coverage`. El archivo completo es de auditoría;
su nombre histórico `validated_snapshots.h5` no declara validada la campaña.

### Segunda anchura y refinamiento espacial

Se ejecutó una segunda configuración **separada**, con eps=0.025 y los
mismos cuatro mu, dos pares cercanos y refinamientos 1024/2048/4096 del caso
representativo. Los cuatro parámetros aprobaron Lyapunov y 2048/4096.
No se mezclaron estas muestras con el archivo principal ni se ejecutó otro
barrido de 100 para ese ancho.

| Indicador, mismos 15 pares | eps=0.05 | eps=0.025 |
|---|---:|---:|
| Cota teórica L_B | 18.75 | 37.5 |
| Máximo D_B observado | 9.28645 | 14.54022 |
| Máximo D_W observado | 0.547067 | 0.657013 |
| Máximo D_P observado | 43.47627 | 42.81911 |
| D_P para .2 y .200001 | 41.80531 | 41.79693 |
| Costo para mu=.2 | 3.848908 | 3.634375 |

Reducir eps aumenta la cota suficiente de B y en estos pares incrementa
la sensibilidad observada de B/W. No duplica necesariamente D_P: la cota es
conservadora y cambia también el actuador físico, el Gramiano y el RHS
dependiente de A. Una capa más estrecha permite mayor acción cerca de los
bordes y en este caso reduce el costo. No se extrapola este resultado a
eps que tienda a cero ni a una cota uniforme de P.

El segundo estudio tardó 78.57 s. Se ejecutó parcialmente junto al estudio
espacial: sus tiempos, y algunos tiempos de mallas, incluyen competencia por
recursos. La campaña principal y su calificación se midieron previamente;
ninguna cifra se interpreta como un benchmark universal de rendimiento.

El estudio espacial cubrió `mu=0,.2,.3`, con `N=50,100,200` y eps=0.05
físico fijo. Se calcularon n=2048 y 4096 para cada caso y se compararon
W/P con Lyapunov antes de elegir la solución para comparar mallas.

| mu | Nodos transición izq./der., N=50 | N=100 | N=200 | n elegido en N=200 | Diferencia P, H_h, 50→100 | 100→200 | Diferencia P, L2_h, 50→100 | 100→200 |
|---:|---|---|---|---:|---:|---:|---:|---:|
| 0 | 3 / 3 | 5 / 5 | 10 / 10 | 2048 | .011335 | .005451 | .003810 | .000944 |
| .2 | 2 / 2 | 5 / 5 | 10 / 10 | 2048 | .028749 | .014292 | .004974 | .001339 |
| .3 | 3 / 2 | 5 / 5 | 10 / 10 | 4096 | .036391 | .018076 | .006773 | .001745 |

Las diferencias relativas de adjuntos decrecen en los tres representantes,
tanto en H_h como en L2_h. Se usa interpolación lineal entre mallas, con
extremos homogéneos en ambas componentes. No es una prueba de tasa
asintótica ni de uniformidad en h. N=50 solo tiene dos o tres nodos en cada
transición; N=100 tiene cinco y N=200 diez.

| mu, N=200 | Error relativo W con n=2048 | Error relativo W con n=4096 | Error relativo P con n elegido | Error terminal absoluto H_h | Desplazamiento L2_h |
|---|---:|---:|---:|---:|---:|
| 0 | 4.835e-10 | 1.722e-12 | 4.152e-11 | .151153 | .032823 |
| .2 | 3.521e-10 | 8.213e-13 | 3.153e-11 | .179482 | .037792 |
| .3 | **3.081e-7** | **4.167e-13** | 2.155e-12 | .198108 | .039760 |

En mu=.3, el error de P con n=2048 ya era pequeño (`3.27e-11`), pero el de
W no cumplía `1e-8`: controlar solamente P habría ocultado esa discrepancia.
Se eligió n=4096 por el chequeo independiente de ambas cantidades. En ese
último nivel no se calculó 8192; por transparencia,
`quadrature_successive_tolerance_passed=false` mientras
`quadrature_independent_tolerance_passed=true`. En los otros ocho casos se
aprobó además el refinamiento 2048/4096. No se cambió el n de la campaña
principal N=100 ni se presenta n=2048 como una elección universal.

Los nueve casos aceptados para comparación espacial tienen 1 PASS y 8 WARNING;
el único PASS es mu=0, N=50. Los WARNING del Gramiano persisten. Los solves
de N=200 tardaron aproximadamente 17.2–42.2 s, por encima del umbral operativo
de 10 s usado para N=100. El CSV conserva tiempos y clasificación numérica
por separado; el estudio no convierte una advertencia de costo en un error
matemático ni elimina los avisos del Gramiano.

El error terminal no tiene por qué decrecer estrictamente con cada malla:
hay penalización con beta finito y discretización espacial del problema
óptimo. Sus valores absolutos y el desplazamiento L2_h se reportan
separadamente de los cambios del adjunto y la sensibilidad en mu.

## 7. Persistencia y política de dataset

El archivo completo conserva los snapshots finitos y sus estados. Cada muestra
móvil añade `control_mode`, `a_mu`, `b_mu`, `eps`, `rho`, además de máscara,
mu, coeficientes, P y estado final. CSV/metadata registran método, n, banda,
tiempos, residuos y diagnósticos; el HDF5 registra hashes de fuente/configuración
y la decisión de filtrado. La máscara y coeficientes permiten reconstruir B/A.

La política nueva exige al menos 20 PASS, al menos 50% del total de campaña,
span aceptado de al menos 90% del intervalo y ningún hueco (incluidos extremos)
superior al 10% del intervalo. Son criterios explícitos de cobertura de datos,
no un teorema de validación. Para controles móviles se aplica este criterio
también si alguien solicita la política histórica por error. Los YAML antiguos
conservan su filtrado previo.

Solo si se cumple la cobertura se escribe el HDF5 filtrado y se crean splits
75/15/10. Los WARNING no se promocionan a PASS. `campaign_validated` no se
declara verdadero por aprobar cuadratura, sensibilidad o cobertura.

## 8. Reproducción

Desde la raíz, con el entorno local:

```bash
.venv/bin/python -m pytest
.venv/bin/python -m ruff check src scripts tests

MPLBACKEND=Agg .venv/bin/python scripts/benchmark_moving_control.py
MPLBACKEND=Agg .venv/bin/python scripts/run_local_control_linear_target.py \
  --config configs/local_control_linear_target_damping10_moving_smooth_sinc.yaml --mu 0.2
MPLBACKEND=Agg .venv/bin/python scripts/run_parameter_sweep.py \
  --config configs/local_control_linear_target_damping10_moving_smooth_sinc.yaml
.venv/bin/python scripts/audit_moving_control_campaign.py
MPLBACKEND=Agg .venv/bin/python scripts/benchmark_moving_control.py --phase spatial
MPLBACKEND=Agg .venv/bin/python scripts/benchmark_moving_control.py \
  --config configs/local_control_linear_target_damping10_moving_smooth_eps025_sinc.yaml
```

Repetir resultados existentes requiere `--overwrite` explícito. El benchmark
escribe en el namespace del YAML; el barrido de 100 parámetros se ejecuta
después de comprobar `full_campaign_permitted=true` en la calificación.

Las figuras de máscara, heatmap, controles de cuatro mu, razones de Lipschitz
y cuadratura están bajo `parameter_lipschitz/figures/`; la campaña añade
los mapas separados de p1/p2 y métricas bajo `figures/`; las mallas tienen
su propio `spatial_benchmark/`. Se conserva el ZIP y manifiesto del código
utilizado al generar la campaña.

## 9. Artefactos, preservación y límites restantes

Todo el nuevo experimento principal se guarda bajo
`outputs/local_control_linear_target_damping10_moving_smooth_sinc/`:

- [Resumen de campaña](../outputs/local_control_linear_target_damping10_moving_smooth_sinc/summary.json).
- [HDF5 completo de auditoría](../outputs/local_control_linear_target_damping10_moving_smooth_sinc/validated_snapshots.h5).
- [Métricas de los 100 parámetros](../outputs/metrics/fom_local_control_linear_target_damping10_moving_smooth_sinc.csv).
- [Convergencia Sinc](../outputs/local_control_linear_target_damping10_moving_smooth_sinc/quadrature_benchmark/convergence_mu_0.2000.csv).
- [Cuatro parámetros](../outputs/local_control_linear_target_damping10_moving_smooth_sinc/quadrature_benchmark/smoke_test.csv).
- [Auditoría independiente de 100 adjuntos](../outputs/local_control_linear_target_damping10_moving_smooth_sinc/quadrature_benchmark/independent_campaign_adjoint_check.json).
- [Pares y contaminación numérica](../outputs/local_control_linear_target_damping10_moving_smooth_sinc/parameter_lipschitz/pairs.csv).
- [Diferencias espaciales](../outputs/local_control_linear_target_damping10_moving_smooth_sinc/spatial_benchmark/spatial_differences.csv).
- [Cuadratura por malla](../outputs/local_control_linear_target_damping10_moving_smooth_sinc/spatial_benchmark/quadrature_by_mesh.csv).
- [Comparación de eps](../outputs/local_control_linear_target_damping10_moving_smooth_sinc/parameter_lipschitz/eps_study_comparison.csv).

Las figuras principales son
[máscaras](../outputs/local_control_linear_target_damping10_moving_smooth_sinc/parameter_lipschitz/figures/moving_masks.png),
[heatmap de máscara](../outputs/local_control_linear_target_damping10_moving_smooth_sinc/parameter_lipschitz/figures/mask_parameter_heatmap.png),
[controles reconstruidos](../outputs/local_control_linear_target_damping10_moving_smooth_sinc/parameter_lipschitz/figures/moving_controls.png),
[razones de Lipschitz](../outputs/local_control_linear_target_damping10_moving_smooth_sinc/parameter_lipschitz/figures/parameter_lipschitz_ratios.png),
[comparación de eps](../outputs/local_control_linear_target_damping10_moving_smooth_sinc/parameter_lipschitz/figures/eps_sensitivity_comparison.png),
[adjuntos p1/p2](../outputs/local_control_linear_target_damping10_moving_smooth_sinc/figures/adjoint_manifold.png),
[diagnósticos de campaña](../outputs/local_control_linear_target_damping10_moving_smooth_sinc/figures/diagnostics_vs_mu.png)
y [refinamiento espacial](../outputs/local_control_linear_target_damping10_moving_smooth_sinc/spatial_benchmark/figures/spatial_refinement.png).

La segunda anchura usa exclusivamente
`outputs/local_control_linear_target_damping10_moving_smooth_eps025_sinc/`.
El YAML hermano Van Loan se creó para reproducir la misma física; no se
ejecutó otra campaña completa de Van Loan porque el estudio ya lo contrasta
por caso con su limitación conocida. El experimento binario móvil opcional
no se ejecutó; su limitación está explicada en la demostración.

Los **163 archivos históricos** existentes antes de este hito conservan
su SHA-256, incluidas configuraciones, datos y resultados fijos Sinc,
Van Loan y Simpson. La lista y resultado están en
[historical_artifact_verification.json](../outputs/local_control_linear_target_damping10_moving_smooth_sinc/historical_artifact_verification.json).
El estado exacto de fuente/configuración al generar la campaña está en
`source_at_campaign_generation.zip` y su manifiesto JSON. El HDF5 y la
auditoría registran el mismo hash de fuente. No se hicieron commits ni se
descartaron los cambios locales anteriores.

Permanecen como límites científicos: revisar los modos poco controlables
y warnings antes de validar una campaña; estudiar más parámetros/mallas si
se busca uniformidad; y obtener cotas rigurosas del error de cuadratura si
se desea certificación. La normalización relativa del target lineal sigue
usando `||Y_T||_Q=sqrt(N)` para L=1, por lo que no se usa su porcentaje
como evidencia de convergencia espacial. Se conservaron el funcional y los
errores absolutos del estado transformado y de desplazamiento L2_h.
No se entrenaron redes ni se implementó reducción o certificación de surrogate.
