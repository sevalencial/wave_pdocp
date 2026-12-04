# Plan de trabajo: FOM con control localizado, estado inicial seno y target lineal

> **Estado actualizado:** el 13 de octubre de 2026 se añadió una frontera
> derecha con rampa suave de 0 a 1, conservando el dato inicial seno. Esta
> revisión reemplaza para la ejecución actual las condiciones homogéneas de
> frontera y los resultados numéricos de la sección 9; los resultados nuevos
> están en la sección 10.

## Propósito

Estudiar cómo responde el FOM que ya tenemos implementado al cambiar la región
de control, el estado inicial y el target. Se conserva la ecuación del
proyecto, la velocidad de onda \(c_\mu\), el amortiguamiento \(d_\mu\) y la
formulación de control distribuido. La frontera izquierda permanece en cero;
la derecha sube suavemente de cero a uno durante \([0,T]\).

Los únicos cambios de este experimento son:

1. restringir el control distribuido a \(\omega=(0.3,0.7)\);
2. usar \(y^0(x)=\sin(\pi x)\) y \(v^0(x)=0\);
3. usar el target \(y^T(x)=x\) y \(v^T(x)=0\);
4. usar \(y(0,t)=0\) y una traza derecha \(y(L,t)=g(t)\) con
   \(g(0)=0\), \(g(T)=1\) y derivada nula en ambos extremos temporales.

La rampa elegida es \(g(t)=3(t/T)^2-2(t/T)^3\). El control sigue actuando
únicamente dentro del dominio, como fuente distribuida en
\(\omega=(0.3,0.7)\), mediante \(\chi_\omega(x)u_\mu(x,t)\); la traza prescrita
no es una entrada de control.

## 1. Modelo que se conserva y datos que cambian

Se mantiene el modelo actual:

\[
\partial_{tt}y_\mu
-\partial_x\!\left(c_\mu^2(x)\,\partial_xy_\mu\right)
+d_\mu(x)\,\partial_ty_\mu
=\chi_\omega(x)u_\mu(x,t),
\qquad x\in(0,L),\ t\in(0,T),
\]

con condiciones de Dirichlet:

\[
y_\mu(0,t)=0,\qquad y_\mu(L,t)=g(t),
\qquad g(t)=3(t/T)^2-2(t/T)^3.
\]

Para compararlo directamente con la campaña paramétrica existente, se conservan
sus datos físicos y numéricos:

| Dato | Valor o definición |
|---|---|
| Dominio | \(L=1\), \(x\in(0,1)\) |
| Tiempo final | \(T=2\) |
| Malla base | \(N=100\) nodos interiores |
| Penalización terminal | \(\beta=100\) |
| Velocidad de onda | \(c_\mu(x)=1+\mu\sin(2\pi x/L)\) |
| Rango paramétrico existente | \(\mu\in[0,0.3]\), 100 valores uniformes |
| Amortiguamiento | \(d_\mu(x)=0.1+0.05\cos(2\pi x/L)\) |
| Región de control nueva | \(\omega=(0.3,0.7)\), fija para todo \(\mu\) |

El primer solve usará \(\mu=0.2\), que coincide con el caso variable de un
parámetro ya documentado. Después se usará el mismo rango \([0,0.3]\) de la
campaña. No se importarán del ejemplo del artículo sus valores \(\mu\in[3,10]\),
\(d=10\), \(T=1\), ni sus pesos \(M\) y \(R\): pertenecen a otro modelo.

Los datos nuevos serán:

\[
y_\mu(x,0)=y_\mu^0(x)=\sin(\pi x),\qquad
\partial_ty_\mu(x,0)=v_\mu^0(x)=0,
\]
\[
y_\mu^T(x)=x,\qquad v_\mu^T(x)=0.
\]

La velocidad inicial y la velocidad objetivo continúan siendo cero. La rampa
satisface \(g(0)=0\), \(g(T)=1\) y \(g'(0)=g'(T)=0\), de modo que es compatible
con el dato inicial en la frontera derecha y con la velocidad objetivo.

## 2. Discretización y ecuación de optimalidad que se preservan

Se conserva la discretización espacial existente, continua en tiempo. Para
homogeneizar la frontera se introduce \(\psi(x)=x/L\) y
\(z_\mu(x,t)=y_\mu(x,t)-g(t)\psi(x)\). Entonces \(z\) tiene condiciones
homogéneas de Dirichlet y satisface

\[
\dot Z_{\mu,h}=A_{\mu,h}Z_{\mu,h}+B_{\omega,h}u_{\mu,h}+F_{\mu,h}(t),
\]

con forzamiento de aceleración

\[
F_{\mu,h}(t)=
\begin{pmatrix}
0\\
-g''(t)\psi_h-d_{\mu,h}g'(t)\psi_h
+g(t)\,D_{\mu,h}\psi_h
\end{pmatrix},
\]

donde \(D_{\mu,h}\psi_h\) se obtiene con el stencil conservativo y los
valores de frontera de la elevación. Como \(g\) es cúbica, \(F_{\mu,h}\) es
un polinomio de grado a lo sumo tres en tiempo. Su respuesta libre
\(q_{\mu,h}(T)=\int_0^T e^{(T-s)A_{\mu,h}}F_{\mu,h}(s)\,ds\) se calcula con
una exponencial matricial aumentada; no se discretiza el tiempo.

donde \(u_{\mu,h}(t)\in\mathbb R^N\), y el operador de control usa la máscara
diagonal ya implementada:

\[
C_{\omega,h}=\operatorname{diag}(\chi_\omega(x_i)),\qquad
B_{\omega,h}=\begin{pmatrix}0\\C_{\omega,h}\end{pmatrix}.
\]

Para la región abierta solicitada, la máscara debe representar los nodos
interiores que cumplen estrictamente \(0.3<x_i<0.7\). En la parametrización
actual esto corresponde a centro \(0.5\) y longitud \(0.4\); se verificará
explícitamente la convención de los extremos en el código.

Se mantienen los productos internos \(Q_h\) y \(R_h\), los adjuntos
ponderados y el funcional actual. La ecuación terminal en coordenadas
homogéneas es

\[
\left(I+\beta W_{\mu,h}(T)\right)P_{\mu,h}^T
=\beta\left(e^{TA_{\mu,h}}Z_{\mu,h}^0+q_{\mu,h}(T)-Z_{\mu,h}^T\right),
\]

donde \(Z^0=Y^0\) porque \(g(0)=g'(0)=0\), y
\(Z^T=Y^T-(\psi_h,0)\) porque \(g(T)=1\) y \(g'(T)=0\). Para \(L=1\) y
\(y^T(x)=x\), el target transformado de desplazamiento es cero.

En este experimento cambian \(B_{\omega,h}\), los datos iniciales/target y el
forzamiento afín de la elevación; no cambia la formulación del control óptimo ni
se agrega una discretización temporal. El Gramiano no cambia por el
forzamiento, ya que depende de \(A\) y \(B\). El muestreo temporal se usa solo
para producir gráficas.

## 3. Punto matemático que debe revisarse

El target pedido es \(y^T(x)=x\), con trazas \((0,1)\). La frontera derecha
ahora llega a uno en \(T\), por lo que target y frontera son compatibles. La
elevación \(\psi=x/L\) transforma el target físico en \(Z^T=0\) para \(L=1\).
La diferencia terminal se calcula entre estados con traza homogénea, por lo
que el error de desplazamiento pertenece a \(H_0^1\) y puede medirse con la
matriz de rigidez de \(Q_h\).

Antes de interpretar el error terminal o afirmar convergencia espacial, se
deberá:

- confirmar que se mantiene exactamente el funcional actual con \(Q_h\);
- calcular y reportar además el error de desplazamiento en norma discreta
  \(L^2\), que permite observar el seguimiento del perfil interior;
- verificar que el valor final de frontera y el target coinciden en \(x=L\);
- no proyectar ni modificar silenciosamente el target \(y^T=x\).

Si se concluye que la norma terminal actual no es adecuada para este target,
esa decisión matemática se documentará antes de cambiar la métrica del
funcional. El experimento debe seguir usando el target lineal solicitado.

## 4. Fases de trabajo

### Fase A — Configurar el caso y la rampa de frontera

- Crear una configuración nueva basada en la campaña existente, con
  \(L=1\), \(T=2\), \(N=100\), \(\beta=100\) y \(\mu=0.2\) para el primer
  solve.
- Mantener las fórmulas vigentes de \(c_\mu(x)\) y \(d_\mu(x)\).
- Fijar \(\omega=(0.3,0.7)\) sin dependencia de \(\mu\).
- Definir \(y^0(x)=\sin(\pi x)\), \(v^0(x)=0\), \(y^T(x)=x\) y
  \(v^T(x)=0\).
- Prescribir \(y(0,t)=0\) y \(y(L,t)=g(t)\), con una rampa suave de 0 a 1.
- Mantener aparte la configuración anterior y sus resultados para poder
  distinguir los dos experimentos.

**Salida:** especificación reproducible del caso con target lineal y control
localizado.

### Fase B — Generalizar los datos iniciales y el target

- Extender la capa de parámetros o añadir un objeto de datos que permita
  evaluar perfiles iniciales y targets en los nodos interiores.
- Conservar los valores actuales por defecto para no alterar los experimentos
  existentes.
- Añadir el perfil seno inicial y el perfil lineal objetivo como opciones
  explícitas; no hardcodearlos dentro de `FOMSolver`.
- Validar forma, valores finitos y compatibilidad de dimensiones para los
  cuatro campos \(y^0,v^0,y^T,v^T\).

**Salida:** parametrización capaz de representar los datos del nuevo caso y
los casos existentes.

### Fase C — Localizar el control interior

- Configurar centro \(0.5\) y longitud \(0.4\) o pasar explícitamente el
  intervalo \((0.3,0.7)\).
- Comprobar visualmente y mediante una aserción que la máscara solo es activa
  en \(0.3<x_i<0.7\).
- Verificar que el control reconstruido es cero fuera de la máscara.
- Confirmar que \(B_{\omega,h}\) sigue teniendo dimensión \(2N\times N\):
  no debe convertirse en una entrada escalar de frontera.

**Salida:** FOM distribuido con soporte espacial localizado.

### Fase D — Resolver y validar un caso representativo

Ejecutar primero \(\mu=0.2\) y registrar:

- campos \(c_\mu\), \(d_\mu\) y máscara de control;
- target, estado final controlado y sus componentes;
- componentes del adjunto terminal;
- control reconstruido en espacio y tiempo;
- residual absoluto y relativo del solve terminal;
- error de optimalidad terminal;
- error terminal en la métrica actual y error de desplazamiento en \(L^2\);
- energía del control, costo óptimo y costo sin control;
- simetría ponderada, positividad y condicionamiento del Gramiano;
- espectro de \(A_{\mu,h}\) y condición de \(I+\beta W_{\mu,h}\).

Se distinguirá entre el residual algebraico (precisión con que se resuelve el
sistema) y el error de seguimiento del target (resultado del problema con
\(\beta\) finito). Se comprobará también la cuestión de compatibilidad del
target de la sección 3 antes de extraer conclusiones de la norma \(Q_h\).

**Salida:** métricas y figuras del caso \(\mu=0.2\), con interpretación de los
efectos del soporte localizado y del target lineal.

### Fase E — Explorar la familia paramétrica existente

Solo tras validar el solve representativo:

- ejecutar los mismos 100 valores de \(\mu\in[0,0.3]\) de la campaña
  existente, manteniendo ahora los datos iniciales, target y región de control
  de este plan;
- aplicar los diagnósticos individuales y estados `PASS/WARNING/FAIL` ya
  implementados;
- calcular sensibilidad entre snapshots consecutivos;
- generar curvas de métricas frente a \(\mu\) y mapas de las dos componentes
  del adjunto sobre \((\mu,x)\);
- seleccionar casos representativos por extremos, centro y diagnósticos
  relevantes.

Los resultados se guardarán en rutas nuevas. No se sobrescribirán ni mezclarán
con el HDF5, CSV, resumen o figuras de la campaña anterior, que corresponden a
estado inicial cero, target seno y control global.

**Salida:** informe paramétrico para el nuevo experimento, separado del
dataset/campaña anterior.

### Fase F — Revisar refinamiento espacial

- Comparar \(N=50,100,200\) para \(\mu=0.2\) y algunos parámetros
  representativos.
- Comparar snapshots en una malla común con la métrica apropiada y mostrar
  también error \(L^2\) y comportamiento cerca del extremo derecho.
- Separar convergencia espacial de residual algebraico.
- No interpretar una posible contribución de la incompatibilidad del target
  con \(H_0^1\) como fallo del solver sin analizar la norma usada.

**Salida:** estudio de refinamiento con límites de interpretación explícitos.

### Fase G — Reproducibilidad y documentación

- Añadir un YAML y un script de ejecución para el experimento nuevo.
- Guardar snapshots y métricas en ubicaciones distintas de las ya ocupadas por
  la campaña anterior.
- Crear figuras del target/estado final, condiciones iniciales, máscara,
  adjunto y control reconstruido.
- Actualizar el README y el contexto matemático cuando los resultados estén
  validados.

## 5. Pruebas previstas

1. La máscara representa exactamente los nodos interiores en
   \((0.3,0.7)\).
2. \(c_\mu\) y \(d_\mu\) coinciden con las fórmulas ya existentes para cada
   \(\mu\); no se modifican al cambiar el caso.
3. Los valores iniciales discretos son \(\sin(\pi x_i)\) y cero.
4. El target discreto es \(x_i\) y la velocidad objetivo es cero.
5. Las dimensiones de \(A\), \(B\), \(W\), \(P_T\) permanecen consistentes
   con control distribuido.
6. Se mantienen las identidades de dualidad ponderada, simetría ponderada del
   Gramiano y residual terminal pequeño.
7. El control reconstruido es cero fuera de \((0.3,0.7)\).
8. Se conserva \(J(u^*)\leq J(0)\) dentro de tolerancia.
9. El experimento anterior sigue reproduciendo sus resultados y sus archivos
   no se sobrescriben.
10. Las pruebas de refinamiento reportan por separado las normas \(Q_h\) y
    \(L^2\) necesarias para interpretar el target lineal.
11. La rampa tiene trazas \(g(0)=0\), \(g(T)=1\), \(g'(0)=g'(T)=0\), y la
    respuesta afín aparece tanto en el lado derecho terminal como en la
    reconstrucción del estado.

Después de implementar cambios numéricos se ejecutará `pytest`, como indican
las instrucciones del repositorio.

## 6. Criterios de aceptación

El bloque estará completo cuando:

- se mantengan la ecuación actual, \(L=1\), las fórmulas de \(c_\mu,d_\mu\),
  tiempo continuo y formulación del FOM, con la rampa derecha prescrita;
- el control distribuido actúe solo en \((0.3,0.7)\);
- el estado inicial y el target coincidan con los perfiles especificados;
- se valide primero el caso \(\mu=0.2\) y luego el rango
  \([0,0.3]\);
- el target y la frontera derecha coincidan al tiempo final mediante la
  elevación, y la respuesta afín entre a la ecuación terminal;
- se haya realizado un estudio de refinamiento con interpretación adecuada;
- las nuevas salidas sean reproducibles y estén separadas de las anteriores;
- el FOM anterior de control global permanezca disponible.

## 7. Fuera del alcance

- Convertir la traza derecha prescrita en una variable de control de frontera
  o cambiar el control distribuido a una entrada escalar.
- Cambiar las fórmulas de \(c_\mu\) o \(d_\mu\), o adoptar los coeficientes
  del ejemplo del artículo.
- Cambiar \(L\), \(T\), \(\beta\), el rango paramétrico existente o la
  discretización temporal continua.
- Implementar U-Net, FNO u otra red neuronal.
- Sobrescribir o mezclar el dataset de la primera campaña.

## 8. Orden resumido

```text
1. Fijar el nuevo benchmark con los coeficientes actuales
2. Imponer una rampa de frontera compatible con el target y derivar la elevación
3. Generalizar la entrada de perfiles iniciales y target
4. Reducir la máscara distribuida a (0.3, 0.7)
5. Validar mu = 0.2
6. Ejecutar el barrido existente mu in [0, 0.3]
7. Analizar refinamiento espacial y compatibilidad de la norma
8. Guardar figuras y resultados en rutas nuevas
9. Actualizar la documentación del proyecto
```

## 9. Resultados de la primera ejecución (frontera homogénea) — 13 de octubre de 2026

Esta fue la ejecución anterior a la decisión de conservar el seno inicial y
llevar la frontera derecha de 0 a 1. Sus métricas se conservan como historial;
no describen el benchmark actual y fueron reemplazadas en la sección 10.

Se implementó el benchmark en una configuración separada. La máscara activa
los nodos interiores estrictamente dentro de `(0.3, 0.7)`; las condiciones de
Dirichlet homogéneas, la familia `c_mu`, el damping `d_mu` y la evolución
continua en tiempo se conservaron. Se añadieron perfiles de datos iniciales y
target sin cambiar sus valores por defecto para los experimentos anteriores.

### Caso representativo `mu=0.2`

El solve terminal quedó algebraicamente bien resuelto: el residual relativo fue
`4.75e-14` y el error relativo de optimalidad `1.47e-13`. Esto mide la precisión
del solve, no la cercanía al target. El error terminal relativo en `H_h` fue
`32.03 %`; el error de desplazamiento en `L2_h` fue `0.02092` (`3.65 %`
relativo). El control redujo el costo de `4949.73` sin control a `632.71`, una
reducción de `87.22 %`, con energía `239.70`.

El Gramiano tuvo número de condición `1.35e16`, mientras que el sistema
terminal `I + beta W` tuvo condición `86.77`. El caso se clasifica `WARNING`
por la casi singularidad y condición del Gramiano, el error terminal relativo y
el resultado del refinamiento.

### Barrido paramétrico y refinamiento

Se resolvieron los 100 valores uniformes de `mu` en `[0, 0.3]`. Hubo `12 PASS`,
`88 WARNING` y `0 FAIL`; el residual relativo máximo fue `1.13e-13` y el error
relativo de optimalidad máximo `1.19e-12`. El error terminal relativo en `H_h`
varió entre `4.41 %` y `43.90 %`. El número de condición máximo del Gramiano
fue `1.64e18`; la reducción mínima del costo frente al control nulo fue
`78.62 %`. La campaña está etiquetada `campaign_validated=false`.

Se refinaron nueve parámetros, incluyendo explícitamente `mu=0.2`, con
`N=50,100,200`. Para `mu=0.2`, las diferencias relativas de adjuntos entre
mallas consecutivas fueron `1.3241` y `1.3909` en `H_h`, y `1.1009` y `1.1501`
en `L2_h`; por tanto, no decrecieron. El error de seguimiento del target en
`L2_h` sí bajó de `0.02570` a `0.02092` y `0.01709`, pero esa métrica no es una
estimación del error de discretización del FOM. El error terminal relativo en
`H_h` fue `30.57 %`, `32.03 %` y `32.45 %`, respectivamente. Así que los
resultados no justifican afirmar convergencia espacial de la solución óptima.

La diferencia entre el error relativo `H_h` (32.03 %) y `L2_h` (3.65 %) en el
caso representativo es consistente con la incompatibilidad conocida del target
lineal con el trazo homogéneo en `x=L`: al usar la matriz de rigidez de `Q_h`,
la discrepancia junto al extremo pesa fuertemente. Se mantuvo el target `x` sin
proyección y no se cambió el funcional. Las figuras del estado final permiten
inspeccionar el comportamiento cerca del extremo derecho.

### Artefactos y verificación

- Configuración y comandos: `configs/local_control_linear_target.yaml` y
  `README.md`.
- Caso `mu=0.2`: `outputs/local_control_linear_target/mu_0.2000/`.
- Barrido, resumen, snapshots y figuras:
  `outputs/local_control_linear_target/`.
- Métricas de barrido y malla:
  `outputs/metrics/fom_local_control_linear_target*.csv`.
- HDF5 de auditoría: `data/datasets/wave_pdocp_fom_local_control_linear_target.h5`.
  Contiene 12 casos `PASS` con splits `9/2/1`; como la campaña completa no está
  validada, no debe tratarse todavía como dataset de referencia para entrenar
  redes.

La persistencia del HDF5 se validó para esas 12 muestras. También se regeneraron
las gráficas desde los snapshots. La suite terminó con `71 passed` y Ruff no
reportó problemas.

### Seguimiento recomendado para la primera ejecución

1. Analizar por separado el condicionamiento del Gramiano bajo control local y
   su dependencia con `N` y `mu`.
2. Los puntos de seguimiento sobre la incompatibilidad del target con la
   frontera homogénea quedaron resueltos por la revisión documentada en la
   sección 10.
3. Volver a evaluar la condición del Gramiano y la calidad del dataset antes
   de usar estas salidas para entrenar una red neuronal.

## 10. Revisión de frontera: rampa compatible con el target — 13 de octubre de 2026

Se conservó exactamente el dato inicial \(y^0(x)=\sin(\pi x)\) y se cambió la
frontera derecha a

\[
y(0,t)=0,\qquad y(L,t)=g(t),\qquad
g(t)=3(t/T)^2-2(t/T)^3.
\]

La rampa cumple \(g(0)=0\), \(g(T)=1\), \(g'(0)=g'(T)=0\); por ello es
compatible con \(y^0(L)=0\), velocidad inicial cero y target de velocidad
cero. Para implementar Dirichlet no homogénea sin cambiar la dimensión del
FOM, se escribió \(y=z+g(t)x/L\). El forzamiento inducido en la ecuación de
\(z\) se integra exactamente en tiempo continuo con una exponencial matricial
aumentada, usando la representación polinómica de la rampa.

### Caso `mu=0.2`

El residual relativo es `6.54e-14` y el error relativo de optimalidad
`4.11e-12`. El error terminal relativo bajó a `0.351 %` en `H_h`; el error de
desplazamiento relativo en `L2_h` es `1.886 %`. El costo bajó de `240.519` sin
control a `3.752`, una reducción de `98.44 %`. El Gramiano conserva condición
`1.35e16` y el sistema terminal condición `86.77`; por ello el caso mantiene
`WARNING` únicamente por los diagnósticos de condición/casi singularidad del
Gramiano.

### Barrido actualizado y refinamiento

Se volvieron a resolver los 100 parámetros y se regeneraron las salidas. Hubo
`18 PASS`, `82 WARNING`, `0 FAIL`; el residual relativo máximo fue
`3.18e-13`, el error de optimalidad relativo máximo `1.94e-11`, y el error
terminal relativo varía entre `0.349 %` y `0.378 %`. El máximo número de
condición del Gramiano sigue siendo `1.64e18`, mientras que la reducción mínima
del costo es `98.43 %`. La campaña global sigue en `campaign_validated=false`
por los avisos del Gramiano.

La comparación de adjuntos ahora decrece en los nueve parámetros representativos
(`mesh_all_converged=true`). Para `mu=0.2`, las diferencias entre `N=50` y
`N=100`, y entre `N=100` y `N=200`, bajan de `0.0581` a `0.0249` en `H_h`, y de
`0.1357` a `0.0526` en `L2_h`. El error terminal relativo en `H_h` también baja
de `0.500 %` a `0.351 %` y `0.248 %` en esas mallas.

El HDF5 de auditoría contiene los 18 casos `PASS`, con splits `13/3/2`; la
persistencia fue verificada. Las figuras incluyen `boundary_trace.png`, que
muestra las trazas prescritas. `pytest` terminó con `74 passed` y Ruff pasó sin
errores. La frontera no es un control: es un dato prescrito que ahora se incluye
en la metadata de la campaña.
