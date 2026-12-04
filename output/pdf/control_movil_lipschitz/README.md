# Informe LaTeX: control interior móvil suave

Documento en español elaborado el 12 de noviembre de 2026 a partir de los
resultados científicos del 11 de noviembre. Incluye 17 páginas y 13 figuras.
Cada figura tiene un objetivo explícito y una explicación en palabras
simples. La última página resume qué tenemos, cómo vamos y cuáles son los
siguientes pasos.

## Compilar el documento

Se requiere una distribución de LaTeX con `pdflatex` (por ejemplo, TeX Live
o MacTeX) y sus paquetes habituales: babel-español, amsmath, graphicx,
booktabs, tabularx, tcolorbox, siunitx, hyperref y xurl.

Desde esta carpeta:

```bash
bash compilar.sh
```

También se puede subir esta carpeta completa a un editor de LaTeX y elegir
`informe_control_movil.tex` como archivo principal. Las figuras ya están
incluidas; compilar no requiere Python, los HDF5 originales ni ejecutar
ningún benchmark.

## Contenido

- `informe_control_movil.tex`: fuente editable.
- `figuras/*.pdf`: figuras vectoriales o mixtas utilizadas por LaTeX.
- `datos/`: CSV/JSON usados para las tablas y gráficos; incluye procedencia
  y hashes SHA-256 de los archivos originales.
- `generar_figuras.py`: script de preparación de figuras desde el repositorio.
- `compilar.sh`: compilación en dos pasadas.

La versión PDF final se entrega aparte del ZIP de fuentes.

## Regenerar las figuras desde el repositorio

Esta operación adicional sí requiere el entorno y los resultados del
repositorio Wave-PDOCP. Desde su raíz:

```bash
MPLBACKEND=Agg MPLCONFIGDIR=/tmp/wave_pdf_mpl \
  .venv/bin/python output/pdf/control_movil_lipschitz/generar_figuras.py
```

El script usa los CSV y el archivo completo de snapshots ya existentes.
No repite las campañas Sinc ni cambia sus resultados. Para visualizar el
control utiliza los adjuntos Sinc guardados y muestrea exponentiales en 51
instantes. El resultado es una figura de una dinámica continua, sin pasos
de integración temporal. Ese muestreo queda también en un NPZ de `datos/`.

Las cifras de 185 pruebas y 163 archivos históricos son las registradas
al cerrar el hito científico; no son ejecuciones nuevas al compilar el PDF.
