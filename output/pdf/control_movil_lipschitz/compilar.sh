#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")"
pdflatex -interaction=nonstopmode -halt-on-error informe_control_movil.tex
pdflatex -interaction=nonstopmode -halt-on-error informe_control_movil.tex
