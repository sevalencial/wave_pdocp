# AGENTS.md

## Project context

This repository implements the numerical and machine-learning pipeline
for a master's thesis on parametric optimal control of the 1D wave equation.

Before making substantial changes, read:

- `docs/WAVE_PDOCP_CONTEXT.md`

That document contains the mathematical formulation, numerical decisions,
software architecture, and current project state.

## Critical mathematical constraints

- Do not discretize time unless explicitly requested.
- The FOM is spatially semi-discrete and continuous in time.
- Use weighted adjoints with `Q_h` and `R_h`; do not replace them by plain transposes.
- The terminal-adjoint equation is

  `(I + beta W_mu,h(T)) P_mu,h^T
   = beta (exp(T A_mu,h) Y_mu,h^0 - Y_mu,h^T)`.

  With nonhomogeneous boundary data, include the affine response and lift:
  `beta (exp(T A) Y0 + q(T) + ell(T) - YT)`.

- Do not compute explicit matrix inverses when a linear solve can be used.
- For variable `c_mu(x)`, discretize the divergence-form operator
  `d/dx(c_mu^2(x) dy/dx)` conservatively using half-grid coefficients.

## Architecture

- OOP for stateful components and orchestration.
- Functional style for mathematical operators.
- Keep responsibilities distinct in the flat package: `problem.py`,
  `operators.py`, `boundary.py`, `gramian*.py`, `fom.py`, `diagnostics.py`,
  `dataset.py`, `experiments.py`, and the named benchmark/plot modules.
- Do not rebuild nested layers or empty packages for future reduction,
  certification, or surrogates. Add those capabilities when requested.
- `FOMSolver` must not become a monolithic class.
- `FOMSolver.assemble` returns a `FOMSystem` without calculating a Gramian;
  `solve` adds W and the terminal adjoint. Keep reconstruction functions separate.
- The orchestrator coordinates workflows but must not contain mathematical formulas.

The main runnable case is the moving-smooth Sinc YAML; see `README.md`.
The migration and numerical equivalence evidence are documented in
`docs/REFACTORIZACION_WAVE_PDOCP.md`. Historical scientific reports retain
the paths and imports of their generation version.

## Current priority

For the current development milestone, read:
- `docs/SIMPLIFICAR_WAVE_PDOCP.md`

## Validation

After numerical changes, run:

```bash
pytest
python -m ruff check src scripts tests
```
