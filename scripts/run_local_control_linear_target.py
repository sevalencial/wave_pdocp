"""Alias del caso local histórico; admite --config para el caso Sinc móvil."""

from pathlib import Path

from run_case import main

if __name__ == "__main__":
    main(
        default_config=Path(__file__).resolve().parents[1]
        / "configs/local_control_linear_target.yaml"
    )
