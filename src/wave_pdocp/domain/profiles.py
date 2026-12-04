"""Reusable spatial profiles for initial and terminal states."""

import numpy as np

from .parameters import SpatialCoefficient


def initial_profile(name: str, length: float) -> SpatialCoefficient | None:
    if name == "zero":
        return lambda x: np.zeros_like(x)
    if name == "sine_pi":
        return lambda x: np.sin(np.pi * x / length)
    raise ValueError(f"Perfil inicial no reconocido: {name}")


def target_profile(name: str, length: float) -> SpatialCoefficient | None:
    if name == "sine_mode":
        # None preserves the existing amplitude/mode parameterization.
        return None
    if name == "linear_x":
        return lambda x: x.copy()
    raise ValueError(f"Perfil objetivo no reconocido: {name}")
