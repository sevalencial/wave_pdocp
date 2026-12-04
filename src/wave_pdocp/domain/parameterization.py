from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .control import MovingSmoothActuator
from .grid import SpatialGrid
from .parameter_space import ParameterSpace
from .parameters import SpatialCoefficient, WaveParameter

Array = NDArray[np.float64]


@dataclass(frozen=True)
class WaveSpeedAmplitudeFamily:
    """c_mu=1+mu sin(2pi x/L); all other physical data are fixed.

    ||c_mu-c_nu||_infinity <= |mu-nu|. For |mu| <= a < 1,
    1-a <= c_mu <= 1+a. The default damping satisfies 0.05 <= d <= 0.15;
    a supplied constant or spatial coefficient stays fixed across mu.
    """

    space: ParameterSpace
    length: float = 1.0
    name: str = "wave_speed_sine_amplitude_v1"
    control_region: tuple[float, float] | None = None
    initial_displacement: SpatialCoefficient | None = None
    target_displacement: SpatialCoefficient | None = None
    right_boundary_final_value: float = 0.0
    damping: SpatialCoefficient | None = None
    moving_control: MovingSmoothActuator | None = None

    def __post_init__(self):
        if (
            self.space.dimension != 1
            or max(abs(self.space.lower[0]), abs(self.space.upper[0])) >= 1
        ):
            raise ValueError("Esta familia requiere un intervalo escalar con |mu| < 1")
        if not np.isfinite(self.length) or self.length <= 0:
            raise ValueError("La longitud debe ser positiva y finita")
        if self.moving_control is not None:
            self.moving_control.validate_domain(
                self.space.lower[0], self.space.upper[0], self.length
            )
        if self.control_region is not None:
            lower, upper = self.control_region
            if (
                not np.isfinite(lower)
                or not np.isfinite(upper)
                or lower < 0
                or upper > self.length
                or lower >= upper
            ):
                raise ValueError("control_region debe estar dentro del dominio")

    def __call__(self, mu) -> WaveParameter:
        if not self.space.contains(mu):
            raise ValueError("mu está fuera del espacio paramétrico")
        amplitude = float(np.atleast_1d(mu)[0])
        if self.control_region is None:
            center, width = self.length / 2, self.length
        else:
            lower, upper = self.control_region
            center, width = (lower + upper) / 2, upper - lower
        if self.moving_control is not None:
            lower, upper = self.moving_control.interval(amplitude)
            center, width = (lower + upper) / 2, upper - lower
        return WaveParameter(
            wave_speed=lambda x: 1.0 + amplitude * np.sin(2 * np.pi * x / self.length),
            damping=(
                self.damping if self.damping is not None
                else lambda x: 0.1 + 0.05 * np.cos(2 * np.pi * x / self.length)
            ),
            control_center=center,
            control_length=width,
            initial_displacement=self.initial_displacement,
            target_displacement=self.target_displacement,
            target_amplitude=1.0,
            target_mode=1,
            right_boundary_final_value=self.right_boundary_final_value,
            control_mask=(
                None if self.moving_control is None
                else lambda x: self.moving_control.mask(x, amplitude)
            ),
        )


@dataclass(frozen=True)
class ParameterFields:
    wave_speed: Array
    wave_speed_half: Array
    damping: Array
    control_mask: Array
    initial_displacement: Array
    initial_velocity: Array
    target_displacement: Array
    target_velocity: Array


def evaluate_coefficient(value: SpatialCoefficient, x: Array, name: str) -> Array:
    """Evaluate a constant/vectorized callable without inventing boundary data."""
    raw = value(x) if callable(value) else value
    if not callable(value) and np.ndim(raw) != 0:
        raise ValueError(f"{name} debe ser una constante o una función de x")
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} debe tomar valores reales")
    field = np.asarray(raw, dtype=np.float64)
    if field.ndim == 0:
        field = np.full(x.shape, field.item(), dtype=np.float64)
    elif field.shape != x.shape:
        raise ValueError(
            f"{name}(x) debe devolver un escalar o un vector de forma {x.shape}"
        )
    if not np.all(np.isfinite(field)):
        raise ValueError(f"{name} debe tomar valores finitos")
    return field.copy()


def evaluate_parameter(mu: WaveParameter, grid: SpatialGrid) -> ParameterFields:
    x = grid.interior_points
    L = grid.length

    if not np.isfinite(mu.right_boundary_final_value):
        raise ValueError("right_boundary_final_value debe ser finito")

    c = evaluate_coefficient(mu.wave_speed, x, "wave_speed")
    c_half = evaluate_coefficient(mu.wave_speed, grid.half_points, "wave_speed")
    d = evaluate_coefficient(mu.damping, x, "damping")
    if np.any(c <= 0) or np.any(c_half <= 0):
        raise ValueError("wave_speed debe ser positiva en nodos y semipuntos")
    if mu.target_displacement is None:
        if (
            not isinstance(mu.target_mode, (int, np.integer))
            or isinstance(mu.target_mode, (bool, np.bool_))
            or mu.target_mode < 1
        ):
            raise ValueError("target_mode debe ser un entero positivo")
        if not np.isfinite(mu.target_amplitude):
            raise ValueError("target_amplitude debe ser finita")

    left = mu.control_center - mu.control_length / 2
    right = mu.control_center + mu.control_length / 2
    boundary_tolerance = 8 * np.finfo(np.float64).eps * max(1.0, grid.length)
    control_mask = (
        (x > left + boundary_tolerance) & (x < right - boundary_tolerance)
    ).astype(float)
    if mu.control_mask is not None:
        control_mask = evaluate_coefficient(mu.control_mask, x, "control_mask")
        if np.any(control_mask < 0) or np.any(control_mask > 1):
            raise ValueError("control_mask debe tomar valores en [0,1]")

    y0 = (
        np.zeros(grid.n)
        if mu.initial_displacement is None
        else evaluate_coefficient(mu.initial_displacement, x, "initial_displacement")
    )
    v0 = (
        np.zeros(grid.n)
        if mu.initial_velocity is None
        else evaluate_coefficient(mu.initial_velocity, x, "initial_velocity")
    )

    yT = (
        mu.target_amplitude * np.sin(mu.target_mode * np.pi * x / L)
        if mu.target_displacement is None
        else evaluate_coefficient(mu.target_displacement, x, "target_displacement")
    )
    vT = (
        np.zeros(grid.n)
        if mu.target_velocity is None
        else evaluate_coefficient(mu.target_velocity, x, "target_velocity")
    )

    return ParameterFields(
        wave_speed=c,
        wave_speed_half=c_half,
        damping=d,
        control_mask=control_mask,
        initial_displacement=y0,
        initial_velocity=v0,
        target_displacement=yT,
        target_velocity=vT,
    )
