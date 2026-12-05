"""Problema físico: malla, parámetros, perfiles y actuador. Estado [y, v] de 2N componentes; control de N componentes."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

# grid


@dataclass(frozen=True)
class SpatialGrid:
    length: float
    n_interior: int

    def __post_init__(self) -> None:
        if self.length <= 0:
            raise ValueError("La longitud debe ser un valor positivo")

        if self.n_interior < 1:
            raise ValueError("n_interior debe ser mayor a 1")

    @property
    def h(self) -> float:
        return self.length / (self.n_interior + 1)

    @property
    def interior_points(self) -> NDArray[np.float64]:
        return np.arange(1, self.n_interior + 1) * self.h

    @property
    def half_points(self) -> NDArray[np.float64]:
        """The N+1 flux locations, including both boundary-adjacent faces."""
        return (np.arange(self.n_interior + 1) + 0.5) * self.h

    @property
    def n(self) -> int:
        return self.n_interior


# parameters

SpatialCoefficient = (
    float | Callable[[NDArray[np.float64]], NDArray[np.float64] | float]
)


@dataclass(frozen=True)
class WaveParameter:
    """Coefficients may be constants or vectorized functions of spatial position.

    A callable receives a 1-D array of x coordinates and returns an array of
    the same shape, or a scalar for a constant field. Negative damping is
    allowed deliberately: it describes antidamping, not dissipation.
    """

    wave_speed: SpatialCoefficient = 1.0
    damping: SpatialCoefficient = 0.0

    control_center: float = 0.5
    control_length: float = 0.5

    initial_displacement: SpatialCoefficient | None = None
    initial_velocity: SpatialCoefficient | None = None
    target_displacement: SpatialCoefficient | None = None
    target_velocity: SpatialCoefficient | None = None

    target_amplitude: float = 1.0
    target_mode: int = 1
    right_boundary_final_value: float = 0.0
    control_mask: SpatialCoefficient | None = None


# parameter space


@dataclass(frozen=True)
class ParameterSpace:
    """Closed parameter box; parameters and samples always retain a p axis."""

    lower: tuple[float, ...]
    upper: tuple[float, ...]

    def __post_init__(self):
        lo, hi = np.atleast_1d(self.lower), np.atleast_1d(self.upper)
        if lo.ndim != 1 or lo.size == 0 or lo.shape != hi.shape:
            raise ValueError("Los límites deben tener la misma dimensión positiva")
        if not np.all(np.isfinite([lo, hi])) or np.any(lo >= hi):
            raise ValueError("Los límites deben ser finitos y lower < upper")
        object.__setattr__(self, "lower", tuple(float(x) for x in lo))
        object.__setattr__(self, "upper", tuple(float(x) for x in hi))

    @property
    def dimension(self) -> int:
        return len(self.lower)

    def contains(self, mu) -> bool:
        value = np.atleast_1d(np.asarray(mu, dtype=float))
        return bool(
            value.shape == (self.dimension,)
            and np.all(np.isfinite(value))
            and np.all(value >= self.lower)
            and np.all(value <= self.upper)
        )

    def sample_uniform_grid(self, n_samples: int) -> np.ndarray:
        if (
            not isinstance(n_samples, int)
            or isinstance(n_samples, bool)
            or n_samples < 2
        ):
            raise ValueError("Se requieren al menos dos muestras")
        if self.dimension != 1:
            raise NotImplementedError("La primera campaña usa una malla paramétrica 1D")
        return np.linspace(self.lower[0], self.upper[0], n_samples)[:, None]


# control


def smoothstep(s):
    """Quintic C2 step, including constant extensions outside [0, 1]."""
    z = np.clip(np.asarray(s, dtype=float), 0.0, 1.0)
    # Symmetry avoids cancellation and tiny overshoots near the unit plateau.
    v = np.minimum(z, 1.0 - z)
    lower = v**3 * (10.0 + v * (-15.0 + 6.0 * v))
    return np.where(z <= 0.5, lower, 1.0 - lower)


def smoothstep_prime(s):
    z = np.clip(np.asarray(s, dtype=float), 0.0, 1.0)
    return 30.0 * z**2 * (1.0 - z) ** 2


def smoothstep_second(s):
    z = np.clip(np.asarray(s, dtype=float), 0.0, 1.0)
    return 60.0 * z * (1.0 - z) * (1.0 - 2.0 * z)


@dataclass(frozen=True)
class MovingSmoothActuator:
    base_interval: tuple[float, float] = (0.3, 0.7)
    reference_mu: float = 0.2
    shift_per_unit_mu: float = 0.25
    transition_width: float = 0.05

    def __post_init__(self):
        a, b = self.base_interval
        if not np.all(
            np.isfinite(
                [a, b, self.reference_mu, self.shift_per_unit_mu, self.transition_width]
            )
        ):
            raise ValueError("Los parámetros del actuador deben ser finitos")
        if not 0 < self.transition_width < (b - a) / 2:
            raise ValueError("Se requiere 0 < eps < (b-a)/2")

    def interval(self, mu: float) -> tuple[float, float]:
        if not np.isfinite(mu):
            raise ValueError("mu debe ser finito")
        shift = self.shift_per_unit_mu * (mu - self.reference_mu)
        return tuple(edge + shift for edge in self.base_interval)

    def validate_domain(self, lower: float, upper: float, length: float):
        """Affine edges attain extrema at the endpoints, including negative rho."""
        if not np.all(np.isfinite([lower, upper, length])) or lower > upper:
            raise ValueError("Dominio paramétrico inválido")
        for mu in (lower, upper):
            a, b = self.interval(mu)
            if not 0 < a < b < length:
                raise ValueError("El soporte móvil debe quedar estrictamente en (0,L)")

    def mask(self, x, mu: float):
        a, b = self.interval(mu)
        eps = self.transition_width
        return smoothstep((np.asarray(x) - a) / eps) * smoothstep(
            (b - np.asarray(x)) / eps
        )

    @property
    def lipschitz_bound(self) -> float:
        return 15.0 * abs(self.shift_per_unit_mu) / (4.0 * self.transition_width)

    def sample_record(self, mu: float) -> dict:
        a, b = self.interval(mu)
        return {
            "control_mode": "moving_smooth",
            "a_mu": a,
            "b_mu": b,
            "eps": self.transition_width,
            "rho": self.shift_per_unit_mu,
        }


# parameterization

Array = NDArray[np.float64]


@dataclass(frozen=True)
class WaveSpeedAmplitudeFamily:
    """c_mu=1+mu sin(2pi x/L), con datos físicos y perfiles fijados.

    moving_control permite trasladar el actuador entre parámetros; su
    posición permanece fija durante cada solve y eps no depende de h.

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
                self.damping
                if self.damping is not None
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
                None
                if self.moving_control is None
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


# profiles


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


# examples


def variable_coefficient_parameter() -> WaveParameter:
    """One smooth, dissipative case on (0, 1), with distributed global control."""
    return WaveParameter(
        wave_speed=lambda x: 1.0 + 0.2 * np.sin(2.0 * np.pi * x),
        damping=lambda x: 0.1 + 0.05 * np.cos(2.0 * np.pi * x),
        control_center=0.5,
        control_length=1.0,
        target_amplitude=1.0,
        target_mode=1,
    )
