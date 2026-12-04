"""Parameter-dependent interior actuators, independent of solver and mesh."""

from dataclasses import dataclass

import numpy as np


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
