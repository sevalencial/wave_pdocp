"""Contrato YAML vigente y validación de entradas, sin cambiar valores por defecto."""

from math import isfinite
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

from .diagnostics import ValidationConfig
from .gramian import GramianConfig
from .problem import MovingSmoothActuator

# config


class ConfigSection(BaseModel):
    model_config = ConfigDict(
        extra="forbid", allow_inf_nan=False, validate_default=True
    )


class ExperimentConfig(ConfigSection):
    name: str = "wave_speed_amplitude_sweep"
    seed: int = Field(default=42, ge=0)


class DomainConfig(ConfigSection):
    length: float = Field(default=1.0, gt=0)
    final_time: float = Field(default=2.0, gt=0)


class GridConfig(ConfigSection):
    n_interior: int = Field(default=100, ge=1)


class ControlConfig(ConfigSection):
    beta: float = Field(default=100.0, gt=0)


class MovingSmoothConfig(ConfigSection):
    base_interval: tuple[float, float] = (0.3, 0.7)
    reference_mu: float = 0.2
    shift_per_unit_mu: float = 0.25
    transition_width: float = Field(default=0.05, gt=0)
    profile: Literal["quintic_smoothstep"] = "quintic_smoothstep"
    parameter_component: StrictInt = 0

    def actuator(self) -> MovingSmoothActuator:
        return MovingSmoothActuator(
            **self.model_dump(exclude={"profile", "parameter_component"})
        )

    @model_validator(mode="after")
    def valid_motion(self):
        if self.parameter_component != 0:
            raise ValueError("La familia escalar requiere parameter_component=0")
        self.actuator()
        return self


class ActuatorConfig(ConfigSection):
    mode: Literal["fixed_binary", "moving_smooth"] = "fixed_binary"
    moving_smooth: MovingSmoothConfig | None = None

    @model_validator(mode="after")
    def valid_selection(self):
        if (self.mode == "moving_smooth") != (self.moving_smooth is not None):
            raise ValueError("moving_smooth se requiere únicamente en su modo activo")
        return self

    def actuator(self) -> MovingSmoothActuator | None:
        return None if self.moving_smooth is None else self.moving_smooth.actuator()


class ParameterConfig(ConfigSection):
    dimension: Literal[1] = 1
    min: float = 0.0
    max: float = 0.3
    n_samples: int = Field(default=100, ge=2)
    sampling: Literal["uniform_grid"] = "uniform_grid"
    parameterization: Literal["wave_speed_sine_amplitude_v1"] = (
        "wave_speed_sine_amplitude_v1"
    )

    @model_validator(mode="after")
    def valid_interval(self):
        if not -1 < self.min < self.max < 1:
            raise ValueError("La familia requiere -1 < min < max < 1")
        return self


class ProblemDataConfig(ConfigSection):
    initial_displacement: Literal["zero", "sine_pi"] = "zero"
    target_displacement: Literal["sine_mode", "linear_x"] = "sine_mode"
    control_region: tuple[float, float] | None = None
    right_boundary_final_value: float = 0.0
    damping: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def valid_control_region(self):
        if self.control_region is not None:
            lower, upper = self.control_region
            if not isfinite(lower) or not isfinite(upper) or lower >= upper:
                raise ValueError(
                    "control_region debe ser un intervalo finito creciente"
                )
        return self


class MeshConfig(ConfigSection):
    enabled: bool = True
    sizes: list[int] = Field(default_factory=lambda: [50, 100, 200])
    representative_samples: int = Field(default=8, ge=1)
    anchor_parameters: list[float] = Field(default_factory=list)
    decrease_factor_tolerance: float = Field(default=1.05, ge=1)
    absolute_error_floor: float = Field(default=1e-8, gt=0)

    @model_validator(mode="after")
    def valid_sizes(self):
        if (
            len(self.sizes) < 3
            or self.sizes != sorted(set(self.sizes))
            or min(self.sizes) < 1
        ):
            raise ValueError(
                "Refinamiento requiere al menos tres tamaños positivos crecientes"
            )
        return self


class DatasetConfig(ConfigSection):
    format: Literal["hdf5"] = "hdf5"
    version: str = "1.0"
    split_strategy: Literal["random"] = "random"
    fractions: tuple[float, float, float] = (0.75, 0.15, 0.10)
    acceptance_policy: Literal["legacy_pass", "parameter_coverage"] = "legacy_pass"

    @model_validator(mode="after")
    def valid_fractions(self):
        if min(self.fractions) <= 0 or abs(sum(self.fractions) - 1) > 1e-12:
            raise ValueError("Las tres fracciones deben ser positivas y sumar 1")
        return self


class OutputConfig(ConfigSection):
    dataset: str = "data/datasets/wave_pdocp_fom.h5"
    snapshots: str = "outputs/parameter_sweep/validated_snapshots.h5"
    metrics: str = "outputs/metrics/fom_parameter_sweep.csv"
    refinement: str = "outputs/metrics/fom_mesh_refinement.csv"
    summary: str = "outputs/parameter_sweep/summary.json"
    figures: str = "outputs/parameter_sweep/figures"


class SweepConfig(ConfigSection):
    experiment: ExperimentConfig = Field(default_factory=ExperimentConfig)
    domain: DomainConfig = Field(default_factory=DomainConfig)
    discretization: GridConfig = Field(default_factory=GridConfig)
    optimal_control: ControlConfig = Field(default_factory=ControlConfig)
    control: ActuatorConfig = Field(default_factory=ActuatorConfig)
    gramian: GramianConfig = Field(default_factory=GramianConfig)
    parameter_space: ParameterConfig = Field(default_factory=ParameterConfig)
    problem_data: ProblemDataConfig = Field(default_factory=ProblemDataConfig)
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    mesh_refinement: MeshConfig = Field(default_factory=MeshConfig)
    dataset: DatasetConfig = Field(default_factory=DatasetConfig)
    outputs: OutputConfig = Field(default_factory=OutputConfig)

    @model_validator(mode="after")
    def control_region_inside_domain(self):
        actuator = self.control.actuator()
        if actuator is not None:
            actuator.validate_domain(
                self.parameter_space.min, self.parameter_space.max, self.domain.length
            )
        region = self.problem_data.control_region
        if region is not None and (region[0] < 0 or region[1] > self.domain.length):
            raise ValueError("control_region debe estar dentro del dominio espacial")
        anchors = self.mesh_refinement.anchor_parameters
        if any(
            not self.parameter_space.min <= value <= self.parameter_space.max
            for value in anchors
        ):
            raise ValueError("anchor_parameters debe estar dentro del rango de mu")
        return self


def load_sweep_config(path: Path) -> SweepConfig:
    with path.open(encoding="utf-8") as stream:
        return SweepConfig.model_validate(yaml.safe_load(stream))
