"""Configuration of Gramian assembly, independent of solver and file IO."""

from math import pi
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator


class SimpsonConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    n_subintervals: int = Field(default=320, strict=True, ge=2)
    convergence_check: bool = True
    convergence_rtol: float = Field(default=1e-8, gt=0)
    max_subintervals: int = Field(default=2560, strict=True, ge=2)

    @model_validator(mode="after")
    def valid_sizes(self):
        if self.n_subintervals % 2 or self.max_subintervals % 2:
            raise ValueError("Los subintervalos de Simpson deben ser pares")
        if self.max_subintervals < self.n_subintervals:
            raise ValueError("max_subintervals debe ser >= n_subintervals")
        return self


class SincConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    n: int = Field(default=32, strict=True, ge=1)
    strip_half_width: float = Field(default=pi / 2, gt=0, lt=pi)
    convergence_check: bool = True
    refinement_factors: tuple[StrictInt, ...] = (1, 2, 4)
    gramian_rtol: float = Field(default=1e-8, gt=0)
    adjoint_rtol: float = Field(default=1e-8, gt=0)
    max_n: int = Field(default=512, strict=True, ge=1)
    exponential_action: Literal["expm", "expm_multiply"] = "expm"

    @model_validator(mode="after")
    def valid_refinements(self):
        factors = self.refinement_factors
        if (
            len(factors) < 2
            or factors[0] != 1
            or tuple(sorted(set(factors))) != factors
            or any(factor < 1 for factor in factors)
        ):
            raise ValueError("refinement_factors debe comenzar en 1 y ser creciente")
        if self.max_n < self.n:
            raise ValueError("max_n debe ser >= n")
        return self


class GramianConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    method: Literal["van_loan", "simpson", "sinc"] = "van_loan"
    simpson: SimpsonConfig = Field(default_factory=SimpsonConfig)
    sinc: SincConfig = Field(default_factory=SincConfig)
