"""Snapshots, esquema HDF5 y particiones existentes. Mantiene la política de admisión y los metadatos."""

import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path

import h5py
import numpy as np

from .fom import FOMSolution, reconstruct_final_state
from .problem import SpatialGrid

# schema

FIELD_NAMES = (
    "wave_speed",
    "wave_speed_half",
    "damping",
    "control_mask",
    "initial_displacement",
    "initial_velocity",
    "target_displacement",
    "target_velocity",
)
METRIC_COLUMNS = (
    "absolute_residual",
    "relative_residual",
    "optimality_error",
    "optimality_relative_error",
    "terminal_error",
    "relative_terminal_error",
    "max_displacement_error",
    "displacement_l2_error",
    "relative_displacement_l2_error",
    "max_velocity_error",
    "control_energy",
    "optimal_cost",
    "zero_control_cost",
    "cost_reduction",
    "gramian_min_eigenvalue",
    "gramian_max_eigenvalue",
    "gramian_condition_number",
    "system_condition_number",
    "gramian_weighted_symmetry_error",
    "gramian_energy_coordinate_symmetry_error",
    "state_spectral_abscissa",
    "state_spectral_radius",
    "adjoint_norm",
)


def validate_dataset_arrays(samples: dict, metadata: dict, splits: dict) -> None:
    n, p = metadata["grid_size"], metadata["parameter_dimension"]
    m = len(samples["sample_id"])
    if samples["sample_id"].shape != (m,):
        raise ValueError("sample_id debe ser un vector")
    if metadata.get("split_created") and not splits:
        raise ValueError("La metadata declara splits que no están almacenados")
    if (
        not np.issubdtype(samples["sample_id"].dtype, np.integer)
        or np.unique(samples["sample_id"]).size != m
    ):
        raise ValueError("sample_id debe contener enteros únicos")
    shapes = {
        name: (m, n + 1 if name == "wave_speed_half" else n) for name in FIELD_NAMES
    }
    shapes.update(mu=(m, p), final_adjoint=(m, 2 * n), final_state=(m, 2 * n))
    for name, shape in shapes.items():
        if samples[name].shape != shape or not np.all(np.isfinite(samples[name])):
            raise ValueError(f"Shape o valores no finitos en {name}")
    if samples["status"].shape != (m,) or not set(samples["status"]).issubset(
        {"PASS", "WARNING", "FAIL"}
    ):
        raise ValueError("Estados inválidos")
    if metadata.get("control", {}).get("mode") == "moving_smooth":
        for name in ("a_mu", "b_mu", "eps", "rho"):
            if samples[name].shape != (m,) or not np.all(np.isfinite(samples[name])):
                raise ValueError(f"Proveniencia inválida del actuador: {name}")
        if samples["control_mode"].shape != (m,) or np.any(
            samples["control_mode"] != "moving_smooth"
        ):
            raise ValueError("Modo del actuador inválido")
        if np.any(samples["control_mask"] < 0) or np.any(samples["control_mask"] > 1):
            raise ValueError("Máscara suave fuera de [0,1]")
    if metadata.get("role") == "training_dataset" and np.any(
        samples["status"] != "PASS"
    ):
        raise ValueError("El dataset automático solo admite muestras PASS")
    if splits:
        expected_names = {"train_indices", "validation_indices", "test_indices"}
        if set(splits) != expected_names:
            raise ValueError("Faltan splits")
        for indices in splits.values():
            if indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer):
                raise ValueError("Los índices de split deben ser vectores de enteros")
        merged = np.concatenate(list(splits.values()))
        if not np.array_equal(np.sort(merged), np.arange(m)):
            raise ValueError(
                "Los splits deben ser disjuntos y cubrir todas las muestras"
            )


# splitting


def split_indices(
    n_samples: int, fractions=(0.75, 0.15, 0.10), seed=42, strategy="random"
) -> dict[str, np.ndarray]:
    """Largest-remainder counts; for small datasets reserve one row per split.

    The strategy argument is explicit for future blocked/extrapolation splits.
    Only random interpolation splitting is implemented in this milestone.
    """
    if strategy != "random":
        raise NotImplementedError(f"Split no implementado: {strategy}")
    f = np.asarray(fractions, dtype=float)
    if (
        f.shape != (3,)
        or not np.all(np.isfinite(f))
        or np.any(f <= 0)
        or not np.isclose(f.sum(), 1, atol=1e-12, rtol=0)
    ):
        raise ValueError("Las fracciones deben ser tres valores positivos que sumen 1")
    if n_samples < 3:
        raise ValueError("Se necesitan al menos tres muestras PASS para dividir")
    raw = n_samples * f
    counts = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - counts), kind="stable")[: n_samples - counts.sum()]:
        counts[i] += 1
    for i in np.flatnonzero(counts == 0):
        donor = int(np.argmax(counts))
        counts[donor] -= 1
        counts[i] = 1
    shuffled = np.random.default_rng(seed).permutation(n_samples)
    parts = np.split(shuffled, np.cumsum(counts)[:-1])
    return dict(
        zip(("train_indices", "validation_indices", "test_indices"), parts, strict=True)
    )


# generator


def snapshot_from_solution(solution: FOMSolution) -> dict:
    snapshot = asdict(solution.fields)
    snapshot["final_adjoint"] = solution.final_adjoint.copy()
    snapshot["final_state"] = reconstruct_final_state(solution)
    return snapshot


def stack_snapshots(
    snapshots: dict, table, parameters: np.ndarray, grid: SpatialGrid
) -> dict:
    # Preserve finite failed/warning snapshots in the audit archive, not the split.
    ids = sorted(
        i
        for i, s in snapshots.items()
        if all(np.all(np.isfinite(v)) for v in s.values())
    )
    samples = {
        "sample_id": np.asarray(ids, dtype=np.int64),
        "mu": parameters[ids].reshape(len(ids), parameters.shape[1]),
        "status": np.asarray(
            [table.loc[table.sample_id == i, "status"].iloc[0] for i in ids], dtype=str
        ),
    }
    for name in (*FIELD_NAMES, "final_adjoint", "final_state"):
        width = (
            2 * grid.n
            if name in ("final_adjoint", "final_state")
            else grid.n + 1
            if name == "wave_speed_half"
            else grid.n
        )
        samples[name] = (
            np.stack([snapshots[i][name] for i in ids]) if ids else np.empty((0, width))
        )
    for name in ("control_mode", "a_mu", "b_mu", "eps", "rho"):
        if name in table:
            samples[name] = table.set_index("sample_id").loc[ids, name].to_numpy()
    return samples


# dataset io


def write_dataset(
    path: Path,
    samples: dict,
    metadata: dict,
    splits: dict | None = None,
    overwrite=False,
) -> None:
    splits = splits or {}
    validate_dataset_arrays(samples, metadata, splits)
    if path.exists() and not overwrite:
        raise FileExistsError(f"Ya existe {path}; use --overwrite explícitamente")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=path.parent
    )
    os.close(fd)
    try:
        with h5py.File(temporary, "w") as stream:
            group = stream.create_group("metadata")
            group.attrs["json"] = json.dumps(metadata, sort_keys=True, allow_nan=False)
            for key in (
                "grid_size",
                "domain_length",
                "final_time",
                "beta",
                "parameterization_name",
                "dataset_version",
            ):
                group.attrs[key] = metadata[key]
            group = stream.create_group("samples")
            for name, value in samples.items():
                if np.asarray(value).dtype.kind in "UO":
                    group.create_dataset(
                        name,
                        data=np.asarray(value, dtype=object),
                        dtype=h5py.string_dtype("utf-8"),
                    )
                else:
                    group.create_dataset(name, data=value, compression="gzip")
            group = stream.create_group("splits")
            for name, indices in splits.items():
                group.create_dataset(name, data=indices)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def read_dataset(path: Path) -> tuple[dict, dict, dict]:
    with h5py.File(path, "r") as stream:
        metadata = json.loads(stream["metadata"].attrs["json"])
        samples = {
            name: value.asstr()[:] if h5py.check_string_dtype(value.dtype) else value[:]
            for name, value in stream["samples"].items()
        }
        splits = {name: value[:] for name, value in stream["splits"].items()}
    validate_dataset_arrays(samples, metadata, splits)
    return samples, metadata, splits


def audit_persistence(samples, metadata, table) -> dict:
    """Contrasta IDs, mu y estados HDF5/CSV sin resolver ni escribir datos.

    Un training_dataset contiene todos los PASS del CSV. Un archivo completo
    debe conservar cada PASS/WARNING y puede conservar FAIL finitos.
    """
    rows = table.set_index("sample_id")
    if not rows.index.is_unique:
        raise ValueError("El CSV contiene sample_id duplicados")
    ids = samples["sample_id"]
    if not set(ids).issubset(rows.index):
        raise ValueError("El HDF5 contiene sample_id ajenos al CSV")
    if metadata.get("role") == "training_dataset":
        np.testing.assert_array_equal(
            np.sort(ids), np.sort(rows.index[rows.status == "PASS"])
        )
    elif not set(rows.index[rows.status != "FAIL"]).issubset(ids):
        raise ValueError("Faltan snapshots PASS/WARNING en el archivo completo")
    selected = rows.loc[ids]
    np.testing.assert_array_equal(selected.status.to_numpy(), samples["status"])
    np.testing.assert_allclose(
        selected.mu.to_numpy(), samples["mu"][:, 0], rtol=1e-14, atol=1e-15
    )
    return {
        "samples": len(ids),
        "csv_rows": len(rows),
        "grid_size": metadata["grid_size"],
        "role": metadata.get("role"),
        "ids_parameters_statuses_match": True,
        "status_counts": {
            status: int(np.sum(samples["status"] == status))
            for status in ("PASS", "WARNING", "FAIL")
        },
    }


def build_validated_dataset(
    archive_path: Path, output_path: Path, overwrite=False
) -> dict:
    samples, metadata, _ = read_dataset(archive_path)
    if not dataset_acceptance_decision(samples, metadata)["create_dataset"]:
        return {}
    keep = samples["status"] == "PASS"
    accepted = {name: values[keep] for name, values in samples.items()}
    n = int(np.sum(keep))
    config = metadata["config"]
    splits = (
        split_indices(
            n,
            config["dataset"]["fractions"],
            config["experiment"]["seed"],
            config["dataset"]["split_strategy"],
        )
        if n >= 3
        else {}
    )
    metadata = {
        **metadata,
        "role": "training_dataset",
        "source_archive": str(archive_path),
        "accepted_samples": n,
        "split_created": bool(splits),
    }
    write_dataset(output_path, accepted, metadata, splits, overwrite)
    return {name: len(indices) for name, indices in splits.items()}


def dataset_acceptance_decision(samples, metadata) -> dict:
    """Coverage gate for moving actuators; preserve legacy filtering semantics.

    Coverage policy: >=20 PASS, >=50% of the full campaign, >=90% interval
    span, no boundary/interior gap >10% of interval. All must hold.
    This is dataset eligibility, not scientific validation of a campaign.
    """
    config = metadata["config"]
    policy = config["dataset"].get("acceptance_policy", "legacy_pass")
    moving = config.get("control", {}).get("mode") == "moving_smooth"
    if policy == "legacy_pass" and not moving:
        return {
            "create_dataset": True,
            "policy": policy,
            "reason": "legacy_pass_filter",
        }
    lower, upper = (
        metadata["parameter_space"]["lower"][0],
        metadata["parameter_space"]["upper"][0],
    )
    mus = np.sort(samples["mu"][samples["status"] == "PASS", 0])
    n = len(mus)
    total = config["parameter_space"]["n_samples"]
    span = float((mus[-1] - mus[0]) / (upper - lower)) if n >= 2 else 0.0
    max_gap = float(np.max(np.diff(np.r_[lower, mus, upper])) / (upper - lower))
    eligible = n >= 20 and n >= 0.5 * total and span >= 0.9 and max_gap <= 0.1
    return {
        "create_dataset": eligible,
        "policy": "parameter_coverage",
        "accepted_samples": n,
        "accepted_fraction": n / total,
        "parameter_span_fraction": span,
        "maximum_gap_fraction": max_gap,
        "reason": "coverage_sufficient"
        if eligible
        else "insufficient_accepted_parameter_coverage",
        "thresholds": {
            "min_samples": 20,
            "min_fraction": 0.5,
            "min_span": 0.9,
            "max_gap": 0.1,
        },
    }
