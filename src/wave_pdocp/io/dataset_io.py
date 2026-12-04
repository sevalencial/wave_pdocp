import json
import os
import tempfile
from pathlib import Path

import h5py
import numpy as np

from ..data.schema import validate_dataset_arrays
from ..data.splitting import split_indices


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
        return {"create_dataset": True, "policy": policy, "reason": "legacy_pass_filter"}
    lower, upper = metadata["parameter_space"]["lower"][0], metadata["parameter_space"]["upper"][0]
    mus = np.sort(samples["mu"][samples["status"] == "PASS", 0])
    n = len(mus)
    total = config["parameter_space"]["n_samples"]
    span = float((mus[-1] - mus[0]) / (upper - lower)) if n >= 2 else 0.0
    max_gap = float(np.max(np.diff(np.r_[lower, mus, upper])) / (upper - lower))
    eligible = n >= 20 and n >= 0.5 * total and span >= 0.9 and max_gap <= 0.1
    return {
        "create_dataset": eligible, "policy": "parameter_coverage", "accepted_samples": n,
        "accepted_fraction": n / total, "parameter_span_fraction": span,
        "maximum_gap_fraction": max_gap,
        "reason": "coverage_sufficient" if eligible else "insufficient_accepted_parameter_coverage",
        "thresholds": {"min_samples": 20, "min_fraction": 0.5, "min_span": 0.9, "max_gap": 0.1},
    }
