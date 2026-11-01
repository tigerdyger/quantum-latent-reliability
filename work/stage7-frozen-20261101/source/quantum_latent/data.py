"""Development-only snapshots with independent split and measurement streams."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json

import numpy as np

from .physics import (TARGET_NAMES, _finite_real, _integer, basis_bits, solve_point,
                      validate_parameters)

SPLIT_NAMES = ("train", "validation", "development_holdout")
PARAMETER_NAMES = ("j1", "j2", "h")
SEED_MAX = 2**64 - 1


def _seed(value, name: str) -> int:
    return _integer(value, name, minimum=0, maximum=SEED_MAX)


def point_id(n: int, j1: float, j2: float, h: float) -> str:
    """Identity from exact float64 values, independent of list order and -0.0."""
    n, j1, j2, h = validate_parameters(n, j1, j2, h)
    payload = {"n": n, "j1": j1.hex(), "j2": j2.hex(), "h": h.hex()}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("ascii")
    return "qpoint-v1-" + hashlib.sha256(encoded).hexdigest()


def sample_point(probabilities: np.ndarray, shots: int, measurement_seed: int,
                 point_id: str) -> np.ndarray:
    """Sample whole bitstrings, preserving correlations between spin outcomes."""
    shots = _integer(shots, "shots", minimum=1)
    measurement_seed = _seed(measurement_seed, "measurement_seed")
    if not isinstance(point_id, str) or not point_id:
        raise ValueError("point_id must be a nonempty string")
    probabilities = np.asarray(probabilities)
    if probabilities.ndim != 1 or probabilities.dtype.kind not in "iuf":
        raise ValueError("probabilities must be a one-dimensional real numeric array")
    size = len(probabilities)
    n = size.bit_length() - 1
    if n < 4 or n > 10 or size != 2**n:
        raise ValueError("probabilities must have 2**n entries for 4 <= n <= 10")
    probabilities = probabilities.astype(np.float64)
    total = float(probabilities.sum())
    if (not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0)
            or not np.isfinite(total) or abs(total - 1.0) > 1e-12):
        raise ValueError("probabilities must be nonnegative, finite and sum to one")
    payload = (b"measurement-v1\0" + measurement_seed.to_bytes(8, "big")
               + point_id.encode("utf-8"))
    entropy = np.frombuffer(hashlib.sha256(payload).digest(), dtype="<u4").tolist()
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy)))
    indices = rng.choice(size, size=shots, p=probabilities / total)
    return basis_bits(n)[indices]


def split_points(point_ids: Sequence[str], split_seed: int,
                 counts: Mapping[str, int]) -> dict[str, list[str]]:
    """Partition distinct physical points; this function never sees snapshots."""
    split_seed = _seed(split_seed, "split_seed")
    if isinstance(point_ids, (str, bytes)):
        raise ValueError("point_ids must be a sequence of distinct identifiers")
    ids = list(point_ids)
    if not ids or not all(isinstance(value, str) and value for value in ids):
        raise ValueError("point_ids must contain nonempty strings")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate physical point identifiers are not allowed")
    if not isinstance(counts, Mapping) or set(counts) != set(SPLIT_NAMES):
        raise ValueError(f"split_counts must contain exactly {SPLIT_NAMES}")
    counts = {name: _integer(counts[name], f"split_counts.{name}", minimum=1)
              for name in SPLIT_NAMES}
    if sum(counts.values()) != len(ids):
        raise ValueError("split_counts must sum to the number of physical points")
    ids = sorted(ids)
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(split_seed)))
    order = rng.permutation(len(ids))
    result, start = {}, 0
    for name in SPLIT_NAMES:
        stop = start + counts[name]
        result[name] = [ids[int(index)] for index in order[start:stop]]
        start = stop
    return result


def _validate_config(config: Mapping) -> dict:
    required = {"schema_version", "purpose", "n", "j1", "points", "shots_per_point",
                "measurement_seed", "split_seed", "split_counts"}
    if not isinstance(config, Mapping) or not required <= set(config):
        raise ValueError(f"config requires {sorted(required)}")
    unknown = set(config) - required - {"gap_tolerance"}
    if unknown:
        raise ValueError(f"Unknown config fields: {sorted(unknown)}")
    if _integer(config["schema_version"], "schema_version", minimum=1, maximum=1) != 1:
        raise ValueError("Only schema_version 1 is supported")
    if config["purpose"] != "development_only":
        raise ValueError("This interface is restricted to purpose='development_only'")
    n, j1, _, _ = validate_parameters(config["n"], config["j1"], 0.0, 0.0)
    points = config["points"]
    if not isinstance(points, (list, tuple)) or not points:
        raise ValueError("points must be a nonempty list of {j2, h} mappings")
    normalized = []
    for entry in points:
        if not isinstance(entry, Mapping) or set(entry) != {"j2", "h"}:
            raise ValueError("Each point must contain exactly j2 and h")
        _, _, j2, h = validate_parameters(n, j1, entry["j2"], entry["h"])
        normalized.append({"j2": j2, "h": h})
    normalized.sort(key=lambda entry: point_id(n, j1, entry["j2"], entry["h"]))
    gap_tolerance = _finite_real(config.get("gap_tolerance", 1e-8), "gap_tolerance")
    if gap_tolerance < 0:
        raise ValueError("gap_tolerance must be nonnegative")
    canonical = {"schema_version": 1, "purpose": "development_only", "n": n, "j1": j1,
                 "points": normalized,
                 "shots_per_point": _integer(config["shots_per_point"], "shots_per_point", minimum=1),
                 "measurement_seed": _seed(config["measurement_seed"], "measurement_seed"),
                 "split_seed": _seed(config["split_seed"], "split_seed"),
                 "gap_tolerance": gap_tolerance}
    ids = [point_id(n, j1, entry["j2"], entry["h"]) for entry in normalized]
    split_points(ids, canonical["split_seed"], config["split_counts"])
    canonical["split_counts"] = {name: int(config["split_counts"][name]) for name in SPLIT_NAMES}
    return canonical


def build_development_data(config: Mapping) -> dict:
    """Construct all development arrays in canonical point-id order, without I/O.

    Only ``samples`` are model inputs. Parameters, probabilities, targets and
    numerical diagnostics are evaluation material, not encoder features.
    Training seeds and final-test labels are deliberately not accepted here.
    """
    config = _validate_config(config)
    n, j1 = config["n"], config["j1"]
    ids = [point_id(n, j1, entry["j2"], entry["h"]) for entry in config["points"]]
    split_ids = split_points(ids, config["split_seed"], config["split_counts"])
    solutions = [solve_point(n, j1, entry["j2"], entry["h"],
                             gap_tolerance=config["gap_tolerance"])
                 for entry in config["points"]]
    samples = [sample_point(solution.probabilities, config["shots_per_point"],
                            config["measurement_seed"], identity)
               for solution, identity in zip(solutions, ids)]
    arrays = {
        "samples": np.stack(samples),
        "probabilities": np.stack([value.probabilities for value in solutions]),
        "targets": np.array([[value.targets[name] for name in TARGET_NAMES] for value in solutions]),
        "parameters": np.array([[value.j1, value.j2, value.h] for value in solutions]),
        "point_ids": np.array(ids),
        "energies": np.array([value.energy for value in solutions]),
        "gaps": np.array([value.gap for value in solutions]),
        "residuals": np.array([value.residual for value in solutions]),
        "norm_errors": np.array([value.norm_error for value in solutions]),
    }
    index = {identity: position for position, identity in enumerate(ids)}
    for name in SPLIT_NAMES:
        arrays[f"{name}_indices"] = np.array([index[identity] for identity in split_ids[name]], dtype=np.int64)
    return {"arrays": arrays, "metadata": {
        "canonical_config": config,
        "parameter_names": list(PARAMETER_NAMES), "target_names": list(TARGET_NAMES),
        "purpose": "development_only",
        "model_input": "samples only; no parameters or evaluation targets",
        "measurement_basis": "Z; bit 0 means Pauli Z=+1; site 0 is the least significant bit",
        "hamiltonian": "J1 sum ZiZi+1 + J2 sum ZiZi+2 + h sum Xi; periodic boundary conditions",
        "energy_unit": "coupling units (|J1| when J1=-1)",
        "sampling": "whole bitstrings; SHA256 measurement-v1 seed derivation; NumPy SeedSequence/PCG64",
        "point_identity": "SHA256 of n and normalized exact float64 hex couplings; qpoint-v1",
        "splitting": "physical point ids sorted before independent split-seed permutation",
        "ground_state_policy": "reject gap <= absolute gap_tolerance; no mixed-state fallback",
    }}
