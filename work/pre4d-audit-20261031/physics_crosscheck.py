"""Independent float64 checks on an existing stage-4 DEVELOPMENT artifact.

No snapshots or final-test points are generated. A five-energy finite-difference
check uses one saved development coordinate and small J1/J2 perturbations only.
The perturbation energies use the explicit Hamiltonian below, not physics.py.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from quantum_latent.protocol import verify_development_banks


def explicit_spins(n):
    """Independent integer-bit enumeration; site zero is the least-significant bit."""
    return np.array([[1. if not state & (1 << site) else -1.
                      for site in range(n)] for state in range(2**n)], dtype=np.float64)


def explicit_observables(spins):
    n = spins.shape[1]
    return np.array([[sum(row[i] * row[(i + 1) % n] for i in range(n)) / n,
                      sum(row[i] * row[(i + 2) % n] for i in range(n)) / n,
                      (sum(row) / n) ** 2] for row in spins], dtype=np.float64)


def explicit_energy(spins, j1, j2, h):
    n = spins.shape[1]
    matrix = np.zeros((len(spins), len(spins)), dtype=np.float64)
    for state, row in enumerate(spins):
        matrix[state, state] = sum(j1 * row[i] * row[(i + 1) % n]
                                   + j2 * row[i] * row[(i + 2) % n] for i in range(n))
        for site in range(n):
            matrix[state, state ^ (1 << site)] = h
    return float(np.linalg.eigvalsh(matrix)[0])


def check(folder):
    # This validator accepts only the registered historical 49-point grid.
    verified = verify_development_banks(folder)
    with np.load(folder / "arrays.npz", allow_pickle=False) as data:
        probabilities = data["probabilities"].astype(np.float64)
        targets = data["targets"].astype(np.float64)
        parameters = data["parameters"].astype(np.float64)
        point_ids = data["point_ids"].tolist()
        energies = data["energies"].astype(np.float64)
    n = 8
    spins = explicit_spins(n)
    observables = explicit_observables(spins)
    translations = np.array([((state << 1) & (2**n - 1)) | (state >> (n - 1))
                             for state in range(2**n)])
    flips = np.array([state ^ (2**n - 1) for state in range(2**n)])
    values = {
        "saved_targets_max_abs_error": float(np.max(np.abs(probabilities @ observables - targets))),
        "normalization_max_abs_error": float(np.max(np.abs(probabilities.sum(axis=1) - 1))),
        "spin_flip_max_abs_error": float(np.max(np.abs(probabilities - probabilities[:, flips]))),
        "translation_max_abs_error": float(np.max(np.abs(probabilities - probabilities[:, translations]))),
    }
    # Pick from SAVED development coordinates, using only coordinates, not scores.
    index = int(np.argmin(abs(parameters[:, 1] - .4) + abs(parameters[:, 2] - 1.)))
    j1, j2, h = map(float, parameters[index])
    step = 1e-5
    center_energy = explicit_energy(spins, j1, j2, h)
    derivatives = [
        (explicit_energy(spins, j1 + step, j2, h)
         - explicit_energy(spins, j1 - step, j2, h)) / (2 * step * n),
        (explicit_energy(spins, j1, j2 + step, h)
         - explicit_energy(spins, j1, j2 - step, h)) / (2 * step * n),
    ]
    values["independent_center_energy_abs_error"] = abs(center_energy - float(energies[index]))
    values["hellmann_feynman_C1_abs_error"] = abs(derivatives[0] - float(targets[index, 0]))
    values["hellmann_feynman_C2_abs_error"] = abs(derivatives[1] - float(targets[index, 1]))
    tolerances = {
        "saved_targets_max_abs_error": 1e-12,
        "normalization_max_abs_error": 1e-12,
        "spin_flip_max_abs_error": 1e-10,
        "translation_max_abs_error": 1e-10,
        "independent_center_energy_abs_error": 1e-10,
        "hellmann_feynman_C1_abs_error": 2e-7,
        "hellmann_feynman_C2_abs_error": 2e-7,
    }
    checks = {name: {"value": value, "absolute_tolerance": tolerances[name],
                     "passed": bool(np.isfinite(value) and value <= tolerances[name])}
              for name, value in values.items()}
    return {
        "status": "passed" if all(item["passed"] for item in checks.values()) else "failed",
        "purpose": "pre4d_development_physics_audit",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_path": str(folder.resolve()), "artifact_verification": verified,
        "precision": "NumPy float64; saved production probabilities, independent scalar bit arithmetic",
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
        "checks": checks,
        "hellmann_feynman": {
            "point_id": point_ids[index], "parameters": {"j1": j1, "j2": j2, "h": h},
            "central_difference_step": step, "independent_eigensolves": 5,
            "energy_derivatives_per_site": dict(zip(("C1", "C2"), derivatives)),
            "limitations": "Single development point; float64 finite-difference consistency, not an analytic proof.",
        },
        "tolerance_rationale": "Target/normalization checks are at float64 summation scale; symmetry tolerances allow eigensolver roundoff at finite gap. The 2e-7 derivative tolerance allows central-difference truncation and cancellation at step 1e-5.",
        "snapshots_generated": 0, "final_test_used": False,
        "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in
                          (str(Path(__file__).resolve().relative_to(ROOT)),
                           "quantum_latent/physics.py", "quantum_latent/protocol.py")},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    # Refuse an existing result; reruns must retain the original evidence.
    if args.output.exists() or args.output.is_symlink():
        parser.error("output already exists; choose a new evidence filename")
    result = check(args.data)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
