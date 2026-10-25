"""Small CPU-only data feasibility check. No neural network training."""
from __future__ import annotations

import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np


def hamiltonian(n: int, j1: float, j2: float, h: float):
    if n < 4 or n > 10:
        raise ValueError("This dense feasibility probe is limited to 4 <= n <= 10")
    basis = np.arange(2**n)
    spins = 1 - 2 * ((basis[:, None] >> np.arange(n)) & 1)
    diagonal = (j1 * (spins * np.roll(spins, -1, axis=1)).sum(axis=1)
                + j2 * (spins * np.roll(spins, -2, axis=1)).sum(axis=1))
    matrix = np.diag(diagonal.astype(np.float64))
    for site in range(n):
        matrix[basis, basis ^ (1 << site)] += h
    return matrix, spins


def kron_reference(n, j1, j2, h):
    identity = np.eye(2)
    pauli_z = np.diag([1., -1.])
    pauli_x = np.array([[0., 1.], [1., 0.]])

    def operator(assignments):
        value = np.array([[1.]])
        for site in reversed(range(n)):
            value = np.kron(value, assignments.get(site, identity))
        return value

    result = np.zeros((2**n, 2**n))
    for site in range(n):
        result += j1 * operator({site: pauli_z, (site + 1) % n: pauli_z})
        result += j2 * operator({site: pauli_z, (site + 2) % n: pauli_z})
        result += h * operator({site: pauli_x})
    return result


def main():
    start = time.perf_counter()
    actual, _ = hamiltonian(4, -1., .31, .73)
    reference = kron_reference(4, -1., .31, .73)
    np.testing.assert_allclose(actual, reference, atol=1e-13)
    for params, expected in [((-1., 0., 0.), -4.), ((0., 0., 1.7), -6.8)]:
        matrix, _ = hamiltonian(4, *params)
        np.testing.assert_allclose(np.linalg.eigvalsh(matrix)[0], expected, atol=1e-12)
    rows = []
    rng = np.random.default_rng(20261025)
    for n in [8, 10]:
        for j2, h in [(0., .7), (0., 1.3), (.6, .7), (.6, 1.3)]:
            tick = time.perf_counter()
            matrix, spins = hamiltonian(n, -1., j2, h)
            energies, vectors = np.linalg.eigh(matrix)
            psi = vectors[:, 0]
            probabilities = np.abs(psi)**2
            residual = float(np.linalg.norm(matrix @ psi - energies[0] * psi))
            gap = float(energies[1] - energies[0])
            np.testing.assert_allclose(probabilities.sum(), 1., atol=1e-12)
            assert residual < 1e-10 and gap > 1e-8
            c2 = (spins * np.roll(spins, -2, axis=1)).mean(axis=1)
            c2_exact = float(probabilities @ c2)
            samples = rng.choice(len(probabilities), size=4096, p=probabilities)
            c2_sample = float(c2[samples].mean())
            standard_error = float(np.sqrt(probabilities @ (c2 - c2_exact)**2 / len(samples)))
            assert abs(c2_sample - c2_exact) <= 6 * standard_error + 1e-12
            magnetization = float(probabilities @ spins.mean(axis=1))
            assert abs(magnetization) < 1e-10
            rows.append({"n": n, "j1": -1., "j2": j2, "h": h,
                         "ground_energy": float(energies[0]), "gap": gap,
                         "eigenvector_residual": residual, "magnetization_z": magnetization,
                         "c2_exact": c2_exact, "c2_sample_4096": c2_sample,
                         "sampling_standard_error": standard_error,
                         "dense_matrix_bytes": matrix.nbytes,
                         "elapsed_seconds": time.perf_counter() - tick})
    report = {"purpose": "Numerical data preflight only, not a trained model or phase diagram",
              "convention": "Periodic Pauli spins, H=j1*sum ZiZi+1+j2*sum ZiZi+2+h*sum Xi; bit0 maps to Z=+1; J1=-1 sets energy unit",
              "python_platform": platform.platform(), "numpy": np.__version__,
              "seed": 20261025, "training_runs": 0,
              "checks": ["independent Kronecker reference", "zero-field ferromagnetic limit",
                         "field-only limit", "normalization and residual", "positive finite-size gap",
                         "spin-flip symmetry", "measurement sampling mean within six standard errors"],
              "results": rows, "total_elapsed_seconds": time.perf_counter() - start,
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    output = Path(__file__).with_name("numerical_preflight.json")
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
