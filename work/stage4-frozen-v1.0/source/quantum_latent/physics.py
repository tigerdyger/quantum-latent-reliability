"""Exact diagonalization of a periodic Pauli-spin chain (4 <= N <= 10).

H = J1 sum_i Z_i Z_(i+1) + J2 sum_i Z_i Z_(i+2) + h sum_i X_i.
Site 0 is the least significant bit; bit 0 has Pauli-Z eigenvalue +1.
The sums contain N terms each, including the repeated NNN pairs when N=4.
"""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np

TARGET_NAMES = ("C1", "C2", "m2")


def _integer(value, name: str, *, minimum: int, maximum: int | None = None) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer, not a boolean")
    value = int(value)
    if value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"{name} is outside its supported range")
    return value


def _finite_real(value, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    try:
        value = float(value)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite real number") from exc
    if not np.isfinite(value):
        raise ValueError(f"{name} must be a finite real number")
    return 0.0 if value == 0 else value


def validate_parameters(n, j1, j2, h) -> tuple[int, float, float, float]:
    return (_integer(n, "n", minimum=4, maximum=10),
            _finite_real(j1, "j1"), _finite_real(j2, "j2"), _finite_real(h, "h"))


def basis_bits(n: int) -> np.ndarray:
    """Return all computational-basis bitstrings, ordered by integer index."""
    n = _integer(n, "n", minimum=4, maximum=10)
    indices = np.arange(2**n, dtype=np.uint64)
    return ((indices[:, None] >> np.arange(n, dtype=np.uint64)) & 1).astype(np.uint8)


def diagonal_observables(n: int) -> np.ndarray:
    """Return [C1, C2, m²] for each complete Z-basis measurement outcome."""
    spins = 1.0 - 2.0 * basis_bits(n)
    return np.stack(((spins * np.roll(spins, -1, axis=1)).mean(axis=1),
                     (spins * np.roll(spins, -2, axis=1)).mean(axis=1),
                     spins.mean(axis=1) ** 2), axis=1)


def hamiltonian(n: int, j1: float, j2: float, h: float) -> np.ndarray:
    """Build the real symmetric dense Hamiltonian in the stated Pauli units."""
    n, j1, j2, h = validate_parameters(n, j1, j2, h)
    spins = 1.0 - 2.0 * basis_bits(n)
    with np.errstate(over="ignore", invalid="ignore"):
        diagonal = (j1 * (spins * np.roll(spins, -1, axis=1)).sum(axis=1)
                    + j2 * (spins * np.roll(spins, -2, axis=1)).sum(axis=1))
    if not np.all(np.isfinite(diagonal)):
        raise ValueError("Hamiltonian entries overflow float64 at these couplings")
    matrix = np.diag(diagonal)
    indices = np.arange(2**n)
    for site in range(n):
        matrix[indices, indices ^ (1 << site)] += h
    return matrix


class DegenerateGroundStateError(ValueError):
    """The chosen pure-ground-state data policy cannot resolve this point."""


@dataclass(frozen=True)
class PointSolution:
    n: int
    j1: float
    j2: float
    h: float
    probabilities: np.ndarray
    energy: float
    gap: float
    residual: float
    norm_error: float
    targets: dict[str, float]


def solve_point(n: int, j1: float, j2: float, h: float,
                *, gap_tolerance: float = 1e-8) -> PointSolution:
    """Solve one point; reject a ground-state gap <= the absolute tolerance.

    The rejection is a data policy, not a claim that such physical points are
    invalid. No arbitrary eigensolver vector or mixed state is substituted.
    """
    n, j1, j2, h = validate_parameters(n, j1, j2, h)
    gap_tolerance = _finite_real(gap_tolerance, "gap_tolerance")
    if gap_tolerance < 0:
        raise ValueError("gap_tolerance must be nonnegative")
    matrix = hamiltonian(n, j1, j2, h)
    energies, vectors = np.linalg.eigh(matrix)
    if not np.all(np.isfinite(energies)) or not np.all(np.isfinite(vectors)):
        raise ValueError("Eigensolver returned non-finite values")
    energy = float(energies[0])
    gap = float(energies[1] - energies[0])
    if gap <= gap_tolerance:
        raise DegenerateGroundStateError(
            f"Ground-state gap {gap:.6g} <= {gap_tolerance:.6g} at "
            f"n={n}, j1={j1}, j2={j2}, h={h}")
    psi = vectors[:, 0]
    residual = float(np.linalg.norm(matrix @ psi - energy * psi))
    probabilities = np.abs(psi) ** 2
    total = float(probabilities.sum())
    norm_error = abs(total - 1.0)
    if norm_error > 1e-12 or residual > 1e-10 * max(1.0, abs(energy)):
        raise ValueError(f"Ground-state numerical check failed: residual={residual}, "
                         f"normalization error={norm_error}")
    probabilities /= total
    targets = dict(zip(TARGET_NAMES, map(float, probabilities @ diagonal_observables(n))))
    probabilities.setflags(write=False)
    return PointSolution(n, j1, j2, h, probabilities, energy, gap, residual, norm_error, targets)
