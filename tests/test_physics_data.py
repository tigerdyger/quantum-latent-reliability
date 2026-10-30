"""Offline numerical and data-isolation checks, with no neural-network training."""
from __future__ import annotations

import copy
import inspect
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quantum_latent.data import (SPLIT_NAMES, build_development_data, point_id,
                                 sample_point, split_points)
from quantum_latent.physics import (DegenerateGroundStateError, basis_bits,
                                    diagonal_observables, hamiltonian, solve_point)


def kron_reference(n, j1, j2, h):
    """Independent site-operator construction in site-0-LSB order."""
    identity = np.eye(2)
    z = np.diag([1.0, -1.0])
    x = np.array([[0.0, 1.0], [1.0, 0.0]])

    def operator(assignments):
        matrix = np.ones((1, 1))
        for site in reversed(range(n)):
            matrix = np.kron(matrix, assignments.get(site, identity))
        return matrix

    matrix = np.zeros((2**n, 2**n))
    for site in range(n):
        matrix += j1 * operator({site: z, (site + 1) % n: z})
        matrix += j2 * operator({site: z, (site + 2) % n: z})
        matrix += h * operator({site: x})
    return matrix


def small_config():
    return {"schema_version": 1, "purpose": "development_only", "n": 4, "j1": -1.0,
            "points": [{"j2": j2, "h": h} for j2 in [0.0, 0.3] for h in [0.6, 1.0, 1.6]],
            "shots_per_point": 256, "measurement_seed": 20261026, "split_seed": 183,
            "split_counts": {"train": 3, "validation": 1, "development_holdout": 2},
            "gap_tolerance": 1e-8}


class PhysicsTests(unittest.TestCase):
    def test_hamiltonian_matches_independent_kron_and_is_hermitian(self):
        for n in [4, 5]:
            with self.subTest(n=n):
                actual = hamiltonian(n, -1.0, 0.31, 0.73)
                np.testing.assert_allclose(actual, kron_reference(n, -1.0, 0.31, 0.73),
                                           atol=1e-13, rtol=0)
                np.testing.assert_array_equal(actual, actual.T)

    def test_field_only_limit(self):
        for h in [1.7, -1.7]:
            with self.subTest(h=h):
                result = solve_point(4, 0.0, 0.0, h)
                self.assertAlmostEqual(result.energy, -4 * abs(h))
                self.assertAlmostEqual(result.gap, 2 * abs(h))
                np.testing.assert_allclose(result.probabilities, np.full(16, 1 / 16),
                                           atol=1e-14, rtol=0)
                self.assertAlmostEqual(result.targets["C1"], 0.0)
                self.assertAlmostEqual(result.targets["C2"], 0.0)
                self.assertAlmostEqual(result.targets["m2"], 1 / 4)

    def test_zero_field_ferromagnetic_energy_and_degeneracy_rejection(self):
        energies = np.linalg.eigvalsh(hamiltonian(4, -1.0, 0.0, 0.0))
        np.testing.assert_allclose(energies[:2], [-4.0, -4.0], atol=1e-14)
        with self.assertRaises(DegenerateGroundStateError):
            solve_point(4, -1.0, 0.0, 0.0)
        with self.assertRaises(DegenerateGroundStateError):
            solve_point(4, 0.0, 0.0, 1.0, gap_tolerance=3.0)

    def test_ground_state_numerical_checks_and_spin_flip_symmetry(self):
        result = solve_point(8, -1.0, 0.6, 0.7)
        self.assertGreater(result.gap, 1e-8)
        self.assertLess(result.residual, 1e-10)
        self.assertLess(result.norm_error, 1e-12)
        self.assertAlmostEqual(result.probabilities.sum(), 1.0)
        self.assertTrue(np.all(result.probabilities >= 0))
        np.testing.assert_allclose(result.probabilities, result.probabilities[::-1],
                                   atol=1e-12, rtol=0)
        for name in ["C1", "C2"]:
            self.assertLessEqual(abs(result.targets[name]), 1.0)
        self.assertGreaterEqual(result.targets["m2"], 0.0)
        self.assertLessEqual(result.targets["m2"], 1.0)

    def test_bit_order_and_observable_definitions(self):
        bits = basis_bits(4)
        self.assertEqual(bits.dtype, np.uint8)
        np.testing.assert_array_equal(bits[[0, 1, 2, 5, 15]],
            [[0, 0, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0], [1, 0, 1, 0], [1, 1, 1, 1]])
        values = diagonal_observables(4)
        np.testing.assert_allclose(values[[0, 1, 3, 5, 15]],
            [[1, 1, 1], [0, 0, 0.25], [0, -1, 0], [-1, 1, 0], [1, 1, 1]])
        # A mixture has <m>=0 but <m²>=1; do not square <m> instead.
        probability = np.zeros(16)
        probability[[0, 15]] = 0.5
        self.assertAlmostEqual(float(probability @ values[:, 2]), 1.0)

    def test_invalid_physics_arguments_fail_explicitly(self):
        for n in [True, 3, 11, 4.0, "4"]:
            with self.subTest(n=n), self.assertRaises(ValueError):
                hamiltonian(n, -1, 0, 1)
        for value in [True, "1", float("nan"), float("inf"), complex(1, 0)]:
            for position in range(3):
                args = [-1.0, 0.3, 0.7]
                args[position] = value
                with self.subTest(value=value, position=position), self.assertRaises(ValueError):
                    hamiltonian(4, *args)
        with self.assertRaises(ValueError):
            hamiltonian(4, 1e308, 1e308, 0.0)
        for tolerance in [-1.0, True, float("nan")]:
            with self.subTest(tolerance=tolerance), self.assertRaises(ValueError):
                solve_point(4, -1, 0.3, 0.7, gap_tolerance=tolerance)


class DataTests(unittest.TestCase):
    def test_point_identity_normalizes_numeric_type_and_negative_zero(self):
        self.assertEqual(point_id(4, -1, 0, 1), point_id(np.int64(4), -1.0, -0.0, 1.0))
        self.assertEqual(point_id(4, -1.0, 0.3, 0.7), point_id(4, -1.0, 0.3, 0.7))
        self.assertNotEqual(point_id(4, -1, 0, 1), point_id(5, -1, 0, 1))
        self.assertNotEqual(point_id(4, -1, 0, 1), point_id(4, -1, 1e-15, 1))

    def test_sampling_reproducibility_prefix_and_seed_independence(self):
        probability = np.full(16, 1 / 16)
        identity = point_id(4, 0, 0, 1)
        first = sample_point(probability, 256, 100, identity)
        np.testing.assert_array_equal(first, sample_point(probability, 256, 100, identity))
        np.testing.assert_array_equal(first, sample_point(probability, 257, 100, identity)[:256])
        self.assertFalse(np.array_equal(first, sample_point(probability, 256, 101, identity)))
        self.assertFalse(np.array_equal(first, sample_point(probability, 256, 100,
                                                            point_id(4, 0, 0, 2))))
        self.assertEqual(first.dtype, np.uint8)

    def test_sampling_preserves_joint_outcomes(self):
        probability = np.zeros(16)
        probability[[0, 15]] = 0.5
        samples = sample_point(probability, 1024, 44, "correlated-example")
        self.assertTrue(np.all((samples == 0).all(axis=1) | (samples == 1).all(axis=1)))
        self.assertTrue(np.any(samples == 0))
        self.assertTrue(np.any(samples == 1))

    def test_sample_observables_within_six_standard_errors(self):
        solved = solve_point(8, -1, 0.6, 0.7)
        shots = 16384
        samples = sample_point(solved.probabilities, shots, 20261026,
                               point_id(8, -1, 0.6, 0.7))
        indices = samples.astype(np.uint64) @ (2 ** np.arange(8, dtype=np.uint64))
        observables = diagonal_observables(8)
        exact = solved.probabilities @ observables
        variance = solved.probabilities @ ((observables - exact) ** 2)
        error = np.abs(observables[indices].mean(axis=0) - exact)
        self.assertTrue(np.all(error <= 6 * np.sqrt(variance / shots) + 1e-12))

    def test_split_invariant_to_input_order_and_exhaustive_disjoint(self):
        ids = [f"point-{index:02}" for index in range(20)]
        counts = {"train": 12, "validation": 4, "development_holdout": 4}
        first = split_points(ids, 10, counts)
        self.assertEqual(first, split_points(list(reversed(ids)), 10, counts))
        self.assertNotEqual(first, split_points(ids, 11, counts))
        union = set()
        for name in SPLIT_NAMES:
            self.assertEqual(len(first[name]), counts[name])
            self.assertFalse(union.intersection(first[name]))
            union.update(first[name])
        self.assertEqual(union, set(ids))

    def test_build_shapes_model_input_and_no_mutation(self):
        config = small_config()
        before = copy.deepcopy(config)
        result = build_development_data(config)
        self.assertEqual(config, before)
        arrays = result["arrays"]
        self.assertEqual(arrays["samples"].shape, (6, 256, 4))
        self.assertEqual(arrays["samples"].dtype, np.uint8)
        self.assertEqual(arrays["probabilities"].shape, (6, 16))
        self.assertEqual(arrays["targets"].shape, (6, 3))
        self.assertEqual(arrays["parameters"].shape, (6, 3))
        self.assertEqual(arrays["point_ids"].tolist(), sorted(arrays["point_ids"].tolist()))
        selected = np.concatenate([arrays[f"{name}_indices"] for name in SPLIT_NAMES])
        np.testing.assert_array_equal(np.sort(selected), np.arange(6))
        self.assertEqual(result["metadata"]["model_input"], "samples only; no parameters or evaluation targets")
        self.assertEqual(result["metadata"]["target_names"], ["C1", "C2", "m2"])
        self.assertNotIn("test_indices", arrays)

    def test_build_order_and_shot_count_invariants(self):
        config = small_config()
        first = build_development_data(config)
        config["points"].reverse()
        reordered = build_development_data(config)
        self.assertEqual(first["metadata"], reordered["metadata"])
        for name in first["arrays"]:
            np.testing.assert_array_equal(first["arrays"][name], reordered["arrays"][name])
        config["shots_per_point"] = 257
        more = build_development_data(config)
        for name in first["arrays"]:
            value = more["arrays"][name]
            if name == "samples":
                value = value[:, :256]
            np.testing.assert_array_equal(first["arrays"][name], value)

    def test_build_measurement_seed_cannot_change_split(self):
        config = small_config()
        first = build_development_data(config)["arrays"]
        config["measurement_seed"] += 1
        second = build_development_data(config)["arrays"]
        for name in first:
            if name != "samples":
                np.testing.assert_array_equal(first[name], second[name])
        self.assertFalse(np.array_equal(first["samples"], second["samples"]))

    def test_build_split_seed_cannot_change_samples(self):
        config = small_config()
        first = build_development_data(config)["arrays"]
        config["split_seed"] += 1
        second = build_development_data(config)["arrays"]
        for name in first:
            if not name.endswith("_indices"):
                np.testing.assert_array_equal(first[name], second[name])
        self.assertTrue(any(not np.array_equal(first[f"{name}_indices"], second[f"{name}_indices"])
                            for name in SPLIT_NAMES))

    def test_no_training_seed_in_data_interface(self):
        for function in [sample_point, split_points, build_development_data]:
            self.assertNotIn("training_seed", inspect.signature(function).parameters)
        config = small_config()
        config["training_seed"] = 999
        with self.assertRaisesRegex(ValueError, "Unknown config fields"):
            build_development_data(config)
        # Global NumPy state is also not an implicit training-seed input.
        np.random.seed(123)
        first = build_development_data(small_config())["arrays"]["samples"]
        np.random.seed(987)
        np.random.random(1234)
        second = build_development_data(small_config())["arrays"]["samples"]
        np.testing.assert_array_equal(first, second)

    def test_invalid_sampling_and_splits(self):
        p = np.full(16, 1 / 16)
        for shots in [0, -1, True, 2.0]:
            with self.subTest(shots=shots), self.assertRaises(ValueError):
                sample_point(p, shots, 0, "id")
        for seed in [-1, True, 1.0, 2**64]:
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                sample_point(p, 10, seed, "id")
            with self.subTest(split_seed=seed), self.assertRaises(ValueError):
                split_points(["a", "b", "c"], seed, dict.fromkeys(SPLIT_NAMES, 1))
        for invalid in [np.ones(16), np.full(15, 1 / 15), p.reshape(4, 4),
                        np.full(16, np.nan), np.array([-0.1] + [1.1 / 15] * 15),
                        np.full(16, "0.0625"), p.astype(complex)]:
            with self.subTest(probabilities=str(invalid)), self.assertRaises(ValueError):
                sample_point(invalid, 10, 0, "id")
        for ids in [[], ["a", "a", "b"], ["a", "b", ""], "abc"]:
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                split_points(ids, 0, dict.fromkeys(SPLIT_NAMES, 1))
        for counts in [{"train": 1, "validation": 1, "test": 1},
                       {"train": 1, "validation": 1, "development_holdout": 0},
                       {"train": True, "validation": 1, "development_holdout": 1},
                       dict.fromkeys(SPLIT_NAMES, 2)]:
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                split_points(["a", "b", "c"], 0, counts)

    def test_invalid_build_config_and_duplicate_physical_points(self):
        changes = [
            {"purpose": "final_test"}, {"schema_version": True}, {"schema_version": 2},
            {"n": True}, {"shots_per_point": False}, {"measurement_seed": -1},
            {"split_seed": 1.2}, {"gap_tolerance": -1}, {"points": []},
            {"points": [{"j2": 0.0, "h": 1.0, "target": 2}]},
            {"points": [{"j2": 0.0, "h": 1.0}] * 6},
            {"points": [{"j2": 0.0, "h": 1.0}, {"j2": -0.0, "h": 1.0}] +
                       [{"j2": 0.1 * i, "h": 1.0} for i in range(1, 5)]},
        ]
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                build_development_data({**small_config(), **change})


if __name__ == "__main__":
    unittest.main()
