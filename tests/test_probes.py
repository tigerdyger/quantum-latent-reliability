"""Independent numerical and isolation checks for frozen physical readout."""
import copy
import json
import unittest

import numpy as np
import torch

from quantum_latent.models import SnapshotModel
from quantum_latent.physics import basis_bits, diagonal_observables
from quantum_latent.probes import (
    direct_observables, fit_pca, fit_ridge_probe, moment_features,
    pca_moment_features, posterior_moment_features, predict_probe, probe_metrics,
)


class MomentTests(unittest.TestCase):
    def setUp(self):
        self.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, self.old_threads)

    def test_exact_first_and_second_moments(self):
        coordinates = np.array([[[1, 2], [3, -4]], [[0, 1], [0, 3]]])
        expected = np.array([[2, -1, 5, -5, 10], [0, 2, 0, 0, 5]])
        np.testing.assert_array_equal(moment_features(coordinates), expected)

    def test_cross_moment_retains_rotation_information(self):
        coordinates = np.array([[[1, 1], [-1, -1]], [[1, -1], [-1, 1]]])
        original = moment_features(coordinates)
        np.testing.assert_array_equal(original[:, [0, 1, 2, 4]], [[0, 0, 1, 1]] * 2)
        np.testing.assert_array_equal(original[:, 3], [1, -1])
        rotation = np.array([[1, -1], [1, 1]]) / np.sqrt(2)
        rotated = moment_features(coordinates @ rotation)
        np.testing.assert_allclose(rotated[:, [2, 4]], [[2, 0], [0, 2]], atol=1e-14)
        for point in range(2):
            second = np.array([[original[point, 2], original[point, 3]],
                               [original[point, 3], original[point, 4]]])
            oracle = rotation.T @ second @ rotation
            np.testing.assert_allclose(rotated[point, 2:],
                                       [oracle[0, 0], oracle[0, 1], oracle[1, 1]], atol=1e-14)

    def test_posterior_readout_is_mean_only_and_preserves_state(self):
        model = SnapshotModel(n=4, latent_dim=2, context=2).double()
        model.train()
        model.encoder[0].eval()  # Mixed mode flags must be restored exactly.
        samples = np.random.default_rng(61).integers(0, 2, (3, 9, 4), dtype=np.uint8)
        rng_before = torch.random.get_rng_state().clone()
        numpy_before = np.random.get_state()
        weights = copy.deepcopy(model.state_dict())
        modes = [module.training for module in model.modules()]
        with torch.no_grad():
            mean, _ = model.encode(torch.tensor(samples.reshape(-1, 4), dtype=torch.float64))
        expected = moment_features(mean.numpy().reshape(3, 9, 2))
        actual = posterior_moment_features(model, samples, batch_size=7)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)
        self.assertTrue(torch.equal(rng_before, torch.random.get_rng_state()))
        numpy_after = np.random.get_state()
        self.assertEqual(numpy_before[0], numpy_after[0])
        np.testing.assert_array_equal(numpy_before[1], numpy_after[1])
        self.assertEqual(numpy_before[2:], numpy_after[2:])
        self.assertEqual(modes, [module.training for module in model.modules()])
        for key in weights:
            self.assertTrue(torch.equal(weights[key], model.state_dict()[key]))

    def test_failed_encoder_restores_modes_and_rng(self):
        model = SnapshotModel(n=4)
        model.encoder[0].eval()
        modes = [module.training for module in model.modules()]
        rng = torch.random.get_rng_state().clone()
        original = model.encode

        def fail(x):
            torch.rand(4)
            raise ValueError("synthetic encoder failure")

        model.encode = fail
        with self.assertRaisesRegex(ValueError, "synthetic encoder failure"):
            posterior_moment_features(model, np.zeros((2, 3, 4)))
        model.encode = original
        self.assertEqual(modes, [module.training for module in model.modules()])
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))

    def test_ar_readout_is_not_applicable(self):
        model = SnapshotModel(n=4, latent_dim=0, context=3)
        with self.assertRaisesRegex(ValueError, "not applicable"):
            posterior_moment_features(model, np.zeros((2, 3, 4)))
        other = SnapshotModel(n=4, latent_dim=3)
        with self.assertRaisesRegex(ValueError, "latent_dim=2"):
            posterior_moment_features(other, np.zeros((2, 3, 4)))

    def test_malformed_moments_and_snapshots_rejected(self):
        for bad in ([], np.zeros((1, 0, 2)), np.zeros((2, 3)), np.zeros((2, 3, 3)),
                    [[[np.nan, 1]]], [[[np.inf, 2]]], [[[1j, 1]]], [[["1", "2"]]]):
            with self.subTest(bad=str(bad)), self.assertRaises(ValueError):
                moment_features(bad)
        with self.assertRaisesRegex(ValueError, "overflowed"):
            moment_features(np.full((1, 1, 2), 1e200))
        model = SnapshotModel(n=4)
        for bad in (np.zeros((2, 4)), np.zeros((2, 3, 5)), np.full((2, 3, 4), .5)):
            with self.assertRaises(ValueError):
                posterior_moment_features(model, bad)
        for bad_batch in (0, True, 1.5):
            with self.assertRaises(ValueError):
                posterior_moment_features(model, np.zeros((2, 3, 4)), batch_size=bad_batch)


class RidgeTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(308)
        self.x = rng.normal(size=(11, 5))
        self.y = self.x[:, :3] * [2, 3, 4] + [7, -1, 2]
        self.xv = rng.normal(size=(4, 5))
        self.yv = self.xv[:, :3] * [2, 3, 4] + [7, -1, 2]

    def test_mean_mse_ridge_scale_has_analytic_solution(self):
        x = np.array([[-1.], [1.]])
        y = np.array([[8., 8., -6.], [12., -2., 2.]])
        probe = fit_ridge_probe(x, y, [[0]], [[10, 3, -2]], alphas=[2])
        np.testing.assert_allclose(probe["coefficients"], [[1 / 3, -1 / 3, 1 / 3]], atol=1e-15)
        np.testing.assert_allclose(probe["intercept"], [0, 0, 0], atol=1e-15)
        np.testing.assert_allclose(predict_probe(probe, [[.5]]),
                                   [[10 + 1 / 3, 3 - 5 / 6, -2 + 2 / 3]], atol=1e-14)
        # Duplicating all training rows preserves a MEAN-MSE ridge solution.
        duplicated = fit_ridge_probe(np.tile(x, (7, 1)), np.tile(y, (7, 1)),
                                     [[0]], [[10, 3, -2]], alphas=[2])
        np.testing.assert_allclose(duplicated["coefficients"], probe["coefficients"], atol=1e-15)

    def test_regularization_selection_matches_augmented_least_squares_oracle(self):
        alphas = [.001, .01, .1, 1, 10]
        probe = fit_ridge_probe(self.x, self.y, self.xv, self.yv, alphas=alphas)
        xmean, xstd = self.x.mean(0), self.x.std(0)
        ymean, ystd = self.y.mean(0), self.y.std(0)
        train = np.column_stack(((self.x - xmean) / xstd, np.ones(len(self.x))))
        val = np.column_stack(((self.xv - xmean) / xstd, np.ones(len(self.xv))))
        standardized_y = (self.y - ymean) / ystd
        scores = {}
        solutions = {}
        for alpha in alphas:
            regularizer = np.column_stack((np.eye(5) * np.sqrt(len(self.x) * alpha), np.zeros(5)))
            augmented_x = np.vstack((train, regularizer))
            augmented_y = np.vstack((standardized_y, np.zeros((5, 3))))
            coeff = np.linalg.lstsq(augmented_x, augmented_y, rcond=None)[0]
            scores[alpha] = np.mean((val @ coeff - (self.yv - ymean) / ystd) ** 2)
            solutions[alpha] = coeff
        selected = min(alphas, key=lambda alpha: (scores[alpha], -alpha))
        self.assertEqual(probe["alpha"], selected)
        for entry in probe["validation_scores"]:
            self.assertAlmostEqual(entry["mean_standardized_mse"], scores[entry["alpha"]], places=12)
        np.testing.assert_allclose(probe["coefficients"], solutions[selected][:-1], atol=1e-12)
        np.testing.assert_allclose(probe["intercept"], solutions[selected][-1], atol=1e-12)

    def test_validation_changes_do_not_leak_into_fitted_scalers_or_coefficients(self):
        first = fit_ridge_probe(self.x, self.y, self.xv, self.yv, alphas=[.1])
        second = fit_ridge_probe(self.x, self.y, self.xv + 1000, self.yv - 100, alphas=[.1])
        for field in ("feature_mean", "feature_scale", "target_mean", "target_scale", "coefficients", "intercept"):
            np.testing.assert_array_equal(first[field], second[field])
        self.assertFalse(first["refit_train_plus_validation"])
        self.assertEqual(first["n_train_points"], 11)
        self.assertNotEqual(first["validation_mean_standardized_mse"], second["validation_mean_standardized_mse"])
        np.testing.assert_array_equal(first["target_mean"], self.y.mean(0))

    def test_constant_features_yield_training_mean_with_unpenalized_intercept(self):
        x = np.full((11, 5), 13.0)
        probe = fit_ridge_probe(x, self.y, np.full((4, 5), 13.), self.yv)
        np.testing.assert_array_equal(probe["feature_scale"], [1e-8] * 5)
        np.testing.assert_array_equal(probe["coefficients"], np.zeros((5, 3)))
        np.testing.assert_allclose(predict_probe(probe, [[13] * 5]), [self.y.mean(0)], atol=1e-14)

    def test_constant_targets_floor_and_exact_tie_choose_largest_alpha(self):
        y = np.tile([2., -3., 7.], (11, 1))
        yv = np.tile([2., -3., 7.], (4, 1))
        probe = fit_ridge_probe(self.x, y, self.xv, yv, alphas=[.1, 10, 1, .001, 10])
        self.assertEqual(probe["alpha"], 10)
        self.assertEqual(len(probe["validation_scores"]), 4)
        np.testing.assert_array_equal(probe["target_scale"], [1e-8] * 3)
        np.testing.assert_array_equal(predict_probe(probe, self.xv), yv)

    def test_serialization_and_128_shot_feature_change_keep_map_frozen(self):
        rng = np.random.default_rng(7)
        coords = rng.normal(size=(15, 256, 2))
        full = moment_features(coords)
        half = moment_features(coords[:, :128])
        targets = rng.normal(size=(15, 3))
        probe = fit_ridge_probe(full[:11], targets[:11], full[11:], targets[11:])
        payload = json.dumps(probe, allow_nan=False)
        restored = json.loads(payload)
        np.testing.assert_array_equal(predict_probe(probe, full), predict_probe(restored, full))
        np.testing.assert_array_equal(predict_probe(probe, half), predict_probe(restored, half))
        self.assertFalse(np.array_equal(predict_probe(probe, full), predict_probe(probe, half)))
        self.assertEqual(payload, json.dumps(probe, allow_nan=False))

    def test_metric_units_and_equal_point_weighting(self):
        predicted = np.array([[1, 2, 3], [3, 4, 5]])
        targets = np.zeros_like(predicted)
        result = probe_metrics(predicted, targets, target_scale=[2, 3, 4])
        expected_rmse = np.sqrt([5, 10, 17])
        np.testing.assert_allclose(list(result["rmse"].values()), expected_rmse)
        self.assertAlmostEqual(result["mean_standardized_rmse"], np.mean(expected_rmse / [2, 3, 4]))
        self.assertAlmostEqual(result["mean_standardized_mse"], np.mean(np.array([5, 10, 17]) / [4, 9, 16]))
        self.assertEqual(result["n_points"], 2)
        self.assertNotIn("mean_standardized_mse", probe_metrics(predicted, targets))

    def test_shape_nonfinite_and_alpha_validation(self):
        for bad in ([], np.zeros((0, 5)), np.zeros((2, 3, 5)), np.full((2, 5), np.nan)):
            with self.assertRaises(ValueError):
                fit_ridge_probe(bad, self.y, self.xv, self.yv)
        for bad in ([], [0], [-1], [np.nan], [np.inf], [True], [10**400], 1):
            with self.assertRaises(ValueError):
                fit_ridge_probe(self.x, self.y, self.xv, self.yv, alphas=bad)
        for y, xv, yv in ((self.y[:, :2], self.xv, self.yv),
                          (self.y, self.xv[:, :4], self.yv),
                          (self.y, self.xv, self.yv[:2])):
            with self.assertRaises(ValueError):
                fit_ridge_probe(self.x, y, xv, yv)
        with self.assertRaises(ValueError):
            fit_ridge_probe(self.x, self.y, self.xv, self.yv, scale_floor=0)

    def test_corrupted_frozen_maps_and_metric_inputs_rejected(self):
        probe = fit_ridge_probe(self.x, self.y, self.xv, self.yv)
        for field, replacement in (("feature_scale", [0] * 5),
                                   ("target_names", ["m2", "C2", "C1"]),
                                   ("coefficients", [[1] * 3]),
                                   ("intercept", [np.inf] * 3),
                                   ("target_mean", [1, 2])):
            bad = copy.deepcopy(probe)
            bad[field] = replacement
            with self.assertRaises(ValueError):
                predict_probe(bad, self.xv)
        for bad in ({}, {"schema": "frozen_ridge_probe_v1"}):
            with self.assertRaises(ValueError):
                predict_probe(bad, self.xv)
        with self.assertRaises(ValueError):
            predict_probe(probe, self.xv[:, :3])
        for scale in ([0, 1, 1], [1, 1], [1, 1, np.nan]):
            with self.assertRaises(ValueError):
                probe_metrics(self.yv, self.yv, target_scale=scale)
        with self.assertRaisesRegex(ValueError, "RMSE"):
            probe_metrics(np.full((3, 3), 1e154), np.zeros((3, 3)))


class BaselineTests(unittest.TestCase):
    def test_pca_matches_covariance_eigenspace_and_freezes_training_mean(self):
        # Unequal variances, no tie between the second and third directions.
        train = np.array([[0, 0, 0, 1]] * 8 + [[1, 0, 0, 1]] * 8
                         + [[0, 1, 0, 1]] * 3 + [[1, 1, 0, 1]] * 3
                         + [[0, 0, 1, 1]] + [[1, 0, 1, 1]], dtype=np.uint8)
        pca = fit_pca(train)
        original = json.dumps(pca, allow_nan=False)
        signed = 2 * train.astype(float) - 1
        centered = signed - signed.mean(0)
        eigenvalues, eigenvectors = np.linalg.eigh(centered.T @ centered)
        expected_projection = eigenvectors[:, -2:] @ eigenvectors[:, -2:].T
        components = np.asarray(pca["components"])
        np.testing.assert_allclose(components.T @ components, expected_projection, atol=1e-13)
        np.testing.assert_allclose(np.asarray(pca["singular_values"]) ** 2, eigenvalues[-2:][::-1], atol=1e-13)
        np.testing.assert_array_equal(pca["mean"], signed.mean(0))
        for row in components:
            self.assertGreaterEqual(row[np.argmax(np.abs(row))], 0)
        readout = np.tile([[1, 1, 1, 0]], (2, 8, 1))
        expected = moment_features((2 * readout - 1 - signed.mean(0)) @ components.T)
        np.testing.assert_allclose(pca_moment_features(pca, readout), expected, atol=1e-14)
        self.assertEqual(original, json.dumps(pca, allow_nan=False))
        np.testing.assert_array_equal(pca_moment_features(pca, readout),
                                      pca_moment_features(json.loads(original), readout))

    def test_pca_constant_training_inputs_are_finite_and_repeatable(self):
        train = np.zeros((9, 4), dtype=np.uint8)
        first = fit_pca(train)
        self.assertEqual(first, fit_pca(train))
        np.testing.assert_array_equal(pca_moment_features(first, train[None]), np.zeros((1, 5)))

    def test_direct_physical_definitions_and_square_before_averaging(self):
        samples = np.array([
            [[0, 0, 0, 0], [1, 1, 1, 1]],
            [[0, 1, 0, 1], [1, 0, 1, 0]],
            [[0, 0, 1, 1], [1, 1, 0, 0]],
        ])
        np.testing.assert_array_equal(direct_observables(samples), [[1, 1, 1], [-1, 1, 0], [0, -1, 0]])
        # In row zero ensemble magnetization is zero but m² is one.
        self.assertEqual(float((1 - 2 * samples[0]).mean()), 0.)
        self.assertEqual(direct_observables(samples)[0, 2], 1.)

    def test_all_basis_direct_observables_match_exact_physics_interface(self):
        for sites in (4, 5, 8):
            snapshots = basis_bits(sites)
            measured = direct_observables(snapshots[:, None, :])
            np.testing.assert_array_equal(measured, diagonal_observables(sites))
            np.testing.assert_allclose(direct_observables(snapshots[None]), [[0, 0, 1 / sites]], atol=1e-15)

    def test_baseline_shape_binary_and_fitted_pca_validation(self):
        for bad in (np.zeros((1, 4)), np.zeros((2, 1)), np.zeros((2, 3, 4)), np.full((3, 4), 2)):
            with self.assertRaises(ValueError):
                fit_pca(bad)
        pca = fit_pca(np.zeros((4, 4)))
        for bad in ({}, {"schema": "frozen_snapshot_pca_v1", "input_transform": "2 * bit - 1"},
                    {**pca, "components": np.zeros((2, 4)).tolist()},
                    {**pca, "mean": [0, 0, 0]}):
            with self.assertRaises(ValueError):
                pca_moment_features(bad, np.zeros((2, 3, 4)))
        for bad in (np.zeros((3, 4)), np.zeros((2, 3, 3)), np.full((2, 3, 4), .5)):
            with self.assertRaises(ValueError):
                direct_observables(bad)


if __name__ == "__main__":
    unittest.main()
