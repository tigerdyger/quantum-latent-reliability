"""Synthetic/oracle checks for distribution integration and latent interventions."""
from __future__ import annotations

import copy
import json
import math
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quantum_latent.evaluation import (
    _gauss_hermite_2d, converged_marginal, derangement_indices,
    distribution_metrics, latent_dependence, marginal_distribution,
)
from quantum_latent.models import SnapshotModel


def fixture_model(*, latent_dim=2, context=3):
    with torch.random.fork_rng():
        torch.manual_seed(183)
        return SnapshotModel(n=4, latent_dim=latent_dim, context=context,
                             encoder_width=5, decoder_width=3).double()


def synthetic_bank():
    return np.array([[[0, 0, 0, 0], [1, 0, 0, 0], [1, 1, 0, 0]],
                     [[1, 1, 1, 1], [0, 1, 1, 1], [0, 0, 1, 1]]], dtype=np.uint8)


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_hermite_rule_has_independent_standard_normal_moments(self):
        # These exact Gaussian moments catch missing sqrt(2) and 1/pi factors.
        nodes, log_weights = _gauss_hermite_2d(3)
        weights = np.exp(log_weights)
        self.assertAlmostEqual(float(weights.sum()), 1.0, places=14)
        for axis in (0, 1):
            self.assertAlmostEqual(float(weights @ nodes[:, axis]), 0.0, places=14)
            self.assertAlmostEqual(float(weights @ nodes[:, axis] ** 2), 1.0, places=14)
            self.assertAlmostEqual(float(weights @ nodes[:, axis] ** 4), 3.0, places=13)
        self.assertAlmostEqual(float(weights @ (nodes[:, 0] * nodes[:, 1])), 0.0, places=14)
        self.assertAlmostEqual(float(weights @ (nodes[:, 0] ** 2 * nodes[:, 1] ** 2)), 1.0, places=14)

    def test_high_order_hermite_preserves_gaussian_moments_and_independence(self):
        # Analytic standard-normal moments, independent of either quadrature
        # implementation. No network is evaluated at these high orders.
        for order in (192, 256, 384, 512):
            nodes, log_weights = _gauss_hermite_2d(order)
            weights = np.exp(log_weights)
            with self.subTest(order=order):
                self.assertEqual(nodes.shape, (order ** 2, 2))
                self.assertEqual(log_weights.dtype, np.float64)
                self.assertTrue(np.isfinite(nodes).all())
                self.assertAlmostEqual(float(weights.sum()), 1., places=13)
                for axis in (0, 1):
                    actual = [float(weights @ nodes[:, axis] ** power) for power in (1, 2, 4, 6, 8)]
                    np.testing.assert_allclose(actual, [0., 1., 3., 15., 105.], atol=2e-14, rtol=3e-13)
                self.assertAlmostEqual(float(weights @ (nodes[:, 0] * nodes[:, 1])), 0., places=13)
                self.assertAlmostEqual(float(weights @ (nodes[:, 0] ** 2 * nodes[:, 1] ** 4)), 3., places=12)
                # E exp(a Z1 + b Z2) = exp((a^2 + b^2)/2) for independent normals.
                actual_mgf = float(weights @ np.exp(.2 * nodes[:, 0] - .3 * nodes[:, 1]))
                self.assertAlmostEqual(actual_mgf, math.exp(.065), places=13)

    def test_low_order_scipy_rule_matches_original_numpy_measure(self):
        for order in (1, 3, 40, 128):
            nodes, log_weights = _gauss_hermite_2d(order)
            old_nodes, old_weights = np.polynomial.hermite.hermgauss(order)
            x, y = np.meshgrid(old_nodes, old_nodes, indexing="ij")
            expected_nodes = math.sqrt(2.) * np.column_stack((x.ravel(), y.ravel()))
            expected_log_weights = (np.log(old_weights)[:, None] + np.log(old_weights)[None, :]
                                    - math.log(math.pi)).ravel()
            with self.subTest(order=order):
                np.testing.assert_allclose(nodes, expected_nodes, atol=5e-14, rtol=0)
                np.testing.assert_allclose(log_weights, expected_log_weights, atol=4e-12, rtol=0)
                np.testing.assert_allclose(np.exp(log_weights), np.exp(expected_log_weights), atol=5e-16, rtol=0)

    def test_high_order_zero_tail_weights_are_not_floored_and_logs_stay_usable(self):
        _, log_weights = _gauss_hermite_2d(512)
        self.assertTrue(np.isneginf(log_weights).any())
        self.assertFalse(np.isnan(log_weights).any())
        self.assertFalse(np.isposinf(log_weights).any())
        self.assertEqual(float(np.exp(log_weights[np.isneginf(log_weights)]).sum()), 0.)
        self.assertAlmostEqual(float(np.logaddexp.reduce(log_weights)), 0., places=12)
        # Tiny conditional probabilities vanish if multiplied in probability
        # space; their log-domain weighted sum still equals the constant.
        self.assertEqual(math.exp(-1000.), 0.)
        self.assertAlmostEqual(float(np.logaddexp.reduce(log_weights - 1000.)), -1000., places=10)

    def test_log_accumulation_handles_entire_zero_weight_chunks(self):
        model = fixture_model()
        nodes = np.zeros((4, 2))
        log_weights = np.array([-np.inf, -math.log(2.), -math.log(2.), -np.inf])
        constant = -4 * math.log(2.)
        with patch("quantum_latent.evaluation._gauss_hermite_2d", return_value=(nodes, log_weights)), \
                patch.object(model, "conditional_log_prob", side_effect=lambda x, z: x.new_full((len(x),), constant)) as conditional:
            result = marginal_distribution(model, order=512, chunk_size=16)
        # One whole zero-weight node precedes any positive contribution, and
        # another follows it. Neither may introduce NaN or a probability floor.
        self.assertEqual(conditional.call_count, 4)
        self.assertTrue(np.isfinite(result).all())
        np.testing.assert_allclose(result, constant, atol=1e-15, rtol=0)

    def test_bad_quadrature_nodes_weights_and_mass_are_rejected_without_rescaling(self):
        valid_nodes = np.array([-1., 1.])
        valid_weights = np.full(2, math.sqrt(2 * math.pi) / 2)
        cases = [(np.array([np.nan, 1.]), valid_weights),
                 (valid_nodes[:1], valid_weights),
                 (valid_nodes, np.array([-1., 1.])),
                 (valid_nodes, np.zeros(2)),
                 (valid_nodes, np.array([np.inf, 1.])),
                 (valid_nodes, valid_weights * .8)]
        for nodes, weights in cases:
            with self.subTest(nodes=nodes, weights=weights), \
                    patch("quantum_latent.evaluation.roots_hermitenorm", return_value=(nodes, weights)), \
                    self.assertRaises(FloatingPointError):
                _gauss_hermite_2d(2)

    def test_orders_above_supported_high_order_budget_are_rejected_before_evaluation(self):
        model = fixture_model()
        with patch.object(model, "conditional_log_prob") as conditional:
            with self.assertRaises(ValueError):
                _gauss_hermite_2d(513)
            with self.assertRaises(ValueError):
                marginal_distribution(model, order=513)
            with self.assertRaises(ValueError):
                converged_marginal(model, np.full(16, 1 / 16), orders=(128, 256, 513))
        conditional.assert_not_called()

    def test_zero_network_is_uniform_for_ar_vae_and_disabled_latent(self):
        for latent_dim in (0, 2):
            model = fixture_model(latent_dim=latent_dim)
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.zero_()
            for disabled in (False, True):
                actual = marginal_distribution(model, order=6, chunk_size=31, disable_latent=disabled)
                np.testing.assert_allclose(actual, -4 * np.log(2), atol=3e-15, rtol=0)
                self.assertAlmostEqual(float(np.exp(actual).sum()), 1.0, places=14)

    def test_ar_probability_matches_independent_scalar_network_and_lsb_order(self):
        model = fixture_model(latent_dim=0)
        with torch.no_grad():
            model.w1.copy_(torch.arange(model.w1.numel()).reshape_as(model.w1) / 100)
            model.b1.fill_(0.2)
            model.w2.copy_(torch.tensor([[0.2, 0.4, -0.3]]).expand(4, -1))
            model.b2.copy_(torch.tensor([-0.8, 0.7, 0.3, -0.1]))
        expected = []
        for integer in range(16):
            bits = [(integer >> site) & 1 for site in range(4)]
            probability = 1.0
            for site in range(4):
                logit = float(model.b2[site].detach())
                for hidden in range(3):
                    value = float(model.b1[site, hidden].detach())
                    for previous in range(site):
                        value += (2 * bits[previous] - 1) * float(model.w1[site, previous, hidden].detach())
                    logit += math.tanh(value) * float(model.w2[site, hidden].detach())
                bit_probability = 1 / (1 + math.exp(-logit))
                probability *= bit_probability if bits[site] else 1 - bit_probability
            expected.append(probability)
        actual = np.exp(marginal_distribution(model, chunk_size=3))
        np.testing.assert_allclose(actual, expected, atol=1e-15, rtol=1e-13)
        self.assertAlmostEqual(sum(expected), 1.0, places=14)

    def test_correlated_latent_marginal_matches_independent_dense_integral(self):
        model = fixture_model(context=0)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            # Sites 0 and 1 share z0; sites 2 and 3 remain fair Bernoulli.
            model.w1[:2, 4, 0] = 0.6
            model.w2[:2, 0] = 1.3
        grid = np.linspace(-10.0, 10.0, 20001)
        density = np.exp(-grid**2 / 2) / np.sqrt(2 * np.pi)
        probability = 1 / (1 + np.exp(-1.3 * np.tanh(0.6 * grid)))
        expected = []
        for integer in range(16):
            factors = [probability if (integer >> bit) & 1 else 1 - probability for bit in (0, 1)]
            expected.append(np.trapezoid(density * factors[0] * factors[1] * 0.25, grid))
        actual = np.exp(marginal_distribution(model, order=40, chunk_size=255))
        np.testing.assert_allclose(actual, expected, atol=5e-10, rtol=0)
        self.assertGreater(actual[0], 1 / 16)
        self.assertLess(actual[1], 1 / 16)

    def test_pair_batch_bound_and_chunk_independence(self):
        model = fixture_model()
        lengths = []
        original = model.conditional_log_prob

        def checked(x, z, **kwargs):
            lengths.append(len(x))
            return original(x, z, **kwargs)

        with patch.object(model, "conditional_log_prob", side_effect=checked):
            small = marginal_distribution(model, order=4, chunk_size=7)
        self.assertLessEqual(max(lengths), 7)
        large = marginal_distribution(model, order=4, chunk_size=1024)
        np.testing.assert_allclose(small, large, atol=2e-15, rtol=0)

    def test_marginal_restores_modes_state_dtype_and_global_rng_even_after_error(self):
        model = fixture_model().float()
        model.encoder[0].eval()
        modes = [part.training for part in model.modules()]
        state = copy.deepcopy(model.state_dict())
        rng = torch.get_rng_state().clone()
        marginal_distribution(model, order=3)
        self.assertEqual([part.training for part in model.modules()], modes)
        self.assertEqual(model.w1.dtype, torch.float32)
        torch.testing.assert_close(torch.get_rng_state(), rng, atol=0, rtol=0)
        for key, value in state.items():
            torch.testing.assert_close(model.state_dict()[key], value, atol=0, rtol=0)
        with patch.object(model, "conditional_log_prob", side_effect=RuntimeError("synthetic failure")):
            with self.assertRaisesRegex(RuntimeError, "synthetic failure"):
                marginal_distribution(model, order=3)
        self.assertEqual([part.training for part in model.modules()], modes)

    def test_metrics_match_delta_vs_uniform_known_kl_tv_and_observables(self):
        point_mass = np.zeros(16)
        point_mass[0] = 1
        metrics = distribution_metrics(point_mass, np.full(16, -np.log(16)))
        self.assertAlmostEqual(metrics["kl_p_q"], np.log(16), places=14)
        self.assertAlmostEqual(metrics["total_variation"], 15 / 16, places=14)
        self.assertEqual(metrics["targets_exact"], {"C1": 1.0, "C2": 1.0, "m2": 1.0})
        np.testing.assert_allclose(list(metrics["targets_model"].values()), [0, 0, 0.25], atol=1e-15)
        np.testing.assert_allclose(list(metrics["targets_absolute_error"].values()), [1, 1, 0.75], atol=1e-15)
        self.assertTrue(metrics["normalization_ok"])

    def test_metrics_average_physical_points_equally_without_probability_floor(self):
        probabilities = np.zeros((2, 16))
        probabilities[0, 0] = probabilities[1, 5] = 1
        metrics = distribution_metrics(probabilities, np.full(16, -np.log(16)))
        self.assertEqual(metrics["target_point_count"], 2)
        self.assertEqual(metrics["targets_exact"], {"C1": 0.0, "C2": 1.0, "m2": 0.5})
        q = np.ones(16) / 15
        q[0] = 0
        with np.errstate(divide="ignore"):
            metrics = distribution_metrics(probabilities, np.log(q))
        self.assertTrue(np.isinf(metrics["kl_p_q"]))
        self.assertTrue(metrics["normalization_ok"])

    def test_normalization_failure_is_not_renormalized(self):
        p = np.ones(16) / 16
        metrics = distribution_metrics(p, np.log(p * 0.8))
        self.assertFalse(metrics["normalization_ok"])
        self.assertAlmostEqual(metrics["normalization_error"], 0.2, places=14)
        self.assertAlmostEqual(metrics["kl_p_q"], -np.log(0.8), places=14)
        self.assertAlmostEqual(metrics["total_variation"], 0.1, places=14)

    def test_probability_inputs_reject_lossy_or_non_numeric_coercion(self):
        p = np.full(16, 1 / 16)
        log_q = np.full(16, -np.log(16))
        # A complex distribution previously lost its imaginary part and was
        # reported as a perfect match after only a ComplexWarning.
        for dtype in (complex, str, object):
            bad_p = p.astype(dtype)
            bad_q = log_q.astype(dtype)
            if dtype is complex:
                bad_p += 0.01j
                bad_q += 0.01j
            with self.subTest(input="exact_probabilities", dtype=dtype), \
                    self.assertRaisesRegex(ValueError, "real numeric"):
                distribution_metrics(bad_p, log_q)
            with self.subTest(input="log_q", dtype=dtype), \
                    self.assertRaisesRegex(ValueError, "real numeric"):
                distribution_metrics(p, bad_q)
            with self.subTest(input="quadrature target", dtype=dtype), \
                    self.assertRaisesRegex(ValueError, "real numeric"):
                converged_marginal(fixture_model(), bad_p)

    def test_point_mixture_preserves_count_and_matches_preaveraged_scores(self):
        probabilities = np.zeros((35, 16))
        probabilities[np.arange(35), np.arange(35) % 16] = 1
        log_q = np.full(16, -np.log(16))
        points = distribution_metrics(probabilities, log_q)
        mixture = distribution_metrics(probabilities.mean(0), log_q)
        self.assertEqual(points.pop("target_point_count"), 35)
        self.assertEqual(mixture.pop("target_point_count"), 1)
        self.assertEqual(points, mixture)

    def test_convergence_requires_two_passes_and_selects_earliest_order(self):
        model = fixture_model()
        log_q = np.full(16, -np.log(16))
        with patch("quantum_latent.evaluation.marginal_distribution", return_value=log_q) as integrate:
            result = converged_marginal(model, np.ones(16) / 16, orders=(2, 3, 4, 5))
        self.assertTrue(result["converged"])
        self.assertEqual(result["selected_order"], 4)
        self.assertEqual(integrate.call_count, 3)
        self.assertEqual([row["consecutive_passes"] for row in result["history"]], [0, 1, 2])

    def test_failed_comparison_resets_streak_and_normalization_is_not_convergence(self):
        model = fixture_model()
        p = np.ones(16) / 16
        alternate = p.copy()
        alternate[0] += 0.03
        alternate[1] -= 0.03
        with patch("quantum_latent.evaluation.marginal_distribution",
                   side_effect=[np.log(p), np.log(p), np.log(alternate), np.log(alternate), np.log(alternate)]):
            result = converged_marginal(model, p, orders=(2, 3, 4, 5, 6))
        self.assertEqual(result["selected_order"], 6)
        self.assertEqual([row["consecutive_passes"] for row in result["history"]], [0, 1, 0, 1, 2])
        with patch("quantum_latent.evaluation.marginal_distribution",
                   side_effect=[np.log(p), np.log(alternate), np.log(p), np.log(alternate)]):
            result = converged_marginal(model, p, orders=(2, 3, 4, 5))
        self.assertEqual(result["status"], "unresolved_integral")
        self.assertFalse(result["converged"])
        self.assertIsNone(result["log_probabilities"])
        self.assertIsNone(result["selected_order"])
        self.assertTrue(all(row["metrics"]["normalization_ok"] for row in result["history"]))

    def test_convergence_reports_normalization_failure_and_ar_exact_path(self):
        p = np.ones(16) / 16
        with patch("quantum_latent.evaluation.marginal_distribution", return_value=np.log(p * 0.8)):
            result = converged_marginal(fixture_model(), p)
        self.assertEqual(result["status"], "normalization_failed")
        self.assertIsNone(result["log_probabilities"])
        self.assertEqual(len(result["history"]), 1)
        for latent_dim, disabled in ((0, False), (2, True)):
            result = converged_marginal(fixture_model(latent_dim=latent_dim), p, disable_latent=disabled)
            self.assertEqual(result["status"], "exact")
            self.assertEqual(len(result["history"]), 1)
            self.assertIsNone(result["selected_order"])

    def test_derangements_are_bijective_and_have_no_self_donors(self):
        rng = np.random.default_rng(183)
        for size in (2, 3, 4, 17, 100):
            for _ in range(20):
                donors = derangement_indices(size, rng)
                np.testing.assert_array_equal(np.sort(donors), np.arange(size))
                self.assertTrue(np.all(donors != np.arange(size)))

    def test_disabled_latent_and_ar_are_exact_negative_controls_rate_is_separate(self):
        for latent_dim, disabled in ((2, True), (0, False)):
            result = latent_dependence(fixture_model(latent_dim=latent_dim), synthetic_bank(),
                                       seed=99, mc_repeats=3, chunk_size=2, disable_latent=disabled)
            for pool in ("pooled", "within_point"):
                self.assertEqual(result[pool]["delta_nll"]["mean"], 0.0)
                self.assertEqual(result[pool]["absolute_probability_change"]["mean"], 0.0)
                self.assertEqual(result[pool]["delta_nll"]["mc_std"], 0.0)
            if latent_dim:
                self.assertGreater(result["rate"], 0.0)
            else:
                self.assertEqual(result["rate"], 0.0)
            json.dumps(result, allow_nan=False)

    def test_intervention_matches_hand_oracle_keeps_prefix_and_whole_vector(self):
        model = fixture_model()
        samples = np.array([[[0, 0, 0, 0], [0, 0, 0, 0]],
                            [[1, 1, 1, 1], [1, 1, 1, 1]]], dtype=np.uint8)

        def encode(x):
            return torch.stack((2 * x[:, 0] - 1, x[:, 1] - 0.5), -1), x.new_zeros((len(x), 2))

        def decode(x, z, **kwargs):
            # z's two coordinates must travel together. Prefix contributes
            # only to sites 1..3 and must remain the recipient's actual bit.
            score = z[:, 0] + 2 * z[:, 1]
            logits = score[:, None].expand(-1, 4).clone()
            logits[:, 1:] += (0.3 * (2 * x[:, 0] - 1))[:, None]
            return logits

        def donors(size, rng):
            return np.array([2, 3, 0, 1]) if size == 4 else np.array([1, 0])

        with patch.object(model, "encode", side_effect=encode), \
                patch.object(model, "reparameterize", side_effect=lambda mean, logvar, **kw: mean), \
                patch.object(model, "decode", side_effect=decode), \
                patch("quantum_latent.evaluation.derangement_indices", side_effect=donors):
            result = latent_dependence(model, samples, seed=17, mc_repeats=2, chunk_size=2)
        # Four original logit magnitudes: 2, 2.3, 2.3, 2.3. After swapping
        # latent vectors, signed correct-class logits: -2, -1.7, -1.7, -1.7.
        expected_delta = math.log1p(math.exp(2)) + 3 * math.log1p(math.exp(1.7))
        expected_delta -= math.log1p(math.exp(-2)) + 3 * math.log1p(math.exp(-2.3))
        sigmoid = lambda x: 1 / (1 + math.exp(-x))
        expected_probability = (sigmoid(2) - sigmoid(-2)
                                + 3 * (sigmoid(2.3) - sigmoid(-1.7))) / 4
        self.assertAlmostEqual(result["pooled"]["delta_nll"]["mean"], expected_delta, places=13)
        self.assertAlmostEqual(result["pooled"]["absolute_probability_change"]["mean"], expected_probability, places=13)
        self.assertEqual(result["within_point"]["delta_nll"]["mean"], 0.0)
        self.assertEqual(result["within_point"]["absolute_probability_change"]["mean"], 0.0)
        self.assertAlmostEqual(result["rate"], 0.625, places=14)

    def test_signed_negative_delta_and_point_aggregation_are_preserved(self):
        model = fixture_model()
        samples = np.zeros((2, 2, 4), dtype=np.uint8)
        samples[1, :, :] = 1

        def encode(x):
            mean = x.new_zeros((len(x), 2))
            mean[:, 0] = 3 * x[:, 0] - 1  # Different point magnitudes.
            return mean, torch.zeros_like(mean)

        def decode(x, z, **kwargs):
            return -z[:, :1].expand(-1, 4)

        with patch.object(model, "encode", side_effect=encode), \
                patch.object(model, "reparameterize", side_effect=lambda mean, logvar, **kw: mean), \
                patch.object(model, "decode", side_effect=decode), \
                patch("quantum_latent.evaluation.derangement_indices",
                      side_effect=lambda size, rng: np.array([2, 3, 0, 1]) if size == 4 else np.array([1, 0])):
            result = latent_dependence(model, samples, seed=42, mc_repeats=3)
        expected_points = [4 * (math.log1p(math.exp(-2)) - math.log1p(math.exp(1))),
                           4 * (math.log1p(math.exp(-1)) - math.log1p(math.exp(2)))]
        np.testing.assert_allclose(result["pooled"]["delta_nll"]["per_point_mean"], expected_points,
                                   rtol=0, atol=2e-15)
        self.assertAlmostEqual(result["pooled"]["delta_nll"]["mean"], np.mean(expected_points), places=14)
        self.assertLess(result["pooled"]["delta_nll"]["mean"], 0.0)
        for row in result["repeats"]:
            self.assertAlmostEqual(row["pooled"]["delta_nll"], np.mean(expected_points), places=14)
        self.assertEqual(result["rate_per_point"], [0.5, 2.0])
        self.assertEqual(result["rate"], 1.25)

    def test_dependence_repeatability_global_rng_and_model_state_are_unchanged(self):
        model = fixture_model().float()
        model.encoder[2].eval()
        modes = [part.training for part in model.modules()]
        state = copy.deepcopy(model.state_dict())
        torch_rng = torch.get_rng_state().clone()
        numpy_rng = np.random.get_state()
        first = latent_dependence(model, synthetic_bank(), seed=123, mc_repeats=3, chunk_size=3)
        second = latent_dependence(model, synthetic_bank(), seed=123, mc_repeats=3, chunk_size=3)
        self.assertEqual(first, second)
        self.assertEqual([part.training for part in model.modules()], modes)
        self.assertEqual(model.w1.dtype, torch.float32)
        torch.testing.assert_close(torch.get_rng_state(), torch_rng, atol=0, rtol=0)
        after = np.random.get_state()
        self.assertEqual(numpy_rng[0], after[0])
        np.testing.assert_array_equal(numpy_rng[1], after[1])
        self.assertEqual(numpy_rng[2:], after[2:])
        for key, value in state.items():
            torch.testing.assert_close(model.state_dict()[key], value, atol=0, rtol=0)
        self.assertGreater(first["pooled"]["absolute_probability_change"]["mean"], 0)
        self.assertGreater(first["pooled"]["delta_nll"]["mc_std"], 0)

    def test_finite_logits_with_overflowing_nll_are_rejected(self):
        model = fixture_model().float()
        model.encoder[0].eval()
        modes = [part.training for part in model.modules()]

        def enormous_logits(x, z, **kwargs):
            return torch.full_like(x, torch.finfo(x.dtype).max / 2)

        with patch.object(model, "decode", side_effect=enormous_logits):
            with self.assertRaisesRegex(FloatingPointError, "NLL"):
                latent_dependence(model, np.zeros((1, 2, 4), dtype=np.uint8), seed=1, mc_repeats=1)
        self.assertEqual([part.training for part in model.modules()], modes)

    def test_invalid_inputs_and_nonfinite_decoder_fail_explicitly(self):
        model = fixture_model()
        for kwargs in ({"order": True}, {"order": 0}, {"order": 513}, {"chunk_size": 0},
                       {"disable_latent": 1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                marginal_distribution(model, **kwargs)
        for orders in ((), (4, 4), (4, 3)):
            with self.subTest(orders=orders), self.assertRaises(ValueError):
                converged_marginal(model, np.ones(16) / 16, orders=orders)
        for bad in (np.zeros(16), np.ones(17) / 17, np.full(16, np.nan)):
            with self.assertRaises(ValueError):
                distribution_metrics(bad, np.full(len(bad), -np.log(len(bad))))
        for bad in (synthetic_bank()[0], synthetic_bank()[:, :1],
                    np.full((2, 2, 4), 0.5), {"samples": synthetic_bank()},
                    np.full((2, 2, 4), 1 + 1e-12), np.full((2, 2, 4), "x")):
            with self.assertRaises(ValueError):
                latent_dependence(model.float(), bad, seed=1)
        with self.assertRaises(ValueError):
            latent_dependence(model, synthetic_bank(), seed=-1)
        with self.assertRaises(ValueError):
            latent_dependence(model, synthetic_bank(), seed=1, mc_repeats=0)
        with self.assertRaises(ValueError):
            derangement_indices(1, np.random.default_rng(1))
        with patch.object(model, "conditional_log_prob", side_effect=lambda x, z: x.new_full((len(x),), float("nan"))):
            with self.assertRaises(FloatingPointError):
                marginal_distribution(model, order=2)


if __name__ == "__main__":
    unittest.main()
