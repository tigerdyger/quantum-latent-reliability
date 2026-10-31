"""Independent artifact-audit arithmetic and failure handling, using synthetic data."""
import copy
import json
from pathlib import Path
import statistics
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from tools import verify_stage5 as verifier


class Stage5VerificationTests(unittest.TestCase):
    def distribution_fixture(self, unresolved=False):
        probabilities = np.full((35, 256), 1 / 256)
        log_q = np.full(256, -np.log(256))
        metrics = verifier.independent_distribution(log_q, probabilities, 2e-5)
        orders = [40, 64, 96, 128, 192, 256, 384, 512]
        history = [{"order": order, "metrics": copy.deepcopy(metrics),
                    "comparison": None if i == 0 else {
                        "kl_absolute_change": 0., "q_total_variation": .1 if unresolved else 0.,
                        "passed": not unresolved}, "consecutive_passes": 0 if unresolved else i}
                   for i, order in enumerate(orders if unresolved else orders[:3])]
        distribution = {"status": "unresolved_integral" if unresolved else "empirically_converged",
                        "converged": not unresolved, "selected_order": None if unresolved else 96,
                        "log_probabilities": None if unresolved else log_q.tolist(),
                        "last_log_probabilities": log_q.tolist(), "history": history}
        protocol = {"distribution_evaluation": {"quadrature_orders": orders,
                    "normalization_abs_tolerance": 2e-5, "acceptance_requires_both": {
                        "KL_successive_absolute_change": 1e-4, "successive_Q_total_variation": 1e-4}}}
        return probabilities, log_q, distribution, protocol

    def test_independent_state_sums_match_uniform_physical_limit(self):
        probabilities, log_q, _, _ = self.distribution_fixture()
        computed = verifier.independent_distribution(log_q, probabilities, 2e-5)
        self.assertAlmostEqual(computed["kl_p_q"], 0.)
        self.assertAlmostEqual(computed["total_variation"], 0.)
        self.assertAlmostEqual(computed["targets_exact"]["C1"], 0.)
        self.assertAlmostEqual(computed["targets_exact"]["C2"], 0.)
        self.assertAlmostEqual(computed["targets_exact"]["m2"], 1 / 8)
        self.assertEqual(computed["target_point_count"], 35)
        self.assertTrue(computed["normalization_ok"])
        unnormalized = verifier.independent_distribution(log_q + np.log(.9), probabilities, 2e-5)
        self.assertFalse(unnormalized["normalization_ok"])
        self.assertAlmostEqual(unnormalized["normalization_error"], .1)
        self.assertAlmostEqual(unnormalized["kl_p_q"], -np.log(.9))

    def test_distribution_recomputes_saved_scores_and_rejects_corruption(self):
        probabilities, _, distribution, protocol = self.distribution_fixture()
        audit = verifier.Audit()
        metrics = verifier.verify_distribution(distribution, probabilities, protocol, True, audit)
        self.assertAlmostEqual(metrics["distribution.kl_p_q"], 0.)
        self.assertEqual(audit.counts["accepted_distribution_evaluations"], 1)
        distribution["history"][-1]["metrics"]["total_variation"] = .5
        with self.assertRaisesRegex(ValueError, "distribution: values differ"):
            verifier.verify_distribution(distribution, probabilities, protocol, True, verifier.Audit())

    def test_unresolved_distribution_retains_diagnostic_but_has_no_selected_scores(self):
        probabilities, log_q, distribution, protocol = self.distribution_fixture(True)
        audit = verifier.Audit()
        metrics = verifier.verify_distribution(distribution, probabilities, protocol, True, audit)
        self.assertTrue(all(value is None for value in metrics.values()))
        self.assertEqual(audit.counts["unresolved_integrals"], 1)
        distribution["log_probabilities"] = log_q.tolist()
        with self.assertRaisesRegex(ValueError, "unresolved result exposes"):
            verifier.verify_distribution(distribution, probabilities, protocol, True, verifier.Audit())

    def test_quadrature_tv_rejects_invalid_values_at_every_comparison(self):
        invalid = [-1e-9, float("nan"), float("inf"), -float("inf"),
                   False, True, "0", None, [], {}]
        # Include both terminal states. NaN/inf must not be allowed to masquerade
        # as ordinary failed tolerance checks in an unresolved integration.
        for unresolved in (False, True):
            probabilities, _, original, protocol = self.distribution_fixture(unresolved)
            for index in (1, len(original["history"]) - 1):
                for value in invalid:
                    bad = copy.deepcopy(original)
                    bad["history"][index]["comparison"]["q_total_variation"] = value
                    with self.subTest(unresolved=unresolved, index=index, value=value), \
                            self.assertRaises(ValueError):
                        verifier.verify_distribution(bad, probabilities, protocol, True, verifier.Audit())

    def test_quadrature_tv_accepts_zero_and_finite_nonnegative_values(self):
        for value in (0, 0., 5e-5, 1e-4):
            probabilities, _, distribution, protocol = self.distribution_fixture()
            for item in distribution["history"][1:]:
                item["comparison"]["q_total_variation"] = value
            with self.subTest(value=value):
                metrics = verifier.verify_distribution(distribution, probabilities, protocol, True, verifier.Audit())
                self.assertAlmostEqual(metrics["distribution.kl_p_q"], 0.)
        probabilities, _, distribution, protocol = self.distribution_fixture(True)
        # A finite positive value above tolerance is valid diagnostic evidence,
        # although it correctly prevents selection of a final distribution.
        metrics = verifier.verify_distribution(distribution, probabilities, protocol, True, verifier.Audit())
        self.assertTrue(all(value is None for value in metrics.values()))

    def test_readout_reconstructs_rmse_and_training_scaled_scores(self):
        arrays = {"point_ids": np.array([f"p{i}" for i in range(7)]),
                  "targets": np.arange(21, dtype=float).reshape(7, 3),
                  "train_indices": np.array([0, 1, 2]), "validation_indices": np.array([3, 4]),
                  "development_holdout_indices": np.array([5, 6])}
        scale = arrays["targets"][:3].std(axis=0)
        def score(n):
            errors = np.tile([1., 4., 9.], (n, 1))
            return {"n_points": n, "target_names": list(verifier.TARGETS),
                    "point_squared_errors": errors.tolist(), "rmse": {"C1": 1., "C2": 2., "m2": 3.},
                    "mean_standardized_rmse": float((np.array([1., 2., 3.]) / scale).mean()),
                    "mean_standardized_mse": float((errors / scale ** 2).mean())}
        readout = {"point_ids": arrays["point_ids"].tolist(), "features_by_point": np.zeros((7, 5)).tolist(),
                   "frozen_probe": {"coefficients": np.zeros((5, 3)).tolist(), "intercept": [0.] * 3,
                                    "target_scale": scale.tolist()},
                   "scores": {"train": score(3), "validation": score(2), "development_holdout": score(2)},
                   "128_shot_holdout_frozen_map": score(2)}
        values = verifier.verify_readout(readout, arrays, verifier.Audit())
        self.assertEqual(values["readout.development_holdout.rmse.C2"], 2.)
        readout["scores"]["development_holdout"]["rmse"]["C2"] = 8.
        with self.assertRaisesRegex(ValueError, "readout_rmse"):
            verifier.verify_readout(readout, arrays, verifier.Audit())

    def test_mc_statistics_use_repeats_and_equal_weight_points(self):
        matrix = np.arange(140, dtype=float).reshape(20, 7)
        summary = {"mean": matrix.mean(axis=1).mean(), "per_point_mean": matrix.mean(axis=0),
                   "mc_std": matrix.mean(axis=1).std(ddof=1), "per_point_mc_std": matrix.std(axis=0, ddof=1)}
        self.assertEqual(verifier.verify_mc_summary(summary, matrix, verifier.Audit()), float(matrix.mean()))
        summary["mc_std"] = matrix.mean(axis=1).std(ddof=0)
        with self.assertRaisesRegex(ValueError, "latent_mc"):
            verifier.verify_mc_summary(summary, matrix, verifier.Audit())

    def test_seed_statistics_check_all_values_ddof1_and_missing_values(self):
        seeds = [1, 2, 3, 4, 5]
        expected = {seed: float(seed) for seed in seeds}
        row = {"n_expected": 5, "n_valid": 5, "missing_seeds": [], "status": "complete",
               "seed_values": [{"seed": seed, "value": expected[seed]} for seed in seeds],
               "mean": 3., "sample_sd_ddof1": statistics.stdev(expected.values())}
        verifier.verify_seed_statistics(row, expected, seeds, verifier.Audit())
        row["sample_sd_ddof1"] = float(np.std(list(expected.values())))
        with self.assertRaisesRegex(ValueError, "summary_sample_sd"):
            verifier.verify_seed_statistics(row, expected, seeds, verifier.Audit())
        expected[5] = None
        row.update(n_valid=4, missing_seeds=[5], status="incomplete", mean=None, sample_sd_ddof1=None)
        row["seed_values"][-1]["value"] = None
        verifier.verify_seed_statistics(row, expected, seeds, verifier.Audit())
        row["mean"] = 2.5
        with self.assertRaisesRegex(ValueError, "incomplete five-seed"):
            verifier.verify_seed_statistics(row, expected, seeds, verifier.Audit())

    def test_tensor_state_equality_checks_optimizer_rng_and_histories(self):
        state = {"model": torch.tensor([1., 2.]), "optimizer": {0: {"moment": torch.tensor([3.])}},
                 "rng": torch.tensor([1, 2], dtype=torch.uint8), "history": [{"epoch": 1}]}
        self.assertTrue(verifier.tensor_state_equal(state, copy.deepcopy(state)))
        changed = copy.deepcopy(state)
        changed["optimizer"][0]["moment"][0] = 9.
        self.assertFalse(verifier.tensor_state_equal(state, changed))

    def test_cli_retains_failure_and_refuses_to_overwrite_prior_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "audit.json"
            args = ["--input", "unused", "--summary", "unused", "--output", str(output)]
            with patch.object(verifier, "verify", side_effect=ValueError("synthetic mismatch")), \
                    self.assertRaisesRegex(ValueError, "synthetic"):
                verifier.main(args)
            saved = output.read_bytes()
            self.assertEqual(json.loads(saved)["status"], "failed")
            with self.assertRaises(FileExistsError):
                verifier.main(args)
            self.assertEqual(saved, output.read_bytes())


if __name__ == "__main__":
    unittest.main()
