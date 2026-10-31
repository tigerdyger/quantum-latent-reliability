"""Synthetic scalar fixtures test aggregation, not optimization or model quality."""
import copy
import json
import math
from pathlib import Path
import tempfile
import unittest

from tools.summarize_stage5 import FROZEN, read_json, summarize, summarize_report

PROTOCOL = read_json(FROZEN / "protocol-v1.0.json")
RUNS = [run for run in read_json(FROZEN / "planned-runs.json")["runs"] if run["variant"] == "core"]
SEEDS = PROTOCOL["training"]["training_seed_ids"]


def score(value, points, standardized=True):
    result = {"n_points": points, "target_names": ["C1", "C2", "m2"],
              "rmse": {target: value for target in ("C1", "C2", "m2")},
              "point_squared_errors": [[value ** 2] * 3] * points}
    if standardized:
        result.update(mean_standardized_rmse=value, mean_standardized_mse=value ** 2)
    return result


def readout(value, direct=False):
    return {"scores": {split: score(value, points, not direct) for split, points in
                        (("train", 35), ("validation", 7), ("development_holdout", 7))},
            "128_shot_holdout" if direct else "128_shot_holdout_frozen_map": score(value, 7, not direct),
            "frozen_probe": {"alpha": .01, "coefficients": [[777.]], "intercept": [888.]},
            "features_by_point": [[999.]], "fitted_pca": {"components": [[123.]]}}


def distribution(value, latent):
    orders = [40, 64, 96] if latent else [None]
    history = [{"order": order, "metrics": {"kl_p_q": value, "total_variation": value / 10,
                "normalization_error": 1e-9, "normalization_ok": True,
                "targets_absolute_error": {target: value / 10 for target in ("C1", "C2", "m2")}},
                "consecutive_passes": i, "comparison": None if i == 0 else
                {"kl_absolute_change": 1e-8, "q_total_variation": 1e-8, "passed": True}}
               for i, order in enumerate(orders)]
    return {"status": "empirically_converged" if latent else "exact", "converged": True,
            "selected_order": 96 if latent else None, "history": history,
            "log_probabilities": [123.], "last_log_probabilities": [456.]}


def fixture():
    manifest = read_json(FROZEN / "manifest.json")
    result = {"purpose": "stage5_core_experiments", "status": "complete",
              "main_experiments_started": True, "final_test_used": False,
              "planned_runs": copy.deepcopy(RUNS), "runs": {},
              "baselines": {"shared": {"pca": readout(.2), "direct": readout(.1, True)},
                            "random_encoder": {str(seed): readout(index + .5) for index, seed in enumerate(SEEDS)}},
              "protocol_sha256": manifest["files_sha256"]["protocol-v1.0.json"],
              "dataset_id": manifest["dataset_id"], "source_sha256": manifest["source_sha256"],
              "orchestration_sha256": {"tools/run_stage5.py": "a" * 64},
              "environment": {"python": "synthetic"}, "wall_seconds": .01}
    for run in RUNS:
        seed = run["seeds"]["initialization"]
        latent = bool(run["model_config"]["latent_dim"])
        # Full-prefix variation deliberately differs to distinguish pairing from unpaired SDs.
        index = SEEDS.index(seed) + 1
        value = index * (2 if run["model_id"] == "full_w32" else 1)
        evaluations = {}
        for epoch in (50, 100, 200, 400):
            evaluation = {"epoch": epoch, "checkpoint_sha256": "b" * 64,
                          "readout": readout(value) if latent else {"status": "not_applicable_no_latent"}}
            if epoch in (200, 400):
                effect = value if latent else 0.
                evaluation["distribution"] = distribution(value, latent)
                evaluation["latent_dependence"] = {"has_latent": latent, "rate": effect,
                    **{kind: {metric: {"mean": effect} for metric in ("delta_nll", "absolute_probability_change")}
                       for kind in ("pooled", "within_point")}}
                if not latent:
                    evaluation["no_latent_control"] = True
            evaluations[str(epoch)] = evaluation
        result["runs"][run["run_id"]] = {"status": "complete", "variant": "core",
            "model_id": run["model_id"], "seed": seed, "completed_epoch": 400,
            "history": [{"epoch": epoch} for epoch in range(1, 401)], "evaluations": evaluations,
            "resume_boundary_verified": True, "worker_seconds": 0., "evaluation_seconds": 0.}
    return result


def find_aggregate(summary, entity="factorized_w32", epoch=200, metric="distribution.kl_p_q"):
    return next(row for row in summary["aggregates"]
                if row["entity"] == entity and row["epoch"] == epoch and row["metric"] == metric)


def find_pair(summary, panel="same_width", epoch=200, metric="distribution.kl_p_q"):
    return next(row for row in summary["paired_differences"]
                if row["panel"] == panel and row["role"] == "primary"
                and row["epoch"] == epoch and row["metric"] == metric)


class Stage5SummaryTests(unittest.TestCase):
    def test_ddof1_and_matching_seed_pairing(self):
        summary, _, paired = summarize_report(fixture(), PROTOCOL, RUNS)
        self.assertEqual(summary["completed_run_count"], 30)
        aggregate = find_aggregate(summary)
        self.assertEqual(aggregate["mean"], 3.)
        self.assertAlmostEqual(aggregate["sample_sd_ddof1"], math.sqrt(2.5))
        pair = find_pair(summary)
        self.assertEqual(pair["mean"], 3.)
        self.assertAlmostEqual(pair["sample_sd_ddof1"], math.sqrt(2.5))
        self.assertEqual([entry["value"] for entry in pair["seed_values"]], [1, 2, 3, 4, 5])
        self.assertEqual(find_pair(summary, panel="matched_effective")["mean"], 3.)
        self.assertTrue(any(row["role"] == "secondary" for row in paired))

    def test_unresolved_not_in_aggregate_or_complete_pairs(self):
        report = fixture()
        report["status"] = "complete_with_unresolved"
        evaluation = report["runs"][RUNS[0]["run_id"]]["evaluations"]["200"]
        evaluation["distribution"].update(status="unresolved_integral", converged=False,
                                          selected_order=None, log_probabilities=None)
        last = evaluation["distribution"]["history"][-1]
        for order in PROTOCOL["distribution_evaluation"]["quadrature_orders"][3:]:
            item = copy.deepcopy(last)
            item.update(order=order, consecutive_passes=0)
            item["comparison"]["passed"] = False
            evaluation["distribution"]["history"].append(item)
        evaluation["distribution"]["history"][-1]["metrics"]["kl_p_q"] = 99999.
        summary, rows, _ = summarize_report(report, PROTOCOL, RUNS)
        aggregate, pair = find_aggregate(summary), find_pair(summary)
        self.assertEqual((aggregate["status"], aggregate["n_valid"]), ("incomplete", 4))
        self.assertIsNone(aggregate["mean"])
        self.assertIsNone(pair["sample_sd_ddof1"])
        self.assertEqual(pair["missing_seeds"], [SEEDS[0]])
        self.assertEqual(summary["distribution_diagnostics"][0]["history"][-1]["metrics"]["kl_p_q"], 99999.)
        self.assertFalse(any(row["value"] == 99999. for row in rows))
        self.assertEqual(find_aggregate(summary, epoch=400)["status"], "complete")

    def test_unresolved_requires_the_complete_registered_order_sequence(self):
        report = fixture()
        report["status"] = "complete_with_unresolved"
        diagnostic = report["runs"][RUNS[0]["run_id"]]["evaluations"]["200"]["distribution"]
        diagnostic.update(status="unresolved_integral", converged=False, selected_order=None,
                          log_probabilities=None)
        self.assertEqual([item["order"] for item in diagnostic["history"]], [40, 64, 96])
        with self.assertRaisesRegex(ValueError, "every registered attempted order"):
            summarize_report(report, PROTOCOL, RUNS)

    def test_normalization_failure_requires_failed_check_and_no_accepted_logq(self):
        report = fixture()
        report["status"] = "complete_with_unresolved"
        diagnostic = report["runs"][RUNS[0]["run_id"]]["evaluations"]["200"]["distribution"]
        diagnostic.update(status="normalization_failed", converged=False, selected_order=None,
                          log_probabilities=None)
        diagnostic["history"] = diagnostic["history"][:1]
        diagnostic["history"][-1]["metrics"].update(normalization_ok=False, normalization_error=.01)
        summary, _, _ = summarize_report(report, PROTOCOL, RUNS)
        self.assertEqual(summary["unresolved_distribution_count"], 1)
        self.assertIsNone(find_aggregate(summary)["mean"])
        for change in ("normalization_flag", "accepted_logq"):
            damaged = copy.deepcopy(report)
            altered = damaged["runs"][RUNS[0]["run_id"]]["evaluations"]["200"]["distribution"]
            if change == "normalization_flag":
                altered["history"][-1]["metrics"]["normalization_ok"] = True
            else:
                altered["log_probabilities"] = [123.]
            with self.subTest(change=change), self.assertRaises(ValueError):
                summarize_report(damaged, PROTOCOL, RUNS)

    def test_failed_runs_are_visible_and_no_selection(self):
        report = fixture()
        report["status"] = "complete_with_failures"
        record = report["runs"][RUNS[0]["run_id"]]
        record.update(status="failed", failure={"type": "RuntimeError", "message": "synthetic failure"})
        summary, _, _ = summarize_report(report, PROTOCOL, RUNS)
        self.assertEqual(len(summary["failures"]), 1)
        self.assertEqual(summary["completed_run_count"], 29)
        self.assertIsNone(find_pair(summary)["mean"])

    def test_all_failed_runs_still_report_planned_missing_axes(self):
        report = fixture()
        report["status"] = "complete_with_failures"
        for record in report["runs"].values():
            record.update(status="failed", failure="synthetic failure")
        summary, _, paired = summarize_report(report, PROTOCOL, RUNS)
        self.assertEqual(summary["completed_run_count"], 0)
        self.assertEqual(find_aggregate(summary)["n_valid"], 0)
        self.assertTrue(paired)

    def test_shared_baselines_are_not_pseudoreplicated_and_ar_has_no_probe(self):
        summary, rows, _ = summarize_report(fixture(), PROTOCOL, RUNS)
        shared = [row for row in rows if row["entity"] == "direct"
                  and row["metric"] == "readout.development_holdout.rmse.C1"]
        self.assertEqual(len(shared), 1)
        self.assertIsNone(shared[0]["seed"])
        self.assertFalse(any(row["entity"] in ("direct", "pca") for row in summary["aggregates"]))
        random = find_aggregate(summary, "random_encoder", None, "readout.development_holdout.rmse.C1")
        self.assertEqual(random["n_valid"], 5)
        self.assertFalse(any(row["entity"] == "ar_w32" and row["metric"].startswith("readout.") for row in rows))

    def test_rejects_missing_unknown_or_duplicate_inventory(self):
        for change in ("missing", "unknown", "duplicate"):
            report = fixture()
            if change == "missing":
                del report["runs"][RUNS[0]["run_id"]]
            elif change == "unknown":
                report["runs"]["unknown"] = copy.deepcopy(next(iter(report["runs"].values())))
            else:
                report["planned_runs"][1] = copy.deepcopy(report["planned_runs"][0])
            with self.subTest(change=change), self.assertRaises(ValueError):
                summarize_report(report, PROTOCOL, RUNS)

    def test_rejects_seed_and_epoch_and_missing_checkpoint_mismatches(self):
        for change in ("seed", "epoch", "checkpoint", "history", "resume"):
            report = fixture()
            record = report["runs"][RUNS[0]["run_id"]]
            if change == "seed": record["seed"] += 1
            if change == "epoch": record["evaluations"]["200"]["epoch"] = 400
            if change == "checkpoint": del record["evaluations"]["100"]
            if change == "history": record["history"].pop()
            if change == "resume": record["resume_boundary_verified"] = False
            with self.subTest(change=change), self.assertRaises(ValueError):
                summarize_report(report, PROTOCOL, RUNS)

    def test_rejects_unverified_convergence_and_nonfinite_metrics(self):
        for change in ("status", "order", "comparison", "finite"):
            report = fixture()
            distribution = report["runs"][RUNS[0]["run_id"]]["evaluations"]["200"]["distribution"]
            if change == "status": distribution["converged"] = False
            if change == "order": distribution["selected_order"] = 512
            if change == "comparison": distribution["history"][-1]["comparison"]["kl_absolute_change"] = .1
            if change == "finite": distribution["history"][-1]["metrics"]["kl_p_q"] = float("nan")
            with self.subTest(change=change), self.assertRaises(ValueError):
                summarize_report(report, PROTOCOL, RUNS)

    def test_rejects_running_final_test_or_false_complete(self):
        for change in ("running", "final", "false_complete"):
            report = fixture()
            if change == "running": report["status"] = "running"
            if change == "final": report["final_test_used"] = True
            if change == "false_complete":
                report["runs"][RUNS[0]["run_id"]].update(status="failed", failure="synthetic")
            with self.subTest(change=change), self.assertRaises(ValueError):
                summarize_report(report, PROTOCOL, RUNS)

    def test_export_contains_hashes_not_fitted_maps_or_snapshot_features(self):
        with tempfile.TemporaryDirectory() as temporary:
            source, output = Path(temporary) / "input", Path(temporary) / "summary"
            source.mkdir()
            (source / "results.json").write_text(json.dumps(fixture()))
            summary = summarize(source, output)
            text = (output / "summary.json").read_text()
            for forbidden in ("coefficients", "features_by_point", "fitted_pca", "log_probabilities", "point_squared_errors"):
                self.assertNotIn(forbidden, text)
            self.assertEqual(len(summary["provenance"]["results_sha256"]), 64)
            self.assertTrue((output / "metrics.csv").is_file())
            self.assertTrue((output / "paired-differences.csv").is_file())
            with self.assertRaises(FileExistsError):
                summarize(source, output)

    def test_duplicate_json_keys_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "duplicate.json"
            path.write_text('{"runs": {}, "runs": {}}')
            with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
                read_json(path)


if __name__ == "__main__":
    unittest.main()
