"""Synthetic schedules isolate pairing and failure handling, not model quality."""
import copy
import csv
import json
import math
from pathlib import Path
import tempfile
import unittest

from tests.test_stage5_summary import fixture as core_fixture
from tools.summarize_stage6 import (
    FROZEN, ROOT, digest, metric_direction, read_json, summarize, summarize_reports,
)

PROTOCOL = read_json(FROZEN / "protocol-v1.0.json")
ALL_RUNS = read_json(FROZEN / "planned-runs.json")["runs"]
CORE_RUNS = [run for run in ALL_RUNS if run["variant"] == "core"]
WARMUP_RUNS = [run for run in ALL_RUNS if run["variant"] == "warmup"]
SEEDS = PROTOCOL["training"]["training_seed_ids"]
MATCHED = SEEDS[:3]


def fixture():
    core = core_fixture()
    warm = copy.deepcopy(core)
    warm.update(purpose="stage6_warmup_experiments", final_test_eligible=False,
                planned_runs=copy.deepcopy(WARMUP_RUNS), runs={})
    warm["baselines"]["random_encoder"] = {str(seed): copy.deepcopy(core["baselines"]["random_encoder"][str(seed)])
                                           for seed in MATCHED}
    for run in WARMUP_RUNS:
        record = copy.deepcopy(core["runs"][run["run_id"].replace("warmup-", "core-", 1)])
        record["variant"] = "warmup"
        # Difference is seed dependent. A three-versus-five mean cannot reproduce it.
        offset = MATCHED.index(record["seed"]) + 1
        for evaluation in record["evaluations"].values():
            for score in (*evaluation["readout"]["scores"].values(),
                          evaluation["readout"]["128_shot_holdout_frozen_map"]):
                score["mean_standardized_rmse"] += offset
                for target in score["rmse"]:
                    score["rmse"][target] += offset
            if "distribution" in evaluation:
                for item in evaluation["distribution"]["history"]:
                    item["metrics"]["kl_p_q"] += offset
        warm["runs"][run["run_id"]] = record
    return warm, core


def aggregate(summary, schedule="warmup", entity="factorized_w32", epoch=200, metric="distribution.kl_p_q"):
    return next(row for row in summary["aggregates"] if all(row[key] == value for key, value in
                (("schedule", schedule), ("entity", entity), ("epoch", epoch), ("metric", metric))))


def contrast(summary, family="warmup_minus_core", entity="factorized_w32", epoch=200,
             metric="distribution.kl_p_q", schedule="warmup", panel=None):
    return next(row for row in summary["contrasts"] if row["family"] == family
                and row["lhs"] == {"schedule": schedule, "entity": entity, "epoch": epoch, "metric": metric}
                and (panel is None or row["panel"] == panel))


def evaluate(warm=None, core=None):
    if warm is None:
        warm, core = fixture()
    return summarize_reports(warm, core, PROTOCOL, WARMUP_RUNS, CORE_RUNS)


def write_report(directory, report, stage):
    directory.mkdir()
    manifest = read_json(FROZEN / "manifest.json")
    report.update(freeze_manifest_sha256=digest(FROZEN / "manifest.json"),
                  data_manifest_sha256=manifest["data_manifest_sha256"],
                  erratum_sha256=digest(ROOT / "work/stage4d-audit-20261031/stop-rule-erratum.json"))
    report["orchestration_sha256"] = {"tools/run_stage5.py": digest(ROOT / "tools/run_stage5.py")}
    if stage == 6:
        report["orchestration_sha256"]["tools/run_stage6.py"] = digest(ROOT / "tools/run_stage6.py")
    snapshot = directory / f"run_stage{stage}.source.py"
    snapshot.write_bytes((ROOT / f"tools/run_stage{stage}.py").read_bytes())
    (directory / "results.json").write_text(json.dumps(report))
    completion = {key: value for key, value in report.items() if key not in ("runs", "baselines", "planned_runs")}
    completion["results_sha256"] = digest(directory / "results.json")
    completion["runs"] = {key: {field: value for field, value in record.items()
                                if field not in ("history", "evaluations")} for key, record in report["runs"].items()}
    (directory / "completion.json").write_text(json.dumps(completion))


def write_fixture(root):
    warm, core = fixture()
    core_dir, warm_dir = root / "core", root / "warmup"
    write_report(core_dir, core, 5)
    warm["core_provenance"] = {"results_sha256": digest(core_dir / "results.json"),
                              "completion_sha256": digest(core_dir / "completion.json"),
                              "orchestration_snapshot_sha256": digest(core_dir / "run_stage5.source.py")}
    write_report(warm_dir, warm, 6)
    return warm_dir, core_dir


class Stage6SummaryTests(unittest.TestCase):
    def test_three_seed_pairing_and_ddof1_not_five_seed_average(self):
        summary, rows, contrasts = evaluate()
        self.assertEqual(aggregate(summary)["mean"], 4.)
        self.assertEqual(aggregate(summary)["sample_sd_ddof1"], 2.)
        self.assertEqual(aggregate(summary, schedule="core_matched")["mean"], 2.)
        self.assertEqual(aggregate(summary, schedule="core")["mean"], 3.)
        result = contrast(summary)
        self.assertEqual([row["seed"] for row in result["seed_values"]], MATCHED)
        self.assertEqual([row["value"] for row in result["seed_values"]], [1., 2., 3.])
        self.assertEqual(result["mean"], 2.)
        self.assertEqual(result["sample_sd_ddof1"], 1.)
        self.assertEqual(result["sign_counts"], {"negative": 0, "zero": 0, "positive": 3, "unavailable": 0})
        self.assertEqual(aggregate(summary, schedule="core")["sample_sd_ddof1"], math.sqrt(2.5))
        self.assertFalse(any(row["schedule"] == "core_matched" for row in rows))
        self.assertTrue(contrasts)

    def test_final_eligibility_never_promotes_warmup(self):
        summary, _, _ = evaluate()
        self.assertFalse(summary["final_test_used"])
        self.assertFalse(summary["warmup_final_test_eligible"])
        self.assertIn("six core configurations", summary["final_eligible_models"])
        for key in ("final_test_used", "final_test_eligible"):
            warm, core = fixture()
            warm[key] = True
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "final-test"):
                evaluate(warm, core)

    def test_failed_run_keeps_missing_seed_and_omits_complete_group_statistics(self):
        warm, core = fixture()
        warm["status"] = "complete_with_failures"
        warm["runs"][WARMUP_RUNS[0]["run_id"]].update(status="failed", failure="synthetic worker failure")
        summary, _, _ = evaluate(warm, core)
        self.assertEqual(summary["completed_warmup_run_count"], 8)
        self.assertEqual(len(summary["failures"]), 1)
        for result in (aggregate(summary), contrast(summary)):
            self.assertEqual(result["missing_seeds"], [MATCHED[0]])
            self.assertEqual(result["n_valid"], 2)
            self.assertIsNone(result["mean"])
            self.assertIsNone(result["sample_sd_ddof1"])
        self.assertEqual(aggregate(summary, schedule="core")["n_valid"], 5)

    def test_all_failed_warmups_still_have_all_expected_aggregate_axes(self):
        warm, core = fixture()
        warm["status"] = "complete_with_failures"
        for run in warm["runs"].values():
            run.update(status="failed", failure="synthetic worker failure")
        summary, _, _ = evaluate(warm, core)
        self.assertEqual(summary["completed_warmup_run_count"], 0)
        self.assertEqual(aggregate(summary)["n_valid"], 0)
        self.assertIsNone(contrast(summary)["mean"])
        self.assertEqual(len(summary["failures"]), 9)

    def test_unresolved_integration_preserves_diagnostic_not_scalar_estimate(self):
        warm, core = fixture()
        warm["status"] = "complete_with_unresolved"
        dist = warm["runs"][WARMUP_RUNS[0]["run_id"]]["evaluations"]["200"]["distribution"]
        dist.update(status="unresolved_integral", converged=False, selected_order=None, log_probabilities=None)
        for order in PROTOCOL["distribution_evaluation"]["quadrature_orders"][3:]:
            item = copy.deepcopy(dist["history"][-1])
            item.update(order=order, consecutive_passes=0)
            item["comparison"]["passed"] = False
            item["metrics"]["kl_p_q"] = 99999.
            dist["history"].append(item)
        summary, rows, _ = evaluate(warm, core)
        self.assertEqual(summary["unresolved_distribution_count"], 1)
        self.assertIsNone(aggregate(summary)["mean"])
        self.assertIsNone(contrast(summary)["mean"])
        self.assertFalse(any(row["value"] == 99999. for row in rows))
        self.assertEqual(aggregate(summary, metric="readout.development_holdout.rmse.C1")["n_valid"], 3)
        self.assertEqual(aggregate(summary, epoch=400)["n_valid"], 3)

    def test_missing_run_wrong_seed_or_false_status_is_rejected(self):
        for change in ("missing", "seed", "variant", "schedule", "baseline", "status", "history"):
            warm, core = fixture()
            record = warm["runs"][WARMUP_RUNS[0]["run_id"]]
            if change == "missing": del warm["runs"][WARMUP_RUNS[0]["run_id"]]
            if change == "seed": record["seed"] = SEEDS[-1]
            if change == "variant": record["variant"] = "core"
            if change == "schedule": warm["planned_runs"][0]["training_config"]["beta_schedule"] = "constant"
            if change == "baseline": warm["baselines"]["random_encoder"][str(SEEDS[-1])] = copy.deepcopy(next(iter(warm["baselines"]["random_encoder"].values())))
            if change == "status": warm["status"] = "running"
            if change == "history": record["history"].pop()
            with self.subTest(change=change), self.assertRaises(ValueError):
                evaluate(warm, core)

    def test_non_monotonic_seed_is_retained_without_expected_direction_filter(self):
        warm, core = fixture()
        run = next(run for run in WARMUP_RUNS if run["model_id"] == "short_w32" and run["seeds"]["initialization"] == MATCHED[0])
        for item in warm["runs"][run["run_id"]]["evaluations"]["200"]["distribution"]["history"]:
            item["metrics"]["kl_p_q"] = 100.
        summary, _, _ = evaluate(warm, core)
        row = next(row for row in summary["context_order_diagnostics"] if row["schedule"] == "warmup"
                   and row["epoch"] == 200 and row["metric"] == "distribution.kl_p_q" and row["seed"] == MATCHED[0])
        self.assertEqual(row["values"], [2., 100., 3.])
        self.assertEqual(row["trend"], "non_monotonic")

    def test_budget_and_measurement_contrasts_preserve_difference_direction(self):
        warm, core = fixture()
        record = core["runs"][CORE_RUNS[0]["run_id"]]
        for item in record["evaluations"]["400"]["distribution"]["history"]:
            item["metrics"]["kl_p_q"] += 5.
        record["evaluations"]["200"]["readout"]["128_shot_holdout_frozen_map"]["rmse"]["C1"] += 2.
        summary, _, _ = evaluate(warm, core)
        budget = contrast(summary, family="core_budget_400_minus_200", schedule="core", epoch=400)
        self.assertEqual(budget["seed_values"][0]["value"], 5.)
        self.assertEqual(budget["sign_counts"]["zero"], 4)
        shot = contrast(summary, family="shot_128_minus_256", schedule="core",
                        metric="readout.development_holdout_128_shots.rmse.C1")
        self.assertEqual(shot["seed_values"][0]["value"], 2.)
        self.assertEqual(shot["direction"], "lower_error_is_better")
        self.assertIn("no_quality_ordering", metric_direction("latent_dependence.pooled.delta_nll"))

    def test_shared_baselines_not_replicated_and_ar_no_readout(self):
        summary, rows, _ = evaluate()
        direct = [row for row in rows if row["entity"] == "direct" and row["metric"] == "readout.development_holdout.rmse.C1"]
        self.assertEqual(len(direct), 1)
        self.assertIsNone(direct[0]["seed"])
        self.assertFalse(any(row["entity"] == "ar_w32" and row["metric"].startswith("readout") for row in rows))
        baseline = next(row for row in summary["contrasts"] if row["lhs"]["entity"] == "direct")
        self.assertTrue(baseline["shared_baseline"])
        self.assertIsNone(baseline["mean"])
        self.assertIsNone(baseline["sample_sd_ddof1"])

    def test_complete_registered_contrast_inventory_and_unique_identity(self):
        summary, _, _ = evaluate()
        self.assertEqual(summary["contrast_spec"]["counts_by_family"], {
            "warmup_minus_core": 186, "core_budget_400_minus_200": 166, "context": 496,
            "shot_128_minus_256": 93, "within_point_minus_pooled": 36})
        self.assertEqual(len({row["contrast_id"] for row in summary["contrasts"]}), 977)
        self.assertEqual(len(summary["aggregates"]), 1184)
        self.assertEqual(len(summary["context_order_diagnostics"]), (5 * 2 + 3 + 3) * 2 * 31)

    def test_export_hashes_csv_and_no_maps_overwrite(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            warm, core = write_fixture(root)
            output = root / "summary"
            summary = summarize(warm, core, output)
            text = (output / "summary.json").read_text()
            for forbidden in ("coefficients", "features_by_point", "fitted_pca", "log_probabilities", "point_squared_errors"):
                self.assertNotIn(forbidden, text)
            self.assertEqual(summary["provenance"]["core"]["results_sha256"], digest(core / "results.json"))
            for name in ("metrics.csv", "contrasts.csv"):
                with (output / name).open(newline="") as stream:
                    self.assertTrue(list(csv.DictReader(stream)))
            with self.assertRaises(FileExistsError):
                summarize(warm, core, output)

    def test_export_rejects_tampered_original_result_completion_and_source(self):
        for change in ("results", "completion", "source", "provenance"):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                warm, core = write_fixture(root)
                if change == "results":
                    with (core / "results.json").open("a") as stream: stream.write("\n")
                elif change == "completion":
                    with (core / "completion.json").open("a") as stream: stream.write(" ")
                elif change == "source":
                    with (warm / "run_stage6.source.py").open("a") as stream: stream.write("\n")
                else:
                    report = read_json(warm / "results.json")
                    report["source_sha256"] = {}
                    (warm / "results.json").write_text(json.dumps(report))
                with self.assertRaises(ValueError):
                    summarize(warm, core, root / "summary")
                self.assertFalse((root / "summary").exists())


if __name__ == "__main__":
    unittest.main()
