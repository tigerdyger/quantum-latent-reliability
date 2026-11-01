"""Read-only Stage-7 verifier audit; corrupt temporary copies, never originals."""
from collections import defaultdict
import copy
import csv
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from quantum_latent.protocol import json_bytes, sha256_bytes, write_json
from tools.check_stage4d import digest, read_json
from tools.summarize_stage7 import summarize, metric_direction
from tools.verify_stage7 import Audit, check_summary, verify
from tools.verify_stage5 import verify_dependence

ORIGINAL = ROOT / "work/stage7-final-20261101/run-01"
SUMMARY = ROOT / "work/stage7-final-20261101/summary"
AUDIT_DIR = Path(__file__).resolve().parent
RUN_ID = "core-short_w32-seed2026110102"


def mc_summary(matrix):
    values = np.asarray(matrix, dtype=float)
    rows = values.mean(1)
    return {"mean": float(rows.mean()), "per_point_mean": values.mean(0).tolist(),
            "mc_std": float(rows.std(ddof=1)),
            "per_point_mc_std": values.std(0, ddof=1).tolist()}


def negative_rate(dep):
    dep["rate_per_point"] = [-0.25] * dep["points"]
    dep["rate"] = -0.25


def impossible_probability_change(dep):
    for r in dep["repeats"]:
        r["pooled"]["absolute_probability_change_per_point"] = [1.25] * dep["points"]
        r["pooled"]["absolute_probability_change"] = 1.25
    dep["pooled"]["absolute_probability_change"] = mc_summary(
        [r["pooled"]["absolute_probability_change_per_point"] for r in dep["repeats"]])


def negative_nll(dep):
    for r in dep["repeats"]:
        r["original_nll_per_point"] = [-1.0] * dep["points"]
    dep["original_nll"] = mc_summary([r["original_nll_per_point"] for r in dep["repeats"]])


def missing_nll_points(dep):
    for r in dep["repeats"]:
        r["original_nll_per_point"] = r["original_nll_per_point"][:1]
    dep["original_nll"] = mc_summary([r["original_nll_per_point"] for r in dep["repeats"]])


def gate_result(action):
    started = time.perf_counter()
    try:
        result = action()
        return {"accepted": True, "returned_status": result.get("status") if isinstance(result, dict) else None,
                "seconds": time.perf_counter() - started}
    except Exception as error:
        return {"accepted": False, "error_type": type(error).__name__, "error": str(error),
                "seconds": time.perf_counter() - started}


def report_with_refreshed_receipt(report, folder):
    folder.mkdir()
    write_json(folder / "results.json", report)
    compact = {k: v for k, v in report.items() if k not in ("runs", "baselines", "planned_runs")}
    compact["results_sha256"] = digest(folder / "results.json")
    compact["runs"] = {k: {field: value for field, value in row.items() if field != "evaluations"}
                       for k, row in report["runs"].items()}
    write_json(folder / "completion.json", compact)


def main():
    torch.set_num_threads(1)
    report = read_json(ORIGINAL / "results.json")
    summary = read_json(SUMMARY / "summary.json")
    seal = read_json(report["paths"]["seal"])
    original_hashes = {str(p.relative_to(ROOT)): digest(p) for p in
                       (ORIGINAL / "results.json", ORIGINAL / "completion.json",
                        SUMMARY / "summary.json", SUMMARY / "metrics.csv", SUMMARY / "contrasts.csv")}
    dependence = report["runs"][RUN_ID]["evaluations"]["200"]["latent_dependence"]
    results = {"scope": "temporary-copy verifier audit; no training, new final data, or source edits",
               "verifier_sha256": digest(ROOT / "tools/verify_stage7.py"),
               "original_hashes_before": original_hashes, "helper_counterexamples": {},
               "summary_metadata_counterexamples": {}, "full_verifier_counterexamples": {}}

    for name, mutation in (("negative_kl_rate", negative_rate),
                           ("absolute_probability_change_above_one", impossible_probability_change),
                           ("negative_original_bernoulli_nll", negative_nll),
                           ("one_original_nll_point_while_declaring_36", missing_nll_points)):
        altered = copy.deepcopy(dependence)
        mutation(altered)
        results["helper_counterexamples"][name] = gate_result(lambda:
            verify_dependence(altered, True, {"development_holdout_indices": np.arange(36)},
                              dependence["seed"], Audit()))

    groups = defaultdict(dict)
    with (SUMMARY / "metrics.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            epoch = int(row["epoch"]) if row["epoch"] else None
            seed = int(row["seed"]) if row["seed"] else None
            groups[row["entity"], epoch, row["metric"]][seed] = float(row["value"])
    changes = {
        "rmse_direction_reversed": lambda s: next(r for r in s["aggregates"] if "rmse.C1" in r["metric"]).update(direction="higher_error_is_better"),
        "contrast_direction_reversed": lambda s: s["contrasts"][0].update(direction="higher_error_is_better"),
        "context_order_direction_reversed": lambda s: s["context_order_diagnostics"][0].update(direction="higher_error_is_better"),
        "shared_baseline_marked_failed_and_trained": lambda s: s["shared_baselines"][0].update(status="failed", kind="trained_model"),
    }
    for name, mutation in changes.items():
        altered = copy.deepcopy(summary)
        mutation(altered)
        results["summary_metadata_counterexamples"][name] = gate_result(lambda:
            check_summary(altered, groups, summary["independent_training_seeds"], Audit(), SUMMARY))

    def bounds_corruption(r):
        dep = r["runs"][RUN_ID]["evaluations"]["200"]["latent_dependence"]
        for mutation in (negative_rate, impossible_probability_change, negative_nll):
            mutation(dep)

    def provenance_corruption(r):
        r["final_data"]["artifacts_sha256"] = {}
        r["runs"][RUN_ID]["evaluations"]["200"]["distribution_provenance"] = {
            "run_id": "warmup-nonexistent-seed999", "epoch": 50,
            "distribution_sha256": "0" * 64, "core_results_sha256": "0" * 64}

    def missing_points_corruption(r):
        missing_nll_points(r["runs"][RUN_ID]["evaluations"]["200"]["latent_dependence"])

    with tempfile.TemporaryDirectory(prefix="stage7-verifier-audit-") as temp:
        temp = Path(temp)
        for name, mutation in (("physically_impossible_latent_metrics", bounds_corruption),
                               ("original_nll_retains_one_of_36_points", missing_points_corruption),
                               ("missing_raw_hash_inventory_and_wrong_distribution_attribution", provenance_corruption)):
            changed = copy.deepcopy(report)
            mutation(changed)
            run_dir, summary_dir = temp / name, temp / (name + "-summary")
            report_with_refreshed_receipt(changed, run_dir)
            summarize(run_dir, summary_dir)
            results["full_verifier_counterexamples"][name] = gate_result(lambda:
                verify(run_dir, summary_dir))
            print(name, results["full_verifier_counterexamples"][name], flush=True)

        changed_summary = copy.deepcopy(summary)
        for mutation in changes.values():
            mutation(changed_summary)
        summary_dir = temp / "wrong-summary-semantics"
        summary_dir.mkdir()
        write_json(summary_dir / "summary.json", changed_summary)
        for name in ("metrics.csv", "contrasts.csv"):
            shutil.copy2(SUMMARY / name, summary_dir / name)
        name = "reversed_metric_directions_and_shared_baseline_failure_labels"
        results["full_verifier_counterexamples"][name] = gate_result(lambda: verify(ORIGINAL, summary_dir))
        print(name, results["full_verifier_counterexamples"][name], flush=True)

    rates, original_nll, changes_values, point_shapes = [], [], [], []
    bad_provenance = []
    for run_id, run in report["runs"].items():
        for epoch, evaluation in run["evaluations"].items():
            dep = evaluation["latent_dependence"]
            rates.extend(dep["rate_per_point"])
            for repeat in dep["repeats"]:
                original_nll.extend(repeat["original_nll_per_point"])
                point_shapes.append(len(repeat["original_nll_per_point"]))
                for kind in ("pooled", "within_point"):
                    changes_values.extend(repeat[kind]["absolute_probability_change_per_point"])
            expected = {"core_results_sha256": seal["core_files_sha256"]["results.json"],
                        "run_id": run_id, "epoch": int(epoch),
                        "distribution_sha256": sha256_bytes(json_bytes(evaluation["distribution"]))}
            if evaluation["distribution_provenance"] != expected:
                bad_provenance.append((run_id, epoch))
    bad_directions = [(name, i) for name in ("aggregates", "contrasts", "context_order_diagnostics")
                      for i, row in enumerate(summary[name])
                      if row["direction"] != metric_direction(row["lhs"]["metric"] if name == "contrasts" else row["metric"])]
    final_data_path = Path(report["paths"]["data"])
    current_data_hashes = {p.name: digest(p) for p in final_data_path.iterdir() if p.is_file()}
    results["current_real_artifact_checks"] = {
        "posterior_kl_rate_min_max": [min(rates), max(rates)],
        "original_nll_min_max": [min(original_nll), max(original_nll)],
        "absolute_probability_change_min_max": [min(changes_values), max(changes_values)],
        "original_nll_point_lengths": sorted(set(point_shapes)),
        "distribution_provenance_mismatches": bad_provenance,
        "summary_direction_mismatches": bad_directions,
        "summary_shared_baseline_status_or_kind_mismatches": [i for i, row in enumerate(summary["shared_baselines"])
            if row["status"] != "valid" or row["kind"] != "shared_baseline"],
        "final_data_hash_inventory_matches_actual_files": report["final_data"]["artifacts_sha256"] == current_data_hashes,
        "failure_json_exists": (ORIGINAL / "failure.json").exists(),
    }
    results["original_hashes_after"] = {path: digest(ROOT / path) for path in original_hashes}
    results["originals_unchanged"] = results["original_hashes_after"] == original_hashes
    write_json(AUDIT_DIR / "verifier-review.json", results)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
