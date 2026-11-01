"""Replay verifier counterexamples on temporary copies after the audited repairs.

The summary fixture uses summarize_report directly so deliberately corrupt
records can reach the verifier. It does not bypass or change the production
summarize() source gate. Original artifacts and the old audit stay untouched.
"""
import argparse
import copy
import csv
from datetime import datetime, timezone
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
from quantum_latent.protocol import write_json
from tools.check_stage4d import digest, read_json
from tools.run_stage7 import verify_seal
from tools.summarize_stage7 import CONTRAST_FIELDS, METRIC_FIELDS, summarize_report
from tools.verify_stage7 import verify

ORIGINAL = ROOT / "work/stage7-final-20261101/run-01"
SUMMARY = ROOT / "work/stage7-final-20261101/summary"
RUN_ID = "core-short_w32-seed2026110102"


def mc_summary(matrix):
    values = np.asarray(matrix, dtype=float)
    rows = values.mean(1)
    return {"mean": float(rows.mean()), "per_point_mean": values.mean(0).tolist(),
            "mc_std": float(rows.std(ddof=1)),
            "per_point_mc_std": values.std(0, ddof=1).tolist()}


def evaluation(report):
    return report["runs"][RUN_ID]["evaluations"]["200"]


def negative_rate(report):
    dep = evaluation(report)["latent_dependence"]
    dep["rate_per_point"] = [-.25] * dep["points"]
    dep["rate"] = -.25


def change_matrix(report, kind, metric, value):
    dep = evaluation(report)["latent_dependence"]
    for repeat in dep["repeats"]:
        repeat[kind][metric + "_per_point"] = [value] * dep["points"]
        repeat[kind][metric] = value
    dep[kind][metric] = mc_summary([row[kind][metric + "_per_point"] for row in dep["repeats"]])


def negative_nll(report):
    dep = evaluation(report)["latent_dependence"]
    for repeat in dep["repeats"]:
        repeat["original_nll_per_point"] = [-1.] * dep["points"]
    dep["original_nll"] = mc_summary([row["original_nll_per_point"] for row in dep["repeats"]])


def missing_nll_points(report):
    dep = evaluation(report)["latent_dependence"]
    for repeat in dep["repeats"]:
        repeat["original_nll_per_point"] = repeat["original_nll_per_point"][:1]
    dep["original_nll"] = mc_summary([row["original_nll_per_point"] for row in dep["repeats"]])


def write_report_fixture(report, folder):
    folder.mkdir()
    write_json(folder / "results.json", report)
    compact = {k: v for k, v in report.items() if k not in ("runs", "baselines", "planned_runs")}
    compact["results_sha256"] = digest(folder / "results.json")
    compact["runs"] = {k: {field: value for field, value in row.items() if field != "evaluations"}
                       for k, row in report["runs"].items()}
    write_json(folder / "completion.json", compact)


def write_summary_fixture(report, protocol, runs, run_dir, output):
    summary, rows, contrasts = summarize_report(report, protocol, runs)
    summary["provenance"] = {**report["provenance"],
        "results_sha256": digest(run_dir / "results.json"),
        "completion_sha256": digest(run_dir / "completion.json"),
        "summary_script_sha256": digest(ROOT / "tools/summarize_stage7.py"),
        "metric_helper_sha256": digest(ROOT / "tools/summarize_stage5.py")}
    output.mkdir()
    write_json(output / "summary.json", summary)
    for filename, fields, records in (("metrics.csv", METRIC_FIELDS, rows),
                                      ("contrasts.csv", CONTRAST_FIELDS, contrasts)):
        with (output / filename).open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader(); writer.writerows(records)


def gate_result(action, expected_error=None):
    started = time.perf_counter()
    try:
        result = action()
        return {"accepted": True, "returned_status": result["status"],
                "matches_expectation": expected_error is None,
                "seconds": time.perf_counter() - started}
    except Exception as error:
        return {"accepted": False, "error_type": type(error).__name__, "error": str(error),
                "matches_expectation": isinstance(error, ValueError) and expected_error is not None
                                       and expected_error in str(error),
                "seconds": time.perf_counter() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", type=Path, required=True)
    args = parser.parse_args()
    directory = Path(__file__).resolve().parent
    output = directory / "counterexamples.json"
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(1)
    revision_sha256 = digest(args.revision)
    report, summary = read_json(ORIGINAL / "results.json"), read_json(SUMMARY / "summary.json")
    seal_path = Path(report["paths"]["seal"])
    seal, protocol, _ = verify_seal(seal_path, verification_revision=args.revision)
    preserved = [ORIGINAL / "results.json", ORIGINAL / "completion.json", SUMMARY / "summary.json",
                 SUMMARY / "metrics.csv", SUMMARY / "contrasts.csv", seal_path,
                 ROOT / "work/stage7-audit-20261101/check-verifier.py",
                 ROOT / "work/stage7-audit-20261101/verifier-review.json"]
    preserved.extend(path for path in Path(report["paths"]["data"]).iterdir() if path.is_file())
    before = {str(path.relative_to(ROOT)): digest(path) for path in preserved}
    results = {"purpose": "stage7_repaired_verifier_counterexample_regression",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "script_sha256": digest(__file__), "verifier_sha256": digest(ROOT / "tools/verify_stage7.py"),
        "revision_sha256": revision_sha256, "original_hashes_before": before,
        "fixture_method": "temporary results/completion plus pure summarize_report and CSV serialization",
        "new_training_refitting_or_final_data": False, "counterexamples": {}}
    results["original_complete_artifacts"] = gate_result(lambda: verify(ORIGINAL, SUMMARY, revision=args.revision))
    print("original_complete_artifacts", results["original_complete_artifacts"], flush=True)

    changes = [
        ("negative_kl_rate", negative_rate, "posterior KL rate: below legal"),
        ("absolute_probability_change_above_one",
         lambda r: change_matrix(r, "pooled", "absolute_probability_change", 1.25),
         "pooled absolute probability change: above legal"),
        ("negative_original_bernoulli_nll", negative_nll, "original Bernoulli NLL: below legal"),
        ("negative_implied_shuffled_nll",
         lambda r: change_matrix(r, "within_point", "delta_nll", -100.),
         "within_point implied shuffled Bernoulli NLL: below legal"),
        ("original_nll_retains_one_of_36_points", missing_nll_points,
         "original Bernoulli NLL: nonfinite value or raw shape"),
        ("missing_raw_hash_inventory", lambda r: r["final_data"].update(artifacts_sha256={}),
         "final-data artifact hash inventory"),
        ("wrong_distribution_attribution", lambda r: evaluation(r).update(distribution_provenance={
             "run_id": "warmup-nonexistent-seed999", "epoch": 50,
             "distribution_sha256": "0" * 64, "core_results_sha256": "0" * 64}),
         "checkpoint distribution provenance"),
    ]
    with tempfile.TemporaryDirectory(prefix="stage7-fixed-verifier-") as temporary:
        temporary = Path(temporary)
        for name, mutate, message in changes:
            changed = copy.deepcopy(report); mutate(changed)
            run_dir, summary_dir = temporary / name, temporary / (name + "-summary")
            write_report_fixture(changed, run_dir)
            write_summary_fixture(changed, protocol, seal["planned_runs"], run_dir, summary_dir)
            result = gate_result(lambda: verify(run_dir, summary_dir, revision=args.revision), message)
            results["counterexamples"][name] = result
            print(name, result, flush=True)

        metadata_changes = [
            ("aggregate_direction_reversed", lambda s: s["aggregates"][0].update(direction="higher_error_is_better"),
             "aggregate metric direction"),
            ("contrast_direction_reversed", lambda s: s["contrasts"][0].update(direction="higher_error_is_better"),
             "contrast metric direction"),
            ("context_order_direction_reversed", lambda s: s["context_order_diagnostics"][0].update(direction="higher_error_is_better"),
             "context-order metric direction"),
            ("shared_baseline_marked_failed_and_trained", lambda s: s["shared_baselines"][0].update(status="failed", kind="trained_model"),
             "shared baseline kind/status"),
        ]
        for name, mutate, message in metadata_changes:
            changed = copy.deepcopy(summary); mutate(changed)
            summary_dir = temporary / name
            summary_dir.mkdir()
            write_json(summary_dir / "summary.json", changed)
            for filename in ("metrics.csv", "contrasts.csv"):
                shutil.copy2(SUMMARY / filename, summary_dir / filename)
            result = gate_result(lambda: verify(ORIGINAL, summary_dir, revision=args.revision), message)
            results["counterexamples"][name] = result
            print(name, result, flush=True)

    results["original_hashes_after"] = {path: digest(ROOT / path) for path in before}
    results["originals_unchanged"] = before == results["original_hashes_after"]
    results["revision_unchanged"] = digest(args.revision) == revision_sha256
    results["status"] = "passed" if (results["original_complete_artifacts"]["matches_expectation"]
        and all(item["matches_expectation"] for item in results["counterexamples"].values())
        and results["originals_unchanged"] and results["revision_unchanged"]) else "failed"
    write_json(output, results)
    print(json.dumps({"status": results["status"], "counterexamples": len(results["counterexamples"]),
                      "originals_unchanged": results["originals_unchanged"]}), flush=True)
    return 0 if results["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
