"""Replay original Stage-6 verifier counterexamples against the patched checks.

Only in-memory copies are corrupted. No training, final data, source edits,
or modifications to prior audit/experiment artifacts occur.
"""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools import verify_stage6 as v

FOLDER = Path(__file__).parent
WARM = ROOT / "work/stage6-main-20261101/run-01"
CORE = ROOT / "work/stage5-main-20261031/run-01"
SUMMARY = ROOT / "work/stage6-main-20261101/summary"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    protected = [WARM / "results.json", WARM / "completion.json", WARM / "execution-plan.json",
                 CORE / "results.json", CORE / "completion.json", SUMMARY / "summary.json",
                 SUMMARY / "metrics.csv", SUMMARY / "contrasts.csv",
                 ROOT / "work/stage6-audit-20261101/check-verifier.py",
                 ROOT / "work/stage6-audit-20261101/verifier-review.json",
                 *sorted((FOLDER / "before").glob("*.py"))]
    before = {str(p.relative_to(ROOT)): digest(p) for p in protected}
    raw = {label: json.loads((directory / "results.json").read_text())
           for label, directory in (("warmup", WARM), ("core", CORE))}
    summary = json.loads((SUMMARY / "summary.json").read_text())
    plan = json.loads((WARM / "execution-plan.json").read_text())
    protocol, runs, arrays, _, _, _ = v.verify_inputs(
        plan["freeze_path"], plan["erratum_path"], plan["data_path"], CORE)
    seeds = protocol["training"]["training_seed_ids"]
    matched = protocol["robustness"]["kl_schedule_control"]["training_seed_ids"]
    audit = v.Audit()
    groups = v.collect_metrics(raw["warmup"], runs, arrays, protocol, audit, "warmup")
    groups.update(v.collect_metrics(raw["core"], raw["core"]["planned_runs"], arrays, protocol, audit, "core"))
    for name, readout in raw["core"]["baselines"]["shared"].items():
        for metric, value in v.verify_readout(readout, arrays, audit, direct=name == "direct").items():
            groups[("core", name, None, metric)] = {None: value}
    for seed in seeds:
        for metric, value in v.verify_readout(raw["core"]["baselines"]["random_encoder"][str(seed)], arrays, audit).items():
            groups[("core", "random_encoder", None, metric)][seed] = value
    diagnostics = {(schedule, run_id, int(epoch)): item["distribution"]
                   for schedule, report in raw.items() for run_id, record in report["runs"].items()
                   for epoch, item in record["evaluations"].items() if int(epoch) in (200, 400)}
    first = raw["warmup"]["runs"][runs[0]["run_id"]]["evaluations"]["200"]["distribution"]
    probabilities = arrays["probabilities"][arrays["train_indices"]]
    checks = []

    def check(name, function, expected, original_counterexample=False):
        try:
            function()
        except Exception as exc:
            actual = "rejected"
            detail = {"exception": type(exc).__name__, "message": str(exc)}
        else:
            actual, detail = "accepted", {}
        checks.append({"name": name, "expected": expected, "actual": actual,
                       "passed": actual == expected, "original_counterexample": original_counterexample, **detail})
        print(name, actual, flush=True)

    def check_summary(item):
        return v.verify_summary(item, groups, seeds, matched, v.Audit(), SUMMARY)

    check("original_summary_and_csvs", lambda: check_summary(summary), "accepted")
    check("original_all_78_distribution_diagnostics", lambda: v.verify_distribution_diagnostics(summary, diagnostics), "accepted")
    check("original_distribution", lambda: v.verify_distribution(first, probabilities, protocol, True, v.Audit()), "accepted")
    changed = copy.deepcopy(summary)
    changed["context_order_diagnostics"][0]["values"] = []
    check("context_order_values_deleted", lambda: check_summary(changed), "rejected", True)
    changed = copy.deepcopy(summary)
    changed["context_order_diagnostics"][0]["values"].append(123456.0)
    check("context_order_extra_invalid_value", lambda: check_summary(changed), "rejected", True)
    changed = copy.deepcopy(summary)
    changed["distribution_diagnostics"][0]["history"][0]["metrics"] = {}
    check("distribution_history_metrics_deleted", lambda: v.verify_distribution_diagnostics(changed, diagnostics), "rejected", True)
    changed_distribution = copy.deepcopy(first)
    changed_distribution["history"][-1]["comparison"]["q_total_variation"] = -1.0
    check("negative_quadrature_q_total_variation", lambda: v.verify_distribution(
        changed_distribution, probabilities, protocol, True, v.Audit()), "rejected", True)

    # Narrow checks of the exact new guard boundaries, not an expanded audit.
    changed = copy.deepcopy(summary)
    changed["distribution_diagnostics"][0]["history"][0]["metrics"]["targets_absolute_error"].pop("C2")
    check("nested_target_missing", lambda: v.verify_distribution_diagnostics(changed, diagnostics), "rejected")
    changed = copy.deepcopy(summary)
    changed["distribution_diagnostics"][0]["history"][0]["metrics"]["unexpected"] = 0
    check("unexpected_compact_metric", lambda: v.verify_distribution_diagnostics(changed, diagnostics), "rejected")
    for label, value in (("nan", float("nan")), ("infinity", float("inf")), ("boolean", False), ("numeric_string", "0")):
        changed_distribution = copy.deepcopy(first)
        changed_distribution["history"][-1]["comparison"]["q_total_variation"] = value
        check("invalid_tv_" + label, lambda: v.verify_distribution(
            changed_distribution, probabilities, protocol, True, v.Audit()), "rejected")

    after = {str(p.relative_to(ROOT)): digest(p) for p in protected}
    assert before == after, "protected artifact changed during independent check"
    result = {
        "schema_version": 1, "purpose": "independent_stage6_verifier_fix_counterexamples",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "passed" if all(item["passed"] for item in checks) else "failed",
        "checks": checks, "original_four_counterexamples_rejected": all(
            item["actual"] == "rejected" for item in checks if item["original_counterexample"]),
        "protected_artifacts_unchanged": before == after, "protected_sha256": before,
        "reviewed_source_sha256": {name: digest(ROOT / name) for name in
                                    ("tools/verify_stage5.py", "tools/verify_stage6.py")},
        "audit_script_sha256": digest(__file__),
        "real_inventory": {"context_order_groups": len(summary["context_order_diagnostics"]),
            "context_values": sum(len(row["values"]) for row in summary["context_order_diagnostics"]),
            "distribution_diagnostics": len(diagnostics),
            "distribution_history_rows": sum(len(row["history"]) for row in summary["distribution_diagnostics"])},
        "implementation_review": "Patch preserves the original exact identity/value checks, requires three context values and exactly five compact-history keys with C1/C2/m2 nested targets, and validates TV numeric type, finiteness and nonnegativity before convergence comparison. No additional substantive issue found in these changes.",
        "limits": "Targeted original-data checks only; no checkpoint forward rerun, training, new integration, full MC rerun or final data. Root agent separately runs complete artifact verification and all tests."
    }
    output = FOLDER / "counterexamples.json"
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status": result["status"], "checks": len(checks),
                      "original_four_rejected": result["original_four_counterexamples_rejected"],
                      "protected_artifacts_unchanged": before == after, "output": str(output)}))
    if result["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
