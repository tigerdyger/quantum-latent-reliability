"""Check saved full-minus-factorized evidence for report Section 4.3.

Uses only the standard library. No model execution or new statistical tests.
Run from the repository root and supply a fresh output path.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shlex
import statistics
import sys


SEEDS = tuple(range(2026110101, 2026110106))
METRICS = tuple("readout.final." + name for name in
                ("mean_standardized_rmse", "rmse.C1", "rmse.C2", "rmse.m2"))
PANELS = {"same_width": "factorized_w32", "matched_effective": "factorized_w60"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def one(rows, **keys):
    matches = [r for r in rows if all(r.get(k) == v for k, v in keys.items())]
    require(len(matches) == 1, f"expected one record for {keys}")
    return matches[0]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def csv_rows(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def seed_values(record):
    rows = record["seed_values"]
    require(record["status"] == "complete" and record["n_valid"] == 5
            and record["n_expected"] == 5 and not record["missing_seeds"]
            and len(rows) == 5 and {r["seed"] for r in rows} == set(SEEDS),
            "incomplete or duplicate seed inventory")
    values = {r["seed"]: r["value"] for r in rows}
    require(all(isinstance(v, (int, float)) and not isinstance(v, bool)
                and math.isfinite(v) for v in values.values()), "nonfinite seed value")
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "refusing to overwrite evidence output")
    paths = {
        "summary": Path("work/stage7-final-20261101/summary/summary.json"),
        "metrics_csv": Path("work/stage7-final-20261101/summary/metrics.csv"),
        "contrasts_csv": Path("work/stage7-final-20261101/summary/contrasts.csv"),
        "frozen_protocol": Path("work/stage4-frozen-v1.0/protocol-v1.0.json"),
        "active_config": Path("configs/stage4-draft.json"),
        "final_data_manifest": Path("data/final-stage7-20261101/manifest.json"),
    }
    docs = {k: json.loads(p.read_text()) for k, p in paths.items() if p.suffix == ".json"}
    summary, protocol = docs["summary"], docs["frozen_protocol"]
    data = docs["final_data_manifest"]
    require(summary["purpose"] == "stage7_final_summary" and summary["status"] == "complete"
            and summary["final_test_used"] is True and not summary["warmup_included"]
            and summary["independent_training_seeds"] == list(SEEDS), "wrong summary scope")
    require(summary["physical_point_count"] == data["accepted_points"] == 36
            and data["shots_per_point"] == 256
            and summary["provenance"]["final_data_manifest_sha256"] == digest(paths["final_data_manifest"]),
            "wrong final cohort or manifest identity")
    require(summary["checkpoint_roles"]["200"] == "primary", "wrong primary checkpoint")
    for key in ("models", "comparison_panels"):
        require(protocol[key] == docs["active_config"][key], f"active/frozen {key} differ")
    metrics_csv, contrasts_csv = csv_rows(paths["metrics_csv"]), csv_rows(paths["contrasts_csv"])
    aggregates, selected = {}, []
    maxima = {"pair_difference": 0.0, "mean": 0.0, "sample_sd_ddof1": 0.0}
    for panel, right in PANELS.items():
        for epoch in (200, 400):
            for metric in METRICS:
                for entity in ("full_w32", right):
                    key = (entity, epoch, metric)
                    if key in aggregates:
                        continue
                    record = one(summary["aggregates"], entity=entity, epoch=epoch, metric=metric)
                    values = seed_values(record)
                    require(all(v >= 0 for v in values.values()), "negative RMSE")
                    for seed, value in values.items():
                        row = one(metrics_csv, entity=entity, kind="trained_model", epoch=str(epoch),
                                  metric=metric, seed=str(seed))
                        require(row["status"] == "valid" and float(row["value"]) == value,
                                "aggregate/metrics CSV mismatch")
                    aggregates[key] = values
                lhs = {"entity": "full_w32", "epoch": epoch, "metric": metric}
                rhs = {"entity": right, "epoch": epoch, "metric": metric}
                contrast = one(summary["contrasts"], family="context", panel=panel, lhs=lhs, rhs=rhs)
                saved = seed_values(contrast)
                require(contrast["pairing"] == "same_training_seed"
                        and contrast["direction"] == "lower_error_is_better", "wrong contrast semantics")
                differences = {s: aggregates[("full_w32", epoch, metric)][s]
                               - aggregates[(right, epoch, metric)][s] for s in SEEDS}
                for seed, value in differences.items():
                    maxima["pair_difference"] = max(maxima["pair_difference"], abs(value - saved[seed]))
                    require(value == saved[seed], "saved pair difference disagrees with aggregates")
                    row = one(contrasts_csv, contrast_id=contrast["contrast_id"], seed=str(seed))
                    expected = {"family": "context", "panel": panel, "lhs_entity": "full_w32",
                                "rhs_entity": right, "lhs_epoch": str(epoch), "rhs_epoch": str(epoch),
                                "lhs_metric": metric, "rhs_metric": metric,
                                "pairing": "same_training_seed", "status": "valid"}
                    require(all(row[k] == v for k, v in expected.items())
                            and float(row["difference_left_minus_right"]) == value,
                            "contrast CSV mismatch")
                signs = {"negative": sum(v < 0 for v in differences.values()),
                         "zero": sum(v == 0 for v in differences.values()),
                         "positive": sum(v > 0 for v in differences.values()), "unavailable": 0}
                require(signs == contrast["sign_counts"], "sign-count mismatch")
                for key, recomputed in (("mean", statistics.mean(differences.values())),
                                        ("sample_sd_ddof1", statistics.stdev(differences.values()))):
                    error = abs(recomputed - contrast[key])
                    maxima[key] = max(maxima[key], error)
                    require(error < 1e-14, f"paired {key} mismatch")
                selected.append(contrast)
    require(len(selected) == 16 and len(aggregates) == 24, "unexpected evidence inventory")
    exceptions = {}
    for panel in PANELS:
        row = one(selected, panel=panel, lhs={"entity": "full_w32", "epoch": 400,
                                             "metric": "readout.final.rmse.C2"})
        exceptions[panel] = [r["seed"] for r in row["seed_values"] if r["value"] < 0]
        require(exceptions[panel] == [2026110102, 2026110104, 2026110105], "C2 identity mismatch")
    seed104 = {}
    for metric in METRICS:
        row = one(selected, panel="same_width", lhs={"entity": "full_w32", "epoch": 200, "metric": metric})
        seed104[metric] = seed_values(row)[2026110104]
        require(seed104[metric] < 0, "seed104 exception mismatch")
    full_checkpoints = [one(summary["checkpoints"], model_id="full_w32", seed=s, epoch=e)
                        for s in SEEDS for e in (200, 400)]
    evidence = {
        "purpose": "stage8b_section43_saved_evidence_check", "status": "passed",
        "scope": "Saved final 256-shot readout; no training, inference, new statistical tests or model selection.",
        "checks": {"context_contrasts": 16, "paired_values_checked": 80,
                   "contrast_csv_values_checked": 80, "unique_aggregate_seed_values_checked": 120,
                   "maximum_absolute_differences": maxima, "summary_tolerance": 1e-14},
        "physical_points": 36, "shots_per_point": 256, "seeds": list(SEEDS),
        "checkpoint_roles": summary["checkpoint_roles"], "contrasts": selected,
        "seed104_same_width_200_differences": seed104, "full_lower_C2_seeds_at_400": exceptions,
        "model_configs": [m for m in protocol["models"] if m["id"] != "ar_w32"],
        "comparison_panels": protocol["comparison_panels"], "shared_full_checkpoints": full_checkpoints,
        "capacity_scope": "Effective counts exclude permanently masked weights. Factorized_w60 and full_w32 both have 3404; decoder widths differ. These counts do not equate function classes or statistical capacity. Full checkpoints are reused across panels.",
        "provenance": summary["provenance"],
        "source_sha256": {str(p): digest(p) for p in paths.values()},
        "script_sha256": digest(__file__), "working_directory": str(Path.cwd()),
        "command": shlex.join([sys.executable, *sys.argv]), "issues": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(evidence, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(f"Verified 16 contrasts and 80 paired values; saved {args.output}")


if __name__ == "__main__":
    main()
