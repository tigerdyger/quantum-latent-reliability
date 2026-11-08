"""Export the approved 200-epoch, 256-shot physical-readout table.

Reads only saved Stage 7 summaries. Requires Python 3.12+ (standard library).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics


SEEDS = tuple(range(2026110101, 2026110106))
TARGETS = ("C1", "C2", "m2")
ROWS = (
    ("factorized_w32", 200, "Factorized VAE (w = 32)"),
    ("short_w32", 200, "Short-prefix VAE (w = 32)"),
    ("full_w32", 200, "Full-prefix VAE (w = 32)"),
    ("factorized_w60", 200, "Factorized VAE (w = 60)"),
    ("short_w43", 200, "Short-prefix VAE (w = 43)"),
    ("random_encoder", None, "Random encoder + ridge"),
    ("pca", None, "PCA + ridge"),
    ("direct", None, "Direct measurement statistics"),
)
CAPTION = (
    "**Table 2. Physical-target RMSE on 36 final parameter points with 256 "
    "Z-basis snapshots per point.** VAE results use the fixed 200-epoch checkpoint. "
    "All three targets are dimensionless; lower RMSE is better."
)
NOTES = (
    "Values for VAEs and random encoders are means ± sample standard deviations "
    "(ddof = 1) over five seeds (2026110101–2026110105), with the "
    "measurement bank fixed. PCA and direct statistics each have one shared "
    "result. The VAEs and random encoders use five moments of their "
    "two-dimensional posterior means, while PCA uses the same moments of two "
    "principal-component scores; each is followed by a frozen ridge readout. "
    "Random encoder weights are untrained; all fitted transformations and ridge "
    "readouts were frozen before final evaluation. Direct statistics use no "
    "fitted readout. Here w denotes decoder width; all VAE "
    "encoders have width 32. The full-prefix configuration is shared by the "
    "same-width and approximately parameter-matched comparisons and is listed once."
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def finite_nonnegative(value):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0):
        raise ValueError(f"invalid RMSE/statistic: {value!r}")
    return float(value)


def one(rows, **keys):
    matches = [r for r in rows if all(r.get(k) == v for k, v in keys.items())]
    if len(matches) != 1:
        raise ValueError(f"expected one record for {keys}, found {len(matches)}")
    return matches[0]


def build(summary):
    if (summary["purpose"] != "stage7_final_summary" or summary["status"] != "complete"
            or summary["final_test_used"] is not True or summary["physical_point_count"] != 36
            or summary["independent_training_seeds"] != list(SEEDS)
            or summary["checkpoint_roles"]["200"] != "primary" or summary["warmup_included"]):
        raise ValueError("requires complete registered Stage 7 final summary")
    source, groups = [], []
    lines = [CAPTION, "", "| Representation / estimator | C₁ RMSE | C₂ RMSE | m² RMSE |",
             "| --- | ---: | ---: | ---: |"]
    for entity, epoch, label in ROWS:
        cells = []
        shared = entity in ("pca", "direct")
        kind = "shared_baseline" if shared else ("random_baseline" if epoch is None else "trained_model")
        for target in TARGETS:
            metric = f"readout.final.rmse.{target}"
            identity = {"entity": entity, "kind": kind, "epoch": epoch, "metric": metric}
            if shared:
                record = one(summary["shared_baselines"], entity=entity, epoch=None, seed=None, metric=metric)
                if record["kind"] != kind or record["status"] != "valid":
                    raise ValueError(f"invalid shared baseline: {identity}")
                mean, sd = finite_nonnegative(record["value"]), None
                source.append({**identity, "seed": None, "value": mean})
                cell, n = f"{mean:.5f}", 1
            else:
                record = one(summary["aggregates"], entity=entity, epoch=epoch, metric=metric)
                values = record["seed_values"]
                if (record["status"] != "complete" or record["direction"] != "lower_error_is_better"
                        or record["n_valid"] != 5 or record["n_expected"] != 5 or record["missing_seeds"]
                        or len(values) != 5 or {r["seed"] for r in values} != set(SEEDS)):
                    raise ValueError(f"incomplete five-seed group: {identity}")
                numbers = [finite_nonnegative(r["value"]) for r in values]
                mean, sd = finite_nonnegative(record["mean"]), finite_nonnegative(record["sample_sd_ddof1"])
                if (not math.isclose(mean, statistics.mean(numbers), abs_tol=1e-14, rel_tol=1e-12)
                        or not math.isclose(sd, statistics.stdev(numbers), abs_tol=1e-14, rel_tol=1e-12)):
                    raise ValueError(f"mean/SD disagree with seeds: {identity}")
                source.extend({**identity, "seed": r["seed"], "value": finite_nonnegative(r["value"])}
                              for r in sorted(values, key=lambda r: r["seed"]))
                cell, n = f"{mean:.5f} ± {sd:.5f}", 5
            cells.append(cell)
            groups.append({**identity, "n_records": n, "mean_or_shared_value": mean,
                           "sample_sd_ddof1": sd, "display": cell})
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines.extend(["", NOTES, ""])
    return "\n".join(lines), source, groups


def check_metrics(source, metrics_path):
    with Path(metrics_path).open(newline="", encoding="utf-8") as handle:
        metrics = list(csv.DictReader(handle))
    for row in source:
        keys = {k: "" if row[k] is None else str(row[k])
                for k in ("entity", "kind", "epoch", "metric", "seed")}
        original = one(metrics, **keys)
        if original["status"] != "valid" or float(original["value"]) != row["value"]:
            raise ValueError(f"summary and metrics.csv disagree: {keys}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path,
                        default=Path("work/stage7-final-20261101/summary/summary.json"))
    parser.add_argument("--metrics", type=Path,
                        default=Path("work/stage7-final-20261101/summary/metrics.csv"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite: {args.output}")
    table, source, groups = build(json.loads(args.summary.read_text(encoding="utf-8")))
    check_metrics(source, args.metrics)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "table2.md").write_text(table, encoding="utf-8")
    for name, rows in (("source-data.csv", source), ("group-summary.csv", groups)):
        with (args.output / name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    manifest = {
        "purpose": "stage8b_report_table2", "physical_points": 36, "shots_per_point": 256,
        "vae_epoch": 200, "targets": TARGETS, "source_rows": len(source), "table_cells": len(groups),
        "seed_aggregate_cells": 18, "shared_single_value_cells": 6,
        "uncertainty": "Sample SD across five seeds on a fixed measurement bank.",
        "inputs_sha256": {str(p): digest(p) for p in (args.summary, args.metrics)},
        "script_sha256": digest(__file__),
        "artifacts_sha256": {p.name: digest(p) for p in sorted(args.output.iterdir())},
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Exported Table 2: {len(groups)} cells from {len(source)} saved values to {args.output}")


if __name__ == "__main__":
    main()
