"""Summarize registered robustness checks without selecting final models.

Warmup is compared with exactly the same three core seeds. The original five
core seeds remain intact for budget, capacity and measurement sensitivities.
Only scalar metrics and numerical diagnostics are exported, never fitted maps.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.summarize_stage5 import (
    FROZEN, PAIRS, SPLITS, TARGETS, _checkpoint_metrics, _readout_metrics,
    _seed_statistics, digest, read_json, summarize_report as summarize_core,
)

MAIN_EPOCHS = (200, 400)
MODELS = ("factorized_w32", "short_w32", "full_w32")
METRIC_FIELDS = ("schedule", "entity", "kind", "seed", "epoch", "metric", "value", "status")
CONTRAST_FIELDS = ("contrast_id", "family", "panel", "lhs_schedule", "lhs_entity", "lhs_epoch",
                   "lhs_metric", "rhs_schedule", "rhs_entity", "rhs_epoch", "rhs_metric",
                   "seed", "difference_left_minus_right", "status")


def metric_direction(metric):
    """Keep the interpretation separate from the signed arithmetic difference."""
    if metric.startswith("readout.") or metric.startswith("distribution.targets_absolute_error."):
        return "lower_error_is_better"
    if metric in ("distribution.kl_p_q", "distribution.total_variation"):
        return "lower_discrepancy_is_better"
    if metric == "distribution.normalization_error":
        return "numerical_diagnostic_not_model_quality"
    if metric == "latent_dependence.rate":
        return "posterior_prior_KL_rate_no_quality_ordering"
    return "perturbation_sensitivity_no_quality_ordering"


def metric_names(epoch, *, latent=True):
    names = []
    if latent:
        for split in (*SPLITS, "development_holdout_128_shots"):
            names.extend(f"readout.{split}.rmse.{target}" for target in TARGETS)
            names.extend(f"readout.{split}.{metric}" for metric in
                         ("mean_standardized_rmse", "mean_standardized_mse"))
    if epoch in MAIN_EPOCHS:
        names.extend(f"distribution.{metric}" for metric in
                     ("kl_p_q", "total_variation", "normalization_error"))
        names.extend(f"distribution.targets_absolute_error.{target}" for target in TARGETS)
        names.append("latent_dependence.rate")
        names.extend(f"latent_dependence.{kind}.{metric}" for kind in ("pooled", "within_point")
                     for metric in ("delta_nll", "absolute_probability_change"))
    return names


def _warmup_rows(report, core, protocol, expected_runs):
    policy = protocol["robustness"]["kl_schedule_control"]
    seeds = policy["training_seed_ids"]
    if (report.get("purpose") != "stage6_warmup_experiments"
            or report.get("main_experiments_started") is not True
            or report.get("final_test_used") is not False
            or report.get("final_test_eligible") is not False):
        raise ValueError("requires stage-6 warmup diagnostics without final-test eligibility or use")
    if report.get("status") not in ("complete", "complete_with_unresolved", "complete_with_failures"):
        raise ValueError("only terminal warmup experiments can be summarized")
    if (seeds != protocol["training"]["training_seed_ids"][:3] or len(set(seeds)) != 3
            or tuple(policy["models"]) != MODELS or policy["final_test_evaluation"] is not False):
        raise ValueError("expected the three registered models and first three core seeds")
    ids = [run["run_id"] for run in expected_runs]
    identities = {(run["model_id"], run["seeds"]["initialization"]) for run in expected_runs}
    if (report["planned_runs"] != expected_runs or len(ids) != 9 or len(set(ids)) != 9
            or set(report["runs"]) != set(ids)
            or identities != {(model, seed) for model in MODELS for seed in seeds}):
        raise ValueError("warmup inventory must match all nine frozen runs")
    baselines = report["baselines"]
    if (set(baselines) != {"shared", "random_encoder"}
            or baselines["shared"] != core["baselines"]["shared"]
            or baselines["random_encoder"] != {str(seed): core["baselines"]["random_encoder"][str(seed)]
                                                for seed in seeds}):
        raise ValueError("warmup must reuse core shared baselines and exactly three random encoders")
    epochs = protocol["training"]["monitor_checkpoints"]
    rows, failures, diagnostics, checkpoints = [], [], [], []
    for run in expected_runs:
        identity, model, seed = run["run_id"], run["model_id"], run["seeds"]["initialization"]
        if (run["variant"] != "warmup" or run["checkpoint_epochs"] != epochs
                or run["primary_epoch"] != 200 or run["until_epoch"] != 400
                or run["training_config"]["beta_schedule"] != "warmup10"):
            raise ValueError("warmup run differs from frozen schedule or checkpoints")
        record = report["runs"][identity]
        if (record.get("model_id") != model or record.get("seed") != seed
                or record.get("variant") != "warmup"):
            raise ValueError(f"warmup run identity mismatch: {identity}")
        if record.get("status") == "failed":
            if not record.get("failure"):
                raise ValueError("failed warmup run must retain a failure explanation")
            failures.append({"schedule": "warmup", "run_id": identity, "model_id": model,
                             "seed": seed, "failure": record["failure"],
                             "completed_epoch": record.get("completed_epoch")})
            continue
        if (record.get("status") != "complete" or record.get("completed_epoch") != 400
                or record.get("resume_boundary_verified") is not True
                or [r.get("epoch") for r in record.get("history", [])] != list(range(1, 401))
                or set(record.get("evaluations", {})) != set(map(str, epochs))):
            raise ValueError(f"warmup run lacks complete training/checkpoint evidence: {identity}")
        for epoch in epochs:
            evaluation = record["evaluations"][str(epoch)]
            values, diagnostic = _checkpoint_metrics(evaluation, run, protocol, epoch)
            checkpoints.append({"schedule": "warmup", "run_id": identity, "epoch": epoch,
                                "sha256": evaluation["checkpoint_sha256"],
                                "probe_alpha": evaluation["readout"].get("frozen_probe", {}).get("alpha")})
            if diagnostic is not None:
                diagnostics.append({"schedule": "warmup", "run_id": identity, "epoch": epoch, **diagnostic})
            for metric, value in values.items():
                rows.append({"schedule": "warmup", "entity": model, "kind": "trained_model",
                             "seed": seed, "epoch": epoch, "metric": metric, "value": value,
                             "status": "valid" if value is not None else "unresolved_distribution"})
    unresolved = [item for item in diagnostics if not item["converged"]]
    status = "complete_with_failures" if failures else "complete_with_unresolved" if unresolved else "complete"
    if status != report["status"]:
        raise ValueError("warmup status disagrees with failures or unresolved distributions")
    return rows, failures, diagnostics, checkpoints


def _trend(values):
    if any(value is None for value in values):
        return "unavailable"
    changes = [values[1] - values[0], values[2] - values[1]]
    if changes == [0, 0]:
        return "flat"
    if all(value >= 0 for value in changes):
        return "nondecreasing"
    if all(value <= 0 for value in changes):
        return "nonincreasing"
    return "non_monotonic"


def summarize_reports(warmup, core, protocol, warmup_runs, core_runs):
    """Aggregate genuine core and warmup reports, without relabeling either one."""
    core_summary, core_rows, _ = summarize_core(core, protocol, core_runs)
    warm_rows, failures, diagnostics, checkpoints = _warmup_rows(warmup, core, protocol, warmup_runs)
    rows = [{"schedule": "core", **row} for row in core_rows] + warm_rows
    seeds = protocol["training"]["training_seed_ids"]
    matched = protocol["robustness"]["kl_schedule_control"]["training_seed_ids"]
    epochs = protocol["training"]["monitor_checkpoints"]
    model_ids = list(dict.fromkeys(run["model_id"] for run in core_runs))
    grouped = defaultdict(dict)
    for row in rows:
        grouped[(row["schedule"], row["entity"], row["epoch"], row["metric"])][row["seed"]] = row["value"]

    aggregates = []
    for schedule, models, schedule_seeds in (("core", model_ids, seeds), ("warmup", MODELS, matched),
                                             ("core_matched", MODELS, matched)):
        source_schedule = "core" if schedule == "core_matched" else schedule
        for model in models:
            for epoch in epochs:
                for metric in metric_names(epoch, latent=model != "ar_w32"):
                    values = grouped[(source_schedule, model, epoch, metric)]
                    aggregates.append({"schedule": schedule, "entity": model, "epoch": epoch,
                                       "metric": metric, "direction": metric_direction(metric),
                                       **_seed_statistics(values, schedule_seeds)})
    for schedule, schedule_seeds in (("core", seeds), ("core_matched", matched)):
        for metric in sorted(_readout_metrics(core["baselines"]["random_encoder"][str(seeds[0])])):
            aggregates.append({"schedule": schedule, "entity": "random_encoder", "epoch": None,
                               "metric": metric, "direction": metric_direction(metric),
                               **_seed_statistics(grouped[("core", "random_encoder", None, metric)], schedule_seeds)})

    contrasts, contrast_rows = [], []

    def axis(schedule, entity, epoch, metric):
        return {"schedule": schedule, "entity": entity, "epoch": epoch, "metric": metric}

    def values_at(spec):
        schedule = "core" if spec["schedule"] == "core_matched" else spec["schedule"]
        return grouped[(schedule, spec["entity"], spec["epoch"], spec["metric"])]

    def add(family, panel, lhs, rhs, pair_seeds, *, shared=False):
        identity = f"{family}:{panel}:" + ":".join(str(side[key]) for side in (lhs, rhs)
                                                  for key in ("schedule", "entity", "epoch", "metric"))
        a, b = values_at(lhs), values_at(rhs)
        differences = {seed: a.get(seed) - b.get(seed) if a.get(seed) is not None and b.get(seed) is not None
                       else None for seed in pair_seeds}
        signs = {name: sum(value is not None and test(value) for value in differences.values())
                 for name, test in (("negative", lambda x: x < 0), ("zero", lambda x: x == 0),
                                    ("positive", lambda x: x > 0))}
        signs["unavailable"] = sum(value is None for value in differences.values())
        statistics = (_seed_statistics(differences, pair_seeds) if not shared else
                      {"status": "complete" if differences[None] is not None else "incomplete",
                       "n_valid": int(differences[None] is not None), "n_expected": 1,
                       "missing_seeds": [], "seed_values": [{"seed": None, "value": differences[None]}],
                       "mean": None, "sample_sd_ddof1": None, "shared_value": differences[None]})
        contrasts.append({"contrast_id": identity, "family": family, "panel": panel,
                          "lhs": lhs, "rhs": rhs, "direction": metric_direction(lhs["metric"]),
                          "sign_counts": signs, "shared_baseline": shared, **statistics})
        for seed, value in differences.items():
            contrast_rows.append({"contrast_id": identity, "family": family, "panel": panel,
                                  **{f"{side}_{key}": spec[key] for side, spec in (("lhs", lhs), ("rhs", rhs))
                                     for key in ("schedule", "entity", "epoch", "metric")},
                                  "seed": seed, "difference_left_minus_right": value,
                                  "status": "valid" if value is not None else "unavailable"})

    for model in MODELS:
        for epoch in MAIN_EPOCHS:
            for metric in metric_names(epoch):
                add("warmup_minus_core", "same_width_matched_three_seeds",
                    axis("warmup", model, epoch, metric), axis("core_matched", model, epoch, metric), matched)
    for model in model_ids:
        for metric in metric_names(200, latent=model != "ar_w32"):
            add("core_budget_400_minus_200", "all_core_five_seeds", axis("core", model, 400, metric),
                axis("core", model, 200, metric), seeds)
    for schedule, schedule_seeds in (("core", seeds), ("core_matched", matched), ("warmup", matched)):
        for panel, _, left, right in PAIRS:
            if schedule != "core" and panel != "same_width":
                continue
            for epoch in MAIN_EPOCHS:
                for metric in metric_names(epoch):
                    add("context", panel, axis(schedule, left, epoch, metric),
                        axis(schedule, right, epoch, metric), schedule_seeds)

    # The 128-shot readout reuses each already-fitted map. There is no probe refit.
    for schedule, models, schedule_seeds in (("core", model_ids, seeds), ("warmup", MODELS, matched)):
        for model in models:
            for epoch in MAIN_EPOCHS:
                if model != "ar_w32":
                    for suffix in ("rmse.C1", "rmse.C2", "rmse.m2", "mean_standardized_rmse", "mean_standardized_mse"):
                        add("shot_128_minus_256", "frozen_map", axis(schedule, model, epoch,
                            "readout.development_holdout_128_shots." + suffix), axis(schedule, model, epoch,
                            "readout.development_holdout." + suffix), schedule_seeds)
                for suffix in ("delta_nll", "absolute_probability_change"):
                    add("within_point_minus_pooled", "latent_perturbation", axis(schedule, model, epoch,
                        "latent_dependence.within_point." + suffix), axis(schedule, model, epoch,
                        "latent_dependence.pooled." + suffix), schedule_seeds)
    for model, pair_seeds in (("pca", [None]), ("direct", [None]), ("random_encoder", seeds)):
        for suffix in ("rmse.C1", "rmse.C2", "rmse.m2") + (() if model == "direct" else
                                                             ("mean_standardized_rmse", "mean_standardized_mse")):
            add("shot_128_minus_256", "direct_statistic" if model == "direct" else "frozen_map",
                axis("core", model, None, "readout.development_holdout_128_shots." + suffix),
                axis("core", model, None, "readout.development_holdout." + suffix), pair_seeds,
                shared=model != "random_encoder")

    orders = []
    for schedule, schedule_seeds in (("core", seeds), ("core_matched", matched), ("warmup", matched)):
        panels = (("same_width", MODELS), ("matched_effective", ("factorized_w60", "short_w43", "full_w32")))
        for panel, ordered_models in panels:
            if schedule != "core" and panel != "same_width":
                continue
            for epoch in MAIN_EPOCHS:
                for metric in metric_names(epoch):
                    for seed in schedule_seeds:
                        values = [values_at(axis(schedule, model, epoch, metric)).get(seed) for model in ordered_models]
                        orders.append({"schedule": schedule, "panel": panel, "epoch": epoch, "metric": metric,
                                       "seed": seed, "model_order": list(ordered_models), "values": values,
                                       "trend": _trend(values), "direction": metric_direction(metric)})
    failures = [{"schedule": "core", **item} for item in core_summary["failures"]] + failures
    diagnostics = [{"schedule": "core", **item} for item in core_summary["distribution_diagnostics"]] + diagnostics
    unresolved = [item for item in diagnostics if not item["converged"]]
    status = "complete_with_failures" if failures else "complete_with_unresolved" if unresolved else "complete"
    summary = {
        "schema_version": 1, "purpose": "stage6_robustness_summary", "status": status,
        "main_experiments_started": True, "final_test_used": False, "warmup_final_test_eligible": False,
        "final_eligible_models": "unchanged: six core configurations, all five seeds, epochs 200 and 400",
        "core_training_seeds": seeds, "warmup_and_matched_core_training_seeds": matched,
        "registered_warmup_run_count": 9, "completed_warmup_run_count": 9 - sum(r["schedule"] == "warmup" for r in failures),
        "registered_core_run_count": 30, "completed_core_run_count": core_summary["completed_run_count"],
        "checkpoint_roles": core_summary["checkpoint_roles"], "failures": failures,
        "unresolved_distribution_count": len(unresolved), "distribution_diagnostics": diagnostics,
        "checkpoints": [{"schedule": "core", **item} for item in core_summary["checkpoints"]] + checkpoints,
        "aggregates": aggregates, "contrasts": contrasts, "context_order_diagnostics": orders,
        "contrast_spec": {
            "difference": "lhs minus rhs, strictly paired by the listed training seeds",
            "epochs": list(MAIN_EPOCHS), "latent_metric_names": metric_names(200),
            "ar_metric_names": metric_names(200, latent=False),
            "counts_by_family": dict(Counter(row["family"] for row in contrasts)),
            "warmup_minus_core": "three same-width VAE configurations and first three core seeds",
            "core_budget_400_minus_200": "all six core configurations, all five core seeds",
            "context": "core five seeds: both capacity panels; matched-core and warmup three seeds: same-width only; full/short minus factorized",
            "shot_128_minus_256": "five core VAE configurations and three warmup configurations at both epochs; shared PCA/direct and five random encoders once",
            "within_point_minus_pooled": "all six core and three warmup configurations, signed NLL and absolute probability change, both epochs",
        },
        "shared_baselines": [row for row in rows if row["kind"] == "shared_baseline"],
        "interpretation": {
            "scope": "fixed development data and natural site order; no final points or final model selection",
            "schedule_comparison": "warmup minus core on the same first three registered seeds, never five-seed core means",
            "standard_deviation": "sample SD ddof=1 across training seeds; paired SD uses per-seed differences",
            "incomplete_groups": "all available seed values and failures retained; no mean/SD unless every registered seed valid",
            "monotonicity": "exact signs and non-monotonic triples retained without imposing an expected direction",
            "measurement_sensitivity": "nested 128-shot subset of the same 256-shot bank; maps frozen, not independent measurement repeats",
            "latent_sensitivity": "pooled and within-point perturbation are diagnostics, not physical causality; KL rate is not exact mutual information",
            "training_budget": "400-minus-200 is a fixed continuation comparison, not proof of convergence or adequate training",
            "capacity": "effective parameter matching also changes width and is not perfect causal isolation",
            "shared_baselines": "PCA/direct computed once; no seed replication or artificial SD",
            "claims": "no significance, equivalence, or model selection from these robustness checks",
        },
    }
    return summary, rows, contrast_rows


def _validate_provenance(directory, report, manifest, *, stage):
    result_path = directory / "results.json"
    expected = {"protocol_sha256": manifest["files_sha256"]["protocol-v1.0.json"],
                "freeze_manifest_sha256": digest(FROZEN / "manifest.json"),
                "dataset_id": manifest["dataset_id"], "source_sha256": manifest["source_sha256"],
                "data_manifest_sha256": manifest["data_manifest_sha256"],
                "erratum_sha256": digest(ROOT / "work/stage4d-audit-20261031/stop-rule-erratum.json")}
    if any(report.get(key) != value for key, value in expected.items()):
        raise ValueError(f"stage {stage} provenance differs from frozen protocol/data/runtime")
    receipt = read_json(directory / "completion.json")
    compact = {key: value for key, value in report.items() if key not in ("runs", "baselines", "planned_runs")}
    compact["results_sha256"] = digest(result_path)
    compact["runs"] = {key: {field: value for field, value in record.items()
                             if field not in ("history", "evaluations")} for key, record in report["runs"].items()}
    if receipt != compact:
        raise ValueError(f"stage {stage} completion does not match original results")
    name = f"tools/run_stage{stage}.py"
    snapshot = directory / f"run_stage{stage}.source.py"
    if (report["orchestration_sha256"].get(name) != digest(snapshot)
            or digest(ROOT / name) != digest(snapshot)):
        raise ValueError(f"stage {stage} orchestration source hash mismatch")
    return {"results_path": str(result_path), "results_sha256": digest(result_path),
            "completion_sha256": digest(directory / "completion.json"),
            "orchestration_snapshot_sha256": digest(snapshot),
            "orchestration_sha256": report["orchestration_sha256"],
            "wall_seconds": report["wall_seconds"], "environment": report["environment"]}


def summarize(input_dir, core_dir, output_dir):
    warm_dir, core_dir, output = [Path(path).resolve() for path in (input_dir, core_dir, output_dir)]
    if output.exists():
        raise FileExistsError(f"summary output already exists: {output}")
    warmup, core = read_json(warm_dir / "results.json"), read_json(core_dir / "results.json")
    manifest = read_json(FROZEN / "manifest.json")
    for name, expected in manifest["files_sha256"].items():
        if digest(FROZEN / name) != expected:
            raise ValueError(f"frozen {name} hash mismatch")
    for name, expected in manifest["source_sha256"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"current frozen source hash mismatch: {name}")
    core_provenance = _validate_provenance(core_dir, core, manifest, stage=5)
    warm_provenance = _validate_provenance(warm_dir, warmup, manifest, stage=6)
    if warmup["core_provenance"] != {key: core_provenance[key] for key in
                                     ("results_sha256", "completion_sha256", "orchestration_snapshot_sha256")}:
        raise ValueError("warmup core provenance does not match the supplied original stage-5 run")
    if (warmup["orchestration_sha256"] != {**core["orchestration_sha256"],
                                           "tools/run_stage6.py": digest(warm_dir / "run_stage6.source.py")}
            or warmup["erratum_sha256"] != core["erratum_sha256"]):
        raise ValueError("warmup reused orchestration or erratum differs from core")
    protocol = read_json(FROZEN / "protocol-v1.0.json")
    all_runs = read_json(FROZEN / "planned-runs.json")["runs"]
    summary, rows, contrasts = summarize_reports(warmup, core, protocol,
        [run for run in all_runs if run["variant"] == "warmup"], [run for run in all_runs if run["variant"] == "core"])
    summary["provenance"] = {"core": core_provenance, "warmup": warm_provenance,
                             "summary_script_sha256": digest(__file__),
                             "metric_helper_sha256": digest(ROOT / "tools/summarize_stage5.py"),
                             **{name: warmup[name] for name in ("protocol_sha256", "freeze_manifest_sha256",
                                                               "dataset_id", "source_sha256", "erratum_sha256")}}
    encoded = json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    output.mkdir(parents=True, exist_ok=False)
    (output / "summary.json").write_text(encoded, encoding="utf-8")
    for name, fields, records in (("metrics.csv", METRIC_FIELDS, rows), ("contrasts.csv", CONTRAST_FIELDS, contrasts)):
        with (output / name).open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--core", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    summary = summarize(args.input, args.core, args.output)
    print(json.dumps({"status": summary["status"], "warmup_completed": summary["completed_warmup_run_count"],
                      "unresolved_distributions": summary["unresolved_distribution_count"], "final_test_used": False}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
