"""Export compact, seed-paired stage-5 results without fitted maps or samples.

Incomplete numerical integrations remain diagnostics. No aggregate is computed
from a subset of the five registered seeds, including paired comparisons.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "work/stage4-frozen-v1.0"
TARGETS = ("C1", "C2", "m2")
SPLITS = ("train", "validation", "development_holdout")
PAIRS = (("same_width", "primary", "full_w32", "factorized_w32"),
         ("matched_effective", "primary", "full_w32", "factorized_w60"),
         ("same_width", "secondary", "short_w32", "factorized_w32"),
         ("matched_effective", "secondary", "short_w43", "factorized_w60"))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique_object)


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    return float(value)


def _seed_statistics(values, seeds):
    valid = [seed for seed in seeds if values.get(seed) is not None]
    complete = len(valid) == len(seeds)
    numbers = [values[seed] for seed in valid]
    return {"status": "complete" if complete else "incomplete", "n_valid": len(valid),
            "n_expected": len(seeds), "missing_seeds": [seed for seed in seeds if seed not in valid],
            "seed_values": [{"seed": seed, "value": values.get(seed)} for seed in seeds],
            "mean": statistics.mean(numbers) if complete else None,
            "sample_sd_ddof1": statistics.stdev(numbers) if complete and len(numbers) > 1 else None}


def _readout_metrics(readout, *, direct=False):
    result = {}
    scores = {**readout["scores"], "development_holdout_128_shots":
              readout["128_shot_holdout" if direct else "128_shot_holdout_frozen_map"]}
    if set(scores) != {*SPLITS, "development_holdout_128_shots"}:
        raise ValueError("readout must contain the three registered splits and 128-shot sensitivity")
    for split, score in scores.items():
        if tuple(score["target_names"]) != TARGETS or set(score["rmse"]) != set(TARGETS):
            raise ValueError("readout target names differ from C1/C2/m2")
        for target in TARGETS:
            name = f"readout.{split}.rmse.{target}"
            result[name] = _number(score["rmse"][target], name)
        if not direct:
            for metric in ("mean_standardized_rmse", "mean_standardized_mse"):
                name = f"readout.{split}.{metric}"
                result[name] = _number(score[metric], name)
    return result


def _distribution_metrics(distribution, *, has_latent, protocol):
    history = distribution["history"]
    if not isinstance(history, list) or not history:
        raise ValueError("distribution history must contain the attempted orders")
    orders = protocol["distribution_evaluation"]["quadrature_orders"]
    attempted = [item["order"] for item in history]
    if attempted != (orders[:len(history)] if has_latent else [None]):
        raise ValueError("distribution orders differ from the frozen sequence")
    status = distribution["status"]
    converged = distribution["converged"]
    if not isinstance(converged, bool):
        raise ValueError("distribution convergence flag must be boolean")
    if status not in ("exact", "empirically_converged", "unresolved_integral", "normalization_failed"):
        raise ValueError("unknown distribution status")
    if converged != (status in ("exact", "empirically_converged")):
        raise ValueError("distribution convergence status is inconsistent")
    if converged and status != ("empirically_converged" if has_latent else "exact"):
        raise ValueError("distribution status disagrees with latent configuration")
    if status == "unresolved_integral" and (not has_latent or attempted != orders):
        raise ValueError("unresolved integration must retain every registered attempted order")
    selected = distribution["selected_order"]
    if selected != (attempted[-1] if converged and has_latent else None):
        raise ValueError("selected quadrature order is inconsistent")
    last = history[-1]
    if not converged:
        if distribution.get("log_probabilities", "missing") is not None:
            raise ValueError("unaccepted integration must not expose accepted log probabilities")
        if status == "normalization_failed" and last["metrics"]["normalization_ok"] is not False:
            raise ValueError("normalization failure must retain a failed last-order check")
        if status == "unresolved_integral" and (last["metrics"]["normalization_ok"] is not True
                                               or last["consecutive_passes"] >= 2):
            raise ValueError("unresolved integration must be normalized but not satisfy the stopping rule")
    if converged:
        if distribution.get("log_probabilities") is None:
            raise ValueError("accepted integration is missing its log probabilities")
        if last["metrics"]["normalization_ok"] is not True:
            raise ValueError("converged distribution failed normalization")
        if has_latent and (len(history) < 3 or last["consecutive_passes"] < 2):
            raise ValueError("converged distribution lacks two adjacent passing comparisons")
        for item in history[-2:] if has_latent else []:
            comparison = item["comparison"]
            limits = protocol["distribution_evaluation"]["acceptance_requires_both"]
            if (comparison["passed"] is not True
                    or _number(comparison["kl_absolute_change"], "KL change") > limits["KL_successive_absolute_change"]
                    or _number(comparison["q_total_variation"], "Q TV change") > limits["successive_Q_total_variation"]):
                raise ValueError("convergence comparison violates frozen tolerances")
    names = ("kl_p_q", "total_variation", "normalization_error")
    result = {f"distribution.{name}": _number(last["metrics"][name], name) if converged else None
              for name in names}
    result.update({f"distribution.targets_absolute_error.{target}":
                   _number(last["metrics"]["targets_absolute_error"][target], target) if converged else None
                   for target in TARGETS})
    # All attempted-order scalars are retained as diagnostics, never pooled as valid scores.
    compact_history = []
    for item in history:
        metrics = item["metrics"]
        compact_history.append({"order": item["order"], "consecutive_passes": item["consecutive_passes"],
                                "comparison": item["comparison"],
                                "metrics": {key: metrics[key] for key in
                                            (*names, "normalization_ok", "targets_absolute_error")}})
    diagnostic = {"status": status, "converged": converged, "selected_order": selected,
                  "last_attempted_order": attempted[-1], "history": compact_history}
    return result, diagnostic


def _checkpoint_metrics(evaluation, run, protocol, epoch):
    if evaluation["epoch"] != epoch:
        raise ValueError("evaluation epoch does not match its checkpoint key")
    if not isinstance(evaluation.get("checkpoint_sha256"), str) or len(evaluation["checkpoint_sha256"]) != 64:
        raise ValueError("checkpoint digest is missing")
    latent = bool(run["model_config"]["latent_dim"])
    result = _readout_metrics(evaluation["readout"]) if latent else {}
    if not latent and evaluation["readout"] != {"status": "not_applicable_no_latent"}:
        raise ValueError("AR readout must be explicitly not applicable")
    diagnostic = None
    if epoch in (protocol["training"]["primary_checkpoint_epoch"], protocol["training"]["budget_check_epoch"]):
        distribution, diagnostic = _distribution_metrics(evaluation["distribution"], has_latent=latent,
                                                        protocol=protocol)
        result.update(distribution)
        dependence = evaluation["latent_dependence"]
        if dependence["has_latent"] is not latent:
            raise ValueError("dependence latent flag disagrees with run configuration")
        result["latent_dependence.rate"] = _number(dependence["rate"], "rate")
        for intervention in ("pooled", "within_point"):
            for metric in ("delta_nll", "absolute_probability_change"):
                name = f"latent_dependence.{intervention}.{metric}"
                result[name] = _number(dependence[intervention][metric]["mean"], name)
        if not latent and (evaluation.get("no_latent_control") is not True
                           or any(value != 0 for name, value in result.items()
                                  if name.startswith("latent_dependence."))):
            raise ValueError("AR no-latent control is not zero")
    return result, diagnostic


def summarize_report(report, protocol, expected_runs):
    """Validate a terminal 30-run inventory and return compact scientific tables."""
    if (report.get("purpose") != "stage5_core_experiments"
            or report.get("main_experiments_started") is not True
            or report.get("final_test_used") is not False):
        raise ValueError("requires stage-5 core experiments without final-test use")
    if report.get("status") not in ("complete", "complete_with_unresolved", "complete_with_failures"):
        raise ValueError("only terminal experiments can produce a stage-5 summary")
    if report["planned_runs"] != expected_runs:
        raise ValueError("planned runs differ from the frozen core inventory")
    ids = [run["run_id"] for run in expected_runs]
    if len(ids) != 30 or len(set(ids)) != len(ids) or set(report["runs"]) != set(ids):
        raise ValueError("run IDs must match all 30 unique frozen core runs")
    seeds = protocol["training"]["training_seed_ids"]
    epochs = protocol["training"]["monitor_checkpoints"]
    if len(seeds) != 5 or len(set(seeds)) != 5:
        raise ValueError("five unique registered training seeds are required")
    model_ids = list(dict.fromkeys(run["model_id"] for run in expected_runs))
    rows, diagnostics, failures, checkpoints = [], [], [], []
    for run in expected_runs:
        identity = run["run_id"]
        record = report["runs"][identity]
        seed = run["seeds"]["initialization"]
        if (record.get("model_id") != run["model_id"] or record.get("seed") != seed
                or record.get("variant") != "core"):
            raise ValueError(f"run identity fields mismatch: {identity}")
        if (run["checkpoint_epochs"] != epochs or run["primary_epoch"] != protocol["training"]["primary_checkpoint_epoch"]
                or run["until_epoch"] != protocol["training"]["budget_check_epoch"]):
            raise ValueError("run epoch configuration differs from frozen protocol")
        if record.get("status") == "failed":
            if not record.get("failure"):
                raise ValueError("failed run must retain a failure explanation")
            failures.append({"run_id": identity, "model_id": run["model_id"], "seed": seed,
                             "failure": record["failure"], "completed_epoch": record.get("completed_epoch")})
            continue
        if record.get("status") != "complete":
            raise ValueError("terminal summary cannot hide pending or running entries")
        if (record.get("completed_epoch") != run["until_epoch"] or record.get("resume_boundary_verified") is not True
                or [row.get("epoch") for row in record.get("history", [])] != list(range(1, run["until_epoch"] + 1))
                or set(record.get("evaluations", {})) != {str(epoch) for epoch in epochs}):
            raise ValueError(f"complete run is missing full training/checkpoint evidence: {identity}")
        for epoch in epochs:
            evaluation = record["evaluations"][str(epoch)]
            values, diagnostic = _checkpoint_metrics(evaluation, run, protocol, epoch)
            checkpoints.append({"run_id": identity, "epoch": epoch,
                                "sha256": evaluation["checkpoint_sha256"],
                                "probe_alpha": evaluation["readout"].get("frozen_probe", {}).get("alpha")})
            if diagnostic is not None:
                diagnostics.append({"run_id": identity, "epoch": epoch, **diagnostic})
            for metric, value in values.items():
                rows.append({"entity": run["model_id"], "kind": "trained_model", "seed": seed,
                             "epoch": epoch, "metric": metric, "value": value,
                             "status": "valid" if value is not None else "unresolved_distribution"})
    unresolved = [d for d in diagnostics if not d["converged"]]
    status = "complete_with_failures" if failures else "complete_with_unresolved" if unresolved else "complete"
    if status != report["status"]:
        raise ValueError("declared result status disagrees with actual failures/integrations")
    baselines = report["baselines"]
    if set(baselines["shared"]) != {"pca", "direct"} or set(baselines["random_encoder"]) != set(map(str, seeds)):
        raise ValueError("baselines require one shared PCA/direct and five independent random encoders")
    for entity, readout in baselines["shared"].items():
        for metric, value in _readout_metrics(readout, direct=entity == "direct").items():
            rows.append({"entity": entity, "kind": "shared_baseline", "seed": None,
                         "epoch": None, "metric": metric, "value": value, "status": "valid"})
    for seed in seeds:
        for metric, value in _readout_metrics(baselines["random_encoder"][str(seed)]).items():
            rows.append({"entity": "random_encoder", "kind": "random_baseline", "seed": seed,
                         "epoch": None, "metric": metric, "value": value, "status": "valid"})
    grouped = defaultdict(dict)
    for row in rows:
        if row["kind"] != "shared_baseline":
            grouped[(row["entity"], row["epoch"], row["metric"])][row["seed"]] = row["value"]
    # Even if every run fails, the planned axes remain visible as incomplete groups.
    for model_id in model_ids:
        for epoch in epochs:
            names = []
            if model_id != "ar_w32":
                for split in (*SPLITS, "development_holdout_128_shots"):
                    names.extend(f"readout.{split}.rmse.{target}" for target in TARGETS)
                    names.extend(f"readout.{split}.{metric}" for metric in
                                 ("mean_standardized_rmse", "mean_standardized_mse"))
            if epoch in (protocol["training"]["primary_checkpoint_epoch"],
                         protocol["training"]["budget_check_epoch"]):
                names.extend(f"distribution.{metric}" for metric in
                             ("kl_p_q", "total_variation", "normalization_error"))
                names.extend(f"distribution.targets_absolute_error.{target}" for target in TARGETS)
                names.append("latent_dependence.rate")
                names.extend(f"latent_dependence.{kind}.{metric}" for kind in ("pooled", "within_point")
                             for metric in ("delta_nll", "absolute_probability_change"))
            for metric in names:
                grouped[(model_id, epoch, metric)]
    aggregates = [{"entity": entity, "epoch": epoch, "metric": metric, **_seed_statistics(values, seeds)}
                  for (entity, epoch, metric), values in sorted(grouped.items(), key=lambda item: str(item[0]))]
    paired, paired_rows = [], []
    for panel, role, left, right in PAIRS:
        for epoch in epochs:
            names = sorted({key[2] for key in grouped if key[0] in (left, right) and key[1] == epoch})
            for metric in names:
                values = {}
                for seed in seeds:
                    a = grouped.get((left, epoch, metric), {}).get(seed)
                    b = grouped.get((right, epoch, metric), {}).get(seed)
                    values[seed] = a - b if a is not None and b is not None else None
                    paired_rows.append({"panel": panel, "role": role, "left": left, "right": right,
                                        "epoch": epoch, "metric": metric, "seed": seed,
                                        "difference_left_minus_right": values[seed],
                                        "status": "valid" if values[seed] is not None else "unavailable"})
                paired.append({"panel": panel, "role": role, "left": left, "right": right,
                               "epoch": epoch, "metric": metric, **_seed_statistics(values, seeds)})
    summary = {"schema_version": 1, "purpose": "stage5_core_summary", "status": status,
               "final_test_used": False, "main_experiments_started": True,
               "independent_training_seeds": seeds, "registered_run_count": len(ids),
               "checkpoint_roles": {str(epoch): "primary" if epoch == protocol["training"]["primary_checkpoint_epoch"]
                                    else "budget_sensitivity" if epoch == protocol["training"]["budget_check_epoch"]
                                    else "monitoring" for epoch in epochs},
               "completed_run_count": len(ids) - len(failures), "failures": failures,
               "unresolved_distribution_count": len(unresolved), "distribution_diagnostics": diagnostics,
               "checkpoints": checkpoints, "aggregates": aggregates, "paired_differences": paired,
               "shared_baselines": [row for row in rows if row["kind"] == "shared_baseline"],
               "interpretation": {"scope": "fixed development dataset; final points not evaluated",
                   "standard_deviation": "sample SD across training seeds, ddof=1; MC repeats are not seeds",
                   "incomplete_groups": "all seed values retained; mean and SD omitted unless all five valid",
                   "shared_baselines": "PCA and direct each computed once; no artificial seed replication",
                   "panels": "full_w32 reused across both panels, not an independent second run",
                   "claims": "five seeds do not establish significance or equivalence"}}
    return summary, rows, paired_rows


def summarize(input_dir, output_dir):
    input_file = Path(input_dir).resolve() / "results.json"
    report = read_json(input_file)
    manifest = read_json(FROZEN / "manifest.json")
    for name in ("protocol-v1.0.json", "planned-runs.json"):
        if digest(FROZEN / name) != manifest["files_sha256"][name]:
            raise ValueError(f"frozen {name} hash mismatch")
    if (report["protocol_sha256"] != manifest["files_sha256"]["protocol-v1.0.json"]
            or report["dataset_id"] != manifest["dataset_id"]
            or report["source_sha256"] != manifest["source_sha256"]):
        raise ValueError("experiment provenance differs from the frozen protocol/data/runtime")
    protocol = read_json(FROZEN / "protocol-v1.0.json")
    runs = [run for run in read_json(FROZEN / "planned-runs.json")["runs"] if run["variant"] == "core"]
    summary, rows, paired = summarize_report(report, protocol, runs)
    summary["provenance"] = {"results_path": str(input_file), "results_sha256": digest(input_file),
                             "summary_script_sha256": digest(__file__),
                             **{name: report[name] for name in ("protocol_sha256", "dataset_id", "source_sha256",
                                                               "orchestration_sha256", "environment", "wall_seconds")}}
    # Validate JSON output before creating the directory; existing evidence is never overwritten.
    encoded = json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "summary.json").write_text(encoded, encoding="utf-8")
    for name, records in (("metrics.csv", rows), ("paired-differences.csv", paired)):
        with (output / name).open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    summary = summarize(args.input, args.output)
    print(json.dumps({"status": summary["status"], "completed_runs": summary["completed_run_count"],
                      "unresolved_distributions": summary["unresolved_distribution_count"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
