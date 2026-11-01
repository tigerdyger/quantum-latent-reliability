"""Independently audit saved stage-5 artifacts without training or integration.

Recompute scalar statistics from saved probabilities, squared errors and MC
repeats. Raw data/checkpoints stay local; the output contains hashes and counts.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.run_stage5 import digest, provenance, read_json, verify_inputs

TARGETS = ("C1", "C2", "m2")
SPLITS = ("train", "validation", "development_holdout")
PAIRS = (("same_width", "primary", "full_w32", "factorized_w32"),
         ("matched_effective", "primary", "full_w32", "factorized_w60"),
         ("same_width", "secondary", "short_w32", "factorized_w32"),
         ("matched_effective", "secondary", "short_w43", "factorized_w60"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def tensor_state_equal(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(tensor_state_equal(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return isinstance(b, type(a)) and len(a) == len(b) and all(tensor_state_equal(x, y) for x, y in zip(a, b))
    return a == b


class Audit:
    def __init__(self):
        self.counts = defaultdict(int)
        self.max_absolute_difference = defaultdict(float)

    def close(self, actual, expected, category):
        a, b = np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64)
        require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(),
                f"{category}: nonfinite value or shape mismatch")
        error = float(np.max(np.abs(a - b))) if a.size else 0.
        self.max_absolute_difference[category] = max(self.max_absolute_difference[category], error)
        require(np.allclose(a, b, atol=1e-11, rtol=1e-10), f"{category}: values differ (max {error})")
        self.counts[category + "_comparisons"] += 1


def independent_distribution(log_q, probabilities, tolerance):
    """Direct N=8 state sums; no production distribution metric functions."""
    log_q = np.asarray(log_q, dtype=np.float64)
    p = np.asarray(probabilities, dtype=np.float64).mean(axis=0)
    require(log_q.shape == p.shape == (256,), "distribution requires all 256 N=8 states")
    require(not np.isnan(log_q).any() and not np.isposinf(log_q).any(), "invalid saved log Q")
    q = np.exp(log_q)
    bits = (np.arange(256)[:, None] >> np.arange(8)[None, :]) & 1
    spin = 1 - 2 * bits
    observables = np.stack([(spin * np.roll(spin, -1, axis=1)).mean(axis=1),
                            (spin * np.roll(spin, -2, axis=1)).mean(axis=1),
                            spin.mean(axis=1) ** 2], axis=1)
    positive = p > 0
    normalization = float(abs(q.sum() - 1))
    return {"kl_p_q": float(np.sum(p[positive] * (np.log(p[positive]) - log_q[positive]))),
            "total_variation": float(np.abs(p - q).sum() / 2),
            "normalization_error": normalization, "normalization_ok": normalization <= tolerance,
            "target_point_count": len(probabilities), "normalization_tolerance": tolerance,
            "targets_exact": dict(zip(TARGETS, (p @ observables).tolist())),
            "targets_model": dict(zip(TARGETS, (q @ observables).tolist())),
            "targets_absolute_error": dict(zip(TARGETS, np.abs((p - q) @ observables).tolist()))}


def verify_distribution(distribution, probabilities, protocol, latent, audit):
    configuration = protocol["distribution_evaluation"]
    history = distribution["history"]
    require(bool(history), "empty quadrature history")
    orders = [r["order"] for r in history]
    require(orders == (configuration["quadrature_orders"][:len(history)] if latent else [None]),
            "quadrature order sequence differs")
    consecutive = 0
    for i, item in enumerate(history):
        if i == 0:
            require(item["comparison"] is None, "first quadrature order cannot have a comparison")
        else:
            comparison = item["comparison"]
            limits = configuration["acceptance_requires_both"]
            delta = abs(item["metrics"]["kl_p_q"] - history[i - 1]["metrics"]["kl_p_q"])
            audit.close(comparison["kl_absolute_change"], delta, "quadrature_history")
            tv = comparison["q_total_variation"]
            require(isinstance(tv, (int, float)) and not isinstance(tv, bool)
                    and math.isfinite(tv) and tv >= 0,
                    "quadrature q_total_variation must be a finite nonnegative number")
            passed = (delta <= limits["KL_successive_absolute_change"]
                      and tv <= limits["successive_Q_total_variation"])
            require(comparison["passed"] is bool(passed), "quadrature pass flag differs from its tolerances")
            consecutive = consecutive + 1 if passed else 0
        require(item["consecutive_passes"] == consecutive, "quadrature consecutive-pass count differs")
        if i < len(history) - 1:
            require(consecutive < 2, "integration continued after the first qualifying order")
    last = history[-1]["metrics"]
    selected = distribution["converged"]
    require(type(selected) is bool, "converged must be boolean")
    require(distribution["last_log_probabilities"] is not None, "last attempted log Q was not saved")
    if selected:
        require(distribution["status"] == ("empirically_converged" if latent else "exact"),
                "accepted distribution status differs from model type")
        require(distribution["selected_order"] == (orders[-1] if latent else None), "selected order differs")
        require(not latent or consecutive >= 2, "accepted integration lacks two passing comparisons")
        require(distribution["log_probabilities"] is not None, "accepted log Q is missing")
        audit.close(distribution["log_probabilities"], distribution["last_log_probabilities"], "saved_log_q")
    else:
        require(distribution["status"] in ("unresolved_integral", "normalization_failed"), "unknown unresolved status")
        require(distribution["log_probabilities"] is None and distribution["selected_order"] is None,
                "unresolved result exposes selected Q")
        if distribution["status"] == "unresolved_integral":
            require(latent and orders == configuration["quadrature_orders"] and consecutive < 2,
                    "unresolved result did not exhaust its registered orders")
        audit.counts["unresolved_integrals"] += 1
    computed = independent_distribution(distribution["last_log_probabilities"], probabilities,
                                        configuration["normalization_abs_tolerance"])
    for name in ("kl_p_q", "total_variation", "normalization_error", "normalization_tolerance"):
        audit.close(last[name], computed[name], "distribution")
    for name in ("targets_exact", "targets_model", "targets_absolute_error"):
        audit.close([last[name][t] for t in TARGETS], [computed[name][t] for t in TARGETS], "distribution")
    require(last["normalization_ok"] is computed["normalization_ok"]
            and last["target_point_count"] == len(probabilities), "distribution normalization/mixture count differs")
    require(not selected or computed["normalization_ok"], "accepted distribution is not normalized")
    require(distribution["status"] != "normalization_failed" or not computed["normalization_ok"],
            "normalization failure status lacks a failed check")
    audit.counts["distribution_evaluations"] += 1
    audit.counts["accepted_distribution_evaluations"] += int(selected)
    values = {f"distribution.{name}": computed[name] if selected else None
              for name in ("kl_p_q", "total_variation", "normalization_error")}
    values.update({f"distribution.targets_absolute_error.{t}": computed["targets_absolute_error"][t]
                   if selected else None for t in TARGETS})
    return values


def verify_readout(readout, arrays, audit, direct=False):
    scale = None
    if not direct:
        probe = readout["frozen_probe"]
        require(np.shape(readout["features_by_point"]) == (len(arrays["point_ids"]), 5), "readout feature shape")
        require(readout["point_ids"] == arrays["point_ids"].tolist(), "readout physical point IDs differ")
        require(np.shape(probe["coefficients"]) == (5, 3) and np.shape(probe["intercept"]) == (3,),
                "ridge map shape differs")
        scale = np.asarray(probe["target_scale"], dtype=float)
        expected_scale = np.maximum(arrays["targets"][arrays["train_indices"]].std(axis=0), 1e-8)
        audit.close(scale, expected_scale, "probe_training_scale")
    scores = {**readout["scores"], "development_holdout_128_shots":
              readout["128_shot_holdout" if direct else "128_shot_holdout_frozen_map"]}
    require(set(scores) == {*SPLITS, "development_holdout_128_shots"}, "readout split inventory differs")
    values = {}
    for split, score in scores.items():
        indices = arrays[("development_holdout" if split.endswith("128_shots") else split) + "_indices"]
        errors = np.asarray(score["point_squared_errors"], dtype=float)
        require(errors.shape == (len(indices), 3) and np.isfinite(errors).all() and np.all(errors >= 0),
                "invalid point squared errors")
        require(score["n_points"] == len(indices) and tuple(score["target_names"]) == TARGETS,
                "readout scoring unit differs")
        rmse = np.sqrt(errors.mean(axis=0))
        audit.close([score["rmse"][t] for t in TARGETS], rmse, "readout_rmse")
        values.update({f"readout.{split}.rmse.{t}": float(rmse[i]) for i, t in enumerate(TARGETS)})
        if scale is not None:
            for name, value in (("mean_standardized_rmse", float((rmse / scale).mean())),
                                ("mean_standardized_mse", float((errors / scale ** 2).mean()))):
                audit.close(score[name], value, "readout_standardized")
                values[f"readout.{split}.{name}"] = value
    audit.counts["readout_maps"] += int(not direct)
    return values


def verify_mc_summary(summary, matrix, audit):
    matrix = np.asarray(matrix, dtype=float)
    require(matrix.ndim == 2 and matrix.shape[0] == 20 and np.isfinite(matrix).all(), "invalid MC repeat matrix")
    row_means = matrix.mean(axis=1)
    for name, value in (("mean", row_means.mean()), ("per_point_mean", matrix.mean(axis=0)),
                        ("mc_std", row_means.std(ddof=1)), ("per_point_mc_std", matrix.std(axis=0, ddof=1))):
        audit.close(summary[name], value, "latent_mc")
    return float(row_means.mean())


def verify_dependence(dependence, latent, arrays, seed, audit):
    require(dependence["has_latent"] is latent and dependence["seed"] == seed,
            "latent dependence identity differs")
    points = len(arrays["development_holdout_indices"])
    require(dependence["mc_repeats"] == len(dependence["repeats"]) == 20
            and dependence["points"] == points and dependence["shots_per_point"] == 256,
            "latent evaluation budget differs")
    rates = np.asarray(dependence["rate_per_point"], dtype=float)
    require(rates.shape == (points,), "rate point count differs")
    audit.close(dependence["rate"], rates.mean(), "latent_rate")
    verify_mc_summary(dependence["original_nll"],
                      [r["original_nll_per_point"] for r in dependence["repeats"]], audit)
    result = {"latent_dependence.rate": float(rates.mean())}
    if not latent:
        require(np.all(rates == 0), "AR posterior rate is not zero")
    for intervention in ("pooled", "within_point"):
        for metric in ("delta_nll", "absolute_probability_change"):
            matrix = []
            for index, repeat in enumerate(dependence["repeats"]):
                require(repeat["repeat"] == index, "MC repeat ordering differs")
                row = repeat[intervention][metric + "_per_point"]
                require(len(row) == points, "MC point count differs")
                audit.close(repeat[intervention][metric], np.mean(row), "latent_repeat_mean")
                matrix.append(row)
            mean = verify_mc_summary(dependence[intervention][metric], matrix, audit)
            result[f"latent_dependence.{intervention}.{metric}"] = mean
            if not latent:
                require(np.all(np.asarray(matrix) == 0), "AR intervention has nonzero raw repeats")
    audit.counts["latent_evaluations"] += 1
    return result


def verify_seed_statistics(row, expected, seeds, audit):
    valid = [s for s in seeds if expected.get(s) is not None]
    missing = [s for s in seeds if s not in valid]
    require(row["n_expected"] == 5 and row["n_valid"] == len(valid) and row["missing_seeds"] == missing,
            "summary valid/missing seed counts differ")
    require([v["seed"] for v in row["seed_values"]] == seeds, "summary seed ordering differs")
    for item in row["seed_values"]:
        value = expected.get(item["seed"])
        if value is None:
            require(item["value"] is None, "missing raw value exposed as a summary score")
        else:
            audit.close(item["value"], value, "summary_seed_values")
    require(row["status"] == ("incomplete" if missing else "complete"), "summary completeness differs")
    if missing:
        require(row["mean"] is None and row["sample_sd_ddof1"] is None,
                "incomplete five-seed group exposes an aggregate")
    else:
        numbers = [expected[s] for s in seeds]
        audit.close(row["mean"], statistics.mean(numbers), "summary_mean")
        audit.close(row["sample_sd_ddof1"], statistics.stdev(numbers), "summary_sample_sd")


def verify_summary(summary, groups, shared, seeds, audit):
    found = set()
    for row in summary["aggregates"]:
        key = row["entity"], row["epoch"], row["metric"]
        require(key in groups and key not in found, "unexpected/duplicate aggregate")
        found.add(key)
        verify_seed_statistics(row, groups[key], seeds, audit)
    require(found == set(groups), "summary omitted aggregate groups")
    expected_pairs = {}
    for panel, role, left, right in PAIRS:
        for entity, epoch, metric in groups:
            if entity == left:
                a, b = groups[(left, epoch, metric)], groups[(right, epoch, metric)]
                expected_pairs[(panel, role, left, right, epoch, metric)] = {
                    seed: a[seed] - b[seed] if a.get(seed) is not None and b.get(seed) is not None else None
                    for seed in seeds}
    seen = set()
    for row in summary["paired_differences"]:
        key = tuple(row[k] for k in ("panel", "role", "left", "right", "epoch", "metric"))
        require(key in expected_pairs and key not in seen, "unexpected/duplicate paired comparison")
        seen.add(key)
        verify_seed_statistics(row, expected_pairs[key], seeds, audit)
    require(seen == set(expected_pairs), "paired comparison was omitted")
    shared_seen = set()
    for row in summary["shared_baselines"]:
        key = row["entity"], row["metric"]
        require(key in shared and key not in shared_seen and row["seed"] is None and row["epoch"] is None,
                "shared baseline was omitted or artificially replicated")
        shared_seen.add(key)
        audit.close(row["value"], shared[key], "shared_baseline_summary")
    require(shared_seen == set(shared), "shared baseline metrics missing")
    audit.counts["aggregate_groups"] = len(groups)
    audit.counts["paired_groups"] = len(expected_pairs)
    return expected_pairs


def verify_csv(path, expected, key_fields, value_field, audit):
    seen = set()
    with Path(path).open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = tuple(None if row[k] == "" else int(row[k]) if k in ("seed", "epoch") else row[k]
                        for k in key_fields)
            require(key in expected and key not in seen, f"unexpected/duplicate CSV row: {path.name}")
            seen.add(key)
            value = expected[key]
            if value is None:
                require(row[value_field] == "", "CSV exposes unresolved score")
            else:
                audit.close(float(row[value_field]), value, "csv_values")
    require(seen == set(expected), f"CSV omitted metrics: {path.name}")


def verify(input_dir, summary_dir):
    input_dir, summary_dir = Path(input_dir).resolve(), Path(summary_dir).resolve()
    report = read_json(input_dir / "results.json")
    receipt = read_json(input_dir / "completion.json")
    summary = read_json(summary_dir / "summary.json")
    plan = read_json(input_dir / "execution-plan.json")
    require(report["status"] in ("complete", "complete_with_unresolved") and not report["failures"],
            "all 30 core runs must finish before this full-artifact audit")
    require(report["purpose"] == "stage5_core_experiments" and report["main_experiments_started"] is True
            and report["final_test_used"] is False, "wrong stage-5 result boundary")
    protocol, runs, arrays, _, frozen_verification = verify_inputs(
        plan["freeze_path"], plan["erratum_path"], plan["data_path"])
    current = provenance(plan["freeze_path"], plan["erratum_path"], plan["data_path"])
    require(plan["provenance"] == current and all(report[k] == v for k, v in current.items()),
            "saved execution provenance differs from frozen/current inputs")
    require(report["dataset_id"] == plan["dataset_id"] == frozen_verification["dataset_id"],
            "execution dataset identity differs from verified artifact")
    require(report["planned_runs"] == plan["runs"] == runs and len(runs) == 30,
            "execution inventory differs from all 30 frozen core runs")
    require(set(report["runs"]) == {r["run_id"] for r in runs}, "run record inventory differs")
    require(digest(input_dir / "run_stage5.source.py") == report["orchestration_sha256"]["tools/run_stage5.py"],
            "runner snapshot hash differs")
    expected_receipt = {k: v for k, v in report.items() if k not in ("runs", "baselines", "planned_runs")}
    expected_receipt["results_sha256"] = digest(input_dir / "results.json")
    expected_receipt["runs"] = {key: {k: v for k, v in record.items() if k not in ("history", "evaluations")}
                                for key, record in report["runs"].items()}
    require(receipt == expected_receipt, "completion receipt differs from actual results")
    require(summary["provenance"]["results_sha256"] == expected_receipt["results_sha256"], "summary input hash differs")
    require(summary["provenance"]["summary_script_sha256"] == digest(ROOT / "tools/summarize_stage5.py"),
            "summary script changed after export")
    require(all(summary["provenance"][k] == report[k] for k in
                ("protocol_sha256", "dataset_id", "source_sha256", "orchestration_sha256")),
            "summary protocol/data/source provenance differs")
    require(summary["status"] == report["status"] and summary["completed_run_count"] == 30
            and summary["final_test_used"] is False, "summary scope/count differs")
    audit, groups, shared = Audit(), defaultdict(dict), {}
    summarized_checkpoints = {(r["run_id"], r["epoch"]): r for r in summary["checkpoints"]}
    summarized_distributions = {(r["run_id"], r["epoch"]): r for r in summary["distribution_diagnostics"]}
    require(len(summary["checkpoints"]) == len(summarized_checkpoints) == 120
            and len(summary["distribution_diagnostics"]) == len(summarized_distributions) == 60,
            "summary checkpoint/distribution inventories contain duplicates or omissions")
    hashes, unresolved_entries = {}, []
    train_probabilities = arrays["probabilities"][arrays["train_indices"]]
    require(train_probabilities.shape == (35, 256), "training mixture must have 35 exact point distributions")
    samples = {}
    for split in ("train", "validation"):
        x = arrays["samples"][arrays[split + "_indices"]].reshape(-1, 8).astype(np.float32)
        samples[split] = {"shape": list(x.shape), "dtype": "torch.float32",
                          "sha256": hashlib.sha256(x.tobytes(order="C")).hexdigest()}
    sources = {**report["source_sha256"], **report["orchestration_sha256"]}
    for run in runs:
        identity, seed = run["run_id"], run["seeds"]["initialization"]
        record = report["runs"][identity]
        require(record["status"] == "complete" and record["completed_epoch"] == 400
                and record["resume_boundary_verified"] is True and record["model_id"] == run["model_id"]
                and record["seed"] == seed and record["variant"] == "core", "completed run identity differs")
        folder = input_dir / "runs" / identity
        contract = read_json(folder / "contract.json")
        for name in ("model_config", "training_config", "seeds", "checkpoint_epochs"):
            require(contract[name] == run[name], f"checkpoint contract {name} differs")
        require(contract["source_sha256"] == sources and contract["data"] == {
            "id": report["dataset_id"], "training_samples": samples["train"], "validation_samples": samples["validation"]},
            "checkpoint source/data contract differs")
        require(contract["model_input_fields"] == contract["validation_input_fields"] == ["samples"]
                and contract["selection_policy"] == "fixed_epochs_no_metric_selection", "checkpoint input/selection policy differs")
        require(all(contract["environment"][k] == report["environment"][k]
                    for k in ("python", "torch", "numpy", "platform", "device", "threads"))
                and contract["environment"]["dtype"] == "torch.float32"
                and contract["environment"]["deterministic_algorithms"] is True,
                "checkpoint runtime environment differs")
        contract_sha = hashlib.sha256((json.dumps(contract, sort_keys=True, ensure_ascii=False,
                                      indent=2, allow_nan=False) + "\n").encode()).hexdigest()
        history = read_json(folder / "history.json")
        require(history == record["history"] and [r["epoch"] for r in history] == list(range(1, 401)),
                "400-epoch history differs")
        require(set(record["evaluations"]) == {"50", "100", "200", "400"}, "evaluation checkpoint set differs")
        hashes[identity] = {}
        for epoch in (50, 100, 200, 400):
            checkpoint = folder / f"epoch-{epoch:06d}.pt"
            state = torch.load(checkpoint, weights_only=True, map_location="cpu")
            evaluation = record["evaluations"][str(epoch)]
            checksum = digest(checkpoint)
            require(evaluation["checkpoint_sha256"] == checksum and evaluation["epoch"] == epoch,
                    "actual checkpoint hash/epoch differs from evaluation")
            exported = summarized_checkpoints[(identity, epoch)]
            require(exported["sha256"] == checksum and exported["probe_alpha"] ==
                    evaluation["readout"].get("frozen_probe", {}).get("alpha"),
                    "summary checkpoint hash/probe selection differs")
            require(state["epoch"] == epoch and state["contract"] == contract
                    and state["contract_sha256"] == contract_sha and state["history"] == history[:epoch],
                    "checkpoint contract/history differs")
            require(all(torch.isfinite(t).all().item() for t in state["model_state"].values()), "nonfinite saved model")
            require(set(state["rng_states"]) == {"batch", "posterior", "evaluation"}, "checkpoint RNG state missing")
            hashes[identity][str(epoch)] = checksum
            audit.counts["checkpoints"] += 1
            if epoch == 200:
                require(checksum == record["boundary_200_sha256"], "primary checkpoint changed after continuation")
            if epoch == 400:
                latest = torch.load(folder / "latest.pt", weights_only=True, map_location="cpu")
                require(tensor_state_equal(state, latest), "latest checkpoint differs from epoch 400")
                audit.counts["latest_400_identical_bytes"] += int(digest(folder / "latest.pt") == checksum)
            latent = bool(run["model_config"]["latent_dim"])
            metrics = verify_readout(evaluation["readout"], arrays, audit) if latent else {}
            if not latent:
                require(evaluation["readout"] == {"status": "not_applicable_no_latent"}, "AR cannot have a latent probe")
            if epoch in (200, 400):
                metrics.update(verify_distribution(evaluation["distribution"], train_probabilities, protocol, latent, audit))
                if not evaluation["distribution"]["converged"]:
                    unresolved_entries.append({"run_id": identity, "epoch": epoch})
                diagnostic = summarized_distributions[(identity, epoch)]
                raw_distribution = evaluation["distribution"]
                require(all(diagnostic[k] == raw_distribution[k] for k in ("status", "converged", "selected_order"))
                        and diagnostic["last_attempted_order"] == raw_distribution["history"][-1]["order"],
                        "summary quadrature status differs")
                require(len(diagnostic["history"]) == len(raw_distribution["history"]),
                        "summary quadrature attempts missing")
                for compact, raw in zip(diagnostic["history"], raw_distribution["history"]):
                    require(all(compact[k] == raw[k] for k in ("order", "comparison", "consecutive_passes"))
                            and all(raw["metrics"][k] == v for k, v in compact["metrics"].items()),
                            "summary quadrature history differs")
                metrics.update(verify_dependence(evaluation["latent_dependence"], latent, arrays,
                                                  run["seeds"]["evaluation"], audit))
                if not latent:
                    require(evaluation["no_latent_control"] is True, "AR control flag failed")
            for metric, value in metrics.items():
                groups[(run["model_id"], epoch, metric)][seed] = value
        require(record["unresolved_epochs"] == [e for e in (200, 400)
                if not record["evaluations"][str(e)]["distribution"]["converged"]],
                "run unresolved-epoch list differs")
    baselines = report["baselines"]
    seeds = protocol["training"]["training_seed_ids"]
    require(set(baselines["shared"]) == {"pca", "direct"}
            and set(baselines["random_encoder"]) == set(map(str, seeds)), "baseline multiplicity differs")
    pca = baselines["shared"]["pca"]["fitted_pca"]
    require(np.shape(pca["components"]) == (2, 8) and pca["n_training_snapshots"] == 35 * 256,
            "PCA shape/training budget differs")
    for name, baseline in baselines["shared"].items():
        for metric, value in verify_readout(baseline, arrays, audit, direct=name == "direct").items():
            shared[(name, metric)] = value
    for seed in seeds:
        for metric, value in verify_readout(baselines["random_encoder"][str(seed)], arrays, audit).items():
            groups[("random_encoder", None, metric)][seed] = value
    pairs = verify_summary(summary, groups, shared, seeds, audit)
    metric_rows = {(entity, epoch, metric, seed): value for (entity, epoch, metric), values in groups.items()
                   for seed, value in values.items()}
    metric_rows.update({(entity, None, metric, None): value for (entity, metric), value in shared.items()})
    verify_csv(summary_dir / "metrics.csv", metric_rows, ("entity", "epoch", "metric", "seed"), "value", audit)
    paired_rows = {(*key, seed): value for key, values in pairs.items() for seed, value in values.items()}
    verify_csv(summary_dir / "paired-differences.csv", paired_rows,
               ("panel", "role", "left", "right", "epoch", "metric", "seed"), "difference_left_minus_right", audit)
    require(audit.counts["checkpoints"] == 120 and audit.counts["distribution_evaluations"] == 60,
            "full checkpoint/evaluation audit count differs")
    require(summary["unresolved_distribution_count"] == audit.counts["unresolved_integrals"], "unresolved count differs")
    require(report["unresolved_integrals"] == unresolved_entries
            and report["status"] == ("complete_with_unresolved" if unresolved_entries else "complete"),
            "raw unresolved list/completion status differs from actual evaluations")
    return {"schema_version": 1, "purpose": "stage5_independent_artifact_verification", "status": "verified",
            "created_at_utc": datetime.now(timezone.utc).isoformat(), "final_test_used": False,
            "main_experiments_verified": True, "run_count": 30, "counts": dict(audit.counts),
            "max_absolute_differences": dict(audit.max_absolute_difference),
            "results_sha256": expected_receipt["results_sha256"],
            "completion_sha256": digest(input_dir / "completion.json"),
            "summary_sha256": digest(summary_dir / "summary.json"),
            "verification_script_sha256": digest(__file__), "checkpoint_sha256": hashes,
            "frozen_bundle_checked_separately": frozen_verification,
            "development_dataset_id": report["dataset_id"],
            "limits": "Recomputed saved scalar evidence; no optimization, numerical integration, final-point evaluation, or authenticity claim beyond local consistency."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    # Reserve a fresh evidence path before reading artifacts; never overwrite a prior audit.
    with args.output.open("x", encoding="utf-8") as stream:
        try:
            result = verify(args.input, args.summary)
        except Exception as exc:
            json.dump({"status": "failed", "purpose": "stage5_independent_artifact_verification",
                       "error_type": type(exc).__name__, "error": str(exc),
                       "verification_script_sha256": digest(__file__)}, stream, indent=2)
            stream.write("\n")
            raise
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status": result["status"], "runs": result["run_count"], "counts": result["counts"]}))


if __name__ == "__main__":
    main()
