"""Audit final-bank identities, real encoder forwards and independent statistics.

This checks saved evaluation artifacts without fitting any map, changing a
checkpoint or repeating training. The full MC forward is repeated for the
first registered seed of factorized/full/AR at both frozen epochs.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quantum_latent.evaluation import latent_dependence
from quantum_latent.experiment import initialize_model
from quantum_latent.final_data import load_final_bank
from quantum_latent.protocol import json_bytes, sha256_bytes, write_json
from tools.check_stage4d import digest, load_development, read_json
from tools.verify_stage5 import (Audit, PAIRS, TARGETS, require, verify_csv,
                                verify_dependence, verify_distribution)
from tools.verify_stage6 import explicit_moments, verify_statistics

SCOPE = "training_parameter_mixture_reused_from_stage5"
MODELS = ("factorized_w32", "short_w32", "full_w32", "ar_w32", "factorized_w60", "short_w43")
SUFFIXES = ("rmse.C1", "rmse.C2", "rmse.m2", "mean_standardized_rmse", "mean_standardized_mse")


def expected_metric_direction(metric):
    """Independent semantic labels; do not use the summary writer as the oracle."""
    readout = {f"readout.{split}.{suffix}" for split in ("final", "final_128_shots")
               for suffix in SUFFIXES}
    if metric in readout or metric in {f"distribution.train_mixture.targets_absolute_error.{t}" for t in TARGETS}:
        return "lower_error_is_better"
    if metric in ("distribution.train_mixture.kl_p_q", "distribution.train_mixture.total_variation"):
        return "lower_discrepancy_is_better"
    if metric == "distribution.train_mixture.normalization_error":
        return "numerical_diagnostic_not_model_quality"
    if metric == "latent_dependence.rate":
        return "posterior_prior_KL_rate_no_quality_ordering"
    if metric in {f"latent_dependence.{kind}.{name}" for kind in ("pooled", "within_point")
                  for name in ("delta_nll", "absolute_probability_change")}:
        return "perturbation_sensitivity_no_quality_ordering"
    raise ValueError(f"unregistered metric direction: {metric}")


def check_latent_invariants(dependence, points):
    """Check every raw MC entry, including records without a full forward repeat.

    One float32 epsilon is allowed for rounding, not for metric changes.
    Values are checked as saved and are never clipped. Signed delta
    NLL has no sign constraint because an intervention may improve the score.
    """
    tolerance = float(np.finfo(np.float32).eps)

    def checked(value, shape, name, *, lower=None, upper=None):
        array = np.asarray(value)
        require(array.dtype.kind in "iuf", f"{name}: raw entries must be real numbers")
        array = array.astype(np.float64)
        require(array.shape == shape and np.isfinite(array).all(),
                f"{name}: nonfinite value or raw shape differs from {shape}")
        require(lower is None or bool(np.all(array >= lower - tolerance)),
                f"{name}: below legal lower bound {lower}")
        require(upper is None or bool(np.all(array <= upper + tolerance)),
                f"{name}: above legal upper bound {upper}")
        return array

    repeats = dependence["repeats"]
    require(len(repeats) == 20, "latent raw matrix requires 20 MC repeats")
    checked(dependence["rate_per_point"], (points,), "posterior KL rate", lower=0.)
    original_nll = checked([row["original_nll_per_point"] for row in repeats], (20, points),
                           "original Bernoulli NLL", lower=0.)
    for kind in ("pooled", "within_point"):
        delta_nll = checked([row[kind]["delta_nll_per_point"] for row in repeats],
                            (20, points), f"{kind} signed delta NLL")
        # Summing a saved difference back to its baseline can lose precision in
        # proportion to both terms. This only permits float32-scale roundoff.
        shuffled_nll = original_nll + delta_nll
        addition_tolerance = tolerance * np.maximum(1., np.abs(original_nll) + np.abs(delta_nll))
        require(np.isfinite(shuffled_nll).all() and bool(np.all(shuffled_nll >= -addition_tolerance)),
                f"{kind} implied shuffled Bernoulli NLL: below legal lower bound or nonfinite")
        checked([row[kind]["absolute_probability_change_per_point"] for row in repeats],
                (20, points), f"{kind} absolute probability change", lower=0., upper=1.)


def check_final_artifacts(final_data, directory):
    files = {path.name: digest(path) for path in Path(directory).iterdir() if path.is_file()}
    require(final_data.get("artifacts_sha256") == files,
            "final-data artifact hash inventory differs from actual files")


def check_distribution_provenance(evaluation, saved_distribution, run_id, epoch, core_sha256):
    expected = {"core_results_sha256": core_sha256, "run_id": run_id, "epoch": epoch,
                "distribution_sha256": sha256_bytes(json_bytes(saved_distribution))}
    require(evaluation.get("distribution_provenance") == expected,
            "checkpoint distribution provenance differs from sealed core result")


def independent_prediction(probe, features):
    return (((features - np.asarray(probe["feature_mean"])) / np.asarray(probe["feature_scale"]))
            @ np.asarray(probe["coefficients"]) + np.asarray(probe["intercept"])) \
        * np.asarray(probe["target_scale"]) + np.asarray(probe["target_mean"])


def check_score(score, predicted, targets, scale, audit):
    require(score["n_points"] == len(targets) and score["target_names"] == list(TARGETS)
            and set(score["rmse"]) == set(TARGETS), "readout point count or target inventory differs")
    errors = (predicted - targets) ** 2
    rmse = np.sqrt(errors.mean(0))
    audit.close(score["point_squared_errors"], errors, "forward_point_errors")
    audit.close([score["rmse"][key] for key in TARGETS], rmse, "forward_rmse")
    values = {"rmse." + key: float(rmse[i]) for i, key in enumerate(TARGETS)}
    if scale is not None:
        for key, value in (("mean_standardized_rmse", float((rmse / scale).mean())),
                           ("mean_standardized_mse", float((errors / scale ** 2).mean()))):
            audit.close(score[key], value, "forward_standardized")
            values[key] = value
    return values


def encoder_coordinates(model, samples):
    model.eval()
    flat = samples.reshape(-1, 8)
    means = []
    with torch.no_grad():
        for start in range(0, len(flat), 4096):
            mean, _ = model.encode(torch.tensor(flat[start:start + 4096], dtype=torch.float32))
            means.append(mean.double().numpy())
    return np.concatenate(means).reshape(len(samples), samples.shape[1], 2)


def check_readout(readout, arrays, audit, *, probe=None, coordinates=None, direct=False):
    require(readout["status"] == "complete", "readout status differs")
    require(set(readout["scores"]) == {"final"}, "readout contains an unexpected scoring split")
    require(readout["point_ids"] == arrays["point_ids"].tolist(), "readout point identities/order differ")
    if not direct:
        require(readout["probe_sha256"] == sha256_bytes(json_bytes(probe)), "probe changed after freezing")
        scale = np.asarray(probe["target_scale"])
    else:
        scale = None
    result = {}
    for shots, split in ((256, "final"), (128, "final_128_shots")):
        item = readout if shots == 256 else readout["128_shot_final" if direct else "128_shot_final_frozen_map"]
        score = readout["scores"]["final"] if shots == 256 else item
        if direct:
            spin = 1. - 2. * arrays["samples"][:, :shots].astype(float)
            predicted = np.column_stack([
                (spin * np.roll(spin, -1, 2)).mean((1, 2)),
                (spin * np.roll(spin, -2, 2)).mean((1, 2)),
                (spin.mean(2) ** 2).mean(1)])
        else:
            features = explicit_moments(coordinates[:, :shots])
            audit.close(item["features_by_point"], features, "actual_features")
            predicted = independent_prediction(probe, features)
        audit.close(item["predictions_by_point"], predicted, "frozen_predictions")
        scores = check_score(score, predicted, arrays["targets"], scale, audit)
        result.update({f"readout.{split}.{k}": v for k, v in scores.items()})
    audit.counts["readout_maps"] += int(not direct)
    return result


def expected_contrasts(groups):
    """Enumerate the registered comparisons independently of the summarizer."""
    expected = set()
    def add(family, panel, left, right): expected.add((family, panel, left, right))
    def metrics(model, epoch): return {m for e, ep, m in groups if e == model and ep == epoch}
    for panel, _, left, right in PAIRS:
        for epoch in (200, 400):
            for metric in metrics(left, epoch):
                add("context", panel, (left, epoch, metric), (right, epoch, metric))
    for model in MODELS:
        for metric in metrics(model, 200):
            add("budget_400_minus_200", "fixed_checkpoints", (model, 400, metric), (model, 200, metric))
        for epoch in (200, 400):
            if model != "ar_w32":
                for suffix in SUFFIXES:
                    add("shot_128_minus_256", "frozen_map", (model, epoch, "readout.final_128_shots." + suffix),
                        (model, epoch, "readout.final." + suffix))
                for baseline in ("pca", "direct", "random_encoder"):
                    for suffix in SUFFIXES[:3] if baseline == "direct" else SUFFIXES:
                        metric = "readout.final." + suffix
                        add("model_minus_baseline", "final_256_shots", (model, epoch, metric), (baseline, None, metric))
            for metric in ("delta_nll", "absolute_probability_change"):
                add("within_point_minus_pooled", "final_latent_sensitivity",
                    (model, epoch, "latent_dependence.within_point." + metric),
                    (model, epoch, "latent_dependence.pooled." + metric))
    for model in ("pca", "direct", "random_encoder"):
        for suffix in SUFFIXES[:3] if model == "direct" else SUFFIXES:
            add("shot_128_minus_256", "direct_statistic" if model == "direct" else "frozen_map",
                (model, None, "readout.final_128_shots." + suffix), (model, None, "readout.final." + suffix))
    return expected


def check_summary(summary, groups, seeds, audit, directory):
    require(summary["independent_training_seeds"] == seeds
            and summary["checkpoint_roles"] == {"200": "primary", "400": "budget_sensitivity"}
            and summary["registered_run_count"] == summary["completed_run_count"] == 30
            and summary["registered_checkpoint_count"] == summary["completed_checkpoint_count"] == 60
            and summary["failures"] == [], "summary seeds, checkpoint roles or completion inventory differ")
    aggregate_keys = {k for k in groups if k[0] not in ("pca", "direct")}
    found = set()
    for row in summary["aggregates"]:
        key = tuple(row[k] for k in ("entity", "epoch", "metric"))
        require(key in aggregate_keys and key not in found, "unexpected/duplicate aggregate")
        found.add(key)
        require(row.get("direction") == expected_metric_direction(row["metric"]),
                "aggregate metric direction differs")
        verify_statistics(row, groups[key], seeds, audit)
    require(found == aggregate_keys, "summary omitted aggregate groups")
    expected, seen, contrast_csv = expected_contrasts(groups), set(), {}
    identity_seen, contrast_metadata = set(), {}
    for row in summary["contrasts"]:
        left, right = (tuple(row[side][key] for key in ("entity", "epoch", "metric")) for side in ("lhs", "rhs"))
        key = row["family"], row["panel"], left, right
        identity = f"{key[0]}:{key[1]}:" + ":".join(str(v) for side in (left, right) for v in side)
        require(key in expected and key not in seen and row["contrast_id"] == identity
                and identity not in identity_seen, "unexpected/duplicate contrast or identity")
        seen.add(key); identity_seen.add(identity)
        require(row.get("direction") == expected_metric_direction(left[2]),
                "contrast metric direction differs")
        a, b = groups[left], groups[right]
        both_shared, shared_ref = set(a) == {None}, set(b) == {None}
        ss = [None] if both_shared else seeds
        values = {s: a[s] - b[None if shared_ref else s] for s in ss}
        pairing = "single_shared_reference" if both_shared else "model_seed_minus_shared_reference" if shared_ref else "same_training_seed"
        require(row["shared_baseline"] is both_shared and row["rhs_shared_reference"] is shared_ref
                and row["pairing"] == pairing, "contrast shared/paired baseline interpretation differs")
        if both_shared:
            require(row["n_valid"] == row["n_expected"] == 1 and row["missing_seeds"] == []
                    and row["status"] == "complete" and row["mean"] is None
                    and row["sample_sd_ddof1"] is None
                    and row["seed_values"] == [{"seed": None, "value": values[None]}], "shared baseline falsely replicated")
            audit.close(row["shared_value"], values[None], "shared_contrast")
        else:
            verify_statistics(row, values, seeds, audit)
        signs = {"negative": sum(v < 0 for v in values.values()), "zero": sum(v == 0 for v in values.values()),
                 "positive": sum(v > 0 for v in values.values()), "unavailable": 0}
        require(row["sign_counts"] == signs, "contrast signs differ")
        contrast_csv.update({(identity, s): v for s, v in values.items()})
        contrast_metadata[identity] = {"family": key[0], "panel": key[1], "pairing": pairing,
                                       **{f"{side}_{name}": str(value) if value is not None else ""
                                          for side, triple in (("lhs", left), ("rhs", right))
                                          for name, value in zip(("entity", "epoch", "metric"), triple)}}
    require(seen == expected, "summary omitted a registered contrast")
    require(summary["contrast_counts_by_family"] == dict(Counter(k[0] for k in expected)), "contrast family counts differ")
    shared_expected = {(e, ep, m, None): values[None] for (e, ep, m), values in groups.items() if e in ("pca", "direct")}
    shared_seen = set()
    for row in summary["shared_baselines"]:
        key = tuple(row[k] for k in ("entity", "epoch", "metric", "seed"))
        require(key in shared_expected and key not in shared_seen, "shared baseline duplicated/substituted")
        shared_seen.add(key)
        require(row.get("kind") == "shared_baseline" and row.get("status") == "valid",
                "shared baseline kind/status differs")
        audit.close(row["value"], shared_expected[key], "shared_baseline")
    require(shared_seen == set(shared_expected), "shared baseline missing")
    expected_orders, found_orders = set(), set()
    panels = {"same_width": ("factorized_w32", "short_w32", "full_w32"),
              "matched_effective": ("factorized_w60", "short_w43", "full_w32")}
    for panel in panels:
        for entity, epoch, metric in groups:
            if entity == "full_w32":
                expected_orders.update((panel, epoch, metric, s) for s in seeds)
    for row in summary["context_order_diagnostics"]:
        key = tuple(row[k] for k in ("panel", "epoch", "metric", "seed"))
        require(key in expected_orders and key not in found_orders, "context order duplicated/substituted")
        found_orders.add(key)
        require(row.get("direction") == expected_metric_direction(row["metric"]),
                "context-order metric direction differs")
        order = panels[row["panel"]]
        require(row["model_order"] == list(order) and isinstance(row["values"], list)
                and len(row["values"]) == 3, "context order needs all three models/values")
        values = [groups[m, row["epoch"], row["metric"]][row["seed"]] for m in order]
        audit.close(row["values"], values, "context_values")
        trend = "flat" if values[0] == values[1] == values[2] else "nondecreasing" if values[0] <= values[1] <= values[2] else "nonincreasing" if values[0] >= values[1] >= values[2] else "non_monotonic"
        require(row["trend"] == trend, "context trend differs")
    require(found_orders == expected_orders, "context diagnostics missing")
    metrics_csv = {(e, ep, m, s): v for (e, ep, m), values in groups.items() for s, v in values.items()}
    verify_csv(directory / "metrics.csv", metrics_csv, ("entity", "epoch", "metric", "seed"), "value", audit)
    verify_csv(directory / "contrasts.csv", contrast_csv, ("contrast_id", "seed"), "difference_left_minus_right", audit)
    with (directory / "metrics.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            kind = "shared_baseline" if row["entity"] in ("pca", "direct") else "random_baseline" if row["entity"] == "random_encoder" else "trained_model"
            require(row["kind"] == kind and row["status"] == "valid", "CSV metric kind/status differs")
    with (directory / "contrasts.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            require(row["status"] == "valid" and all(row[k] == v for k, v in contrast_metadata[row["contrast_id"]].items()),
                    "CSV contrast scientific identity/status differs")
    audit.counts.update(aggregate_groups=len(aggregate_keys), contrast_groups=len(expected), context_orders=len(expected_orders))


def verify(input_dir, summary_dir, *, revision=None):
    from tools.run_stage7 import source_hashes, verify_seal
    input_dir, summary_dir = Path(input_dir).resolve(), Path(summary_dir).resolve()
    revision_sha256 = None if revision is None else digest(revision)
    report, summary = read_json(input_dir / "results.json"), read_json(summary_dir / "summary.json")
    seal_path = Path(report["paths"]["seal"])
    seal, protocol, core = verify_seal(seal_path, verification_revision=revision)
    arrays, manifest = load_final_bank(protocol, report["paths"]["data"], digest(seal_path))
    development, _ = load_development(protocol, seal["paths"]["development"])
    runs, seeds = seal["planned_runs"], protocol["training"]["training_seed_ids"]
    require(report["purpose"] == "stage7_final_evaluation" and report["final_test_used"] is True
            and report["status"] == "complete" and not report["failures"], "full audit requires completed final evaluation")
    require(report["training_started"] is False and report["maps_refitted"] is False
            and report["source_and_inputs_unchanged"] is True, "final execution boundary flags differ")
    require(report["final_data"]["registered_points"] == manifest["registered_points"]
            and report["final_data"]["accepted_points"] == manifest["accepted_points"]
            and report["final_data"]["rejected_count"] == manifest["rejected_count"]
            and report["final_data"]["accepted_point_ids"] == manifest["accepted_point_ids"], "final-data receipt differs")
    check_final_artifacts(report["final_data"], report["paths"]["data"])
    require(report["planned_runs"] == runs and set(report["runs"]) == {r["run_id"] for r in runs}, "final inventory differs")
    compact = {k: v for k, v in report.items() if k not in ("runs", "baselines", "planned_runs")}
    compact["results_sha256"] = digest(input_dir / "results.json")
    compact["runs"] = {k: {name: v for name, v in row.items() if name != "evaluations"} for k, row in report["runs"].items()}
    require(read_json(input_dir / "completion.json") == compact, "completion receipt differs")
    pins = {"seal_sha256": digest(seal_path), "source_sha256": seal["source_sha256"],
            "core_results_sha256": digest(Path(report["paths"]["core"]) / "results.json"),
            "final_data_manifest_sha256": digest(Path(report["paths"]["data"]) / "manifest.json")}
    require(all(report["provenance"].get(k) == v for k, v in pins.items()), "final result provenance differs")
    require(pins["core_results_sha256"] == seal["core_files_sha256"]["results.json"],
            "reported core result is not the sealed core result")
    require(summary["provenance"] == {**report["provenance"], "results_sha256": digest(input_dir / "results.json"),
            "completion_sha256": digest(input_dir / "completion.json"), "summary_script_sha256": digest(ROOT / "tools/summarize_stage7.py"),
            "metric_helper_sha256": digest(ROOT / "tools/summarize_stage5.py")}, "summary provenance differs")
    require(summary["purpose"] == "stage7_final_summary" and summary["status"] == "complete"
            and summary["final_test_used"] is True and summary["warmup_included"] is False
            and summary["physical_point_count"] == manifest["accepted_points"]
            and summary["completed_run_count"] == 30 and summary["completed_checkpoint_count"] == 60
            and summary["distribution_scope"] == SCOPE, "summary scope differs")
    audit, groups = Audit(), defaultdict(dict)
    core_path = Path(report["paths"]["core"])
    train_probabilities = development["probabilities"][development["train_indices"]]
    require(train_probabilities.shape == (35, 256), "distribution target must remain 35-point training mixture")
    checkpoints, diagnostics = {}, {}
    for run in runs:
        identity, model_id, seed = run["run_id"], run["model_id"], run["seeds"]["initialization"]
        record = report["runs"][identity]
        require(record["status"] == "complete" and record["model_id"] == model_id
                and record["seed"] == seed and record["variant"] == "core"
                and set(record["evaluations"]) == {"200", "400"}, "run identity or fixed epochs differ")
        for epoch in (200, 400):
            evaluation = record["evaluations"][str(epoch)]
            require(evaluation["status"] == "complete" and evaluation["epoch"] == epoch, "evaluation status/epoch differs")
            saved = core["runs"][identity]["evaluations"][str(epoch)]
            path = core_path / "runs" / identity / f"epoch-{epoch:06d}.pt"
            require(digest(path) == evaluation["checkpoint_sha256"] == saved["checkpoint_sha256"], "checkpoint changed")
            state = torch.load(path, map_location="cpu", weights_only=True)
            require(state["epoch"] == epoch and state["contract"]["model_config"] == run["model_config"], "checkpoint model/epoch differs")
            model = initialize_model(run["model_config"], seed)
            model.load_state_dict(state["model_state"], strict=True)
            latent = model_id != "ar_w32"
            values = {}
            if latent:
                probe = saved["readout"]["frozen_probe"]
                values.update(check_readout(evaluation["readout"], arrays, audit, probe=probe,
                                           coordinates=encoder_coordinates(model, arrays["samples"])))
            else:
                require(evaluation["readout"] == {"status": "not_applicable_no_latent"}
                        and evaluation["no_latent_control"] is True, "AR probe/control boundary differs")
            require(evaluation["distribution_scope"] == SCOPE and evaluation["distribution"] == saved["distribution"],
                    "distribution target/evidence was changed on final data")
            check_distribution_provenance(evaluation, saved["distribution"], identity, epoch,
                                          seal["core_files_sha256"]["results.json"])
            dist_values = verify_distribution(evaluation["distribution"], train_probabilities, protocol, latent, audit)
            values.update({k.replace("distribution.", "distribution.train_mixture.", 1): v for k, v in dist_values.items()})
            dep = evaluation["latent_dependence"]
            require(dep["disable_latent"] is False, "latent dependence disabled latent input")
            check_latent_invariants(dep, len(arrays["point_ids"]))
            # The legacy scalar oracle accepts this explicit final-point index adapter.
            values.update(verify_dependence(dep, latent, {"development_holdout_indices": np.arange(len(arrays["point_ids"]))},
                                            run["seeds"]["evaluation"], audit))
            if seed == seeds[0] and model_id in ("factorized_w32", "full_w32", "ar_w32"):
                repeated = latent_dependence(model, arrays["samples"], seed=run["seeds"]["evaluation"], mc_repeats=20)
                require(repeated == dep, "repeated MC forward differs from saved evaluation")
                audit.counts["full_mc_forward_repeats"] += 1
            for key, value in values.items(): groups[model_id, epoch, key][seed] = value
            checkpoints[identity, epoch] = {"run_id": identity, "model_id": model_id, "seed": seed, "epoch": epoch,
                                           "sha256": evaluation["checkpoint_sha256"],
                                           "probe_sha256": evaluation["readout"].get("probe_sha256")}
            diagnostics[identity, epoch] = evaluation["distribution"]
            audit.counts["checkpoints"] += 1
    baselines = report["baselines"]
    require(set(baselines) == {"shared", "random_encoder"} and set(baselines["shared"]) == {"pca", "direct"}
            and set(baselines["random_encoder"]) == set(map(str, seeds)), "baseline inventory differs")
    for name in ("pca", "direct"):
        readout = baselines["shared"][name]
        if name == "pca":
            frozen = core["baselines"]["shared"]["pca"]
            pca = frozen["fitted_pca"]
            require(readout["pca_sha256"] == sha256_bytes(json_bytes(pca)), "PCA transform changed after freezing")
            coordinates = (2. * arrays["samples"].astype(float) - 1. - np.asarray(pca["mean"])) @ np.asarray(pca["components"]).T
            values = check_readout(readout, arrays, audit, probe=frozen["frozen_probe"], coordinates=coordinates)
        else:
            values = check_readout(readout, arrays, audit, direct=True)
        for key, value in values.items(): groups[name, None, key][None] = value
    reference = next(r for r in runs if r["model_id"] == "factorized_w32")
    for seed in seeds:
        model = initialize_model(reference["model_config"], seed)
        values = check_readout(baselines["random_encoder"][str(seed)], arrays, audit,
                               probe=core["baselines"]["random_encoder"][str(seed)]["frozen_probe"],
                               coordinates=encoder_coordinates(model, arrays["samples"]))
        for key, value in values.items(): groups["random_encoder", None, key][seed] = value
    require(len(summary["checkpoints"]) == len(checkpoints)
            and {(r["run_id"], r["epoch"]): r for r in summary["checkpoints"]} == checkpoints, "checkpoint summary differs")
    # Reuse the independently tested compact-history validator with an explicit scope adapter.
    from tools.verify_stage6 import verify_distribution_diagnostics
    mapped = [{**r, "schedule": "core"} for r in summary["distribution_diagnostics"]]
    require(all(r["scope"] == SCOPE for r in mapped), "diagnostic distribution scope differs")
    verify_distribution_diagnostics({"distribution_diagnostics": mapped,
                                     "unresolved_distribution_count": summary["unresolved_distribution_count"]},
                                    {("core", r, e): d for (r, e), d in diagnostics.items()})
    check_summary(summary, groups, seeds, audit, summary_dir)
    verify_seal(seal_path, verification_revision=revision)
    load_final_bank(protocol, report["paths"]["data"], digest(seal_path))
    check_final_artifacts(report["final_data"], report["paths"]["data"])
    require(revision is None or digest(revision) == revision_sha256,
            "verification revision changed during artifact audit")
    return {"schema_version": 1, "purpose": "stage7_independent_artifact_verification", "status": "verified",
            "created_at_utc": datetime.now(timezone.utc).isoformat(), "final_test_used": True,
            "counts": dict(audit.counts), "max_absolute_differences": dict(audit.max_absolute_difference),
            "accepted_final_points": len(arrays["point_ids"]), "rejected_final_points": manifest["rejected_count"],
            "results_sha256": digest(input_dir / "results.json"), "summary_sha256": digest(summary_dir / "summary.json"),
            "seal_sha256": digest(seal_path), "verification_script_sha256": digest(__file__),
            "verification_revision": (None if revision is None else {
                "path": str(Path(revision).resolve()), "sha256": revision_sha256,
                "sealed_source_sha256": seal["source_sha256"], "current_source_sha256": source_hashes()}),
            "limits": ["No retraining, refitting or high-order quadrature repeated.",
                       "All encoder/PCA/direct forward features and scores checked; six full MC forwards repeated.",
                       "Ground-state solver numerical checks and probability observables checked; no independent second eigensolver."]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", type=Path,
                        help="Explicit verification-only revision manifest for sealed historical artifacts")
    args = parser.parse_args(argv)
    if args.output.exists(): raise FileExistsError(args.output)
    torch.set_num_threads(1)
    result = verify(args.input, args.summary, revision=args.revision)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    print(json.dumps({"status": result["status"], "counts": result["counts"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
