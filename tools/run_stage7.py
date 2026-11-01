"""Seal all selected artifacts before generating final points; evaluate without fitting.

The final bank is created only by ``evaluate`` after the complete seal is checked.
Both registered checkpoints are retained for every core run. Warmup controls never
enter this stage, and the distribution axis remains the saved training mixture.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import scipy
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quantum_latent.evaluation import latent_dependence
from quantum_latent.experiment import initialize_model
from quantum_latent.freeze import SOURCE_FILES as ORIGINAL_SOURCE_FILES
from quantum_latent.probes import (direct_observables, pca_moment_features,
    posterior_moment_features, predict_probe, probe_metrics)
from quantum_latent.protocol import json_bytes, sha256_bytes, write_json
from tools.check_stage4d import digest, no_latent_control_valid, read_json
from tools import run_stage5, run_stage6

PURPOSE = "stage7_final_evaluation"
SEAL_SCHEMA = "stage7_pretest_seal_v1"
EPOCHS = (200, 400)
DISTRIBUTION_SCOPE = "training_parameter_mixture_reused_from_stage5"
SOURCE_FILES = (*ORIGINAL_SOURCE_FILES,
    "tools/run_stage5.py", "tools/run_stage6.py",
    "tools/summarize_stage5.py", "tools/summarize_stage6.py",
    "tools/verify_stage5.py", "tools/verify_stage6.py",
    "quantum_latent/final_data.py", "tools/run_stage7.py",
    "tools/summarize_stage7.py", "tools/verify_stage7.py",
    "tests/test_stage7_runner.py", "tests/test_stage7_data.py",
    "tests/test_stage7_summary.py", "tests/test_stage7_boundaries.py",
    "tests/test_stage7_verify.py", "tests/test_stage5_summary.py",
    "work/stage7-validation-20261101/check-development.py")

# This exception documents the four audited repairs, not a new evaluation seal.
# Training, evaluation and summary entrypoints never accept a revision argument.
VERIFICATION_REPAIR_FILES = frozenset({
    "quantum_latent/final_data.py", "tools/run_stage7.py", "tools/verify_stage7.py",
    "tests/test_stage7_data.py", "tests/test_stage7_runner.py", "tests/test_stage7_verify.py"})


def verify_source_revision(seal_path, seal, revision_path):
    """Match exact old/new hashes for read-only auditing after the recorded fixes.

    The repository's explicit revision record is an integrity record, not an
    independent signature. The original seal and pretest remain historical.
    """
    revision = read_json(revision_path)
    before, after = seal["source_sha256"], source_hashes()
    require(revision.get("schema") == "stage7_post_final_verification_revision_v1"
            and revision.get("purpose") == "artifact_verification_only"
            and revision.get("repair_id") == "stage7-audit-fix-20261101"
            and revision.get("finding_ids") == ["S7-A01", "S7-A02", "S7-A03", "S7-A04"],
            "invalid post-final verification revision scope")
    require(revision.get("original_seal_sha256") == digest(seal_path)
            and revision.get("original_source_sha256") == before,
            "revision refers to a different original seal/source")
    require(revision.get("verification_source_sha256") == after,
            "post-final verification source changed or inventory incomplete")
    changed = sorted(name for name in before if before[name] != after[name])
    require(bool(changed) and set(changed) <= VERIFICATION_REPAIR_FILES
            and revision.get("changed_source_files") == changed,
            "revision changes files outside the audited repair scope")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def object_sha256(value):
    return sha256_bytes(json_bytes(value))


def source_hashes():
    return {name: digest(ROOT / name) for name in SOURCE_FILES}


def environment():
    require(torch.get_default_dtype() == torch.float32, "stage 7 requires default float32")
    return {"python": platform.python_version(), "numpy": np.__version__,
            "scipy": scipy.__version__, "torch": str(torch.__version__),
            "platform": platform.platform(), "device": "cpu", "threads": 1,
            "dtype": "torch.float32"}


def _pretest(path, sources):
    receipt = read_json(path)
    require(receipt.get("status") == "passed" and receipt.get("final_test_used") is False,
            "seal requires passed tests before final data use")
    require(receipt.get("source_hashes") == sources, "pretest source hashes are stale or incomplete")
    for name in ("current_suite", "pilot_regression"):
        check = receipt.get(name, {})
        require(check.get("exit_code") == 0 and not isinstance(check.get("exit_code"), bool)
                and isinstance(check.get("command"), str) and bool(check["command"].strip()),
                f"pretest lacks successful {name} command")
    return receipt


def _core_inputs(freeze, erratum, development, core):
    protocol, runs, _, checked, _ = run_stage5.verify_inputs(freeze, erratum, development)
    report = run_stage6.verify_core(core, protocol,
                                   run_stage5.provenance(freeze, erratum, development))
    require(len(runs) == 30 and all(r["variant"] == "core" and r["final_test_eligible"] is True
                                  for r in runs), "final stage requires all 30 core runs")
    return protocol, runs, report, checked


def _artifact_inventory(paths, runs, core_report):
    """Hash exact inputs and map objects without copying weights or fitted maps."""
    freeze, development, core = (Path(paths[k]) for k in ("freeze", "development", "core"))
    frozen_names = ("protocol-v1.0.json", "manifest.json", "draft.json", "acceptance.json",
                    "development-data-manifest.json", "planned-runs.json")
    frozen = {name: digest(freeze / name) for name in frozen_names}
    frozen.update({"source/" + name: digest(freeze / "source" / name) for name in ORIGINAL_SOURCE_FILES})
    development_files = {name: digest(development / name)
                         for name in ("arrays.npz", "manifest.json", "protocol.json")}
    core_files = {name: digest(core / name)
                  for name in ("results.json", "completion.json", "run_stage5.source.py")}
    maps, checkpoints = {}, {}
    for run in runs:
        identity = run["run_id"]
        checkpoints[identity] = {}
        for epoch in EPOCHS:
            name = f"runs/{identity}/epoch-{epoch:06d}.pt"
            checksum = digest(core / name)
            item = core_report["runs"][identity]["evaluations"][str(epoch)]
            require(item["checkpoint_sha256"] == checksum,
                    "selected checkpoint differs from the audited core result")
            core_files[name] = checksum
            checkpoints[identity][str(epoch)] = checksum
            if run["model_config"]["latent_dim"]:
                maps[f"{identity}/{epoch}"] = object_sha256(item["readout"]["frozen_probe"])
    baseline = core_report["baselines"]
    maps["pca/transform"] = object_sha256(baseline["shared"]["pca"]["fitted_pca"])
    maps["pca/probe"] = object_sha256(baseline["shared"]["pca"]["frozen_probe"])
    for seed, record in baseline["random_encoder"].items():
        maps[f"random_encoder/{seed}"] = object_sha256(record["frozen_probe"])
    require(len(checkpoints) == 30 and sum(map(len, checkpoints.values())) == 60 and len(maps) == 57,
            "seal inventory must contain 60 checkpoints and 57 fitted map objects")
    return {"frozen_files_sha256": frozen, "development_files_sha256": development_files,
            "core_files_sha256": core_files, "checkpoint_sha256": checkpoints,
            "map_sha256": maps, "erratum_sha256": digest(paths["erratum"]),
            "pretest_sha256": digest(paths["pretest"])}


def freeze_final(freeze, erratum, development, core, pretest, output):
    """Create a new pretest seal. This function never imports the final-data loader."""
    output = Path(output).resolve()
    require(not output.exists(), "seal output already exists")
    paths = {key: str(Path(value).resolve()) for key, value in
             (("freeze", freeze), ("erratum", erratum), ("development", development),
              ("core", core), ("pretest", pretest))}
    sources = source_hashes()
    _pretest(paths["pretest"], sources)
    protocol, runs, core_report, checked = _core_inputs(**paths_without_pretest(paths))
    inventory = _artifact_inventory(paths, runs, core_report)
    seal = {"schema": SEAL_SCHEMA, "status": "sealed_before_final_evaluation",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "final_test_used": False, "final_data_generated_by_seal": False,
            "paths": paths, "source_sha256": sources, "environment": environment(),
            "protocol_sha256": digest(Path(paths["freeze"]) / "protocol-v1.0.json"),
            "development_dataset_id": checked["dataset_id"], "planned_runs": runs,
            "evaluation_epochs": list(EPOCHS), "distribution_scope": DISTRIBUTION_SCOPE,
            "no_training_or_refitting": True, "warmup_final_test_eligible": False, **inventory}
    # Check again before persisting the seal, then verify its saved source copies.
    require(source_hashes() == sources and _artifact_inventory(paths, runs, core_report) == inventory,
            "inputs changed while creating seal")
    output.mkdir(parents=True, exist_ok=False)
    for name in sources:
        target = output / "source" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / name).read_bytes())
    write_json(output / "seal.json", seal)
    verify_seal(output / "seal.json")
    return seal


def paths_without_pretest(paths):
    return {key: Path(paths[key]) for key in ("freeze", "erratum", "development", "core")}


def verify_seal(seal_path, *, verification_revision=None):
    """Check sealed inputs; only a read-only artifact audit may use a revision.

    With no revision the current source must match the original seal exactly.
    A revision pins the repaired verifier separately and retains all snapshot,
    pretest, environment, model, map and development-data checks below.
    """
    seal_path = Path(seal_path).resolve()
    seal = read_json(seal_path)
    require(seal.get("schema") == SEAL_SCHEMA and seal.get("status") == "sealed_before_final_evaluation"
            and seal.get("final_test_used") is False and seal.get("final_data_generated_by_seal") is False
            and seal.get("no_training_or_refitting") is True
            and seal.get("warmup_final_test_eligible") is False,
            "invalid final seal state")
    require(isinstance(seal.get("source_sha256"), dict)
            and set(seal["source_sha256"]) == set(SOURCE_FILES), "sealed source changed or inventory incomplete")
    if verification_revision is None:
        require(seal["source_sha256"] == source_hashes(), "sealed source changed or inventory incomplete")
    else:
        verify_source_revision(seal_path, seal, verification_revision)
    for name, checksum in seal["source_sha256"].items():
        require(digest(seal_path.parent / "source" / name) == checksum, "sealed source snapshot changed")
    require(seal.get("environment") == environment(), "sealed environment changed")
    paths = seal["paths"]
    require(set(paths) == {"freeze", "erratum", "development", "core", "pretest"}, "seal paths differ")
    _pretest(paths["pretest"], seal["source_sha256"])
    protocol, runs, core_report, checked = _core_inputs(**paths_without_pretest(paths))
    require(seal.get("planned_runs") == runs and seal.get("evaluation_epochs") == list(EPOCHS)
            and seal.get("distribution_scope") == DISTRIBUTION_SCOPE,
            "sealed model/checkpoint inventory differs")
    require(seal.get("development_dataset_id") == checked["dataset_id"]
            and seal.get("protocol_sha256") == digest(Path(paths["freeze"]) / "protocol-v1.0.json"),
            "sealed development identity or protocol changed")
    inventory = _artifact_inventory(paths, runs, core_report)
    require(all(seal.get(key) == value for key, value in inventory.items()), "sealed inputs changed")
    return seal, protocol, core_report


def frozen_readout(probe, features, low_features, arrays):
    """Only apply the already selected development map; targets score predictions."""
    prediction = predict_probe(probe, features)
    low_prediction = predict_probe(probe, low_features)
    scale = probe["target_scale"]
    return {"status": "complete", "probe_sha256": object_sha256(probe),
            "point_ids": arrays["point_ids"].tolist(), "features_by_point": features.tolist(),
            "predictions_by_point": prediction.tolist(),
            "scores": {"final": probe_metrics(prediction, arrays["targets"], target_scale=scale)},
            "128_shot_final_frozen_map": {
                "features_by_point": low_features.tolist(), "predictions_by_point": low_prediction.tolist(),
                **probe_metrics(low_prediction, arrays["targets"], target_scale=scale)}}


def evaluate_checkpoint(run, epoch, checkpoint, old, arrays, protocol, core_results_sha256):
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    require(state["epoch"] == epoch, "selected checkpoint has the wrong epoch")
    model = initialize_model(run["model_config"], run["seeds"]["initialization"])
    model.load_state_dict(state["model_state"], strict=True)
    model.eval()
    samples = arrays["samples"]
    item = {"status": "complete", "epoch": epoch, "checkpoint_sha256": digest(checkpoint)}
    item["readout"] = (frozen_readout(old["readout"]["frozen_probe"],
        posterior_moment_features(model, samples), posterior_moment_features(model, samples[:, :128]), arrays)
        if model.latent_dim else {"status": "not_applicable_no_latent"})
    item["distribution"] = copy.deepcopy(old["distribution"])
    item["distribution_scope"] = DISTRIBUTION_SCOPE
    item["distribution_provenance"] = {"core_results_sha256": core_results_sha256,
        "run_id": run["run_id"], "epoch": epoch, "distribution_sha256": object_sha256(old["distribution"])}
    item["latent_dependence"] = latent_dependence(model, samples, seed=run["seeds"]["evaluation"],
                                                 mc_repeats=protocol["latent_dependence"]["mc_repeats"])
    if not model.latent_dim:
        item["no_latent_control"] = no_latent_control_valid(item["latent_dependence"])
        require(item["no_latent_control"], "no-latent intervention control is nonzero")
    json.dumps(item, allow_nan=False)
    return item


def evaluate_baseline(name, seed, core_report, runs, arrays):
    samples, low = arrays["samples"], arrays["samples"][:, :128]
    if name == "direct":
        prediction, low_prediction = direct_observables(samples), direct_observables(low)
        return {"status": "complete", "point_ids": arrays["point_ids"].tolist(),
                "predictions_by_point": prediction.tolist(),
                "scores": {"final": probe_metrics(prediction, arrays["targets"])},
                "128_shot_final": {"predictions_by_point": low_prediction.tolist(),
                                    **probe_metrics(low_prediction, arrays["targets"])}}
    if name == "pca":
        saved = core_report["baselines"]["shared"]["pca"]
        pca = saved["fitted_pca"]
        return {"pca_sha256": object_sha256(pca), **frozen_readout(saved["frozen_probe"],
            pca_moment_features(pca, samples), pca_moment_features(pca, low), arrays)}
    require(name == "random_encoder", "unknown baseline")
    spec = next(r for r in runs if r["model_id"] == "factorized_w32" and r["seeds"]["initialization"] == seed)
    encoder = initialize_model(spec["model_config"], seed)
    probe = core_report["baselines"]["random_encoder"][str(seed)]["frozen_probe"]
    return frozen_readout(probe, posterior_moment_features(encoder, samples),
                          posterior_moment_features(encoder, low), arrays)


def _failure(error):
    return {"error_type": type(error).__name__, "error": str(error)}


def evaluate_final(seal_path, data_path, output):
    """Generate/load one sealed final bank and evaluate every registered artifact."""
    seal_path, data_path, output = (Path(p).resolve() for p in (seal_path, data_path, output))
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    report = {"schema_version": 1, "purpose": PURPOSE, "status": "preflight",
              "created_at_utc": datetime.now(timezone.utc).isoformat(), "final_test_used": False,
              "training_started": False, "maps_refitted": False, "runs": {}, "baselines": {}}
    save = lambda: write_json(output / "results.json", report)
    save()
    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        seal, protocol, core_report = verify_seal(seal_path)
        seal_sha = digest(seal_path)
        runs = seal["planned_runs"]
        core = Path(seal["paths"]["core"])
        report.update(paths={"seal": str(seal_path), "data": str(data_path), "core": str(core)},
            planned_runs=runs, environment=environment(), distribution_scope=DISTRIBUTION_SCOPE,
            provenance={"seal_sha256": seal_sha, "core_results_sha256": seal["core_files_sha256"]["results.json"],
                        "source_sha256": seal["source_sha256"]})
        report["runs"] = {r["run_id"]: {"model_id": r["model_id"], "variant": "core",
            "seed": r["seeds"]["initialization"], "status": "pending",
            "evaluations": {str(e): {"epoch": e, "status": "pending"} for e in EPOCHS}} for r in runs}
        seeds = protocol["training"]["training_seed_ids"]
        report["baselines"] = {"shared": {n: {"status": "pending"} for n in ("pca", "direct")},
                               "random_encoder": {str(s): {"status": "pending"} for s in seeds}}
        report.update(status="creating_or_loading_final_data", final_test_used=True)
        save()
        # Import only after seal verification; freeze never solves final points.
        from quantum_latent.final_data import save_final_bank, load_final_bank
        arrays, manifest = (load_final_bank(protocol, data_path, seal_sha) if data_path.exists()
                            else save_final_bank(protocol, data_path, seal_sha))
        require(len(arrays["point_ids"]) > 0, "no accepted final points")
        require(manifest["seal_sha256"] == seal_sha, "final bank was created for another seal")
        final_files = {p.name: digest(p) for p in data_path.iterdir() if p.is_file()}
        report["provenance"]["final_data_manifest_sha256"] = digest(data_path / "manifest.json")
        report["final_data"] = {"registered_points": manifest["registered_points"],
            "accepted_points": manifest["accepted_points"], "rejected_count": manifest["rejected_count"],
            "accepted_point_ids": arrays["point_ids"].tolist(), "artifacts_sha256": final_files}
        report.update(status="evaluating")
        save()

        def unchanged():
            require(digest(seal_path) == seal_sha, "seal changed during final evaluation")
            verify_seal(seal_path)
            require({p.name: digest(p) for p in data_path.iterdir() if p.is_file()} == final_files,
                    "final bank changed during evaluation")

        failures = []
        for name, seed in [("pca", None), ("direct", None), *(("random_encoder", s) for s in seeds)]:
            unchanged()
            group, key = ("random_encoder", str(seed)) if seed is not None else ("shared", name)
            try:
                report["baselines"][group][key] = evaluate_baseline(name, seed, core_report, runs, arrays)
            except Exception as exc:
                report["baselines"][group][key] = {"status": "failed", "failure": _failure(exc)}
                failures.append({"baseline": name, "seed": seed})
            save()
        for index, run in enumerate(runs, 1):
            identity = run["run_id"]
            record = report["runs"][identity]
            for epoch in EPOCHS:
                unchanged()
                print(f"EVALUATE {index}/{len(runs)} {identity} epoch={epoch}", flush=True)
                try:
                    old = core_report["runs"][identity]["evaluations"][str(epoch)]
                    record["evaluations"][str(epoch)] = evaluate_checkpoint(run, epoch,
                        core / "runs" / identity / f"epoch-{epoch:06d}.pt", old, arrays, protocol,
                        seal["core_files_sha256"]["results.json"])
                except Exception as exc:
                    record["evaluations"][str(epoch)] = {"epoch": epoch, "status": "failed",
                                                         "failure": _failure(exc)}
                    failures.append({"run_id": identity, "epoch": epoch})
                save()
            record["status"] = ("complete" if all(e["status"] == "complete" for e in record["evaluations"].values())
                                else "failed")
            save()
        unchanged()
        report.update(status="complete_with_failures" if failures else "complete", failures=failures,
                      source_and_inputs_unchanged=True, wall_seconds=time.perf_counter() - started)
        save()
        receipt = {k: v for k, v in report.items() if k not in ("runs", "baselines", "planned_runs")}
        receipt["results_sha256"] = digest(output / "results.json")
        receipt["runs"] = {k: {f: v for f, v in r.items() if f != "evaluations"} for k, r in report["runs"].items()}
        write_json(output / "completion.json", receipt)
        return report
    except BaseException as exc:
        report.update(status="failed", failure=_failure(exc), wall_seconds=time.perf_counter() - started)
        write_json(output / "failure.json", report["failure"])
        save()
        raise
    finally:
        torch.set_num_threads(old_threads)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze")
    for name in ("freeze", "erratum", "development", "core", "pretest", "output"):
        freeze.add_argument("--" + name, type=Path, required=True)
    evaluate = commands.add_parser("evaluate")
    for name in ("seal", "data", "output"):
        evaluate.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "freeze":
        result = freeze_final(args.freeze, args.erratum, args.development, args.core, args.pretest, args.output)
        print(json.dumps({"status": result["status"], "runs": len(result["planned_runs"])}))
    else:
        result = evaluate_final(args.seal, args.data, args.output)
        print(json.dumps({"status": result["status"], "failures": result["failures"]}))
        if result["failures"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
