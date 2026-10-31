"""Full-budget development acceptance; never execute the formal seed inventory.

Six core configurations plus one predeclared full-prefix warmup control use a
separate development seed. Each run exits its worker at epoch 200 and resumes
in a fresh process to epoch 400. Final-point data have no loader here.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

import numpy as np
import scipy
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quantum_latent.evaluation import converged_marginal, latent_dependence
from quantum_latent.experiment import initialize_model, train_epochs, training_seeds
from quantum_latent.freeze import source_hashes
from quantum_latent.probes import (direct_observables, fit_pca, pca_moment_features,
                                  posterior_moment_features, probe_metrics)
from quantum_latent.protocol import (development_spec, planned_runs,
                                     verify_development_banks, write_json)
from quantum_latent.training import training_snapshots
from tools.check_stage4c import _restored_model, readout_check

DEVELOPMENT_SEED = 2026103101
CORE_MODELS = ("factorized_w32", "short_w32", "full_w32", "ar_w32",
               "factorized_w60", "short_w43")
CHECKPOINTS = (50, 100, 200, 400)
EVALUATION_EPOCHS = (200, 400)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def acceptance_runs(protocol, seed=DEVELOPMENT_SEED):
    """Select by registered identity only, before any development score is seen."""
    gates = protocol.get("approval_and_gates", {})
    if (gates.get("design_approved") is not True
            or gates.get("protocol_frozen") is not False
            or gates.get("main_experiments_started") is not False):
        raise ValueError("acceptance requires an approved, unfrozen, pre-experiment draft")
    formal = planned_runs(protocol)
    streams = training_seeds(seed)
    formal_streams = {value for run in formal for value in run["seeds"].values()}
    spec = development_spec(protocol)
    data_seeds = {spec["split_seed"], *(bank["measurement_seed"] for bank in spec["banks"].values())}
    if set(streams.values()) & (formal_streams | data_seeds):
        raise ValueError("development seed streams overlap formal training or data streams")
    first = protocol["training"]["training_seed_ids"][0]
    selected = []
    identities = [("core", name) for name in CORE_MODELS] + [("warmup", "full_w32")]
    for variant, model_id in identities:
        matches = [run for run in formal if run["variant"] == variant
                   and run["model_id"] == model_id and run["seeds"]["initialization"] == first]
        if len(matches) != 1:
            raise ValueError("acceptance requires the six reviewed core models and full-prefix warmup")
        run = copy.deepcopy(matches[0])
        if (run["primary_epoch"] != 200 or run["until_epoch"] != 400
                or run["checkpoint_epochs"] != list(CHECKPOINTS)):
            raise ValueError("4D acceptance requires the reviewed 200/400 budget and checkpoints")
        run.update(run_id=f"development-{variant}-{model_id}-seed{seed}",
                   seeds=dict(streams), final_test_eligible=False,
                   purpose="stage4d_development_acceptance")
        selected.append(run)
    return selected


def load_development(protocol, data):
    verified = verify_development_banks(data)
    spec = development_spec(protocol)
    if spec != read_json(Path(data) / "manifest.json")["development_spec"]:
        raise ValueError("data do not match the requested development protocol")
    if any(bank["shots_per_point"] != 256 for bank in spec["banks"].values()):
        raise ValueError("full-budget acceptance requires both registered 256-shot banks")
    with np.load(Path(data) / "arrays.npz", allow_pickle=False) as loaded:
        arrays = {name: loaded[name] for name in loaded.files}
    return arrays, verified


def run_worker(spec_path, until_epoch, resume):
    """A separate process trains only the two snapshot tensors."""
    request = read_json(spec_path)
    if request["purpose"] != "stage4d_development_acceptance":
        raise ValueError("worker requires a development acceptance request")
    if (until_epoch, resume) not in ((200, False), (400, True)):
        raise ValueError("worker only permits initial 200 then resumed 400")
    if digest(request["protocol_path"]) != request["protocol_sha256"]:
        raise ValueError("protocol changed during acceptance")
    if source_hashes() != request["source_sha256"]:
        raise ValueError("source changed during acceptance")
    protocol = read_json(request["protocol_path"])
    run = request["run"]
    if run not in acceptance_runs(protocol, run["seeds"]["initialization"]):
        raise ValueError("worker run differs from predeclared acceptance inventory")
    arrays, verified = load_development(protocol, request["data_path"])
    if verified["dataset_id"] != request["dataset_id"]:
        raise ValueError("data changed during acceptance")
    validation = torch.from_numpy(arrays["samples"][arrays["validation_indices"]]
                                  .reshape(-1, 8).astype(np.float32))
    result = train_epochs(training_snapshots(arrays), validation,
                         model_config=run["model_config"], training_config=run["training_config"],
                         seeds=run["seeds"], output_dir=request["run_output"], until_epoch=until_epoch,
                         data_id=verified["dataset_id"], source_hashes=request["source_sha256"],
                         resume=resume, checkpoint_epochs=run["checkpoint_epochs"])
    print(json.dumps({"completed_epoch": result["completed_epoch"],
                      "wall_seconds": result["wall_seconds"], "resume": resume}), flush=True)


def _launch_worker(spec_path, epoch, resume, log_path):
    command = [sys.executable, str(Path(__file__).resolve()), "--worker-spec", str(spec_path),
               "--worker-until", str(epoch)]
    if resume:
        command.append("--worker-resume")
    started = time.perf_counter()
    with Path(log_path).open("x", encoding="utf-8") as log:
        process = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    if process.returncode:
        raise RuntimeError(f"training worker failed with exit code {process.returncode}; see {log_path}")
    return time.perf_counter() - started


def _baselines(arrays, protocol, seed):
    readout, low = arrays["readout_samples"], arrays["readout_samples"][:, :128]
    alphas = protocol["probe"]["alpha_candidates"]
    pca = fit_pca(training_snapshots(arrays).numpy())
    direct = direct_observables(readout)
    result = {"pca": {"fitted_pca": pca, **readout_check(
        pca_moment_features(pca, readout), pca_moment_features(pca, low), arrays, alphas)}}
    result["direct"] = {"scores": {split: probe_metrics(direct[arrays[split + "_indices"]],
                         arrays["targets"][arrays[split + "_indices"]])
                         for split in ("train", "validation", "development_holdout")}}
    held = arrays["development_holdout_indices"]
    result["direct"]["128_shot_holdout"] = probe_metrics(direct_observables(low[held]), arrays["targets"][held])
    encoder = initialize_model(acceptance_runs(protocol, seed)[0]["model_config"], seed)
    result["random_encoder"] = readout_check(posterior_moment_features(encoder, readout),
                                             posterior_moment_features(encoder, low), arrays, alphas)
    return result


def no_latent_control_valid(dependence):
    """Check the measured AR control, including every repeat and point."""
    if dependence["has_latent"] is not False or dependence["rate"] != 0:
        return False
    values = [dependence["rate_per_point"]]
    for intervention in ("pooled", "within_point"):
        for metric in ("delta_nll", "absolute_probability_change"):
            values.extend(dependence[intervention][metric].values())
        for repeat in dependence["repeats"]:
            values.extend(repeat[intervention].values())
    return all(bool(np.all(np.asarray(value) == 0)) for value in values)


def evaluate_checkpoint(run, checkpoint, arrays, protocol, epoch):
    model = _restored_model(run, checkpoint)
    readout = arrays["readout_samples"]
    result = {"checkpoint_sha256": digest(checkpoint), "epoch": epoch}
    result["readout"] = (readout_check(posterior_moment_features(model, readout),
        posterior_moment_features(model, readout[:, :128]), arrays, protocol["probe"]["alpha_candidates"])
        if model.latent_dim else {"status": "not_applicable_no_latent"})
    if epoch in EVALUATION_EPOCHS:
        config = protocol["distribution_evaluation"]
        distribution = converged_marginal(model, arrays["probabilities"][arrays["train_indices"]],
            orders=tuple(config["quadrature_orders"]),
            kl_tolerance=config["acceptance_requires_both"]["KL_successive_absolute_change"],
            tv_tolerance=config["acceptance_requires_both"]["successive_Q_total_variation"],
            normalization_tolerance=config["normalization_abs_tolerance"])
        result["distribution"] = {name: value.tolist() if isinstance(value, np.ndarray) else value
                                  for name, value in distribution.items()}
        result["latent_dependence"] = latent_dependence(model,
            readout[arrays["development_holdout_indices"]], seed=run["seeds"]["evaluation"],
            mc_repeats=protocol["latent_dependence"]["mc_repeats"])
        if not model.latent_dim:
            result["no_latent_control"] = no_latent_control_valid(result["latent_dependence"])
            if not result["no_latent_control"]:
                raise ValueError("no-latent control has nonzero measured rate or intervention effect")
    json.dumps(result, allow_nan=False)
    return result


def acceptance_checks(report, unchanged):
    """Acceptance concerns execution and numerical validity, not model ranking."""
    records = list(report["runs"].values())
    complete = len(records) == 7 and all(r.get("status") == "complete" for r in records)
    all_checkpoints = complete and all(set(r["evaluations"]) == {str(e) for e in CHECKPOINTS} for r in records)
    finite = False
    if all_checkpoints:
        try:
            json.dumps([r["evaluations"] for r in records], allow_nan=False)
            finite = all(all("readout" in r["evaluations"][str(e)] for e in CHECKPOINTS)
                         and all("distribution" in r["evaluations"][str(e)]
                             and "latent_dependence" in r["evaluations"][str(e)]
                             and (r["evaluations"][str(e)]["latent_dependence"]["has_latent"]
                                  or no_latent_control_valid(r["evaluations"][str(e)]["latent_dependence"]))
                             for e in EVALUATION_EPOCHS) for r in records)
        except ValueError:
            pass
    quadrature = bool(finite and all(r["evaluations"][str(e)]["distribution"]["converged"] is True
                                      for r in records for e in EVALUATION_EPOCHS))
    return {"full_budget_runs_complete": bool(complete and all(r["completed_epoch"] == 400 for r in records)),
            "resume_boundary_verified": bool(complete and all(r["resume_boundary_verified"] for r in records)),
            "evaluation_finite_and_recorded": bool(finite), "quadrature_accepted": quadrature,
            "source_and_data_unchanged": bool(unchanged)}


def run_check(protocol_path, data, output, *, seed=DEVELOPMENT_SEED):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    report = {"schema_version": 1, "purpose": "stage4d_development_acceptance", "status": "running",
              "created_at_utc": datetime.now(timezone.utc).isoformat(), "final_test_used": False,
              "main_experiments_started": False, "development_seed": seed, "runs": {}}
    write_json(output / "results.json", report)
    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        protocol_path, data = Path(protocol_path).resolve(), Path(data).resolve()
        protocol = read_json(protocol_path)
        runs = acceptance_runs(protocol, seed)
        arrays, verified = load_development(protocol, data)
        sources = source_hashes()
        report.update(protocol_sha256=digest(protocol_path), dataset_id=verified["dataset_id"],
                      data_manifest_sha256=digest(data / "manifest.json"), source_sha256=sources,
                      environment={"python": platform.python_version(), "numpy": np.__version__,
                                   "scipy": scipy.__version__,
                                   "torch": str(torch.__version__), "device": "cpu", "threads": 1},
                      disk_free_before_bytes=shutil.disk_usage(output).free,
                      evaluation_schedule={"probe": list(CHECKPOINTS), "three_axes": list(EVALUATION_EPOCHS)})
        write_json(output / "acceptance-plan.json", {"runs": runs, "formal_results_eligible": False,
                   "warmup_selection": "full-prefix VAE predeclared to exercise warmup; core runs cover all six shapes",
                   "protocol_sha256": report["protocol_sha256"], "source_sha256": sources})
        baseline_start = time.perf_counter()
        report["baselines"] = _baselines(arrays, protocol, seed)
        report["baseline_seconds"] = time.perf_counter() - baseline_start
        write_json(output / "results.json", report)
        for run in runs:
            identity = run["run_id"]
            print(f"START {identity}", flush=True)
            run_output = output / "runs" / identity
            request = {"purpose": report["purpose"], "protocol_path": str(protocol_path),
                       "protocol_sha256": report["protocol_sha256"], "data_path": str(data),
                       "dataset_id": report["dataset_id"], "source_sha256": sources,
                       "run": run, "run_output": str(run_output)}
            spec_path = output / f"{identity}.json"
            write_json(spec_path, request)
            record = {"status": "training", "model_id": run["model_id"], "variant": run["variant"],
                      "seed": seed, "evaluations": {}}
            report["runs"][identity] = record
            write_json(output / "results.json", report)
            first_seconds = _launch_worker(spec_path, 200, False, output / f"{identity}-200.log")
            first_state = torch.load(run_output / "latest.pt", weights_only=True, map_location="cpu")
            if first_state["epoch"] != 200:
                raise ValueError("first process did not stop at epoch 200")
            boundary_hash = digest(run_output / "epoch-000200.pt")
            second_seconds = _launch_worker(spec_path, 400, True, output / f"{identity}-400.log")
            final_state = torch.load(run_output / "latest.pt", weights_only=True, map_location="cpu")
            preserved = (digest(run_output / "epoch-000200.pt") == boundary_hash
                         and final_state["history"][:200] == first_state["history"])
            if not preserved or final_state["epoch"] != 400 or len(final_state["history"]) != 400:
                raise ValueError("resumed history or registered epoch 200 changed")
            record.update(status="evaluating", completed_epoch=400, resume_boundary_verified=True,
                          worker_seconds={"initial_200": first_seconds, "resumed_400": second_seconds},
                          history=final_state["history"], boundary_200_sha256=boundary_hash)
            evaluation_start = time.perf_counter()
            for epoch in CHECKPOINTS:
                print(f"EVALUATE {identity} epoch={epoch}", flush=True)
                record["evaluations"][str(epoch)] = evaluate_checkpoint(run,
                    run_output / f"epoch-{epoch:06d}.pt", arrays, protocol, epoch)
                write_json(output / "results.json", report)
            record.update(status="complete", evaluation_seconds=time.perf_counter() - evaluation_start,
                          disk_bytes=sum(p.stat().st_size for p in run_output.rglob("*") if p.is_file()))
            write_json(output / "results.json", report)
            print(f"COMPLETE {identity}", flush=True)
        unchanged = (sources == source_hashes() and digest(protocol_path) == report["protocol_sha256"]
                     and digest(data / "manifest.json") == report["data_manifest_sha256"]
                     and verify_development_banks(data)["dataset_id"] == report["dataset_id"])
        checks = acceptance_checks(report, unchanged)
        report.update(status="accepted" if all(checks.values()) else "rejected", checks=checks,
                      wall_seconds=time.perf_counter() - started)
        write_json(output / "results.json", report)
        # Compact receipt contains no fitted maps, latent features or model tensors.
        receipt = {key: value for key, value in report.items() if key not in ("runs", "baselines")}
        receipt["results_sha256"] = digest(output / "results.json")
        receipt["runs"] = {identity: {key: r[key] for key in ("model_id", "variant", "seed", "completed_epoch",
                           "resume_boundary_verified", "worker_seconds", "evaluation_seconds", "disk_bytes")}
                           for identity, r in report["runs"].items()}
        receipt["quadrature"] = {identity: {str(e): {key: r["evaluations"][str(e)]["distribution"][key]
                    for key in ("status", "converged", "selected_order", "history")}
                    for e in EVALUATION_EPOCHS} for identity, r in report["runs"].items()}
        write_json(output / "acceptance.json", receipt)
        return report
    except BaseException as exc:
        failure = {"error_type": type(exc).__name__, "error": str(exc)}
        for record in report["runs"].values():
            if record["status"] != "complete":
                record.update(status="failed", failure=failure)
        report.update(status="failed", failure=failure, wall_seconds=time.perf_counter() - started)
        write_json(output / "failure.json", failure)
        write_json(output / "results.json", report)
        raise
    finally:
        torch.set_num_threads(old_threads)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs/stage4-draft.json")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=DEVELOPMENT_SEED)
    parser.add_argument("--worker-spec", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--worker-until", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--worker-resume", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker_spec is not None:
        run_worker(args.worker_spec, args.worker_until, args.worker_resume)
        return 0
    if args.data is None or args.output is None:
        parser.error("--data and a new --output directory are required")
    report = run_check(args.protocol, args.data, args.output, seed=args.seed)
    print(json.dumps({"status": report["status"], "wall_seconds": report["wall_seconds"],
                      "checks": report["checks"], "final_test_used": False}), flush=True)
    return 0 if report["status"] == "accepted" else 1


if __name__ == "__main__":
    raise SystemExit(main())
