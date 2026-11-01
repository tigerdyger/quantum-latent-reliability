"""Execute the 30 frozen core runs on development data, with no model selection.

The frozen training/evaluation modules are reused unchanged. This orchestration
layer records its own source and retains every scheduled run, including failures
and unresolved integrals. Warmup runs and final-point data are out of scope.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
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
from quantum_latent.experiment import initialize_model, train_epochs
from quantum_latent.freeze import source_hashes, verify_freeze
from quantum_latent.probes import (direct_observables, fit_pca,
                                  pca_moment_features, posterior_moment_features,
                                  probe_metrics)
from quantum_latent.protocol import planned_runs, write_json
from quantum_latent.training import training_snapshots
from tools.check_stage4c import readout_check
from tools.check_stage4d import (CHECKPOINTS, CORE_MODELS, digest,
                                evaluate_checkpoint, load_development, read_json)

PURPOSE = "stage5_core_experiments"
SCRIPT_NAME = "tools/run_stage5.py"


def core_runs(protocol):
    """Keep the frozen identities and seeds; no caller-selected subset or tuning."""
    gates = protocol.get("approval_and_gates", {})
    if (protocol.get("version") != "1.0" or gates.get("protocol_frozen") is not True
            or gates.get("main_experiments_started") is not False):
        raise ValueError("stage 5 requires the original pre-experiment v1.0 freeze")
    runs = [run for run in planned_runs(protocol) if run["variant"] == "core"]
    seeds = protocol["training"]["training_seed_ids"]
    identities = {(run["model_id"], run["seeds"]["initialization"]) for run in runs}
    if (len(runs) != 30 or len(seeds) != 5
            or identities != {(model, seed) for model in CORE_MODELS for seed in seeds}
            or any(run["primary_epoch"] != 200 or run["until_epoch"] != 400
                   or run["checkpoint_epochs"] != list(CHECKPOINTS) for run in runs)):
        raise ValueError("expected all 30 registered core runs and 200/400 budgets")
    return runs


def verify_inputs(freeze, erratum, data):
    """Check frozen bytes, prose-only E01, and actual development-bank identity."""
    freeze = Path(freeze).resolve()
    verified = verify_freeze(freeze)
    protocol = read_json(freeze / "protocol-v1.0.json")
    correction = read_json(erratum)
    if (correction.get("id") != "stage4-v1.0-E01"
            or correction.get("scope") != "documentation_only"
            or correction.get("json_pointer") != "/distribution_evaluation/stop_rule"):
        raise ValueError("expected the registered prose-only E01 erratum")
    for key, name in (("applies_to", "protocol-v1.0.json"),
                      ("original_draft", "draft.json"),
                      ("original_manifest", "manifest.json")):
        if digest(freeze / name) != correction[key]["sha256"]:
            raise ValueError("erratum parent hash mismatch")
    draft = read_json(freeze / "draft.json")
    if (draft["distribution_evaluation"]["stop_rule"] != correction["old"]
            or protocol["distribution_evaluation"]["stop_rule"] != correction["old"]
            or correction["old"] == correction["new"]):
        raise ValueError("erratum old/new text mismatch")
    corrected = copy.deepcopy(draft)
    corrected["distribution_evaluation"]["stop_rule"] = correction["new"]
    active = ROOT / correction["corrected_active_draft"]["path"]
    if (digest(active) != correction["corrected_active_draft"]["sha256"]
            or read_json(active) != corrected):
        raise ValueError("active draft differs beyond the registered prose correction")
    runs = core_runs(protocol)
    arrays, checked_data = load_development(protocol, data)
    if (checked_data["dataset_id"] != verified["dataset_id"]
            or digest(Path(data) / "manifest.json") != protocol["freeze"]["data_manifest_sha256"]):
        raise ValueError("actual data do not match frozen development identity")
    return protocol, runs, arrays, checked_data, verified


def provenance(freeze, erratum, data):
    return {"protocol_sha256": digest(Path(freeze) / "protocol-v1.0.json"),
            "freeze_manifest_sha256": digest(Path(freeze) / "manifest.json"),
            "erratum_sha256": digest(erratum),
            "data_manifest_sha256": digest(Path(data) / "manifest.json"),
            "source_sha256": source_hashes(),
            "orchestration_sha256": {SCRIPT_NAME: digest(__file__)}}


def require_unchanged(request):
    current = provenance(request["freeze_path"], request["erratum_path"], request["data_path"])
    if current != request["provenance"]:
        raise ValueError("frozen inputs or orchestration source changed during stage 5")


def compute_baselines(arrays, protocol, runs):
    """One deterministic pair, plus five paired random encoders, reused everywhere."""
    readout = arrays["readout_samples"]
    low = readout[:, :128]
    alphas = protocol["probe"]["alpha_candidates"]
    pca = fit_pca(training_snapshots(arrays).numpy())
    direct = direct_observables(readout)
    pca_scores = {"fitted_pca": pca, **readout_check(
        pca_moment_features(pca, readout), pca_moment_features(pca, low), arrays, alphas)}
    direct_scores = {"scores": {split: probe_metrics(direct[arrays[split + "_indices"]],
                       arrays["targets"][arrays[split + "_indices"]])
                       for split in ("train", "validation", "development_holdout")}}
    held = arrays["development_holdout_indices"]
    direct_scores["128_shot_holdout"] = probe_metrics(
        direct_observables(low[held]), arrays["targets"][held])
    random = {}
    for run in runs:
        if run["model_id"] == "factorized_w32":
            seed = run["seeds"]["initialization"]
            model = initialize_model(run["model_config"], seed)
            random[str(seed)] = readout_check(posterior_moment_features(model, readout),
                                              posterior_moment_features(model, low), arrays, alphas)
    if len(random) != 5:
        raise ValueError("expected exactly five paired random encoders")
    return {"shared": {"pca": pca_scores, "direct": direct_scores}, "random_encoder": random}


def worker(spec_path, epoch, resume):
    request = read_json(spec_path)
    if request["purpose"] != PURPOSE or (epoch, resume) not in ((200, False), (400, True)):
        raise ValueError("worker permits only initial 200 and resumed 400 core training")
    require_unchanged(request)
    protocol, runs, arrays, checked_data, _ = verify_inputs(
        request["freeze_path"], request["erratum_path"], request["data_path"])
    run = request["run"]
    if run not in runs or checked_data["dataset_id"] != request["dataset_id"]:
        raise ValueError("worker request differs from frozen core inventory or data")
    validation = torch.from_numpy(arrays["samples"][arrays["validation_indices"]]
                                  .reshape(-1, 8).astype(np.float32))
    result = train_epochs(training_snapshots(arrays), validation,
        model_config=run["model_config"], training_config=run["training_config"],
        seeds=run["seeds"], output_dir=request["run_output"], until_epoch=epoch,
        data_id=checked_data["dataset_id"],
        source_hashes={**request["provenance"]["source_sha256"],
                       **request["provenance"]["orchestration_sha256"]},
        resume=resume, checkpoint_epochs=run["checkpoint_epochs"])
    print(json.dumps({"completed_epoch": result["completed_epoch"],
                      "wall_seconds": result["wall_seconds"], "resume": resume}), flush=True)


def launch_worker(spec_path, epoch, resume, log_path):
    command = [sys.executable, str(Path(__file__).resolve()), "--worker-spec", str(spec_path),
               "--worker-until", str(epoch)]
    if resume:
        command.append("--worker-resume")
    started = time.perf_counter()
    with Path(log_path).open("x", encoding="utf-8") as log:
        process = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    if process.returncode:
        raise RuntimeError(f"worker exited {process.returncode}; see {log_path}")
    return time.perf_counter() - started


def execute_run(run, request, spec_path, output, arrays, protocol, record, save):
    """Save progress after each boundary; unresolved integrals remain recorded."""
    run_output = Path(request["run_output"])
    identity = run["run_id"]
    record["status"] = "training"
    save()
    first_seconds = launch_worker(spec_path, 200, False, output / f"{identity}-200.log")
    first = torch.load(run_output / "latest.pt", map_location="cpu", weights_only=True)
    if first["epoch"] != 200 or len(first["history"]) != 200:
        raise ValueError("initial worker did not complete epoch 200")
    boundary_hash = digest(run_output / "epoch-000200.pt")
    record.update(completed_epoch=200, boundary_200_sha256=boundary_hash,
                  worker_seconds={"initial_200": first_seconds})
    save()
    second_seconds = launch_worker(spec_path, 400, True, output / f"{identity}-400.log")
    final = torch.load(run_output / "latest.pt", map_location="cpu", weights_only=True)
    if (final["epoch"] != 400 or len(final["history"]) != 400
            or final["history"][:200] != first["history"]
            or digest(run_output / "epoch-000200.pt") != boundary_hash):
        raise ValueError("continuation failed or modified the 200-epoch boundary")
    record.update(status="evaluating", completed_epoch=400, history=final["history"],
                  resume_boundary_verified=True)
    record["worker_seconds"]["resumed_400"] = second_seconds
    save()
    started = time.perf_counter()
    for epoch in CHECKPOINTS:
        require_unchanged(request)
        print(f"EVALUATE {identity} epoch={epoch}", flush=True)
        record["evaluations"][str(epoch)] = evaluate_checkpoint(
            run, run_output / f"epoch-{epoch:06d}.pt", arrays, protocol, epoch)
        save()
    record.update(status="complete", evaluation_seconds=time.perf_counter() - started,
                  disk_bytes=sum(p.stat().st_size for p in run_output.rglob("*") if p.is_file()))
    record["unresolved_epochs"] = [epoch for epoch in (200, 400)
        if not record["evaluations"][str(epoch)]["distribution"]["converged"]]
    save()


def run_main(freeze, erratum, data, output):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    report = {"schema_version": 1, "purpose": PURPOSE, "status": "preflight",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "authorization": "LI Shaokang: 那请按照你的方案进行阶段五",
              "main_experiments_started": False, "final_test_used": False, "runs": {}}
    save = lambda: write_json(output / "results.json", report)
    save()
    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        freeze, erratum, data = [Path(p).resolve() for p in (freeze, erratum, data)]
        protocol, runs, arrays, checked_data, verified = verify_inputs(freeze, erratum, data)
        pins = provenance(freeze, erratum, data)
        request_base = {"purpose": PURPOSE, "freeze_path": str(freeze),
                        "erratum_path": str(erratum), "data_path": str(data),
                        "dataset_id": checked_data["dataset_id"], "provenance": pins}
        report.update(**pins, dataset_id=checked_data["dataset_id"],
                      planned_runs=runs, frozen_verification=verified,
                      environment={"python": platform.python_version(), "numpy": np.__version__,
                                   "scipy": scipy.__version__, "torch": str(torch.__version__),
                                   "platform": platform.platform(), "device": "cpu", "threads": 1},
                      disk_free_before_bytes=shutil.disk_usage(output).free,
                      evaluation_schedule={"probe": list(CHECKPOINTS), "three_axes": [200, 400]})
        report["runs"] = {r["run_id"]: {"status": "pending", "model_id": r["model_id"],
                          "variant": "core", "seed": r["seeds"]["initialization"],
                          "evaluations": {}} for r in runs}
        write_json(output / "execution-plan.json", {**request_base, "runs": runs,
                   "warmup_runs_started": False, "final_test_used": False})
        (output / "run_stage5.source.py").write_bytes(Path(__file__).read_bytes())
        save()
        baseline_start = time.perf_counter()
        report["baselines"] = compute_baselines(arrays, protocol, runs)
        report["baseline_seconds"] = time.perf_counter() - baseline_start
        save()
        for index, run in enumerate(runs, 1):
            require_unchanged(request_base)
            identity = run["run_id"]
            print(f"START {index}/30 {identity}", flush=True)
            request = {**request_base, "run": run, "run_output": str(output / "runs" / identity)}
            spec_path = output / f"{identity}.json"
            write_json(spec_path, request)
            report.update(status="running", main_experiments_started=True)
            record = report["runs"][identity]
            try:
                execute_run(run, request, spec_path, output, arrays, protocol, record, save)
            except Exception as exc:
                record.update(status="failed", failure={"error_type": type(exc).__name__, "error": str(exc)})
                write_json(output / f"{identity}-failure.json", record["failure"])
                save()
                # Numerical/worker failures do not suppress other registered runs.
                # A source/input change, however, stops the suite at the next guard.
                print(f"FAILED {identity}: {type(exc).__name__}: {exc}", flush=True)
            else:
                print(f"COMPLETE {identity} unresolved_epochs={record['unresolved_epochs']}", flush=True)
        require_unchanged(request_base)
        verify_inputs(freeze, erratum, data)
        failed = [key for key, r in report["runs"].items() if r["status"] != "complete"]
        unresolved = [{"run_id": key, "epoch": epoch} for key, r in report["runs"].items()
                      if r["status"] == "complete" for epoch in r["unresolved_epochs"]]
        report.update(status="complete_with_failures" if failed else
                      "complete_with_unresolved" if unresolved else "complete",
                      failures=failed, unresolved_integrals=unresolved,
                      source_and_data_unchanged=True, wall_seconds=time.perf_counter() - started)
        save()
        receipt = {key: value for key, value in report.items()
                   if key not in ("runs", "baselines", "planned_runs")}
        receipt["results_sha256"] = digest(output / "results.json")
        receipt["runs"] = {key: {field: value for field, value in record.items()
                                if field not in ("history", "evaluations")}
                           for key, record in report["runs"].items()}
        write_json(output / "completion.json", receipt)
        return report
    except BaseException as exc:
        failure = {"error_type": type(exc).__name__, "error": str(exc)}
        report.update(status="failed", failure=failure, wall_seconds=time.perf_counter() - started)
        write_json(output / "failure.json", failure)
        save()
        raise
    finally:
        torch.set_num_threads(old_threads)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path, default=ROOT / "work/stage4-frozen-v1.0")
    parser.add_argument("--erratum", type=Path,
                        default=ROOT / "work/stage4d-audit-20261031/stop-rule-erratum.json")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker-spec", type=Path)
    parser.add_argument("--worker-until", type=int)
    parser.add_argument("--worker-resume", action="store_true")
    args = parser.parse_args(argv)
    if args.worker_spec is not None:
        worker(args.worker_spec, args.worker_until, args.worker_resume)
    else:
        if args.data is None or args.output is None:
            parser.error("--data and --output are required")
        report = run_main(args.freeze, args.erratum, args.data, args.output)
        print(json.dumps({"status": report["status"], "runs": len(report["runs"]),
                          "failures": report["failures"],
                          "unresolved_integrals": report["unresolved_integrals"],
                          "wall_seconds": report["wall_seconds"]}), flush=True)
        if report["failures"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
