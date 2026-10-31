"""Execute all nine preregistered warmup controls on development data.

Reuse the frozen runtime and unchanged Stage-5 baselines. Save every scheduled
run, failure and unresolved integral; warmup runs never enter final evaluation.
"""
from __future__ import annotations

import argparse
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
from quantum_latent.experiment import train_epochs
from quantum_latent.protocol import planned_runs, sha256_bytes, write_json
from quantum_latent.training import training_snapshots
from tools.check_stage4d import CHECKPOINTS, digest, evaluate_checkpoint, read_json
from tools import run_stage5 as stage5

PURPOSE = "stage6_warmup_experiments"
SCRIPT_NAME = "tools/run_stage6.py"
WARMUP_MODELS = ("factorized_w32", "short_w32", "full_w32")
WARMUP_SEEDS = (2026110101, 2026110102, 2026110103)


def current_environment():
    return {"python": platform.python_version(), "numpy": np.__version__,
            "scipy": scipy.__version__, "torch": str(torch.__version__),
            "platform": platform.platform(), "device": "cpu", "threads": 1}


def warmup_runs(protocol):
    """Require exactly the nine frozen controls, without caller-selected subsets."""
    stage5.core_runs(protocol)  # Validate the original pre-experiment freeze.
    runs = [run for run in planned_runs(protocol) if run["variant"] == "warmup"]
    identities = {(run["model_id"], run["seeds"]["initialization"]) for run in runs}
    if (len(runs) != 9 or identities != {(m, s) for m in WARMUP_MODELS for s in WARMUP_SEEDS}
            or any(run["primary_epoch"] != 200 or run["until_epoch"] != 400
                   or run["checkpoint_epochs"] != list(CHECKPOINTS)
                   or run["training_config"]["beta_schedule"] != "warmup10"
                   or run["final_test_eligible"] is not False for run in runs)):
        raise ValueError("expected all nine registered warmup runs and 200/400 budgets")
    return runs


def core_provenance(core):
    core = Path(core)
    return {"results_sha256": digest(core / "results.json"),
            "completion_sha256": digest(core / "completion.json"),
            "orchestration_snapshot_sha256": digest(core / "run_stage5.source.py")}


def verify_core(core, protocol, expected):
    """Read-only identity/completeness checks, not a rerun of the Stage-5 audit."""
    core = Path(core)
    raw = (core / "results.json").read_bytes()
    report = json.loads(raw)
    receipt_raw = (core / "completion.json").read_bytes()
    receipt = json.loads(receipt_raw)
    if (report.get("schema_version") != 1 or report.get("purpose") != stage5.PURPOSE
            or report.get("status") != "complete"
            or report.get("main_experiments_started") is not True
            or report.get("final_test_used") is not False
            or report.get("source_and_data_unchanged") is not True
            or report.get("failures") != [] or report.get("unresolved_integrals") != []):
        raise ValueError("stage 6 requires a complete, unchanged Stage-5 core suite")
    for field, value in {**expected, "dataset_id": protocol["freeze"]["dataset_id"]}.items():
        if report.get(field) != value:
            raise ValueError(f"core {field} identity mismatch")
    environment = current_environment()
    for field in ("python", "numpy", "scipy", "torch", "device"):
        if report.get("environment", {}).get(field) != environment[field]:
            raise ValueError(f"core/current environment mismatch: {field}")
    if digest(core / "run_stage5.source.py") != expected["orchestration_sha256"][stage5.SCRIPT_NAME]:
        raise ValueError("current Stage-5 helper differs from saved source")
    registered = stage5.core_runs(protocol)
    if (report.get("planned_runs") != registered
            or set(report["runs"]) != {run["run_id"] for run in registered}):
        raise ValueError("core inventory differs from all 30 registered runs")
    for run in registered:
        record = report["runs"][run["run_id"]]
        if (record.get("status") != "complete" or record.get("model_id") != run["model_id"]
                or record.get("variant") != "core" or record.get("seed") != run["seeds"]["initialization"]
                or record.get("completed_epoch") != 400 or len(record.get("history", [])) != 400
                or record.get("resume_boundary_verified") is not True
                or record.get("unresolved_epochs") != []
                or set(record.get("evaluations", {})) != {str(e) for e in CHECKPOINTS}
                or any(record["evaluations"][str(e)].get("epoch") != e for e in CHECKPOINTS)
                or any(record["evaluations"][str(e)].get("distribution", {}).get("converged") is not True
                       for e in (200, 400))):
            raise ValueError(f"incomplete or changed core run: {run['run_id']}")
    compact = {key: value for key, value in report.items()
               if key not in ("runs", "baselines", "planned_runs")}
    compact["results_sha256"] = sha256_bytes(raw)
    compact["runs"] = {key: {field: value for field, value in record.items()
                             if field not in ("history", "evaluations")}
                       for key, record in report["runs"].items()}
    if receipt != compact:
        raise ValueError("core completion receipt does not match results/hash")
    baselines = report.get("baselines", {})
    if (set(baselines) != {"shared", "random_encoder"}
            or set(baselines["shared"]) != {"pca", "direct"}
            or set(baselines["random_encoder"]) != {str(s) for s in protocol["training"]["training_seed_ids"]}):
        raise ValueError("core baselines are incomplete")
    observed = core_provenance(core)
    if (observed["results_sha256"] != sha256_bytes(raw)
            or observed["completion_sha256"] != sha256_bytes(receipt_raw)):
        raise ValueError("core results changed during verification")
    return report


def verify_inputs(freeze, erratum, data, core):
    protocol, _, arrays, checked, verified = stage5.verify_inputs(freeze, erratum, data)
    report = verify_core(core, protocol, stage5.provenance(freeze, erratum, data))
    return protocol, warmup_runs(protocol), arrays, checked, verified, report


def provenance(freeze, erratum, data, core):
    pins = stage5.provenance(freeze, erratum, data)
    pins["orchestration_sha256"][SCRIPT_NAME] = digest(__file__)
    return {**pins, "core_provenance": core_provenance(core)}


def require_unchanged(request):
    current = provenance(request["freeze_path"], request["erratum_path"],
                         request["data_path"], request["core_path"])
    if current != request["provenance"]:
        raise ValueError("frozen inputs, core results or orchestration source changed during stage 6")


def reuse_baselines(core_report):
    """Reuse saved fitted maps and scores, without fitting or initializing models."""
    baselines = core_report["baselines"]
    return {"shared": baselines["shared"],
            "random_encoder": {str(seed): baselines["random_encoder"][str(seed)]
                               for seed in WARMUP_SEEDS}}


def worker(spec_path, epoch, resume):
    request = read_json(spec_path)
    if request["purpose"] != PURPOSE or (epoch, resume) not in ((200, False), (400, True)):
        raise ValueError("worker permits only initial 200 and resumed 400 warmup training")
    require_unchanged(request)
    protocol, runs, arrays, checked_data, _, _ = verify_inputs(
        request["freeze_path"], request["erratum_path"], request["data_path"], request["core_path"])
    run = request["run"]
    if run not in runs or checked_data["dataset_id"] != request["dataset_id"]:
        raise ValueError("worker request differs from frozen warmup inventory or data")
    validation = torch.from_numpy(arrays["samples"][arrays["validation_indices"]]
                                  .reshape(-1, 8).astype(np.float32))
    result = train_epochs(training_snapshots(arrays), validation,
        model_config=run["model_config"], training_config=run["training_config"],
        seeds=run["seeds"], output_dir=request["run_output"], until_epoch=epoch,
        data_id=checked_data["dataset_id"],
        source_hashes={**request["provenance"]["source_sha256"],
                       **request["provenance"]["orchestration_sha256"]},
        resume=resume, checkpoint_epochs=run["checkpoint_epochs"])
    require_unchanged(request)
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
    require_unchanged(request)
    first_seconds = launch_worker(spec_path, 200, False, output / f"{identity}-200.log")
    require_unchanged(request)
    first = torch.load(run_output / "latest.pt", map_location="cpu", weights_only=True)
    if first["epoch"] != 200 or len(first["history"]) != 200:
        raise ValueError("initial worker did not complete epoch 200")
    boundary_hash = digest(run_output / "epoch-000200.pt")
    record.update(completed_epoch=200, boundary_200_sha256=boundary_hash,
                  worker_seconds={"initial_200": first_seconds})
    save()
    second_seconds = launch_worker(spec_path, 400, True, output / f"{identity}-400.log")
    require_unchanged(request)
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
    require_unchanged(request)
    record.update(status="complete", evaluation_seconds=time.perf_counter() - started,
                  disk_bytes=sum(p.stat().st_size for p in run_output.rglob("*") if p.is_file()))
    record["unresolved_epochs"] = [epoch for epoch in (200, 400)
        if not record["evaluations"][str(epoch)]["distribution"]["converged"]]
    save()


def run_main(freeze, erratum, data, core, output):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    report = {"schema_version": 1, "purpose": PURPOSE, "status": "preflight",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "authorization": "LI Shaokang: okok我理解了，接下来可以推进phase6",
              "main_experiments_started": True, "warmup_runs_started": False,
              "final_test_used": False, "final_test_eligible": False, "runs": {}}
    save = lambda: write_json(output / "results.json", report)
    save()
    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        freeze, erratum, data, core = [Path(p).resolve() for p in (freeze, erratum, data, core)]
        protocol, runs, arrays, checked_data, verified, core_report = verify_inputs(freeze, erratum, data, core)
        pins = provenance(freeze, erratum, data, core)
        request_base = {"purpose": PURPOSE, "freeze_path": str(freeze),
                        "erratum_path": str(erratum), "data_path": str(data), "core_path": str(core),
                        "dataset_id": checked_data["dataset_id"], "provenance": pins}
        report.update(**pins, dataset_id=checked_data["dataset_id"],
                      planned_runs=runs, frozen_verification=verified,
                      environment=current_environment(),
                      disk_free_before_bytes=shutil.disk_usage(output).free,
                      evaluation_schedule={"probe": list(CHECKPOINTS), "three_axes": [200, 400]})
        report["runs"] = {r["run_id"]: {"status": "pending", "model_id": r["model_id"],
                          "variant": "warmup", "seed": r["seeds"]["initialization"],
                          "final_test_eligible": False,
                          "evaluations": {}} for r in runs}
        write_json(output / "execution-plan.json", {**request_base, "runs": runs,
                   "warmup_runs_started": False, "final_test_used": False, "final_test_eligible": False})
        (output / "run_stage6.source.py").write_bytes(Path(__file__).read_bytes())
        save()
        baseline_start = time.perf_counter()
        report["baselines"] = reuse_baselines(core_report)
        report["baseline_origin"] = "unchanged Stage-5 saved baselines; no refitting"
        report["baseline_seconds"] = time.perf_counter() - baseline_start
        save()
        for index, run in enumerate(runs, 1):
            require_unchanged(request_base)
            identity = run["run_id"]
            print(f"START {index}/9 {identity}", flush=True)
            request = {**request_base, "run": run, "run_output": str(output / "runs" / identity)}
            spec_path = output / f"{identity}.json"
            write_json(spec_path, request)
            report.update(status="running", warmup_runs_started=True)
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
        verify_inputs(freeze, erratum, data, core)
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
    parser.add_argument("--core", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker-spec", type=Path)
    parser.add_argument("--worker-until", type=int)
    parser.add_argument("--worker-resume", action="store_true")
    args = parser.parse_args(argv)
    if args.worker_spec is not None:
        worker(args.worker_spec, args.worker_until, args.worker_resume)
    else:
        if args.data is None or args.core is None or args.output is None:
            parser.error("--data, --core and --output are required")
        report = run_main(args.freeze, args.erratum, args.data, args.core, args.output)
        print(json.dumps({"status": report["status"], "runs": len(report["runs"]),
                          "failures": report["failures"],
                          "unresolved_integrals": report["unresolved_integrals"],
                          "wall_seconds": report["wall_seconds"]}), flush=True)
        if report["failures"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
