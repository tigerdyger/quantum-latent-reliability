"""Bounded integration of stage 4C using development points only (1-2 epochs).

This is not the main-experiment runner or protocol-freeze acceptance. It tests
all six model configurations with one seed and short checkpoints. It creates no
final data, and neither ranks nor selects models using the diagnostic results.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quantum_latent.data import SPLIT_NAMES
from quantum_latent.evaluation import converged_marginal, distribution_metrics, latent_dependence
from quantum_latent.experiment import initialize_model, train_epochs
from quantum_latent.probes import (direct_observables, fit_pca, fit_ridge_probe,
                                  pca_moment_features, posterior_moment_features,
                                  predict_probe, probe_metrics)
from quantum_latent.protocol import (development_spec, planned_runs,
                                     verify_development_banks, write_json)
from quantum_latent.training import training_snapshots


def readout_check(features, low_shot_features, arrays, alphas):
    """Fit with training/validation labels only, then score each split separately."""
    train, validation = arrays["train_indices"], arrays["validation_indices"]
    probe = fit_ridge_probe(features[train], arrays["targets"][train],
                            features[validation], arrays["targets"][validation], alphas=alphas)
    scores = {}
    for split in SPLIT_NAMES:
        indices = arrays[split + "_indices"]
        scores[split] = probe_metrics(predict_probe(probe, features[indices]),
                                     arrays["targets"][indices], target_scale=probe["target_scale"])
    held = arrays["development_holdout_indices"]
    low = probe_metrics(predict_probe(probe, low_shot_features[held]), arrays["targets"][held],
                        target_scale=probe["target_scale"])
    return {"frozen_probe": probe, "features_by_point": features.tolist(),
            "point_ids": arrays["point_ids"].tolist(), "scores": scores,
            "128_shot_holdout_frozen_map": low}


def _restored_model(run, checkpoint):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = initialize_model(run["model_config"], run["seeds"]["initialization"])
    model.load_state_dict(state["model_state"])
    return model


def run_check(protocol_path, data, output, *, epochs=2):
    if isinstance(epochs, bool) or not isinstance(epochs, int) or not 1 <= epochs <= 2:
        raise ValueError("4C check permits only one or two epochs; it is not a main runner")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    report = {"purpose": "stage4c_development_integration", "status": "running",
              "final_test_used": False, "protocol_frozen": False,
              "independent_training_seed_count": 1, "epochs_per_model": epochs,
              "scope": "implementation checks, not convergence or scientific comparisons",
              "models": {}}
    write_json(output / "results.json", report)
    started = time.perf_counter()
    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        protocol_raw = Path(protocol_path).read_bytes()
        protocol = json.loads(protocol_raw)
        report["protocol_sha256"] = hashlib.sha256(protocol_raw).hexdigest()
        spec = development_spec(protocol)
        report["data"] = verify_development_banks(data)
        manifest = json.loads((Path(data) / "manifest.json").read_text())
        if spec != manifest["development_spec"]:
            raise ValueError("development data do not match the supplied protocol")
        if any(bank["shots_per_point"] != 256 for bank in spec["banks"].values()):
            raise ValueError("integration checks require the registered 256-shot banks")
        with np.load(Path(data) / "arrays.npz", allow_pickle=False) as loaded:
            arrays = {key: loaded[key] for key in loaded.files}
        runs = planned_runs(protocol)
        write_json(output / "planned-runs.json", {"status": "inventory_only_not_started", "runs": runs})
        report["planned_runs_not_executed"] = len(runs)
        report["source_sha256"] = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                                    for path in sorted((ROOT / "quantum_latent").glob("*.py"))}
        report["source_sha256"]["tools/check_stage4c.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        report["environment"] = {"python": platform.python_version(), "numpy": np.__version__,
                                 "torch": str(torch.__version__), "device": "cpu", "threads": 1}
        train = training_snapshots(arrays)
        validation = torch.from_numpy(arrays["samples"][arrays["validation_indices"]]
                                      .reshape(-1, 8).astype(np.float32))
        readout = arrays["readout_samples"]
        low_shot = readout[:, :128]
        alphas = protocol["probe"]["alpha_candidates"]
        pca = fit_pca(train.numpy())
        baselines = {"pca": {"fitted_pca": pca, **readout_check(
            pca_moment_features(pca, readout), pca_moment_features(pca, low_shot), arrays, alphas)}}
        direct = direct_observables(readout)
        baselines["direct"] = {"predictions_by_point": direct.tolist(), "scores": {
            split: probe_metrics(direct[arrays[split + "_indices"]], arrays["targets"][arrays[split + "_indices"]])
            for split in SPLIT_NAMES}}
        held = arrays["development_holdout_indices"]
        baselines["direct"]["128_shot_holdout"] = probe_metrics(
            direct_observables(low_shot[held]), arrays["targets"][held])
        report["baselines"] = baselines
        first_seed = protocol["training"]["training_seed_ids"][0]
        core = [run for run in runs if run["variant"] == "core"
                and run["seeds"]["initialization"] == first_seed]
        random_encoder = initialize_model(core[0]["model_config"], first_seed)
        baselines["random_encoder"] = readout_check(posterior_moment_features(random_encoder, readout),
                                                    posterior_moment_features(random_encoder, low_shot), arrays, alphas)
        report["baseline_reporting"] = "One PCA, direct estimate and paired random encoder; no duplicate seed replication."
        write_json(output / "results.json", report)
        # Keep point rows so scoring preserves the physical mixture size.
        # distribution_metrics applies the same equal-point mean internally.
        exact_train = arrays["probabilities"][arrays["train_indices"]]
        integration_config = {"epochs": epochs, "checkpoint_epochs": list(range(1, epochs + 1)),
                              "validation_every": 1, "primary_experiment_epochs": [200, 400],
                              "note": "Short integration overrides are not the approved main budget."}
        report["integration_overrides"] = integration_config
        for run in core:
            name = run["model_id"]
            record = {"status": "training", "seed": first_seed, "readout_by_checkpoint": {}}
            report["models"][name] = record
            write_json(output / "results.json", report)
            training_config = {**run["training_config"], "validation_every": 1}
            run_dir = output / "runs" / name
            training = train_epochs(train, validation, model_config=run["model_config"],
                                    training_config=training_config, seeds=run["seeds"],
                                    output_dir=run_dir, until_epoch=epochs,
                                    checkpoint_epochs=range(1, epochs + 1),
                                    data_id=report["data"]["dataset_id"],
                                    source_hashes=report["source_sha256"])
            record["training"] = training
            record["status"] = "evaluating"
            write_json(output / "results.json", report)
            for epoch in range(1, epochs + 1):
                model = _restored_model(run, run_dir / f"epoch-{epoch:06d}.pt")
                if model.latent_dim:
                    record["readout_by_checkpoint"][str(epoch)] = readout_check(
                        posterior_moment_features(model, readout),
                        posterior_moment_features(model, low_shot), arrays, alphas)
                else:
                    record["readout_by_checkpoint"][str(epoch)] = {"status": "not_applicable_no_latent"}
            dist = protocol["distribution_evaluation"]
            marginal = converged_marginal(model, exact_train, orders=tuple(dist["quadrature_orders"]),
                                         kl_tolerance=dist["acceptance_requires_both"]["KL_successive_absolute_change"],
                                         tv_tolerance=dist["acceptance_requires_both"]["successive_Q_total_variation"],
                                         normalization_tolerance=dist["normalization_abs_tolerance"])
            record["distribution"] = {key: value.tolist() if isinstance(value, np.ndarray) else value
                                      for key, value in marginal.items() if key != "log_probabilities"}
            if marginal["log_probabilities"] is not None:
                log_q = np.asarray(marginal["log_probabilities"])
                record["distribution"]["log_probabilities"] = log_q.tolist()
                record["distribution"]["metrics"] = distribution_metrics(exact_train, log_q)
            record["latent_dependence_development_holdout"] = latent_dependence(
                model, readout[held], seed=run["seeds"]["evaluation"],
                mc_repeats=protocol["latent_dependence"]["mc_repeats"])
            record["status"] = "complete"
            write_json(output / "results.json", report)
        report.update(status="complete", completed_short_model_runs=len(core),
                      wall_seconds=time.perf_counter() - started)
        write_json(output / "results.json", report)
        return report
    except BaseException as exc:
        report.update(status="failed", wall_seconds=time.perf_counter() - started)
        failure = {"error_type": type(exc).__name__, "error": str(exc)}
        for record in report["models"].values():
            if record["status"] != "complete":
                record.update(status="failed", failure=failure)
        write_json(output / "failure.json", failure)
        write_json(output / "results.json", report)
        raise
    finally:
        torch.set_num_threads(old_threads)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs/stage4-draft.json")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args(argv)
    result = run_check(args.protocol, args.data, args.output, epochs=args.epochs)
    print(json.dumps({"status": result["status"], "short_model_runs": result["completed_short_model_runs"],
                      "epochs_per_model": args.epochs, "wall_seconds": result["wall_seconds"],
                      "final_test_used": False}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
