"""Read-only checks of stage-5 pairing, independent ridge and one MC record.

This creates only a compact audit receipt. It does not train, integrate a
distribution, generate final points or alter any source/experiment artifact.
The ridge and MC formulas below do not call the production probe/evaluation
functions. The saved model is evaluated through its production encoder/decoder.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.nn import functional as F

from quantum_latent.experiment import initialize_model
from quantum_latent.physics import diagonal_observables


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def difference(left, right):
    return float(np.max(np.abs(np.asarray(left) - np.asarray(right))))


def independent_features(model, samples):
    flat = torch.tensor(samples.reshape(-1, 8), dtype=torch.float32)
    with torch.no_grad():
        means = torch.cat([model.encode(flat[start:start + 4096])[0]
                           for start in range(0, len(flat), 4096)])
    means = means.double().numpy().reshape(len(samples), -1, 2)
    u, v = means[..., 0], means[..., 1]
    return np.stack([u.mean(1), v.mean(1), (u * u).mean(1),
                     (u * v).mean(1), (v * v).mean(1)], axis=1)


def independent_probe(features, low, arrays):
    train = arrays["train_indices"]
    validation = arrays["validation_indices"]
    held = arrays["development_holdout_indices"]
    x, y = features[train], arrays["targets"][train]
    xm, xs = x.mean(0), np.maximum(x.std(0), 1e-8)
    ym, ys = y.mean(0), np.maximum(y.std(0), 1e-8)
    x, y = (x - xm) / xs, (y - ym) / ys
    xbar, ybar = x.mean(0), y.mean(0)
    xc, yc = x - xbar, y - ybar
    fits = []
    for alpha in [10., 1., .1, .01, .001]:
        coefficients = np.linalg.solve(xc.T @ xc / len(x) + alpha * np.eye(5),
                                       xc.T @ yc / len(x))
        intercept = ybar - xbar @ coefficients
        loss = ((((features[validation] - xm) / xs) @ coefficients + intercept
                 - (arrays["targets"][validation] - ym) / ys) ** 2).mean()
        fits.append((loss, alpha, coefficients, intercept))
    # Candidates descend; min returns the first item on an exact loss tie.
    _, alpha, coefficients, intercept = min(fits, key=lambda row: row[0])
    scores = []
    for values in (features, low):
        prediction = (((values[held] - xm) / xs) @ coefficients + intercept) * ys + ym
        scores.append(np.sqrt(((prediction - arrays["targets"][held]) ** 2).mean(0)))
    return alpha, scores


def check_probe(model, arrays, saved):
    features = independent_features(model, arrays["readout_samples"])
    low = independent_features(model, arrays["readout_samples"][:, :128])
    alpha, scores = independent_probe(features, low, arrays)
    errors = [difference(features, saved["features_by_point"])]
    for score, expected in zip(scores, [saved["scores"]["development_holdout"],
                                       saved["128_shot_holdout_frozen_map"]]):
        errors.append(difference(score, [expected["rmse"][target]
                                         for target in ("C1", "C2", "m2")]))
    return {"selected_alpha_matches": alpha == saved["frozen_probe"]["alpha"],
            "max_feature_or_rmse_absolute_difference": max(errors)}


def independent_donors(size, rng):
    order = rng.permutation(size)
    offset = int(rng.integers(1, size))
    donors = np.empty(size, dtype=np.int64)
    donors[order] = np.roll(order, -offset)
    return donors


def check_mc(model, arrays, seed, saved):
    bank = arrays["readout_samples"][arrays["development_holdout_indices"]]
    points, shots, sites = bank.shape
    x = torch.tensor(bank, dtype=torch.float32).reshape(-1, sites)
    posterior_rng = torch.Generator().manual_seed(seed)
    pooled_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    point_rng = np.random.default_rng(np.random.SeedSequence([seed, 2]))
    errors, invariants = [], True
    with torch.no_grad():
        mean, logvar = model.encode(x)
        rate = (-.5 * (1 + logvar - mean.square() - logvar.exp()).sum(-1))
        rate = rate.double().numpy().reshape(points, shots).mean(1)
        errors.append(difference(rate, saved["rate_per_point"]))
        for repeat in range(20):
            z = mean + (.5 * logvar).exp() * torch.randn(mean.shape, generator=posterior_rng)
            logits = model.decode(x, z)
            original = F.binary_cross_entropy_with_logits(logits, x, reduction="none")
            original = original.sum(-1).double().numpy()
            probability = logits.sigmoid().double().numpy()
            pooled = independent_donors(len(x), pooled_rng)
            within = np.concatenate([p * shots + independent_donors(shots, point_rng)
                                     for p in range(points)])
            for donors in (pooled, within):
                invariants &= len(np.unique(donors)) == len(x)
                invariants &= bool(np.all(donors != np.arange(len(x))))
                invariants &= bool(np.all((donors >= 0) & (donors < len(x))))
            invariants &= bool(np.all(within // shots == np.arange(len(x)) // shots))
            record = saved["repeats"][repeat]
            errors.append(difference(original.reshape(points, shots).mean(1),
                                     record["original_nll_per_point"]))
            for key, donors in (("pooled", pooled), ("within_point", within)):
                shuffled = model.decode(x, z[torch.tensor(donors)])
                nll = F.binary_cross_entropy_with_logits(shuffled, x, reduction="none")
                nll = nll.sum(-1).double().numpy()
                delta = (nll - original).reshape(points, shots).mean(1)
                change = np.abs(shuffled.sigmoid().double().numpy() - probability).mean(1)
                change = change.reshape(points, shots).mean(1)
                errors.extend([difference(delta, record[key]["delta_nll_per_point"]),
                               difference(change, record[key]["absolute_probability_change_per_point"])])
    return {"repeats": 20, "points": points, "shots_per_point": shots,
            "donor_bijection_no_self_split_and_within_point_invariants": bool(invariants),
            "max_per_point_rate_nll_probability_absolute_difference": max(errors)}


def main():
    torch.set_num_threads(1)
    run_dir = ROOT / "work/stage5-main-20261031/run-01"
    results_path = run_dir / "results.json"
    data_path = ROOT / "data/development-stage4c-20261031/arrays.npz"
    manifest_path = data_path.with_name("manifest.json")
    report = json.loads(results_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    with np.load(data_path, allow_pickle=False) as loaded:
        arrays = dict(loaded)
    split_indices = [arrays[key + "_indices"] for key in
                     ("train", "validation", "development_holdout")]
    partition = np.concatenate(split_indices)
    split_check = {"counts": list(map(len, split_indices)),
                   "disjoint_complete_partition": bool(np.array_equal(np.sort(partition), np.arange(49))),
                   "bank_shapes": {key: list(arrays[key].shape) for key in ("samples", "readout_samples")},
                   "banks_identical": bool(np.array_equal(arrays["samples"], arrays["readout_samples"])),
                   "registered_banks": manifest["development_spec"]["banks"],
                   "max_target_probability_observable_absolute_difference": difference(
                       arrays["probabilities"] @ diagonal_observables(8), arrays["targets"])}
    initial_models, encoder_errors, count = {}, [], 0
    for run in report["planned_runs"]:
        if not run["model_config"]["latent_dim"]:
            continue
        count += 1
        seed = run["seeds"]["initialization"]
        model = initialize_model(run["model_config"], seed)
        if seed in initial_models:
            encoder_errors.append(max((p - q).abs().max().item()
                                      for p, q in zip(model.encoder.parameters(),
                                                      initial_models[seed].encoder.parameters())))
        else:
            initial_models[seed] = model
    pairing = {"vae_initializations_checked": count, "seeds": len(initial_models),
               "comparisons_to_first_configuration_of_same_seed": len(encoder_errors),
               "max_encoder_parameter_absolute_difference": max(encoder_errors)}
    random_checks = {str(seed): check_probe(model, arrays,
                     report["baselines"]["random_encoder"][str(seed)])
                     for seed, model in initial_models.items()}
    run = next(row for row in report["planned_runs"] if row["model_id"] == "full_w32"
               and row["seeds"]["initialization"] == 2026110102)
    checkpoint = run_dir / "runs" / run["run_id"] / "epoch-000200.pt"
    model = initialize_model(run["model_config"], run["seeds"]["initialization"])
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model_state"])
    model.eval()
    saved = report["runs"][run["run_id"]]["evaluations"]["200"]
    trained_probe = check_probe(model, arrays, saved["readout"])
    mc = check_mc(model, arrays, run["seeds"]["evaluation"], saved["latent_dependence"])
    source_paths = [Path(__file__).resolve()] + [ROOT / path for path in [
        "quantum_latent/models.py", "quantum_latent/experiment.py", "quantum_latent/physics.py",
        "quantum_latent/probes.py", "quantum_latent/evaluation.py", "quantum_latent/training.py",
        "tools/check_stage4c.py", "tools/check_stage4d.py", "tools/run_stage5.py"]]
    checks_passed = (split_check["disjoint_complete_partition"]
                     and not split_check["banks_identical"]
                     and split_check["max_target_probability_observable_absolute_difference"] == 0
                     and pairing["max_encoder_parameter_absolute_difference"] == 0
                     and all(row["selected_alpha_matches"] and row["max_feature_or_rmse_absolute_difference"] == 0
                             for row in [*random_checks.values(), trained_probe])
                     and mc["donor_bijection_no_self_split_and_within_point_invariants"]
                     and mc["max_per_point_rate_nll_probability_absolute_difference"] == 0)
    receipt = {"schema": "stage5_science_audit_v1", "created_at_utc": datetime.now(timezone.utc).isoformat(),
               "command": ".venv/bin/python work/stage5-audit-20261031/check-science.py",
               "scope": {"training_performed": False, "final_points_generated_or_evaluated": False,
                         "quadrature_performed": False, "experiment_artifacts_modified": False,
                         "independent_probe_fit": "all five random baselines plus full_w32 seed2026110102 epoch200; 256 and frozen-map 128 shots",
                         "independent_mc": "one saved checkpoint; all 20 repeats; same registered random streams",
                         "limitations": "Consistency audit of fixed development artifacts; no new independent data, trained seed or quadrature accuracy bound. Encoder/decoder and initialization use production model code."},
               "environment": {"python": platform.python_version(), "numpy": np.__version__,
                               "torch": torch.__version__, "torch_num_threads": torch.get_num_threads()},
               "source_sha256": {str(path.relative_to(ROOT)): digest(path) for path in source_paths},
               "input_sha256": {str(path.relative_to(ROOT)): digest(path)
                                for path in (results_path, data_path, manifest_path, checkpoint)},
               "split_and_target_checks": split_check, "paired_initial_encoders": pairing,
               "independent_random_baseline_probes": random_checks,
               "trained_checkpoint": {"run_id": run["run_id"], "epoch": 200,
                                      "probe": trained_probe, "monte_carlo": mc},
               "all_checks_passed": bool(checks_passed)}
    output = Path(__file__).with_name("science-verification.json")
    output.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"receipt": str(output.relative_to(ROOT)), "all_checks_passed": bool(checks_passed),
                      "max_pairing_difference": max(encoder_errors),
                      "max_probe_difference": max(row["max_feature_or_rmse_absolute_difference"]
                                                  for row in [*random_checks.values(), trained_probe]),
                      "max_mc_difference": mc["max_per_point_rate_nll_probability_absolute_difference"]}))
    if not checks_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
