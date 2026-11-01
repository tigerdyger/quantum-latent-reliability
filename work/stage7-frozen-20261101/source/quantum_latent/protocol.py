"""Reviewed stage-4 design adapters; development data only, no final-test loader.

The JSON design is a record, not a training script. These adapters validate its
executable subset explicitly. Historical stage-2 artifacts remain unchanged.
"""
from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path

import numpy as np

from .data import SPLIT_NAMES, point_id, sample_point, split_points, _seed
from .physics import TARGET_NAMES, _finite_real, _integer, solve_point


def json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()


def write_json(path, value):
    """Atomic replacement inside a run directory whose ownership is established."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                    allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def array_record(array):
    array = np.asarray(array)
    if array.dtype.hasobject:
        raise ValueError("object arrays are not supported")
    canonical = np.ascontiguousarray(array.astype(array.dtype.newbyteorder("<"), copy=False))
    header = {"shape": list(canonical.shape), "dtype": canonical.dtype.str, "order": "C"}
    return {**header, "sha256": sha256_bytes(json_bytes(header) + b"\n" + canonical.tobytes())}


def development_spec(protocol):
    """Validate the approved 49-point design without accessing final-point data.

    Only the reviewed development grid is accepted. There is deliberately no
    selector for the final block, nor a fallback from rejected physical points.
    """
    if protocol.get("schema_kind") != "stage4_protocol_review_draft":
        raise ValueError("unsupported protocol schema")
    if protocol.get("approval_and_gates", {}).get("design_approved") is not True:
        raise ValueError("development construction requires the reviewed design")
    physics = protocol["physics"]
    expected = {"n": 8, "j1": -1.0, "boundary": "periodic", "basis": "Z",
                "bit0_spin": 1, "site0": "least_significant_bit",
                "energy_unit": "abs(J1)", "gap_reject_at_or_below": 1e-8}
    if physics != expected:
        raise ValueError("physical conventions differ from reviewed v0.1")
    data = protocol["data"]["development"]
    points = data["points"]
    if len(points) != 49 or any(set(point) != {"j2", "h"} for point in points):
        raise ValueError("development requires exactly 49 {j2,h} points")
    ids = [point_id(8, -1.0, point["j2"], point["h"]) for point in points]
    if (len(set(ids)) != 49 or len(data["point_ids"]) != 49
            or set(ids) != set(data["point_ids"])):
        raise ValueError("development coordinates and point IDs disagree")
    coordinates = np.array(sorted((point["j2"], point["h"]) for point in points))
    expected_grid = np.array([(j, h) for j in np.linspace(0, .8, 7)
                              for h in np.linspace(.6, 1.6, 7)])
    if not np.allclose(coordinates, expected_grid, atol=1e-12, rtol=0):
        raise ValueError("only the registered historical development grid is supported")
    corners = {point_id(8, -1, j, h) for j in (0., .8) for h in (.6, 1.6)}
    if len(data["fixed_training_anchor_ids"]) != 4 or set(data["fixed_training_anchor_ids"]) != corners:
        raise ValueError("the four training anchors must be the grid corners")
    split_seed = _seed(data["split_seed"], "split_seed")
    splits = split_points([identity for identity in ids if identity not in corners],
                          split_seed, dict(train=31, validation=7, development_holdout=7))
    splits["train"] = sorted(splits["train"] + list(corners))
    if data["splits"] != splits:
        raise ValueError("explicit split IDs disagree with the anchored split rule")
    banks = {}
    for key, name in (("vae_training_bank", "vae"), ("independent_readout_bank", "readout")):
        bank = data[key]
        banks[name] = {"shots_per_point": _integer(bank["shots_per_point"], "shots", minimum=1),
                       "measurement_seed": _seed(bank["measurement_seed"], "measurement_seed")}
    seeds = [split_seed] + [bank["measurement_seed"] for bank in banks.values()]
    if len(set(seeds)) != 3:
        raise ValueError("measurement banks and split must use distinct seeds")
    by_id = dict(zip(ids, points))
    return {"purpose": "stage4_development_only", "physics": expected,
            "points": [dict(by_id[identity]) for identity in sorted(ids)],
            "point_ids": sorted(ids), "splits": splits, "split_seed": split_seed,
            "banks": banks}


def build_development_banks(protocol, *, on_point=None):
    """Solve each development point once; sample two independent banks.

    Training consumes ``samples`` only. ``readout_samples``, parameters, exact
    probabilities and targets are separate evaluation material. The same index
    partition governs both banks. on_point retains progress before any failure.
    """
    spec = development_spec(protocol)
    solutions, bank_samples = [], {"vae": [], "readout": []}
    for identity, point in zip(spec["point_ids"], spec["points"]):
        if on_point is not None:
            on_point({"point_id": identity, **point, "status": "solving"})
        solution = solve_point(8, -1.0, point["j2"], point["h"], gap_tolerance=1e-8)
        solutions.append(solution)
        for name, bank in spec["banks"].items():
            bank_samples[name].append(sample_point(solution.probabilities,
                                                  bank["shots_per_point"],
                                                  bank["measurement_seed"], identity))
        if on_point is not None:
            on_point({"point_id": identity, **point, "status": "complete", "gap": solution.gap,
                      "residual": solution.residual, "norm_error": solution.norm_error})
    arrays = {"samples": np.stack(bank_samples["vae"]),
              "readout_samples": np.stack(bank_samples["readout"]),
              "point_ids": np.array(spec["point_ids"]),
              "parameters": np.array([[-1., s.j2, s.h] for s in solutions]),
              "probabilities": np.stack([s.probabilities for s in solutions]),
              "targets": np.array([[s.targets[key] for key in TARGET_NAMES] for s in solutions]),
              "energies": np.array([s.energy for s in solutions]),
              "gaps": np.array([s.gap for s in solutions]),
              "residuals": np.array([s.residual for s in solutions]),
              "norm_errors": np.array([s.norm_error for s in solutions])}
    index = {identity: i for i, identity in enumerate(spec["point_ids"])}
    for split in SPLIT_NAMES:
        arrays[split + "_indices"] = np.array([index[i] for i in spec["splits"][split]], dtype=np.int64)
    return arrays, spec


def save_development_banks(protocol_path, output):
    """Persist a new development artifact, retaining numerical/write failures."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"schema_version": 1, "purpose": "stage4_development_only", "status": "running",
                "final_test_created": False, "progress": []}
    write_json(output / "manifest.json", manifest)
    try:
        raw = Path(protocol_path).read_bytes()
        protocol = json.loads(raw)
        (output / "protocol.json").write_bytes(raw)

        def progress(record):
            manifest["progress"].append(record)
            write_json(output / "manifest.json", manifest)

        arrays, spec = build_development_banks(protocol, on_point=progress)
        records = {name: array_record(array) for name, array in sorted(arrays.items())}
        np.savez_compressed(output / "arrays.npz", **arrays)
        root = Path(__file__).resolve().parents[1]
        manifest.update(
            status="complete", development_spec=spec, arrays=records,
            dataset_id=sha256_bytes(json_bytes({"spec": spec, "arrays": records})),
            files_sha256={name: sha256_bytes((output / name).read_bytes())
                          for name in ("arrays.npz", "protocol.json")},
            source_sha256={name: sha256_bytes((root / name).read_bytes()) for name in
                           ("quantum_latent/protocol.py", "quantum_latent/data.py",
                            "quantum_latent/physics.py")},
            environment={"python": platform.python_version(), "numpy": np.__version__})
        write_json(output / "manifest.json", manifest)
        return verify_development_banks(output)
    except BaseException as exc:
        manifest.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        write_json(output / "manifest.json", manifest)
        write_json(output / "failure.json", {"error_type": type(exc).__name__, "error": str(exc)})
        raise


def verify_development_banks(folder):
    """Check artifact integrity, conventions and split coverage; no eigensolve.

    This is not independent certification of the manifest or physical solution.
    A saved source hash records generation provenance, not current-source equality.
    """
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_text())
    if (manifest.get("status") != "complete" or manifest.get("schema_version") != 1
            or manifest.get("purpose") != "stage4_development_only"
            or manifest.get("final_test_created") is not False):
        raise ValueError("not a complete stage4 development artifact")
    if set(manifest["files_sha256"]) != {"arrays.npz", "protocol.json"}:
        raise ValueError("unexpected artifact file list")
    for name, digest in manifest["files_sha256"].items():
        if sha256_bytes((folder / name).read_bytes()) != digest:
            raise ValueError(f"file checksum mismatch: {name}")
    spec = development_spec(json.loads((folder / "protocol.json").read_text()))
    if spec != manifest["development_spec"]:
        raise ValueError("saved development spec disagrees with protocol")
    with np.load(folder / "arrays.npz", allow_pickle=False) as loaded:
        arrays = {name: loaded[name] for name in loaded.files}
    expected = {"samples", "readout_samples", "point_ids", "parameters", "probabilities",
                "targets", "energies", "gaps", "residuals", "norm_errors"}
    expected.update(split + "_indices" for split in SPLIT_NAMES)
    if set(arrays) != expected:
        raise ValueError("unexpected data arrays")
    records = {name: array_record(value) for name, value in sorted(arrays.items())}
    if records != manifest["arrays"] or sha256_bytes(json_bytes({"spec": spec, "arrays": records})) != manifest["dataset_id"]:
        raise ValueError("array content or dataset identity mismatch")
    if arrays["point_ids"].tolist() != spec["point_ids"]:
        raise ValueError("point identity order mismatch")
    for name, bank in (("samples", "vae"), ("readout_samples", "readout")):
        x = arrays[name]
        if (x.shape != (49, spec["banks"][bank]["shots_per_point"], 8)
                or x.dtype != np.uint8 or not np.all((x == 0) | (x == 1))):
            raise ValueError("invalid snapshot shape or values")
    for name, shape in {"parameters": (49, 3), "targets": (49, 3),
                        "probabilities": (49, 256), "energies": (49,), "gaps": (49,),
                        "residuals": (49,), "norm_errors": (49,)}.items():
        if arrays[name].shape != shape or not np.isfinite(arrays[name]).all():
            raise ValueError(f"invalid {name}")
    parameters = np.array([[-1., p["j2"], p["h"]] for p in spec["points"]])
    if not np.array_equal(arrays["parameters"], parameters):
        raise ValueError("parameter order differs from point identities")
    probabilities = arrays["probabilities"]
    if (np.any(probabilities < 0) or not np.allclose(probabilities.sum(1), 1, atol=1e-12, rtol=0)
            or np.any(arrays["gaps"] <= 1e-8)):
        raise ValueError("invalid probability normalization or rejected gap")
    for split in SPLIT_NAMES:
        indices = arrays[split + "_indices"]
        if indices.dtype.kind not in "iu" or indices.ndim != 1 or np.any(indices < 0) or np.any(indices >= 49):
            raise ValueError("invalid split indices")
        if arrays["point_ids"][indices].tolist() != spec["splits"][split]:
            raise ValueError("split does not match registered point groups")
    return {"status": "verified", "purpose": "stage4_development_only",
            "dataset_id": manifest["dataset_id"], "points": 49,
            "splits": {name: len(spec["splits"][name]) for name in SPLIT_NAMES},
            "bank_shapes": {name: list(arrays[name].shape) for name in ("samples", "readout_samples")},
            "minimum_gap": float(arrays["gaps"].min()),
            "maximum_residual": float(arrays["residuals"].max()),
            "final_test_created": False}


def planned_runs(protocol):
    """Return the 30 core + 9 warmup run specifications; start nothing."""
    development_spec(protocol)
    from .experiment import initialize_model, training_seeds

    training = protocol["training"]
    if (training["optimizer"] != "Adam" or training["kl_weight"] != 1
            or training["device"] != "local CPU" or training["threads"] != 1):
        raise ValueError("unsupported training policy")
    expected_rng = {"initialization": "training_seed_id", "batch_order": "training_seed_id + 1000",
                    "posterior_noise": "training_seed_id + 2000", "evaluation": "training_seed_id + 3000"}
    if training["rng"] != expected_rng:
        raise ValueError("RNG descriptions differ from the implemented stream offsets")
    primary = _integer(training["primary_checkpoint_epoch"], "primary epoch", minimum=1)
    budget = _integer(training["budget_check_epoch"], "budget epoch", minimum=1)
    checkpoints = [_integer(value, "checkpoint epoch", minimum=1) for value in training["monitor_checkpoints"]]
    if (checkpoints != sorted(set(checkpoints)) or primary > budget
            or primary not in checkpoints or budget not in checkpoints
            or any(value > budget for value in checkpoints)):
        raise ValueError("checkpoint schedule must save the primary and final budget epochs in order")
    _integer(training["batch_size"], "batch size", minimum=1)
    for key in ("learning_rate", "gradient_clip"):
        if _finite_real(training[key], key) <= 0:
            raise ValueError(f"{key} must be positive")
    model_specs = {}
    for entry in protocol["models"]:
        model_config = {key: entry[key] for key in
                        ("latent_dim", "encoder_width", "decoder_width", "context")}
        model_config["n"] = 8
        if entry["id"] in model_specs:
            raise ValueError("duplicate model ID")
        if initialize_model(model_config, 0).parameter_counts() != entry["parameter_counts"]:
            raise ValueError("model parameter counts differ from design")
        model_specs[entry["id"]] = model_config
    seeds = training["training_seed_ids"]
    if len(set(seeds)) != len(seeds):
        raise ValueError("duplicate training seed")
    run_specs = []

    def append(model_id, seed, variant):
        run_specs.append({"run_id": f"{variant}-{model_id}-seed{seed}",
                          "variant": variant, "model_id": model_id,
                          "model_config": dict(model_specs[model_id]),
                          "training_config": {"learning_rate": training["learning_rate"],
                                              "batch_size": training["batch_size"],
                                              "gradient_clip": training["gradient_clip"],
                                              "beta_schedule": "constant" if variant == "core" else "warmup10",
                                              "validation_every": 10},
                          "seeds": training_seeds(seed),
                          "checkpoint_epochs": list(training["monitor_checkpoints"]),
                          "primary_epoch": training["primary_checkpoint_epoch"],
                          "until_epoch": training["budget_check_epoch"],
                          "final_test_eligible": variant == "core"})
    for model_id in model_specs:
        for seed in seeds:
            append(model_id, seed, "core")
    warmup = protocol["robustness"]["kl_schedule_control"]
    if (warmup["beta"] != "min(1, epoch / 10), epochs counted from 1"
            or warmup["epochs"] != training["budget_check_epoch"]
            or warmup["final_test_evaluation"] is not False):
        raise ValueError("unsupported warmup policy")
    for model_id in warmup["models"]:
        if model_id not in model_specs or model_specs[model_id]["latent_dim"] != 2:
            raise ValueError("warmup requires a registered VAE")
        for seed in warmup["training_seed_ids"]:
            if seed not in seeds:
                raise ValueError("warmup seed outside core seed list")
            append(model_id, seed, "warmup")
    counts = protocol["execution_counts"]
    if (len(model_specs) != counts["unique_core_configs"]
            or sum(r["variant"] == "core" for r in run_specs) != counts["core_training_runs"]
            or sum(r["variant"] == "warmup" for r in run_specs) != counts["additional_warmup_runs"]
            or len(run_specs) != counts["total_candidate_training_runs"]
            or len({r["run_id"] for r in run_specs}) != len(run_specs)):
        raise ValueError("run inventory disagrees with registered execution counts")
    return run_specs
