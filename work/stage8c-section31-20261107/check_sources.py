"""Read stored protocol/data evidence for report Section 3.1; no data generation."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    require(not output.exists(), "output already exists")
    sources = {}

    def read(path):
        raw = (ROOT / path).read_bytes()
        sources[path] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    protocol = read("work/stage4-frozen-v1.0/protocol-v1.0.json")
    seal = read("work/stage7-frozen-20261101/seal.json")
    generation = read("data/final-stage7-20261101/generation.json")
    require(datetime.fromisoformat(seal["created_at_utc"]) <
            datetime.fromisoformat(generation["started_at_utc"]), "generation precedes seal")
    dev = protocol["data"]["development"]
    require(len({dev["split_seed"], dev["vae_training_bank"]["measurement_seed"],
                 dev["independent_readout_bank"]["measurement_seed"],
                 protocol["data"]["final"]["measurement_seed"]}) == 4,
            "expected distinct split and measurement seeds")
    expected_grid = np.array([(j, h) for j in np.linspace(0, .8, 7)
                             for h in np.linspace(.6, 1.6, 7)])
    expected_final = np.array([((a[0] + b[0]) / 2, (a[1] + c[1]) / 2)
                              for a, b, c in ((expected_grid[i * 7 + j],
                                  expected_grid[(i + 1) * 7 + j],
                                  expected_grid[i * 7 + j + 1])
                                  for i in range(6) for j in range(6))])
    # Explicit snapshot functions from the manuscript, in integer-index order.
    observables = []
    for outcome in range(256):
        spins = [1 - 2 * ((outcome >> i) & 1) for i in range(8)]
        observables.append([sum(spins[i] * spins[(i + k) % 8] for i in range(8)) / 8
                            for k in (1, 2)] + [(sum(spins) / 8) ** 2])
    diagnostics = {}
    point_ids = {}
    for role, folder, count, expected in (
            ("development", "data/development-stage4c-20261031", 49, expected_grid),
            ("final", "data/final-stage7-20261101", 36, expected_final)):
        manifest = read(f"{folder}/manifest.json")
        archive = ROOT / folder / "arrays.npz"
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        expected_digest = (manifest["files_sha256"]["arrays.npz"] if role == "development"
                           else manifest["arrays_sha256"])
        require(digest == expected_digest, f"{role} archive hash mismatch")
        sources[f"{folder}/arrays.npz"] = digest
        with np.load(archive, allow_pickle=False) as stored:
            arrays = {key: stored[key] for key in stored.files}
        require(arrays["samples"].shape == (count, 256, 8), f"{role} snapshot shape")
        require(np.all(np.isin(arrays["samples"], [0, 1])), f"{role} nonbinary samples")
        coords = sorted(map(tuple, arrays["parameters"][:, 1:]))
        require(np.allclose(coords, sorted(map(tuple, expected)), rtol=0, atol=1e-15),
                f"{role} coordinates differ from registered grid")
        point_ids[role] = set(arrays["point_ids"].tolist())
        error = float(np.max(np.abs(arrays["probabilities"] @ observables - arrays["targets"])))
        require(error < 1e-14, f"{role} target definitions disagree")
        require(np.all(arrays["gaps"] > 1e-8), f"{role} gap policy")
        require(np.all(arrays["norm_errors"] <= 1e-12), f"{role} norm policy")
        require(np.all(arrays["residuals"] <= 1e-10 * np.maximum(1, abs(arrays["energies"]))),
                f"{role} residual policy")
        diagnostics[role] = dict(points=count, snapshots_per_point=256,
                                target_max_abs_error=error,
                                min_gap=float(arrays["gaps"].min()),
                                max_residual=float(arrays["residuals"].max()),
                                max_norm_error=float(arrays["norm_errors"].max()))
        if role == "development":
            require(arrays["readout_samples"].shape == (49, 256, 8), "readout bank shape")
            split_sets = []
            for split, size in (("train", 35), ("validation", 7), ("development_holdout", 7)):
                ids = arrays["point_ids"][arrays[f"{split}_indices"]].tolist()
                require(len(ids) == size and ids == dev["splits"][split], f"{split} IDs")
                split_sets.append(set(ids))
            require(len(set.union(*split_sets)) == 49 and sum(map(len, split_sets)) == 49,
                    "splits are not a disjoint partition")
            train_coords = set(map(tuple, arrays["parameters"][arrays["train_indices"], 1:]))
            require({(j, h) for j in (0., .8) for h in (.6, 1.6)} <= train_coords,
                    "training hull does not contain four corners")
        else:
            require(manifest["accepted_points"] == 36 and manifest["rejected_count"] == 0,
                    "final accepted inventory")
    require(not point_ids["development"] & point_ids["final"], "final IDs overlap development")
    result = dict(status="passed", checked_at_utc=datetime.now(timezone.utc).isoformat(),
                  scope="Stored source checks for Section 3.1; no eigensolve, sampling or model evaluation.",
                  diagnostics=diagnostics, source_sha256=sources,
                  anchored_split=[35, 7, 7], development_banks=2,
                  final_inside_training_hull=True, seal_precedes_generation=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps({"status": result["status"], "diagnostics": diagnostics}, indent=2))


if __name__ == "__main__":
    main()
