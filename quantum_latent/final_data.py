"""Registered final-point bank, separate from every development-data adapter.

The stage-7 runner verifies its pre-test seal before calling this module. Only
the gap-policy exception skips a point; other failures stop generation and
retain the receipt and any partial arrays. No replacement point is introduced.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re

import numpy as np

from .data import point_id, sample_point
from .physics import DegenerateGroundStateError, TARGET_NAMES, diagonal_observables, solve_point
from .protocol import array_record, development_spec, json_bytes, sha256_bytes, write_json


def final_spec(protocol):
    """Read exact registered floats; never regenerate coordinates by rounding."""
    development = development_spec(protocol)
    if (protocol.get("version") != "1.0"
            or protocol["approval_and_gates"].get("protocol_frozen") is not True):
        raise ValueError("final bank requires frozen protocol v1.0")
    final = protocol["data"]["final"]
    if (final.get("generation_stage") != 7 or final.get("generated") is not False
            or final.get("shots_per_point") != 256
            or final.get("measurement_seed") != 2026110901):
        raise ValueError("final bank differs from the registered stage/seed/budget")
    points = final["points"]
    if len(points) != 36 or any(set(p) != {"j2", "h"} for p in points):
        raise ValueError("expected the 36 registered final coordinates")
    by_id = {point_id(8, -1., p["j2"], p["h"]): dict(p) for p in points}
    if len(by_id) != 36 or set(by_id) & set(development["point_ids"]):
        raise ValueError("final points must be distinct from all development points")
    ids = sorted(by_id)
    return {"physics": development["physics"], "role": final["role"],
            "points": [by_id[i] for i in ids], "point_ids": ids,
            "shots_per_point": final["shots_per_point"],
            "measurement_seed": final["measurement_seed"],
            "rejection_policy": final["excluded_if_gap_policy_fails"]}


def _seal_hash(value):
    if not isinstance(value, str) or re.fullmatch(r"[a-f0-9]{64}", value) is None:
        raise ValueError("a verified stage-7 seal SHA256 is required")


def _arrays(ids, solutions, samples):
    return {"samples": np.stack(samples), "point_ids": np.array(ids),
            "parameters": np.array([[s.j1, s.j2, s.h] for s in solutions]),
            "probabilities": np.stack([s.probabilities for s in solutions]),
            "targets": np.array([[s.targets[k] for k in TARGET_NAMES] for s in solutions]),
            "energies": np.array([s.energy for s in solutions]),
            "gaps": np.array([s.gap for s in solutions]),
            "residuals": np.array([s.residual for s in solutions]),
            "norm_errors": np.array([s.norm_error for s in solutions])}


def save_final_bank(protocol, output, seal_sha256):
    """Generate once in a new folder after the caller verifies the final seal."""
    _seal_hash(seal_sha256)
    spec = final_spec(protocol)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    receipt = {"schema": "stage7_final_generation_v1", "status": "running",
               "seal_sha256": seal_sha256, "final_test_created": True,
               "started_at_utc": datetime.now(timezone.utc).isoformat(), "points": []}
    write_json(output / "generation.json", receipt)
    ids, solutions, samples, rejected = [], [], [], []
    try:
        for identity, point in zip(spec["point_ids"], spec["points"]):
            item = {"point_id": identity, **point, "status": "solving"}
            receipt["points"].append(item)
            write_json(output / "generation.json", receipt)
            try:
                solution = solve_point(8, -1., point["j2"], point["h"],
                                       gap_tolerance=spec["physics"]["gap_reject_at_or_below"])
            except DegenerateGroundStateError as exc:
                item.update(status="rejected_gap", reason=str(exc))
                rejected.append(dict(item))
                write_json(output / "generation.json", receipt)
                continue
            drawn = sample_point(solution.probabilities, spec["shots_per_point"],
                                 spec["measurement_seed"], identity)
            ids.append(identity)
            solutions.append(solution)
            samples.append(drawn)
            item.update(status="accepted", gap=solution.gap, residual=solution.residual,
                        norm_error=solution.norm_error)
            # Replace only a fully written ZIP, preserving the previous partial on failure.
            temporary = output / "partial.npz.tmp"
            with temporary.open("wb") as stream:
                np.savez_compressed(stream, **_arrays(ids, solutions, samples))
            temporary.replace(output / "partial.npz")
            write_json(output / "generation.json", receipt)
        if not ids:
            raise ValueError("all registered final points were rejected by the gap policy")
        arrays = _arrays(ids, solutions, samples)
        (output / "partial.npz").replace(output / "arrays.npz")
        receipt.update(status="complete", accepted_points=len(ids), rejected_points=len(rejected))
        write_json(output / "generation.json", receipt)
        manifest = {"schema": "stage7_final_bank_v1", "purpose": "final_evaluation_only",
                    "status": "complete", "seal_sha256": seal_sha256,
                    "spec": spec, "physics": spec["physics"], "role": spec["role"],
                    "registered_point_ids": spec["point_ids"], "accepted_point_ids": ids,
                    "rejected_points": rejected, "registered_points": len(spec["point_ids"]),
                    "accepted_points": len(ids), "rejected_count": len(rejected),
                    "shots_per_point": spec["shots_per_point"],
                    "measurement_seed": spec["measurement_seed"],
                    "target_names": list(TARGET_NAMES),
                    "model_input": "samples only; parameters, probabilities and targets are evaluation material",
                    "arrays": {k: array_record(v) for k, v in sorted(arrays.items())},
                    "arrays_sha256": sha256_bytes((output / "arrays.npz").read_bytes()),
                    "generation_sha256": sha256_bytes((output / "generation.json").read_bytes())}
        write_json(output / "manifest.json", manifest)
        return load_final_bank(protocol, output, seal_sha256)
    except BaseException as exc:
        if receipt["points"] and receipt["points"][-1]["status"] == "solving":
            receipt["points"][-1].update(status="failed", reason=f"{type(exc).__name__}: {exc}")
        receipt.update(status="failed", failure=f"{type(exc).__name__}: {exc}")
        write_json(output / "generation.json", receipt)
        raise


def load_final_bank(protocol, output, seal_sha256):
    """Check the exact bank, policy receipts, numerical arrays and sampling stream."""
    _seal_hash(seal_sha256)
    spec, output = final_spec(protocol), Path(output)
    manifest = json.loads((output / "manifest.json").read_text())
    receipt = json.loads((output / "generation.json").read_text())
    expected = {"schema": "stage7_final_bank_v1", "purpose": "final_evaluation_only",
                "status": "complete", "seal_sha256": seal_sha256, "spec": spec,
                "physics": spec["physics"], "role": spec["role"],
                "registered_point_ids": spec["point_ids"], "registered_points": 36,
                "shots_per_point": 256, "measurement_seed": 2026110901,
                "target_names": list(TARGET_NAMES)}
    if any(manifest.get(k) != v for k, v in expected.items()):
        raise ValueError("final bank manifest does not match the frozen registration/seal")
    for filename, key in (("arrays.npz", "arrays_sha256"), ("generation.json", "generation_sha256")):
        if sha256_bytes((output / filename).read_bytes()) != manifest.get(key):
            raise ValueError(f"final bank hash mismatch: {filename}")
    records = receipt.get("points", [])
    if (receipt.get("status") != "complete" or receipt.get("seal_sha256") != seal_sha256
            or [p.get("point_id") for p in records] != spec["point_ids"]):
        raise ValueError("generation receipt is incomplete or has reordered/substituted points")
    for item, point in zip(records, spec["points"]):
        if any(item.get(k) != v for k, v in point.items()) or item.get("status") not in ("accepted", "rejected_gap"):
            raise ValueError("generation point coordinates or outcome differ from registration")
    accepted = [p["point_id"] for p in records if p["status"] == "accepted"]
    rejected = [p for p in records if p["status"] == "rejected_gap"]
    if (not accepted or any(not p.get("reason") for p in rejected)
            or manifest.get("accepted_point_ids") != accepted
            or manifest.get("rejected_points") != rejected
            or manifest.get("accepted_points") != len(accepted)
            or manifest.get("rejected_count") != len(rejected)
            or receipt.get("accepted_points") != len(accepted)
            or receipt.get("rejected_points") != len(rejected)):
        raise ValueError("accepted/rejected inventory disagrees with generation receipt")
    with np.load(output / "arrays.npz", allow_pickle=False) as bank:
        arrays = {k: bank[k] for k in bank.files}
    count = len(accepted)
    shapes = {"samples": (count, 256, 8), "point_ids": (count,), "parameters": (count, 3),
              "probabilities": (count, 256), "targets": (count, 3),
              **{k: (count,) for k in ("energies", "gaps", "residuals", "norm_errors")}}
    if set(arrays) != set(shapes) or any(arrays[k].shape != s for k, s in shapes.items()):
        raise ValueError("final bank array inventory or shape mismatch")
    if {k: array_record(v) for k, v in sorted(arrays.items())} != manifest.get("arrays"):
        raise ValueError("final bank per-array hashes differ")
    if arrays["point_ids"].tolist() != accepted:
        raise ValueError("final bank point order differs from accepted policy subset")
    for k, v in arrays.items():
        if k != "point_ids" and (v.dtype.kind not in "iuf" or not np.isfinite(v).all()):
            raise ValueError(f"non-finite or nonnumeric final array: {k}")
    samples, probabilities = arrays["samples"], arrays["probabilities"]
    if (samples.dtype != np.uint8 or not np.isin(samples, (0, 1)).all()
            or np.any(probabilities < 0)
            or not np.allclose(probabilities.sum(1), 1., atol=1e-12, rtol=0)
            or not np.allclose(arrays["targets"], probabilities @ diagonal_observables(8), atol=1e-12, rtol=0)
            or np.any(arrays["gaps"] <= spec["physics"]["gap_reject_at_or_below"])
            or np.any(arrays["residuals"] < 0) or np.any(arrays["norm_errors"] < 0)
            or np.any(arrays["norm_errors"] > 1e-12)
            or np.any(arrays["residuals"] > 1e-10 * np.maximum(1., abs(arrays["energies"])))):
        raise ValueError("final arrays fail binary/probability/observable/numerical checks")
    by_id = dict(zip(spec["point_ids"], spec["points"]))
    accepted_records = [p for p in records if p["status"] == "accepted"]
    for i, identity in enumerate(accepted):
        p = by_id[identity]
        if arrays["parameters"][i].tolist() != [-1., p["j2"], p["h"]]:
            raise ValueError("final parameter rows do not match point identities")
        if any(arrays[key][i] != accepted_records[i][name] for key, name in
               (("gaps", "gap"), ("residuals", "residual"), ("norm_errors", "norm_error"))):
            raise ValueError("stored diagnostics disagree with per-point receipts")
        expected_samples = sample_point(probabilities[i], 256, 2026110901, identity)
        if not np.array_equal(samples[i], expected_samples):
            raise ValueError("final snapshots differ from the registered measurement stream")
    return arrays, manifest
