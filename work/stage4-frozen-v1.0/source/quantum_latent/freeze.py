"""Version the accepted protocol and its source snapshot without starting runs.

The bundle contains source and provenance metadata, never data or model weights.
Checksums establish consistency, not the truth of a supplied acceptance receipt.
"""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import json
from pathlib import Path

from .protocol import (development_spec, json_bytes, planned_runs, sha256_bytes,
                       verify_development_banks, write_json)


SOURCE_ROOT = Path(__file__).resolve().parents[1]
# Explicit rather than a glob: a missing runtime file must fail the freeze.
# Literature discovery and its vendor snapshot are not experiment dependencies.
SOURCE_FILES = (
    "quantum_latent/__init__.py", "quantum_latent/data.py",
    "quantum_latent/physics.py", "quantum_latent/models.py",
    "quantum_latent/training.py", "quantum_latent/experiment.py",
    "quantum_latent/evaluation.py", "quantum_latent/probes.py",
    "quantum_latent/protocol.py", "quantum_latent/freeze.py",
    "tools/build_development_data.py", "tools/build_stage4_data.py",
    "tools/check_stage3.py", "tools/check_stage4c.py",
    "tools/check_stage4d.py", "tools/freeze_protocol.py",
    "requirements-macos.in", "requirements-macos.lock",
)
REQUIRED_CHECKS = {
    "full_budget_runs_complete", "resume_boundary_verified",
    "evaluation_finite_and_recorded", "quadrature_accepted",
    "source_and_data_unchanged",
}


def _source_bytes():
    root = SOURCE_ROOT.resolve()
    content = {}
    for name in SOURCE_FILES:
        path = root / name
        if not path.resolve().is_relative_to(root):
            raise ValueError(f"source path leaves the repository: {name}")
        content[name] = path.read_bytes()
    return content


def source_hashes():
    """Exact file set required in the development-acceptance receipt."""
    return {name: sha256_bytes(raw) for name, raw in _source_bytes().items()}


def _validate_inputs(protocol, receipt, *, protocol_hash, data_manifest,
                     data_manifest_hash, sources):
    gates = protocol.get("approval_and_gates", {})
    if (gates.get("design_approved") is not True
            or gates.get("main_experiments_started") is not False
            or gates.get("protocol_frozen") is not False):
        raise ValueError("freeze requires an approved, unfrozen, pre-experiment draft")
    if protocol.get("version") not in ("0.1", "0.2") or "freeze" in protocol:
        raise ValueError("expected the reviewed draft or its v0.2 numerical revision")
    spec = development_spec(protocol)
    if any(bank["shots_per_point"] != 256 for bank in spec["banks"].values()):
        raise ValueError("freeze requires both registered 256-shot banks")
    if (data_manifest.get("status") != "complete"
            or data_manifest.get("schema_version") != 1
            or data_manifest.get("purpose") != "stage4_development_only"
            or data_manifest.get("final_test_created") is not False
            or data_manifest.get("development_spec") != spec):
        raise ValueError("development-data manifest does not match the reviewed draft")
    dataset_id = sha256_bytes(json_bytes({"spec": spec, "arrays": data_manifest["arrays"]}))
    if data_manifest.get("dataset_id") != dataset_id:
        raise ValueError("development-data identity mismatch")
    if (receipt.get("schema_version") != 1
            or receipt.get("purpose") != "stage4d_development_acceptance"
            or receipt.get("status") != "accepted"
            or receipt.get("final_test_used") is not False
            or receipt.get("main_experiments_started") is not False):
        raise ValueError("freeze requires an accepted pre-experiment 4D receipt")
    checks = receipt.get("checks")
    if (not isinstance(checks, dict) or not REQUIRED_CHECKS <= set(checks)
            or not all(value is True for value in checks.values())):
        raise ValueError("freeze requires all development-acceptance checks to pass")
    expected = {"protocol_sha256": protocol_hash, "dataset_id": dataset_id,
                "data_manifest_sha256": data_manifest_hash, "source_sha256": sources}
    for key, value in expected.items():
        if receipt.get(key) != value:
            raise ValueError(f"acceptance receipt {key} mismatch")
    runs = planned_runs(protocol)
    if (len(runs) != 39 or sum(run["variant"] == "core" for run in runs) != 30
            or sum(run["variant"] == "warmup" for run in runs) != 9):
        raise ValueError("freeze requires the reviewed 30 core and 9 warmup runs")
    return runs


def _frozen_protocol(draft, metadata):
    frozen = copy.deepcopy(draft)
    frozen["version"] = "1.0"
    frozen["status"] = "frozen_before_main_experiments"
    # Retain the adapter schema; this is a versioned instance of that schema.
    frozen["freeze"] = metadata
    frozen["approval_and_gates"]["protocol_frozen"] = True
    frozen["approval_and_gates"]["remaining_before_freeze"] = []
    return frozen


def create_freeze(protocol_path, data_path, acceptance_path, output):
    """Create a new v1.0 bundle from accepted, unchanged inputs.

    Validate the actual development data before copying only its manifest. All
    files already written on failure remain with a failure record. The caller's
    draft, acceptance file and source tree are never modified.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"schema_version": 1, "purpose": "stage4_protocol_freeze",
                "status": "running", "created_utc": datetime.now(timezone.utc).isoformat(),
                "final_test_used": False, "main_experiments_started": False}
    write_json(output / "manifest.json", manifest)
    try:
        raw = Path(protocol_path).read_bytes()
        receipt_raw = Path(acceptance_path).read_bytes()
        data_raw = (Path(data_path) / "manifest.json").read_bytes()
        for name, content in (("draft.json", raw), ("acceptance.json", receipt_raw),
                              ("development-data-manifest.json", data_raw)):
            (output / name).write_bytes(content)
        protocol, receipt, data_manifest = map(json.loads, (raw, receipt_raw, data_raw))
        verified_data = verify_development_banks(data_path)
        if (verified_data["dataset_id"] != data_manifest["dataset_id"]
                or (Path(data_path) / "manifest.json").read_bytes() != data_raw):
            raise ValueError("development manifest changed during validation")
        contents = _source_bytes()
        sources = {name: sha256_bytes(content) for name, content in contents.items()}
        runs = _validate_inputs(protocol, receipt, protocol_hash=sha256_bytes(raw),
                                data_manifest=data_manifest,
                                data_manifest_hash=sha256_bytes(data_raw), sources=sources)
        metadata = {"schema_version": 1, "created_utc": manifest["created_utc"],
                    "original_draft_sha256": sha256_bytes(raw),
                    "acceptance_sha256": sha256_bytes(receipt_raw),
                    "dataset_id": data_manifest["dataset_id"],
                    "data_manifest_sha256": sha256_bytes(data_raw),
                    "source_sha256": sources, "main_experiments_started": False,
                    "final_test_used": False}
        write_json(output / "protocol-v1.0.json", _frozen_protocol(protocol, metadata))
        write_json(output / "planned-runs.json", {"status": "inventory_only_not_started", "runs": runs})
        for name, content in contents.items():
            path = output / "source" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        file_names = ("draft.json", "protocol-v1.0.json", "acceptance.json",
                      "development-data-manifest.json", "planned-runs.json")
        file_names += tuple("source/" + name for name in SOURCE_FILES)
        manifest.update(status="complete", protocol_version="1.0", **{
            key: metadata[key] for key in ("dataset_id", "data_manifest_sha256", "source_sha256")},
            files_sha256={name: sha256_bytes((output / name).read_bytes()) for name in file_names})
        write_json(output / "manifest.json", manifest)
        return verify_freeze(output)
    except BaseException as exc:
        failure = {"error_type": type(exc).__name__, "error": str(exc)}
        manifest.update(status="failed", failure=failure)
        write_json(output / "manifest.json", manifest)
        write_json(output / "failure.json", failure)
        raise


def verify_freeze(output):
    """Check bundle consistency and equality with the current runtime sources.

    The archived data manifest is checked, but this does not re-read the external
    data artifact. Verify that artifact separately before a subsequent run.
    """
    output = Path(output)
    manifest = json.loads((output / "manifest.json").read_text())
    if (manifest.get("schema_version") != 1 or manifest.get("purpose") != "stage4_protocol_freeze"
            or manifest.get("status") != "complete" or manifest.get("protocol_version") != "1.0"
            or manifest.get("final_test_used") is not False
            or manifest.get("main_experiments_started") is not False):
        raise ValueError("not a complete pre-experiment protocol freeze")
    expected = {"draft.json", "protocol-v1.0.json", "acceptance.json",
                "development-data-manifest.json", "planned-runs.json"}
    expected.update("source/" + name for name in SOURCE_FILES)
    if set(manifest["files_sha256"]) != expected:
        raise ValueError("unexpected freeze bundle file inventory")
    for name, digest in manifest["files_sha256"].items():
        if sha256_bytes((output / name).read_bytes()) != digest:
            raise ValueError(f"freeze file checksum mismatch: {name}")
    sources = {name: manifest["files_sha256"]["source/" + name] for name in SOURCE_FILES}
    if sources != manifest["source_sha256"] or sources != source_hashes():
        raise ValueError("current source hash mismatch; do not silently use a changed runtime")
    draft_raw = (output / "draft.json").read_bytes()
    receipt_raw = (output / "acceptance.json").read_bytes()
    data_raw = (output / "development-data-manifest.json").read_bytes()
    draft, receipt, data_manifest = map(json.loads, (draft_raw, receipt_raw, data_raw))
    runs = _validate_inputs(draft, receipt, protocol_hash=sha256_bytes(draft_raw),
                            data_manifest=data_manifest,
                            data_manifest_hash=sha256_bytes(data_raw), sources=sources)
    if (manifest["dataset_id"] != data_manifest["dataset_id"]
            or manifest["data_manifest_sha256"] != sha256_bytes(data_raw)):
        raise ValueError("freeze data provenance mismatch")
    metadata = {"schema_version": 1, "created_utc": manifest["created_utc"],
                "original_draft_sha256": sha256_bytes(draft_raw),
                "acceptance_sha256": sha256_bytes(receipt_raw),
                "dataset_id": data_manifest["dataset_id"],
                "data_manifest_sha256": sha256_bytes(data_raw),
                "source_sha256": sources, "main_experiments_started": False,
                "final_test_used": False}
    frozen = json.loads((output / "protocol-v1.0.json").read_text())
    if frozen != _frozen_protocol(draft, metadata):
        raise ValueError("frozen protocol differs from its accepted draft")
    inventory = json.loads((output / "planned-runs.json").read_text())
    if inventory != {"status": "inventory_only_not_started", "runs": runs}:
        raise ValueError("frozen run inventory differs from the accepted design")
    return {"status": "verified", "purpose": "stage4_protocol_freeze",
            "protocol_version": "1.0", "dataset_id": manifest["dataset_id"],
            "planned_runs": len(runs), "source_files": len(SOURCE_FILES),
            "protocol_sha256": manifest["files_sha256"]["protocol-v1.0.json"],
            "current_source_matches": True, "final_test_used": False,
            "main_experiments_started": False}
