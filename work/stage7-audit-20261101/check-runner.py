"""Independent stage-7 runner audit: real artifacts read-only, synthetic I/O fault.

Run from repository root with .venv/bin/python. No training or physical solving.
The only final-bank creation below is a temporary uniform synthetic fixture.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
import zipfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from quantum_latent import final_data
from quantum_latent.physics import PointSolution, TARGET_NAMES, diagonal_observables
from tools import run_stage7


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def obj_hash(obj):
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"),
                     ensure_ascii=False, allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def artifact_identity():
    seal_path = ROOT / "work/stage7-frozen-20261101/seal.json"
    seal = read(seal_path)
    core_path = Path(seal["paths"]["core"])
    core = read(core_path / "results.json")
    protocol = read(Path(seal["paths"]["freeze"]) / "protocol-v1.0.json")
    final_path = ROOT / "data/final-stage7-20261101"
    originals = {str(p): digest(p) for p in final_path.iterdir() if p.is_file()}
    model_ids = {"factorized_w32", "short_w32", "full_w32", "ar_w32",
                 "factorized_w60", "short_w43"}
    seeds = set(range(2026110101, 2026110106))
    runs = seal["planned_runs"]
    assert {(r["model_id"], r["seeds"]["initialization"]) for r in runs} == {
        (m, s) for m in model_ids for s in seeds}
    assert len(runs) == 30
    maps, count = {}, 0
    for run in runs:
        identity = run["run_id"]
        assert run["variant"] == "core" and run["final_test_eligible"] is True
        for epoch in (200, 400):
            path = core_path / "runs" / identity / f"epoch-{epoch:06d}.pt"
            checksum = digest(path)
            old = core["runs"][identity]["evaluations"][str(epoch)]
            assert checksum == seal["checkpoint_sha256"][identity][str(epoch)]
            assert checksum == old["checkpoint_sha256"]
            state = torch.load(path, map_location="cpu", weights_only=True)
            contract = state["contract"]
            assert state["epoch"] == epoch and len(state["history"]) == epoch
            assert contract["model_config"] == run["model_config"]
            assert contract["training_config"] == run["training_config"]
            assert contract["seeds"] == run["seeds"]
            assert contract["data"]["id"] == seal["development_dataset_id"]
            assert contract["model_input_fields"] == ["samples"]
            delta = torch.arange(8)[:, None] - torch.arange(8)[None, :]
            mask = ((delta > 0) & (delta <= run["model_config"]["context"])).float()
            assert torch.equal(state["model_state"]["mask"], mask)
            if run["model_config"]["latent_dim"]:
                maps[f"{identity}/{epoch}"] = obj_hash(old["readout"]["frozen_probe"])
            count += 1
    pca = core["baselines"]["shared"]["pca"]
    maps["pca/transform"] = obj_hash(pca["fitted_pca"])
    maps["pca/probe"] = obj_hash(pca["frozen_probe"])
    for seed in seeds:
        maps[f"random_encoder/{seed}"] = obj_hash(
            core["baselines"]["random_encoder"][str(seed)]["frozen_probe"])
    assert len(maps) == 57 and maps == seal["map_sha256"]
    assert all(digest(ROOT / name) == checksum for name, checksum in seal["source_sha256"].items())
    arrays, manifest = final_data.load_final_bank(protocol, final_path, digest(seal_path))
    receipt = read(final_path / "generation.json")
    assert datetime.fromisoformat(seal["created_at_utc"]) < datetime.fromisoformat(receipt["started_at_utc"])
    assert originals == {str(p): digest(p) for p in final_path.iterdir() if p.is_file()}
    return {"status": "passed", "checkpoint_contracts_and_masks": count, "fitted_maps": len(maps),
            "source_hashes": len(seal["source_sha256"]), "real_final_points_loaded_read_only": len(arrays["point_ids"]),
            "real_final_rejected_points": manifest["rejected_count"],
            "seal_created_at_utc": seal["created_at_utc"], "bank_started_at_utc": receipt["started_at_utc"],
            "original_final_files_unchanged": True}


def interrupted_npz_write():
    protocol = read(ROOT / "work/stage4-frozen-v1.0/protocol-v1.0.json")
    original_save = np.savez_compressed
    saves, previous = [], {}

    def uniform_fixture(n, j1, j2, h, *, gap_tolerance):
        probabilities = np.full(2 ** n, 1 / 2 ** n)
        return PointSolution(n, j1, j2, h, probabilities, -1., 1., 0., 0.,
            dict(zip(TARGET_NAMES, probabilities @ diagonal_observables(n))))

    def save_with_fault(path, **arrays):
        saves.append(len(arrays["point_ids"]))
        if len(saves) == 2:
            # np.savez_compressed itself opens the existing archive in write mode.
            # Simulate a disk error from its real ZIP member write operation.
            with patch.object(zipfile._ZipWriteFile, "write", side_effect=OSError("injected npz disk write failure")):
                return original_save(path, **arrays)
        result = original_save(path, **arrays)
        previous["sha256"] = digest(path)
        with np.load(path, allow_pickle=False) as bank:
            previous["shape"] = list(bank["samples"].shape)
        return result

    with tempfile.TemporaryDirectory(prefix="stage7-independent-synthetic-") as directory:
        output = Path(directory) / "uniform-fixture"
        with patch.object(final_data, "solve_point", side_effect=uniform_fixture) as solver, \
                patch.object(final_data.np, "savez_compressed", side_effect=save_with_fault):
            try:
                final_data.save_final_bank(protocol, output, "a" * 64)
            except OSError as error:
                caught = str(error)
            else:
                raise AssertionError("write fault was not propagated")
        path = output / "partial.npz"
        try:
            with np.load(path, allow_pickle=False) as bank:
                shape_after = list(bank["samples"].shape)
            load_error = None
        except Exception as error:
            shape_after, load_error = None, f"{type(error).__name__}: {error}"
        receipt = read(output / "generation.json")
        assert previous["shape"] == [1, 256, 8]
        assert digest(path) != previous["sha256"] and shape_after is None
        assert receipt["status"] == "failed" and solver.call_count == 2
        return {"status": "confirmed_bug", "location": "quantum_latent/final_data.py:94",
                "fault": caught, "save_row_counts": saves,
                "previous_valid_samples_shape": previous["shape"],
                "previous_valid_archive_overwritten": True, "partial_archive_read_error": load_error,
                "generation_receipt_status": receipt["status"], "solver_calls": solver.call_count,
                "actual_final_run_affected": False,
                "reason_actual_unaffected": "actual generation receipt complete; 36 accepted, 0 rejected; no write failure"}


if __name__ == "__main__":
    evidence = {"created_at_utc": datetime.now(timezone.utc).isoformat(),
                "command": ".venv/bin/python work/stage7-audit-20261101/check-runner.py",
                "scope": "read-only actual checkpoint/map identities; synthetic final-bank disk-write failure",
                "training_run": False, "real_final_data_generated": False,
                "artifact_identity": artifact_identity(), "interrupted_npz_write": interrupted_npz_write()}
    path = Path(__file__).with_name("runner-review.json")
    path.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(evidence, indent=2, ensure_ascii=False))
