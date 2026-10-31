"""Build or verify a local development dataset. No model training or final test."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quantum_latent.data import _validate_config, build_development_data


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest_bytes(value):
    return hashlib.sha256(value).hexdigest()


def array_record(array):
    """Hash shape, little-endian dtype and C-order data, not a ZIP timestamp."""
    array = np.asarray(array)
    if array.dtype.hasobject:
        raise ValueError("object arrays are not permitted")
    dtype = array.dtype.newbyteorder("<")
    canonical = np.ascontiguousarray(array.astype(dtype, copy=False))
    header = {"shape": list(canonical.shape), "dtype": canonical.dtype.str,
              "order": "C"}
    return {**header, "sha256": digest_bytes(json_bytes(header) + b"\n" + canonical.tobytes())}


def dataset_identity(config, records):
    return digest_bytes(json_bytes({"canonical_config": config, "arrays": records}))


def save_dataset(config_path, output):
    config_path, output = Path(config_path), Path(output)
    if output.exists() or output.is_symlink():
        raise ValueError("output already exists; use a new directory")
    config_raw = config_path.read_bytes()
    config = json.loads(config_raw)
    # Configuration errors create no artifact. A valid numerical attempt must
    # be recorded before the eigensolver runs, including rejected ground states.
    canonical_config = _validate_config(config)
    manifest = {
        "schema_version": 1, "purpose": "development_only", "status": "running",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_config_sha256": digest_bytes(config_raw),
        "canonical_config_sha256": digest_bytes(json_bytes(canonical_config)),
        "metadata": {"canonical_config": canonical_config},
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "platform": platform.platform(), "rng": "PCG64"},
        "source_sha256": {
            name: digest_bytes((ROOT / name).read_bytes()) for name in
            ("quantum_latent/physics.py", "quantum_latent/data.py",
             "tools/build_development_data.py")},
        "training_runs": 0, "final_test_created": False,
        "reproducibility": "Array identity includes shape/dtype/data and canonical config. "
            "Exact bytes verified on the recorded environment, not promised across BLAS/platforms.",
    }
    output.mkdir(parents=True, exist_ok=False)
    try:
        (output / "config.json").write_bytes(config_raw)
        (output / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8")
        result = build_development_data(config)
        arrays, metadata = result["arrays"], result["metadata"]
        records = {name: array_record(value) for name, value in sorted(arrays.items())}
        manifest.update(status="complete", metadata=metadata, arrays=records,
                        dataset_id=dataset_identity(canonical_config, records))
        np.savez_compressed(output / "arrays.npz", **arrays)
        manifest["files_sha256"] = {
            name: digest_bytes((output / name).read_bytes())
            for name in ("arrays.npz", "config.json")}
        (output / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8")
        return verify_dataset(output)
    except BaseException as exc:
        # KeyboardInterrupt/SystemExit are also failed attempts. Preserve the
        # evidence and re-raise; this is not a retry or a substituted solution.
        manifest.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        (output / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8")
        (output / "failure.json").write_text(
            json.dumps({"status": "failed", "error_type": type(exc).__name__,
                        "error": str(exc)}, indent=2) + "\n", encoding="utf-8")
        raise


def verify_dataset(folder):
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("schema_version") != 1 or manifest.get("status") != "complete"
            or manifest.get("purpose") != "development_only"):
        raise ValueError("unsupported or incomplete development manifest")
    expected_files = {"arrays.npz", "config.json"}
    if set(manifest["files_sha256"]) != expected_files:
        raise ValueError("unexpected artifact filenames")
    for name, expected in manifest["files_sha256"].items():
        if digest_bytes((folder / name).read_bytes()) != expected:
            raise ValueError(f"file checksum mismatch: {name}")
    if digest_bytes((folder / "config.json").read_bytes()) != manifest["input_config_sha256"]:
        raise ValueError("input configuration checksum mismatch")
    config = manifest["metadata"]["canonical_config"]
    if digest_bytes(json_bytes(config)) != manifest["canonical_config_sha256"]:
        raise ValueError("canonical configuration checksum mismatch")
    with np.load(folder / "arrays.npz", allow_pickle=False) as data:
        records = {name: array_record(data[name]) for name in sorted(data.files)}
        if records != manifest["arrays"]:
            raise ValueError("array shape, dtype or checksum mismatch")
        if dataset_identity(config, records) != manifest["dataset_id"]:
            raise ValueError("dataset identity mismatch")
        samples = data["samples"]
        point_ids = data["point_ids"].tolist()
        if samples.dtype != np.uint8 or not np.all((samples == 0) | (samples == 1)):
            raise ValueError("snapshots must be uint8 binary measurements")
        if len(point_ids) != len(set(point_ids)) or len(point_ids) != len(samples):
            raise ValueError("invalid physical point IDs")
        names = ("train", "validation", "development_holdout")
        splits = {name: data[f"{name}_indices"].tolist() for name in names}
        flat = [index for values in splits.values() for index in values]
        if sorted(flat) != list(range(len(point_ids))):
            raise ValueError("split indices must cover every physical point exactly once")
        return {
            "status": "verified", "purpose": "development_only",
            "dataset_id": manifest["dataset_id"], "samples_shape": list(samples.shape),
            "splits": {name: len(values) for name, values in splits.items()},
            "minimum_gap": float(data["gaps"].min()),
            "maximum_residual": float(data["residuals"].max()),
            "maximum_normalization_error": float(data["norm_errors"].max()),
            "training_runs": 0, "final_test_created": False,
        }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.verify is not None:
            if args.config is not None or args.output is not None:
                raise ValueError("--verify cannot be combined with --config or --output")
            result = verify_dataset(args.verify)
        else:
            if args.config is None or args.output is None:
                raise ValueError("generation requires --config and a new --output directory")
            result = save_dataset(args.config, args.output)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
