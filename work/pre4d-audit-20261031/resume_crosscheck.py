"""Independent synthetic CPU resume audit, not a physical/model-quality experiment."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
import tempfile

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from quantum_latent.experiment import train_epochs, training_seeds


def assert_equal(first, second, path="checkpoint"):
    """Compare every nested field, including all tensors, without tolerances."""
    if type(first) is not type(second):
        raise AssertionError(f"{path}: different types")
    if isinstance(first, torch.Tensor):
        if (first.dtype != second.dtype or first.device != second.device
                or not torch.equal(first, second)):
            raise AssertionError(f"{path}: different tensors")
    elif isinstance(first, dict):
        if first.keys() != second.keys():
            raise AssertionError(f"{path}: different keys")
        for key in first:
            assert_equal(first[key], second[key], f"{path}.{key}")
    elif isinstance(first, (list, tuple)):
        if len(first) != len(second):
            raise AssertionError(f"{path}: different lengths")
        for index, (left, right) in enumerate(zip(first, second)):
            assert_equal(left, right, f"{path}[{index}]")
    elif first != second:
        raise AssertionError(f"{path}: different values")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).with_suffix(".json"))
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("output already exists; choose a new evidence path")
    report = {
        "purpose": "pre4d_independent_synthetic_resume_audit",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "running", "final_test_used": False,
        "physical_data_used": False, "persistent_weights_saved": False,
        "environment": {"python": platform.python_version(),
                        "torch": str(torch.__version__), "device": "cpu"},
        "source_sha256": {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (Path(__file__).resolve(), ROOT / "quantum_latent/models.py",
                         ROOT / "quantum_latent/experiment.py")
        },
        "cases": [],
    }
    try:
        bits = ((torch.arange(8)[:, None] >> torch.arange(3)) & 1).float()
        with tempfile.TemporaryDirectory(prefix="qlr-resume-audit-") as temporary:
            for latent_dim in (0, 2):
                folder = Path(temporary) / str(latent_dim)
                settings = {
                    "model_config": {"n": 3, "latent_dim": latent_dim,
                                     "encoder_width": 4, "decoder_width": 5,
                                     "context": 2},
                    "training_config": {"beta_schedule": "warmup10", "batch_size": 3,
                                        "validation_every": 3},
                    "seeds": training_seeds(83), "data_id": "audit-synthetic-only",
                    "checkpoint_epochs": (5, 10, 12),
                }
                train_epochs(bits, bits[::2], output_dir=folder / "continuous",
                             until_epoch=12, **settings)
                train_epochs(bits, bits[::2], output_dir=folder / "resumed",
                             until_epoch=5, **settings)
                train_epochs(bits, bits[::2], output_dir=folder / "resumed",
                             until_epoch=12, resume=True, **settings)
                checked = []
                for name in ("latest.pt", "epoch-000005.pt", "epoch-000010.pt",
                             "epoch-000012.pt"):
                    first = torch.load(folder / "continuous" / name,
                                       weights_only=True, map_location="cpu")
                    second = torch.load(folder / "resumed" / name,
                                        weights_only=True, map_location="cpu")
                    assert_equal(first, second, name)
                    checked.append(name)
                history = first["history"]
                assert [row["beta"] for row in history] == [min(1.0, e / 10.0)
                                                            for e in range(1, 13)]
                assert all(row["batches"] == 3 for row in history)
                assert [row["epoch"] for row in history if "validation" in row] == [3, 6, 9, 12]
                report["cases"].append({
                    "latent_dim": latent_dim, "training_snapshots": len(bits),
                    "validation_snapshots": len(bits[::2]),
                    "batch_size": 3, "batch_sizes_per_epoch": [3, 3, 2],
                    "continuous_epochs": 12, "resumed_epochs": [5, 7],
                    "beta_schedule": "warmup10", "crosses_beta_one_at_epoch": 10,
                    "validation_epochs": [3, 6, 9, 12],
                    "milestone_epochs": [5, 10, 12],
                    "compared_checkpoints": checked,
                    "all_nested_fields_exactly_equal": True,
                    "model_optimizer_rng_history_checked": True,
                })
        report.update(status="passed", temporary_artifacts_removed=True)
    except BaseException as error:
        report.update(status="failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                          allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "cases": len(report["cases"]),
                      "output": str(args.output.resolve())}, indent=2))


if __name__ == "__main__":
    main()
