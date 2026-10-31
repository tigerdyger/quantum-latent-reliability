"""Run a bounded, local four-model development check; no final evaluation."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quantum_latent.models import SnapshotModel
from quantum_latent.training import optimization_steps, training_snapshots
from tools.build_development_data import verify_dataset


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                    allow_nan=False) + "\n", encoding="utf-8")


def load_training_data(folder):
    """Integrity checks may read labels; the returned model input contains none."""
    folder = Path(folder)
    verified = verify_dataset(folder)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    config = manifest["metadata"]["canonical_config"]
    expected = [len(config["points"]), config["shots_per_point"], config["n"]]
    if verified["samples_shape"] != expected:
        raise ValueError("samples shape does not match the development configuration")
    with np.load(folder / "arrays.npz", allow_pickle=False) as arrays:
        for split, count in config["split_counts"].items():
            indices = arrays[f"{split}_indices"]
            if indices.ndim != 1 or indices.dtype.kind not in "iu" or len(indices) != count:
                raise ValueError("split indices must be integer vectors matching configuration")
        samples = training_snapshots(arrays)
        point_ids = arrays["point_ids"][arrays["train_indices"]].tolist()
    # Do not copy the historical manifest's training_runs=0 as a live counter.
    provenance = {"dataset_id": verified["dataset_id"], "purpose": "development_only",
                  "manifest_sha256": sha256(folder / "manifest.json"),
                  "arrays_sha256": sha256(folder / "arrays.npz"),
                  "samples_shape": expected, "training_point_ids": point_ids,
                  "training_snapshots": len(samples), "model_input_fields": ["samples"]}
    return samples, provenance


@torch.no_grad()
def model_checks(model, samples, seed):
    model.eval()
    # Each row is a complete bitstring, site 0 is the least significant bit.
    indices = torch.arange(2**model.n, dtype=torch.long)
    bits = ((indices[:, None] >> torch.arange(model.n)) & 1).to(samples.dtype)
    fixed_latents = [samples.new_zeros((1, model.latent_dim))]
    if model.latent_dim:
        fixed_latents.append(samples.new_tensor([[0.7, -0.4]]))
    errors = []
    for z in fixed_latents:
        logp = model.conditional_log_prob(bits, z.expand(len(bits), -1))
        errors.append(float(torch.expm1(torch.logsumexp(logp.double(), dim=0)).abs()))
    if max(errors) > 2e-6:
        raise ValueError("conditional distribution failed normalization")
    generation_rng = torch.Generator().manual_seed(seed)
    generated = model.generate(128, generator=generation_rng)
    repeated = model.generate(128, generator=torch.Generator().manual_seed(seed))
    if not torch.equal(generated, repeated):
        raise ValueError("same-seed generation differs")
    x = samples[:32]
    z = torch.randn((len(x), model.latent_dim), generator=torch.Generator().manual_seed(seed))
    disabled_delta = float((model.decode(x, z, disable_latent=True)
                            - model.decode(x, -z, disable_latent=True)).abs().max())
    if disabled_delta != 0:
        raise ValueError("disabled latent path remains sensitive to z")
    return {"conditional_normalization_absolute_errors": errors,
            "generated_shape": list(generated.shape), "generation_repeat_equal": True,
            "disabled_latent_max_logit_change": disabled_delta}


def run_check(data, output, *, steps=8, seed=2026102701):
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise ValueError("output already exists; use a new directory")
    if type(steps) is not int or not 1 <= steps <= 100:
        raise ValueError("development check steps must be an integer from 1 to 100")
    if type(seed) is not int or not 0 <= seed < 2**63 - 4:
        raise ValueError("seed outside supported range")
    output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    report = {"schema_version": 1, "status": "running",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "purpose": "stage3_development_validation",
              "scope": "Short optimizer and generation checks, not a performance comparison or multi-seed experiment",
              "final_test_used": False, "evaluation_labels_used_in_training": False,
              "config": {"steps_per_model": steps, "batch_size": 64, "learning_rate": 0.002,
                         "beta": 1.0, "gradient_clip": 10.0, "encoder_width": 32,
                         "decoder_width": 32, "vae_latent_dim": 2,
                         "initialization_seed": seed, "batch_order_seed": seed + 1,
                         "posterior_seed": seed + 2, "generation_seed": seed + 3},
              "models": {}}
    write_json(output / "results.json", report)
    old_threads = torch.get_num_threads()
    old_deterministic = torch.are_deterministic_algorithms_enabled()
    old_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        samples, report["data"] = load_training_data(data)
        n = samples.shape[1]
        if not 4 <= n <= 10:
            raise ValueError("stage3 check supports development N=4..10 only")
        report["config"]["n"] = n
        report["environment"] = {"python": platform.python_version(), "numpy": np.__version__,
                                 "torch": torch.__version__, "platform": platform.platform(),
                                 "executable": sys.executable, "device": "cpu", "threads": 1,
                                 "deterministic_algorithms": True}
        report["source_sha256"] = {name: sha256(ROOT / name) for name in (
            "quantum_latent/models.py", "quantum_latent/training.py", "tools/check_stage3.py",
            "tools/build_development_data.py", "quantum_latent/data.py", "quantum_latent/physics.py")}
        for name, context, latent in (("factorized", 0, 2), ("short_prefix", 2, 2),
                                      ("full_prefix", n - 1, 2), ("no_latent_ar", n - 1, 0)):
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                model = SnapshotModel(n=n, latent_dim=latent, encoder_width=32,
                                      decoder_width=32, context=context)
            record = {"status": "running", "context": context, "latent_dim": latent,
                      "parameter_counts": model.parameter_counts(), "history": []}
            report["models"][name] = record
            write_json(output / "results.json", report)

            def record_step(step):
                record["history"].append(step)
                write_json(output / "results.json", report)

            optimization_steps(model, samples, steps=steps, batch_size=64,
                               learning_rate=0.002, seed=seed + 1, on_step=record_step)
            record["checks"] = model_checks(model, samples, seed + 3)
            checkpoint = output / f"{name}.pt"
            torch.save(model.state_dict(), checkpoint)
            with torch.random.fork_rng(devices=[]):
                restored = SnapshotModel(n=n, latent_dim=latent, encoder_width=32,
                                         decoder_width=32, context=context)
            restored.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
            for key, value in model.state_dict().items():
                if not torch.equal(value, restored.state_dict()[key]):
                    raise ValueError("checkpoint state failed exact roundtrip")
            record.update(status="complete", checkpoint_sha256=sha256(checkpoint),
                          checkpoint_roundtrip_equal=True)
            write_json(output / "results.json", report)
        report.update(status="complete", wall_seconds=time.perf_counter() - start,
                      completed_development_model_runs=len(report["models"]))
        write_json(output / "results.json", report)
        return report
    except BaseException as exc:
        report.update(status="failed", wall_seconds=time.perf_counter() - start)
        failure = {"status": "failed", "error_type": type(exc).__name__, "error": str(exc)}
        for record in report["models"].values():
            if record["status"] == "running":
                record.update(failure)
        write_json(output / "failure.json", failure)
        write_json(output / "results.json", report)
        raise
    finally:
        torch.set_num_threads(old_threads)
        torch.use_deterministic_algorithms(old_deterministic, warn_only=old_warn_only)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026102701)
    args = parser.parse_args(argv)
    report = run_check(args.data, args.output, steps=args.steps, seed=args.seed)
    print(json.dumps({"status": report["status"], "output": str(args.output),
                      "development_model_runs": report["completed_development_model_runs"],
                      "steps_per_model": args.steps, "final_test_used": False}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
