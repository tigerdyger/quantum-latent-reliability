"""CPU epoch training with explicit samples-only inputs and checked resumption.

This module implements execution, not checkpoint/model selection. Every epoch is
kept in the metric log; the latest checkpoint is an epoch-boundary recovery
point, and registered milestones are retained separately. Resume refuses an
incomplete or inconsistent log instead of silently discarding it. Atomic writes
protect individual files, not a transaction across several files: interruption
between files may therefore require an explicit repair outside this runner.
"""
from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
import hashlib
import json
from numbers import Integral, Real
import os
from pathlib import Path
import platform
import tempfile
import time
import uuid

import numpy as np
import torch

from quantum_latent.models import SnapshotModel


MODEL_FIELDS = {"n", "latent_dim", "encoder_width", "decoder_width", "context"}
TRAINING_DEFAULTS = {"learning_rate": 0.002, "batch_size": 256,
                     "gradient_clip": 10.0, "beta_schedule": "constant",
                     "validation_every": 10}


def _integer(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def training_seeds(seed):
    """Derive separate initialization, batch, posterior and evaluation streams."""
    seed = _integer(seed, "initialization seed", 0)
    if seed >= 2**63 - 3000:
        raise ValueError("seed plus stream offsets must fit in [0, 2**63-1]")
    return {"initialization": seed, "batch": seed + 1000,
            "posterior": seed + 2000, "evaluation": seed + 3000}


def _model_config(config):
    if not isinstance(config, Mapping) or set(config) != MODEL_FIELDS:
        raise ValueError(f"model_config must contain exactly {sorted(MODEL_FIELDS)}")
    return {key: _integer(value, key, 0 if key in ("context", "latent_dim") else 1)
            for key, value in config.items()}


def initialize_model(model_config, init_seed):
    """Initialize without changing caller RNG; equal seeds pair VAE encoders.

    Encoder initialization precedes decoder initialization in SnapshotModel, so
    changing decoder context/width preserves the same encoder tensors. Complete
    decoder pairing applies only when its shapes also agree. Float32 CPU is the
    supported runtime; arbitrary dtype/device changes are not silently accepted.
    """
    config = _model_config(model_config)
    seed = training_seeds(init_seed)["initialization"]
    if torch.get_default_dtype() != torch.float32:
        raise ValueError("initialize_model requires the default torch float32 dtype")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return SnapshotModel(**config)


def _training_config(config):
    if not isinstance(config, Mapping) or set(config) - set(TRAINING_DEFAULTS):
        raise ValueError("unsupported training_config field")
    result = {**TRAINING_DEFAULTS, **config}
    for name in ("batch_size", "validation_every"):
        result[name] = _integer(result[name], name)
    for name in ("learning_rate", "gradient_clip"):
        value = result[name]
        if (isinstance(value, bool) or not isinstance(value, Real)
                or not float("-inf") < value < float("inf") or value <= 0):
            raise ValueError(f"{name} must be finite and positive")
        result[name] = float(value)
    if result["beta_schedule"] not in ("constant", "warmup10"):
        raise ValueError("beta_schedule must be constant or warmup10")
    return result


def beta_at_epoch(epoch, schedule):
    epoch = _integer(epoch, "epoch")
    if schedule == "constant":
        return 1.0
    if schedule == "warmup10":
        return min(1.0, epoch / 10.0)
    raise ValueError("unknown beta schedule")


def _samples(value, n, name):
    if (not isinstance(value, torch.Tensor) or value.ndim != 2 or not len(value)
            or value.shape[1] != n or value.dtype != torch.float32
            or value.device.type != "cpu" or value.requires_grad
            or not torch.isfinite(value).all()
            or not ((value == 0) | (value == 1)).all()):
        raise ValueError(f"{name} must be nonempty binary CPU float32 [snapshots, n] without gradients")
    # Own the input so an unrelated caller mutation cannot change a running job.
    return value.detach().clone().contiguous()


def _json_bytes(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False,
                       indent=2, allow_nan=False) + "\n").encode("utf-8")


def _digest(value):
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def _tensor_descriptor(value):
    return {"shape": list(value.shape), "dtype": str(value.dtype),
            "sha256": hashlib.sha256(value.numpy().tobytes(order="C")).hexdigest()}


def _source_contract(extra):
    root = Path(__file__).resolve().parents[1]
    result = {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
              for name in ("quantum_latent/models.py", "quantum_latent/experiment.py")}
    if extra is None:
        return result
    if not isinstance(extra, Mapping):
        raise ValueError("source_hashes must be a mapping")
    for name, value in extra.items():
        if (not isinstance(name, str) or not name or not isinstance(value, str)
                or len(value) != 64 or any(c not in "0123456789abcdef" for c in value)):
            raise ValueError("source hashes require nonempty names and lowercase SHA-256 hex values")
        if name in result and result[name] != value:
            raise ValueError("provided source hash differs from current implementation")
        result[name] = value
    return result


def _atomic_write(path, writer):
    """Flush a temporary sibling before replacing a single destination file."""
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent,
                                         prefix=f".{path.name}.", delete=False) as handle:
            temporary = Path(handle.name)
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _write_json(path, value):
    _atomic_write(path, lambda handle: handle.write(_json_bytes(value)))


def _save_checkpoint(path, value):
    _atomic_write(path, lambda handle: torch.save(value, handle))


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


@torch.no_grad()
def _validation(model, samples, batch_size, generator):
    model.eval()
    reconstruction, rate = 0.0, 0.0
    for x in samples.split(batch_size):
        rec, kl = model.terms(x, generator=generator)
        reconstruction += float(rec) * len(x)
        rate += float(kl) * len(x)
    result = {"reconstruction_nll_nats_per_snapshot": reconstruction / len(samples),
              "kl_rate_nats_per_snapshot": rate / len(samples)}
    result["negative_elbo_nats_per_snapshot"] = sum(result.values())
    if not all(float("-inf") < value < float("inf") for value in result.values()):
        raise ValueError("nonfinite validation metric")
    return result


def _epoch(model, optimizer, samples, config, epoch, generators):
    model.train()
    beta = beta_at_epoch(epoch, config["beta_schedule"])
    order = torch.randperm(len(samples), generator=generators["batch"])
    sums = {"loss_nats_per_snapshot": 0.0,
            "reconstruction_nll_nats_per_snapshot": 0.0,
            "kl_rate_nats_per_snapshot": 0.0}
    maximum_gradient = 0.0
    batches = 0
    for indices in order.split(config["batch_size"]):
        x = samples[indices]
        optimizer.zero_grad(set_to_none=True)
        reconstruction, rate = model.terms(x, generator=generators["posterior"])
        loss = reconstruction + beta * rate
        if not torch.isfinite(loss):
            raise ValueError(f"nonfinite training loss at epoch {epoch}, batch {batches + 1}")
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip"],
                                                 error_if_nonfinite=True)
        optimizer.step()
        if not all(torch.isfinite(parameter).all() for parameter in model.parameters()):
            raise ValueError(f"nonfinite parameter at epoch {epoch}, batch {batches + 1}")
        for key, value in zip(sums, (loss, reconstruction, rate)):
            sums[key] += float(value.detach()) * len(x)
        maximum_gradient = max(maximum_gradient, float(gradient))
        batches += 1
    return {"epoch": epoch, "beta": beta, "snapshots": len(samples), "batches": batches,
            **{key: value / len(samples) for key, value in sums.items()},
            "maximum_gradient_norm_before_clipping": maximum_gradient}


def train_epochs(samples, validation_samples, *, model_config, training_config, seeds,
                 output_dir, until_epoch, data_id, source_hashes=None, resume=False,
                 checkpoint_epochs=(50, 100, 200, 400)):
    """Train to an absolute epoch, or explicitly resume an identical CPU run.

    Only the two samples tensors enter training/validation. ``data_id`` is opaque
    provenance and cannot alter optimization. Each resume binds both tensor byte
    hashes, the ID, complete configuration, source hashes and runtime versions.
    The caller may add already-verified provenance hashes in ``source_hashes``;
    hashes of this runner and the model implementation are always recomputed.
    No metric selects a checkpoint. Validation always reports the beta=1 negative
    ELBO separately from the potentially warm-up-weighted training objective.

    A successful return means the requested boundary completed, not convergence.
    Exact resumption is tested on CPU with the recorded software; other platforms
    or dependency versions are not promised bitwise equivalence.
    """
    if not isinstance(resume, bool):
        raise ValueError("resume must be explicitly boolean")
    until_epoch = _integer(until_epoch, "until_epoch")
    model_config = _model_config(model_config)
    training_config = _training_config(training_config)
    if not isinstance(seeds, Mapping) or set(seeds) != set(training_seeds(0)):
        raise ValueError("seeds must contain initialization, batch, posterior, evaluation")
    seeds = {key: _integer(value, key, 0) for key, value in seeds.items()}
    if seeds != training_seeds(seeds["initialization"]):
        raise ValueError("seeds must follow the registered +1000/+2000/+3000 offsets")
    if not isinstance(data_id, str) or not data_id.strip():
        raise ValueError("data_id must be a nonempty provenance string")
    checkpoint_epochs = [_integer(value, "checkpoint epoch") for value in checkpoint_epochs]
    if checkpoint_epochs != sorted(set(checkpoint_epochs)):
        raise ValueError("checkpoint epochs must be unique and increasing")
    samples = _samples(samples, model_config["n"], "samples")
    validation_samples = _samples(validation_samples, model_config["n"], "validation_samples")
    environment = {"python": platform.python_version(), "torch": str(torch.__version__),
                   "numpy": np.__version__, "platform": platform.platform(),
                   "device": "cpu", "dtype": "torch.float32", "threads": 1,
                   "deterministic_algorithms": True}
    contract = {"schema_version": 1, "model_config": model_config,
                "training_config": training_config, "seeds": seeds,
                "checkpoint_epochs": checkpoint_epochs,
                "data": {"id": data_id, "training_samples": _tensor_descriptor(samples),
                         "validation_samples": _tensor_descriptor(validation_samples)},
                "source_sha256": _source_contract(source_hashes), "environment": environment,
                "model_input_fields": ["samples"], "validation_input_fields": ["samples"],
                "selection_policy": "fixed_epochs_no_metric_selection"}
    contract_hash = _digest(contract)
    output = Path(output_dir)
    if resume:
        if not output.is_dir() or output.is_symlink():
            raise ValueError("resume requires an existing real run directory")
    else:
        if output.exists() or output.is_symlink():
            raise ValueError("output already exists; use resume=True or a new directory")
        output.mkdir(parents=True, exist_ok=False)
    attempt = output / f"attempt-{uuid.uuid4().hex}.json"
    started = time.perf_counter()
    attempt_record = {"status": "running", "resume": resume, "until_epoch": until_epoch,
                      "started_at_utc": datetime.now(timezone.utc).isoformat(),
                      "requested_contract_sha256": contract_hash, "last_completed_epoch": None}
    _write_json(attempt, attempt_record)
    old_threads = torch.get_num_threads()
    old_deterministic = torch.are_deterministic_algorithms_enabled()
    old_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        with torch.random.fork_rng(devices=[]):
            model = initialize_model(model_config, seeds["initialization"])
            optimizer = torch.optim.Adam(model.parameters(), lr=training_config["learning_rate"])
            generators = {name: torch.Generator().manual_seed(seeds[name])
                          for name in ("batch", "posterior", "evaluation")}
            history, epoch = [], 0
            if resume:
                if _read_json(output / "contract.json") != contract:
                    raise ValueError("resume contract mismatch: configuration, data, source or runtime changed")
                state = torch.load(output / "latest.pt", weights_only=True, map_location="cpu")
                if state["contract_sha256"] != contract_hash or state["contract"] != contract:
                    raise ValueError("checkpoint contract mismatch")
                epoch, history = state["epoch"], state["history"]
                if (not isinstance(epoch, int) or epoch < 0 or len(history) != epoch
                        or [row["epoch"] for row in history] != list(range(1, epoch + 1))
                        or _read_json(output / "history.json") != history):
                    raise ValueError("incomplete or inconsistent epoch log; refusing implicit repair")
                if epoch > until_epoch:
                    raise ValueError("until_epoch precedes the saved checkpoint")
                model.load_state_dict(state["model_state"])
                if not all(torch.isfinite(parameter).all() for parameter in model.parameters()):
                    raise ValueError("checkpoint contains nonfinite model parameters")
                optimizer.load_state_dict(state["optimizer_state"])
                for name, generator in generators.items():
                    generator.set_state(state["rng_states"][name])
                # Milestones must survive: a missing snapshot is not silently recreated.
                for milestone in checkpoint_epochs:
                    if milestone <= epoch and not (output / f"epoch-{milestone:06d}.pt").is_file():
                        raise ValueError("incomplete milestone checkpoint set; refusing implicit repair")
            else:
                _write_json(output / "contract.json", contract)
                _write_json(output / "history.json", [])

            def state_at_boundary():
                return {"schema_version": 1, "contract_sha256": contract_hash,
                        "contract": contract, "epoch": epoch, "model_state": model.state_dict(),
                        "optimizer_state": optimizer.state_dict(), "history": history,
                        "rng_states": {name: generator.get_state()
                                       for name, generator in generators.items()}}

            if not resume:
                _save_checkpoint(output / "latest.pt", state_at_boundary())
            attempt_record["last_completed_epoch"] = epoch
            for current_epoch in range(epoch + 1, until_epoch + 1):
                attempt_record["attempted_epoch"] = current_epoch
                row = _epoch(model, optimizer, samples, training_config, current_epoch, generators)
                if current_epoch % training_config["validation_every"] == 0:
                    row["validation"] = _validation(model, validation_samples,
                                                    training_config["batch_size"],
                                                    generators["evaluation"])
                history.append(row)
                epoch = current_epoch
                state = state_at_boundary()
                # Never overwrite a registered milestone, even during explicit resume.
                if epoch in checkpoint_epochs:
                    milestone_path = output / f"epoch-{epoch:06d}.pt"
                    if milestone_path.exists() or milestone_path.is_symlink():
                        raise ValueError("milestone checkpoint already exists")
                    _save_checkpoint(milestone_path, state)
                _save_checkpoint(output / "latest.pt", state)
                _write_json(output / "history.json", history)
                attempt_record["last_completed_epoch"] = epoch
                _write_json(attempt, attempt_record)
            summary = {"status": "complete", "completed_epoch": epoch,
                       "wall_seconds": time.perf_counter() - started,
                       "contract_sha256": contract_hash,
                       "checkpoint": str((output / "latest.pt").resolve()),
                       "parameter_counts": model.parameter_counts(), "history": history,
                       "model_input_fields": ["samples"], "validation_input_fields": ["samples"],
                       "selection_policy": "fixed_epochs_no_metric_selection"}
            _write_json(output / "summary.json", summary)
            attempt_record.update(status="complete", wall_seconds=time.perf_counter() - started)
            _write_json(attempt, attempt_record)
            return summary
    except BaseException as error:
        attempt_record.update(status="failed", wall_seconds=time.perf_counter() - started,
                              error_type=type(error).__name__, error=str(error))
        _write_json(attempt, attempt_record)
        raise
    finally:
        torch.set_num_threads(old_threads)
        torch.use_deterministic_algorithms(old_deterministic, warn_only=old_warn_only)
