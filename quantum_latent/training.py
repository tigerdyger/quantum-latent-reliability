"""Samples-only, short CPU optimization checks; no experiment selection policy."""
from __future__ import annotations

from collections.abc import Mapping
from numbers import Integral, Real

import numpy as np
import torch


def training_snapshots(arrays: Mapping) -> torch.Tensor:
    """Select whole training points before flattening; access no evaluation labels.

    The caller verifies the saved artifact and its full split partition. Only
    samples and the training point indices are read here. Every selected point
    contributes all its shots, with site 0 still in column 0.
    """
    samples = np.asarray(arrays["samples"])
    indices = np.asarray(arrays["train_indices"])
    if samples.ndim != 3 or any(size < 1 for size in samples.shape):
        raise ValueError("samples must have nonempty shape [points, shots, sites]")
    if samples.dtype != np.uint8 or not np.all((samples == 0) | (samples == 1)):
        raise ValueError("samples must be binary uint8 snapshots")
    if indices.ndim != 1 or not len(indices) or indices.dtype.kind not in "iu":
        raise ValueError("train_indices must be a nonempty integer vector")
    if np.any(indices < 0) or np.any(indices >= len(samples)):
        raise ValueError("training point index outside samples")
    if len(np.unique(indices)) != len(indices):
        raise ValueError("duplicate training point indices")
    selected = samples[indices].reshape(-1, samples.shape[-1]).astype(np.float32)
    return torch.from_numpy(selected)


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def optimization_steps(model, samples: torch.Tensor, *, steps=8, batch_size=64,
                       learning_rate=0.002, seed=2026102701, on_step=None) -> list[dict]:
    """Optimize reconstruction NLL + KL for a few steps, retaining every step.

    This uses beta=1 and no checkpoint selection, validation or test metrics.
    Independent local generators control batch order and posterior noise. The
    optimizer is deliberately local to this development check, not resumable.
    on_step can persist each completed step before a later failure occurs.
    """
    steps = _positive_integer(steps, "steps")
    batch_size = _positive_integer(batch_size, "batch_size")
    if (isinstance(seed, bool) or not isinstance(seed, Integral)
            or not 0 <= seed < 2**63 - 1):
        raise ValueError("seed must be an integer in [0, 2**63-2]")
    if (isinstance(learning_rate, bool) or not isinstance(learning_rate, Real)
            or not np.isfinite(learning_rate) or learning_rate <= 0):
        raise ValueError("learning_rate must be finite and positive")
    if (not isinstance(samples, torch.Tensor) or samples.ndim != 2
            or not len(samples) or samples.shape[1] != model.n
            or samples.device.type != "cpu"):
        raise ValueError("samples must be a nonempty CPU [batch, model.n] tensor")
    if (samples.dtype != next(model.parameters()).dtype or not samples.is_floating_point()
            or not torch.isfinite(samples).all()
            or not ((samples == 0) | (samples == 1)).all()):
        raise ValueError("samples must be finite binary floats matching model dtype")
    if next(model.parameters()).device.type != "cpu":
        raise ValueError("this development optimizer supports CPU models only")
    batch_rng = torch.Generator().manual_seed(int(seed))
    latent_rng = torch.Generator().manual_seed(int(seed) + 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(learning_rate))
    history, order, offset = [], torch.empty(0, dtype=torch.long), 0
    model.train()
    for step in range(1, steps + 1):
        if offset == len(order):
            order = torch.randperm(len(samples), generator=batch_rng)
            offset = 0
        batch = samples[order[offset:offset + batch_size]]
        offset += len(batch)
        optimizer.zero_grad(set_to_none=True)
        reconstruction, kl = model.terms(batch, generator=latent_rng)
        loss = reconstruction + kl
        if not torch.isfinite(loss):
            raise ValueError(f"nonfinite loss at step {step}")
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=10.0, error_if_nonfinite=True)
        optimizer.step()
        if not all(torch.isfinite(parameter).all() for parameter in model.parameters()):
            raise ValueError(f"nonfinite parameter after step {step}")
        history.append({"step": step, "batch_samples": len(batch), "beta": 1.0,
                        "loss_nats_per_snapshot": float(loss.detach()),
                        "reconstruction_nll_nats_per_snapshot": float(reconstruction.detach()),
                        "kl_rate_nats_per_snapshot": float(kl.detach()),
                        "gradient_norm_before_clipping": float(gradient_norm)})
        if on_step is not None:
            on_step(history[-1].copy())
    return history
