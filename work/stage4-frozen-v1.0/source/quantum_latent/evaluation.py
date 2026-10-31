"""Frozen-rule distribution and latent-dependence diagnostics.

These routines do not fit a model or choose checkpoints. ``samples`` must be
the readout bank for exactly one split, with physical points retained on axis
0. The caller is responsible for split provenance; no labels/parameters enter
the dependence interface. Quadrature integrates the standard-normal *prior*,
not the input-dependent posterior, and never renormalizes its result.
"""
from __future__ import annotations

from contextlib import contextmanager
from numbers import Integral, Real

import numpy as np
from scipy.special import roots_hermitenorm
import torch
from torch.nn import functional as F

from .models import SnapshotModel
from .physics import TARGET_NAMES, basis_bits, diagonal_observables


def _integer(value, name: str, minimum: int = 1, maximum: int | None = None) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    value = int(value)
    if value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"{name} is outside the supported range")
    return value


def _tolerance(value, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite nonnegative number")
    value = float(value)
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite nonnegative number")
    return value


def _validate_model(model: SnapshotModel, disable_latent: bool) -> None:
    if not isinstance(model, SnapshotModel):
        raise ValueError("model must be a SnapshotModel")
    _integer(model.n, "model.n", 4, 10)
    if model.latent_dim not in (0, 2):
        raise ValueError("evaluation supports latent_dim=0 or the prescribed 2D latent")
    if not isinstance(disable_latent, bool):
        raise ValueError("disable_latent must be a bool")


@contextmanager
def _evaluation_mode(model):
    # Restore every flag, including a caller's deliberately mixed train/eval
    # submodules. Do not cast or copy model parameters, buffers or gradients.
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with torch.no_grad():
            yield
    finally:
        for module, training in modes:
            module.training = training


def _gauss_hermite_2d(order: int) -> tuple[np.ndarray, np.ndarray]:
    """Return standard-normal nodes [order**2, 2] and log weights.

    SciPy's probabilists' Hermite rule integrates exp(-z**2/2), so the nodes
    already have the standard-normal coordinate and the 2D weight is
    w_i*w_j/(2*pi). Keep float64 log weights even for a float32 decoder. At
    high orders some extreme-tail weights underflow to zero; their log weight
    is -inf, not a positive floor. The model distribution is never rescaled.
    """
    order = _integer(order, "order", 1, 512)
    nodes, weights = roots_hermitenorm(order)
    if (nodes.shape != (order,) or weights.shape != (order,)
            or not np.all(np.isfinite(nodes)) or not np.all(np.isfinite(weights))
            or np.any(weights < 0) or not np.any(weights > 0)):
        raise FloatingPointError("invalid Gauss-Hermite nodes or weights")
    with np.errstate(over="ignore"):
        total_weight = weights.sum()
    if not np.isclose(total_weight, np.sqrt(2 * np.pi), atol=0, rtol=2e-12):
        raise FloatingPointError("Gauss-Hermite weights have invalid total mass")
    first, second = np.meshgrid(nodes, nodes, indexing="ij")
    locations = np.column_stack((first.ravel(), second.ravel()))
    with np.errstate(divide="ignore"):
        log_weights_1d = np.log(weights)
    log_weights = (log_weights_1d[:, None] + log_weights_1d[None, :]
                   - np.log(2 * np.pi)).ravel()
    return locations, log_weights


def marginal_distribution(model: SnapshotModel, *, order: int = 40,
                          chunk_size: int = 4096,
                          disable_latent: bool = False) -> np.ndarray:
    """Return float64 log Q(x), shape [2**n], in site-0-LSB basis order.

    AR or a disabled latent uses a single exact conditional evaluation. For
    a 2D VAE the full prior quadrature is evaluated in batches of at most
    ``chunk_size`` (snapshot, latent) pairs, never all order**2 * 2**n pairs.
    Decoder arithmetic retains the model's dtype/device; weighted summation
    is in float64 log space. Normalization is checked by the caller, not fixed.
    """
    _validate_model(model, disable_latent)
    order = _integer(order, "order", 1, 512)
    chunk_size = _integer(chunk_size, "chunk_size")
    bits = basis_bits(model.n)
    states = len(bits)
    dtype, device = model.w1.dtype, model.w1.device
    with _evaluation_mode(model):
        if model.latent_dim == 0 or disable_latent:
            result = np.empty(states, dtype=np.float64)
            for start in range(0, states, chunk_size):
                x = torch.as_tensor(bits[start:start + chunk_size], dtype=dtype, device=device)
                z = x.new_zeros((len(x), model.latent_dim))
                output = model.conditional_log_prob(x, z, disable_latent=disable_latent)
                result[start:start + len(x)] = output.detach().cpu().double().numpy()
        else:
            nodes, log_weights = _gauss_hermite_2d(order)
            state_chunk = min(states, chunk_size)
            node_chunk = max(1, chunk_size // state_chunk)
            result = np.full(states, -np.inf, dtype=np.float64)
            for state_start in range(0, states, state_chunk):
                block = bits[state_start:state_start + state_chunk]
                for node_start in range(0, len(nodes), node_chunk):
                    z_block = nodes[node_start:node_start + node_chunk]
                    x = torch.as_tensor(np.tile(block, (len(z_block), 1)), dtype=dtype, device=device)
                    z = torch.as_tensor(np.repeat(z_block, len(block), axis=0), dtype=dtype, device=device)
                    output = model.conditional_log_prob(x, z)
                    conditional = output.detach().cpu().double().numpy().reshape(len(z_block), len(block))
                    if not np.all(np.isfinite(conditional)):
                        raise FloatingPointError("decoder returned non-finite log probabilities")
                    weighted = conditional + log_weights[node_start:node_start + len(z_block), None]
                    block_sum = np.logaddexp.reduce(weighted, axis=0)
                    target = slice(state_start, state_start + len(block))
                    result[target] = np.logaddexp(result[target], block_sum)
    if not np.all(np.isfinite(result)):
        raise FloatingPointError("decoder/quadrature returned non-finite log probabilities")
    return result


def _real_array(value, name: str) -> np.ndarray:
    """Reject lossy/non-numeric input coercions before converting precision."""
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a real numeric array") from exc
    if raw.dtype.kind not in "biuf":
        raise ValueError(f"{name} must be a real numeric array")
    with np.errstate(over="ignore", invalid="ignore"):
        return raw.astype(np.float64, copy=False)


def _target_distribution(exact_probabilities) -> tuple[np.ndarray, int]:
    probabilities = _real_array(exact_probabilities, "exact_probabilities")
    if probabilities.ndim not in (1, 2) or 0 in probabilities.shape:
        raise ValueError("exact_probabilities must be a nonempty vector or point-by-state array")
    if not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0):
        raise ValueError("exact_probabilities must be finite and nonnegative")
    if not np.all(np.abs(probabilities.sum(axis=-1) - 1.0) <= 1e-10):
        raise ValueError("each exact probability vector must sum to 1 within 1e-10")
    count = 1 if probabilities.ndim == 1 else len(probabilities)
    target = probabilities if probabilities.ndim == 1 else probabilities.mean(axis=0)
    return target, count


def distribution_metrics(exact_probabilities, log_q, *,
                         normalization_tolerance: float = 2e-5) -> dict:
    """Score exact p (or an equal-point mixture) against unmodified log Q.

    A failed normalization check is returned explicitly, without rescaling Q
    or clipping KL. Zero Q on positive p has infinite KL, without a floor.
    Returned expectations follow the physical C1/C2/m2 definitions.
    """
    tolerance = _tolerance(normalization_tolerance, "normalization_tolerance")
    p, points = _target_distribution(exact_probabilities)
    log_q = _real_array(log_q, "log_q")
    if log_q.shape != p.shape or np.any(np.isnan(log_q)) or np.any(np.isposinf(log_q)):
        raise ValueError("log_q must match p and contain finite values or negative infinity")
    n = int(np.log2(len(p)))
    if not 4 <= n <= 10 or 2**n != len(p):
        raise ValueError("state count must be 2**n for 4 <= n <= 10")
    with np.errstate(over="ignore"):
        q = np.exp(log_q)
    if not np.all(np.isfinite(q)):
        raise ValueError("log_q exponentiation overflowed")
    supported = p > 0
    kl = float(np.sum(p[supported] * (np.log(p[supported]) - log_q[supported])))
    normalization_error = float(abs(q.sum() - 1.0))
    observables = diagonal_observables(n)
    exact_targets = p @ observables
    model_targets = q @ observables
    return {
        "kl_p_q": kl,
        "total_variation": float(0.5 * np.abs(p - q).sum()),
        "normalization_error": normalization_error,
        "normalization_ok": normalization_error <= tolerance,
        "normalization_tolerance": tolerance,
        "target_point_count": points,
        "targets_exact": dict(zip(TARGET_NAMES, map(float, exact_targets))),
        "targets_model": dict(zip(TARGET_NAMES, map(float, model_targets))),
        "targets_absolute_error": dict(zip(TARGET_NAMES, map(float, np.abs(exact_targets - model_targets)))),
    }


def converged_marginal(model: SnapshotModel, exact_probabilities, *,
                       orders=(40, 64, 96, 128, 192, 256, 384, 512), kl_tolerance: float = 1e-4,
                       tv_tolerance: float = 1e-4,
                       normalization_tolerance: float = 2e-5,
                       chunk_size: int = 4096,
                       disable_latent: bool = False) -> dict:
    """Apply the predeclared two-consecutive-comparison stopping rule.

    ``history`` preserves each attempted order's metrics and adjacent-order
    comparison. A failed or unresolved integral has no selected distribution
    (``log_probabilities=None``); the last approximation remains available as
    ``last_log_probabilities`` for diagnosis. Passing is empirical numerical
    stability, not a rigorous quadrature error bound or a model-quality test.
    """
    _validate_model(model, disable_latent)
    kl_tolerance = _tolerance(kl_tolerance, "kl_tolerance")
    tv_tolerance = _tolerance(tv_tolerance, "tv_tolerance")
    normalization_tolerance = _tolerance(normalization_tolerance, "normalization_tolerance")
    chunk_size = _integer(chunk_size, "chunk_size")
    orders = tuple(_integer(order, "order", 1, 512) for order in orders)
    if not orders or any(a >= b for a, b in zip(orders, orders[1:])):
        raise ValueError("orders must be a nonempty strictly increasing sequence")
    p, _ = _target_distribution(exact_probabilities)
    if len(p) != 2**model.n:
        raise ValueError("exact probability state count does not match model.n")
    exact = model.latent_dim == 0 or disable_latent
    history, previous, previous_kl, consecutive = [], None, None, 0
    for order in ((orders[0],) if exact else orders):
        current = marginal_distribution(model, order=order, chunk_size=chunk_size,
                                        disable_latent=disable_latent)
        metrics = distribution_metrics(exact_probabilities, current,
                                       normalization_tolerance=normalization_tolerance)
        comparison = None
        if previous is not None:
            kl_change = (float(abs(metrics["kl_p_q"] - previous_kl))
                         if np.isfinite(metrics["kl_p_q"]) and np.isfinite(previous_kl)
                         else float("inf"))
            tv_change = float(0.5 * np.abs(np.exp(current) - np.exp(previous)).sum())
            passed = bool(np.isfinite(kl_change) and kl_change <= kl_tolerance
                          and tv_change <= tv_tolerance)
            consecutive = consecutive + 1 if passed else 0
            comparison = {"kl_absolute_change": kl_change,
                          "q_total_variation": tv_change, "passed": passed}
        history.append({"order": None if exact else order, "metrics": metrics,
                        "comparison": comparison, "consecutive_passes": consecutive})
        if not metrics["normalization_ok"]:
            return {"status": "normalization_failed", "converged": False,
                    "selected_order": None, "log_probabilities": None,
                    "last_log_probabilities": current, "history": history}
        if exact or consecutive >= 2:
            return {"status": "exact" if exact else "empirically_converged", "converged": True,
                    "selected_order": None if exact else order, "log_probabilities": current,
                    "last_log_probabilities": current, "history": history}
        previous, previous_kl = current, metrics["kl_p_q"]
    return {"status": "unresolved_integral", "converged": False,
            "selected_order": None, "log_probabilities": None,
            "last_log_probabilities": current, "history": history}


def derangement_indices(size: int, rng: np.random.Generator) -> np.ndarray:
    """Bijective donors without self-donors, using the frozen cyclic rule.

    This samples a random-order cycle shift, not the uniform distribution over
    every possible derangement. Crucially donor[order] is assigned the shifted
    order; simply returning a shifted random order can leave fixed points.
    """
    size = _integer(size, "size", 2)
    if not isinstance(rng, np.random.Generator):
        raise ValueError("rng must be an explicit numpy.random.Generator")
    order = rng.permutation(size)
    offset = int(rng.integers(1, size))
    donors = np.empty(size, dtype=np.int64)
    donors[order] = np.roll(order, -offset)
    return donors


def _conditional_arrays(model, x, z, chunk_size, disable_latent):
    nll, probabilities = [], []
    for start in range(0, len(x), chunk_size):
        batch = x[start:start + chunk_size]
        logits = model.decode(batch, z[start:start + chunk_size], disable_latent=disable_latent)
        if not bool(torch.isfinite(logits).all()):
            raise FloatingPointError("decoder returned non-finite logits")
        batch_nll = F.binary_cross_entropy_with_logits(logits, batch, reduction="none").sum(-1)
        batch_probabilities = logits.sigmoid()
        if not bool(torch.isfinite(batch_nll).all() & torch.isfinite(batch_probabilities).all()):
            raise FloatingPointError("conditional NLL or probabilities became non-finite")
        nll.append(batch_nll)
        probabilities.append(batch_probabilities)
    return (torch.cat(nll).cpu().double().numpy(),
            torch.cat(probabilities).cpu().double().numpy())


def _mc_summary(values: np.ndarray) -> dict:
    """values has axes [repeat, point]; every point receives equal weight."""
    point_means = values.mean(axis=0)
    repeat_means = values.mean(axis=1)
    return {
        "mean": float(repeat_means.mean()),
        "per_point_mean": point_means.tolist(),
        "mc_std": float(repeat_means.std(ddof=1)) if len(values) > 1 else None,
        "per_point_mc_std": values.std(axis=0, ddof=1).tolist() if len(values) > 1 else None,
    }


def latent_dependence(model: SnapshotModel, samples, *, seed: int,
                      mc_repeats: int = 20, chunk_size: int = 4096,
                      disable_latent: bool = False) -> dict:
    """Measure signed latent shuffling effects on one split's readout bank.

    Input is binary [points, shots, sites], with >=2 shots per point. Original
    and shuffled predictions always retain the recipient's true prefix. One
    complete posterior latent vector is drawn per row and fixed across sites.
    Pooled and within-point permutations use separate local streams; neither
    can draw from data outside this input. No physical labels choose donors.

    The JSON-safe result retains per-repeat, per-point values and equal-point
    aggregates. MC sample SD describes posterior/permutation variation, not
    independent training seeds. ``rate`` is posterior-to-prior KL, not MI, and
    remains present when the decoder's latent input is disabled.
    """
    _validate_model(model, disable_latent)
    seed = _integer(seed, "seed", 0, 2**63 - 1)
    mc_repeats = _integer(mc_repeats, "mc_repeats")
    chunk_size = _integer(chunk_size, "chunk_size")
    if not isinstance(samples, (np.ndarray, torch.Tensor)):
        raise ValueError("samples must be a numpy array or torch tensor, not a metadata bundle")
    if samples.ndim != 3 or samples.shape[0] < 1 or samples.shape[1] < 2 or samples.shape[2] != model.n:
        raise ValueError("samples must have shape [points>=1, shots>=2, model.n]")
    # Check the original values before a float32 cast could round malformed
    # near-binary values (e.g. 1 + 1e-12) onto 1 and silently accept them.
    if isinstance(samples, torch.Tensor):
        valid = (not samples.is_complex()
                 and bool(torch.isfinite(samples).all() & ((samples == 0) | (samples == 1)).all()))
    else:
        valid = (samples.dtype.kind in "biuf" and np.all(np.isfinite(samples))
                 and np.all((samples == 0) | (samples == 1)))
    if not valid:
        raise ValueError("samples must contain only binary values 0 and 1")
    x = torch.as_tensor(samples, dtype=model.w1.dtype, device=model.w1.device).reshape(-1, model.n)
    points, shots, _ = samples.shape
    posterior_rng = torch.Generator(device=model.w1.device).manual_seed(seed)
    pooled_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    point_rng = np.random.default_rng(np.random.SeedSequence([seed, 2]))
    records = []
    with _evaluation_mode(model):
        encoded = [model.encode(x[start:start + chunk_size]) for start in range(0, len(x), chunk_size)]
        means = torch.cat([item[0] for item in encoded])
        logvars = torch.cat([item[1] for item in encoded])
        rates = (-0.5 * (1 + logvars - means.square() - logvars.exp()).sum(-1))
        if not bool(torch.isfinite(rates).all()):
            raise FloatingPointError("encoder returned a non-finite posterior rate")
        rate_per_point = rates.cpu().double().numpy().reshape(points, shots).mean(axis=1)
        for repeat in range(mc_repeats):
            z = model.reparameterize(means, logvars, generator=posterior_rng)
            original_nll, original_probability = _conditional_arrays(model, x, z, chunk_size, disable_latent)
            pooled_donors = derangement_indices(len(x), pooled_rng)
            point_donors = np.concatenate([point * shots + derangement_indices(shots, point_rng)
                                           for point in range(points)])
            record = {"repeat": repeat, "original_nll_per_point":
                      original_nll.reshape(points, shots).mean(axis=1).tolist()}
            for name, donors in (("pooled", pooled_donors), ("within_point", point_donors)):
                index = torch.as_tensor(donors, dtype=torch.long, device=z.device)
                shuffled_nll, shuffled_probability = _conditional_arrays(model, x, z[index], chunk_size, disable_latent)
                delta = (shuffled_nll - original_nll).reshape(points, shots).mean(axis=1)
                probability_change = np.abs(shuffled_probability - original_probability).mean(axis=1)
                probability_change = probability_change.reshape(points, shots).mean(axis=1)
                record[name] = {"delta_nll_per_point": delta.tolist(),
                                "absolute_probability_change_per_point": probability_change.tolist(),
                                "delta_nll": float(delta.mean()),
                                "absolute_probability_change": float(probability_change.mean())}
            records.append(record)
    result = {"seed": seed, "mc_repeats": mc_repeats, "points": points, "shots_per_point": shots,
              "has_latent": bool(model.latent_dim), "disable_latent": disable_latent,
              "rate": float(rate_per_point.mean()), "rate_per_point": rate_per_point.tolist(),
              "original_nll": _mc_summary(np.asarray([row["original_nll_per_point"] for row in records])),
              "repeats": records,
              "aggregation": "shots within point, equal-weight points; MC repeats are not training seeds",
              "rng": {"posterior_torch_seed": seed,
                      "pooled_numpy_seed_sequence": [seed, 1], "within_point_numpy_seed_sequence": [seed, 2]}}
    for name in ("pooled", "within_point"):
        result[name] = {
            "delta_nll": _mc_summary(np.asarray([row[name]["delta_nll_per_point"] for row in records])),
            "absolute_probability_change": _mc_summary(np.asarray([
                row[name]["absolute_probability_change_per_point"] for row in records])),
        }
    return result
