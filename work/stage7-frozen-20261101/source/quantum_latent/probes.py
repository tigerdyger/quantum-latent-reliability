"""Frozen, point-level readout for the stage 4 protocol.

Each row is a physical parameter point, never an individual snapshot. The
five features are first and full second moments of a two-dimensional
representation. Supervised fitting is separate from VAE optimization; only
the explicitly supplied training rows determine the feature/target scalers
and ridge coefficients. Validation chooses a single regularization strength.

Fitted maps are ordinary JSON-serializable dictionaries. Save a separate map
for each representation, seed and model checkpoint. For the 128-shot check,
recompute features from the first 128 snapshots and call ``predict_probe``
with the original 256-shot map; do not call a fitting function again.
"""
from __future__ import annotations

from numbers import Integral, Real
from typing import Any, Mapping

import numpy as np
import torch

from quantum_latent.models import SnapshotModel
from quantum_latent.physics import TARGET_NAMES


FEATURE_NAMES = ("E_mu1", "E_mu2", "E_mu1_sq", "E_mu1_mu2", "E_mu2_sq")
DEFAULT_ALPHAS = (0.001, 0.01, 0.1, 1.0, 10.0)


def _array(value: Any, name: str, *, ndim: int) -> np.ndarray:
    try:
        raw = np.asarray(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{name} must be a finite real array") from exc
    if (raw.ndim != ndim or any(size == 0 for size in raw.shape)
            or raw.dtype.kind not in "biuf"):
        raise ValueError(f"{name} must be a nonempty {ndim}-dimensional real array")
    with np.errstate(over="ignore", invalid="ignore"):
        result = raw.astype(np.float64, copy=False)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain only finite values")
    return result


def _positive_real(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a positive finite real number")
    try:
        value = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive finite real number") from exc
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite real number")
    return value


def _snapshots(value: Any, *, ndim: int = 3) -> np.ndarray:
    result = _array(value, "samples", ndim=ndim)
    if not ((result == 0) | (result == 1)).all():
        raise ValueError("samples must contain binary values 0 and 1")
    return result


def _finite_output(value: np.ndarray, name: str) -> np.ndarray:
    if not np.isfinite(value).all():
        raise ValueError(f"{name} overflowed or produced non-finite values")
    return value


def moment_features(coordinates: Any) -> np.ndarray:
    """Return [E u, E v, E u², E uv, E v²] from [points, shots, 2]."""
    values = _array(coordinates, "coordinates", ndim=3)
    if values.shape[2] != 2:
        raise ValueError("coordinates must have shape [points, shots, 2]")
    with np.errstate(over="ignore", invalid="ignore"):
        u, v = values[..., 0], values[..., 1]
        features = np.stack((u.mean(1), v.mean(1), (u * u).mean(1),
                             (u * v).mean(1), (v * v).mean(1)), axis=1)
    return _finite_output(features, "moment features")


def posterior_moment_features(model: SnapshotModel, samples: Any, *,
                              batch_size: int = 4096) -> np.ndarray:
    """Extract moments of posterior means without drawing latent samples.

    CPU evaluation only. Global torch RNG and all module training flags are
    restored, including on failure. The same function handles the untrained
    encoder baseline; no optimization occurs here. AR models have no probe.
    """
    if not isinstance(model, SnapshotModel):
        raise ValueError("model must be a SnapshotModel")
    if model.latent_dim == 0:
        raise ValueError("representation probe is not applicable to a no-latent AR model")
    if model.latent_dim != 2:
        raise ValueError("the fixed five-moment probe requires latent_dim=2")
    if model.w1.device.type != "cpu":
        raise ValueError("posterior readout currently supports CPU models only")
    if (isinstance(batch_size, (bool, np.bool_))
            or not isinstance(batch_size, Integral) or batch_size < 1):
        raise ValueError("batch_size must be a positive integer")
    samples = _snapshots(samples)
    points, shots, sites = samples.shape
    if sites != model.n:
        raise ValueError("sample site count must match model.n")
    flattened = samples.reshape(-1, sites)
    means = []
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            for start in range(0, len(flattened), int(batch_size)):
                x = torch.tensor(flattened[start:start + int(batch_size)],
                                 dtype=model.w1.dtype, device="cpu")
                mean, _ = model.encode(x)
                means.append(mean.detach().to(torch.float64).numpy())
    finally:
        for module, training in modes:
            module.training = training
    return moment_features(np.concatenate(means).reshape(points, shots, 2))


def _targets(value: Any, name: str, *, rows: int | None = None) -> np.ndarray:
    result = _array(value, name, ndim=2)
    if result.shape[1] != 3 or (rows is not None and result.shape[0] != rows):
        raise ValueError(f"{name} must have shape [matching points, 3] in C1/C2/m2 order")
    return result


def fit_ridge_probe(train_features: Any, train_targets: Any,
                    val_features: Any, val_targets: Any, *,
                    alphas=DEFAULT_ALPHAS, scale_floor: float = 1e-8) -> dict:
    """Fit one shared alpha for three separate, standardized target regressions.

    For each target the objective is ``mean_points(error²) + alpha ||w||²``;
    the intercept is unpenalized. Thus the Gram matrix is divided by the
    number of training points, rather than silently rescaling alpha by it.
    Validation affects alpha selection only, never scalers or coefficients
    at a given alpha. Exact score ties choose the largest alpha. No refit on
    train plus validation is performed.
    """
    x = _array(train_features, "train_features", ndim=2)
    xv = _array(val_features, "val_features", ndim=2)
    if xv.shape[1] != x.shape[1]:
        raise ValueError("train and validation feature dimensions must match")
    y = _targets(train_targets, "train_targets", rows=len(x))
    yv = _targets(val_targets, "val_targets", rows=len(xv))
    floor = _positive_real(scale_floor, "scale_floor")
    try:
        candidates = sorted({_positive_real(a, "alpha") for a in alphas}, reverse=True)
    except TypeError as exc:
        raise ValueError("alphas must be a nonempty sequence of positive values") from exc
    if not candidates:
        raise ValueError("alphas must be nonempty")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        feature_mean = x.mean(0)
        feature_scale = np.maximum(x.std(0, ddof=0), floor)
        target_mean = y.mean(0)
        target_scale = np.maximum(y.std(0, ddof=0), floor)
        sx, sy = (x - feature_mean) / feature_scale, (y - target_mean) / target_scale
        sxv = (xv - feature_mean) / feature_scale
        syv = (yv - target_mean) / target_scale
    for value in (feature_mean, feature_scale, target_mean, target_scale, sx, sy, sxv, syv):
        _finite_output(value, "training-only standardization")

    # Recenter after scaling to keep the intercept exactly unpenalized despite
    # roundoff in the nominally zero means of the standardized training rows.
    sx_mean, sy_mean = sx.mean(0), sy.mean(0)
    xc, yc = sx - sx_mean, sy - sy_mean
    gram, rhs = xc.T @ xc / len(x), xc.T @ yc / len(x)
    best = None
    scores = []
    for alpha in candidates:
        coefficients = np.linalg.solve(gram + alpha * np.eye(x.shape[1]), rhs)
        intercept = sy_mean - sx_mean @ coefficients
        with np.errstate(over="ignore", invalid="ignore"):
            score = float(np.mean((sxv @ coefficients + intercept - syv) ** 2))
        if not np.isfinite(score):
            raise ValueError("validation standardized MSE is non-finite")
        scores.append({"alpha": alpha, "mean_standardized_mse": score})
        if best is None or score < best[0]:
            best = (score, alpha, coefficients, intercept)
    score, alpha, coefficients, intercept = best
    return {
        "schema": "frozen_ridge_probe_v1",
        "target_names": list(TARGET_NAMES),
        "n_train_points": len(x), "n_validation_points": len(xv),
        "n_features": x.shape[1], "scale_floor": floor,
        "feature_mean": feature_mean.tolist(), "feature_scale": feature_scale.tolist(),
        "target_mean": target_mean.tolist(), "target_scale": target_scale.tolist(),
        "coefficients": coefficients.tolist(), "intercept": intercept.tolist(),
        "alpha": alpha, "validation_mean_standardized_mse": score,
        "validation_scores": scores,
        "objective": "per-target mean squared error + alpha * squared coefficient norm",
        "refit_train_plus_validation": False,
    }


def _probe_arrays(probe: Mapping) -> tuple[np.ndarray, ...]:
    if not isinstance(probe, Mapping) or probe.get("schema") != "frozen_ridge_probe_v1":
        raise ValueError("probe must be a frozen_ridge_probe_v1 mapping")
    try:
        if list(probe["target_names"]) != list(TARGET_NAMES):
            raise ValueError("probe target order must be C1/C2/m2")
        feature_mean = _array(probe["feature_mean"], "feature_mean", ndim=1)
        feature_scale = _array(probe["feature_scale"], "feature_scale", ndim=1)
        target_mean = _array(probe["target_mean"], "target_mean", ndim=1)
        target_scale = _array(probe["target_scale"], "target_scale", ndim=1)
        coefficients = _array(probe["coefficients"], "coefficients", ndim=2)
        intercept = _array(probe["intercept"], "intercept", ndim=1)
    except (KeyError, TypeError) as exc:
        raise ValueError("probe is missing a required fitted field") from exc
    if (feature_scale.shape != feature_mean.shape
            or target_mean.shape != (3,) or target_scale.shape != (3,)
            or coefficients.shape != (len(feature_mean), 3) or intercept.shape != (3,)
            or np.any(feature_scale <= 0) or np.any(target_scale <= 0)):
        raise ValueError("probe fitted fields have inconsistent dimensions or scales")
    return feature_mean, feature_scale, target_mean, target_scale, coefficients, intercept


def predict_probe(probe: Mapping, features: Any) -> np.ndarray:
    """Apply a frozen map; neither input statistics nor labels update it."""
    feature_mean, feature_scale, target_mean, target_scale, coefficients, intercept = _probe_arrays(probe)
    x = _array(features, "features", ndim=2)
    if x.shape[1] != len(feature_mean):
        raise ValueError("feature dimension does not match frozen probe")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        prediction = (((x - feature_mean) / feature_scale) @ coefficients + intercept)
        prediction = prediction * target_scale + target_mean
    return _finite_output(prediction, "probe prediction")


def probe_metrics(predictions: Any, targets: Any, *, target_scale: Any = None) -> dict:
    """Equal-weight point RMSE in physical units, optionally train-scaled.

    ``target_scale`` must come from the frozen training map, never be fitted
    from the evaluated targets. The primary per-target RMSEs are kept even
    when the auxiliary standardized scores are requested.
    """
    predicted = _targets(predictions, "predictions")
    expected = _targets(targets, "targets", rows=len(predicted))
    with np.errstate(over="ignore", invalid="ignore"):
        squared = (predicted - expected) ** 2
    _finite_output(squared, "point squared error")
    with np.errstate(over="ignore", invalid="ignore"):
        rmse = np.sqrt(squared.mean(0))
    _finite_output(rmse, "RMSE")
    result = {"n_points": len(predicted), "target_names": list(TARGET_NAMES),
              "rmse": dict(zip(TARGET_NAMES, rmse.tolist())),
              "point_squared_errors": squared.tolist()}
    if target_scale is not None:
        scale = _array(target_scale, "target_scale", ndim=1)
        if scale.shape != (3,) or np.any(scale <= 0):
            raise ValueError("target_scale must contain three positive training scales")
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            normalized_rmse = rmse / scale
            standardized_mse = np.mean(squared / (scale * scale))
        _finite_output(normalized_rmse, "standardized RMSE")
        if not np.isfinite(standardized_mse):
            raise ValueError("standardized MSE overflowed or produced non-finite values")
        result["mean_standardized_rmse"] = float(normalized_rmse.mean())
        result["mean_standardized_mse"] = float(standardized_mse)
    return result


def fit_pca(train_samples: Any) -> dict:
    """Fit two principal directions using only flattened VAE training shots.

    Center signed encoder inputs ``2 * bit - 1``. Fix each component's sign
    so its largest-magnitude coordinate is nonnegative. This is deterministic
    on a fixed numerical backend; degenerate subspaces can differ across
    linear-algebra backends, so the fitted components must be saved.
    """
    samples = _snapshots(train_samples, ndim=2)
    if min(samples.shape) < 2:
        raise ValueError("two-dimensional PCA requires at least two rows and two sites")
    signed = 2 * samples - 1
    mean = signed.mean(0)
    _, singular_values, vh = np.linalg.svd(signed - mean, full_matrices=False)
    components = vh[:2].copy()
    for row in components:
        if row[int(np.argmax(np.abs(row)))] < 0:
            row *= -1
    return {"schema": "frozen_snapshot_pca_v1", "input_transform": "2 * bit - 1",
            "n_training_snapshots": len(samples), "n_sites": samples.shape[1],
            "mean": mean.tolist(), "components": components.tolist(),
            "singular_values": singular_values[:2].tolist()}


def pca_moment_features(pca: Mapping, samples: Any) -> np.ndarray:
    """Apply saved PCA to readout shots and retain all five moment features."""
    if (not isinstance(pca, Mapping) or pca.get("schema") != "frozen_snapshot_pca_v1"
            or pca.get("input_transform") != "2 * bit - 1"):
        raise ValueError("pca must be a frozen_snapshot_pca_v1 mapping")
    try:
        mean = _array(pca["mean"], "pca mean", ndim=1)
        components = _array(pca["components"], "pca components", ndim=2)
    except KeyError as exc:
        raise ValueError("pca is missing a required fitted field") from exc
    x = _snapshots(samples)
    if components.shape != (2, len(mean)) or x.shape[2] != len(mean):
        raise ValueError("PCA components and snapshot dimensions do not match")
    if not np.allclose(components @ components.T, np.eye(2), atol=1e-10, rtol=1e-10):
        raise ValueError("PCA components must be orthonormal")
    coordinates = (2 * x - 1 - mean) @ components.T
    return moment_features(coordinates)


def direct_observables(samples: Any) -> np.ndarray:
    """Pointwise [C1, C2, m²] sample means for periodic Pauli-Z snapshots.

    Bit 0 is Z=+1. Average correlations over all sites then all shots, and
    square each shot's spatial mean before averaging (not the mean spin).
    There is no supervised fit and no dependence on exact physical targets.
    """
    x = _snapshots(samples)
    if x.shape[2] < 4:
        raise ValueError("physical observables require at least four sites")
    z = 1 - 2 * x
    return np.stack(((z * np.roll(z, -1, axis=2)).mean((1, 2)),
                     (z * np.roll(z, -2, axis=2)).mean((1, 2)),
                     (z.mean(2) ** 2).mean(1)), axis=1)
