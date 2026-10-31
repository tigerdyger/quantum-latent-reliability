"""Read-only cross-check of saved stage-5 readouts against real checkpoints.

No training, probe refitting, quadrature, or final-point evaluation. All
predictions use the already saved maps. New output is exclusively created.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from quantum_latent.experiment import initialize_model


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def moments(coordinates):
    u, v = coordinates[..., 0], coordinates[..., 1]
    return np.stack([u.mean(1), v.mean(1), (u * u).mean(1),
                     (u * v).mean(1), (v * v).mean(1)], axis=1)


def encoder_features(model, samples):
    flat = samples.reshape(-1, 8)
    chunks = []
    with torch.no_grad():
        for start in range(0, len(flat), 4096):
            mean, _ = model.encode(torch.tensor(flat[start:start + 4096], dtype=torch.float32))
            chunks.append(mean.double().numpy())
    return moments(np.concatenate(chunks).reshape(*samples.shape[:2], 2))


def frozen_prediction(probe, features):
    scaled = (features - np.asarray(probe['feature_mean'])) / np.asarray(probe['feature_scale'])
    return (scaled @ np.asarray(probe['coefficients']) + np.asarray(probe['intercept'])) * np.asarray(
        probe['target_scale']) + np.asarray(probe['target_mean'])


def main():
    torch.set_num_threads(1)
    source = ROOT / 'work/stage5-main-20261031/run-01'
    raw = json.loads((source / 'results.json').read_text())
    plan = json.loads((source / 'execution-plan.json').read_text())
    data_path = Path(plan['data_path']) / 'arrays.npz'
    with np.load(data_path, allow_pickle=False) as loaded:
        arrays = {key: loaded[key] for key in loaded.files}
    counts, max_error = Counter(), defaultdict(float)
    failures = []

    def compare(actual, saved, category, identity):
        actual, saved = np.asarray(actual), np.asarray(saved)
        if actual.shape != saved.shape:
            failures.append({'category': category, 'identity': identity, 'reason': 'shape mismatch'})
            return
        error = float(np.max(np.abs(actual - saved))) if actual.size else 0.
        max_error[category] = max(max_error[category], error)
        counts[category] += 1
        if not np.isfinite(actual).all() or not np.isfinite(saved).all() or not np.allclose(
                actual, saved, atol=1e-11, rtol=1e-10):
            failures.append({'category': category, 'identity': identity, 'max_absolute_difference': error})

    def compare_readout(readout, features, low_features, identity):
        probe = readout['frozen_probe']
        compare(features, readout['features_by_point'], 'features_from_model_or_pca', identity)
        train = arrays['train_indices']
        for key, computed in (
            ('feature_mean', features[train].mean(0)),
            ('feature_scale', np.maximum(features[train].std(0), 1e-8)),
            ('target_mean', arrays['targets'][train].mean(0)),
            ('target_scale', np.maximum(arrays['targets'][train].std(0), 1e-8)),
        ):
            compare(computed, probe[key], 'training_only_scaler', identity + ':' + key)
        scores = probe['validation_scores']
        chosen = min(scores, key=lambda item: (item['mean_standardized_mse'], -item['alpha']))
        if probe['alpha'] != chosen['alpha']:
            failures.append({'category': 'saved_alpha_selection', 'identity': identity})
        counts['saved_alpha_selection'] += 1
        for split in ('train', 'validation', 'development_holdout'):
            indices = arrays[split + '_indices']
            prediction = frozen_prediction(probe, features[indices])
            compare((prediction - arrays['targets'][indices]) ** 2,
                    readout['scores'][split]['point_squared_errors'],
                    '256_shot_errors_from_frozen_map_and_true_targets', identity + ':' + split)
        held = arrays['development_holdout_indices']
        compare((frozen_prediction(probe, low_features[held]) - arrays['targets'][held]) ** 2,
                readout['128_shot_holdout_frozen_map']['point_squared_errors'],
                '128_shot_errors_from_same_frozen_map_and_true_targets', identity)

    x = arrays['readout_samples']
    checkpoint_hashes = {}
    for run in raw['planned_runs']:
        if not run['model_config']['latent_dim']:
            continue
        identity = run['run_id']
        for epoch in (50, 100, 200, 400):
            checkpoint = source / 'runs' / identity / f'epoch-{epoch:06d}.pt'
            state = torch.load(checkpoint, map_location='cpu', weights_only=True)
            model = initialize_model(run['model_config'], run['seeds']['initialization'])
            model.load_state_dict(state['model_state'], strict=True)
            model.eval()
            label = f'{identity}@{epoch}'
            checksum = sha(checkpoint)
            checkpoint_hashes[label] = checksum
            evaluation = raw['runs'][identity]['evaluations'][str(epoch)]
            if checksum != evaluation['checkpoint_sha256']:
                failures.append({'category': 'checkpoint_hash', 'identity': label})
            compare_readout(evaluation['readout'], encoder_features(model, x),
                            encoder_features(model, x[:, :128]), label)
            counts['trained_vae_checkpoints'] += 1

    pca_readout = raw['baselines']['shared']['pca']
    pca = pca_readout['fitted_pca']
    def pca_features(samples):
        signed = 2 * samples.astype(float) - 1
        return moments((signed - np.asarray(pca['mean'])) @ np.asarray(pca['components']).T)
    compare_readout(pca_readout, pca_features(x), pca_features(x[:, :128]), 'pca')
    counts['shared_pca_baseline'] += 1

    def direct(samples):
        spin = 1 - 2 * samples.astype(float)
        return np.stack([(spin * np.roll(spin, -1, axis=2)).mean((1, 2)),
                         (spin * np.roll(spin, -2, axis=2)).mean((1, 2)),
                         (spin.mean(2) ** 2).mean(1)], axis=1)
    baseline = raw['baselines']['shared']['direct']
    for split in ('train', 'validation', 'development_holdout'):
        indices = arrays[split + '_indices']
        compare((direct(x[indices]) - arrays['targets'][indices]) ** 2,
                baseline['scores'][split]['point_squared_errors'], 'direct_sample_errors', split)
    held = arrays['development_holdout_indices']
    compare((direct(x[held, :128]) - arrays['targets'][held]) ** 2,
            baseline['128_shot_holdout']['point_squared_errors'], 'direct_sample_errors', '128_shots')
    counts['shared_direct_baseline'] += 1
    result = {
        'status': 'verified' if not failures else 'failed', 'counts': dict(counts),
        'max_absolute_differences': dict(max_error), 'failures': failures,
        'script_sha256': sha(__file__), 'results_sha256': sha(source / 'results.json'),
        'arrays_npz_sha256': sha(data_path), 'checkpoint_sha256': checkpoint_hashes,
        'scope': 'Forward evaluation of 100 saved VAE checkpoints and frozen PCA/direct baselines on original development readout bank; no optimization, probe refitting, quadrature, or final points.',
        'limits': 'Uses the recorded model class for encoder forward calls; independently reconstructs moments, scaler statistics, map predictions and squared errors. Random encoders and latent MC effects are outside this supplementary script.',
    }
    output = Path(sys.argv[1])
    with output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({key: result[key] for key in ('status', 'counts', 'max_absolute_differences', 'failures')}))
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
