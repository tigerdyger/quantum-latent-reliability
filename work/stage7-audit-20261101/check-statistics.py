"""Read-only independent stage-7 statistics audit; only the new receipt is written.

Run from the repository root with .venv/bin/python and --output NEW_PATH.json.
No training, new physical data, numerical quadrature, or fitted-map updates.
The original summarizer is used only for synthetic corruption tests at the end;
all real-result numerical oracles below are independently reconstructed.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import csv
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
TARGETS = ('C1', 'C2', 'm2')
MODELS = ('factorized_w32', 'short_w32', 'full_w32', 'ar_w32', 'factorized_w60', 'short_w43')
SUFFIXES = ('rmse.C1', 'rmse.C2', 'rmse.m2', 'mean_standardized_rmse', 'mean_standardized_mse')
PAIRS = (('same_width', 'full_w32', 'factorized_w32'),
         ('matched_effective', 'full_w32', 'factorized_w60'),
         ('same_width', 'short_w32', 'factorized_w32'),
         ('matched_effective', 'short_w43', 'factorized_w60'))


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path): return json.loads(Path(path).read_text())


def check():
    result_path = ROOT / 'work/stage7-final-20261101/run-01/results.json'
    summary_dir = ROOT / 'work/stage7-final-20261101/summary'
    seal_path = ROOT / 'work/stage7-frozen-20261101/seal.json'
    report, summary, seal = read(result_path), read(summary_dir / 'summary.json'), read(seal_path)
    core_path = Path(report['paths']['core']) / 'results.json'
    core = read(core_path)
    protocol = read(Path(seal['paths']['freeze']) / 'protocol-v1.0.json')
    seeds = protocol['training']['training_seed_ids']
    data_path = Path(report['paths']['data']) / 'arrays.npz'
    dev_path = Path(seal['paths']['development']) / 'arrays.npz'
    with np.load(data_path, allow_pickle=False) as f:
        arrays = {key: f[key] for key in f.files}
    with np.load(dev_path, allow_pickle=False) as f:
        development = {key: f[key] for key in f.files}
    input_paths = [result_path, summary_dir / 'summary.json', summary_dir / 'metrics.csv',
                   summary_dir / 'contrasts.csv', seal_path, core_path, data_path, dev_path,
                   ROOT / 'tools/summarize_stage7.py', ROOT / 'work/STAGE7.md']
    before = {str(p.relative_to(ROOT)): sha(p) for p in input_paths}
    counters, errors = Counter(), []
    groups = defaultdict(dict)
    raw_keys = {}

    def near(actual, expected, label):
        a, b = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
        assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), label
        difference = float(np.max(np.abs(a - b), initial=0))
        errors.append(difference)
        assert np.allclose(a, b, atol=2e-12, rtol=2e-12), (label, difference)
        counters['numeric_comparisons'] += 1

    def add(entity, epoch, seed, metric, value):
        key = (entity, epoch, metric, seed)
        assert key not in raw_keys, key
        raw_keys[key] = float(value)
        groups[entity, epoch, metric][seed] = float(value)

    target = arrays['targets']
    assert target.shape == (36, 3)
    training_targets = development['targets'][development['train_indices']]
    scale = np.maximum(training_targets.std(axis=0, ddof=0), 1e-8)

    def readout(record, probe, entity, epoch, seed, direct=False):
        assert record['point_ids'] == arrays['point_ids'].tolist()
        for shots, split in ((256, 'final'), (128, 'final_128_shots')):
            item = record if shots == 256 else record['128_shot_final' if direct else '128_shot_final_frozen_map']
            saved = record['scores']['final'] if shots == 256 else item
            predictions = np.asarray(item['predictions_by_point'])
            if direct:
                spin = 1 - 2 * arrays['samples'][:, :shots].astype(float)
                oracle = np.column_stack(((spin * np.roll(spin, -1, axis=2)).mean((1, 2)),
                                          (spin * np.roll(spin, -2, axis=2)).mean((1, 2)),
                                          (spin.mean(2) ** 2).mean(1)))
            else:
                near(probe['target_scale'], scale, 'frozen training target scale')
                features = np.asarray(item['features_by_point'])
                oracle = (((features - probe['feature_mean']) / probe['feature_scale'])
                          @ np.asarray(probe['coefficients']) + probe['intercept'])
                oracle = oracle * np.asarray(probe['target_scale']) + probe['target_mean']
            near(predictions, oracle, 'saved predictions')
            squared = (predictions - target) ** 2
            rmse = np.sqrt(squared.mean(0))
            near(saved['point_squared_errors'], squared, 'point squared errors')
            near([saved['rmse'][name] for name in TARGETS], rmse, 'physical RMSE')
            assert saved['n_points'] == 36 and tuple(saved['target_names']) == TARGETS
            for name, value in zip(TARGETS, rmse): add(entity, epoch, seed, f'readout.{split}.rmse.{name}', value)
            if not direct:
                normalized = float(np.mean(rmse / scale))
                standardized_mse = float(np.mean(squared / scale ** 2))
                near(saved['mean_standardized_rmse'], normalized, 'mean standardized RMSE')
                near(saved['mean_standardized_mse'], standardized_mse, 'mean standardized MSE')
                add(entity, epoch, seed, f'readout.{split}.mean_standardized_rmse', normalized)
                add(entity, epoch, seed, f'readout.{split}.mean_standardized_mse', standardized_mse)
            counters['readout_scores'] += 1

    ptrain = development['probabilities'][development['train_indices']].mean(0)
    spins = 1 - 2 * ((np.arange(256)[:, None] >> np.arange(8)) & 1)
    observables = np.column_stack(((spins * np.roll(spins, -1, axis=1)).mean(1),
                                  (spins * np.roll(spins, -2, axis=1)).mean(1), spins.mean(1) ** 2))
    for identity, run in report['runs'].items():
        entity, seed = run['model_id'], run['seed']
        assert run['status'] == 'complete' and run['variant'] == 'core'
        for epoch in (200, 400):
            item, old = run['evaluations'][str(epoch)], core['runs'][identity]['evaluations'][str(epoch)]
            assert item['status'] == 'complete'
            if entity != 'ar_w32': readout(item['readout'], old['readout']['frozen_probe'], entity, epoch, seed)
            else: assert item['readout'] == {'status': 'not_applicable_no_latent'}
            distribution = item['distribution']
            assert distribution == old['distribution'], 'training mixture must be reused unchanged'
            assert item['distribution_scope'] == 'training_parameter_mixture_reused_from_stage5'
            log_q = np.asarray(distribution['log_probabilities'])
            q = np.exp(log_q)
            positive = ptrain > 0
            values = {'kl_p_q': float(np.sum(ptrain[positive] * (np.log(ptrain[positive]) - log_q[positive]))),
                      'total_variation': float(.5 * np.sum(np.abs(ptrain - q))),
                      'normalization_error': float(abs(q.sum() - 1))}
            values.update({f'targets_absolute_error.{name}': float(value) for name, value in
                           zip(TARGETS, np.abs((ptrain - q) @ observables))})
            last = distribution['history'][-1]['metrics']
            assert last['target_point_count'] == 35
            for metric, value in values.items():
                saved = last['targets_absolute_error'][metric.split('.')[-1]] if '.' in metric else last[metric]
                near(saved, value, 'training mixture metric')
                add(entity, epoch, seed, 'distribution.train_mixture.' + metric, value)
            dependence = item['latent_dependence']
            assert dependence['points'] == 36 and dependence['shots_per_point'] == 256 and dependence['mc_repeats'] == 20
            near(dependence['rate'], np.mean(dependence['rate_per_point']), 'point-averaged KL rate')
            add(entity, epoch, seed, 'latent_dependence.rate', np.mean(dependence['rate_per_point']))
            for kind in ('pooled', 'within_point'):
                for metric, field in (('delta_nll', 'delta_nll_per_point'),
                                      ('absolute_probability_change', 'absolute_probability_change_per_point')):
                    raw = np.asarray([repeat[kind][field] for repeat in dependence['repeats']])
                    assert raw.shape == (20, 36)
                    repeated = raw.mean(1)
                    saved = dependence[kind][metric]
                    near(saved['per_point_mean'], raw.mean(0), 'MC point means')
                    near(saved['per_point_mc_std'], raw.std(0, ddof=1), 'MC point SD')
                    near(saved['mc_std'], repeated.std(ddof=1), 'MC SD')
                    near(saved['mean'], raw.mean(), 'MC grand mean')
                    add(entity, epoch, seed, f'latent_dependence.{kind}.{metric}', raw.mean())
            counters['complete_checkpoints'] += 1
    for entity in ('pca', 'direct'):
        probe = None if entity == 'direct' else core['baselines']['shared'][entity]['frozen_probe']
        readout(report['baselines']['shared'][entity], probe, entity, None, None, direct=entity == 'direct')
    for seed in seeds:
        readout(report['baselines']['random_encoder'][str(seed)],
                core['baselines']['random_encoder'][str(seed)]['frozen_probe'], 'random_encoder', None, seed)

    def stats(record, values, expected_seeds):
        assert record['status'] == 'complete' and record['missing_seeds'] == []
        assert record['n_valid'] == record['n_expected'] == len(expected_seeds)
        assert [r['seed'] for r in record['seed_values']] == expected_seeds
        numbers = [values[seed] for seed in expected_seeds]
        near([r['value'] for r in record['seed_values']], numbers, 'retained seed values')
        if expected_seeds != [None]:
            near(record['mean'], np.mean(numbers), 'mean over independent training seeds')
            near(record['sample_sd_ddof1'], np.std(numbers, ddof=1), 'sample SD ddof=1')
        else:
            assert record['mean'] is None and record['sample_sd_ddof1'] is None
            near(record['shared_value'], numbers[0], 'single shared reference')

    expected_aggregates = {key for key, values in groups.items() if None not in values}
    seen = set()
    for item in summary['aggregates']:
        key = tuple(item[k] for k in ('entity', 'epoch', 'metric'))
        assert key not in seen
        seen.add(key)
        stats(item, groups[key], seeds)
    assert seen == expected_aggregates
    expected_contrasts = set()
    def contrast_key(family, panel, left, right): return (family, panel, left, right)
    def register(family, panel, left, right): expected_contrasts.add(contrast_key(family, panel, left, right))
    for panel, left, right in PAIRS:
        for epoch in (200, 400):
            for entity, ep, metric in groups:
                if entity == left and ep == epoch:
                    register('context', panel, (left, epoch, metric), (right, epoch, metric))
    for model in MODELS:
        for entity, ep, metric in groups:
            if entity == model and ep == 200:
                register('budget_400_minus_200', 'fixed_checkpoints', (model, 400, metric), (model, 200, metric))
        for epoch in (200, 400):
            if model != 'ar_w32':
                for suffix in SUFFIXES:
                    register('shot_128_minus_256', 'frozen_map', (model, epoch, 'readout.final_128_shots.' + suffix),
                             (model, epoch, 'readout.final.' + suffix))
                for baseline in ('pca', 'direct', 'random_encoder'):
                    for suffix in SUFFIXES[:3] if baseline == 'direct' else SUFFIXES:
                        register('model_minus_baseline', 'final_256_shots', (model, epoch, 'readout.final.' + suffix),
                                 (baseline, None, 'readout.final.' + suffix))
            for metric in ('delta_nll', 'absolute_probability_change'):
                register('within_point_minus_pooled', 'final_latent_sensitivity',
                         (model, epoch, 'latent_dependence.within_point.' + metric),
                         (model, epoch, 'latent_dependence.pooled.' + metric))
    for model in ('pca', 'direct', 'random_encoder'):
        for suffix in SUFFIXES[:3] if model == 'direct' else SUFFIXES:
            register('shot_128_minus_256', 'direct_statistic' if model == 'direct' else 'frozen_map',
                     (model, None, 'readout.final_128_shots.' + suffix), (model, None, 'readout.final.' + suffix))
    seen, csv_contrasts = set(), {}
    for item in summary['contrasts']:
        left, right = [tuple(item[side][k] for k in ('entity', 'epoch', 'metric')) for side in ('lhs', 'rhs')]
        key = contrast_key(item['family'], item['panel'], left, right)
        assert key not in seen
        seen.add(key)
        a, b = groups[left], groups[right]
        ss = [None] if None in a else seeds
        values = {seed: a[seed] - b[None if None in b else seed] for seed in ss}
        stats(item, values, ss)
        assert item['sign_counts'] == {'negative': sum(v < 0 for v in values.values()),
                                      'zero': sum(v == 0 for v in values.values()),
                                      'positive': sum(v > 0 for v in values.values()), 'unavailable': 0}
        expected_pairing = 'single_shared_reference' if ss == [None] else ('model_seed_minus_shared_reference'
                            if None in b else 'same_training_seed')
        assert item['pairing'] == expected_pairing
        for seed, value in values.items(): csv_contrasts[item['contrast_id'], seed] = value
    assert seen == expected_contrasts
    assert summary['contrast_counts_by_family'] == dict(Counter(key[0] for key in expected_contrasts))

    seen = set()
    for item in summary['context_order_diagnostics']:
        key = tuple(item[k] for k in ('panel', 'epoch', 'metric', 'seed'))
        assert key not in seen
        seen.add(key)
        order = ('factorized_w32', 'short_w32', 'full_w32') if item['panel'] == 'same_width' else ('factorized_w60', 'short_w43', 'full_w32')
        values = [groups[model, item['epoch'], item['metric']][item['seed']] for model in order]
        near(item['values'], values, 'context ordering')
        trend = ('flat' if values[0] == values[1] == values[2] else 'nondecreasing' if values[0] <= values[1] <= values[2]
                 else 'nonincreasing' if values[0] >= values[1] >= values[2] else 'non_monotonic')
        assert item['trend'] == trend
    assert len(seen) == 420
    for filename, expected, kind in (('metrics.csv', raw_keys, 'metrics'), ('contrasts.csv', csv_contrasts, 'contrasts')):
        seen = set()
        with (summary_dir / filename).open(newline='') as stream:
            for item in csv.DictReader(stream):
                seed = int(item['seed']) if item['seed'] else None
                if kind == 'metrics':
                    key = (item['entity'], int(item['epoch']) if item['epoch'] else None, item['metric'], seed)
                    value = float(item['value'])
                else:
                    key, value = (item['contrast_id'], seed), float(item['difference_left_minus_right'])
                assert key not in seen and item['status'] == 'valid'
                seen.add(key)
                near(value, expected[key], filename)
        assert seen == set(expected)
        counters[filename + '_rows'] = len(seen)

    def values(entity, epoch, metric): return np.array([groups[entity, epoch, metric][s] for s in seeds])
    final_metric = 'readout.final.mean_standardized_rmse'
    difference = values('full_w32', 200, final_metric) - values('factorized_w32', 200, final_metric)
    reverse_seed = seeds[3]
    assert difference[3] < 0 and sum(difference > 0) == 4
    assert all(groups['full_w32', 200, f'readout.final.rmse.{t}'][reverse_seed]
               < groups['factorized_w32', 200, f'readout.final.rmse.{t}'][reverse_seed] for t in TARGETS)
    direct_better = sum(groups[m, ep, f'readout.final.rmse.{t}'][s] > groups['direct', None, f'readout.final.rmse.{t}'][None]
                        for m in MODELS if m != 'ar_w32' for ep in (200, 400) for s in seeds for t in TARGETS)
    half_worse = sum(groups[m, ep, f'readout.final_128_shots.rmse.{t}'][s] > groups[m, ep, f'readout.final.rmse.{t}'][s]
                     for m in MODELS if m != 'ar_w32' for ep in (200, 400) for s in seeds for t in TARGETS)
    c2_reverse = {m: int(sum(values('full_w32', 400, 'readout.final.rmse.C2') < values(m, 400, 'readout.final.rmse.C2')))
                  for m in ('factorized_w32', 'factorized_w60')}
    nonmonotonic = {metric: sum(row['trend'] == 'non_monotonic' for row in summary['context_order_diagnostics']
                               if row['panel'] == 'same_width' and row['epoch'] == 200 and row['metric'] == metric)
                    for metric in (final_metric, 'readout.final.rmse.C2')}
    assert direct_better == half_worse == 150 and set(c2_reverse.values()) == {3}
    assert list(nonmonotonic.values()) == [3, 5]
    claims = {'direct_better_256shot_target_comparisons': direct_better,
              '128shot_worse_VAE_target_comparisons': half_worse,
              'full_minus_factorized_200_standardized_readout': {'seeds': seeds, 'differences': difference.tolist(),
                    'mean': float(difference.mean()), 'sample_sd_ddof1': float(difference.std(ddof=1))},
              'seed_2026110104_reversal_in_all_three_targets': True,
              '400epoch_full_better_C2_seed_counts': c2_reverse, 'nonmonotonic_seed_counts': nonmonotonic}

    # Corruption probes exercise the existing scalar exporter only in memory.
    from tools.summarize_stage7 import summarize_report
    cases = []
    damaged = copy.deepcopy(report)
    identity = next(identity for identity, r in damaged['runs'].items() if r['model_id'] == 'full_w32' and r['seed'] == seeds[0])
    damaged['runs'][identity]['evaluations']['200'] = {'epoch': 200, 'status': 'failed', 'failure': {'error': 'synthetic audit failure'}}
    damaged['runs'][identity]['status'] = 'failed'
    damaged['status'] = 'complete_with_failures'
    out, _, _ = summarize_report(damaged, protocol, seal['planned_runs'])
    affected = [x for x in out['aggregates'] if x['entity'] == 'full_w32' and x['epoch'] == 200]
    assert all(x['mean'] is None and x['sample_sd_ddof1'] is None and x['n_valid'] == 4 and x['missing_seeds'] == [seeds[0]] for x in affected)
    cases.append({'case': 'one failed checkpoint', 'outcome': 'retained failed seed; no four-seed subset mean or SD', 'affected_aggregates': len(affected)})
    damaged = copy.deepcopy(report)
    damaged['baselines']['shared']['pca'] = {'status': 'failed', 'failure': {'error': 'synthetic missing PCA'}}
    damaged['status'] = 'complete_with_failures'
    out, _, _ = summarize_report(damaged, protocol, seal['planned_runs'])
    affected = [x for x in out['contrasts'] if x['rhs']['entity'] == 'pca']
    assert all(x['mean'] is None and x['sample_sd_ddof1'] is None and x['n_valid'] == 0 for x in affected)
    cases.append({'case': 'shared PCA failure', 'outcome': 'all affected comparisons unavailable; no replicated fake seeds', 'affected_contrasts': len(affected)})
    damaged = copy.deepcopy(report)
    del damaged['runs'][identity]
    try: summarize_report(damaged, protocol, seal['planned_runs'])
    except ValueError as exc: cases.append({'case': 'omitted registered run', 'outcome': 'rejected', 'error': str(exc)})
    else: raise AssertionError('missing run accepted')
    assert before == {str(p.relative_to(ROOT)): sha(p) for p in input_paths}
    return {'purpose': 'independent_stage7_statistics_review', 'status': 'passed',
            'environment': {'python': platform.python_version(), 'numpy': np.__version__},
            'input_sha256': before, 'script_sha256': sha(__file__), 'original_inputs_unchanged': True,
            'training_started': False, 'new_final_data_generated': False,
            'scope': 'existing authorized final bank, all saved predictions/scalars/MC repeat summaries and compact exports',
            'counts': {**counters, 'aggregate_groups': len(summary['aggregates']),
                       'contrasts': len(summary['contrasts']), 'context_orders': len(summary['context_order_diagnostics'])},
            'maximum_absolute_difference': max(errors), 'document_claim_checks': claims,
            'synthetic_failure_cases': cases, 'blocking_statistical_bugs_found': [],
            'limits': ['No full encoder forward or new posterior Monte Carlo draws in this check.',
                       'Posterior rate checked against stored point rates, not recomputed from encoder outputs.',
                       'Five seeds describe training variation on one fixed dataset; no significance or causal inference added.',
                       'This receipt is a local author-side audit, not external journal peer review.']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    result = check()
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'status': result['status'], 'counts': result['counts'],
                      'maximum_absolute_difference': result['maximum_absolute_difference']}))
