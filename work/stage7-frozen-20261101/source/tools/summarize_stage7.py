"""Export frozen final-point comparisons without fitting or selecting models.

Physical readout and latent sensitivity use the new final points. Distribution
fit remains the saved Stage-5 training mixture; its metric names state that scope.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.summarize_stage5 import (
    PAIRS, TARGETS, _distribution_metrics, _number, _seed_statistics, digest, read_json,
)

EPOCHS = (200, 400)
MODELS = ('factorized_w32', 'short_w32', 'full_w32', 'ar_w32', 'factorized_w60', 'short_w43')
DISTRIBUTION_SCOPE = 'training_parameter_mixture_reused_from_stage5'
READOUT_SUFFIXES = ('rmse.C1', 'rmse.C2', 'rmse.m2', 'mean_standardized_rmse', 'mean_standardized_mse')
METRIC_FIELDS = ('entity', 'kind', 'seed', 'epoch', 'metric', 'value', 'status')
CONTRAST_FIELDS = ('contrast_id', 'family', 'panel', 'lhs_entity', 'lhs_epoch', 'lhs_metric',
                   'rhs_entity', 'rhs_epoch', 'rhs_metric', 'pairing', 'seed',
                   'difference_left_minus_right', 'status')


def metric_direction(metric):
    if metric.startswith(('readout.', 'distribution.train_mixture.targets_absolute_error.')):
        return 'lower_error_is_better'
    if metric in ('distribution.train_mixture.kl_p_q', 'distribution.train_mixture.total_variation'):
        return 'lower_discrepancy_is_better'
    if metric == 'distribution.train_mixture.normalization_error':
        return 'numerical_diagnostic_not_model_quality'
    if metric == 'latent_dependence.rate':
        return 'posterior_prior_KL_rate_no_quality_ordering'
    return 'perturbation_sensitivity_no_quality_ordering'


def metric_names(latent=True):
    result = [f'readout.{split}.{suffix}' for split in ('final', 'final_128_shots')
              for suffix in READOUT_SUFFIXES] if latent else []
    result += [f'distribution.train_mixture.{suffix}' for suffix in
               ('kl_p_q', 'total_variation', 'normalization_error',
                *(f'targets_absolute_error.{target}' for target in TARGETS))]
    result += ['latent_dependence.rate']
    result += [f'latent_dependence.{kind}.{metric}' for kind in ('pooled', 'within_point')
               for metric in ('delta_nll', 'absolute_probability_change')]
    return result


def readout_metrics(readout, *, direct=False):
    if set(readout['scores']) != {'final'}:
        raise ValueError('final readout must contain only the final scoring split')
    scores = {'final': readout['scores']['final'], 'final_128_shots':
              readout['128_shot_final' if direct else '128_shot_final_frozen_map']}
    result, counts = {}, set()
    for split, score in scores.items():
        count = score['n_points']
        if (type(count) is not int or count < 1 or tuple(score['target_names']) != TARGETS
                or set(score['rmse']) != set(TARGETS)):
            raise ValueError('invalid final scoring count or physical target inventory')
        counts.add(count)
        for target in TARGETS:
            key = f'readout.{split}.rmse.{target}'
            result[key] = _number(score['rmse'][target], key)
        if not direct:
            for metric in ('mean_standardized_rmse', 'mean_standardized_mse'):
                key = f'readout.{split}.{metric}'
                result[key] = _number(score[metric], key)
    if len(counts) != 1 or any(value < 0 for value in result.values()):
        raise ValueError('final readout counts differ or errors are negative')
    return result, counts.pop()


def _trend(values):
    if any(value is None for value in values): return 'unavailable'
    if values[0] == values[1] == values[2]: return 'flat'
    if values[0] <= values[1] <= values[2]: return 'nondecreasing'
    if values[0] >= values[1] >= values[2]: return 'nonincreasing'
    return 'non_monotonic'


def summarize_report(report, protocol, expected_runs):
    """Pure scalar export from the terminal final report and sealed core inventory."""
    if report.get('purpose') != 'stage7_final_evaluation' or report.get('final_test_used') is not True:
        raise ValueError('requires an actual final-evaluation report, never development results')
    if (report.get('training_started') is not False or report.get('maps_refitted') is not False
            or report.get('distribution_scope') != DISTRIBUTION_SCOPE):
        raise ValueError('final analysis requires frozen models/maps and the reused training-mixture scope')
    if report.get('status') not in ('complete', 'complete_with_unresolved', 'complete_with_failures'):
        raise ValueError('only terminal final evaluations can be summarized')
    seeds = protocol['training']['training_seed_ids']
    ids = [run['run_id'] for run in expected_runs]
    identities = {(run['model_id'], run['seeds']['initialization']) for run in expected_runs}
    if (len(seeds) != 5 or len(set(seeds)) != 5 or len(ids) != 30 or len(set(ids)) != 30
            or report['planned_runs'] != expected_runs or set(report['runs']) != set(ids)
            or identities != {(model, seed) for model in MODELS for seed in seeds}
            or any(run['variant'] != 'core' for run in expected_runs)):
        raise ValueError('final evaluation must retain all six core models and five seeds; no warmup')
    rows, checkpoints, diagnostics, failures, point_counts = [], [], [], [], set()
    if 'final_data' in report:
        accepted = report['final_data']['accepted_points']
        if type(accepted) is not int or accepted < 1:
            raise ValueError('final data must declare a positive accepted physical point count')
        point_counts.add(accepted)
    complete_runs = 0
    for run in expected_runs:
        identity, model, seed = run['run_id'], run['model_id'], run['seeds']['initialization']
        record = report['runs'][identity]
        if (record.get('model_id') != model or record.get('variant') != 'core' or record.get('seed') != seed
                or set(record.get('evaluations', {})) != {'200', '400'}):
            raise ValueError('final run identity or fixed epoch inventory differs')
        failed_epochs = 0
        for epoch in EPOCHS:
            evaluation = record['evaluations'][str(epoch)]
            if evaluation.get('epoch') != epoch:
                raise ValueError('final evaluation epoch differs from its key')
            if evaluation.get('status') == 'failed':
                if not evaluation.get('failure'): raise ValueError('failed evaluation needs a failure record')
                failures.append({'kind': 'checkpoint', 'run_id': identity, 'model_id': model,
                                 'variant': 'core', 'seed': seed, 'epoch': epoch,
                                 'checkpoint_sha256': evaluation.get('checkpoint_sha256'),
                                 'failure': evaluation['failure']})
                failed_epochs += 1
                continue
            if evaluation.get('status') != 'complete':
                raise ValueError('terminal report cannot hide pending final evaluations')
            checkpoint_hash = evaluation.get('checkpoint_sha256')
            if not isinstance(checkpoint_hash, str) or len(checkpoint_hash) != 64:
                raise ValueError('final evaluation checkpoint digest is missing')
            latent = model != 'ar_w32'
            if latent:
                values, count = readout_metrics(evaluation['readout'])
                point_counts.add(count)
            else:
                if evaluation['readout'] != {'status': 'not_applicable_no_latent'}:
                    raise ValueError('AR readout must be explicitly not applicable')
                values = {}
            if evaluation.get('distribution_scope') != DISTRIBUTION_SCOPE:
                raise ValueError('distribution fit is reused training-mixture evidence, not final-point fit')
            distribution = evaluation['distribution']
            for item in distribution['history'][1:]:
                q_tv = _number(item['comparison']['q_total_variation'], 'quadrature Q total variation')
                if q_tv < 0: raise ValueError('quadrature Q total variation must be nonnegative')
            dist_values, diagnostic = _distribution_metrics(distribution, has_latent=latent, protocol=protocol)
            values.update({key.replace('distribution.', 'distribution.train_mixture.', 1): value
                           for key, value in dist_values.items()})
            diagnostics.append({'run_id': identity, 'epoch': epoch, 'scope': DISTRIBUTION_SCOPE, **diagnostic})
            dependence = evaluation['latent_dependence']
            if dependence['has_latent'] is not latent:
                raise ValueError('latent-dependence flag differs from model')
            values['latent_dependence.rate'] = _number(dependence['rate'], 'rate')
            for kind in ('pooled', 'within_point'):
                for metric in ('delta_nll', 'absolute_probability_change'):
                    key = f'latent_dependence.{kind}.{metric}'
                    values[key] = _number(dependence[kind][metric]['mean'], key)
            if not latent and (evaluation.get('no_latent_control') is not True or
                               any(value != 0 for key, value in values.items() if key.startswith('latent_dependence.'))):
                raise ValueError('AR no-latent control must be exactly zero')
            checkpoints.append({'run_id': identity, 'model_id': model, 'seed': seed, 'epoch': epoch,
                                'sha256': checkpoint_hash,
                                'probe_sha256': evaluation['readout'].get('probe_sha256')})
            rows.extend({'entity': model, 'kind': 'trained_model', 'seed': seed, 'epoch': epoch,
                         'metric': metric, 'value': value,
                         'status': 'valid' if value is not None else 'unresolved_distribution'}
                        for metric, value in values.items())
        if record.get('status') != ('failed' if failed_epochs else 'complete'):
            raise ValueError('run status disagrees with its final evaluations')
        complete_runs += failed_epochs == 0
    baselines = report['baselines']
    if (set(baselines) != {'shared', 'random_encoder'} or set(baselines['shared']) != {'pca', 'direct'}
            or set(baselines['random_encoder']) != set(map(str, seeds))):
        raise ValueError('requires shared PCA/direct and all five random encoders')
    for entity, seed, readout in [('pca', None, baselines['shared']['pca']),
                                  ('direct', None, baselines['shared']['direct']),
                                  *(('random_encoder', seed, baselines['random_encoder'][str(seed)]) for seed in seeds)]:
        if readout.get('status') == 'failed':
            if not readout.get('failure'): raise ValueError('failed baseline needs a failure record')
            failures.append({'kind': 'baseline', 'entity': entity, 'seed': seed, 'epoch': None,
                             'failure': readout['failure']})
            suffixes = READOUT_SUFFIXES[:3] if entity == 'direct' else READOUT_SUFFIXES
            values = {f'readout.{split}.{suffix}': None for split in ('final', 'final_128_shots')
                      for suffix in suffixes}
        elif readout.get('status') == 'complete':
            values, count = readout_metrics(readout, direct=entity == 'direct')
            point_counts.add(count)
        else:
            raise ValueError('terminal report cannot hide a pending baseline')
        rows.extend({'entity': entity, 'kind': 'shared_baseline' if seed is None else 'random_baseline',
                     'seed': seed, 'epoch': None, 'metric': metric, 'value': value,
                     'status': 'valid' if value is not None else 'failed_baseline'}
                    for metric, value in values.items())
    if len(point_counts) > 1:
        raise ValueError('final models and baselines must use the same physical point count')
    unresolved = [item for item in diagnostics if not item['converged']]
    status = 'complete_with_failures' if failures else 'complete_with_unresolved' if unresolved else 'complete'
    if report['status'] != status:
        raise ValueError('final report status disagrees with failures or unresolved integrations')
    grouped = defaultdict(dict)
    for row in rows:
        grouped[(row['entity'], row['epoch'], row['metric'])][row['seed']] = row['value']
    aggregates = []
    for model in MODELS:
        for epoch in EPOCHS:
            for metric in metric_names(model != 'ar_w32'):
                aggregates.append({'entity': model, 'epoch': epoch, 'metric': metric,
                                   'direction': metric_direction(metric),
                                   **_seed_statistics(grouped[model, epoch, metric], seeds)})
    for split in ('final', 'final_128_shots'):
        for suffix in READOUT_SUFFIXES:
            metric = f'readout.{split}.{suffix}'
            aggregates.append({'entity': 'random_encoder', 'epoch': None, 'metric': metric,
                               'direction': metric_direction(metric),
                               **_seed_statistics(grouped['random_encoder', None, metric], seeds)})
    contrasts, contrast_rows = [], []
    def axis(entity, epoch, metric): return {'entity': entity, 'epoch': epoch, 'metric': metric}
    def add(family, panel, lhs, rhs, *, shared_reference=False, both_shared=False):
        identity = f'{family}:{panel}:' + ':'.join(str(side[key]) for side in (lhs, rhs)
                                                   for key in ('entity', 'epoch', 'metric'))
        a = grouped[lhs['entity'], lhs['epoch'], lhs['metric']]
        b = grouped[rhs['entity'], rhs['epoch'], rhs['metric']]
        ss = [None] if both_shared else seeds
        values = {}
        for seed in ss:
            av, bv = a.get(seed), b.get(None if shared_reference or both_shared else seed)
            values[seed] = av - bv if av is not None and bv is not None else None
        pairing = 'single_shared_reference' if both_shared else 'model_seed_minus_shared_reference' if shared_reference else 'same_training_seed'
        stats = _seed_statistics(values, ss)
        if both_shared:
            stats.update(mean=None, sample_sd_ddof1=None, shared_value=values[None])
        signs = {'negative': sum(v is not None and v < 0 for v in values.values()),
                 'zero': sum(v == 0 for v in values.values()),
                 'positive': sum(v is not None and v > 0 for v in values.values()),
                 'unavailable': sum(v is None for v in values.values())}
        contrasts.append({'contrast_id': identity, 'family': family, 'panel': panel, 'lhs': lhs, 'rhs': rhs,
                          'pairing': pairing, 'rhs_shared_reference': shared_reference or both_shared,
                          'shared_baseline': both_shared, 'direction': metric_direction(lhs['metric']),
                          'sign_counts': signs, **stats})
        contrast_rows.extend({'contrast_id': identity, 'family': family, 'panel': panel,
                              **{f'{name}_{key}': spec[key] for name, spec in (('lhs', lhs), ('rhs', rhs))
                                 for key in ('entity', 'epoch', 'metric')}, 'pairing': pairing, 'seed': seed,
                              'difference_left_minus_right': value,
                              'status': 'valid' if value is not None else 'unavailable'} for seed, value in values.items())
    for panel, _, left, right in PAIRS:
        for epoch in EPOCHS:
            for metric in metric_names():
                add('context', panel, axis(left, epoch, metric), axis(right, epoch, metric))
    for model in MODELS:
        for metric in metric_names(model != 'ar_w32'):
            add('budget_400_minus_200', 'fixed_checkpoints', axis(model, 400, metric), axis(model, 200, metric))
        for epoch in EPOCHS:
            if model != 'ar_w32':
                for suffix in READOUT_SUFFIXES:
                    add('shot_128_minus_256', 'frozen_map', axis(model, epoch, 'readout.final_128_shots.' + suffix),
                        axis(model, epoch, 'readout.final.' + suffix))
                for baseline in ('pca', 'direct', 'random_encoder'):
                    for suffix in READOUT_SUFFIXES[:3] if baseline == 'direct' else READOUT_SUFFIXES:
                        metric = 'readout.final.' + suffix
                        add('model_minus_baseline', 'final_256_shots', axis(model, epoch, metric),
                            axis(baseline, None, metric), shared_reference=baseline != 'random_encoder')
            for metric in ('delta_nll', 'absolute_probability_change'):
                add('within_point_minus_pooled', 'final_latent_sensitivity',
                    axis(model, epoch, 'latent_dependence.within_point.' + metric),
                    axis(model, epoch, 'latent_dependence.pooled.' + metric))
    for model in ('pca', 'direct', 'random_encoder'):
        for suffix in READOUT_SUFFIXES[:3] if model == 'direct' else READOUT_SUFFIXES:
            add('shot_128_minus_256', 'direct_statistic' if model == 'direct' else 'frozen_map',
                axis(model, None, 'readout.final_128_shots.' + suffix), axis(model, None, 'readout.final.' + suffix),
                both_shared=model != 'random_encoder')
    orders = []
    for panel, models in (('same_width', ('factorized_w32', 'short_w32', 'full_w32')),
                           ('matched_effective', ('factorized_w60', 'short_w43', 'full_w32'))):
        for epoch in EPOCHS:
            for metric in metric_names():
                for seed in seeds:
                    values = [grouped[model, epoch, metric].get(seed) for model in models]
                    orders.append({'panel': panel, 'epoch': epoch, 'metric': metric, 'seed': seed,
                                   'model_order': list(models), 'values': values, 'trend': _trend(values),
                                   'direction': metric_direction(metric)})
    summary = {'schema_version': 1, 'purpose': 'stage7_final_summary', 'status': status, 'final_test_used': True,
               'independent_training_seeds': seeds, 'registered_run_count': 30, 'completed_run_count': complete_runs,
               'registered_checkpoint_count': 60, 'completed_checkpoint_count': len(checkpoints),
               'physical_point_count': next(iter(point_counts), None), 'warmup_included': False,
               'checkpoint_roles': {'200': 'primary', '400': 'budget_sensitivity'},
               'failures': failures, 'unresolved_distribution_count': len(unresolved),
               'distribution_scope': DISTRIBUTION_SCOPE, 'distribution_diagnostics': diagnostics,
               'checkpoints': checkpoints, 'aggregates': aggregates, 'contrasts': contrasts,
               'context_order_diagnostics': orders,
               'shared_baselines': [row for row in rows if row['kind'] == 'shared_baseline'],
               'contrast_counts_by_family': dict(Counter(row['family'] for row in contrasts)),
               'interpretation': {
                   'readout_scope': 'fresh within-training-hull final points; no OOD claim; all maps frozen before evaluation',
                   'distribution_scope': 'saved Stage-5 training-parameter mixture, not final-point conditional generation',
                   'latent_scope': 'final snapshots; internal decoder sensitivity, not physical causality or exact mutual information',
                   'seeds': 'five training seeds; mean and sample SD ddof=1, not a confidence interval',
                   'missing': 'all registered seed identities retained; incomplete groups have no subset mean or SD',
                   'baselines': 'PCA/direct computed once; model-minus-shared-reference SD reflects model seed variation only',
                   'shots': '128 is a nested subset of the same 256 shots; maps not refitted; not independent measurement repeats',
                   'models': 'all six sealed core models at both fixed epochs; warmup excluded; no final-score selection',
                   'capacity': 'effective-count matching also changes width and is not perfect causal isolation',
                   'ordering': 'all signs and non-monotonic triples retained without imposing an expected direction'}}
    return summary, rows, contrast_rows


def summarize(input_dir, output_dir):
    input_dir, output = Path(input_dir).resolve(), Path(output_dir).resolve()
    if output.exists(): raise FileExistsError(f'summary output already exists: {output}')
    report = read_json(input_dir / 'results.json')
    from tools.run_stage7 import verify_seal
    seal_path = Path(report['paths']['seal'])
    seal, protocol, _ = verify_seal(seal_path)
    source = report['provenance']
    if source['seal_sha256'] != digest(seal_path) or source['source_sha256'] != seal['source_sha256']:
        raise ValueError('final report source/seal provenance differs')
    if source['core_results_sha256'] != digest(Path(report['paths']['core']) / 'results.json'):
        raise ValueError('final report core source digest differs')
    if source['final_data_manifest_sha256'] != digest(Path(report['paths']['data']) / 'manifest.json'):
        raise ValueError('final data manifest digest differs')
    completion = {key: value for key, value in report.items() if key not in ('runs', 'baselines', 'planned_runs')}
    completion['results_sha256'] = digest(input_dir / 'results.json')
    completion['runs'] = {identity: {key: value for key, value in record.items() if key != 'evaluations'}
                          for identity, record in report['runs'].items()}
    if read_json(input_dir / 'completion.json') != completion:
        raise ValueError('completion does not match the original final results')
    summary, rows, contrasts = summarize_report(report, protocol, seal['planned_runs'])
    summary['provenance'] = {**source, 'results_sha256': digest(input_dir / 'results.json'),
                             'completion_sha256': digest(input_dir / 'completion.json'),
                             'summary_script_sha256': digest(__file__),
                             'metric_helper_sha256': digest(ROOT / 'tools/summarize_stage5.py')}
    encoded = json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    output.mkdir(parents=True, exist_ok=False)
    (output / 'summary.json').write_text(encoded, encoding='utf-8')
    for name, fields, records in (('metrics.csv', METRIC_FIELDS, rows), ('contrasts.csv', CONTRAST_FIELDS, contrasts)):
        with (output / name).open('x', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader(); writer.writerows(records)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    summary = summarize(args.input, args.output)
    print(json.dumps({'status': summary['status'], 'completed_checkpoints': summary['completed_checkpoint_count'],
                      'final_test_used': True}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
