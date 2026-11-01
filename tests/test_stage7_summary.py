"""Synthetic final-analysis tests; no final Hamiltonian or measurement data are generated."""
import copy
import csv
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tests.test_stage5_summary import fixture as core_fixture, PROTOCOL, RUNS, SEEDS
from tools.summarize_stage7 import (
    DISTRIBUTION_SCOPE, digest, metric_direction, summarize, summarize_report,
)


def final_readout(original, direct=False):
    return {'status': 'complete', 'scores': {'final': copy.deepcopy(original['scores']['development_holdout'])},
            '128_shot_final' if direct else '128_shot_final_frozen_map':
                copy.deepcopy(original['128_shot_holdout' if direct else '128_shot_holdout_frozen_map']),
            'probe_sha256': 'c' * 64, 'features_by_point': [[999.]],
            'predictions_by_point': [[888.]], 'fitted_pca': {'components': [[777.]]}}


def fixture():
    core = core_fixture()
    result = {'purpose': 'stage7_final_evaluation', 'status': 'complete', 'final_test_used': True,
              'training_started': False, 'maps_refitted': False, 'distribution_scope': DISTRIBUTION_SCOPE,
              'final_data': {'accepted_points': 7},
              'planned_runs': copy.deepcopy(RUNS), 'runs': {}, 'baselines': {'shared': {}, 'random_encoder': {}}}
    for identity, old in core['runs'].items():
        record = {key: old[key] for key in ('status', 'variant', 'model_id', 'seed')}
        record['evaluations'] = {}
        for epoch in (200, 400):
            ev = copy.deepcopy(old['evaluations'][str(epoch)])
            ev.update(status='complete', distribution_scope=DISTRIBUTION_SCOPE)
            if old['model_id'] != 'ar_w32': ev['readout'] = final_readout(ev['readout'])
            record['evaluations'][str(epoch)] = ev
        result['runs'][identity] = record
    for entity, old in core['baselines']['shared'].items():
        result['baselines']['shared'][entity] = final_readout(old, direct=entity == 'direct')
    for seed, old in core['baselines']['random_encoder'].items():
        result['baselines']['random_encoder'][seed] = final_readout(old)
    return result


def evaluate(report=None):
    return summarize_report(fixture() if report is None else report, PROTOCOL, RUNS)


def aggregate(summary, entity='factorized_w32', epoch=200, metric='readout.final.rmse.C1'):
    return next(row for row in summary['aggregates'] if
                (row['entity'], row['epoch'], row['metric']) == (entity, epoch, metric))


def contrast(summary, family='context', lhs='full_w32', rhs='factorized_w32', epoch=200,
             metric='readout.final.rmse.C1'):
    return next(row for row in summary['contrasts'] if row['family'] == family
                and row['lhs'] == {'entity': lhs, 'epoch': epoch, 'metric': metric}
                and row['rhs']['entity'] == rhs)


def write_fixture(root):
    report = fixture()
    input_dir = root / 'input'
    core_dir, data_dir = root / 'core', root / 'data'
    for directory in (input_dir, core_dir, data_dir): directory.mkdir()
    (core_dir / 'results.json').write_text('{"synthetic":true}\n')
    (data_dir / 'manifest.json').write_text('{"synthetic":true}\n')
    seal_path = root / 'seal.json'
    seal = {'planned_runs': copy.deepcopy(RUNS), 'source_sha256': {'synthetic': 'd' * 64}}
    seal_path.write_text(json.dumps(seal))
    report['paths'] = {'seal': str(seal_path), 'core': str(core_dir), 'data': str(data_dir)}
    report['provenance'] = {'seal_sha256': digest(seal_path), 'source_sha256': seal['source_sha256'],
                            'core_results_sha256': digest(core_dir / 'results.json'),
                            'final_data_manifest_sha256': digest(data_dir / 'manifest.json')}
    (input_dir / 'results.json').write_text(json.dumps(report))
    receipt = {key: value for key, value in report.items() if key not in ('runs', 'baselines', 'planned_runs')}
    receipt['results_sha256'] = digest(input_dir / 'results.json')
    receipt['runs'] = {identity: {key: value for key, value in record.items() if key != 'evaluations'}
                       for identity, record in report['runs'].items()}
    (input_dir / 'completion.json').write_text(json.dumps(receipt))
    return input_dir, seal


class Stage7SummaryTests(unittest.TestCase):
    def test_full_registered_inventory_and_compact_export(self):
        summary, rows, contrasts = evaluate()
        self.assertEqual(summary['registered_run_count'], 30)
        self.assertEqual(summary['completed_checkpoint_count'], 60)
        self.assertEqual(len(summary['aggregates']), 242)
        self.assertEqual(len(summary['contrasts']), 501)
        self.assertEqual(len(summary['context_order_diagnostics']), 420)
        self.assertEqual(summary['contrast_counts_by_family'], {
            'context': 168, 'budget_400_minus_200': 116, 'shot_128_minus_256': 63,
            'model_minus_baseline': 130, 'within_point_minus_pooled': 24})
        self.assertEqual(len({row['contrast_id'] for row in summary['contrasts']}), 501)
        self.assertEqual(len(rows), 1226)
        self.assertEqual(len(contrasts), 2473)
        for forbidden in ('coefficients', 'features_by_point', 'predictions_by_point', 'fitted_pca', 'log_probabilities'):
            self.assertNotIn(forbidden, json.dumps(summary))
        self.assertTrue(summary['final_test_used'])
        self.assertFalse(summary['warmup_included'])

    def test_five_seed_pairing_uses_differences_and_sample_sd(self):
        summary, _, _ = evaluate()
        row = contrast(summary)
        self.assertEqual([item['value'] for item in row['seed_values']], [1, 2, 3, 4, 5])
        self.assertEqual(row['mean'], 3.)
        self.assertAlmostEqual(row['sample_sd_ddof1'], math.sqrt(2.5))
        self.assertEqual(row['sign_counts'], {'negative': 0, 'zero': 0, 'positive': 5, 'unavailable': 0})
        self.assertEqual(aggregate(summary)['n_expected'], 5)
        self.assertEqual([item['seed'] for item in aggregate(summary)['seed_values']], SEEDS)

    def test_shared_references_are_not_five_independent_baselines(self):
        summary, rows, _ = evaluate()
        direct = [row for row in rows if row['entity'] == 'direct' and row['metric'] == 'readout.final.rmse.C1']
        self.assertEqual(len(direct), 1)
        self.assertIsNone(direct[0]['seed'])
        self.assertEqual(len(summary['shared_baselines']), 16)
        self.assertFalse(any(row['entity'] in ('pca', 'direct') for row in summary['aggregates']))
        row = contrast(summary, family='model_minus_baseline', lhs='factorized_w32', rhs='direct')
        self.assertEqual(row['pairing'], 'model_seed_minus_shared_reference')
        self.assertTrue(row['rhs_shared_reference'])
        self.assertAlmostEqual(row['mean'], 2.9)
        self.assertAlmostEqual(row['sample_sd_ddof1'], math.sqrt(2.5))
        shot = contrast(summary, family='shot_128_minus_256', lhs='direct', rhs='direct', epoch=None,
                        metric='readout.final_128_shots.rmse.C1')
        self.assertIsNone(shot['mean'])
        self.assertIsNone(shot['sample_sd_ddof1'])
        self.assertEqual(shot['shared_value'], 0.)

    def test_failed_epoch_keeps_other_epoch_without_partial_mean(self):
        report = fixture()
        run = report['runs'][RUNS[0]['run_id']]
        run['status'] = 'failed'
        run['evaluations']['200'] = {'status': 'failed', 'epoch': 200, 'failure': {'error': 'synthetic'}}
        report['status'] = 'complete_with_failures'
        summary, _, _ = evaluate(report)
        self.assertEqual(summary['completed_checkpoint_count'], 59)
        self.assertEqual(summary['completed_run_count'], 29)
        self.assertEqual(len(summary['failures']), 1)
        self.assertEqual(aggregate(summary)['missing_seeds'], [SEEDS[0]])
        self.assertIsNone(aggregate(summary)['mean'])
        self.assertIsNone(contrast(summary)['sample_sd_ddof1'])
        self.assertEqual(aggregate(summary, epoch=400)['status'], 'complete')
        order = next(row for row in summary['context_order_diagnostics'] if row['epoch'] == 200
                     and row['seed'] == SEEDS[0] and row['metric'] == 'readout.final.rmse.C1')
        self.assertEqual(order['trend'], 'unavailable')
        self.assertIsNone(order['values'][0])

    def test_failed_baseline_is_recorded_and_cannot_create_subset_statistics(self):
        for entity in ('direct', 'pca', 'random_encoder'):
            report = fixture()
            failed = {'status': 'failed', 'failure': {'error': 'synthetic baseline failure'}}
            if entity == 'random_encoder': report['baselines'][entity][str(SEEDS[0])] = failed
            else: report['baselines']['shared'][entity] = failed
            report['status'] = 'complete_with_failures'
            summary, rows, _ = evaluate(report)
            with self.subTest(entity=entity):
                self.assertEqual(summary['completed_checkpoint_count'], 60)
                self.assertEqual(summary['failures'][0]['kind'], 'baseline')
                row = contrast(summary, family='model_minus_baseline', lhs='factorized_w32', rhs=entity)
                self.assertIsNone(row['mean'])
                self.assertIsNone(row['sample_sd_ddof1'])
                self.assertEqual(row['n_valid'], 4 if entity == 'random_encoder' else 0)
                self.assertTrue(any(row['entity'] == entity and row['status'] == 'failed_baseline' for row in rows))

    def test_all_failures_preserve_registered_axes_and_accepted_point_count(self):
        report = fixture()
        report['status'] = 'complete_with_failures'
        for record in report['runs'].values():
            record['status'] = 'failed'
            for epoch in (200, 400):
                record['evaluations'][str(epoch)] = {'status': 'failed', 'epoch': epoch,
                                                     'failure': {'error': 'synthetic all-fail case'}}
        for group in report['baselines'].values():
            for identity in group:
                group[identity] = {'status': 'failed', 'failure': {'error': 'synthetic all-fail case'}}
        summary, rows, _ = evaluate(report)
        self.assertEqual(summary['physical_point_count'], 7)
        self.assertEqual(summary['completed_run_count'], 0)
        self.assertEqual(summary['completed_checkpoint_count'], 0)
        self.assertEqual(len(summary['failures']), 67)
        self.assertEqual(len(summary['aggregates']), 242)
        self.assertTrue(all(row['mean'] is None and row['n_valid'] == 0 for row in summary['aggregates']))
        self.assertTrue(all(row['mean'] is None and row['n_valid'] == 0 for row in summary['contrasts']))
        self.assertTrue(all(row['trend'] == 'unavailable' for row in summary['context_order_diagnostics']))
        self.assertTrue(all(row['value'] is None for row in rows))

    def test_scoring_count_must_match_declared_final_bank_count(self):
        for count in (8, 0, -1, True, 7.0, '7'):
            report = fixture()
            report['final_data']['accepted_points'] = count
            with self.subTest(count=count), self.assertRaises(ValueError): evaluate(report)

    def test_unresolved_training_mixture_does_not_become_final_distribution_fit(self):
        report = fixture()
        report['status'] = 'complete_with_unresolved'
        dist = report['runs'][RUNS[0]['run_id']]['evaluations']['200']['distribution']
        template = dist['history'][0]
        dist.update(status='unresolved_integral', converged=False, selected_order=None, log_probabilities=None)
        dist['history'] = []
        for i, order in enumerate(PROTOCOL['distribution_evaluation']['quadrature_orders']):
            item = copy.deepcopy(template)
            item.update(order=order, consecutive_passes=0, comparison=None if i == 0 else
                        {'kl_absolute_change': 0., 'q_total_variation': .1, 'passed': False})
            item['metrics']['kl_p_q'] = 99999.
            dist['history'].append(item)
        summary, rows, _ = evaluate(report)
        self.assertEqual(summary['distribution_scope'], DISTRIBUTION_SCOPE)
        self.assertEqual(summary['unresolved_distribution_count'], 1)
        self.assertIsNone(aggregate(summary, metric='distribution.train_mixture.kl_p_q')['mean'])
        self.assertEqual(aggregate(summary)['n_valid'], 5)
        self.assertFalse(any(row['value'] == 99999. for row in rows))
        self.assertTrue(all(row['metric'].startswith('distribution.train_mixture.') for row in rows
                            if row['metric'].startswith('distribution.')))

    def test_nonmonotonicity_and_negative_counterexamples_are_retained(self):
        report = fixture()
        short = next(run for run in report['runs'].values() if run['model_id'] == 'short_w32' and run['seed'] == SEEDS[0])
        full = next(run for run in report['runs'].values() if run['model_id'] == 'full_w32' and run['seed'] == SEEDS[0])
        short['evaluations']['200']['readout']['scores']['final']['rmse']['C1'] = 100.
        full['evaluations']['200']['readout']['scores']['final']['rmse']['C1'] = .1
        summary, _, _ = evaluate(report)
        order = next(row for row in summary['context_order_diagnostics'] if row['panel'] == 'same_width'
                     and row['epoch'] == 200 and row['seed'] == SEEDS[0] and row['metric'] == 'readout.final.rmse.C1')
        self.assertEqual(order['values'], [1, 100., .1])
        self.assertEqual(order['trend'], 'non_monotonic')
        self.assertEqual(contrast(summary)['sign_counts']['negative'], 1)
        self.assertEqual(contrast(summary)['seed_values'][0]['value'], -.9)

    def test_budget_shots_and_latent_sensitivity_difference_directions(self):
        report = fixture()
        ev = report['runs'][RUNS[0]['run_id']]['evaluations']
        ev['400']['readout']['scores']['final']['rmse']['C1'] += 5.
        ev['200']['readout']['128_shot_final_frozen_map']['rmse']['C1'] += 2.
        ev['200']['latent_dependence']['within_point']['delta_nll']['mean'] -= 1.
        summary, _, _ = evaluate(report)
        budget = contrast(summary, family='budget_400_minus_200', lhs='factorized_w32', rhs='factorized_w32', epoch=400)
        self.assertEqual(budget['seed_values'][0]['value'], 5.)
        shots = contrast(summary, family='shot_128_minus_256', lhs='factorized_w32', rhs='factorized_w32',
                         metric='readout.final_128_shots.rmse.C1')
        self.assertEqual(shots['seed_values'][0]['value'], 2.)
        sensitivity = contrast(summary, family='within_point_minus_pooled', lhs='factorized_w32', rhs='factorized_w32',
                               metric='latent_dependence.within_point.delta_nll')
        self.assertEqual(sensitivity['seed_values'][0]['value'], -1.)
        self.assertIn('no_quality_ordering', sensitivity['direction'])
        self.assertIn('no_quality_ordering', metric_direction('latent_dependence.rate'))

    def test_invalid_inventory_pending_scope_ar_and_scores_are_rejected(self):
        for change in ('missing_run', 'warmup', 'pending', 'epoch', 'scope', 'ar', 'baseline', 'count', 'nan', 'status',
                       'training', 'refitting', 'top_scope'):
            report = fixture()
            record = report['runs'][RUNS[0]['run_id']]
            ev = record['evaluations']['200']
            if change == 'missing_run': del report['runs'][RUNS[0]['run_id']]
            if change == 'warmup': record['variant'] = 'warmup'
            if change == 'pending': ev['status'] = 'pending'
            if change == 'epoch': ev['epoch'] = 400
            if change == 'scope': ev['distribution_scope'] = 'final_parameter_mixture'
            if change == 'ar':
                ar = next(r for r in report['runs'].values() if r['model_id'] == 'ar_w32')
                ar['evaluations']['200']['latent_dependence']['rate'] = 1.
            if change == 'baseline': report['baselines']['random_encoder'].pop(str(SEEDS[0]))
            if change == 'count': ev['readout']['scores']['final']['n_points'] = 100
            if change == 'nan': ev['readout']['scores']['final']['rmse']['C1'] = float('nan')
            if change == 'status': report['status'] = 'complete_with_failures'
            if change == 'training': report['training_started'] = True
            if change == 'refitting': report['maps_refitted'] = True
            if change == 'top_scope': report['distribution_scope'] = 'final_parameter_mixture'
            with self.subTest(change=change), self.assertRaises(ValueError): evaluate(report)

    def test_cli_export_checks_provenance_csv_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_dir, seal = write_fixture(root)
            output = root / 'summary'
            with patch('tools.run_stage7.verify_seal', return_value=(seal, PROTOCOL, {})):
                summary = summarize(input_dir, output)
                self.assertEqual(summary['status'], 'complete')
                for name, expected in (('metrics.csv', 1226), ('contrasts.csv', 2473)):
                    with (output / name).open(newline='') as stream:
                        self.assertEqual(len(list(csv.DictReader(stream))), expected)
                with self.assertRaises(FileExistsError): summarize(input_dir, output)
            self.assertEqual(summary['provenance']['results_sha256'], digest(input_dir / 'results.json'))

    def test_cli_rejects_result_receipt_source_and_data_corruption(self):
        for change in ('results', 'receipt', 'seal', 'core', 'data', 'source'):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                input_dir, seal = write_fixture(root)
                if change == 'results':
                    with (input_dir / 'results.json').open('a') as stream: stream.write('\n')
                elif change == 'receipt':
                    receipt = json.loads((input_dir / 'completion.json').read_text())
                    receipt['status'] = 'failed'
                    (input_dir / 'completion.json').write_text(json.dumps(receipt))
                elif change == 'seal':
                    with (root / 'seal.json').open('a') as stream: stream.write('\n')
                elif change in ('core', 'data'):
                    path = root / change / ('results.json' if change == 'core' else 'manifest.json')
                    with path.open('a') as stream: stream.write('\n')
                else: seal['source_sha256'] = {}
                with patch('tools.run_stage7.verify_seal', return_value=(seal, PROTOCOL, {})), self.assertRaises(ValueError):
                    summarize(input_dir, root / 'summary')
                self.assertFalse((root / 'summary').exists())


if __name__ == '__main__':
    unittest.main()
