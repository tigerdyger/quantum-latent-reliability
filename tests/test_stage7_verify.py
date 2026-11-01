"""Independent final-analysis oracle checks using synthetic data only."""
from collections import defaultdict
import copy
import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from quantum_latent.experiment import initialize_model
from quantum_latent.probes import posterior_moment_features
from quantum_latent.protocol import json_bytes, sha256_bytes
from tests.test_stage7_summary import evaluate, SEEDS
from tools.run_stage7 import frozen_readout
from tools.summarize_stage7 import METRIC_FIELDS, CONTRAST_FIELDS
from tools.verify_stage7 import (Audit, check_distribution_provenance, check_final_artifacts,
                                check_latent_invariants, check_readout, check_summary,
                                digest, encoder_coordinates, expected_metric_direction,
                                independent_prediction, main)


def latent_fixture():
    return {'rate_per_point': [.1, .2, 0.], 'repeats': [
        {'original_nll_per_point': [1., 2., 3.],
         **{kind: {'delta_nll_per_point': [-.2, 0., .1],
                   'absolute_probability_change_per_point': [0., .2, 1.]}
            for kind in ('pooled', 'within_point')}} for _ in range(20)]}


class Stage7VerifierTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)

    def summary_fixture(self):
        summary, rows, contrasts = evaluate()
        groups = defaultdict(dict)
        for row in rows:
            groups[row['entity'], row['epoch'], row['metric']][row['seed']] = row['value']
        for filename, fields, records in (('metrics.csv', METRIC_FIELDS, rows),
                                         ('contrasts.csv', CONTRAST_FIELDS, contrasts)):
            with (self.directory / filename).open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader(); writer.writerows(records)
        return summary, groups

    def test_all_groups_contrasts_orders_and_csv_independently_recomputed(self):
        summary, groups = self.summary_fixture()
        audit = Audit()
        check_summary(summary, groups, SEEDS, audit, self.directory)
        self.assertEqual(audit.counts['aggregate_groups'], 242)
        self.assertEqual(audit.counts['contrast_groups'], 501)
        self.assertEqual(audit.counts['context_orders'], 420)
        self.assertEqual(audit.counts['csv_values_comparisons'], 3699)

    def test_duplicate_missing_and_wrong_summary_values_are_rejected(self):
        summary, groups = self.summary_fixture()
        mutations = [
            lambda s: s['aggregates'].append(s['aggregates'][0]),
            lambda s: s['contrasts'].pop(),
            lambda s: s['context_order_diagnostics'][0]['values'].pop(),
            lambda s: s['aggregates'][0].update(sample_sd_ddof1=123.),
            lambda s: s['shared_baselines'].append(s['shared_baselines'][0]),
            lambda s: s['contrasts'][0].update(pairing='unpaired'),
            lambda s: s.update(independent_training_seeds=[999]),
            lambda s: s.update(checkpoint_roles={'200': 'budget_sensitivity', '400': 'primary'}),
        ]
        for i, mutate in enumerate(mutations):
            changed = copy.deepcopy(summary); mutate(changed)
            with self.subTest(case=i), self.assertRaises(ValueError):
                check_summary(changed, groups, SEEDS, Audit(), self.directory)

    def test_all_summary_direction_labels_and_shared_identity_are_checked(self):
        summary, groups = self.summary_fixture()
        for key in ('aggregates', 'contrasts', 'context_order_diagnostics'):
            changed = copy.deepcopy(summary)
            changed[key][0]['direction'] = 'higher_error_is_better'
            with self.subTest(collection=key), self.assertRaisesRegex(ValueError, 'direction'):
                check_summary(changed, groups, SEEDS, Audit(), self.directory)
        for field, value in (('kind', 'trained_model'), ('status', 'failed')):
            changed = copy.deepcopy(summary)
            changed['shared_baselines'][0][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'kind/status'):
                check_summary(changed, groups, SEEDS, Audit(), self.directory)
        self.assertEqual(expected_metric_direction('latent_dependence.rate'),
                         'posterior_prior_KL_rate_no_quality_ordering')
        self.assertEqual(expected_metric_direction('latent_dependence.pooled.delta_nll'),
                         'perturbation_sensitivity_no_quality_ordering')
        self.assertEqual(expected_metric_direction('distribution.train_mixture.normalization_error'),
                         'numerical_diagnostic_not_model_quality')
        with self.assertRaisesRegex(ValueError, 'unregistered metric'):
            expected_metric_direction('distribution.final.kl_p_q')

    def test_signed_delta_nll_and_float32_roundoff_are_preserved(self):
        dependence = latent_fixture()
        epsilon = float(np.finfo(np.float32).eps)
        dependence['rate_per_point'][0] = -epsilon
        dependence['repeats'][0]['original_nll_per_point'][0] = -epsilon
        for kind in ('pooled', 'within_point'):
            dependence['repeats'][0][kind]['delta_nll_per_point'][0] = 0.
        dependence['repeats'][0]['pooled']['absolute_probability_change_per_point'][0] = 1. + epsilon
        before = copy.deepcopy(dependence)
        check_latent_invariants(dependence, 3)
        self.assertEqual(dependence, before)
        dependence['rate_per_point'][0] = -2. * epsilon
        with self.assertRaisesRegex(ValueError, 'KL rate: below legal'):
            check_latent_invariants(dependence, 3)

    def test_impossible_raw_latent_metrics_are_rejected(self):
        mutations = [
            (lambda d: d['rate_per_point'].__setitem__(2, -.25), 'KL rate'),
            (lambda d: d['repeats'][19]['original_nll_per_point'].__setitem__(2, -1.), 'Bernoulli NLL'),
            (lambda d: d['repeats'][19]['pooled']['absolute_probability_change_per_point'].__setitem__(2, 1.25), 'probability change'),
            (lambda d: d['repeats'][19]['within_point']['absolute_probability_change_per_point'].__setitem__(2, -.25), 'probability change'),
            (lambda d: d['repeats'][19]['pooled']['delta_nll_per_point'].__setitem__(2, -100.), 'implied shuffled Bernoulli NLL'),
            (lambda d: d['repeats'][19]['within_point']['delta_nll_per_point'].__setitem__(2, -100.), 'implied shuffled Bernoulli NLL'),
        ]
        for mutate, message in mutations:
            changed = latent_fixture(); mutate(changed)
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                check_latent_invariants(changed, 3)

    def test_all_raw_mc_matrices_require_twenty_by_accepted_points(self):
        mutations = [lambda d: d['rate_per_point'].pop(), lambda d: d['repeats'].pop()]
        mutations.append(lambda d: [row['original_nll_per_point'].pop() for row in d['repeats']])
        for kind in ('pooled', 'within_point'):
            for metric in ('delta_nll_per_point', 'absolute_probability_change_per_point'):
                mutations.append(lambda d, k=kind, m=metric: [row[k][m].pop() for row in d['repeats']])
        for i, mutate in enumerate(mutations):
            changed = latent_fixture(); mutate(changed)
            with self.subTest(case=i), self.assertRaises(ValueError):
                check_latent_invariants(changed, 3)

    def test_raw_mc_requires_finite_real_numbers(self):
        for value in (float('nan'), float('inf'), -float('inf'), '0.1'):
            changed = latent_fixture()
            changed['repeats'][19]['within_point']['delta_nll_per_point'][2] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                check_latent_invariants(changed, 3)
        changed['rate_per_point'] = [False, True, False]
        with self.assertRaisesRegex(ValueError, 'real numbers'):
            check_latent_invariants(changed, 3)

    def test_final_artifact_inventory_requires_exact_names_and_hashes(self):
        for name in ('manifest.json', 'samples.npz'):
            (self.directory / name).write_bytes(name.encode())
        receipt = {'artifacts_sha256': {p.name: digest(p) for p in self.directory.iterdir()}}
        check_final_artifacts(receipt, self.directory)
        mutations = [lambda table: table.pop('samples.npz'),
                     lambda table: table.update({'samples.npz': '0' * 64}),
                     lambda table: table.update({'invented.npz': '0' * 64})]
        for i, mutate in enumerate(mutations):
            changed = copy.deepcopy(receipt); mutate(changed['artifacts_sha256'])
            with self.subTest(case=i), self.assertRaisesRegex(ValueError, 'inventory'):
                check_final_artifacts(changed, self.directory)
        (self.directory / 'unrecorded.npz').write_bytes(b'new')
        with self.assertRaisesRegex(ValueError, 'inventory'):
            check_final_artifacts(receipt, self.directory)

    def test_distribution_attribution_requires_all_sealed_identities(self):
        distribution = {'synthetic_metric': .5}
        provenance = {'run_id': 'core-full_w32-seed1', 'epoch': 200,
                      'core_results_sha256': 'a' * 64,
                      'distribution_sha256': sha256_bytes(json_bytes(distribution))}
        check_distribution_provenance({'distribution_provenance': provenance}, distribution,
                                      provenance['run_id'], 200, 'a' * 64)
        for key, value in (('run_id', 'warmup-fake'), ('epoch', 400),
                           ('core_results_sha256', 'b' * 64), ('distribution_sha256', 'c' * 64)):
            changed = dict(provenance); changed[key] = value
            with self.subTest(field=key), self.assertRaisesRegex(ValueError, 'distribution provenance'):
                check_distribution_provenance({'distribution_provenance': changed}, distribution,
                                              provenance['run_id'], 200, 'a' * 64)
        with self.assertRaisesRegex(ValueError, 'distribution provenance'):
            check_distribution_provenance({}, distribution, provenance['run_id'], 200, 'a' * 64)

    def test_cli_forwards_optional_verification_revision(self):
        revision = self.directory / 'revision.json'
        output = self.directory / 'audit.json'
        with patch('tools.verify_stage7.verify', return_value={'status': 'verified', 'counts': {}}) as verify:
            main(['--input', str(self.directory), '--summary', str(self.directory),
                  '--output', str(output), '--revision', str(revision)])
        verify.assert_called_once_with(self.directory, self.directory, revision=revision)

    def test_csv_tampering_rejected(self):
        summary, groups = self.summary_fixture()
        path = self.directory / 'metrics.csv'
        with path.open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        rows[0]['value'] = str(float(rows[0]['value']) + .5)
        with path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=METRIC_FIELDS)
            writer.writeheader(); writer.writerows(rows)
        with self.assertRaisesRegex(ValueError, 'csv_values'):
            check_summary(summary, groups, SEEDS, Audit(), self.directory)

    def test_csv_scientific_identity_cannot_disagree_with_contrast_id(self):
        summary, groups = self.summary_fixture()
        path = self.directory / 'contrasts.csv'
        with path.open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        rows[0]['lhs_entity'] = 'warmup_fake_model'
        with path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=CONTRAST_FIELDS)
            writer.writeheader(); writer.writerows(rows)
        with self.assertRaisesRegex(ValueError, 'scientific identity'):
            check_summary(summary, groups, SEEDS, Audit(), self.directory)

    def test_actual_encoder_forward_and_frozen_map_scores(self):
        rng = np.random.default_rng(123)
        arrays = {'samples': rng.integers(0, 2, (3, 256, 8), dtype=np.uint8),
                  'point_ids': np.array(['synthetic-a', 'synthetic-b', 'synthetic-c']),
                  'targets': rng.normal(size=(3, 3))}
        model = initialize_model({'n': 8, 'latent_dim': 2, 'encoder_width': 32,
                                  'decoder_width': 32, 'context': 0}, 7)
        probe = {'schema': 'frozen_ridge_probe_v1', 'target_names': ['C1', 'C2', 'm2'],
                 'feature_mean': [0.] * 5, 'feature_scale': [1.] * 5,
                 'target_mean': [1., 2., 3.], 'target_scale': [.3, .4, .5],
                 'coefficients': rng.normal(size=(5, 3)).tolist(), 'intercept': [.1, .2, .3]}
        features = posterior_moment_features(model, arrays['samples'])
        low = posterior_moment_features(model, arrays['samples'][:, :128])
        readout = frozen_readout(probe, features, low, arrays)
        coordinates = encoder_coordinates(model, arrays['samples'])
        values = check_readout(readout, arrays, Audit(), probe=probe, coordinates=coordinates)
        self.assertEqual(len(values), 10)
        np.testing.assert_allclose(readout['predictions_by_point'], independent_prediction(probe, features))
        for field in ('probe_sha256', 'point_ids'):
            changed = copy.deepcopy(readout)
            changed[field] = 'wrong' if field == 'probe_sha256' else list(reversed(changed[field]))
            with self.subTest(field=field), self.assertRaises(ValueError):
                check_readout(changed, arrays, Audit(), probe=probe, coordinates=coordinates)
        readout['128_shot_final_frozen_map']['point_squared_errors'][0][0] += .3
        with self.assertRaisesRegex(ValueError, 'point_errors'):
            check_readout(readout, arrays, Audit(), probe=probe, coordinates=coordinates)


if __name__ == '__main__':
    unittest.main()
