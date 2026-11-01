"""Independent final-analysis oracle checks using synthetic data only."""
from collections import defaultdict
import copy
import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np

from quantum_latent.experiment import initialize_model
from quantum_latent.probes import posterior_moment_features
from tests.test_stage7_summary import evaluate, SEEDS
from tools.run_stage7 import frozen_readout
from tools.summarize_stage7 import METRIC_FIELDS, CONTRAST_FIELDS
from tools.verify_stage7 import (Audit, check_readout, check_summary, encoder_coordinates,
                                 expected_contrasts, independent_prediction)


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
