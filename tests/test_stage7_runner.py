"""Final-stage boundary tests use temporary synthetic fixtures, never final points."""
import contextlib
import copy
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import torch

from quantum_latent.experiment import initialize_model
from quantum_latent.probes import fit_ridge_probe, posterior_moment_features
from quantum_latent.protocol import planned_runs
from tools import run_stage7 as stage7


class Stage7RunnerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.freeze = self.root / 'freeze'
        shutil.copytree(stage7.ROOT / 'work/stage4-frozen-v1.0', self.freeze)
        self.protocol = stage7.read_json(self.freeze / 'protocol-v1.0.json')
        self.runs = [r for r in planned_runs(self.protocol) if r['variant'] == 'core']
        self.core = self.root / 'core'; self.core.mkdir()
        self.development = self.root / 'development'; self.development.mkdir()
        for name in ('arrays.npz', 'manifest.json', 'protocol.json'):
            (self.development / name).write_bytes(b'synthetic fixture only')
        self.erratum = self.root / 'erratum.json'; self.erratum.write_text('{}')
        self.pretest = self.root / 'pretest.json'
        sources_patch = patch.object(stage7, 'SOURCE_FILES', ('tools/run_stage7.py',))
        sources_patch.start(); self.addCleanup(sources_patch.stop)
        self.receipt = {'status': 'passed', 'final_test_used': False,
            'source_hashes': stage7.source_hashes(),
            'current_suite': {'command': 'synthetic unit fixture', 'exit_code': 0},
            'pilot_regression': {'command': 'synthetic pilot fixture', 'exit_code': 0}}
        stage7.write_json(self.pretest, self.receipt)
        probe = {'fixture': 'same sealed map object'}
        self.core_report = {'runs': {}, 'baselines': {'shared': {'pca': {
            'fitted_pca': {'fixture': 'saved transform'}, 'frozen_probe': probe}},
            'random_encoder': {str(s): {'frozen_probe': probe} for s in self.protocol['training']['training_seed_ids']}}}
        for r in self.runs:
            folder = self.core / 'runs' / r['run_id']; folder.mkdir(parents=True)
            evaluations = {}
            for epoch in stage7.EPOCHS:
                checkpoint = folder / f'epoch-{epoch:06d}.pt'
                checkpoint.write_bytes(f'{r["run_id"]}/{epoch}'.encode())
                evaluations[str(epoch)] = {'epoch': epoch, 'checkpoint_sha256': stage7.digest(checkpoint),
                    'readout': {'frozen_probe': probe}, 'distribution': {'converged': True, 'fixture': True}}
            self.core_report['runs'][r['run_id']] = {'evaluations': evaluations}
        stage7.write_json(self.core / 'results.json', self.core_report)
        (self.core / 'completion.json').write_text('{}')
        (self.core / 'run_stage5.source.py').write_text('# synthetic source fixture\n')
        self.checked = {'dataset_id': 'synthetic-development'}
        inputs_patch = patch.object(stage7, '_core_inputs', side_effect=lambda **kw:
            (self.protocol, self.runs, self.core_report, self.checked))
        inputs_patch.start(); self.addCleanup(inputs_patch.stop)

    def seal(self, output='seal'):
        folder = self.root / output
        stage7.freeze_final(self.freeze, self.erratum, self.development,
                            self.core, self.pretest, folder)
        return folder / 'seal.json'

    def test_seal_covers_all_core_checkpoints_and_maps_without_final_loader(self):
        fake = types.ModuleType('quantum_latent.final_data')
        with patch.dict(sys.modules, {'quantum_latent.final_data': fake}):
            path = self.seal()
        seal, protocol, report = stage7.verify_seal(path)
        self.assertEqual(len(seal['checkpoint_sha256']), 30)
        self.assertEqual(sum(map(len, seal['checkpoint_sha256'].values())), 60)
        self.assertEqual(len(seal['map_sha256']), 57)
        self.assertFalse(seal['final_test_used'])
        self.assertFalse(seal['warmup_final_test_eligible'])
        self.assertTrue(all(r['variant'] == 'core' for r in seal['planned_runs']))
        self.assertEqual(seal['evaluation_epochs'], [200, 400])
        self.assertEqual((path.parent / 'source/tools/run_stage7.py').read_bytes(),
                         Path(stage7.__file__).read_bytes())

    def test_seal_refuses_stale_or_unpassed_pretest(self):
        cases = [('status', 'failed'), ('final_test_used', True), ('source_hashes', {})]
        for key, value in cases:
            bad = copy.deepcopy(self.receipt); bad[key] = value
            stage7.write_json(self.pretest, bad)
            with self.subTest(key=key), self.assertRaises(ValueError): self.seal()
        for name in ('current_suite', 'pilot_regression'):
            for value in (1, True, None):
                bad = copy.deepcopy(self.receipt); bad[name]['exit_code'] = value
                stage7.write_json(self.pretest, bad)
                with self.subTest(name=name, value=value), self.assertRaises(ValueError): self.seal()
        self.assertFalse((self.root / 'seal').exists())

    def test_seal_refuses_overwrite_without_modifying_original(self):
        path = self.seal(); before = path.read_bytes()
        with self.assertRaises(ValueError): self.seal()
        self.assertEqual(path.read_bytes(), before)

    def test_verify_rejects_changed_inputs_and_snapshot_before_final_io(self):
        path = self.seal()
        for file in (self.development/'arrays.npz', self.core/'results.json', self.pretest,
                     self.erratum, self.freeze/'draft.json', path.parent/'source/tools/run_stage7.py',
                     self.core/'runs'/self.runs[0]['run_id']/'epoch-000200.pt'):
            original = file.read_bytes(); file.write_bytes(original + b'\n')
            with self.subTest(file=file.name), self.assertRaises(ValueError): stage7.verify_seal(path)
            file.write_bytes(original)
        self.assertEqual(stage7.verify_seal(path)[0]['status'], 'sealed_before_final_evaluation')

    def test_verify_rejects_omitted_or_changed_inventory_and_maps(self):
        path = self.seal(); original = stage7.read_json(path)
        for key, value in [('source_sha256', {}), ('map_sha256', {}), ('planned_runs', self.runs[:1]),
                           ('checkpoint_sha256', {}), ('evaluation_epochs', [400])]:
            changed = copy.deepcopy(original); changed[key] = value
            stage7.write_json(path, changed)
            with self.subTest(key=key), self.assertRaises(ValueError): stage7.verify_seal(path)
        stage7.write_json(path, original)
        self.core_report['baselines']['shared']['pca']['fitted_pca']['fixture'] = 'changed map'
        with self.assertRaisesRegex(ValueError, 'inputs changed'): stage7.verify_seal(path)

    def test_pretest_source_and_environment_changes_are_rejected(self):
        path = self.seal()
        with patch.object(stage7, 'source_hashes', return_value={'tools/run_stage7.py': '0'*64}), \
                self.assertRaisesRegex(ValueError, 'source changed'):
            stage7.verify_seal(path)
        changed = stage7.environment(); changed['torch'] = 'changed'
        with patch.object(stage7, 'environment', return_value=changed), \
                self.assertRaisesRegex(ValueError, 'environment changed'):
            stage7.verify_seal(path)

    def revision(self, path, after):
        before = stage7.read_json(path)['source_sha256']
        revision = {'schema': 'stage7_post_final_verification_revision_v1',
            'purpose': 'artifact_verification_only', 'repair_id': 'stage7-audit-fix-20261101',
            'finding_ids': ['S7-A01', 'S7-A02', 'S7-A03', 'S7-A04'],
            'original_seal_sha256': stage7.digest(path), 'original_source_sha256': before,
            'verification_source_sha256': after,
            'changed_source_files': sorted(k for k in before if before[k] != after[k])}
        target = self.root / 'revision.json'
        stage7.write_json(target, revision)
        return target, revision

    def test_explicit_revision_audits_old_inputs_without_rewriting_pretest_or_seal(self):
        path = self.seal()
        old_seal, old_pretest = path.read_bytes(), self.pretest.read_bytes()
        changed = {'tools/run_stage7.py': 'f' * 64}
        revision, _ = self.revision(path, changed)
        with patch.object(stage7, 'source_hashes', return_value=changed):
            stage7.verify_seal(path, verification_revision=revision)
            with self.assertRaisesRegex(ValueError, 'source changed'):
                stage7.verify_seal(path)
            # A valid repair record does not authorize new evaluation with old seal.
            module = self.mock_final_module()
            with patch.dict(sys.modules, {'quantum_latent.final_data': module}), \
                    patch.object(module, 'save_final_bank') as generate, \
                    self.assertRaisesRegex(ValueError, 'source changed'):
                stage7.evaluate_final(path, self.root/'final', self.root/'result')
            generate.assert_not_called()
            snapshot = path.parent / 'source/tools/run_stage7.py'
            snapshot.write_bytes(snapshot.read_bytes() + b'\n')
            with self.assertRaisesRegex(ValueError, 'snapshot changed'):
                stage7.verify_seal(path, verification_revision=revision)
        self.assertEqual(path.read_bytes(), old_seal)
        self.assertEqual(self.pretest.read_bytes(), old_pretest)

    def test_revision_rejects_wrong_scope_inventories_and_hashes(self):
        path = self.seal()
        changed = {'tools/run_stage7.py': 'f' * 64}
        target, good = self.revision(path, changed)
        mutations = [
            lambda r: r.update(purpose='new_final_evaluation'),
            lambda r: r.update(repair_id='unreviewed'),
            lambda r: r.update(finding_ids=[]),
            lambda r: r.update(original_seal_sha256='0' * 64),
            lambda r: r.update(original_source_sha256={}),
            lambda r: r.update(verification_source_sha256={}),
            lambda r: r['verification_source_sha256'].update(extra='0' * 64),
            lambda r: r.update(changed_source_files=[]),
            lambda r: r.update(changed_source_files=['quantum_latent/models.py']),
        ]
        with patch.object(stage7, 'source_hashes', return_value=changed):
            for i, mutation in enumerate(mutations):
                altered = copy.deepcopy(good); mutation(altered)
                stage7.write_json(target, altered)
                with self.subTest(case=i), self.assertRaises(ValueError):
                    stage7.verify_seal(path, verification_revision=target)
            with self.assertRaises(FileNotFoundError):
                stage7.verify_seal(path, verification_revision=self.root/'missing.json')
            target.write_text('{broken-json')
            with self.assertRaises(ValueError):
                stage7.verify_seal(path, verification_revision=target)

    def test_revision_cannot_expand_source_change_allowlist(self):
        with patch.object(stage7, 'SOURCE_FILES', ('tools/run_stage7.py', 'quantum_latent/models.py')):
            receipt = copy.deepcopy(self.receipt); receipt['source_hashes'] = stage7.source_hashes()
            stage7.write_json(self.pretest, receipt)
            path = self.seal()
            changed = dict(receipt['source_hashes']); changed['quantum_latent/models.py'] = 'f' * 64
            revision, _ = self.revision(path, changed)
            with patch.object(stage7, 'source_hashes', return_value=changed), \
                    self.assertRaisesRegex(ValueError, 'outside the audited repair scope'):
                stage7.verify_seal(path, verification_revision=revision)

    def synthetic_final(self):
        rng = np.random.default_rng(17)
        return {'samples': rng.integers(0, 2, (2, 256, 8), dtype=np.int8),
                'point_ids': np.asarray(['synthetic-a', 'synthetic-b']),
                'targets': np.asarray([[.1,.2,.3],[.4,.5,.6]])}

    def test_frozen_readout_preserves_map_and_uses_training_target_scale(self):
        rng = np.random.default_rng(31)
        features, targets = rng.normal(size=(8,5)), rng.normal(size=(8,3))
        probe = fit_ridge_probe(features[:5], targets[:5], features[5:], targets[5:])
        before = copy.deepcopy(probe)
        arrays = self.synthetic_final()
        with patch('quantum_latent.probes.fit_ridge_probe', side_effect=AssertionError('no fitting')):
            out = stage7.frozen_readout(probe, features[:2], features[2:4], arrays)
        self.assertEqual(probe, before)
        self.assertEqual(out['probe_sha256'], stage7.object_sha256(probe))
        self.assertEqual(set(out['scores']), {'final'})
        self.assertNotIn('frozen_probe', out)
        pred = np.asarray(out['predictions_by_point'])
        expected = np.sqrt(((pred - arrays['targets'])**2).mean(0)) / probe['target_scale']
        self.assertAlmostEqual(out['scores']['final']['mean_standardized_rmse'], expected.mean())

    def test_checkpoint_evaluation_reuses_distribution_without_integration_or_fit(self):
        run = self.runs[0]; epoch = 200
        model = initialize_model(run['model_config'], run['seeds']['initialization'])
        checkpoint = self.root/'synthetic-state.pt'
        torch.save({'epoch': epoch, 'model_state': model.state_dict()}, checkpoint)
        arrays = self.synthetic_final()
        rng = np.random.default_rng(32)
        x = rng.normal(size=(8,5)); y = rng.normal(size=(8,3))
        probe = fit_ridge_probe(x[:5], y[:5], x[5:], y[5:])
        old = {'readout': {'frozen_probe': probe}, 'distribution': {'fixture': [1,2,3], 'converged': True}}
        dependence = {'fixture': 'samples only'}
        with patch.object(stage7, 'latent_dependence', return_value=dependence) as effect, \
                patch('quantum_latent.probes.fit_ridge_probe', side_effect=AssertionError('no fitting')), \
                patch('quantum_latent.evaluation.converged_marginal', side_effect=AssertionError('no integration')):
            out = stage7.evaluate_checkpoint(run, epoch, checkpoint, old, arrays, self.protocol, 'c'*64)
        self.assertEqual(out['distribution'], old['distribution'])
        self.assertIsNot(out['distribution'], old['distribution'])
        self.assertEqual(out['distribution_scope'], stage7.DISTRIBUTION_SCOPE)
        self.assertEqual(effect.call_args.args[1].shape, (2,256,8))
        self.assertEqual(effect.call_args.kwargs, {'seed': run['seeds']['evaluation'], 'mc_repeats': 20})
        self.assertEqual(set(out['readout']['scores']), {'final'})

    def mock_final_module(self):
        arrays = self.synthetic_final()
        module = types.ModuleType('quantum_latent.final_data')
        def save(protocol, output, seal_sha):
            output.mkdir(parents=True, exist_ok=False)
            np.savez(output/'arrays.npz', **arrays)
            manifest = {'seal_sha256': seal_sha, 'registered_points': 2, 'accepted_points': 2, 'rejected_count': 0}
            stage7.write_json(output/'manifest.json', manifest)
            return arrays, manifest
        def load(protocol, output, seal_sha):
            manifest = stage7.read_json(output/'manifest.json')
            self.assertEqual(manifest['seal_sha256'], seal_sha)
            return arrays, manifest
        module.save_final_bank, module.load_final_bank = save, load
        return module

    def test_evaluate_rejects_seal_drift_before_final_loader(self):
        path = self.seal()
        with (self.core/'results.json').open('a') as f: f.write('\n')
        module = self.mock_final_module()
        with patch.dict(sys.modules, {'quantum_latent.final_data': module}), \
                patch.object(module, 'save_final_bank') as generate, self.assertRaises(ValueError):
            stage7.evaluate_final(path, self.root/'final', self.root/'result')
        generate.assert_not_called()
        report = stage7.read_json(self.root/'result/results.json')
        self.assertFalse(report['final_test_used'])
        self.assertEqual(report['status'], 'failed')

    def test_evaluate_retains_all_identities_and_per_epoch_failure_without_training(self):
        path = self.seal(); module = self.mock_final_module()
        first_id = self.runs[0]['run_id']
        def checkpoint(run, epoch, *args):
            if run['run_id'] == first_id and epoch == 200: raise RuntimeError('synthetic failed epoch')
            return {'status':'complete','epoch':epoch,'fixture':True}
        with patch.dict(sys.modules, {'quantum_latent.final_data':module}), \
                patch.object(stage7, 'evaluate_baseline', return_value={'status':'complete'}), \
                patch.object(stage7, 'evaluate_checkpoint', side_effect=checkpoint) as evaluate, \
                patch('quantum_latent.experiment.train_epochs', side_effect=AssertionError('no training')), \
                contextlib.redirect_stdout(io.StringIO()):
            report = stage7.evaluate_final(path, self.root/'final', self.root/'result')
        self.assertEqual(evaluate.call_count, 60)
        self.assertEqual(len(report['runs']), 30)
        self.assertEqual(report['status'], 'complete_with_failures')
        self.assertEqual(report['runs'][first_id]['status'], 'failed')
        self.assertEqual(report['runs'][first_id]['evaluations']['400']['status'], 'complete')
        self.assertEqual(report['failures'], [{'run_id':first_id,'epoch':200}])
        self.assertFalse(report['training_started']); self.assertFalse(report['maps_refitted'])
        self.assertTrue(report['final_test_used'])
        receipt = stage7.read_json(self.root/'result/completion.json')
        self.assertEqual(receipt['results_sha256'], stage7.digest(self.root/'result/results.json'))
        self.assertNotIn('evaluations', receipt['runs'][first_id])
        self.assertFalse(any(r['variant'] == 'warmup' for r in report['planned_runs']))

    def test_baseline_failure_is_retained_and_does_not_cancel_registered_runs(self):
        path = self.seal(); module = self.mock_final_module()
        def baseline(name, *args):
            if name == 'pca': raise RuntimeError('synthetic baseline failure')
            return {'status':'complete'}
        with patch.dict(sys.modules, {'quantum_latent.final_data':module}), \
                patch.object(stage7, 'evaluate_baseline', side_effect=baseline), \
                patch.object(stage7, 'evaluate_checkpoint', return_value={'status':'complete'}) as evaluate, \
                contextlib.redirect_stdout(io.StringIO()):
            report = stage7.evaluate_final(path, self.root/'final', self.root/'result')
        self.assertEqual(evaluate.call_count, 60)
        self.assertEqual(report['baselines']['shared']['pca']['status'], 'failed')
        self.assertEqual(report['failures'], [{'baseline':'pca','seed':None}])

    def test_source_drift_aborts_before_next_evaluation_and_retains_pending(self):
        path = self.seal(); module = self.mock_final_module()
        def baseline(*args):
            with self.erratum.open('a') as f: f.write('\n')
            return {'status':'complete'}
        with patch.dict(sys.modules, {'quantum_latent.final_data':module}), \
                patch.object(stage7, 'evaluate_baseline', side_effect=baseline) as baseline_call, \
                patch.object(stage7, 'evaluate_checkpoint') as evaluate, self.assertRaises(ValueError):
            stage7.evaluate_final(path, self.root/'final', self.root/'result')
        self.assertEqual(baseline_call.call_count, 1); evaluate.assert_not_called()
        report = stage7.read_json(self.root/'result/results.json')
        self.assertEqual(report['status'], 'failed')
        self.assertTrue(all(r['status']=='pending' for r in report['runs'].values()))
        self.assertFalse((self.root/'result/completion.json').exists())

    def test_existing_final_bank_is_loaded_and_output_is_never_overwritten(self):
        path = self.seal(); module = self.mock_final_module(); data = self.root/'final'
        module.save_final_bank(self.protocol, data, stage7.digest(path))
        with patch.dict(sys.modules, {'quantum_latent.final_data':module}), \
                patch.object(module, 'save_final_bank') as generate, \
                patch.object(module, 'load_final_bank', wraps=module.load_final_bank) as load, \
                patch.object(stage7, 'evaluate_baseline', return_value={'status':'complete'}), \
                patch.object(stage7, 'evaluate_checkpoint', return_value={'status':'complete'}), \
                contextlib.redirect_stdout(io.StringIO()):
            report = stage7.evaluate_final(path, data, self.root/'result')
            before = (self.root/'result/results.json').read_bytes()
            with self.assertRaises(FileExistsError): stage7.evaluate_final(path, data, self.root/'result')
        generate.assert_not_called(); self.assertEqual(load.call_count, 1)
        self.assertEqual((self.root/'result/results.json').read_bytes(), before)
        self.assertEqual(report['status'], 'complete')


if __name__ == '__main__':
    unittest.main()
