"""Corruption and pairing tests for the independent warmup audit."""
import copy
import json
from pathlib import Path
import statistics
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from quantum_latent.experiment import initialize_model
from quantum_latent.probes import posterior_moment_features
from tools.check_stage4c import readout_check
from tools import verify_stage6 as v


class Stage6VerifyTests(unittest.TestCase):
    def statistics_fixture(self):
        seeds=[101,102,103]
        expected={101:-2.,102:1.,103:4.}
        row={'n_expected':3,'n_valid':3,'missing_seeds':[],'status':'complete',
             'seed_values':[{'seed':s,'value':expected[s]} for s in seeds],
             'mean':1.,'sample_sd_ddof1':3.,
             'sign_counts':{'negative':1,'zero':0,'positive':2,'unavailable':0}}
        return row,expected,seeds

    def test_three_seed_pairs_use_sample_sd_and_keep_negative_effects(self):
        row,expected,seeds=self.statistics_fixture()
        v.verify_statistics(row,expected,seeds,v.Audit())
        row['sample_sd_ddof1']=float(np.std(list(expected.values())))
        with self.assertRaisesRegex(ValueError,'summary_sample_sd'):
            v.verify_statistics(row,expected,seeds,v.Audit())

    def test_five_seed_statistics_cannot_stand_in_for_three_seed_pairs(self):
        row,expected,seeds=self.statistics_fixture()
        row['n_expected']=5
        with self.assertRaisesRegex(ValueError,'seed counts'):
            v.verify_statistics(row,expected,seeds,v.Audit())
        row['n_expected']=3
        row['seed_values'].reverse()
        with self.assertRaisesRegex(ValueError,'seed identities'):
            v.verify_statistics(row,expected,seeds,v.Audit())

    def test_missing_pair_omits_aggregate_and_reports_signs(self):
        row,expected,seeds=self.statistics_fixture()
        expected[103]=None
        row.update(n_valid=2,missing_seeds=[103],status='incomplete',mean=None,sample_sd_ddof1=None)
        row['seed_values'][-1]['value']=None
        row['sign_counts']={'negative':1,'zero':0,'positive':1,'unavailable':1}
        v.verify_statistics(row,expected,seeds,v.Audit())
        row['mean']=-.5
        with self.assertRaisesRegex(ValueError,'incomplete group'):
            v.verify_statistics(row,expected,seeds,v.Audit())

    def test_sign_counts_cannot_hide_counterexample(self):
        row,expected,seeds=self.statistics_fixture()
        row['sign_counts']['negative']=0
        with self.assertRaisesRegex(ValueError,'signs'):
            v.verify_statistics(row,expected,seeds,v.Audit())

    def forward_fixture(self):
        rng=np.random.default_rng(912)
        arrays={'readout_samples':rng.integers(0,2,(7,256,8),dtype=np.uint8),
                'targets':rng.normal(size=(7,3)), 'point_ids':np.array([f'synthetic-{i}' for i in range(7)]),
                'train_indices':np.array([0,1,2]), 'validation_indices':np.array([3,4]),
                'development_holdout_indices':np.array([5,6])}
        run={'model_config':{'n':8,'latent_dim':2,'encoder_width':32,'decoder_width':32,'context':2},
             'seeds':{'initialization':912}}
        model=initialize_model(run['model_config'],912)
        features=posterior_moment_features(model,arrays['readout_samples'])
        low=posterior_moment_features(model,arrays['readout_samples'][:,:128])
        readout=readout_check(features,low,arrays,[.001,.01,.1,1.,10.])
        return {'model_state':model.state_dict()},run,readout,arrays

    def test_actual_encoder_and_frozen_map_reject_feature_or_weight_corruption(self):
        state,run,readout,arrays=self.forward_fixture()
        audit=v.Audit()
        v.verify_forward_readout(state,run,readout,arrays,audit)
        self.assertEqual(audit.counts['forward_recomputed_checkpoints'],1)
        bad=copy.deepcopy(readout)
        bad['features_by_point'][0][0]+=.1
        with self.assertRaisesRegex(ValueError,'actual_encoder_features'):
            v.verify_forward_readout(state,run,bad,arrays,v.Audit())
        bad=copy.deepcopy(state)
        bad['model_state']['encoder.4.bias'][0]+=.2
        with self.assertRaisesRegex(ValueError,'actual_encoder_features'):
            v.verify_forward_readout(bad,run,readout,arrays,v.Audit())

    def test_actual_forward_check_rejects_128_shot_error_corruption(self):
        state,run,readout,arrays=self.forward_fixture()
        readout['128_shot_holdout_frozen_map']['point_squared_errors'][0][0]+=.1
        with self.assertRaisesRegex(ValueError,'actual_128_readout'):
            v.verify_forward_readout(state,run,readout,arrays,v.Audit())

    def test_cli_retains_failed_receipt_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/'audit.json'
            args=['--input','unused','--core','unused','--summary','unused','--output',str(output)]
            with patch.object(v,'verify',side_effect=ValueError('synthetic corruption')), self.assertRaisesRegex(ValueError,'synthetic'):
                v.main(args)
            before=output.read_bytes()
            self.assertEqual(json.loads(before)['status'],'failed')
            with self.assertRaises(FileExistsError):
                v.main(args)
            self.assertEqual(output.read_bytes(),before)

    def test_shared_baseline_scalar_identity_and_omission_are_checked(self):
        groups={('core','direct',None,'readout.development_holdout.rmse.C1'):{None:.02}}
        row={'schedule':'core','entity':'direct','epoch':None,'seed':None,
             'kind':'shared_baseline','status':'valid','metric':'readout.development_holdout.rmse.C1','value':.02}
        v.verify_shared_baselines({'shared_baselines':[row]},groups,v.Audit())
        for field,value in [('value',999),('seed',101),('epoch',200),('entity','pca')]:
            bad={**row,field:value}
            with self.subTest(field=field),self.assertRaises(ValueError):
                v.verify_shared_baselines({'shared_baselines':[bad]},groups,v.Audit())
        for rows in ([],[row,row]):
            with self.assertRaises(ValueError):
                v.verify_shared_baselines({'shared_baselines':rows},groups,v.Audit())

    def summary_csv_fixture(self, folder):
        import csv
        from collections import defaultdict
        from tests.test_stage6_summary import evaluate,SEEDS,MATCHED
        summary,rows,contrasts=evaluate()
        groups=defaultdict(dict)
        for row in rows:
            groups[tuple(row[k] for k in ('schedule','entity','epoch','metric'))][row['seed']]=row['value']
        for name,records in [('metrics.csv',rows),('contrasts.csv',contrasts)]:
            with (folder/name).open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(records[0]))
                writer.writeheader();writer.writerows(records)
        return summary,groups,SEEDS,MATCHED

    def test_complete_summary_csv_integration_and_corrupt_shared_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            summary,groups,seeds,matched=self.summary_csv_fixture(folder)
            audit=v.Audit()
            v.verify_summary(summary,groups,seeds,matched,audit,folder)
            self.assertEqual(audit.counts['aggregate_groups'],1184)
            self.assertEqual(audit.counts['contrast_groups'],977)
            self.assertEqual(audit.counts['context_order_groups'],992)
            summary['shared_baselines'][0]['value']=999
            with self.assertRaisesRegex(ValueError,'shared_baseline_summary'):
                v.verify_summary(summary,groups,seeds,matched,v.Audit(),folder)

    def test_context_order_requires_exactly_three_values_in_a_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            original,groups,seeds,matched=self.summary_csv_fixture(folder)
            values=original['context_order_diagnostics'][0]['values']
            malformed=[[],values[:1],values[:2],values+[values[-1]],
                       tuple(values),None,{},'']
            for replacement in malformed:
                summary=copy.deepcopy(original)
                summary['context_order_diagnostics'][0]['values']=replacement
                with self.subTest(values=replacement),self.assertRaises(ValueError):
                    v.verify_summary(summary,groups,seeds,matched,v.Audit(),folder)

    def distribution_diagnostics_fixture(self, unresolved=False):
        from tests.test_stage5_verify import Stage5VerificationTests
        _,_,raw,_=Stage5VerificationTests().distribution_fixture(unresolved)
        key=('warmup','synthetic-run',200)
        metric_names=('kl_p_q','total_variation','normalization_error',
                      'normalization_ok','targets_absolute_error')
        compact={'schedule':key[0],'run_id':key[1],'epoch':key[2],
                 'status':raw['status'],'converged':raw['converged'],
                 'selected_order':raw['selected_order'],
                 'last_attempted_order':raw['history'][-1]['order'],
                 'history':[{**{field:copy.deepcopy(item[field]) for field in
                               ('order','comparison','consecutive_passes')},
                             'metrics':{name:copy.deepcopy(item['metrics'][name])
                                        for name in metric_names}}
                            for item in raw['history']]}
        return {'distribution_diagnostics':[compact],
                'unresolved_distribution_count':int(unresolved)},{key:raw},key

    def test_distribution_diagnostics_preserve_complete_and_unresolved_histories(self):
        for unresolved in (False,True):
            summary,expected,key=self.distribution_diagnostics_fixture(unresolved)
            with self.subTest(unresolved=unresolved):
                self.assertEqual(v.verify_distribution_diagnostics(summary,expected),
                                 [key] if unresolved else [])
                self.assertEqual(len(summary['distribution_diagnostics'][0]['history']),
                                 len(expected[key]['history']))

    def test_distribution_diagnostics_require_exact_metric_keys_at_every_order(self):
        for unresolved in (False,True):
            original,expected,_=self.distribution_diagnostics_fixture(unresolved)
            for index in (0,len(original['distribution_diagnostics'][0]['history'])-1):
                metrics=original['distribution_diagnostics'][0]['history'][index]['metrics']
                malformed=[{},*[{k:val for k,val in metrics.items() if k!=missing}
                                 for missing in metrics],{**metrics,'unexpected':0.}]
                for replacement in malformed:
                    summary=copy.deepcopy(original)
                    summary['distribution_diagnostics'][0]['history'][index]['metrics']=replacement
                    with self.subTest(unresolved=unresolved,index=index,keys=list(replacement)), \
                            self.assertRaises(ValueError):
                        v.verify_distribution_diagnostics(summary,expected)

    def test_distribution_diagnostics_require_all_and_only_three_targets(self):
        for unresolved in (False,True):
            original,expected,_=self.distribution_diagnostics_fixture(unresolved)
            for index in (0,len(original['distribution_diagnostics'][0]['history'])-1):
                targets=original['distribution_diagnostics'][0]['history'][index]['metrics']['targets_absolute_error']
                malformed=[{},*[{k:val for k,val in targets.items() if k!=missing}
                                 for missing in targets],{**targets,'C3':0.}]
                for replacement in malformed:
                    summary=copy.deepcopy(original)
                    summary['distribution_diagnostics'][0]['history'][index]['metrics']['targets_absolute_error']=replacement
                    with self.subTest(unresolved=unresolved,index=index,keys=list(replacement)), \
                            self.assertRaises(ValueError):
                        v.verify_distribution_diagnostics(summary,expected)


if __name__=='__main__':
    unittest.main()
