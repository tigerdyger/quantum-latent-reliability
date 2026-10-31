"""Audit warmup checkpoints, actual readout features and paired statistics.

Reuses the previously tested independent scalar oracles, never the summarizer.
No optimization, high-order integration, or final-point evaluation is performed.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quantum_latent.experiment import initialize_model
from tools.run_stage6 import digest, read_json, verify_inputs, provenance
from tools.verify_stage5 import (Audit, require, tensor_state_equal, verify_distribution,
    verify_readout, verify_dependence, verify_csv)

EPOCHS = (50, 100, 200, 400)
MODELS = ('factorized_w32', 'short_w32', 'full_w32')


def verify_statistics(row, expected, seeds, audit):
    """Independent three/five-seed arithmetic; do not pool missing entries."""
    missing = [seed for seed in seeds if expected.get(seed) is None]
    require(row['n_expected'] == len(seeds) and row['n_valid'] == len(seeds)-len(missing)
            and row['missing_seeds'] == missing, 'summary seed counts differ')
    require([item['seed'] for item in row['seed_values']] == seeds, 'summary seed identities differ')
    for item in row['seed_values']:
        value = expected.get(item['seed'])
        if value is None:
            require(item['value'] is None, 'missing seed exposed as a score')
        else:
            audit.close(item['value'], value, 'summary_seed_values')
    require(row['status'] == ('incomplete' if missing else 'complete'), 'summary completeness differs')
    if missing:
        require(row['mean'] is None and row['sample_sd_ddof1'] is None, 'incomplete group has aggregate')
    else:
        numbers = [expected[seed] for seed in seeds]
        audit.close(row['mean'], statistics.mean(numbers), 'summary_mean')
        audit.close(row['sample_sd_ddof1'], statistics.stdev(numbers), 'summary_sample_sd')
    if 'sign_counts' in row:
        values = [expected[s] for s in seeds if expected.get(s) is not None]
        signs = {'negative':sum(v < 0 for v in values), 'zero':sum(v == 0 for v in values),
                 'positive':sum(v > 0 for v in values), 'unavailable':len(missing)}
        require(row['sign_counts'] == signs, 'paired difference signs differ')


def explicit_moments(values):
    """Five prescribed moments computed without the production feature helper."""
    u, v = values[..., 0], values[..., 1]
    return np.column_stack((u.mean(1), v.mean(1), (u*u).mean(1),
                            (u*v).mean(1), (v*v).mean(1)))


def verify_forward_readout(state, run, readout, arrays, audit):
    """Apply real encoder and frozen maps, beyond rechecking saved scalar errors."""
    model = initialize_model(run['model_config'], run['seeds']['initialization'])
    model.load_state_dict(state['model_state'], strict=True)
    model.eval()
    samples = arrays['readout_samples']
    with torch.no_grad():
        means = []
        flattened = samples.reshape(-1, 8)
        for start in range(0, len(flattened), 4096):
            mean, _ = model.encode(torch.tensor(flattened[start:start+4096], dtype=torch.float32))
            means.append(mean.double().numpy())
    coordinates = np.concatenate(means).reshape(len(samples), 256, 2)
    features = explicit_moments(coordinates)
    low = explicit_moments(coordinates[:, :128])
    audit.close(readout['features_by_point'], features, 'actual_encoder_features')
    probe = readout['frozen_probe']
    train = arrays['train_indices']
    for key, actual in [('feature_mean', features[train].mean(0)),
                        ('feature_scale', np.maximum(features[train].std(0), 1e-8)),
                        ('target_mean', arrays['targets'][train].mean(0)),
                        ('target_scale', np.maximum(arrays['targets'][train].std(0), 1e-8))]:
        audit.close(probe[key], actual, 'actual_training_scaler')
    def predict(x):
        return (((x-np.asarray(probe['feature_mean']))/np.asarray(probe['feature_scale']))
                @np.asarray(probe['coefficients'])+np.asarray(probe['intercept'])) \
                *np.asarray(probe['target_scale'])+np.asarray(probe['target_mean'])
    for split in ('train','validation','development_holdout'):
        indices=arrays[split+'_indices']
        squared=(predict(features[indices])-arrays['targets'][indices])**2
        audit.close(readout['scores'][split]['point_squared_errors'],squared,'actual_frozen_readout')
    held=arrays['development_holdout_indices']
    audit.close(readout['128_shot_holdout_frozen_map']['point_squared_errors'],
                (predict(low[held])-arrays['targets'][held])**2,'actual_128_readout')
    audit.counts['forward_recomputed_checkpoints'] += 1


def collect_metrics(report, runs, arrays, protocol, audit, schedule):
    groups = defaultdict(dict)
    for run in runs:
        record=report['runs'][run['run_id']]
        require(record['status']=='complete','full artifact audit requires completed runs')
        for epoch in EPOCHS:
            item=record['evaluations'][str(epoch)]
            latent=bool(run['model_config']['latent_dim'])
            metrics=verify_readout(item['readout'],arrays,audit) if latent else {}
            if epoch in (200,400):
                metrics.update(verify_distribution(item['distribution'],
                    arrays['probabilities'][arrays['train_indices']],protocol,latent,audit))
                metrics.update(verify_dependence(item['latent_dependence'],latent,arrays,
                    run['seeds']['evaluation'],audit))
            for metric,value in metrics.items():
                groups[(schedule,run['model_id'],epoch,metric)][run['seeds']['initialization']]=value
    return groups


def verify_checkpoints(input_dir, report, runs, arrays, audit):
    sample_contract={}
    for split in ('train','validation'):
        x=arrays['samples'][arrays[split+'_indices']].reshape(-1,8).astype(np.float32)
        sample_contract[split]={'shape':list(x.shape),'dtype':'torch.float32',
                              'sha256':hashlib.sha256(x.tobytes(order='C')).hexdigest()}
    sources={**report['source_sha256'],**report['orchestration_sha256']}
    hashes={}
    for run in runs:
        identity=run['run_id']
        record=report['runs'][identity]
        require(record['variant']=='warmup' and record['model_id']==run['model_id']
                and record['seed']==run['seeds']['initialization']
                and record['completed_epoch']==400 and record['resume_boundary_verified'] is True,
                'warmup record identity/budget differs')
        folder=input_dir/'runs'/identity
        contract=read_json(folder/'contract.json')
        for name in ('model_config','training_config','seeds','checkpoint_epochs'):
            require(contract[name]==run[name],f'checkpoint {name} differs')
        require(contract['training_config']['beta_schedule']=='warmup10','warmup schedule absent')
        require(contract['source_sha256']==sources and contract['data']=={
            'id':report['dataset_id'],'training_samples':sample_contract['train'],
            'validation_samples':sample_contract['validation']},'checkpoint input/source contract differs')
        require(contract['model_input_fields']==contract['validation_input_fields']==['samples']
                and contract['selection_policy']=='fixed_epochs_no_metric_selection',
                'input/selection policy differs')
        require(all(contract['environment'][k]==report['environment'][k]
                    for k in ('python','torch','numpy','platform','device','threads'))
                and contract['environment']['dtype']=='torch.float32'
                and contract['environment']['deterministic_algorithms'] is True,'environment differs')
        contract_sha=hashlib.sha256((json.dumps(contract,sort_keys=True,ensure_ascii=False,
                            indent=2,allow_nan=False)+'\n').encode()).hexdigest()
        history=read_json(folder/'history.json')
        require(history==record['history'] and [r['epoch'] for r in history]==list(range(1,401)),
                'warmup epoch history differs')
        require(all(row['beta']==min(1.,row['epoch']/10.) for row in history),
                'recorded beta differs from absolute-epoch warmup')
        require(set(record['evaluations'])==set(map(str,EPOCHS)),'checkpoint set differs')
        hashes[identity]={}
        for epoch in EPOCHS:
            path=folder/f'epoch-{epoch:06d}.pt'
            state=torch.load(path,map_location='cpu',weights_only=True)
            item=record['evaluations'][str(epoch)]
            checksum=digest(path)
            require(item['epoch']==epoch and item['checkpoint_sha256']==checksum,'checkpoint digest differs')
            require(state['epoch']==epoch and state['contract']==contract
                    and state['contract_sha256']==contract_sha and state['history']==history[:epoch],
                    'checkpoint state history/contract differs')
            require(all(torch.isfinite(t).all().item() for t in state['model_state'].values()),'nonfinite model')
            require(set(state['rng_states'])=={'batch','posterior','evaluation'},'missing RNG state')
            if epoch==200:
                require(checksum==record['boundary_200_sha256'],'primary boundary was overwritten')
            if epoch==400:
                require(tensor_state_equal(state,torch.load(folder/'latest.pt',map_location='cpu',weights_only=True)),
                        'latest differs from epoch400')
                audit.counts['latest_400_state_matches']+=1
            verify_forward_readout(state,run,item['readout'],arrays,audit)
            hashes[identity][str(epoch)]=checksum
            audit.counts['checkpoints']+=1
    return hashes


# Summary-schema verification is defined below, independently of its producer.
def verify_shared_baselines(summary, groups, audit):
    expected={key:values[None] for key,values in groups.items() if key[1] in ('pca','direct')}
    seen=set()
    for row in summary['shared_baselines']:
        key=tuple(row[k] for k in ('schedule','entity','epoch','metric'))
        require(key in expected and key not in seen and row['seed'] is None
                and row['epoch'] is None and row['kind']=='shared_baseline'
                and row['status']=='valid','shared baseline identity or multiplicity differs')
        seen.add(key)
        audit.close(row['value'],expected[key],'shared_baseline_summary')
    require(seen==set(expected),'summary omitted shared baseline entries')


def verify_summary(summary, groups, seeds, matched, audit, summary_dir):
    """Independently enumerate every declared contrast and recompute its values."""
    verify_shared_baselines(summary,groups,audit)
    expanded=dict(groups)
    for (schedule,entity,epoch,metric),values in groups.items():
        if schedule=='core' and entity in (*MODELS,'random_encoder'):
            expanded[('core_matched',entity,epoch,metric)]={s:values.get(s) for s in matched}
    aggregate_keys={key for key in expanded if key[1] not in ('pca','direct')}
    seen=set()
    for row in summary['aggregates']:
        key=tuple(row[k] for k in ('schedule','entity','epoch','metric'))
        require(key in aggregate_keys and key not in seen,'unexpected/duplicate aggregate')
        seen.add(key)
        verify_statistics(row,expanded[key],seeds if key[0]=='core' else matched,audit)
    require(seen==aggregate_keys,'summary omitted aggregate groups')
    metrics=lambda schedule,entity,epoch: sorted(k[3] for k in groups
        if k[:3]==(schedule,entity,epoch))
    main_metrics=metrics('core','factorized_w32',200)
    core_models=(*MODELS,'ar_w32','factorized_w60','short_w43')
    key=lambda schedule,entity,epoch,metric:(schedule,entity,epoch,metric)
    expected={}
    def add(family,panel,left,right,pair_seeds):
        identity=(family,panel,left,right)
        require(identity not in expected,'duplicate independently enumerated contrast')
        expected[identity]=pair_seeds
    for model in MODELS:
        for epoch in (200,400):
            for metric in main_metrics:
                add('warmup_minus_core','same_width_matched_three_seeds',
                    key('warmup',model,epoch,metric),key('core_matched',model,epoch,metric),matched)
    for model in core_models:
        for metric in metrics('core',model,200):
            add('core_budget_400_minus_200','all_core_five_seeds',
                key('core',model,400,metric),key('core',model,200,metric),seeds)
    panels=(('same_width','factorized_w32','short_w32'),('matched_effective','factorized_w60','short_w43'))
    for schedule,ss in (('core',seeds),('core_matched',matched),('warmup',matched)):
        for panel,factorized,short in panels:
            if schedule!='core' and panel!='same_width': continue
            for epoch in (200,400):
                for metric in main_metrics:
                    for left in ('full_w32',short):
                        add('context',panel,key(schedule,left,epoch,metric),key(schedule,factorized,epoch,metric),ss)
    for schedule,models,ss in (('core',core_models,seeds),('warmup',MODELS,matched)):
        for model in models:
            for epoch in (200,400):
                for metric in metrics(schedule,model,epoch):
                    prefix='readout.development_holdout_128_shots.'
                    if metric.startswith(prefix):
                        add('shot_128_minus_256','frozen_map',key(schedule,model,epoch,metric),
                            key(schedule,model,epoch,metric.replace(prefix,'readout.development_holdout.')),ss)
                for suffix in ('delta_nll','absolute_probability_change'):
                    add('within_point_minus_pooled','latent_perturbation',
                        key(schedule,model,epoch,'latent_dependence.within_point.'+suffix),
                        key(schedule,model,epoch,'latent_dependence.pooled.'+suffix),ss)
    for model in ('pca','direct','random_encoder'):
        for metric in metrics('core',model,None):
            prefix='readout.development_holdout_128_shots.'
            if metric.startswith(prefix):
                add('shot_128_minus_256','direct_statistic' if model=='direct' else 'frozen_map',
                    key('core',model,None,metric),key('core',model,None,metric.replace(prefix,'readout.development_holdout.')),
                    seeds if model=='random_encoder' else [None])
    found=set(); ids=set(); csv_contrasts={}
    for row in summary['contrasts']:
        left=tuple(row['lhs'][k] for k in ('schedule','entity','epoch','metric'))
        right=tuple(row['rhs'][k] for k in ('schedule','entity','epoch','metric'))
        identity=(row['family'],row['panel'],left,right)
        require(identity in expected and identity not in found and row['contrast_id'] not in ids,
                'unexpected/duplicate contrast')
        found.add(identity); ids.add(row['contrast_id'])
        ss=expected[identity]
        a,b=expanded[left],expanded[right]
        differences={s:a.get(s)-b.get(s) if a.get(s) is not None and b.get(s) is not None else None for s in ss}
        if ss==[None]:
            require(row['shared_baseline'] is True and row['n_expected']==row['n_valid']==1
                    and row['mean'] is None and row['sample_sd_ddof1'] is None
                    and row['seed_values']==[{'seed':None,'value':differences[None]}],
                    'shared baseline was artificially replicated')
            audit.close(row['shared_value'],differences[None],'shared_contrast')
        else:
            require(row['shared_baseline'] is False,'training contrast mislabeled shared')
            verify_statistics(row,differences,ss,audit)
        for seed,value in differences.items():
            csv_contrasts[(row['contrast_id'],seed)]=(row,value)
    require(found==set(expected),'summary omitted contrast groups')
    import csv
    seen=set()
    with (summary_dir/'contrasts.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            k=(row['contrast_id'],int(row['seed']) if row['seed'] else None)
            require(k in csv_contrasts and k not in seen,'unexpected/duplicate contrast CSV row')
            seen.add(k); reference,value=csv_contrasts[k]
            require(row['family']==reference['family'] and row['panel']==reference['panel'],'CSV contrast identity differs')
            for side in ('lhs','rhs'):
                for field,wanted in reference[side].items():
                    require(row[side+'_'+field]==('' if wanted is None else str(wanted)),'CSV contrast axis differs')
            if value is None: require(row['difference_left_minus_right']=='','CSV exposes unresolved score')
            else: audit.close(float(row['difference_left_minus_right']),value,'csv_values')
            require(row['status']==('unavailable' if value is None else 'valid'),'CSV missing status differs')
    require(seen==set(csv_contrasts),'contrast CSV omitted entries')
    # Check raw metric CSV without duplicating core_matched observations.
    expected_rows={(schedule,entity,epoch,metric,seed):value for (schedule,entity,epoch,metric),values in groups.items()
                   for seed,value in values.items()}
    verify_csv(summary_dir/'metrics.csv',expected_rows,('schedule','entity','epoch','metric','seed'),'value',audit)
    # Independently determine monotonicity from the exact three raw seed values.
    expected_orders={}
    for schedule,ss in (('core',seeds),('core_matched',matched),('warmup',matched)):
        for panel,factorized,short in panels:
            if schedule!='core' and panel!='same_width': continue
            models=(factorized,short,'full_w32')
            for epoch in (200,400):
                for metric in main_metrics:
                    for seed in ss:
                        values=[expanded[(schedule,m,epoch,metric)].get(seed) for m in models]
                        if any(v is None for v in values): trend='unavailable'
                        elif values[0]==values[1]==values[2]: trend='flat'
                        elif values[0]<=values[1]<=values[2]: trend='nondecreasing'
                        elif values[0]>=values[1]>=values[2]: trend='nonincreasing'
                        else: trend='non_monotonic'
                        expected_orders[(schedule,panel,epoch,metric,seed)]=(models,values,trend)
    seen=set()
    for row in summary['context_order_diagnostics']:
        k=tuple(row[f] for f in ('schedule','panel','epoch','metric','seed'))
        require(k in expected_orders and k not in seen,'unexpected/duplicate context order')
        seen.add(k); models,values,trend=expected_orders[k]
        require(row['model_order']==list(models) and row['trend']==trend,'context order/trend differs')
        require(isinstance(row['values'],list) and len(row['values'])==len(models),
                'context values must contain exactly three model values')
        for a,b in zip(row['values'],values):
            if b is None: require(a is None,'unavailable context order exposed')
            else: audit.close(a,b,'context_order_values')
    require(seen==set(expected_orders),'context order diagnostics omitted')
    audit.counts.update(aggregate_groups=len(aggregate_keys),contrast_groups=len(expected),
                        context_order_groups=len(expected_orders))


def verify_distribution_diagnostics(summary, diagnostics):
    """Check every declared compact history field against the original record."""
    metric_fields={'kl_p_q','total_variation','normalization_error',
                   'normalization_ok','targets_absolute_error'}
    seen=set(); unresolved=[]
    for item in summary['distribution_diagnostics']:
        k=(item['schedule'],item['run_id'],item['epoch'])
        require(k in diagnostics and k not in seen,'unexpected/duplicate integration diagnostic')
        seen.add(k); raw=diagnostics[k]
        require(all(item[f]==raw[f] for f in ('status','converged','selected_order'))
                and len(item['history'])==len(raw['history'])
                and item['last_attempted_order']==raw['history'][-1]['order'],'integration diagnostic differs')
        for a,b in zip(item['history'],raw['history']):
            metrics=a['metrics']
            require(isinstance(metrics,dict) and set(metrics)==metric_fields,
                    'integration history metric fields differ')
            require(isinstance(metrics['targets_absolute_error'],dict)
                    and set(metrics['targets_absolute_error'])=={'C1','C2','m2'},
                    'integration history target fields differ')
            require(all(a[f]==b[f] for f in ('order','comparison','consecutive_passes'))
                    and all(metrics[f]==b['metrics'][f] for f in metric_fields),
                    'integration history differs')
        if not raw['converged']: unresolved.append(k)
    require(seen==set(diagnostics),'summary omitted distributions')
    require(summary['unresolved_distribution_count']==len(unresolved),'summary unresolved count differs')
    return unresolved


def verify(input_dir,core_dir,summary_dir):
    input_dir,core_dir,summary_dir=[Path(p).resolve() for p in (input_dir,core_dir,summary_dir)]
    report=read_json(input_dir/'results.json')
    receipt=read_json(input_dir/'completion.json')
    plan=read_json(input_dir/'execution-plan.json')
    summary=read_json(summary_dir/'summary.json')
    require(report['purpose']=='stage6_warmup_experiments'
            and report['status'] in ('complete','complete_with_unresolved') and report['failures']==[]
            and report['final_test_used'] is False and report['final_test_eligible'] is False,
            'full warmup audit requires completed development-only runs')
    require(Path(plan['core_path']).resolve()==core_dir,'core comparison path differs')
    protocol,runs,arrays,_,frozen,core=verify_inputs(plan['freeze_path'],plan['erratum_path'],plan['data_path'],core_dir)
    pins=provenance(plan['freeze_path'],plan['erratum_path'],plan['data_path'],core_dir)
    require(plan['provenance']==pins and all(report[k]==v for k,v in pins.items()),'execution provenance differs')
    require(report['planned_runs']==plan['runs']==runs and len(runs)==9
            and set(report['runs'])=={r['run_id'] for r in runs},'warmup inventory differs')
    require(digest(input_dir/'run_stage6.source.py')==pins['orchestration_sha256']['tools/run_stage6.py'],
            'runner snapshot differs')
    compact={k:v for k,v in report.items() if k not in ('runs','baselines','planned_runs')}
    compact['results_sha256']=digest(input_dir/'results.json')
    compact['runs']={k:{f:v for f,v in r.items() if f not in ('history','evaluations')} for k,r in report['runs'].items()}
    require(receipt==compact,'completion receipt differs')
    seeds=protocol['training']['training_seed_ids']
    matched=protocol['robustness']['kl_schedule_control']['training_seed_ids']
    require(report['baselines']=={'shared':core['baselines']['shared'],
        'random_encoder':{str(s):core['baselines']['random_encoder'][str(s)] for s in matched}},'baselines changed')
    require(summary['purpose']=='stage6_robustness_summary' and summary['final_test_used'] is False
            and summary['warmup_final_test_eligible'] is False and summary['completed_warmup_run_count']==9
            and summary['completed_core_run_count']==30,'summary stage/scope differs')
    for label,directory,raw in (('core',core_dir,core),('warmup',input_dir,report)):
        item=summary['provenance'][label]
        require(item['results_sha256']==digest(directory/'results.json')
                and item['completion_sha256']==digest(directory/'completion.json')
                and item['orchestration_sha256']==raw['orchestration_sha256'],'summary input hash differs')
    require(summary['provenance']['summary_script_sha256']==digest(ROOT/'tools/summarize_stage6.py')
            and summary['provenance']['metric_helper_sha256']==digest(ROOT/'tools/summarize_stage5.py'),
            'summary code hash differs')
    audit=Audit()
    old_threads=torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        hashes=verify_checkpoints(input_dir,report,runs,arrays,audit)
    finally:
        torch.set_num_threads(old_threads)
    groups=collect_metrics(report,runs,arrays,protocol,audit,'warmup')
    warm_counts=dict(audit.counts)
    groups.update(collect_metrics(core,core['planned_runs'],arrays,protocol,audit,'core'))
    for name,readout in core['baselines']['shared'].items():
        for metric,value in verify_readout(readout,arrays,audit,direct=name=='direct').items():
            groups[('core',name,None,metric)]={None:value}
    for seed in seeds:
        for metric,value in verify_readout(core['baselines']['random_encoder'][str(seed)],arrays,audit).items():
            groups[('core','random_encoder',None,metric)][seed]=value
    verify_summary(summary,groups,seeds,matched,audit,summary_dir)
    all_reports={'warmup':report,'core':core}
    cp_expected={(schedule,identity,int(epoch)):item for schedule,raw in all_reports.items()
                 for identity,record in raw['runs'].items() for epoch,item in record['evaluations'].items()}
    cp_seen=set()
    for item in summary['checkpoints']:
        k=(item['schedule'],item['run_id'],item['epoch'])
        require(k in cp_expected and k not in cp_seen,'unexpected/duplicate checkpoint summary')
        cp_seen.add(k); raw=cp_expected[k]
        require(item['sha256']==raw['checkpoint_sha256'] and item['probe_alpha']==raw['readout'].get('frozen_probe',{}).get('alpha'),
                'checkpoint summary identity differs')
    require(cp_seen==set(cp_expected),'summary omitted checkpoints')
    diagnostics={(s,r,e):item['distribution'] for (s,r,e),item in cp_expected.items() if e in (200,400)}
    unresolved=verify_distribution_diagnostics(summary,diagnostics)
    warm_unresolved=[{'run_id':r,'epoch':e} for s,r,e in unresolved if s=='warmup']
    require(sorted(report['unresolved_integrals'],key=str)==sorted(warm_unresolved,key=str)
            and summary['status']==report['status']==('complete_with_unresolved' if unresolved else 'complete'),
            'terminal status differs from numerical records')
    require(warm_counts['checkpoints']==36 and warm_counts['distribution_evaluations']==18,'warmup artifact count differs')
    return {'schema_version':1,'purpose':'stage6_independent_artifact_verification','status':'verified',
            'created_at_utc':datetime.now(timezone.utc).isoformat(),'final_test_used':False,
            'warmup_run_count':9,'core_run_count':30,'warmup_counts':warm_counts,'counts':dict(audit.counts),
            'max_absolute_differences':dict(audit.max_absolute_difference),'checkpoint_sha256':hashes,
            'results_sha256':digest(input_dir/'results.json'),'core_results_sha256':digest(core_dir/'results.json'),
            'summary_sha256':digest(summary_dir/'summary.json'),'verification_script_sha256':digest(__file__),
            'verification_helper_sha256':digest(ROOT/'tools/verify_stage5.py'),'frozen_verification':frozen,
            'limits':'36 warmup checkpoints forward recomputed and frozen maps reapplied; saved scalar distributions and MC summaries rechecked. No retraining, high-order integration, full independent MC rerun, or final-point evaluation.'}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('input','core','summary','output'): parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args(argv)
    with args.output.open('x',encoding='utf-8') as stream:
        try: result=verify(args.input,args.core,args.summary)
        except Exception as exc:
            json.dump({'status':'failed','purpose':'stage6_independent_artifact_verification',
                       'error_type':type(exc).__name__,'error':str(exc),
                       'verification_script_sha256':digest(__file__)},stream,indent=2)
            stream.write('\n')
            raise
        json.dump(result,stream,indent=2,ensure_ascii=False,allow_nan=False); stream.write('\n')
    print(json.dumps({'status':result['status'],'warmup_counts':result['warmup_counts'],'counts':result['counts']}))


if __name__=='__main__': main()
