"""Independent scalar audit; no project summarization/verifier helper is reused."""
import copy
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import statistics
import tempfile
ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
CORE = ROOT / 'work/stage5-main-20261031/run-01/results.json'
WARM = ROOT / 'work/stage6-main-20261101/run-01/results.json'
SUMDIR = ROOT / 'work/stage6-main-20261101/summary'
FIGDIR = ROOT / 'work/stage6-main-20261101/figures'
read = lambda p: json.loads(p.read_text())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
core, warm, summary = read(CORE), read(WARM), read(SUMDIR / 'summary.json')
seeds = [2026110101, 2026110102, 2026110103, 2026110104, 2026110105]
matched = seeds[:3]
models = ['factorized_w32', 'short_w32', 'full_w32', 'ar_w32', 'factorized_w60', 'short_w43']
vaes = models[:3]
targets = ['C1', 'C2', 'm2']
splits = ['train', 'validation', 'development_holdout', 'development_holdout_128_shots']
max_delta = 0.0

def eq(a, b):
    global max_delta
    if a is None or b is None or isinstance(a, (str, bool)) or isinstance(b, (str, bool)):
        assert a == b, (a, b)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        max_delta = max(max_delta, abs(a - b))
        assert math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-13), (a, b)
    else:
        assert a == b, (a, b)

def names(epoch, latent=True):
    n = [f'readout.{split}.{suffix}' for split in splits for suffix in
         [*[f'rmse.{t}' for t in targets], 'mean_standardized_rmse', 'mean_standardized_mse']] if latent else []
    if epoch in [200, 400]:
        n += ['distribution.' + suffix for suffix in ['kl_p_q', 'total_variation', 'normalization_error',
              *['targets_absolute_error.' + t for t in targets]]]
        n += ['latent_dependence.rate'] + ['latent_dependence.' + kind + '.' + metric
              for kind in ['pooled', 'within_point'] for metric in ['delta_nll', 'absolute_probability_change']]
    return n

raw = {}
def add_readout(schedule, entity, epoch, seed, obj, direct=False):
    scores = dict(obj['scores'])
    scores['development_holdout_128_shots'] = obj['128_shot_holdout' if direct else '128_shot_holdout_frozen_map']
    for split, score in scores.items():
        for t in targets:
            raw[schedule, entity, epoch, f'readout.{split}.rmse.{t}', seed] = score['rmse'][t]
        if not direct:
            for m in ['mean_standardized_rmse', 'mean_standardized_mse']:
                raw[schedule, entity, epoch, f'readout.{split}.{m}', seed] = score[m]

for schedule, report in [('core', core), ('warmup', warm)]:
    for run in report['runs'].values():
        assert run['status'] == 'complete'
        model, seed = run['model_id'], run['seed']
        for epoch_s, ev in run['evaluations'].items():
            epoch = int(epoch_s)
            if model != 'ar_w32': add_readout(schedule, model, epoch, seed, ev['readout'])
            if epoch not in [200, 400]: continue
            assert ev['distribution']['converged']
            d = ev['distribution']['history'][-1]['metrics']
            for m in ['kl_p_q', 'total_variation', 'normalization_error']:
                raw[schedule, model, epoch, 'distribution.' + m, seed] = d[m]
            for t in targets:
                raw[schedule, model, epoch, 'distribution.targets_absolute_error.' + t, seed] = d['targets_absolute_error'][t]
            dep = ev['latent_dependence']
            raw[schedule, model, epoch, 'latent_dependence.rate', seed] = dep['rate']
            for kind in ['pooled', 'within_point']:
                for m in ['delta_nll', 'absolute_probability_change']:
                    raw[schedule, model, epoch, f'latent_dependence.{kind}.{m}', seed] = dep[kind][m]['mean']
assert warm['baselines']['shared'] == core['baselines']['shared']
assert warm['baselines']['random_encoder'] == {str(s): core['baselines']['random_encoder'][str(s)] for s in matched}
for entity, r in core['baselines']['shared'].items(): add_readout('core', entity, None, None, r, entity == 'direct')
for seed in seeds: add_readout('core', 'random_encoder', None, seed, core['baselines']['random_encoder'][str(seed)])

def direction(metric):
    if metric.startswith(('readout.', 'distribution.targets_absolute_error.')): return 'lower_error_is_better'
    if metric in ['distribution.kl_p_q', 'distribution.total_variation']: return 'lower_discrepancy_is_better'
    if metric == 'distribution.normalization_error': return 'numerical_diagnostic_not_model_quality'
    if metric == 'latent_dependence.rate': return 'posterior_prior_KL_rate_no_quality_ordering'
    return 'perturbation_sensitivity_no_quality_ordering'

def value(spec, seed):
    return raw['core' if spec['schedule'] == 'core_matched' else spec['schedule'], spec['entity'],
               spec['epoch'], spec['metric'], seed]

def stat_check(row, vals, selected):
    eq(row['n_expected'], len(selected)); eq(row['n_valid'], len(selected)); eq(row['status'], 'complete')
    eq(row['missing_seeds'], []); eq([r['seed'] for r in row['seed_values']], selected)
    for a, b in zip(row['seed_values'], vals): eq(a['value'], b)
    if selected != [None]:
        eq(row['mean'], statistics.mean(vals)); eq(row['sample_sd_ddof1'], statistics.stdev(vals))
    else:
        eq(row['mean'], None); eq(row['sample_sd_ddof1'], None); eq(row['shared_value'], vals[0])

expected_agg = {(schedule, model, epoch, metric) for schedule, selected_models in
                [('core', models), ('core_matched', vaes), ('warmup', vaes)]
                for model in selected_models for epoch in [50, 100, 200, 400] for metric in names(epoch, model != 'ar_w32')}
expected_agg |= {(schedule, 'random_encoder', None, metric) for schedule in ['core', 'core_matched'] for metric in names(50)}
assert len(summary['aggregates']) == len(expected_agg) == 1184
assert {(r['schedule'], r['entity'], r['epoch'], r['metric']) for r in summary['aggregates']} == expected_agg
for r in summary['aggregates']:
    selected = seeds if r['schedule'] == 'core' else matched
    stat_check(r, [value(r, seed) for seed in selected], selected)
    eq(r['direction'], direction(r['metric']))

expected_con = set()
def add(family, panel, left, right): expected_con.add((family, panel, left, right))
for m in vaes:
    for e in [200,400]:
        for metric in names(e): add('warmup_minus_core','same_width_matched_three_seeds',('warmup',m,e,metric),('core_matched',m,e,metric))
for m in models:
    for metric in names(200,m!='ar_w32'): add('core_budget_400_minus_200','all_core_five_seeds',('core',m,400,metric),('core',m,200,metric))
for schedule in ['core','core_matched','warmup']:
    for panel,left,right in [('same_width','full_w32','factorized_w32'),('same_width','short_w32','factorized_w32'),('matched_effective','full_w32','factorized_w60'),('matched_effective','short_w43','factorized_w60')]:
        if schedule!='core' and panel!='same_width': continue
        for e in [200,400]:
            for metric in names(e): add('context',panel,(schedule,left,e,metric),(schedule,right,e,metric))
for schedule, selected_models in [('core',models),('warmup',vaes)]:
    for m in selected_models:
        for e in [200,400]:
            if m!='ar_w32':
                for metric in ['rmse.'+t for t in targets]+['mean_standardized_rmse','mean_standardized_mse']:
                    add('shot_128_minus_256','frozen_map',(schedule,m,e,'readout.development_holdout_128_shots.'+metric),(schedule,m,e,'readout.development_holdout.'+metric))
            for metric in ['delta_nll','absolute_probability_change']:
                add('within_point_minus_pooled','latent_perturbation',(schedule,m,e,'latent_dependence.within_point.'+metric),(schedule,m,e,'latent_dependence.pooled.'+metric))
for m in ['pca','direct','random_encoder']:
    for metric in ['rmse.'+t for t in targets]+([] if m=='direct' else ['mean_standardized_rmse','mean_standardized_mse']):
        add('shot_128_minus_256','direct_statistic' if m=='direct' else 'frozen_map',('core',m,None,'readout.development_holdout_128_shots.'+metric),('core',m,None,'readout.development_holdout.'+metric))
tup = lambda spec: tuple(spec[k] for k in ['schedule','entity','epoch','metric'])
assert len(summary['contrasts']) == len(expected_con) == 977
assert {(r['family'],r['panel'],tup(r['lhs']),tup(r['rhs'])) for r in summary['contrasts']} == expected_con
assert len({r['contrast_id'] for r in summary['contrasts']}) == 977
for r in summary['contrasts']:
    selected = [None] if r['lhs']['entity'] in ['pca','direct'] else seeds if r['lhs']['schedule']=='core' else matched
    vals = [value(r['lhs'],s)-value(r['rhs'],s) for s in selected]
    stat_check(r,vals,selected); eq(r['shared_baseline'],selected==[None]); eq(r['direction'],direction(r['lhs']['metric']))
    eq(r['sign_counts'],dict(negative=sum(v<0 for v in vals),zero=sum(v==0 for v in vals),positive=sum(v>0 for v in vals),unavailable=0))

expected_order = {(schedule,panel,e,metric,s) for schedule,ss in [('core',seeds),('core_matched',matched),('warmup',matched)]
                  for panel in (['same_width','matched_effective'] if schedule=='core' else ['same_width']) for e in [200,400] for metric in names(e) for s in ss}
assert len(summary['context_order_diagnostics'])==len(expected_order)==992
assert {(r['schedule'],r['panel'],r['epoch'],r['metric'],r['seed']) for r in summary['context_order_diagnostics']}==expected_order
nonmonotonic=0
for r in summary['context_order_diagnostics']:
    ms=vaes if r['panel']=='same_width' else ['factorized_w60','short_w43','full_w32']
    eq(r['model_order'],ms)
    vals=[value({**r,'entity':m},r['seed']) for m in ms]; eq(r['values'],vals)
    trend='flat' if len(set(vals))==1 else 'nondecreasing' if vals[0]<=vals[1]<=vals[2] else 'nonincreasing' if vals[0]>=vals[1]>=vals[2] else 'non_monotonic'
    eq(r['trend'],trend); eq(r['direction'],direction(r['metric'])); nonmonotonic += trend=='non_monotonic'

metric_csv=list(csv.DictReader((SUMDIR/'metrics.csv').open()))
assert len(metric_csv)==len(raw)
seen=set()
for r in metric_csv:
    key=(r['schedule'],r['entity'],int(r['epoch']) if r['epoch'] else None,r['metric'],int(r['seed']) if r['seed'] else None)
    assert key not in seen; seen.add(key); eq(float(r['value']),raw[key]); eq(r['status'],'valid')
assert seen==set(raw)
contrast_csv=list(csv.DictReader((SUMDIR/'contrasts.csv').open()))
by_id={r['contrast_id']:r for r in summary['contrasts']}; seen=set()
for r in contrast_csv:
    g=by_id[r['contrast_id']]; seed=int(r['seed']) if r['seed'] else None
    assert (r['contrast_id'],seed) not in seen; seen.add((r['contrast_id'],seed))
    eq(r['family'],g['family']); eq(r['panel'],g['panel']); eq(r['status'],'valid')
    for side in ['lhs','rhs']:
        for k in ['schedule','entity','epoch','metric']: eq(r[side+'_'+k],'' if g[side][k] is None else str(g[side][k]))
    eq(float(r['difference_left_minus_right']),value(g['lhs'],seed)-value(g['rhs'],seed))
assert seen=={(r['contrast_id'],v['seed']) for r in summary['contrasts'] for v in r['seed_values']}
shared=[r for r in metric_csv if r['kind']=='shared_baseline']
assert len(shared)==len(summary['shared_baselines'])==32
for r in summary['shared_baselines']: eq(r['value'],raw['core',r['entity'],None,r['metric'],None])

manifest=read(FIGDIR/'manifest.json')
eq(manifest['inputs']['summary.json']['sha256'],sha(SUMDIR/'summary.json'))
eq(manifest['plot_script']['sha256'],sha(ROOT/'tools/plot_stage6.py'))
for name,h in manifest['outputs_sha256'].items(): eq(sha(FIGDIR/name),h)
spec=importlib.util.spec_from_file_location('plot_audit',ROOT/'tools/plot_stage6.py'); plot=importlib.util.module_from_spec(spec); spec.loader.exec_module(plot)
_,groups,_,_=plot.load_inputs(SUMDIR); assert len(groups)==18
rejected=[]
for case in ['wrong_pair','wrong_mean','wrong_sd','missing_seed','duplicate_seed','wrong_direction','missing_group']:
    s=copy.deepcopy(summary)
    r=next(r for r in s['contrasts'] if r['family']=='warmup_minus_core' and r['lhs']['metric']=='distribution.kl_p_q')
    if case=='wrong_pair': r['rhs']['schedule']='core'
    if case=='wrong_mean': r['mean']+=1
    if case=='wrong_sd': r['sample_sd_ddof1']+=1
    if case=='missing_seed': r['seed_values'].pop()
    if case=='duplicate_seed': r['seed_values'][1]['seed']=r['seed_values'][0]['seed']
    if case=='wrong_direction': r['direction']='higher_is_better'
    if case=='missing_group': s['contrasts'].remove(r)
    with tempfile.TemporaryDirectory() as d:
        (Path(d)/'summary.json').write_text(json.dumps(s))
        try: plot.load_inputs(d)
        except ValueError: rejected.append(case)
        else: raise AssertionError('plot accepted '+case)
s=copy.deepcopy(summary)
r=next(r for r in s['contrasts'] if r['family']=='warmup_minus_core' and r['lhs']['metric']=='distribution.kl_p_q')
r['seed_values'][0]['value']=None;r.update(status='incomplete',n_valid=2,missing_seeds=[matched[0]],mean=None,sample_sd_ddof1=None)
with tempfile.TemporaryDirectory() as d:
    (Path(d)/'summary.json').write_text(json.dumps(s)); _,g,_,_=plot.load_inputs(d)
    assert any(x['n_valid']==2 and x['mean'] is None for x in g.values())

result={'status':'passed','actionable_findings':[],'read_only_inputs':{'core_results':sha(CORE),'warmup_results':sha(WARM),'summary':sha(SUMDIR/'summary.json')},
        'checked':{'aggregates':1184,'paired_contrasts':977,'context_order_diagnostics':992,'nonmonotonic_triples_retained':nonmonotonic,'raw_metric_csv_rows':len(metric_csv),'contrast_csv_rows':len(contrast_csv),'shared_baseline_scalars':32,'figure_groups':18,'figure_hashes':len(manifest['outputs_sha256'])},
        'maximum_scalar_difference':max_delta,'plot_corruptions_rejected':rejected,'plot_incomplete_group_no_subset_mean':'passed',
        'visual_inspection':'PNG read at 2048x1209 display; seed points, paired SD, labels, zero line and scope visible without clipping.',
        'limitations':['Independent scalar extraction checks saved evaluation outputs; no training or new numerical integration performed.','Synthetic failure/unresolved summary tests are reviewed separately by the parent full test run.','No final-test points, commits, push or changes to existing artifacts.']}
path=OUT/'statistics-review.json'
assert not path.exists(),path
path.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
