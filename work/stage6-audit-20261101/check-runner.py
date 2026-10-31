"""Independent bounded Stage-6 runner audit; no formal training or final data."""
from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from datetime import datetime, timezone
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from quantum_latent.experiment import train_epochs, training_seeds
from tools import run_stage6
BASE = ROOT / 'work/stage6-main-20261101/run-01'
CORE = ROOT / 'work/stage5-main-20261031/run-01'
OUT = Path(__file__).with_name('runner-review.json')

def read(path):
    return json.loads(path.read_text())

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def equal(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a: equal(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b): equal(x, y)
    else:
        assert a == b

def check():
    report = read(BASE / 'results.json')
    plan = read(BASE / 'execution-plan.json')
    receipt = read(BASE / 'completion.json')
    assert report['status'] == 'complete'
    assert report['failures'] == report['unresolved_integrals'] == []
    assert report['final_test_used'] is report['final_test_eligible'] is False
    assert len(plan['runs']) == 9
    expected = {(m, s) for m in ('factorized_w32', 'short_w32', 'full_w32')
                         for s in (2026110101, 2026110102, 2026110103)}
    assert {(r['model_id'], r['seeds']['initialization']) for r in plan['runs']} == expected
    assert report['planned_runs'] == plan['runs']
    assert set(report['runs']) == {r['run_id'] for r in plan['runs']}
    compact = {k:v for k,v in report.items() if k not in ('runs', 'baselines', 'planned_runs')}
    compact['results_sha256'] = sha(BASE / 'results.json')
    compact['runs'] = {k:{f:v for f,v in r.items() if f not in ('history', 'evaluations')}
                       for k,r in report['runs'].items()}
    assert receipt == compact
    assert sha(BASE / 'run_stage6.source.py') == sha(ROOT / 'tools/run_stage6.py')
    for name, digest in {**report['source_sha256'], **report['orchestration_sha256']}.items():
        assert sha(ROOT / name) == digest
    for key, name in [('results_sha256', 'results.json'), ('completion_sha256','completion.json'),
                      ('orchestration_snapshot_sha256','run_stage5.source.py')]:
        assert report['core_provenance'][key] == sha(CORE / name)
    core_report = read(CORE / 'results.json')
    assert report['baselines']['shared'] == core_report['baselines']['shared']
    for seed in (2026110101, 2026110102, 2026110103):
        assert report['baselines']['random_encoder'][str(seed)] == core_report['baselines']['random_encoder'][str(seed)]
    with np.load(ROOT / 'data/development-stage4c-20261031/arrays.npz', allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    descriptors = {}
    for split in ('train', 'validation'):
        x = arrays['samples'][arrays[split + '_indices']].reshape(-1, 8).astype(np.float32)
        descriptors['training_samples' if split == 'train' else 'validation_samples'] = {
            'shape': list(x.shape), 'dtype': 'torch.float32',
            'sha256': hashlib.sha256(x.tobytes()).hexdigest()}
    rows = []
    for spec in plan['runs']:
        identity = spec['run_id']; folder = BASE / 'runs' / identity
        record = report['runs'][identity]
        contract = read(folder / 'contract.json')
        contract_hash = hashlib.sha256((json.dumps(contract, sort_keys=True, ensure_ascii=False,
                                                  indent=2, allow_nan=False) + '\n').encode()).hexdigest()
        assert contract['model_input_fields'] == contract['validation_input_fields'] == ['samples']
        assert contract['data'] == {'id': report['dataset_id'], **descriptors}
        assert contract['model_config'] == spec['model_config']
        assert contract['training_config'] == spec['training_config']
        assert contract['seeds'] == spec['seeds'] == training_seeds(spec['seeds']['initialization'])
        assert contract['training_config']['beta_schedule'] == 'warmup10'
        assert contract['checkpoint_epochs'] == [50,100,200,400]
        assert contract['selection_policy'] == 'fixed_epochs_no_metric_selection'
        assert contract['environment']['threads'] == 1
        assert contract['environment']['deterministic_algorithms'] is True
        history = read(folder / 'history.json')
        assert record['history'] == history and len(history) == 400
        max_loss_error = 0.
        for epoch, entry in enumerate(history, 1):
            assert entry['epoch'] == epoch and entry['beta'] == min(1., epoch / 10.)
            assert entry['snapshots'] == 8960 and entry['batches'] == 35
            assert ('validation' in entry) == (epoch % 10 == 0)
            loss = entry['reconstruction_nll_nats_per_snapshot'] + entry['beta'] * entry['kl_rate_nats_per_snapshot']
            err = abs(entry['loss_nats_per_snapshot'] - loss)
            max_loss_error = max(max_loss_error, err)
            assert err < 2e-6
        attempt_files = list(folder.glob('attempt-*.json'))
        attempts = sorted((read(p) for p in attempt_files), key=lambda a: a['until_epoch'])
        assert len(attempts) == 2
        assert [(a['resume'], a['until_epoch'], a['last_completed_epoch'], a['status']) for a in attempts] == [
            (False,200,200,'complete'),(True,400,400,'complete')]
        assert all(a['requested_contract_sha256'] == contract_hash for a in attempts)
        assert record['boundary_200_sha256'] == sha(folder / 'epoch-000200.pt')
        core_id = identity.replace('warmup-', 'core-', 1)
        checkpoint_rows = []
        for epoch in (50,100,200,400):
            state = torch.load(folder / f'epoch-{epoch:06}.pt', map_location='cpu', weights_only=True)
            paired = torch.load(CORE / 'runs' / core_id / f'epoch-{epoch:06}.pt', map_location='cpu', weights_only=True)
            assert state['contract'] == contract and state['contract_sha256'] == contract_hash
            assert state['epoch'] == epoch and state['history'] == history[:epoch]
            assert all(int(v['step']) == epoch * 35 for v in state['optimizer_state']['state'].values())
            assert set(state['rng_states']) == {'batch','posterior','evaluation'}
            # Same shapes/schedules consume the same RNG streams despite distinct parameters.
            for stream in state['rng_states']:
                assert torch.equal(state['rng_states'][stream], paired['rng_states'][stream])
            checkpoint_rows.append({'epoch': epoch, 'optimizer_steps': epoch * 35,
                                    'all_paired_rng_states_equal': True})
            if epoch == 400:
                equal(state, torch.load(folder / 'latest.pt', map_location='cpu', weights_only=True))
        rows.append({'run_id': identity, 'history_entries': len(history), 'attempts': len(attempts),
                     'maximum_weighted_loss_float_error': max_loss_error,
                     'checkpoints': checkpoint_rows})
    # Small independent warmup resume crossing epoch 10; no development/final data.
    x = torch.tensor([[((i >> j) & 1) for j in range(4)] for i in range(16)], dtype=torch.float32)
    config = {'n':4,'latent_dim':2,'encoder_width':5,'decoder_width':5,'context':2}
    training = {'learning_rate':0.002,'batch_size':6,'gradient_clip':10.,'beta_schedule':'warmup10','validation_every':2}
    with tempfile.TemporaryDirectory(prefix='stage6-audit-warmup-') as tmp:
        common = dict(model_config=config,training_config=training,seeds=training_seeds(37),
                      data_id='synthetic-audit-only',checkpoint_epochs=(4,10,11))
        train_epochs(x,x,output_dir=Path(tmp)/'continuous',until_epoch=11,**common)
        train_epochs(x,x,output_dir=Path(tmp)/'resumed',until_epoch=4,**common)
        train_epochs(x,x,output_dir=Path(tmp)/'resumed',until_epoch=11,resume=True,**common)
        a = torch.load(Path(tmp)/'continuous/latest.pt',map_location='cpu',weights_only=True)
        b = torch.load(Path(tmp)/'resumed/latest.pt',map_location='cpu',weights_only=True)
        equal(a,b)
        assert [h['beta'] for h in a['history']] == [min(1.,e/10.) for e in range(1,12)]
    # Exercise the production preflight after independent artifact checks.
    run_stage6.verify_inputs(ROOT/'work/stage4-frozen-v1.0',
          ROOT/'work/stage4d-audit-20261031/stop-rule-erratum.json',
          ROOT/'data/development-stage4c-20261031',CORE)
    return {'status':'passed','created_at_utc':datetime.now(timezone.utc).isoformat(),
            'scope':'runner contracts, actual resume artifacts, paired RNG and bounded synthetic warmup resumption',
            'actual_runs_checked':9,'actual_checkpoints_checked':36,'attempt_records_checked':18,
            'paired_rng_states_checked':108,'actual_history_entries_checked':3600,
            'small_resume_check':{'continuous_epochs':11,'resumed_at_epoch':4,'all_saved_state_equal':True},
            'findings':[], 'runs':rows,
            'limits':['No full-budget retraining','No distribution forward integration repeated',
                      'No final evaluation data accessed','No cross-platform determinism claim'],
            'script_sha256':sha(Path(__file__)),
            'runner_sha256':sha(ROOT/'tools/run_stage6.py'),
            'results_sha256':sha(BASE/'results.json')}

if __name__ == '__main__':
    result=check()
    OUT.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('runs','limits')},ensure_ascii=False))
