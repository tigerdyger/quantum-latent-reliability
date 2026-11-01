"""Pre-seal integration on seven existing development holdout points only."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from quantum_latent.experiment import initialize_model
from tools.check_stage4d import load_development, read_json
from tools.run_stage7 import evaluate_checkpoint, evaluate_baseline, digest, object_sha256
from tools.verify_stage7 import Audit, check_readout, encoder_coordinates
from tools.verify_stage5 import verify_distribution, verify_dependence
from tools.verify_stage6 import verify_distribution_diagnostics
from tools.summarize_stage5 import _distribution_metrics

torch.set_num_threads(1)
protocol = read_json(ROOT / 'work/stage4-frozen-v1.0/protocol-v1.0.json')
core_dir = ROOT / 'work/stage5-main-20261031/run-01'
core = read_json(core_dir / 'results.json')
development, _ = load_development(protocol, ROOT / 'data/development-stage4c-20261031')
index = development['development_holdout_indices']
arrays = {key: development[key][index] for key in ('point_ids', 'targets')}
arrays['samples'] = development['readout_samples'][index]
audit = Audit()
selected = [r for r in core['planned_runs'] if r['seeds']['initialization'] == protocol['training']['training_seed_ids'][0]]
for run in selected:
    for epoch in (200, 400):
        path = core_dir / 'runs' / run['run_id'] / f'epoch-{epoch:06d}.pt'
        old = core['runs'][run['run_id']]['evaluations'][str(epoch)]
        result = evaluate_checkpoint(run, epoch, path, old, arrays, protocol, digest(core_dir / 'results.json'))
        model = initialize_model(run['model_config'], run['seeds']['initialization'])
        model.load_state_dict(torch.load(path, weights_only=True, map_location='cpu')['model_state'])
        latent = run['model_config']['latent_dim'] != 0
        if latent:
            check_readout(result['readout'], arrays, audit, probe=old['readout']['frozen_probe'],
                          coordinates=encoder_coordinates(model, arrays['samples']))
        assert result['distribution'] == old['distribution']
        verify_distribution(result['distribution'], development['probabilities'][development['train_indices']], protocol, latent, audit)
        _, diagnostic = _distribution_metrics(result['distribution'], has_latent=latent, protocol=protocol)
        diagnostic.update(schedule='core', run_id=run['run_id'], epoch=epoch)
        verify_distribution_diagnostics({'distribution_diagnostics': [diagnostic], 'unresolved_distribution_count': 0},
                                         {('core', run['run_id'], epoch): result['distribution']})
        verify_dependence(result['latent_dependence'], latent,
                          {'development_holdout_indices': np.arange(7)}, run['seeds']['evaluation'], audit)
        assert result['latent_dependence'] == old['latent_dependence']
        audit.counts['development_checkpoint_integrations'] += 1
for name, seed in [('pca', None), ('direct', None), *(('random_encoder', s) for s in protocol['training']['training_seed_ids'])]:
    result = evaluate_baseline(name, seed, core, core['planned_runs'], arrays)
    if name == 'direct':
        check_readout(result, arrays, audit, direct=True)
    elif name == 'pca':
        saved = core['baselines']['shared']['pca']; pca = saved['fitted_pca']
        coordinates = (2. * arrays['samples'].astype(float) - 1. - np.array(pca['mean'])) @ np.array(pca['components']).T
        check_readout(result, arrays, audit, probe=saved['frozen_probe'], coordinates=coordinates)
    else:
        model = initialize_model(selected[0]['model_config'], seed)
        check_readout(result, arrays, audit, probe=core['baselines']['random_encoder'][str(seed)]['frozen_probe'],
                      coordinates=encoder_coordinates(model, arrays['samples']))
    audit.counts['development_baselines'] += 1
receipt = {'status': 'passed', 'purpose': 'stage7_preseal_development_integration',
           'final_test_used': False, 'data_scope': 'existing seven development holdout points only',
           'counts': dict(audit.counts), 'max_absolute_differences': dict(audit.max_absolute_difference),
           'script_sha256': digest(__file__), 'core_results_sha256': digest(core_dir / 'results.json')}
print(json.dumps(receipt, indent=2))
