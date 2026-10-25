"""Bounded metadata survey reusing SFM discovery without modifying its repo."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

SFM = Path('/Users/shaokang/workplace/AI4QC/SFMSafeLens')
SOURCE = SFM / 'packages/literature-mining/src'
sys.path.insert(0, str(SOURCE))
from sfmsafelens_literature.sources import SourceQuery
from sfmsafelens_literature.discovery.network import build_live_adapter_factory
from sfmsafelens_literature.discovery.runner import run_discovery_queries
from sfmsafelens_literature.discovery.models import PilotThresholds
from sfmsafelens_literature.discovery.io import DiscoveryOutputStore

QUERIES = {
    'states': 'all:"neural quantum" AND (all:ground OR all:excited OR all:wavefunction)',
    'dynamics': '(all:"neural operator" OR all:"neural network") AND all:quantum AND all:dynamics',
    'tomography': '(all:"neural network" OR all:"deep learning") AND (all:tomography OR all:"Hamiltonian learning")',
    'phases': '(all:"neural network" OR all:"deep learning") AND all:quantum AND (all:phase OR all:critical)',
    'control': '(all:"reinforcement learning" OR all:"neural network") AND all:"quantum control"',
    'latent_physics': '(all:latent OR all:autoencoder) AND all:quantum AND (all:interpretable OR all:dynamics)',
    'graph_language': '(all:molecular OR all:chemical) AND (all:"graph language" OR all:"graph-language" OR all:"molecule-text")',
    'concepts': '(all:molecular OR all:physics OR all:scientific) AND (all:"concept bottleneck" OR all:"concept alignment" OR all:"latent representations")',
    'explanations': '(all:molecular OR all:chemical) AND (all:faithful OR all:counterfactual) AND (all:explanation OR all:interpretability)',
}
DATE_FILTER = 'submittedDate:[202301010000 TO 202610252359]'

def make_query(name: str, query: str) -> SourceQuery:
    return SourceQuery(query_id=f'survey_{name}', topic_track='scientific_representation',
        concept_group=name, query_family='representation', query_variant='broad',
        query_purpose='broad_discovery', platform='arxiv', query_semantics='boolean',
        expected_entities=('paper', 'representation'), safety_level='non_operational',
        query_string=f'({query}) AND {DATE_FILTER}')

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--query', choices=tuple(QUERIES), action='append')
    parser.add_argument('--limit', type=int, default=20)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    selected = [make_query(n, QUERIES[n]) for n in (args.query or QUERIES)]
    manifest = {
        'started_at_utc': datetime.now(timezone.utc).isoformat(),
        'cutoff_date': '2026-10-25', 'limit_per_query': args.limit,
        'source_repo': str(SFM),
        'source_revision': subprocess.check_output(['git', '-C', str(SFM), 'rev-parse', 'HEAD'], text=True).strip(),
        'source_git_status': subprocess.check_output(['git', '-C', str(SFM), 'status', '--porcelain'], text=True),
        'source_sha256': {str(p.relative_to(SFM)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((SOURCE / 'sfmsafelens_literature/discovery').glob('*.py'))},
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'queries': [asdict(q) for q in selected],
        'scope': 'Metadata only; no LLM calls, no paid API, no PDF or model download; top relevance results, not exhaustive.',
    }
    (args.output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    factory = build_live_adapter_factory(user_agent='SC4001TopicSurvey/0.1 (metadata-only)', timeout=15)
    successful = []
    failures = 0
    for query in selected:
        pilot = run_discovery_queries([query], adapter_factory=factory,
            results_dir=args.output, run_id='survey-pilot', mode='hit_count', limit=1,
            thresholds=PilotThresholds(too_narrow_max=0, too_broad_min=10000))[0]
        print(query.concept_group, 'pilot', pilot.outcome.status, 'hits', pilot.outcome.hit_count, flush=True)
        if pilot.outcome.status != 'ok':
            failures += 1
            if failures >= 2:
                print('Stopped after two source failures; no empty-result interpretation.', flush=True)
                break
            continue
        if pilot.pilot_decision != 'ok_for_import':
            continue
        import time
        time.sleep(3)
        DiscoveryOutputStore(args.output).require_importable_pilot([query])
        result = run_discovery_queries([query], adapter_factory=factory,
            results_dir=args.output, run_id='survey-discovery', mode='discover', limit=args.limit)[0]
        print(query.concept_group, 'discover', result.outcome.status, 'exported', len(result.outcome.candidates), flush=True)
        successful.extend(result.outcome.candidates)
        time.sleep(3)
    unique = {}
    for record in successful:
        key = record.doi or record.arxiv_id or record.title.casefold()
        if key not in unique:
            unique[key] = {'record': asdict(record), 'query_ids': []}
        unique[key]['query_ids'].append(record.query_id)
    with (args.output / 'deduplicated.jsonl').open('w') as handle:
        for record in unique.values():
            handle.write(json.dumps(record, ensure_ascii=False) + '\n')
    manifest.update(completed_at_utc=datetime.now(timezone.utc).isoformat(),
        exported_records=len(successful), unique_records=len(unique), source_failures=failures)
    (args.output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print('exported', len(successful), 'unique', len(unique), flush=True)

if __name__ == '__main__':
    main()
