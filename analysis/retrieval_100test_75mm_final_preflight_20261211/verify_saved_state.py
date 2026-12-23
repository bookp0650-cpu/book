"""Read-only state/hash audit. Writes only new evidence in this analysis directory."""
import collections
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
NEW = ROOT / 'captures/thesis/manip_100test_75mm_20261211'
OLD = ROOT / 'captures/thesis/manip_100test'
PRIOR = ROOT / 'analysis/retrieval_100test_target_height_75mm_20261211'

def read(path):
    return json.loads(path.read_text())

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def rows(path):
    if not path.exists():
        return []
    with path.open(newline='') as f:
        return list(csv.DictReader(f))

def save(name, value):
    (OUT / 'evidence' / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')

frozen = read(NEW / 'experiment_conditions.json')
plan = rows(NEW / 'experiment_plan.csv')
results = rows(NEW / 'results.csv')
attempts = rows(NEW / 'attempts.csv')
done = {r['trial_id'] for r in results}
state = {
    'observed_at': datetime.now().astimezone().isoformat(),
    'target_height_m': frozen['conditions']['target_height_m'],
    'plan_rows': len(plan), 'unique_books': len({p['book_id'] for p in plan}),
    'repetitions_per_book': dict(collections.Counter(p['book_id'] for p in plan)),
    'ordered_ids_are_001_to_100': [p['trial_id'] for p in plan] == [f'{i:03d}' for i in range(1,101)],
    'completed': len(results), 'recorded_attempts': len(attempts),
    'trial_files': [str(p.relative_to(NEW)) for p in (NEW/'trials').rglob('*') if p.is_file()],
    'next_trial': next((p['trial_id'] for p in plan if p['trial_id'] not in done), None),
    'plan_hash_matches': sha(NEW/'experiment_plan.csv') == frozen['plan_sha256'],
    'experiment_started_at': frozen['experiment_started_at'],
    'start_record_exists': (NEW/'experiment_start.json').exists(),
    'roots_disjoint': NEW.resolve() != OLD.resolve() and OLD.resolve() not in NEW.resolve().parents and NEW.resolve() not in OLD.resolve().parents,
    'symlinks_in_new_root': [str(p) for p in NEW.rglob('*') if p.is_symlink()],
}
state['pending'] = 0 if not state['trial_files'] else 'requires manifest review'
save('preflight_state.json', state)

model = frozen['conditions']['model']
path = Path(model['path'])
model_check = {'path': str(path), 'disk_sha256_now': sha(path), 'prepared_disk_sha256': model['disk_sha256'], 'expected_sha256': model['expected_sha256']}
for label, folder in [('dec10', 'recognition_offline_current_20261210'), ('height75', 'recognition_offline_75mm_20261211')]:
    manifest = read(ROOT/'analysis'/folder/'evaluation_manifest.json')
    candidates = {p: h for p,h in manifest['models_sha256'].items() if Path(p).name == path.name}
    model_check[label+'_manifest_checkpoint'] = candidates
    model_check[label+'_matches'] = len(candidates) == 1 and next(iter(candidates.values())) == model_check['disk_sha256_now']
model_check['prepared_matches_disk'] = model['disk_sha256'] == model_check['disk_sha256_now'] == model['expected_sha256']
save('model_comparison.json', model_check)

legacy = read(PRIOR/'legacy_tree_after.json')
expected = {r['path']: r for r in legacy}
current_paths = {str(p.relative_to(OLD)) for p in OLD.rglob('*') if p.is_file()}
changed = []
for rel, entry in expected.items():
    p = OLD / rel
    if not p.is_file() or p.stat().st_size != entry['size'] or sha(p) != entry['sha256']:
        changed.append(rel)
sources = read(OUT/'evidence/source_before.json')
new_before = read(OUT/'evidence/new_experiment_before.json')
unchanged_before_height = {}
for name in ('experiment_tracking.py','experiment_recognition.py','test_experiment_diagnostics.py','test_retry_capture.py'):
    unchanged_before_height[name] = sha(OLD/'script'/name) == sha(PRIOR/'before'/name)
preservation = {
    'legacy_baseline': str(PRIOR/'legacy_tree_after.json'),
    'legacy_baseline_count': len(legacy), 'legacy_current_count': len(current_paths),
    'legacy_data_excluding_current_script_count': sum(not p.startswith('script/') for p in expected),
    'legacy_data_excluding_current_script_bytes': sum(r['size'] for p,r in expected.items() if not p.startswith('script/')),
    'legacy_changed_or_missing': changed, 'legacy_added': sorted(current_paths - expected.keys()),
    'source_count': len(sources),
    'source_changed_since_preflight': [r['path'] for r in sources if sha(Path(r['path'])) != r['sha256']],
    'source_mismatch_frozen': [r['path'] for r in sources if sha(Path(r['path'])) != r['frozen_sha256']],
    'new_root_before_count': len(new_before),
    'new_root_now_count': sum(p.is_file() for p in NEW.rglob('*')),
    'new_root_changed_or_missing': [r['path'] for r in new_before if not Path(r['path']).is_file() or sha(Path(r['path'])) != r['sha256']],
    'failed_test_sources_equal_before_75mm': unchanged_before_height,
}
save('preservation.json', preservation)
print(json.dumps({'state':state,'model':model_check,'preservation':preservation}, ensure_ascii=False, indent=2))
