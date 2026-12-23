"""Read-only original/backup verification; evidence writes confined to new analysis."""
from pathlib import Path
from datetime import datetime
import ast,json,runpy
OUT=Path(__file__).resolve().parent
helpers=runpy.run_path(str(OUT/'backup.py'))
P=helpers['P'];ROOT=Path(P['project']);OLD=Path(P['old']);NEW=Path(P['new']);BACKUP=Path(P['backup']);RT=Path(P['runtime'])
sha=helpers['sha'];inventory=helpers['inventory']
before=json.loads((OUT/'backup_inputs_before.json').read_text())
assert inventory(OLD)==before['experiment']
assert inventory(Path(P['old_runtime']))==before['runtime']
assert {k:inventory(BACKUP/k) for k in before}==before
for rel,meta in json.loads((BACKUP/'SOURCE_ORIGINS.json').read_text()).items():assert sha(Path(meta['source']))==meta['sha256'],rel
for rel,meta in json.loads((BACKUP/'HOST_CURRENT_REFERENCE_ORIGINS.json').read_text()).items():assert sha(Path(meta['source']))==meta['sha256'],rel
process=helpers['idle']()
lock=NEW/'.experiment.lock';new_lock_entries=[s for s in Path('/proc/locks').read_text().splitlines() if str(lock.stat().st_ino) in s]
assert not new_lock_entries
for f in RT.glob('*.py'):ast.parse(f.read_text())
assert not (NEW/'experiment_start.json').exists()
assert not list((NEW/'trials').glob('*/result.json'))
a=json.loads((OLD/'experiment_conditions.json').read_text());b=json.loads((NEW/'experiment_conditions.json').read_text())
assert a['conditions']==b['conditions']
checktext=(OUT/'check.log').read_text();check=json.loads(checktext[checktext.index('{'):])
assert check['fixed_conditions_pass'] and not check['pending'] and not check['restoration']
assert check['next_plan']['trial_id']=='001'
assert check['next_plan']['book_title']=='簡単実践ロボットシミュレーション'
assert check['summary']['completed_trials']==0 and check['summary']['total_attempt_count']==0
result=dict(at=datetime.now().astimezone().isoformat(),old_experiment_sha256_unchanged=True,old_runtime_sha256_unchanged=True,backup_payload_all_sha256_match=True,
            used_source_unchanged=True,host_current_yaml_and_storage_unchanged=True,conditions_identical=True,
            process=process,new_lock_entries=new_lock_entries,new_summary=check['summary'],new_pending=check['pending'],new_restoration=check['restoration'],next_plan=check['next_plan'],experiment_started=False)
(OUT/'final_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
(OUT/'new_runtime_hashes.json').write_text(json.dumps({str(f.relative_to(RT)):sha(f) for f in RT.rglob('*') if f.is_file()},indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k!='new_summary'},ensure_ascii=False,indent=2))
