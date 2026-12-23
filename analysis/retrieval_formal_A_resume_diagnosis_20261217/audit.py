"""Read-only frozen/current audit. Outputs only in this new analysis directory."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import sys,json,hashlib,difflib,csv,subprocess,ast
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
SCRIPT=ROOT/'captures/thesis/manip_100test/script/formal75'
RUN=ROOT/'captures/thesis/manip_100test_75mm_formal_A_restart_20261216_224452'
BACKUP=ROOT/'captures/thesis/manip_100test_75mm_formal_A_20261216_backups/restart_20261216_224452'
sys.dont_write_bytecode=True;sys.path.insert(0,str(SCRIPT))
import experiment_conditions as c
import experiment_runtime as rt

def sha(p):return c.sha256(p)
def write(name,x):(OUT/name).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
saved=json.loads((RUN/c.CONDITIONS_FILE).read_text());old=saved['conditions'];new=c.collect_conditions()
write('current_conditions.json',new)
changed_sections=[k for k in old.keys()|new.keys() if old.get(k)!=new.get(k)]
oldfiles=old['source_sha256'];newfiles=new['source_sha256'];rows=[]
for rel in sorted(oldfiles.keys()|newfiles.keys()):
 a,b=oldfiles.get(rel),newfiles.get(rel);p=ROOT/rel
 before=BACKUP/'source_snapshot'/rel
 status='unchanged' if a==b else 'added' if a is None else 'deleted' if b is None else 'modified'
 rows.append(dict(path=str(p),status=status,old_sha256=a,new_sha256=b,
   old_snapshot_mtime_jst=datetime.fromtimestamp(before.stat().st_mtime,ZoneInfo('Asia/Tokyo')).isoformat() if before.exists() else None,
   current_mtime_jst=datetime.fromtimestamp(p.stat().st_mtime,ZoneInfo('Asia/Tokyo')).isoformat() if p.exists() else None,
   snapshot_sha_verified=sha(before)==a if before.is_file() else False))
 if status=='modified' and before.is_file():
  assert sha(before)==a
  d=''.join(difflib.unified_diff(before.read_text().splitlines(True),p.read_text().splitlines(True),fromfile=str(before),tofile=str(p)))
  (OUT/(p.name+'.diff')).write_text(d)
with (OUT/'source_comparison.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
extra=[]
for rel,info in json.loads((BACKUP/'source_manifest.json').read_text()).items():
 p=ROOT/rel;actual=sha(p) if p.is_file() else None
 if actual!=info['sha256']:extra.append(dict(path=str(p),old=info['sha256'],new=actual))
try:c.validate_prepared(RUN);error=None
except RuntimeError as exc:error=str(exc)
s=rt.Session(RUN);s.load()
state=dict(summary=rt.summary_for(s.rows,s.attempt_rows),pending=[m['trial_id'] for m in s.pending],restoration=s.needs_restoration,next_plan=s.next_plan,
 last_manifest=[dict(trial_id=m['trial_id'],restoration_confirmed=m['restoration_confirmed'],phase=m['phase']) for m in s.manifests[-1:]])
write('state.json',state)
status=subprocess.run([sys.executable,'-B',str(SCRIPT/'retrieval_100test.py'),'--status','--results-root',str(RUN)],capture_output=True,text=True,check=True)
(OUT/'status.log').write_text(status.stdout+status.stderr)
start=json.loads((RUN/'experiment_start.json').read_text());condhash=sha(RUN/c.CONDITIONS_FILE)
provenance=json.loads((RUN/'restart_provenance/restart_record.json').read_text())
checks=dict(checked_at=datetime.now(ZoneInfo('Asia/Tokyo')).isoformat(),python=sys.executable,changed_sections=changed_sections,
 modified=[r for r in rows if r['status']=='modified'],added=[r for r in rows if r['status']=='added'],deleted=[r for r in rows if r['status']=='deleted'],
 fixed_files_count=len(rows),unchanged_files_count=sum(r['status']=='unchanged' for r in rows),snapshot199_changes=extra,
 current_validation_error=error,all_other_condition_sections_identical=all(old[k]==new[k] for k in old if k!='source_sha256'),
 fixed_manifest_sha256=condhash,manifest_matches_launch=condhash==start['conditions_sha256'],manifest_matches_preparation=condhash==provenance['new_conditions_file_sha256'],
 plan_sha256=sha(RUN/'experiment_plan.csv'),plan_matches_fixed_hash=sha(RUN/'experiment_plan.csv')==saved['plan_sha256'],
 plan_matches_backup=(RUN/'experiment_plan.csv').read_bytes()==(BACKUP/'experiment/experiment_plan.csv').read_bytes(),
 master=old['plan']['master_path'],master_sha256=new['plan']['master_sha256'],model=new['model'],recognition_models_count=len(new['recognition_model_sha256']),
 scoped_conclusion='Fixed source set and archived 199 sources only; no complete repository baseline exists here.',
 no_hardware_imports_or_service_calls=True)
write('comparison.json',checks)
print(json.dumps(checks,ensure_ascii=False,indent=2))
