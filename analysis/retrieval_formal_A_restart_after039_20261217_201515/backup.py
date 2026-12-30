"""One-time authorized backup; original run/source/runtime are read-only inputs."""
from pathlib import Path
from datetime import datetime
import csv,hashlib,json,os,shutil
OUT=Path(__file__).resolve().parent
P=json.loads((OUT/'paths.json').read_text())
ROOT=Path(P['project']);OLD=Path(P['old']);RUNTIME=Path(P['old_runtime']);BACKUP=Path(P['backup'])
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def idle():
 found=[]
 for p in Path('/proc').glob('[0-9]*'):
  try:
   args=(p/'cmdline').read_bytes().decode(errors='replace').split('\0')
   if any(len(a)<400 and any(s in a for s in ['retrieval_100test.py','retrieval_100test_worker.py','paddle_ocr_worker.py','experiment_ocr_worker.py','_runtime/launch.py']) for a in args):found.append(dict(pid=int(p.name),args=args))
  except (FileNotFoundError,ProcessLookupError,PermissionError):pass
 inode=(OLD/'.experiment.lock').stat().st_ino
 locks=[s for s in Path('/proc/locks').read_text().splitlines() if str(inode) in s]
 result=dict(at=datetime.now().astimezone().isoformat(),processes=found,lock_entries=locks,lock_inode=inode)
 if found or locks:raise RuntimeError('Experiment/OCR process or lock present; no backup/preparation permitted: '+json.dumps(result))
 return result
def inventory(root):
 return {str(p.relative_to(root)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(root.rglob('*')) if p.is_file()}
def run():
 before_idle=idle();write(OUT/'process_before_backup.json',before_idle)
 assert not BACKUP.exists(), 'Never overwrite a backup'
 conditions=json.loads((OLD/'experiment_conditions.json').read_text())['conditions']
 files=set(conditions['source_sha256'])
 # Supplement frozen set with actual local dependency candidates and dedicated tests/docs.
 with (ROOT/'analysis/retrieval_tracking039_environment_audit_20261217/source_inventory.csv').open(encoding='utf-8-sig') as f:
  files.update(str(Path(r['path']).relative_to(ROOT)) for r in csv.DictReader(f))
 dedicated=ROOT/'captures/thesis/manip_100test/script/formal75'
 files.update(str(p.relative_to(ROOT)) for p in dedicated.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
 files.add('Retrieval_integration_from_capture_roop.py')
 files.add(conditions['plan']['master_path'].removeprefix(str(ROOT)+'/'))
 sources={};host_reference={}
 saved_sources=ROOT/'captures/thesis/manip_100test_75mm_formal_A_20261216_backups/restart_20261216_224452/source_snapshot'
 for rel in sorted(files):
  p=ROOT/rel
  if rel=='detection/pro_handbook/sam_py_demo/Storage_SAM3_image_merge.py':p=RUNTIME/'frozen/Storage_SAM3_image_merge.py'
  assert p.is_file(),p
  h=sha(p)
  if rel in conditions['source_sha256'] and h!=conditions['source_sha256'][rel]:
   host_reference[rel]=dict(source=str(p),bytes=p.stat().st_size,sha256=h)
   p=saved_sources/rel;h=sha(p)
   assert h==conditions['source_sha256'][rel],rel
  sources[rel]=dict(source=str(p),bytes=p.stat().st_size,sha256=h)
 rel='detection/pro_handbook/sam_py_demo/Storage_SAM3_image_merge.py';p=ROOT/rel
 host_reference[rel]=dict(source=str(p),bytes=p.stat().st_size,sha256=sha(p))
 before=dict(experiment=inventory(OLD),runtime=inventory(RUNTIME),source_snapshot={k:{x:v[x] for x in ['bytes','sha256']} for k,v in sources.items()},host_current_reference={k:{x:v[x] for x in ['bytes','sha256']} for k,v in host_reference.items()})
 write(OUT/'backup_inputs_before.json',before)
 # Recheck after hashing, immediately before copy.
 idle()
 BACKUP.mkdir(parents=True,exist_ok=False)
 shutil.copytree(OLD,BACKUP/'experiment',copy_function=shutil.copy2)
 shutil.copytree(RUNTIME,BACKUP/'runtime',copy_function=shutil.copy2)
 for rel,meta in sources.items():
  dst=BACKUP/'source_snapshot'/rel;dst.parent.mkdir(parents=True,exist_ok=True)
  shutil.copy2(meta['source'],dst)
 for rel,meta in host_reference.items():
  dst=BACKUP/'host_current_reference'/rel;dst.parent.mkdir(parents=True,exist_ok=True)
  shutil.copy2(meta['source'],dst)
 after={k:inventory(BACKUP/k) for k in before}
 assert before==after,'Backup verification failed'
 assert before['experiment']==inventory(OLD),'Original changed during copy'
 assert before['runtime']==inventory(RUNTIME),'Runtime changed during copy'
 for rel,meta in sources.items():assert sha(Path(meta['source']))==meta['sha256'],rel
 after_idle=idle()
 write(BACKUP/'FILE_MANIFEST.json',after);write(BACKUP/'SOURCE_ORIGINS.json',sources)
 write(BACKUP/'HOST_CURRENT_REFERENCE_ORIGINS.json',host_reference)
 summary=json.loads((OLD/'summary.json').read_text())
 journals=[json.loads(p.read_text()) for p in (OLD/'trials').glob('*/result.json')]
 pending=[j['trial_id'] for j in journals if j.get('result') is None]
 restoration=[j['trial_id'] for j in journals if j.get('result') is not None and not j.get('restoration_confirmed')]
 trial039=next(j for j in journals if j['trial_id']=='039')
 assert trial039['result']['manual_success']==0
 reason='実験039で特徴点追跡がLOSTとなり、位置補正前に出庫動作が中断された。撮像条件および実行環境の影響を調査したが、根本原因は特定できていない。今回の系列を途中中止し、全100件を独立した新系列で再実施する。'
 event=dict(schema_version=1,recorded_at=datetime.now().astimezone().isoformat(),record_type='series_discontinuation',reason=reason,
            old_results_root=str(OLD),backup_root=str(BACKUP),last_experiment='039',
            recorded_at_definition='Time discontinuation record was written, not inferred physical stop time',
            old_summary=summary,pending=pending,restoration_confirmation_waiting=restoration,
            trial039=trial039['result'],trial039_preserved_as_failure=True,
            condition_manifest_sha256=sha(OLD/'experiment_conditions.json'),conditions=conditions,
            pause_records=[json.loads(p.read_text()) for p in (OLD/'pauses').glob('*.json')],
            planned_new_results_root=P['new'],new_series_aggregates='Independent; old 039 failure and discontinued-series records retained unchanged',
            physical_restoration_confirmed_by_this_work=False)
 write(BACKUP/'DISCONTINUATION.json',event)
 verification=dict(verified_at=datetime.now().astimezone().isoformat(),groups={k:dict(files=len(v),bytes=sum(x['bytes'] for x in v.values())) for k,v in after.items()},
                   total_payload_files=sum(len(v) for v in after.values()),total_payload_bytes=sum(x['bytes'] for v in after.values() for x in v.values()),
                   all_sha256_match=True,source_unchanged_during_copy=True,frozen_sources_matched=len(conditions['source_sha256']),
                   pending=pending,restoration_waiting=restoration,process_after=after_idle)
 write(BACKUP/'VERIFICATION.json',verification);write(OUT/'backup_verification.json',verification)
 print(json.dumps(verification,ensure_ascii=False,indent=2))
if __name__=='__main__':run()
