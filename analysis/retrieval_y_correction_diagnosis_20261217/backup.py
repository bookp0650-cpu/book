"""Authorized preservation only; never alters experiment input files."""
from pathlib import Path
from datetime import datetime
import json,hashlib,shutil
OUT=Path(__file__).resolve().parent; ROOT=OUT.parent.parent
OLD=ROOT/'captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515'
RUNTIME=Path(str(OLD)+'_runtime')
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
 r=dict(at=datetime.now().astimezone().isoformat(),processes=found,lock_entries=locks,lock_inode=inode)
 if found or locks:raise RuntimeError(json.dumps(r))
 return r
def inv(root):return {str(p.relative_to(root)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(root.rglob('*')) if p.is_file()}
def main():
 before_process=idle()
 stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
 backup=Path(str(OLD)+'_backups')/('discontinued_'+stamp)
 before=dict(experiment=inv(OLD),runtime=inv(RUNTIME))
 write(OUT/'backup_inputs_before.json',before)
 idle();backup.mkdir(parents=True,exist_ok=False)
 for name,p in [('experiment',OLD),('runtime',RUNTIME)]:shutil.copytree(p,backup/name,copy_function=shutil.copy2)
 after={name:inv(backup/name) for name in before}
 assert before==after
 assert before==dict(experiment=inv(OLD),runtime=inv(RUNTIME))
 conditions=json.loads((OLD/'experiment_conditions.json').read_text())['conditions']
 snapshot=OLD/'preparation_evidence/source_snapshot'
 source_check={rel:sha(snapshot/rel)==h for rel,h in conditions['source_sha256'].items()}
 assert all(source_check.values())
 journals=[json.loads(p.read_text()) for p in (OLD/'trials').glob('*/result.json')]
 summary=json.loads((OLD/'summary.json').read_text())
 state=dict(summary=summary,pending=[j['trial_id'] for j in journals if not j.get('result')],restoration_waiting=[j['trial_id'] for j in journals if j.get('result') and not j.get('restoration_confirmed')])
 event=dict(recorded_at=datetime.now().astimezone().isoformat(),recorded_at_definition='Preservation record creation time; not an inferred physical stop time',reason='リーチング終了時には把持位置が合っているように見えるが、Y方向位置補正により位置がずれる現象を目視した。特に「英語論文のミス100」で複数回発生。原因調査のため今回の系列を途中中止し、調査後に別途再実験を検討する。',source=str(OLD),state=state,conditions=conditions,manifest_sha256=sha(OLD/'experiment_conditions.json'),physical_restoration_confirmed=False,new_series_created=False,pause_records=[json.loads(p.read_text()) for p in (OLD/'pauses').glob('*.json')])
 verify=dict(backup=str(backup),groups={k:dict(files=len(v),bytes=sum(r['bytes'] for r in v.values())) for k,v in before.items()},all_sha256_match=True,inputs_unchanged=True,frozen_sources_verified=len(source_check),process_before=before_process,process_after=idle(),state=state)
 write(backup/'FILE_MANIFEST.json',after);write(backup/'DISCONTINUATION.json',event);write(backup/'VERIFICATION.json',verify)
 write(OUT/'DISCONTINUATION.json',event);write(OUT/'backup_verification.json',verify)
 print(json.dumps(verify,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
