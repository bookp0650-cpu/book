from pathlib import Path
import hashlib,json,subprocess,sys,time
R=Path(__file__).resolve().parents[2];O=Path(__file__).resolve().parent
NEW=R/'captures/thesis/manip_100test/script/formal75'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def paths():
 result=set()
 for folder in ('captures/thesis/manip_100test','backups','analysis/recognition_offline_75mm_20261211','captures/thesis/manip_100test_75mm_20261211','captures/thesis/manip_100test_75mm_pilot_20261215','captures/thesis/manip_100test_75mm_formal_20261215'):
  result.update(p for p in (R/folder).rglob('*') if p.is_file() and not p.is_relative_to(NEW))
 for name in subprocess.check_output(['git','ls-files','-z'],cwd=R).decode().split('\0'):
  p=R/name
  if name and p.is_file():result.add(p)
 for folder in ('Dynamixel_win_pro_hand_book','xarm7/control','detection/pro_handbook/sam_py_demo'):
  result.update((R/folder).rglob('*.py'))
 for n in ('captures/retrieval_log.ods','captures/j1_current_summary.csv','captures/j1_current_summary_v2.csv','master_json/master_20260216.json'):
  if (R/n).exists():result.add(R/n)
 model=json.loads((R/'analysis/recognition_offline_75mm_20261211/evaluation_manifest.json').read_text())['models_sha256']
 result.update(Path(p) for p in model)
 return sorted(result)
phase=sys.argv[1];start=time.monotonic();files=paths()
def key(p):return str(p.relative_to(R)) if p.is_relative_to(R) else str(p)
values={key(p):{'sha256':sha(p),'bytes':p.stat().st_size} for p in files}
if phase=='before':
 (O/'evidence/protected_before.json').write_text(json.dumps(values,ensure_ascii=False,indent=2))
 (O/'evidence/git_status_before.txt').write_text(subprocess.check_output(['git','status','--short','--untracked-files=no'],cwd=R,text=True))
else:
 old=json.loads((O/'evidence/protected_before.json').read_text())
 delta={k:{'before':old.get(k),'after':values.get(k)} for k in old.keys()|values.keys() if old.get(k)!=values.get(k)}
 report={'files':len(old),'bytes':sum(v['bytes'] for v in old.values()),'differences':delta,'all_preserved':not delta}
 (O/'evidence/preservation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));print(report)
print(phase,len(values),'files',round(time.monotonic()-start,1),'s',flush=True)
