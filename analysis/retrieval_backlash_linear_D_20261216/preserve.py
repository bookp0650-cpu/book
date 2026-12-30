"""Read-only source/data inventory; writes only to this analysis directory."""
from pathlib import Path
import hashlib,json,sys,subprocess,shutil,time
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
EDIT=ROOT/'captures/thesis/manip_100test/script/formal75'
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def inventory():
 paths=set()
 for base in (ROOT/'captures/thesis',ROOT/'analysis'):
  paths.update(p for p in base.rglob('*') if p.is_file() and not p.is_relative_to(OUT) and not p.is_relative_to(EDIT))
 for rel in subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode().split('\0'):
  p=ROOT/rel
  if p.is_file() and p.suffix.lower() in ('.py','.yaml','.yml','.json','.toml','.sh') and not p.is_relative_to(EDIT):paths.add(p)
 # Include untracked common configuration/source without importing it.
 for base in (ROOT/'Dynamixel_win_pro_hand_book',ROOT/'xarm7'):
  paths.update(p for p in base.rglob('*') if p.is_file() and p.suffix in ('.py','.yaml','.yml','.json'))
 result={};cache={}
 for p in sorted(paths):
  st=p.stat();key=(st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns)
  sha=cache.get(key)
  if sha is None:sha=digest(p);cache[key]=sha
  result[str(p.relative_to(ROOT))]={'size':st.st_size,'sha256':sha}
 return result
if __name__=='__main__':
 phase=sys.argv[1]
 if phase=='before':
  if (OUT/'preservation_before.json').exists():raise SystemExit('existing baseline; refusing overwrite')
  shutil.copytree(EDIT,OUT/'source_before',ignore=shutil.ignore_patterns('__pycache__'))
  (OUT/'git_status_before.txt').write_text(subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True))
 data=inventory();(OUT/f'preservation_{phase}.json').write_text(json.dumps(data,ensure_ascii=False,indent=2))
 summary={'phase':phase,'files':len(data),'bytes':sum(v['size'] for v in data.values())}
 if phase=='after':
  old=json.loads((OUT/'preservation_before.json').read_text())
  summary.update(changed=[p for p in old if p in data and old[p]!=data[p]],missing=sorted(old.keys()-data.keys()),added=sorted(data.keys()-old.keys()))
 (OUT/f'preservation_{phase}_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary))
