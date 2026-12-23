"""No hardware imports. New pilot excluded; old data never written."""
from pathlib import Path
import hashlib,json,sys,subprocess
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
NEW=ROOT/'captures/thesis/manip_100test_75mm_formal_A_20261216'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def scan():
 data={};files=set()
 for base in [ROOT/'captures/thesis',ROOT/'analysis',ROOT/'Dynamixel_win_pro_hand_book',ROOT/'master_json']:
  files.update(p for p in base.rglob('*') if p.is_file() and not p.is_relative_to(NEW) and not p.is_relative_to(OUT) and not p.is_relative_to(ROOT/'captures/thesis/manip_100test/script/formal75'))
 for rel in subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode().split('\0'):
  p=ROOT/rel
  if p.is_file() and p.suffix in ('.py','.yaml','.yml','.json','.sh'):files.add(p)
 for p in sorted(files):
  s=p.stat();v={'size':s.st_size,'mtime_ns':s.st_mtime_ns}
  if p.suffix.lower() in ('.json','.jsonl','.csv','.yaml','.yml','.py','.md','.sh','.log','.txt'):
   v['sha256']=sha(p)
  data[str(p.relative_to(ROOT))]=v
 return data
phase=sys.argv[1]
p=OUT/f'preservation_{phase}.json'
if phase=='before' and p.exists():raise SystemExit('baseline already exists')
data=scan();p.write_text(json.dumps(data,ensure_ascii=False,indent=2))
s={'files':len(data),'hashed_files':sum('sha256' in v for v in data.values()),'bytes':sum(v['size'] for v in data.values())}
if phase=='after':
 old=json.loads((OUT/'preservation_before.json').read_text())
 s.update(changed=[k for k in old if k in data and old[k]!=data[k]],missing=sorted(old.keys()-data.keys()),added=sorted(data.keys()-old.keys()))
(OUT/f'preservation_{phase}_summary.json').write_text(json.dumps(s,indent=2));print(json.dumps(s))
