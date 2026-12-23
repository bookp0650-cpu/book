from pathlib import Path
import json,hashlib,subprocess
R=Path(__file__).resolve().parents[2];O=Path(__file__).resolve().parent

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
before=json.loads((O/'evidence/before_sha256.json').read_text());changed={};missing=[]
for rel,old in before.items():
 p=R/rel
 if not p.exists():missing.append(rel);continue
 now=sha(p)
 if now!=old:changed[rel]={'before':old,'after':now}
allowed={'captures/thesis/manip_100test/script/experiment_recognition.py','captures/thesis/manip_100test/script/test_target_height_75mm.py'}
assert set(changed)==allowed,(changed,missing)
assert not missing
folders=['analysis/recognition_offline_75mm_20261211','captures/thesis/manip_100test_75mm_20261211']
unchanged={}
for folder in folders:
 actual={str(p.relative_to(R)) for p in (R/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts}
 original={p for p in before if p.startswith(folder+'/')}
 assert actual==original
 unchanged[folder]={'file_count':len(actual),'all_sha256_unchanged':True,'file_set_unchanged':True}
result={'before_files_checked':len(before),'changed':changed,'missing':missing,'unexpected_changes':[],
 'preserved_directories':unchanged,'master_sha256_unchanged':sha(R/'master_json/master_20260216.json')==before['master_json/master_20260216.json'],
 'new_experiment_code':['captures/thesis/manip_100test/script/test_ocr_lifecycle.py'],
 'new_test_sha256':sha(R/'captures/thesis/manip_100test/script/test_ocr_lifecycle.py')}
(O/'evidence/preservation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
paths=list((R/'captures/thesis/manip_100test/script').glob('*.py'))+[R/'Dynamixel_win_pro_hand_book/HandBook_Retrieval.py']+list(O.glob('*.py'))
for p in paths:compile(p.read_bytes(),str(p),'exec')
(O/'evidence/syntax.json').write_text(json.dumps({'checked':len(paths),'errors':[]},indent=2))
report=O/'REPORT.md';s=report.read_text().replace('28 Pythonファイル',f'{len(paths)} Pythonファイル');report.write_text(s)
(O/'evidence/git_status_after.txt').write_text(subprocess.check_output(['git','status','--short'],text=True))
print(json.dumps(result,ensure_ascii=False,indent=2));print('syntax_files',len(paths))
