"""Read/AST/hash only. No project-module import or condition-preparation call."""
from pathlib import Path
import ast,csv,json,hashlib,sys,subprocess,difflib
from datetime import datetime
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
RUN=ROOT/'captures/thesis/manip_100test_75mm_formal_A_restart_20261216_224452'
CODE=ROOT/'captures/thesis/manip_100test/script/formal75'
OLD=ROOT/'captures/thesis/manip_100test_75mm_formal_A_20261216_backups/restart_20261216_224452/source_snapshot'
RUNTIME=RUN.with_name(RUN.name+'_runtime')
BASE=json.loads((ROOT/'analysis/retrieval_formal_A_preparation_20261216/preservation_before.json').read_text())
FIXED=json.loads((RUN/'experiment_conditions.json').read_text())['conditions']['source_sha256']
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def save(name,rows):
 if not rows:return
 with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def write(n,x):(OUT/n).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')

roots=[ROOT,CODE,ROOT/'detection/pro_handbook/sam_py_demo',ROOT/'xarm7/xArm-Python-SDK']
def resolve(name):
 for root in roots:
  base=root/Path(*name.split('.'))
  if base.with_suffix('.py').is_file():return base.with_suffix('.py')
  if (base/'__init__.py').is_file():return base/'__init__.py'
 return None
def imports(p):
 try:t=ast.parse(p.read_text())
 except Exception:return []
 result=[]
 # Static superset: includes function-local and conditional imports. Not executed proof.
 for n in ast.walk(t):
  names=[]
  if isinstance(n,ast.Import): names=[a.name for a in n.names]
  elif isinstance(n,ast.ImportFrom):
   mod=n.module or ''
   if n.level:
    base=p.parent
    for _ in range(n.level-1):base=base.parent
    mod='.'.join((*base.relative_to(ROOT).parts,*mod.split('.'))).strip('.')
   names=[mod]+[mod+'.'+a.name for a in n.names if a.name!='*']
  for name in names:
   q=resolve(name)
   if q: result.append((n.lineno,name,q))
 return result

todo=[CODE/'retrieval_100test.py',CODE/'retrieval_100test_worker.py',CODE/'experiment_ocr_worker.py']
seen=set();edges=[]
while todo:
 p=todo.pop()
 if p in seen or not p.is_file():continue
 seen.add(p)
 for line,name,q in imports(p):
  edges.append(dict(importer=str(p.relative_to(ROOT)),line=line,module=name,candidate=str(q.relative_to(ROOT))))
  if q not in seen:todo.append(q)
# The OCR child is a path-based Popen target, not an import.
for p in CODE.glob('*.py'):
 if p.name=='experiment_paddle_worker.py':seen.add(p)
save('static_import_edges.csv',edges)

rows=[];changed=[]
union={ROOT/k for k in FIXED}|seen|{ROOT/str(p.relative_to(OLD)) for p in OLD.rglob('*') if p.is_file()}
for p in sorted(union):
 rel=str(p.relative_to(ROOT));old=OLD/rel; fixed=FIXED.get(rel)
 host=sha(p) if p.is_file() else None
 isolated=sha(RUNTIME/'frozen/Storage_SAM3_image_merge.py') if p.name=='Storage_SAM3_image_merge.py' and fixed else host
 base=BASE.get(rel,{})
 r=dict(path=str(p),fixed=fixed is not None,static_dependency=p in seen,
        fixed_sha256=fixed,archived_source_sha256=sha(old) if old.is_file() else None,
        pre_A_baseline_sha256=base.get('sha256'),host_sha256=host,isolated_sha256=isolated,
        host_mtime=datetime.fromtimestamp(p.stat().st_mtime).astimezone().isoformat() if p.exists() else None,
        host_ctime=datetime.fromtimestamp(p.stat().st_ctime).astimezone().isoformat() if p.exists() else None,
        fixed_match_isolated=isolated==fixed if fixed else None,
        earlier_baseline_match=host==base.get('sha256') if base else None)
 rows.append(r)
 if base and host!=base.get('sha256') and p in seen:
  candidates=[ROOT/k for k,v in BASE.items() if v.get('sha256')==base['sha256'] and (ROOT/k).is_file() and k!=rel]
  verified=[q for q in candidates if sha(q)==base['sha256']]
  changed.append(dict(**r,verified_old_candidates=[str(q) for q in verified]))
  if verified and p.is_file():
   diff=''.join(difflib.unified_diff(verified[0].read_text().splitlines(True),p.read_text().splitlines(True),fromfile=str(verified[0]),tofile=str(p)))
   (OUT/('diff_'+rel.replace('/','__')+'.txt')).write_text(diff)
save('source_inventory.csv',rows);write('changed_dependencies.json',changed)
# All project Python/config files in selected non-experiment source trees, beyond imports.
broad=[]
prefixes=('storage/','rs_d435i/','xarm7/control/','Dynamixel_win_pro_hand_book/','detection/pro_handbook/sam_py_demo/','detection/pro_handbook/thesis/')
for rel,info in BASE.items():
 if not rel.startswith(prefixes) or not rel.endswith(('.py','.yaml','.json')):continue
 p=ROOT/rel
 if not p.is_file() or sha(p)!=info['sha256']:
  broad.append(dict(path=rel,baseline_sha256=info['sha256'],current_sha256=sha(p) if p.is_file() else None,static_dependency=p in seen))
save('broad_source_changes.csv',broad)
summary=dict(frozen_count=len(FIXED),isolated_frozen_matches=sum(r['fixed_match_isolated'] is True for r in rows),
             static_local_dependencies=len(seen),static_unfrozen_dependencies=sum(p.relative_to(ROOT).as_posix() not in FIXED for p in seen),
             earlier_baseline_changed_dependencies=changed,static_unbaselined=[str(p.relative_to(ROOT)) for p in seen if str(p.relative_to(ROOT)) not in BASE],
             storage_import_reachable=any(p.name=='Storage_SAM3_image_merge.py' for p in seen),
             broad_changed_count=len(broad),limitation='Static dependency superset; historical 038 sys.modules and external binaries were not saved. Earlier pre-A baseline is not a per-038 snapshot.')
write('source_audit_summary.json',summary);print(json.dumps({k:v for k,v in summary.items() if k!='earlier_baseline_changed_dependencies'},ensure_ascii=False,indent=2))
