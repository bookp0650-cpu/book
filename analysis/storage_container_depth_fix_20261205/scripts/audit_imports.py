"""Static transitive top-level local-import review. Never imports the targets."""
import ast,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];REPO=ROOT.parents[1];DEMO=REPO/'detection/pro_handbook/sam_py_demo'
seen={};stack=[DEMO/'get_book_points_sam3_refined_sam2_width.py']
def resolve(name):
 for base in [REPO,DEMO,DEMO/'OCR']:
  p=base/Path(*name.split('.'))
  for f in [p.with_suffix('.py'),p/'__init__.py']:
   if f.is_file():return f
 return None
while stack:
 p=stack.pop().resolve()
 if str(p) in seen:continue
 tree=ast.parse(p.read_text());imports=[];calls=[];nodes=[]
 def top(items):
  for n in items:
   if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):continue
   if isinstance(n,ast.If) and '__name__' in ast.unparse(n.test):continue
   nodes.append(n)
   for key in ['body','orelse','finalbody']:
    if hasattr(n,key):top(getattr(n,key))
   if isinstance(n,ast.Try):
    for h in n.handlers:top(h.body)
 top(tree.body)
 for n in nodes:
  if isinstance(n,ast.Import):
   for a in n.names:
    imports.append(a.name);q=resolve(a.name)
    if q:stack.append(q)
  if isinstance(n,ast.ImportFrom):
   if n.level:
    base=p.parent
    for _ in range(n.level-1):base=base.parent
    mod=base/Path(*(n.module or '').split('.')) if n.module else base
    q=mod.with_suffix('.py')
    if q.is_file():stack.append(q)
    else:
     for a in n.names:
      q=mod/(a.name+'.py')
      if q.is_file():stack.append(q)
   else:
    q=resolve(n.module or '')
    if q:stack.append(q)
   imports.append('.'*n.level+(n.module or ''))
  if isinstance(n,(ast.Assign,ast.AnnAssign,ast.Expr)):
   calls += [dict(line=a.lineno,call=ast.unparse(a)[:200]) for a in ast.walk(n) if isinstance(a,ast.Call)]
 seen[str(p)]=dict(imports=imports,top_level_calls=calls)
(ROOT/'evidence/import_audit.json').write_text(json.dumps(seen,indent=2))
print('local modules',len(seen))
for p,d in seen.items():
 if d['top_level_calls']:print(Path(p).relative_to(REPO),d['top_level_calls'])
for p,d in seen.items():
 bad=[i for i in d['imports'] if any(s in i.lower() for s in ['xarm','dynamixel','rclpy','serial','iai','handbook'])]
 if bad:print('REVIEW',p,bad)
