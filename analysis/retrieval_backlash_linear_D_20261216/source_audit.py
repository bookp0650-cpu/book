"""Static preservation proof for unchanged control/management bodies."""
import ast,difflib,hashlib,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
TARGET=ROOT/'captures/thesis/manip_100test/script/formal75';BEFORE=OUT/'source_before'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def function(path,name):
 t=ast.parse(path.read_text());return ast.dump(next(n for n in t.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name==name),include_attributes=False)
checks={}
for name in ('check_monitor','_integer','_returned','wait_budget'):
 checks['opening_'+name]=function(TARGET/'experiment_opening.py',name)==function(BEFORE/'experiment_opening.py',name)
checks['grasp_body_unchanged']=function(TARGET/'experiment_hand.py','grasp')==function(BEFORE/'experiment_hand.py','grasp')
old=(BEFORE/'experiment_opening.py').read_text();new=(TARGET/'experiment_opening.py').read_text()
checks['sole_write_wait_failure_cleanup_body_unchanged']=old[old.index('        command_started = clock.monotonic()'):]==new[new.index('        command_started = clock.monotonic()'):]
for name in ['experiment_runtime.py','experiment_adjudication.py','experiment_arm.py','experiment_tracking.py','experiment_recognition.py','retry_capture.py','retrieval_100test.py','post_correction_capture.py','FORMAL_EVALUATION_RULES.md']:
 if (BEFORE/name).is_file():checks[name]=digest(BEFORE/name)==digest(TARGET/name)
assert all(checks.values()),checks
rows=[];diffs=[]
for p in sorted(TARGET.rglob('*')):
 if not p.is_file() or '__pycache__' in p.parts:continue
 rel=p.relative_to(TARGET);q=BEFORE/rel
 before=digest(q) if q.exists() else None;after=digest(p)
 if before!=after:
  rows.append({'path':str(p.relative_to(ROOT)),'before_sha256':before,'after_sha256':after})
  diffs.extend(difflib.unified_diff(q.read_text().splitlines(True) if q.exists() else [],p.read_text().splitlines(True),fromfile='before/'+str(rel),tofile='after/'+str(rel)))
(OUT/'changed_sources.json').write_text(json.dumps(rows,indent=2));(OUT/'source_changes.diff').write_text(''.join(diffs))
(OUT/'unchanged_control_checks.json').write_text(json.dumps(checks,indent=2))
(OUT/'git_status_after.txt').write_text(subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True))
print(json.dumps(checks,indent=2));print('Changed files:',len(rows))
