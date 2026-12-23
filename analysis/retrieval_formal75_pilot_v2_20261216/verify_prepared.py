"""Read-only verification. SDK imports, network and writes outside this report are denied."""
from pathlib import Path
import ast,contextlib,hashlib,io,json,os,sys
R=Path(__file__).resolve().parents[2];O=Path(__file__).resolve().parent;S=R/'captures/thesis/manip_100test/script/formal75'
sys.dont_write_bytecode=True;sys.path.insert(0,str(S))
def audit(event,args):
 if event=='open':
  path,mode,flags=args
  if isinstance(path,(str,bytes)) and ((flags or 0)&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)):
   if not Path(os.fsdecode(path)).resolve().is_relative_to(O):raise RuntimeError('Read-only verification blocked write: '+str(path))
 if event in ('socket.connect','socket.bind'):raise RuntimeError('No network in verification')
 if event=='import' and args[0].split('.')[0] in ('pyrealsense2','xarm','rclpy','dynamixel_sdk','torch','paddle'):raise RuntimeError('No hardware/model imports')
sys.addaudithook(audit)
import experiment_conditions as c
import experiment_runtime as rt
import retrieval_100test as cli
import inspect_saved_run
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
report={}
for kind,name in [('pilot_v2','manip_100test_75mm_pilot_v2_20261216'),('old_pilot','manip_100test_75mm_pilot_20261215'),('formal','manip_100test_75mm_formal_20261215')]:
 root=R/'captures/thesis'/name
 before={str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file()}
 if kind=='pilot_v2':
  saved=c.validate_prepared(root);validation='passed'
 else:
  try:c.validate_prepared(root)
  except RuntimeError as exc:validation='expected refusal: '+str(exc)
  else:raise AssertionError('Old frozen conditions must reject changed sources')
 s=rt.Session(root);s.load()
 data=dict(root=str(root),completed=len(s.rows),successes=sum(int(r['manual_success']) for r in s.rows),
  failures=sum(int(r['manual_success'])==0 for r in s.rows),attempts=len(s.attempt_rows),
  retries=sum(int(r['retry_count']) for r in s.rows),pending=[g['trial_id'] for g in s.pending],
  next=s.next_plan['trial_id'],restoration_waiting=s.needs_restoration is not None,
  pending_restoration={g['trial_id']:g['restoration_confirmed'] for g in s.pending},
  condition_validation=validation,conditions_sha256=sha(root/c.CONDITIONS_FILE),plan_sha256=sha(root/'experiment_plan.csv'))
 if kind=='old_pilot':
  assert data['completed']==data['successes']==data['attempts']==1
  assert data['failures']==data['retries']==0 and data['pending']==['002']
  g,=s.pending;assert g['attempts'][0]['row']['attempt_id']==1 and g['phase']=='running' and not g['restoration_confirmed']
 else:
  assert data['completed']==data['successes']==data['failures']==data['attempts']==data['retries']==0
  assert data['pending']==[] and not data['restoration_waiting'] and data['next']=='001'
 with contextlib.redirect_stdout(io.StringIO()) as out:assert cli.main(['--status','--results-root',str(root)])==0
 (O/'evidence'/f'{kind}_status.txt').write_text(out.getvalue())
 if kind=='pilot_v2':
  with contextlib.redirect_stdout(io.StringIO()) as out:inspect_saved_run.inspect(root)
  (O/'evidence/pilot_v2_logs_status.txt').write_text(out.getvalue())
 assert before=={str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file()}
 data['files_unchanged_by_readonly_verification']=True
 report[kind]=data
v2=saved['conditions'];old=json.loads((R/'captures/thesis/manip_100test_75mm_pilot_20261215/experiment_conditions.json').read_text())['conditions']
for key in old:
 if key not in ('formal75_private','source_sha256'):assert old[key]==v2[key],key
for key in old['formal75_private']:
 if key!='post_correction_rgb':assert old['formal75_private'][key]==v2['formal75_private'][key],key
assert len({report[k]['plan_sha256'] for k in report})==1
meta=json.loads((R/'captures/thesis/manip_100test_75mm_pilot_v2_20261216/experiment.json').read_text())
assert meta['books']==v2['plan']['books'] and meta['max_attempts']==4
assert meta['master_sha256']==hashlib.sha256(json.dumps(meta['books'],ensure_ascii=False,sort_keys=True).encode()).hexdigest()
report['unchanged_other_conditions']=True;report['all_plans_identical']=True;report['master_consistent']=True
report['model_artifacts']=len(v2['recognition_model_sha256']);report['frozen_sources']=len(v2['source_sha256'])
for p in S.rglob('*.py'):compile(p.read_text(),str(p),'exec')
report['syntax_files']=len(list(S.rglob('*.py')))
(O/'evidence/source_sha256.json').write_text(json.dumps({str(p.relative_to(R)):sha(p) for p in S.rglob('*') if p.is_file() and '__pycache__' not in p.parts},indent=2))
(O/'evidence/verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps(report,ensure_ascii=False,indent=2))
