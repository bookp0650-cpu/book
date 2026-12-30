"""Read-only final verification of the two new preparations."""
from pathlib import Path
import ast,contextlib,hashlib,io,json,os,sys
R=Path(__file__).resolve().parents[2];O=Path(__file__).resolve().parent;S=R/'captures/thesis/manip_100test/script/formal75'
sys.dont_write_bytecode=True
sys.path.insert(0,str(S))
def audit(event,args):
 if event=='open':
  path,mode,flags=args
  if isinstance(path,(str,bytes)) and ((flags or 0)&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)):
   if not Path(os.fsdecode(path)).resolve().is_relative_to(O):raise RuntimeError('Read-only verification blocked write: '+str(path))
 if event in ('socket.connect','socket.bind'):raise RuntimeError('No network in condition verification')
 if event=='import' and args[0].split('.')[0] in ('pyrealsense2','xarm','rclpy','dynamixel_sdk','torch','paddle'):raise RuntimeError('No hardware/model imports')
sys.addaudithook(audit)
import experiment_conditions as c
import experiment_runtime as rt
import retrieval_100test as cli
import inspect_saved_run
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
report={};conditions=[]
old_plan=R/'captures/thesis/manip_100test_75mm_20261211/experiment_plan.csv'
for kind in ('formal','pilot'):
 root=R/f'captures/thesis/manip_100test_75mm_{kind}_20261215'
 before={str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file()}
 saved=c.validate_prepared(root);conditions.append(saved['conditions'])
 s=rt.Session(root);s.load()
 data={'root':str(root),'completed':len(s.rows),'successes':sum(int(r['manual_success']) for r in s.rows),
       'failures':sum(int(r['manual_success'])==0 for r in s.rows),'attempts':len(s.attempt_rows),
       'retries':sum(int(r['retry_count']) for r in s.rows),'pending':bool(s.pending),
       'restoration_waiting':s.needs_restoration is not None,'next':s.next_plan['trial_id'],
       'conditions_sha256':sha(root/c.CONDITIONS_FILE),'plan_sha256':sha(root/'experiment_plan.csv'),
       'plan_equals_dec11':(root/'experiment_plan.csv').read_bytes()==old_plan.read_bytes(),
       'prepared_files':before,'condition_validation':'passed'}
 meta=json.loads((root/'experiment.json').read_text());books=saved['conditions']['plan']['books']
 signature=hashlib.sha256(json.dumps(books,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
 assert signature==meta['master_sha256'] and meta['books']==books and meta['max_attempts']==4
 assert data['completed']==data['successes']==data['failures']==data['attempts']==data['retries']==0
 assert not data['pending'] and not data['restoration_waiting'] and data['next']=='001' and data['plan_equals_dec11']
 data['master_consistent']=True;data['first_bookshelf_ID']=books[0]['bookshelf_ID']
 with contextlib.redirect_stdout(io.StringIO()) as output:assert cli.main(['--status','--results-root',str(root)])==0
 (O/'evidence'/f'{kind}_status.txt').write_text(output.getvalue())
 with contextlib.redirect_stdout(io.StringIO()) as output:inspect_saved_run.inspect(root)
 (O/'evidence'/f'{kind}_logs_status.txt').write_text(output.getvalue())
 after={str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file()};assert before==after
 report[kind]=data
assert conditions[0]==conditions[1]
report['formal_and_pilot_conditions_identical']=True
report['source_count']=len(conditions[0]['source_sha256']);report['model_artifact_count']=len(conditions[0]['recognition_model_sha256'])
source={str(p.relative_to(R)):sha(p) for p in S.rglob('*') if p.is_file()}
for p in S.rglob('*.py'):compile(p.read_text(),str(p),'exec')
report['syntax_files']=len(list(S.rglob('*.py')))
(O/'evidence/source_sha256.json').write_text(json.dumps(source,ensure_ascii=False,indent=2))
(O/'evidence/verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps(report,ensure_ascii=False,indent=2))
