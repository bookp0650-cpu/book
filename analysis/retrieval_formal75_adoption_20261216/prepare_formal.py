"""Adopt verified pilot conditions through existing --prepare. No hardware access."""
from pathlib import Path
from datetime import datetime
import contextlib,fcntl,hashlib,io,json,os,sys,shutil,ast,csv
R=Path(__file__).resolve().parents[2];O=Path(__file__).resolve().parent
S=R/'captures/thesis/manip_100test/script/formal75';P=R/'captures/thesis/manip_100test_75mm_pilot_v2_restart_20261216';N=R/'captures/thesis/manip_100test_75mm_formal_20261216'
sys.dont_write_bytecode=True;sys.path.insert(0,str(S))
def allowed(p):return any(Path(os.fsdecode(p)).resolve().is_relative_to(q) for q in (O,N))
def guard(event,args):
 if event=='import' and args[0].split('.')[0] in ('xarm','rclpy','dynamixel_sdk','pyrealsense2','paddle','torch'):raise RuntimeError('Forbidden SDK/model import')
 if event in ('socket.connect','socket.bind'):raise RuntimeError('Forbidden network')
 if event=='open' and isinstance(args[0],(str,bytes)):
  p=Path(os.fsdecode(args[0])).resolve()
  if str(p).startswith(('/dev/tty','/dev/book','/dev/video','/dev/bus/usb')):raise RuntimeError('Forbidden device access')
  if (args[2] or 0)&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND) and not allowed(p):raise RuntimeError('Forbidden write '+str(p))
 if event in ('os.mkdir','os.remove','os.rmdir','os.chmod','os.chown','os.utime') and isinstance(args[0],(str,bytes)) and not allowed(args[0]):raise RuntimeError('Forbidden mutation '+str(args[0]))
 if event in ('os.rename','os.link','os.symlink') and any(isinstance(p,(str,bytes)) and not allowed(p) for p in args[:2]):raise RuntimeError('Forbidden mutation')
 if event=='subprocess.Popen' and Path(str(args[0])).name!='git':raise RuntimeError('Only read-only git allowed')
sys.addaudithook(guard)
import experiment_conditions as cond
import experiment_runtime as rt
import retrieval_100test as cli

def sha(p):return cond.sha256(p)
def load(p):return json.loads(p.read_text())
def save(name,d):(O/'evidence'/name).write_text(json.dumps(d,ensure_ascii=False,indent=2))
def inventory(root):return {str(p.relative_to(root)):{'size':p.stat().st_size,'sha256':sha(p),'mtime_ns':p.stat().st_mtime_ns,'inode':p.stat().st_ino} for p in sorted(root.rglob('*')) if p.is_file()}
def no_workers():
 workers=[]
 for p in Path('/proc').glob('[0-9]*'):
  try:
   a=(p/'cmdline').read_bytes().decode(errors='replace').split('\0')
   if a and 'python' in Path(a[0]).name and '-c' not in a and any('retrieval_100test' in x or 'paddle_ocr_worker' in x or Path(x).name=='Retrieval_integration_from_capture_roop.py' for x in a[1:]):workers.append({'pid':p.name,'argv':a})
  except (FileNotFoundError,ProcessLookupError):pass
 assert not workers,workers

def state(root):
 s=rt.Session(root);s.load()
 return dict(completed=len(s.rows),success=sum(int(r['manual_success']) for r in s.rows),failure=sum(int(r['manual_success'])==0 for r in s.rows),attempts=len(s.attempt_rows),retries=sum(int(r['retry_count']) for r in s.rows),pending=[g['trial_id'] for g in s.pending],restoration_waiting=s.needs_restoration['trial_id'] if s.needs_restoration else None,next=s.next_plan['trial_id'],next_book=s.next_plan['book_title'])
assert not N.exists(),'New formal destination already exists'
assert load(O/'evidence/pilot_audit.json')['passed']
line=next(x for x in (O/'evidence/tests.log').read_text().splitlines() if x.startswith('AUDIT_TEST_SUMMARY '));tests=json.loads(line.split(' ',1)[1]);assert tests['tests']==202 and not tests['errors'] and not tests['failures']
no_workers()
with (P/'.experiment.lock').open('r') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);no_workers()
 before=load(O/'evidence/pilot_inventory_before.json');assert inventory(P)==before
 original=cond.validate_prepared(P);current=original['conditions'];oldstate=state(P)
 sources={str(p.relative_to(R)):sha(p) for p in S.rglob('*') if p.is_file()};sources.update({p:sha(R/p) for p in current['source_sha256']})
 others={}
 for name in ('manip_100test','manip_100test_75mm_20261211','manip_100test_75mm_formal_20261215','manip_100test_75mm_pilot_20261215','manip_100test_75mm_pilot_v2_20261216'):
  root=R/'captures/thesis'/name
  others[name]={str(p.relative_to(root)):sha(p) for p in root.glob('*') if p.is_file()}
  others[name].update({str(p.relative_to(root)):sha(p) for p in (root/'trials').glob('*/result.json')})
 s=rt.Session(P);s.load();assert load(P/'summary.json')==rt.summary_for(s.rows,s.attempt_rows)
 for g in s.manifests:
  row=next(x for x in s.rows if x['trial_id']==g['trial_id'])
  assert all(('' if g['result'].get(k) is None else str(g['result'].get(k)))==str(v) for k,v in row.items())
  for a in g['attempts']:
   row=next(x for x in s.attempt_rows if x['trial_id']==g['trial_id'] and int(x['attempt'])==a['row']['attempt'])
   assert all(('' if a['row'].get(k) is None else str(a['row'].get(k)))==str(v) for k,v in row.items())
 # Compile to memory; no pycache/source modification.
 syntax=[]
 for p in S.glob('*.py'):compile(p.read_bytes(),str(p),'exec');syntax.append(str(p.relative_to(R)))
 save('source_before.json',sources);save('other_records_before.json',others)
 with contextlib.redirect_stdout(io.StringIO()) as out:assert cli.main(['--prepare','--results-root',str(N)])==0
 (O/'evidence/prepare.log').write_text(out.getvalue())
 new=cond.validate_prepared(N);assert new['conditions']==current
 assert (N/'experiment_plan.csv').read_bytes()==(P/'experiment_plan.csv').read_bytes()
 assert state(N)==dict(completed=0,success=0,failure=0,attempts=0,retries=0,pending=[],restoration_waiting=None,next='001',next_book='簡単実践ロボットシミュレーション')
 assert not any((N/x).exists() for x in ('experiment_start.json','trials','raw_captures','launches','results.csv','attempts.csv'))
 for label,root in [('pilot',P),('formal',N)]:
  with contextlib.redirect_stdout(io.StringIO()) as out:assert cli.main(['--status','--results-root',str(root)])==0
  (O/'evidence'/f'{label}_status.txt').write_text(out.getvalue())
 # Copy the unchanged existing rules, and record exact user-rule correspondence before launch.
 pre=N/'preflight_20261216';pre.mkdir()
 (pre/'FORMAL_EVALUATION_RULES.md').write_bytes((S/'FORMAL_EVALUATION_RULES.md').read_bytes())
 rules=[('指定対象書籍1冊の出庫を1タスク','冒頭20書籍×各5回、成否と試行'),('全100タスクを実施','固定計画と集計'),('初回を含め最大4試行','成否と試行'),('規定回数以内に完全に取り出し所定位置まで保持した場合成功','成否と試行'),('誤出庫・落下・規定回数内の未成功は失敗','成否と試行'),('確定済み失敗を任意に再実施しない','固定計画と集計'),('誤入力訂正は証拠付き既存機能','訂正と証拠付きPending解決'),('中断時は既存Pending管理に従う','装置・通信異常、手動中断')]
 acceptance=dict(recorded_at=datetime.now().astimezone().isoformat(),adopted_pilot=str(P),rules_sha256=sha(pre/'FORMAL_EVALUATION_RULES.md'),existing_rules_unchanged=True,comparisons=[dict(requested_rule=a,existing_section=b,consistent=True) for a,b in rules],clarification='未確定の中断はPendingを維持。確定Nを除外・置換しない。全シーケンス正常終了だけで物理成功としない。',pilot_restoration_confirmed=False,physical_verification_performed=False)
 (pre/'evaluation_rules_acceptance.json').write_text(json.dumps(acceptance,ensure_ascii=False,indent=2))
 hashes=dict(programs_and_configs=current['source_sha256'],models_and_dictionary=current['recognition_model_sha256'],master={current['plan']['master_path']:current['plan']['master_sha256']},experiment_plan=sha(N/'experiment_plan.csv'),frozen_manifest=sha(N/'experiment_conditions.json'),evaluation_rules=sha(pre/'FORMAL_EVALUATION_RULES.md'),evaluation_rules_acceptance=sha(pre/'evaluation_rules_acceptance.json'),tests_log=sha(O/'evidence/tests.log'))
 (pre/'sha256.json').write_text(json.dumps(hashes,ensure_ascii=False,indent=2))
 assert inventory(P)==before and state(P)==oldstate
 assert all(sha(R/p)==v for p,v in sources.items())
 for name,files in others.items():assert all(sha(R/'captures/thesis'/name/p)==v for p,v in files.items()),name
 no_workers()
 final=dict(prepared_at=new['prepared_at'],formal_root=str(N),pilot_state=oldstate,formal_state=state(N),conditions_identical=True,plan_byte_identical=True,model_assets_verified=len(current['recognition_model_sha256']),frozen_source_files=len(current['source_sha256']),all_private_source_files_preserved=True,pilot_files_preserved=len(before),pilot_bytes_preserved=sum(x['size'] for x in before.values()),other_control_records_preserved=True,write_scope_enforced=[str(O),str(N)],syntax_checked=len(syntax),tests=tests,sha256=hashes,hardware_connected=False,experiment_started=False)
 save('verification.json',final);(pre/'verification.json').write_text(json.dumps(final,ensure_ascii=False,indent=2))
 print(json.dumps({k:v for k,v in final.items() if k!='sha256'},ensure_ascii=False,indent=2))
