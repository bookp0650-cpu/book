"""Full archival copy and discontinuation record only. No reset/preparation/hardware."""
from pathlib import Path
from datetime import datetime
import contextlib,fcntl,hashlib,io,json,os,shutil,stat,sys
R=Path(__file__).resolve().parents[2];O=Path(__file__).resolve().parent
D=R/'captures/thesis/manip_100test_75mm_formal_20261216';S=R/'captures/thesis/manip_100test/script/formal75'
stamp=datetime.now().astimezone().strftime('%Y%m%d_%H%M%S')
B=R/'captures/thesis/manip_100test_75mm_formal_20261216_backups'/('discontinued_'+stamp)
sys.dont_write_bytecode=True;sys.path.insert(0,str(S))
def allowed(p):
 p=Path(os.fsdecode(p)).resolve();return p.is_relative_to(O) or p.is_relative_to(B) or p==B.parent

def guard(event,args):
 if event=='import' and args[0].split('.')[0] in ('xarm','rclpy','pyrealsense2','dynamixel_sdk','torch','paddle'):raise RuntimeError('No hardware/model import')
 if event in ('socket.connect','socket.bind','subprocess.Popen'):raise RuntimeError('No network or child processes')
 if event=='open' and isinstance(args[0],(str,bytes)):
  p=Path(os.fsdecode(args[0])).resolve()
  if str(p).startswith(('/dev/tty','/dev/book','/dev/video','/dev/bus/usb')):raise RuntimeError('No device access')
  if (args[2] or 0)&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND) and not allowed(p):raise RuntimeError('Write forbidden '+str(p))
 if event in ('os.mkdir','os.remove','os.rmdir','os.chmod','os.chown','os.utime','shutil.copystat') and isinstance(args[0],(str,bytes)):
  # copystat source is read-only; only its destination is mutated.
  p=args[1] if event=='shutil.copystat' else args[0]
  if not allowed(p):raise RuntimeError('Mutation forbidden '+str(p))
 if event in ('os.rename','os.link','os.symlink') and any(isinstance(p,(str,bytes)) and not allowed(p) for p in args[:2]):raise RuntimeError('Mutation forbidden')
sys.addaudithook(guard)
from experiment_runtime import Session,summary_for
import retrieval_100test as cli

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(p.read_text())
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2))
def inventory(root):
 files={};dirs=[]
 for p in sorted(root.rglob('*')):
  if p.is_symlink():raise RuntimeError('Symlink requires explicit handling '+str(p))
  st=p.stat();rel=str(p.relative_to(root))
  if stat.S_ISDIR(st.st_mode):dirs.append(rel)
  elif stat.S_ISREG(st.st_mode):files[rel]={'size':st.st_size,'sha256':sha(p)}
  else:raise RuntimeError('Special file '+str(p))
 return {'files':files,'directories':dirs,'file_count':len(files),'total_bytes':sum(x['size'] for x in files.values())}
def identity(paths):return {str(p.relative_to(R)):{'mtime_ns':p.stat().st_mtime_ns,'inode':p.stat().st_ino,'size':p.stat().st_size} for p in paths}
def host():
 workers=[]
 for p in Path('/proc').glob('[0-9]*'):
  try:
   a=(p/'cmdline').read_bytes().decode(errors='replace').split('\0')
   if a and 'python' in Path(a[0]).name and '-c' not in a and any('retrieval_100test' in x or 'paddle_ocr_worker' in x or Path(x).name=='Retrieval_integration_from_capture_roop.py' for x in a[1:]):workers.append({'pid':p.name,'argv':a})
  except (FileNotFoundError,ProcessLookupError):pass
 inode=(D/'.experiment.lock').stat().st_ino
 return dict(checked_at=datetime.now().astimezone().isoformat(),workers=workers,lock_inode=inode,lock_holders=[line for line in Path('/proc/locks').read_text().splitlines() if any(t.endswith(':'+str(inode)) for t in line.split())])
def state():
 s=Session(D);s.load()
 return s,dict(completed=len(s.rows),success=sum(int(x['manual_success']) for x in s.rows),failure=sum(int(x['manual_success'])==0 for x in s.rows),attempts=len(s.attempt_rows),retries=sum(int(x['retry_count']) for x in s.rows),pending=[x['trial_id'] for x in s.pending],restoration_waiting=s.needs_restoration['trial_id'] if s.needs_restoration else None,next_existing_series=s.next_plan['trial_id'])
initial=host();assert not initial['workers'] and not initial['lock_holders'],initial
write(O/'host_before.json',initial)
with (D/'.experiment.lock').open('r') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);assert not host()['workers']
 inode=os.fstat(lock.fileno()).st_ino
 session,current=state();assert [x['trial_id'] for x in session.rows]==[f'{i:03d}' for i in range(1,16)]
 assert current==dict(completed=15,success=14,failure=1,attempts=18,retries=3,pending=[],restoration_waiting='015',next_existing_series='016'),current
 assert read(D/'summary.json')==summary_for(session.rows,session.attempt_rows)
 source_before=inventory(D);data_identity=identity([D/p for p in source_before['files']])
 frozen=read(D/'experiment_conditions.json');expected=frozen['conditions']['source_sha256']
 code_paths={R/p for p in expected};code_paths.update(p for p in S.rglob('*') if p.is_file())
 code_paths.update((R/'Dynamixel_win_pro_hand_book/config').glob('*.yaml'))
 code_paths.add(Path(frozen['conditions']['plan']['master_path']))
 code_before={str(p.relative_to(R)):{'size':p.stat().st_size,'sha256':sha(p)} for p in sorted(code_paths)}
 code_identity=identity(code_paths)
 differences=[{'path':p,'frozen':h,'current':code_before[p]['sha256']} for p,h in expected.items() if code_before[p]['sha256']!=h]
 required_bytes=source_before['total_bytes']+sum(x['size'] for x in code_before.values())
 assert shutil.disk_usage(D.parent).free>required_bytes+1024**3
 B.mkdir(parents=True,exist_ok=False)
 # Copy the complete tree including hidden lock, pause, launch, and preflight evidence.
 shutil.copytree(D,B/'experiment',copy_function=shutil.copy2)
 for p in sorted(code_paths):
  dst=B/'source_snapshot'/p.relative_to(R);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)
 copied=inventory(B/'experiment')
 assert copied==source_before,'Experiment copy mismatch'
 copied_code={p:{'size':(B/'source_snapshot'/p).stat().st_size,'sha256':sha(B/'source_snapshot'/p)} for p in code_before}
 assert copied_code==code_before,'Source copy mismatch'
 assert inventory(D)==source_before and identity([D/p for p in source_before['files']])==data_identity
 assert identity(code_paths)==code_identity and all(sha(R/p)==v['sha256'] for p,v in code_before.items())
 assert not host()['workers']
 assert state()[1]==current
 with contextlib.redirect_stdout(io.StringIO()) as output:assert cli.main(['--status','--results-root',str(D)])==0
 (O/'status.txt').write_text(output.getvalue())
 pauses=[read(p) for p in (D/'pauses').glob('*.json')];pause=next(x for x in pauses if x['trial_id']=='015')
 g=next(x for x in session.manifests if x['trial_id']=='015')
 stop=dict(schema_version=1,series_status='discontinued_before_100_tasks',source_results_root=str(D),archival_recorded_at=datetime.now().astimezone().isoformat(),last_executed_trial='015',saved_pause_at=pause['timestamp'],saved_pause_time_scope='Recorded q/pause time, not independent timestamp of physical discrepancy discovery or user decision',discontinuation_decision_time='Exact time not separately recorded; user requested discontinuation in this conversation',reason='操作者より、実際のハンド開口幅が指令値と一致しない可能性が報告されたため、機構・開口制御の点検修正に向け途中中止。原因・実測誤差は今回未検証。',report_source='user instruction',state=current,trial_015_attempts=[{k:a['row'].get(k) for k in ('attempt','program_status','failure_reason','estimated_book_width_mm','commanded_gripper_opening_mm')} for a in g['attempts']],preserve_individual_results=True,physical_restoration_confirmed=False,frozen_conditions_sha256=sha(D/'experiment_conditions.json'),conditions=frozen['conditions'],restart_policy=dict(new_independent_results_root_required=True,start_trial='001',include_this_series_in_new_aggregates=False,no_selective_trial_replacement=True,condition_freezing='deferred until hand inspection/modification, verification, and explicit approval',new_results_root_created=False,new_conditions_frozen=False),enforcement='Archival record only; existing executable and old result directory were not altered. Do not resume old series.')
 write(B/'DISCONTINUATION.json',stop);write(O/'DISCONTINUATION.json',stop)
 manifest=dict(backup_root=str(B),experiment_source=str(D),created_at=datetime.now().astimezone().isoformat(),experiment=source_before,source_snapshot={'files':code_before,'file_count':len(code_before),'total_bytes':sum(v['size'] for v in code_before.values())},frozen_source_comparison={'count':len(expected),'mismatches':differences},files_verified_before_after=True)
 write(B/'backup_manifest.json',manifest)
 final=dict(backup_root=str(B),experiment_files=source_before['file_count'],experiment_bytes=source_before['total_bytes'],source_files=len(code_before),source_bytes=sum(v['size'] for v in code_before.values()),total_copied_files=source_before['file_count']+len(code_before),total_copied_bytes=required_bytes,count_size_sha256_equal=True,source_metadata_preserved=True,source_lock_inode_preserved=inode,frozen_source_files=len(expected),frozen_source_mismatches=differences,state=current,discontinuation_sha256=sha(B/'DISCONTINUATION.json'),manifest_sha256=sha(B/'backup_manifest.json'),hardware_connected=False,experiment_reset=False,new_conditions_frozen=False)
 write(B/'verification.json',final);write(O/'verification.json',final)
 print(json.dumps(final,ensure_ascii=False,indent=2),flush=True)
finalhost=host();assert not finalhost['workers'] and not finalhost['lock_holders'];write(O/'host_after.json',finalhost);print('Lock released; old series, programs and settings preserved.',flush=True)
