"""Verified full backup, then existing --prepare in a new root. No source reset."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import contextlib,fcntl,hashlib,io,json,os,shutil,stat,sys
R=Path(__file__).resolve().parents[2];O=Path(__file__).resolve().parent
S=R/'captures/thesis/manip_100test/script/formal75'
OLD=R/'captures/thesis/manip_100test_75mm_pilot_v2_20261216'
NEW=R/'captures/thesis/manip_100test_75mm_pilot_v2_restart_20261216'
stamp=datetime.now(ZoneInfo('Asia/Tokyo')).strftime('%Y%m%d_%H%M%S')
BACKUP=R/'captures/thesis/manip_100test_75mm_pilot_v2_backups'/('backup_'+stamp)
sys.dont_write_bytecode=True;sys.path.insert(0,str(S))
def allowed(path):
 p=Path(os.fsdecode(path)).resolve()
 return any(p.is_relative_to(q) for q in (O,NEW,BACKUP)) or p==BACKUP.parent

def audit(event,args):
 if event=='open':
  path,mode,flags=args
  if isinstance(path,(str,bytes)):
   p=Path(os.fsdecode(path)).resolve()
   if str(p).startswith(('/dev/tty','/dev/book','/dev/video','/dev/bus/usb')):raise RuntimeError('No device access')
   if (flags or 0)&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND) and not allowed(path):raise RuntimeError('Write denied: '+str(path))
 if event in ('os.mkdir','os.remove','os.rmdir','os.chmod','os.chown','os.utime'):
  if isinstance(args[0],(str,bytes)) and not allowed(args[0]):raise RuntimeError(event+' denied: '+str(args[0]))
 if event in ('os.rename','os.link','os.symlink'):
  if any(isinstance(p,(str,bytes)) and not allowed(p) for p in args[:2]):raise RuntimeError(event+' denied')
 if event in ('socket.connect','socket.bind'):raise RuntimeError('No network')
 if event=='import' and args[0].split('.')[0] in ('xarm','pyrealsense2','rclpy','dynamixel_sdk','paddle','torch'):raise RuntimeError('No hardware/model imports')
 if event=='subprocess.Popen' and Path(str(args[0])).name!='git':raise RuntimeError('Only read-only Git metadata subprocess allowed')
sys.addaudithook(audit)
import experiment_conditions as cond
import experiment_runtime as rt
import retrieval_100test as cli

def processes():
 found=[]
 for p in Path('/proc').glob('[0-9]*'):
  try:
   a=(p/'cmdline').read_bytes().decode(errors='replace').split('\0')
   if a and 'python' in Path(a[0]).name and '-c' not in a and any('retrieval_100test' in x or 'paddle_ocr_worker' in x or Path(x).name=='Retrieval_integration_from_capture_roop.py' for x in a[1:]):found.append({'pid':p.name,'argv':a})
  except (FileNotFoundError,ProcessLookupError):pass
 return found

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
 return h.hexdigest()

def inventory(root):
 data={};dirs=[]
 for p in sorted(root.rglob('*')):
  if p.is_symlink():raise RuntimeError('Symlink requires review: '+str(p))
  st=p.stat();rel=str(p.relative_to(root))
  if stat.S_ISDIR(st.st_mode):dirs.append(rel)
  elif stat.S_ISREG(st.st_mode):data[rel]={'size':st.st_size,'sha256':sha(p)}
  else:raise RuntimeError('Special file requires review: '+str(p))
 return data,dirs

def identity(root):
 return {str(p.relative_to(root)):{'mtime_ns':p.stat().st_mtime_ns,'inode':p.stat().st_ino} for p in root.rglob('*') if p.is_file()}

def state(root):
 s=rt.Session(root);s.load()
 return dict(completed=len(s.rows),success=sum(int(r['manual_success']) for r in s.rows),
  failure=sum(int(r['manual_success'])==0 for r in s.rows),attempts=len(s.attempt_rows),
  retries=sum(int(r['retry_count']) for r in s.rows),pending=[g['trial_id'] for g in s.pending],
  restoration_waiting=s.needs_restoration['trial_id'] if s.needs_restoration else None,
  next=s.next_plan['trial_id'],next_book=s.next_plan['book_title'])

if NEW.exists():raise RuntimeError('Destination exists; will not reset or adopt')
if processes():raise RuntimeError('Active worker; no changes')
with (OLD/'.experiment.lock').open('r') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 inode=os.fstat(lock.fileno()).st_ino
 if processes():raise RuntimeError('Worker started; no changes')
 saved=cond.validate_prepared(OLD)
 before=inventory(OLD);meta_before=identity(OLD);oldstate=state(OLD)
 assert oldstate==dict(completed=1,success=0,failure=1,attempts=1,retries=0,pending=[],restoration_waiting='001',next='002',next_book='簡単実践ロボットシミュレーション'),oldstate
 # Protect fixed sources and unrelated experiment journals against any changes.
 source_before={name:sha(R/name) for name in saved['conditions']['source_sha256']}
 assert source_before==saved['conditions']['source_sha256']
 other={}
 for name in ('manip_100test','manip_100test_75mm_20261211','manip_100test_75mm_pilot_20261215','manip_100test_75mm_formal_20261215'):
  root=R/'captures/thesis'/name
  other[name]={str(p.relative_to(root)):sha(p) for p in root.glob('*') if p.is_file()}
  other[name].update({str(p.relative_to(root)):sha(p) for p in (root/'trials').glob('*/result.json')})
 BACKUP.mkdir(parents=True,exist_ok=False)
 shutil.copytree(OLD,BACKUP/'snapshot',copy_function=shutil.copy2)
 copied=inventory(BACKUP/'snapshot')
 if copied!=before or inventory(OLD)!=before or identity(OLD)!=meta_before:raise RuntimeError('Backup/source verification failed')
 files,dirs=before
 manifest=dict(source=str(OLD),backup=str(BACKUP/'snapshot'),verified_at=datetime.now(ZoneInfo('Asia/Tokyo')).isoformat(),
  file_count=len(files),directory_count=len(dirs),total_bytes=sum(v['size'] for v in files.values()),files=files,directories=dirs,
  source_state=oldstate,lock_inode=inode,exclusive_lock_held=True,source_metadata_unchanged=True,verified=True)
 (BACKUP/'backup_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
 print('BACKUP VERIFIED',str(BACKUP),len(files),manifest['total_bytes'],flush=True)
 # Backup verified before using the authorized fallback. Original journal is untouched.
 if processes():raise RuntimeError('Worker started before new preparation')
 with contextlib.redirect_stdout(io.StringIO()) as output:
  assert cli.main(['--prepare','--results-root',str(NEW)])==0
 (O/'evidence/prepare.log').write_text(output.getvalue())
 new_saved=cond.validate_prepared(NEW)
 assert new_saved['conditions']==saved['conditions']
 assert (NEW/'experiment_plan.csv').read_bytes()==(OLD/'experiment_plan.csv').read_bytes()
 newstate=state(NEW)
 assert newstate==dict(completed=0,success=0,failure=0,attempts=0,retries=0,pending=[],restoration_waiting=None,next='001',next_book='簡単実践ロボットシミュレーション'),newstate
 assert not any((NEW/n).exists() for n in ('experiment_start.json','trials','raw_captures','launches'))
 for label,root in [('original',OLD),('restart',NEW)]:
  with contextlib.redirect_stdout(io.StringIO()) as output:assert cli.main(['--status','--results-root',str(root)])==0
  (O/'evidence'/f'{label}_status.txt').write_text(output.getvalue())
 assert inventory(OLD)==before==inventory(BACKUP/'snapshot')
 assert identity(OLD)==meta_before and (OLD/'.experiment.lock').stat().st_ino==inode
 assert state(OLD)==oldstate
 assert source_before=={name:sha(R/name) for name in source_before}
 for name,items in other.items():
  root=R/'captures/thesis'/name
  assert all(sha(root/p)==h for p,h in items.items()),name
 report=dict(backup_directory=str(BACKUP),snapshot_directory=str(BACKUP/'snapshot'),file_count=len(files),
  total_bytes=manifest['total_bytes'],source_backup_count_size_sha256_equal=True,original_metadata_unchanged=True,
  original_state=oldstate,new_root=str(NEW),new_state=newstate,conditions_identical=True,plan_identical=True,
  source_hashes_preserved=len(source_before),other_journals_preserved=True,
  old_conditions_sha256=sha(OLD/'experiment_conditions.json'),new_conditions_sha256=sha(NEW/'experiment_conditions.json'),
  plan_sha256=sha(NEW/'experiment_plan.csv'),lock_inode_preserved=inode,
  restoration_confirmed_by_this_operation=False,hardware_connected=False)
 (O/'evidence/verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
 (BACKUP/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
 print(json.dumps(report,ensure_ascii=False,indent=2))
print('Original lock released without replacing inode. No existing experiment was reset.')
