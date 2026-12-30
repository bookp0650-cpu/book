"""Run inspected offline AST/mock suite; reject parent writes outside /tmp."""
import sys,os,tempfile,unittest,time,json
from pathlib import Path
root=Path('/home/book/pro_book_SAM3/pro_hand_book_python')
sys.dont_write_bytecode=True
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ.pop('BOOK_100TEST_LOCK_FD',None)
os.environ.pop('BOOK_100TEST_RESULTS_ROOT',None)
script=root/'captures/thesis/manip_100test/script/formal75'
sys.path.insert(0,str(script))
def audit(event,args):
 if event=='open':
  path,mode,flags=args
  if isinstance(path,(str,bytes)) and ((flags or 0)&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)):
   p=Path(os.fsdecode(path)).resolve()
   if not p.is_relative_to('/tmp') and str(p)!='/dev/null':raise RuntimeError('READONLY AUDIT blocked write: '+str(p))
 if event in ('socket.connect','socket.bind'):raise RuntimeError('READONLY AUDIT blocked network')
 if event=='import' and args[0].split('.')[0] in ('pyrealsense2','xarm','rclpy','dynamixel_sdk'):raise RuntimeError('READONLY AUDIT blocked hardware import: '+args[0])
sys.addaudithook(audit)
with tempfile.TemporaryDirectory(prefix='readonly_preflight_tests_',dir='/tmp') as tmp:
 os.chdir(tmp);tempfile.tempdir=tmp
 suite=unittest.defaultTestLoader.discover(str(script),pattern='test_*.py')
 start=time.perf_counter();r=unittest.TextTestRunner(verbosity=2).run(suite)
 print('AUDIT_TEST_SUMMARY',json.dumps({'tests':r.testsRun,'failures':[t.id() for t,_ in r.failures],'errors':[t.id() for t,_ in r.errors],'elapsed_s':time.perf_counter()-start}))
 sys.exit(0 if r.wasSuccessful() else 1)
