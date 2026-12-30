"""Fault injection into historical/current client; no process or socket is real."""
import contextlib,io,json,os,sys
from pathlib import Path
from unittest.mock import patch
R=Path(__file__).resolve().parents[2];O=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'captures/thesis/manip_100test/script'))
from test_ocr_lifecycle import ClientLifecycle,CLIENT,HISTORICAL,FakeProcess
rows=[]
with patch.dict(os.environ,BOOK_OCR_RELOAD_EACH_SEQUENCE='1',BOOK_OCR_DEVICE='gpu'),contextlib.redirect_stdout(io.StringIO()):
 for path in (HISTORICAL,CLIENT):
  h=ClientLifecycle(methodName='runTest');m,events,procs,response,sockets=h.setup_client(path)
  m.start_book_ocr(Path('/tmp/mock'))
  def fail():raise OSError('mock OS terminate failure')
  procs[0].terminate=fail
  m.shutdown_ocr_worker()
  lost=m._worker_proc is None and procs[0].poll() is None
  def spawn(argv,**kw):
   p=FakeProcess(100+len(procs),events);procs.append(p);return p
  m.subprocess.Popen=spawn
  m.start_book_ocr(Path('/tmp/mock2'))
  rows.append({'client':str(path.relative_to(R)),'lost_live_process_reference_after_terminate_failure':lost,
               'live_fake_workers_after_next_request':sum(p.poll() is None for p in procs),
               'scope':'Injected OS terminate failure; no real worker launched'})
assert all(r['lost_live_process_reference_after_terminate_failure'] and r['live_fake_workers_after_next_request']==2 for r in rows)
(O/'evidence/ocr_shutdown_failure.json').write_text(json.dumps(rows,indent=2))
print(json.dumps(rows,indent=2))
