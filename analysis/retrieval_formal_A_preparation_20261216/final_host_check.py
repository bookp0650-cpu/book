"""Host process/lock checks only. No devices or service control."""
import fcntl, json, os, subprocess
from datetime import datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).resolve().parent
rows=[]
for p in Path('/proc').glob('[0-9]*/cmdline'):
    try:
        args=[x.decode(errors='replace') for x in p.read_bytes().split(b'\0') if x]
        if any(x.endswith(('retrieval_100test.py','retrieval_100test_worker.py','paddle_ocr_worker.py','_persistent_ocr_worker.py','Retrieval_integration_from_capture_roop.py')) for x in args):
            rows.append(dict(pid=int(p.parent.name),args=args))
    except OSError:pass
locks=[]
for p in sorted((ROOT/'captures/thesis').rglob('.experiment.lock')):
    with p.open('rb') as f:
        try:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:held=True
        else:
            held=False;fcntl.flock(f,fcntl.LOCK_UN)
    locks.append(dict(path=str(p.relative_to(ROOT)),held=held))
v=dict(at=datetime.now().astimezone().isoformat(),controller_or_ocr_processes=rows,locks=locks,
       all_unheld=not any(x['held'] for x in locks),device_connections_performed=False)
(OUT/'final_process_locks.json').write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(dict(at=v['at'],processes=rows,lock_count=len(locks),all_unheld=v['all_unheld']),ensure_ascii=False))
assert not rows and v['all_unheld']
