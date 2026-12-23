"""Read process/lock metadata only; never opens device nodes or sockets."""
import json,os
from pathlib import Path
processes=[]
for path in Path('/proc').iterdir():
 if not path.name.isdigit():continue
 try:
  argv=(path/'cmdline').read_bytes().decode(errors='replace').split('\0')
  cmd=' '.join(argv)
  if any(x in cmd for x in ('retrieval_100test','paddle_ocr_worker','sam3_runtime/service', 'sam3_runtime.service')) and 'host_check.py' not in cmd:
   processes.append({'pid':int(path.name),'argv':argv})
 except (OSError,ProcessLookupError):pass
root=Path('/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_20261211')
inode=str((root/'.experiment.lock').stat().st_ino)
locks=[line for line in Path('/proc/locks').read_text().splitlines() if ':'+inode+' ' in line]
print(json.dumps({'processes':processes,'experiment_lock_inode':inode,'active_locks':locks},ensure_ascii=False,indent=2))
