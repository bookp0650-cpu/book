"""Read-only host/service status, no inference or service lifecycle operations."""
from pathlib import Path
from datetime import datetime
import json,os,subprocess,urllib.request,shutil
R=Path(__file__).resolve().parents[2];O=Path(__file__).resolve().parent
out={'checked_at':datetime.now().astimezone().isoformat(),'processes':[],'experiment_or_ocr_workers':[],'locks':{}}
for p in Path('/proc').glob('[0-9]*'):
 try:
  a=(p/'cmdline').read_bytes().decode(errors='replace').split('\0')
  if a and ('python' in Path(a[0]).name or 'uvicorn' in Path(a[0]).name) and '-c' not in a and any(any(s in x for s in ['retrieval_100test','paddle_ocr_worker','sam3_runtime','uvicorn','Retrieval_integration_from_capture_roop']) for x in a[1:]):
   item={'pid':int(p.name),'argv':a};out['processes'].append(item)
   if any('retrieval_100test' in x or 'paddle_ocr_worker' in x or 'Retrieval_integration_from_capture_roop' in x for x in a[1:]):out['experiment_or_ocr_workers'].append(item)
 except (FileNotFoundError,ProcessLookupError):pass
locklines=Path('/proc/locks').read_text().splitlines()
for p in (R/'captures/thesis').glob('manip_100test*/.experiment.lock'):
 st=p.stat();out['locks'][str(p.relative_to(R))]={'inode':st.st_ino,'holders':[line for line in locklines if any(token.endswith(':'+str(st.st_ino)) for token in line.split())]}
for endpoint in ('health','model-info'):
 try:
  with urllib.request.urlopen('http://127.0.0.1:8765/'+endpoint,timeout=5) as r:out[endpoint]=json.load(r)
 except Exception as e:out[endpoint]={'error':str(e)}
for key,cmd in [('gpu',['nvidia-smi','--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu','--format=csv']),('gpu_processes',['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv'])]:
 p=subprocess.run(cmd,capture_output=True,text=True);out[key]={'returncode':p.returncode,'stdout':p.stdout,'stderr':p.stderr}
out['disk']=dict(zip(['total','used','free'],shutil.disk_usage(R/'captures/thesis')))
out['parent_writable']=os.access(R/'captures/thesis',os.W_OK)
(O/'evidence/host_audit.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
print(json.dumps(out,ensure_ascii=False,indent=2))
