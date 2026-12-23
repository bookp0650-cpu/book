"""Read-only host observation: process metadata, GPU query, localhost GET only."""
from pathlib import Path
import subprocess,json,os,datetime,urllib.request,shutil
from zoneinfo import ZoneInfo
out=Path(__file__).resolve().parent/'evidence'
d={'time_jst':datetime.datetime.now(ZoneInfo('Asia/Tokyo')).isoformat(),'processes':[]}
for p in Path('/proc').iterdir():
 if not p.name.isdigit():continue
 try:
  args=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
  exe=Path(os.readlink(p/'exe')).name
  if exe.startswith(('python','uvicorn')) and any(x in args for x in ['retrieval_100test','sam3','paddle_ocr_worker','Strage_integration','storage_cycle']):
   d['processes'].append({'pid':int(p.name),'args':args,'stat':(p/'stat').read_text()})
 except (OSError,PermissionError):pass
for key,cmd in {'nvidia_smi':['nvidia-smi'],'gpu_compute':['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv'],'locks':['lslocks','--output','PID,COMMAND,TYPE,MODE,PATH'],'listeners':['ss','-ltnp']}.items():
 try:
  r=subprocess.run(cmd,capture_output=True,text=True,timeout=10);d[key]={'returncode':r.returncode,'stdout':r.stdout,'stderr':r.stderr}
 except Exception as e:d[key]={'error':repr(e)}
for port in [8765,18765]:
 for endpoint in ['health','model-info','load-proof']:
  url=f'http://127.0.0.1:{port}/{endpoint}'
  try:
   with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url,timeout=3) as r:d[url]=json.loads(r.read())
  except Exception as e:d[url]={'error':repr(e)}
p=Path('/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_20261211')
d['destination']={'writable_os_access':os.access(p,os.W_OK|os.X_OK),'mode':oct(p.stat().st_mode),'uid':p.stat().st_uid,'disk_bytes':shutil.disk_usage(p)._asdict(),'lock_file_exists':(p/'.experiment.lock').exists()}
(out/'host_observation.json').write_text(json.dumps(d,ensure_ascii=False,indent=2))
print(json.dumps(d,ensure_ascii=False,indent=2))
