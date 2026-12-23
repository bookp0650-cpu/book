"""Host metadata, GET-only service readiness, nvidia-smi; no hardware SDK imports."""
from pathlib import Path
import datetime,json,os,shutil,subprocess,urllib.request,time
R=Path(__file__).resolve().parents[2];O=Path(__file__).resolve().parent/'evidence'
result={'timestamp':datetime.datetime.now().astimezone().isoformat()}
processes=[]
for p in Path('/proc').iterdir():
 if not p.name.isdigit():continue
 try:
  argv=(p/'cmdline').read_bytes().decode(errors='replace').split('\0');cmd=' '.join(argv)
  if any(v in cmd for v in ('retrieval_100test','paddle_ocr_worker','sam3_runtime.service')) and 'host_audit.py' not in cmd:
   stat=(p/'stat').read_text().rsplit(')',1)[1].split()
   processes.append({'pid':int(p.name),'argv':argv,'start_ticks':stat[19],
    'started_epoch':time.time()-float(Path('/proc/uptime').read_text().split()[0])+int(stat[19])/os.sysconf('SC_CLK_TCK')})
 except OSError:pass
result['processes']=processes
result['locks']={}
for name in ('manip_100test_75mm_20261211','manip_100test_75mm_formal_20261215','manip_100test_75mm_pilot_20261215'):
 root=R/'captures/thesis'/name;lock=root/'.experiment.lock'
 result['locks'][name]={'root_exists':root.exists(),'lock_exists':lock.exists()}
 if lock.exists():
  ino=str(lock.stat().st_ino)
  result['locks'][name].update(inode=ino,holders=[l for l in Path('/proc/locks').read_text().splitlines() if ':'+ino+' ' in l])
for key,args in [('gpu',['nvidia-smi','--query-gpu=name,driver_version,memory.total,memory.used,memory.free,utilization.gpu','--format=csv,noheader,nounits']),('gpu_processes',['nvidia-smi','--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader,nounits'])]:
 p=subprocess.run(args,capture_output=True,text=True);result[key]={'returncode':p.returncode,'stdout':p.stdout,'stderr':p.stderr}
for endpoint in ('health','model-info'):
 try:
  with urllib.request.urlopen('http://127.0.0.1:8765/'+endpoint,timeout=3) as response:result[endpoint]=json.load(response)
 except Exception as exc:result[endpoint]={'error':str(exc)}
usage=shutil.disk_usage(R/'captures/thesis');result['disk']=dict(zip(('total','used','free'),usage))
result['load_proof_scope']='Service-reported loaded paths/counts/strict_load; no in-memory SHA API. No inference or service start/stop.'
(O/'host_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
print(json.dumps(result,ensure_ascii=False,indent=2))
