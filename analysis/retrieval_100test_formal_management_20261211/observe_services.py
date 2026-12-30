"""Read-only host observation: GET metadata only, no inference/start/stop calls."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import json,os,subprocess,urllib.request
out=Path(__file__).resolve().parent/'evidence'
result={'observed_at':datetime.now(ZoneInfo('Asia/Tokyo')).isoformat(),'requests':[],'processes':[]}
for port in [8765,18765]:
 for route in ['/health','/model-info']:
  url=f'http://127.0.0.1:{port}{route}'
  try:
   with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url,timeout=3) as response:
    r={'url':url,'status':response.status,'payload':json.load(response)}
  except Exception as e:r={'url':url,'error':type(e).__name__+': '+str(e)}
  result['requests'].append(r)
for p in Path('/proc').iterdir():
 if not p.name.isdigit():continue
 try:
  cmd=(p/'cmdline').read_bytes().decode().split('\0')
  if 'python' not in Path(cmd[0]).name:continue
  if not any(x in ' '.join(cmd[1:]) for x in ('sam3_runtime.service.service','start_isolated_service.py','recognition_offline','ocr_worker','retrieval_100test_worker.py')):continue
  entry={'pid':int(p.name),'argv':cmd[:-1],'cwd':os.readlink(p/'cwd')}
  env=dict(s.split('=',1) for s in (p/'environ').read_bytes().decode().split('\0') if '=' in s)
  entry['model_environment']={k:env[k] for k in ['SAM3_MODEL_PATH','SAM3_BOOK_SPINE_EXPECTED_SHA256','SAM3_PORT','SAM3_HOST','SAM3_ENDPOINT'] if k in env}
  entry['proc_start_ticks']=(p/'stat').read_text().split()[21]
  result['processes'].append(entry)
 except (OSError,IndexError,UnicodeError):pass
for name,command in [('gpu',['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader']),('listeners',['ss','-ltnp'])]:
 try:
  p=subprocess.run(command,capture_output=True,text=True,timeout=5)
  output=p.stdout if name=='gpu' else '\n'.join(l for l in p.stdout.splitlines() if ':8765' in l or ':18765' in l)
  result[name]={'returncode':p.returncode,'stdout':output,'stderr':p.stderr}
 except Exception as e:result[name]={'error':str(e)}
(out/'host_service_observation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(result,ensure_ascii=False,indent=2))
