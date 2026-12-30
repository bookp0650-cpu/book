"""Re-run in a NEW sibling directory, refusing input drift and an occupied GPU."""
from pathlib import Path
import argparse,subprocess,shutil,sys,os,json,socket,time
from prepare import sha, ROOT, OUT

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output-root',required=True,type=Path);args=ap.parse_args()
 dest=args.output_root.resolve()
 if dest.parent!=ROOT/'analysis' or dest.exists():raise SystemExit('Use a non-existing direct child of analysis/')
 manifest=json.loads((OUT/'evaluation_manifest.json').read_text());inputs=json.loads((OUT/'input_manifest.json').read_text())['sha256']
 sources=json.loads((OUT/'source_comparison.json').read_text())['sources']
 frozen=inputs|manifest['models_sha256']|{p:v['actual'] for p,v in sources.items() if not p.endswith('retrieval_100test_worker.py')}
 changes=[p for p,h in frozen.items() if not Path(p).is_file() or sha(p)!=h]
 if changes:raise SystemExit('Inputs or recognition implementation changed: '+repr(changes))
 gpu=subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],capture_output=True,text=True,check=True)
 if gpu.stdout.strip():raise SystemExit('GPU compute processes already active: '+gpu.stdout)
 ps=subprocess.check_output(['ps','-eo','pid,comm,args'],text=True)
 conflicts=[line for line in ps.splitlines() if any(x in line for x in ['retrieval_100test_worker.py','ros2 launch','ros2 run','Strage_integration_SAM3.py'])]
 if conflicts:raise SystemExit('Hardware/experiment process may be active: '+repr(conflicts))
 with socket.socket() as sock:
  if sock.connect_ex(('127.0.0.1',18765))==0:raise SystemExit('Private service port is occupied')
 dest.mkdir()
 for p in OUT.glob('*.py'):shutil.copy2(p,dest/p.name)
 env=os.environ.copy();env.update(PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
 env['LD_LIBRARY_PATH']=':'.join(p for p in env.get('LD_LIBRARY_PATH','').split(':') if p!='/usr/local/cuda-12.2/lib64')
 py=ROOT/'.pro_hand_book_fixed/bin/python'
 def run(script,*args):
  with (dest/(script+'.log')).open('x') as log:subprocess.run([str(py),'-B','-u',str(dest/script),*args],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
 run('prepare.py');run('environment.py')
 with (dest/'service_console.log').open('x') as log:
  svc=subprocess.Popen([str(ROOT/'detection/pro_handbook/sam3_runtime/.venv/bin/python'),'-B','-u',str(dest/'start_isolated_service.py')],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  try:
   import urllib.request
   for _ in range(180):
    if svc.poll() is not None:raise RuntimeError('SAM3 process exited')
    try:
     health=json.load(urllib.request.urlopen('http://127.0.0.1:18765/health',timeout=2))
     if health['ready']:break
     if health.get('error'):raise RuntimeError(health['error'])
    except (OSError,ValueError):pass
    time.sleep(1)
   else:raise RuntimeError('SAM3 readiness timeout')
   run('evaluate.py','--phase','pilot');run('evaluate.py','--phase','full');run('analyze.py');run('precision_controls.py');run('finalize.py');run('validate_artifacts.py')
  finally:
   svc.terminate()
   try:svc.wait(timeout=20)
   except subprocess.TimeoutExpired:svc.kill();svc.wait()
 print(dest)
if __name__=='__main__':main()
