"""Read-only fixed parent/child view, existing SAM3 status and tiny CUDA allocation. No devices/camera imports."""
from pathlib import Path
import json,os,sys,hashlib,subprocess,shutil,urllib.request
from datetime import datetime
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1]
RUN=ROOT/'captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515'
RT=Path(str(RUN)+'_runtime')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def view():
 c=json.loads((RUN/'experiment_conditions.json').read_text())['conditions']
 return dict(python=sys.executable,cwd=os.getcwd(),namespace=os.readlink('/proc/self/ns/mnt'),count=len(c['source_sha256']),mismatches=[p for p,h in c['source_sha256'].items() if sha(ROOT/p)!=h],yaml_B=next(s.strip() for s in (ROOT/'Dynamixel_win_pro_hand_book/config/Dynamixel_config.yaml').read_text().splitlines() if 'calib_width_b:' in s))
if '--child' in sys.argv:print(json.dumps(view()));raise SystemExit
if '--inside' not in sys.argv:
 cmd=['/usr/bin/bwrap','--bind','/','/','--dev-bind','/dev','/dev']
 for source,target in [(RT/'frozen/Storage_SAM3_image_merge.py',ROOT/'detection/pro_handbook/sam_py_demo/Storage_SAM3_image_merge.py'),(RT/'frozen/Dynamixel_config.yaml',ROOT/'Dynamixel_win_pro_hand_book/config/Dynamixel_config.yaml'),(RT/'empty_pycache',ROOT/'detection/pro_handbook/sam_py_demo/__pycache__')]:cmd+=['--ro-bind',str(source),str(target)]
 cmd+=['--setenv','PYTHONDONTWRITEBYTECODE','1','--chdir',str(ROOT),'--',sys.executable,'-B',str(Path(__file__).resolve()),'--inside'];os.execv(cmd[0],cmd)
r=dict(at=datetime.now().astimezone().isoformat(),parent=view());r['child']=json.loads(subprocess.check_output([sys.executable,'-B',__file__,'--child'],text=True));assert r['parent']==r['child'] and not r['parent']['mismatches']
for key,args in {'gpu':['nvidia-smi','--query-gpu=name,driver_version,memory.total,memory.used,memory.free','--format=csv,noheader'],'gpu_processes':['nvidia-smi','--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader']}.items():
 p=subprocess.run(args,capture_output=True,text=True);r[key]=dict(returncode=p.returncode,stdout=p.stdout,stderr=p.stderr)
for key in ['health','model-info']:
 try:
  with urllib.request.urlopen('http://127.0.0.1:8765/'+key,timeout=5) as f:r[key]=json.load(f)
 except Exception as e:r[key]=dict(error=str(e))
try:
 import torch
 r['cuda']=dict(torch=torch.__version__,runtime=torch.version.cuda,available=torch.cuda.is_available());torch.cuda.init();r['cuda']['free_total_bytes']=list(torch.cuda.mem_get_info());a=torch.ones(1048576,device='cuda');v=(a*2).sum().item();torch.cuda.synchronize();assert v==2097152;r['cuda'].update(allocation_bytes=4194304,result=v,success=True);del a
except Exception as e:r.setdefault('cuda',{}).update(success=False,error=str(e))
r['disk']=shutil.disk_usage(ROOT)._asdict();(OUT/'environment_check.json').write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n');print(json.dumps(r,ensure_ascii=False,indent=2))
