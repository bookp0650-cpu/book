"""Offline source/child inheritance and explicitly requested GPU/service read checks."""
from pathlib import Path
from datetime import datetime
import hashlib,json,os,shutil,subprocess,sys,urllib.request
OUT=Path(__file__).resolve().parent;P=json.loads((OUT/'paths.json').read_text());ROOT=Path(P['project'])
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def view():
 fixed=json.loads((Path(P['new'])/'experiment_conditions.json').read_text())['conditions']
 errors=[rel for rel,h in fixed['source_sha256'].items() if sha(ROOT/rel)!=h]
 yaml=ROOT/'Dynamixel_win_pro_hand_book/config/Dynamixel_config.yaml'
 return dict(python=sys.executable,cwd=os.getcwd(),namespace=os.readlink('/proc/self/ns/mnt'),fixed_files=len(fixed['source_sha256']),mismatches=errors,
             yaml_sha256=sha(yaml),yaml_calibration_line=next(x.strip() for x in yaml.read_text().splitlines() if 'calib_width_b:' in x),
             storage_sha256=sha(ROOT/'detection/pro_handbook/sam_py_demo/Storage_SAM3_image_merge.py'),dontwritebytecode=sys.dont_write_bytecode)
if '--child' in sys.argv:
 print(json.dumps(view()));raise SystemExit(0)
result=dict(checked_at=datetime.now().astimezone().isoformat(),parent=view())
result['child']=json.loads(subprocess.check_output([sys.executable,'-B',str(Path(__file__).resolve()),'--child'],text=True))
assert result['parent']==result['child']
assert not result['parent']['mismatches']
for label,args in {
 'gpu':['nvidia-smi','--query-gpu=name,driver_version,memory.total,memory.used,memory.free','--format=csv,noheader'],
 'gpu_processes':['nvidia-smi','--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader'],
}.items():
 r=subprocess.run(args,text=True,capture_output=True);result[label]=dict(returncode=r.returncode,stdout=r.stdout,stderr=r.stderr)
for endpoint in ['health','model-info']:
 try:
  with urllib.request.urlopen('http://127.0.0.1:8765/'+endpoint,timeout=5) as f:result[endpoint]=json.load(f)
 except Exception as e:result[endpoint]=dict(error=str(e))
try:
 import torch
 cuda=dict(torch_version=torch.__version__,runtime=torch.version.cuda,is_available=torch.cuda.is_available())
 result['cuda']=cuda
 torch.cuda.init();cuda['free_total_bytes']=list(torch.cuda.mem_get_info());cuda['name']=torch.cuda.get_device_name(0)
 a=torch.ones(1024*1024,dtype=torch.float32,device='cuda');s=(a*2).sum().item();torch.cuda.synchronize()
 assert s==2097152.0
 cuda.update(success=True,allocation_bytes=a.numel()*a.element_size(),sum=s);del a
except Exception as e:result.setdefault('cuda',{}).update(success=False,error=str(e))
result['disk']=shutil.disk_usage(ROOT)._asdict()
(OUT/'environment_check.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k not in ['health','model-info']},ensure_ascii=False,indent=2))
print('SAM3 ready:',result.get('health',{}).get('ready'))
