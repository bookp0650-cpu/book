"""Read host state and allocate a small CUDA tensor; never control robotics/services."""
import json, os, pathlib, subprocess, sys, shutil, urllib.request
from datetime import datetime
OUT=pathlib.Path(__file__).resolve().parent
state={'at':datetime.now().astimezone().isoformat(),'python':sys.executable}
for key,cmd in {
    'gpu':['nvidia-smi','--query-gpu=name,driver_version,memory.total,memory.used,memory.free','--format=csv,noheader'],
    'gpu_processes':['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],
    'locks':['lslocks','--json','--output','PID,COMMAND,PATH'],
}.items():
    p=subprocess.run(cmd,text=True,capture_output=True)
    state[key]={'returncode':p.returncode,'stdout':p.stdout,'stderr':p.stderr}
processes=[]
for p in pathlib.Path('/proc').glob('[0-9]*/cmdline'):
    try:
        args=p.read_bytes().split(b'\0'); text=b' '.join(args).decode(errors='replace')
        if any(s in text for s in ['retrieval_100test','paddle_ocr_worker','_persistent_ocr_worker','sam3_runtime.service.service','Retrieval_integration_from_capture_roop.py']):
            processes.append({'pid':int(p.parent.name),'cmdline':text})
    except (OSError,ValueError):pass
state['matching_processes']=processes
state['disk']=shutil.disk_usage(OUT)._asdict()
for endpoint in ['health','model-info']:
    try:
        with urllib.request.urlopen('http://127.0.0.1:8765/'+endpoint,timeout=5) as f:state[endpoint]=json.load(f)
    except Exception as e:state[endpoint]={'error':str(e)}
try:
    import torch
    probe={'torch_version':torch.__version__,'torch_cuda_runtime':torch.version.cuda,
           'cuda_available':torch.cuda.is_available(),'CUDA_VISIBLE_DEVICES':os.environ.get('CUDA_VISIBLE_DEVICES')}
    state['cuda_probe']=probe
    torch.cuda.init()
    probe['device_name']=torch.cuda.get_device_name(0)
    probe['free_total_bytes_before']=list(torch.cuda.mem_get_info())
    a=torch.ones(1024*1024,device='cuda',dtype=torch.float32)
    value=(a*2).sum().item()
    torch.cuda.synchronize()
    assert value==2097152.0
    probe.update(allocation_bytes=a.numel()*a.element_size(),computed_sum=value,success=True)
    del a
    torch.cuda.empty_cache()  # This process's allocator only; no service operation.
except Exception as e:
    state.setdefault('cuda_probe',{}).update(success=False,error=f'{type(e).__name__}: {e}')
(OUT/'host_state.json').write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(state,ensure_ascii=False,indent=2))
