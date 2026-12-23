"""Offline namespace/child/worker-prefix/GPU probes; never run the actual worker."""
from pathlib import Path
import ast
import fcntl
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
RUNTIME = ROOT / 'captures/thesis/manip_100test_75mm_formal_A_restart_20261216_224452_runtime'
RESULTS = ROOT / 'captures/thesis/manip_100test_75mm_formal_A_restart_20261216_224452'
TARGET = ROOT / 'detection/pro_handbook/sam_py_demo/Storage_SAM3_image_merge.py'
WORKER = ROOT / 'captures/thesis/manip_100test/script/formal75/retrieval_100test_worker.py'
EXPECTED = 'fbde8836d709e9a99f87ab87128186255b9efaa4ec7207970f9930d4af9c81ca'

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def source_probe():
    assert sha(TARGET) == EXPECTED
    assert os.statvfs(TARGET).f_flag & os.ST_RDONLY
    assert os.statvfs(TARGET.parent/'__pycache__').f_flag & os.ST_RDONLY
    spec=importlib.util.spec_from_file_location('isolated_storage_source_probe',TARGET)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # numpy/cv2 imports only; no main/functions called
    assert not hasattr(module,'HELD_RECTANGLE_PRIMARY')
    assert Path(module.__file__) == TARGET
    return dict(namespace=os.readlink('/proc/self/ns/mnt'),source=str(TARGET),
                sha256=sha(TARGET),file_inode=TARGET.stat().st_ino,
                mounted_readonly=True,imported_module_file=module.__file__,
                loaded_fixed_version=True,bytecode_writes_disabled=sys.dont_write_bytecode,
                pid=os.getpid(),uid=os.getuid(),gid=os.getgid(),groups=os.getgroups())

def prefix_probe():
    # Execute only the exact AST prefix before any worker runtime/hardware imports.
    tree=ast.parse(WORKER.read_text(),filename=str(WORKER))
    nodes=[]
    for node in tree.body:
        if isinstance(node,ast.ImportFrom) and node.module=='experiment_runtime':break
        nodes.append(node)
    assert nodes[-1].__class__ is ast.If and nodes[-1].lineno==10
    assert nodes[-1].end_lineno==24
    sys.path.insert(0,str(WORKER.parent))
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(WORKER),'exec'),
         {'__name__':'__main__','__file__':str(WORKER)})
    # Independent open must conflict with the inherited lock.
    with (RESULTS/'.experiment.lock').open('rb') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:blocked=True
        else:fcntl.flock(f,fcntl.LOCK_UN);blocked=False
    assert blocked
    return dict(exact_worker_prefix_lines=[1,nodes[-1].end_lineno],
                inherited_fd_inode_verified=True,frozen_conditions_pass=True,
                concurrent_lock_blocked=True,actual_worker_body_not_executed=True)

def main():
    if '--child' in sys.argv:
        record=source_probe();record['worker_prefix']=prefix_probe()
        # Grandchild also inherits the original namespace and read-only view.
        child=subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'--grandchild'],
                             capture_output=True,text=True,check=True)
        record['grandchild']=json.loads(child.stdout)
        assert record['namespace']==record['grandchild']['namespace']
        print(json.dumps(record));return
    if '--grandchild' in sys.argv:
        print(json.dumps(source_probe()));return
    result={'parent':source_probe()}
    with (RESULTS/'.experiment.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        env=os.environ.copy();env['BOOK_100TEST_RESULTS_ROOT']=str(RESULTS)
        env['BOOK_100TEST_LOCK_FD']=str(f.fileno())
        child=subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'--child'],
                             pass_fds=(f.fileno(),),env=env,capture_output=True,text=True)
        if child.returncode:raise RuntimeError(child.stdout+child.stderr)
        result['child']=json.loads(child.stdout)
        assert result['parent']['namespace']==result['child']['namespace']
    try:
        import torch
        tensor=torch.ones(1024*1024,dtype=torch.float32,device='cuda')
        value=(tensor*2).sum().item();torch.cuda.synchronize()
        assert value==2097152.0
        result['cuda']=dict(success=True,version=torch.__version__,runtime=torch.version.cuda,
                            device=torch.cuda.get_device_name(0),allocated_bytes=tensor.numel()*tensor.element_size(),
                            computed_sum=value,free_total_bytes=list(torch.cuda.mem_get_info()))
        del tensor
    except Exception as exc:
        result['cuda']=dict(success=False,error=repr(exc))
    for endpoint in ('health','model-info'):
        try:
            with urllib.request.urlopen('http://127.0.0.1:8765/'+endpoint,timeout=10) as f:
                result['sam3_'+endpoint]=json.load(f)
        except Exception as exc:result['sam3_'+endpoint]={'error':repr(exc)}
    result['nvidia_smi']=subprocess.run(['nvidia-smi','--query-gpu=name,memory.used,memory.free','--format=csv,noheader'],capture_output=True,text=True).stdout
    (OUT/'isolation_validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if not k.startswith('sam3_')},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
