#!/usr/bin/env python3
"""Read-only host/environment and source/input identity collection."""
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import urllib.request

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
def read(p):return json.loads(Path(p).read_text())
def write(name,d):(OUT/name).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def run(args):
    p=subprocess.run(args,capture_output=True,text=True)
    return dict(command=args,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()

def main():
    commands=[['hostname'],['lscpu'],['lscpu','-J'],['lscpu','-e=CPU,CORE,SOCKET'],
              ['nvidia-smi'],['nvidia-smi','-L'],
              ['nvidia-smi','--query-gpu=index,uuid,name,memory.total,driver_version,pci.bus_id','--format=csv,noheader'],
              ['free','-b'],['cat','/proc/meminfo'],['cat','/etc/os-release'],['uname','-r'],
              ['df','-B1',str(ROOT)],['ps','-eo','pid,ppid,etime,comm'],
              ['cat','/proc/driver/nvidia/version']]
    raw=[run(c) for c in commands]
    write('hardware_info.json',dict(recorded_at=datetime.now().astimezone().isoformat(),
        hostname=raw[0]['stdout'].strip(),cpu='Intel(R) Core(TM) Ultra 9 275HX',
        logical_cpus=24,reported_distinct_cpu_core_pairs=24,
        physical_core_count_caveat='OS exposes 24 distinct cores and 24 sockets; unusual socket topology retained verbatim; no independent firmware verification',
        gpu=raw[6],ram_os_memtotal_bytes=int(Path('/proc/meminfo').read_text().split('MemTotal:')[1].split()[0])*1024,
        ram_installed_module_capacity='unconfirmed: OS-visible total is not an SPD inventory',raw=raw))
    probe=r'''
import importlib.metadata as m,json,sys,platform
d=dict(python=sys.version,executable=sys.executable,platform=platform.platform(),packages={})
for n in ['torch','numpy','opencv-python','opencv-contrib-python','opencv-python-headless','open3d','Pillow','paddlepaddle-gpu','paddlepaddle','paddleocr','paddlex','sam3','pyrealsense2','rapidfuzz','scikit-learn']:
 try:d['packages'][n]=m.version(n)
 except m.PackageNotFoundError:pass
if 'sam3_runtime/.venv' in sys.executable:
 import torch
 d['torch_runtime']=dict(version=torch.__version__,cuda_build=torch.version.cuda,cudnn=torch.backends.cudnn.version(),cuda_available=torch.cuda.is_available(),device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
if '/OCR/.paadle_ocr/' in sys.executable:
 import paddle
 d['paddle_runtime']=dict(version=paddle.__version__,cuda_build=paddle.version.cuda(),cudnn=paddle.version.cudnn(),compiled_cuda=paddle.is_compiled_with_cuda(),device_count=paddle.device.cuda.device_count())
print(json.dumps(d))
'''
    envs={}
    for name,py in [('recognition','.pro_hand_book_fixed/bin/python'),('sam3','detection/pro_handbook/sam3_runtime/.venv/bin/python'),('paddleocr','detection/pro_handbook/sam_py_demo/OCR/.paadle_ocr/bin/python')]:
        r=run([str(ROOT/py),'-B','-c',probe]);envs[name]=r
        if r['returncode']==0:envs[name]['parsed']=json.loads(r['stdout'].splitlines()[-1])
    write('software_environment.json',envs)
    service={name:json.load(urllib.request.urlopen('http://127.0.0.1:8765/'+name,timeout=10)) for name in ['health','model-info']}
    pidfile=ROOT/'detection/pro_handbook/sam3_runtime/logs/service.pid'
    service['pidfile']=pidfile.read_text() if pidfile.exists() else None
    whitelist={}
    pid=(service['pidfile'] or '').strip()
    if pid.isdigit() and Path('/proc',pid,'environ').exists():
        for entry in Path('/proc',pid,'environ').read_bytes().decode().split('\0'):
            k,_,v=entry.partition('=')
            if k.startswith(('SAM3_','BOOK_OCR_','CUDA_VISIBLE')) or k in ['VIRTUAL_ENV','CONDA_PREFIX']:whitelist[k]=v
    service['process_environment_whitelist']=whitelist
    write('service_observation_before.json',service)
    data=ROOT/'captures/thesis/ret';old=data/'reevaluation_sam3_latest_20261130_180905'
    hist=read(old/'evaluation_manifest.json')
    inputs=[data/'camera_intrinsics.json',data/'thesis_ret/labelmap.txt',ROOT/'master_json/master_20260216.json']
    scenes=[]
    rows=list(csv.DictReader((old/'results.csv').open(encoding='utf-8-sig')))
    for r in rows:
        cid=r['case_id'];n=int(cid)
        paths=[data/str(n)/f'{cid}_rgb.png',data/str(n)/f'{cid}_depth_filtered.npy',data/'thesis_ret/SegmentationClass'/f'{cid}_rgb.png',data/str(n)/f'{cid}_metadata.json']
        inputs.extend(paths);scenes.append(dict(case_id=cid,book_index=r['book_index'],target_title=r['target_title'],gt_width_mm=r['gt_width_mm'],paths=[str(p.relative_to(ROOT)) for p in paths]))
    sources=[]
    for base in ['detection/pro_handbook/sam_py_demo','detection/pro_handbook/sam3_runtime/service','detection/pro_handbook/thesis','captures/thesis/manip_100test/script']:
        sources.extend(p for p in (ROOT/base).rglob('*.py') if not any(x.startswith('.') or x=='__pycache__' for x in p.relative_to(ROOT/base).parts))
    sources.extend([ROOT/'Retrieval_integration.yaml', ROOT/'captures/thesis/manip_100test/experiment.json'])
    protected=sorted(set(inputs+sources+[p for base in [old,ROOT/'captures/thesis/manip_100test/trials'] for p in base.rglob('*.json')]+[p for base in [old,ROOT/'captures/thesis/manip_100test'] for p in base.glob('*.csv')]))
    model=Path(service['model-info']['models']['book_spine'])
    models=[model,Path(service['model-info']['models']['book_end'])]
    for base in ['PP-OCRv5_server_det','PP-OCRv5_server_rec']:
        models.extend(p for p in (Path('/home/book/.paddlex/official_models')/base).rglob('*') if p.is_file())
    protected.extend(models)
    hashes={str(p):sha(p) for p in protected}
    old_input_mismatch=[p for p,h in hist['input_sha256_before'].items() if sha(ROOT/p)!=h]
    assert not old_input_mismatch
    manifest=dict(scenes=scenes,protected_sha256_before=hashes,models_sha256={str(p):hashes[str(p)] for p in models},
                  previous_input_hash_count=len(hist['input_sha256_before']),previous_input_hash_mismatches=old_input_mismatch,
                  checkpoint_matches_20261130=hashes[str(model)]==hist['checkpoint_sha256_before'],
                  settings=dict(ocr_device='gpu',ocr_reload_each_sequence=True,ocr_gpu_safe=True,ocr_angles=[0,30,-30],
                    mode='refine_only',target_height_m=0.09,depth_processing_mode='legacy',no_extra_realsense_filter=True),
                  service=service,raw_hardware_snapshot='hardware_info.json',software_snapshot='software_environment.json',
                  recognition_entry='experiment_recognition.run_capture_and_pca_offline_sam3_refined_sam2_width',
                  prohibited_actions=dict(camera=False,robot=False,training=False,production_code_edits=False))
    write('evaluation_manifest.json',manifest)
    (OUT/'git_status_before.txt').write_text(run(['git','status','--porcelain','--untracked-files=no'])['stdout'])
    print('Collected',len(hashes),'protected hashes; previous inputs identical;',len(scenes),'scenes')

if __name__=='__main__':main()
