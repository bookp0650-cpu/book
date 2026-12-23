#!/usr/bin/env python3
"""Probe import versions and libcudart version without running inference."""
from pathlib import Path
import json
import subprocess
import sys

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
probe=r'''
from pathlib import Path
import ctypes,importlib.metadata as m,json,sys
import cv2
d=dict(executable=sys.executable,opencv_import_version=cv2.__version__,opencv_module_path=cv2.__file__,cuda_runtime_libraries=[],packages={})
for pkg in ['nvidia-cuda-runtime-cu12','nvidia-cudnn-cu12','nvidia-cublas-cu12']:
 try:d['packages'][pkg]=m.version(pkg)
 except m.PackageNotFoundError:pass
for base in sys.path:
 if not base:continue
 for p in Path(base).glob('nvidia/cuda_runtime/lib/libcudart.so*'):
  try:
   lib=ctypes.CDLL(str(p));version=ctypes.c_int();status=lib.cudaRuntimeGetVersion(ctypes.byref(version))
   d['cuda_runtime_libraries'].append(dict(path=str(p),version_integer=version.value,version=f'{version.value//1000}.{(version.value%1000)//10}',status=status))
  except Exception as e:d['cuda_runtime_libraries'].append(dict(path=str(p),error=str(e)))
print(json.dumps(d))
'''
def main():
    values={}
    for name,py in [('recognition','.pro_hand_book_fixed/bin/python'),('sam3','detection/pro_handbook/sam3_runtime/.venv/bin/python'),('paddleocr','detection/pro_handbook/sam_py_demo/OCR/.paadle_ocr/bin/python')]:
        p=subprocess.run([str(ROOT/py),'-B','-c',probe],capture_output=True,text=True)
        values[name]=dict(returncode=p.returncode,stderr=p.stderr,parsed=json.loads(p.stdout.strip()) if p.returncode==0 else p.stdout)
    # Actual mappings of the reused service confirm the SAM3 runtime path.
    pid=(ROOT/'detection/pro_handbook/sam3_runtime/logs/service.pid').read_text().strip()
    values['existing_sam3_service_cuda_mappings']=[line for line in Path('/proc',pid,'maps').read_text().splitlines() if any(x in line for x in ['libcudart','libcudnn','libcublas'])]
    (OUT/'runtime_library_verification.json').write_text(json.dumps(values,ensure_ascii=False,indent=2)+'\n')
    software_path=OUT/'software_environment.json'
    if software_path.exists():
        software=json.loads(software_path.read_text())
        for name in ['recognition','sam3','paddleocr']:
            software[name]['actual_import_and_runtime']=values[name]['parsed']
        software_path.write_text(json.dumps(software,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(values,ensure_ascii=False)[:3500])

if __name__=='__main__':main()
