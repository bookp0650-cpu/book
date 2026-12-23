from pathlib import Path
import json,subprocess,sys
from datetime import datetime
from zoneinfo import ZoneInfo
OUT=Path(__file__).resolve().parent; ROOT=OUT.parents[1]
def run(c):
 p=subprocess.run(c,capture_output=True,text=True);return dict(command=c,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr)
commands=[['hostname'],['lscpu','-J'],['nvidia-smi'],['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv'],['free','-b'],['cat','/etc/os-release'],['uname','-r'],['ps','-eo','pid,ppid,etime,comm'],['df','-h',str(OUT)]]
probe="import importlib.metadata as m,json,sys; print(json.dumps({'python':sys.version,'executable':sys.executable,'packages':{d.metadata['Name']:d.version for d in m.distributions()}}))"
result=dict(recorded_at_jst=datetime.now(ZoneInfo('Asia/Tokyo')).isoformat(),commands=[run(c) for c in commands],environments={})
for name,py in [('parent','.pro_hand_book_fixed/bin/python'),('sam3','detection/pro_handbook/sam3_runtime/.venv/bin/python'),('ocr','detection/pro_handbook/sam_py_demo/OCR/.paadle_ocr/bin/python')]:result['environments'][name]=run([str(ROOT/py),'-B','-c',probe])
(OUT/'environment.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print('Environment recorded')

# Compare the same previously recorded packages with normalized distribution names.
old_path=ROOT/'analysis/recognition_offline_current_20261210/software_environment.json'
old=json.loads(old_path.read_text());comparison={}
normalize=lambda name:name.lower().replace('_','-')
for name,prior_name in [('parent','recognition'),('sam3','sam3'),('ocr','paddleocr')]:
 n=json.loads(result['environments'][name]['stdout']);o=old[prior_name]['parsed'];packages={normalize(k):v for k,v in n['packages'].items()}
 comparison[name]=dict(python90=o['python'],python75=n['python'],package_differences={k:dict(baseline=v,current=packages.get(normalize(k))) for k,v in o['packages'].items() if packages.get(normalize(k))!=v})
(OUT/'environment_comparison.json').write_text(json.dumps(comparison,indent=2)+'\n')

import cv2
(OUT/'parent_runtime.json').write_text(json.dumps({'opencv_imported_version':cv2.__version__,'opencv_module':cv2.__file__},indent=2)+'\n')
