#!/usr/bin/env python3
"""Reproduce in a NEW sibling analysis directory; refuse changed inputs/assets.

Usage: .pro_hand_book_fixed/bin/python -B reproduce.py --output-root analysis/NEW_NAME
Requires the recognition environment and an already-ready SAM3 service.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root',required=True,type=Path)
    args=parser.parse_args()
    destination=args.output_root.resolve()
    if destination.parent != ROOT/'analysis':
        raise SystemExit('Output must be a new direct child of this project analysis/')
    if destination.exists():raise SystemExit('Refusing to overwrite an existing directory')
    manifest=json.loads((HERE/'evaluation_manifest.json').read_text())
    mismatches=[p for p,h in manifest['protected_sha256_before'].items() if not Path(p).is_file() or sha(p)!=h]
    if mismatches:raise SystemExit('Protected inputs/source/assets changed; review before rerunning: '+repr(mismatches[:10]))
    destination.mkdir()
    for p in HERE.glob('*.py'):shutil.copy2(p,destination/p.name)
    shutil.copy2(HERE/'evaluation_manifest.json',destination/'original_evaluation_manifest.json')
    env=os.environ.copy();env['PYTHONDONTWRITEBYTECODE']='1'
    env['PYTHONPATH']=os.pathsep.join([str(ROOT),str(ROOT/'detection/pro_handbook/sam_py_demo')])
    commands=[['collect_environment.py'],['evaluate.py','--phase','pilot'],['evaluate.py','--phase','full'],['collect_runtime_libraries.py'],['analyze_results.py']]
    for script,*arguments in commands:
        if script=='analyze_results.py':
            post={name:json.load(urllib.request.urlopen('http://127.0.0.1:8765/'+name,timeout=10)) for name in ['health','model-info']}
            post['gpu']=subprocess.run(['nvidia-smi'],capture_output=True,text=True).stdout
            (destination/'post_run_host_state.json').write_text(json.dumps(post,ensure_ascii=False,indent=2)+'\n')
        with (destination/(script+'.log')).open('w') as log:
            subprocess.run([sys.executable,'-B','-u',str(destination/script),*arguments],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    print(destination)

if __name__=='__main__':main()
