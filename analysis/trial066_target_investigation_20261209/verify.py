#!/usr/bin/env python3
"""Verify saved-data audit outputs and unchanged inputs; no hardware imports."""
from pathlib import Path
import csv,hashlib,json,re,sys
import cv2,numpy as np,matplotlib,scipy

OUT=Path(__file__).resolve().parent;ROOT=OUT.parent.parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
manifest=json.loads((OUT/'input_manifest.json').read_text())
changed=[rel for rel,entry in manifest.items() if not (ROOT/rel).is_file() or sha(ROOT/rel)!=entry['sha256']]
assert not changed,changed
rows=list(csv.DictReader((OUT/'all_attempts_comparison.csv').open()))
assert len(rows)==71 and len({r['trial'] for r in rows})==66
assert all(r['reproduced']=='True' for r in rows)
prior=[r for r in rows if r['trial']!='066'];assert len(prior)==70
assert all(r['fallback']=='primary_band' for r in prior)
assert sum(int(r['target_inset_px'])==0 for r in prior)==69
assert sum(int(r['target_inset_px'])==1 for r in prior)==1
assert json.loads((OUT/'scan_errors.json').read_text())==[]
cands=list(csv.DictReader((OUT/'trial066_candidates.csv').open()))
assert len(cands)==8
chosen=[r for r in cands if r['selected']=='True'];assert len(chosen)==1
assert (chosen[0]['u'],chosen[0]['v'])==('1040','233')
assert abs(float(chosen[0]['height_mm'])-97.68610203895008)<1e-10
assert len(list(csv.DictReader((OUT/'all_stage_band_counts.csv').open())))==71*5
copy=json.loads((OUT/'trial066_copy_comparison.json').read_text());assert copy['files']==97 and not copy['differences']
c=json.loads((OUT/'causal_and_sensitivity.json').read_text())
assert abs(c['final_command_dy_mm']-(-11.138574510028516))<1e-10
assert abs(c['raw_command_dy_mm'])<10 and abs(c['final_command_dy_mm'])>10
assert np.allclose(c['reconstructed_robot_target_mm'],c['saved_robot_target_mm'],atol=1e-6,rtol=0)
figs=sorted(OUT.glob('[0-9][0-9]_*.png'));assert len(figs)==9
assert all(cv2.imread(str(p)) is not None for p in figs)
report=(OUT/'REPORT.md').read_text();missing=[]
for link in re.findall(r'\]\(([^)]+)\)',report):
    if '://' not in link and not (OUT/link).exists() and link!='verification.json':missing.append(link)
assert not missing,missing
result={'status':'passed','input_file_count':len(manifest),'changed_or_missing_inputs':changed,
 'attempt_count':71,'trial_count':66,'prior_attempt_count':70,'reproduced_attempt_count':71,
 'source_functions':'AST-selected pure numerical functions; no robot/camera/inference imports',
 'reproduction_checks':'analyze.py asserts exact median selection arrays; recovered full-precision PCA axis, target XYZ and height within 1e-12 and exact candidate count for every attempt',
 'tracking_checks':'deepen.py asserts final rectangle vertices and dark seam offset within 1e-10',
 'copy_files':97,'copy_differences':[], 'figure_count':9,'report_missing_links':[],
 'python':sys.version,'versions':{'numpy':np.__version__,'opencv':cv2.__version__,'matplotlib':matplotlib.__version__,'scipy':scipy.__version__},
 'rerecognition_performed':False,'ransac_rerun':False,'hardware_access':False,
 'output_sha256':{p.name:sha(p) for p in sorted(OUT.iterdir()) if p.is_file() and p.name!='verification.json'}}
(OUT/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k!='output_sha256'},ensure_ascii=False,indent=2))
