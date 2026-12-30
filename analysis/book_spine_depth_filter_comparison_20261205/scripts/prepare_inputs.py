"""Read-only source inventory; create isolated copies and pure geometry excerpts."""
from pathlib import Path
import ast,hashlib,json,shutil
import numpy as np,cv2
ROOT=Path(__file__).resolve().parents[1];REPO=ROOT.parents[1];OLD=REPO/'analysis/storage_integration_depth_diagnostics_20261205'
manifest=[];hashes={}
def record(p):
    p=Path(p);hashes[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest();return str(p)
def add(name,p,kind,sequence,tag):
    m=json.loads((p/'metadata.json').read_text());record(p/'metadata.json')
    manifest.append(dict(id=name,sequence=sequence,tag=tag,kind=kind,source=str(p),depth=record(p/'02_aligned.npy'),rgb=record(p/'rgb.png'),baseline=record(p/'04_final_camera.npy'),masks=record(ROOT/'captures/container_masks/sam3_masks.npz'),intr=m['aligned']['intrinsics'],scale=m['depth_scale'],elapsed=m['elapsed_s'],exposure=m['aligned'].get('frame_metadata_value.actual_exposure'),target_height=.1))
for seq in ['normal_retrieval','storage_integration']:
    for p in sorted((OLD/'captures'/seq/'repeat_async').glob('frame_*')):
        if (p/'02_aligned.npy').exists():add(seq+'_'+p.name,p,'aligned_raw',seq,p.name)
for i in [1,2,3]:
    p=OLD/f'captures/parameter_sweep/exact_10_discard_repeat{i}/frame_production_frame11'
    add('exact10_'+str(i),p,'aligned_raw','exact10_'+str(i),'frame_production_frame11')
# Historical retrieval controls: same-scene comparisons, already globally filtered.
normal=sorted(REPO.glob('captures/retrieval/20261130*/selected_mask_refined.png'))
selected=[normal[0],normal[len(normal)//2],normal[-1]]
for i,mp in enumerate(selected):
    p=mp.parent;intr=json.loads((p/'camera_params.json').read_text());print(p.name,intr.keys())
    if 'intrinsics' in intr:intr={**intr['intrinsics'],'depth_scale':intr['depth_scale']}
    manifest.append(dict(id=f'historical_retrieval_{i}',sequence=f'historical_retrieval_{i}',tag='single',kind='already_filtered_control',source=str(p),depth=record(p/'after_init_depth.npy'),rgb=record(p/'after_init_rgb.png'),baseline=record(p/'after_init_depth.npy'),mask_png=record(mp),intr=intr,scale=intr['depth_scale'],elapsed=None,exposure=None,target_height=.075))
# Survey a broader existing retrieval sample, without re-inference.
survey=[]
for mp in normal[::max(1,len(normal)//20)]:
    p=mp.parent;d=np.load(p/'after_init_depth.npy');mask=cv2.imread(str(mp),0)>0;vals=d[mask&(d>0)&(d<65535)]
    record(mp);record(p/'after_init_depth.npy')
    survey.append(dict(source=str(p),mask_pixels=int(mask.sum()),valid_pixels=len(vals),percentiles_raw=np.percentile(vals,[0,1,50,99,100]).tolist() if len(vals) else None))
(ROOT/'evidence/retrieval_range_survey.json').write_text(json.dumps(survey,indent=2))
(ROOT/'captures/manifest.json').write_text(json.dumps(manifest,indent=2));(ROOT/'evidence/input_sha256_before.json').write_text(json.dumps(hashes,indent=2))
# Only audited numerical functions/constants, never import project modules.
src=REPO/'detection/pro_handbook/sam_py_demo/modules';parts=['from __future__ import annotations','import numpy as np','from typing import Any, Dict, Tuple, List, Optional'];provenance=[]
for file,names in [('pca_vector.py',{'pca_axes_fix_dir'}),('grip_point.py',{'find_target_point_longitudinal'}),('book_width.py',{'estimate_book_width'}),('sam2_compatible_geometry.py',{'_axis_angle_deg','_mask_pca_axis','_slice_statistics','_mask_width_pixel_modes','_camera_value','estimate_mask_pca_width_modes'})]:
    p=src/file;s=p.read_text();tree=ast.parse(s)
    for node in tree.body:
        take=isinstance(node,ast.FunctionDef) and node.name in names
        if file=='sam2_compatible_geometry.py' and isinstance(node,ast.Assign):
            take=any(isinstance(t,ast.Name) and t.id.startswith(('MASK_','DEFAULT_MASK_')) for t in node.targets)
        if take:
            parts.append(ast.get_source_segment(s,node));provenance.append(dict(source=str(p),line=node.lineno,end=node.end_lineno,name=getattr(node,'name','constant'),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
(ROOT/'scripts/geometry_pure_snapshot.py').write_text('\n\n'.join(parts)+'\n');(ROOT/'evidence/geometry_snapshot_provenance.json').write_text(json.dumps(provenance,indent=2))
print('frames',len(manifest),'range survey',len(survey))
print('survey median range',min(x['percentiles_raw'][2] for x in survey if x['percentiles_raw']),max(x['percentiles_raw'][2] for x in survey if x['percentiles_raw']))
