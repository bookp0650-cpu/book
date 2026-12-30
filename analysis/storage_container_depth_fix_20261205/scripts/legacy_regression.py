"""Before/after legacy numerical regression; no camera or inference calls."""
from pathlib import Path
import sys,ast,json,hashlib
from types import SimpleNamespace
import numpy as np,cv2,open3d as o3d
ROOT=Path(__file__).resolve().parents[1];REPO=ROOT.parents[1]
sys.path[:0]=[str(REPO),str(REPO/'detection/pro_handbook/sam_py_demo')]
from detection.pro_handbook.sam_py_demo import get_book_points_sam3_refined_median_depth as current
path='detection/pro_handbook/sam_py_demo/get_book_points_sam3_refined_median_depth.py'
tree=ast.parse((ROOT/'before'/path).read_text());node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_depth_and_pca')
ns=dict(current.__dict__);exec(compile(ast.Module(body=[node],type_ignores=[]),'<before geometry>','exec'),ns);before=ns['_depth_and_pca']
manifest=json.loads((REPO/'analysis/book_spine_depth_filter_comparison_20261205/captures/manifest.json').read_text());rows=[]
for m in manifest:
 if m['kind']!='already_filtered_control':continue
 source=Path(m['source']);rgb=cv2.imread(m['rgb']);depth=np.load(m['depth']);mask=cv2.imread(m['mask_png'],0)>0;intr=SimpleNamespace(**m['intr']);results=[];outputs=[]
 for name,fn in [('before',before),('after',current._depth_and_pca)]:
  out=ROOT/'captures/legacy_regression'/m['id']/name;out.mkdir(parents=True,exist_ok=False);o3d.utility.random.seed(41)
  result=fn(mode='refine_only',shot_dir=out,color_np=rgb,depth_raw=depth,raw_mask=mask,used_mask=mask,anchor_mask=mask,ocr_polygon=None,intr=intr,depth_scale=m['scale'],depth_merge_tolerance_raw=30,target_height_m=.075)
  results.append(result);outputs.append(out)
 same_depth=np.array_equal(np.load(outputs[0]/'refine_only_median_depth_filter_depth_masked.npy'),np.load(outputs[1]/'refine_only_median_depth_filter_depth_masked.npy'))
 same_ply=(outputs[0]/'pointcloud_sent_to_pca.ply').read_bytes()==(outputs[1]/'pointcloud_sent_to_pca.ply').read_bytes()
 same_geometry=all(np.array_equal(results[0][k],results[1][k]) for k in ['point_3d','roll_rad','pred_book_width_mm'])
 assert same_depth and same_ply and same_geometry
 rows.append(dict(scene=m['id'],same_depth=same_depth,same_ply=same_ply,same_geometry=same_geometry))
(ROOT/'evidence/legacy_regression.json').write_text(json.dumps(rows,indent=2));print(rows)
