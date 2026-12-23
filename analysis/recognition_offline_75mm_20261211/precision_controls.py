"""Saved-depth precision control; no SAM/OCR/RANSAC/PCA is rerun.

Preserve saved inlier membership/order and axes. ASCII PLY rounds metre values
at six decimals. Recover pixel identities, deproject original saved depths,
and verify the rounded coordinates of every recovered point against the PLY.
"""
import importlib.util
import numpy as np
import cv2
from analyze import ply,read,write,stats,csvwrite,OUT,ROOT,OLD
from prepare import sha
spec=importlib.util.spec_from_file_location('gp',ROOT/'detection/pro_handbook/sam_py_demo/modules/grip_point.py');gp=importlib.util.module_from_spec(spec);spec.loader.exec_module(gp)

def restore(d):
 rounded=ply(d/'pointcloud_sent_to_pca.ply');cam=read(d/'camera_params.json')
 u=np.rint(rounded[:,0]/rounded[:,2]*cam['fx']+cam['ppx']).astype(int)
 v=np.rint(rounded[:,1]/rounded[:,2]*cam['fy']+cam['ppy']).astype(int)
 depth=np.load(d/'refine_only_median_depth_filter_depth_masked.npy');mask=cv2.imread(str(d/'selected_mask_refined.png'),0)>0
 assert np.all((u>=0)&(u<depth.shape[1])&(v>=0)&(v<depth.shape[0]))
 assert np.all(mask[v,u]) and np.all(depth[v,u]>0)
 assert len(set(zip(u.tolist(),v.tolist())))==len(u)
 z=depth[v,u].astype(np.float64)*float(cam['depth_scale'])
 exact=np.stack([(u.astype(float)-cam['ppx'])/cam['fx']*z,(v.astype(float)-cam['ppy'])/cam['fy']*z,z],axis=1)
 assert np.max(np.abs(rounded-exact))<=.500001e-6
 assert np.array_equal(np.round(exact,6),rounded)
 return exact

def main():
 rows=[];diagnostics=[]
 for i in range(1,101):
  cid=f'{i:04d}';d=OUT/'full'/cid;od=OLD/'full'/cid
  new=read(d/'sam3_refined_sam2_width_result.json');old=read(od/'sam3_refined_sam2_width_result.json');g=new['target_longitudinal'];og=old['target_longitudinal']
  pts=restore(d);oldpts=restore(od)
  a=gp.find_target_point_longitudinal(pts,g['pc1_raw'],target_height_m=.075);b=gp.find_target_point_longitudinal(pts,g['pc1_raw'],target_height_m=.09)
  old75=gp.find_target_point_longitudinal(oldpts,og['pc1_raw'],target_height_m=.075);old90=gp.find_target_point_longitudinal(oldpts,og['pc1_raw'],target_height_m=.09)
  assert np.array_equal(a['target_m'],np.array(new['point_3d']))
  assert np.array_equal(old90['target_m'],np.array(old['point_3d']))
  rows.append(dict(case_id=cid,restored_inlier_count=len(pts),saved75_vs_restored75_mm=float(np.linalg.norm(a['target_m']-new['point_3d'])*1000),
   height_only_newcloud_displacement_mm=float(np.linalg.norm(a['target_m']-b['target_m'])*1000),height_only_newcloud_longitudinal_mm=float((a['target_m']-b['target_m'])@np.array(g['book_up_vector'])*1000),
   rerun90_vs_baseline90_mm=float(np.linalg.norm(b['target_m']-old['point_3d'])*1000),rerun75_vs_oldcloud75_mm=float(np.linalg.norm(a['target_m']-old75['target_m'])*1000)))
  if g['book_tilt_camera_xy_deg']!=og['book_tilt_camera_xy_deg']:
   diagnostics.append(dict(case_id=cid,tilt_delta_deg=g['book_tilt_camera_xy_deg']-og['book_tilt_camera_xy_deg'],depth_input_identical=sha(d/'refine_only_median_depth_filter_depth_masked.npy')==sha(od/'refine_only_median_depth_filter_depth_masked.npy'),old_ransac=old['depth_flattening']['normal_ransac'],new_ransac=new['depth_flattening']['normal_ransac'],old_inlier_count=len(oldpts),new_inlier_count=len(pts),interpretation='Upstream RANSAC inlier variation; target height is applied after PCA and cannot cause this tilt difference.'))
 csvwrite(OUT/'exact_saved_depth_height_controls.csv',rows)
 result={k:stats(r[k] for r in rows) for k in rows[0] if k.endswith('_mm')};result.update(recovered_clouds=200,all_ply_roundtrips_exact=True,all_actual_target_reproductions_exact=True,geometry_variations=diagnostics)
 write(OUT/'precision_control_summary.json',result)
 summary=read(OUT/'recognition_summary.json');summary['exact_saved_depth_controls']=result;write(OUT/'recognition_summary.json',summary)
 print(result)
if __name__=='__main__':main()
