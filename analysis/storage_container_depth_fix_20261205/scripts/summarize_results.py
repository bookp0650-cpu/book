"""Saved-array/report analysis only. No camera, network or actuator access."""
from pathlib import Path
import csv,json,sys,importlib.util
import numpy as np,cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];REPO=ROOT.parents[1]
sys.path.insert(0,str(REPO))
from detection.pro_handbook.sam_py_demo.modules.measured_depth import clean_depth,spatial_quality,rgb_correspondence

def read(p):return json.loads(p.read_text())
def csvout(p,rows):
 keys=list(dict.fromkeys(k for r in rows for k in r))
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def stats(values):
 a=np.array(values,float)
 return dict(min=float(a.min()),median=float(np.median(a)),max=float(a.max()),std=float(a.std(ddof=1)),peak_to_peak=float(np.ptp(a)))

def main():
 rows=[];quality_rows=[]
 results=read(ROOT/'captures/startup_10/results.json');assert len(results)==10
 for trial in results:
  p=ROOT/'captures/startup_10'/f"trial_{trial['trial']:02d}"
  q=read(p/'depth_quality_result.json');m=read(p/'measured_depth_accepted/frame_metadata.json');ref=read(p/'measured_depth_reference/frame_metadata.json');start=read(p/'measured_depth_startup/frame_metadata.json')
  mask=cv2.imread(str(p/'05_target_book_spine_mask.png'),0)>0;scale=m['camera']['depth_scale']
  aq=spatial_quality(np.load(p/'measured_depth_accepted/02_aligned_depth.npy'),mask,scale)
  sq=spatial_quality(np.load(p/'measured_depth_startup/02_aligned_depth.npy'),mask,scale)
  rgbq=rgb_correspondence(cv2.imread(str(p/'measured_depth_reference/rgb.png')),cv2.imread(str(p/'measured_depth_startup/rgb.png')),mask)
  g=read(p/'measured_geometry_quality.json');pc=np.load(p/'08_pca_input_points_m.npy');pd=np.load(p/'07_pointcloud_input_depth.npy')
  assert (np.isfinite(pc).all() and (pc[:,2]>=.1).all() and (pc[:,2]<=2).all() and not np.any(pd==65535))
  hist=q['history'];books=[h for h in hist if h['stage']=='book_quality'];tem=q['temporal']
  row=dict(trial=trial['trial'],success=trial['success'],total_s=trial['total_s'],first_frame_s=start['elapsed_s'],reference_ready_s=ref['elapsed_s'],accepted_s=q['accepted_elapsed_s'],completed_s=q['completed_elapsed_s'],book_quality_observation_s=m['elapsed_s']-books[0]['elapsed_s'],sensor_window_s=tem['span_s'],window_frames=tem['frames'],startup_valid_ratio=sq['valid_ratio'],startup_abnormal_ratio=sq['abnormal_ratio'],startup_spatial_pass=sq['passed'],startup_to_reference_rgb_pass=rgbq['passed'],accepted_valid_ratio=aq['valid_ratio'],accepted_abnormal_ratio=aq['abnormal_ratio'],median_m=aq['median_m'],point_count=g['point_count'],inlier_count=g['inlier_count'],inlier_ratio=g['inlier_ratio'],target_neighborhood_points=g['target_neighborhood_measured_points'],pca_z_min_m=float(pc[:,2].min()),pca_z_max_m=float(pc[:,2].max()),roll_deg=float(np.degrees(trial['roll_rad'])),width_mm=trial['width_mm'],**{f'target_{k}_mm':trial['point_3d'][i]*1000 for i,k in enumerate('xyz')},**{k:tem[k] for k in ['median_delta_m','pixel_delta_m','valid_ratio_delta','exposure_relative_delta']})
  rows.append(row)
  for h in books:
   quality_rows.append(dict(trial=trial['trial'],elapsed_s=h['elapsed_s'],depth_frame=h['depth_frame_number'],rgb_frame=h['rgb_frame_number'],timestamp_delta_ms=abs(h['depth_timestamp_ms']-h['rgb_timestamp_ms']),exposure_us=h['exposure_us'],spatial_pass=h.get('spatial',{}).get('passed'),temporal_pass=h.get('temporal',{}).get('passed'),valid_ratio=h.get('spatial',{}).get('valid_ratio'),abnormal_ratio=h.get('spatial',{}).get('abnormal_ratio'),rgb_correlation=h.get('rgb_correspondence',{}).get('correlation'),rgb_displacement_px=h.get('rgb_correspondence',{}).get('max_displacement_px'),reason=h.get('rejected',h.get('temporal',{}).get('reason'))))
 csvout(ROOT/'camera_startup_results.csv',rows);csvout(ROOT/'quality_history.csv',quality_rows)
 summary=dict(trials=len(rows),passed=sum(r['success'] for r in rows),startup_spatial_rejected=sum(not r['startup_spatial_pass'] for r in rows),all_startup_rgb_correspondences_pass=all(r['startup_to_reference_rgb_pass'] for r in rows),statistics={k:stats([r[k] for r in rows]) for k in ['first_frame_s','reference_ready_s','accepted_s','completed_s','total_s','book_quality_observation_s','accepted_valid_ratio','inlier_ratio','target_x_mm','target_y_mm','target_z_mm','roll_deg','width_mm','median_delta_m','pixel_delta_m','valid_ratio_delta','exposure_relative_delta']})
 (ROOT/'evidence/live_summary.json').write_text(json.dumps(summary,indent=2))
 fig,ax=plt.subplots(2,2,figsize=(11,7),constrained_layout=True);x=np.arange(1,11)
 for k,label in [('reference_ready_s','Exposure/sync reference'),('accepted_s','Book depth accepted'),('completed_s','Geometry completed')]:ax[0,0].plot(x,[r[k] for r in rows],'o-',label=label)
 ax[0,0].set(ylabel='Seconds after pipeline start',xlabel='Independent start');ax[0,0].legend(fontsize=8)
 for k in ['startup_valid_ratio','accepted_valid_ratio']:ax[0,1].plot(x,[r[k]*100 for r in rows],'o-',label=k)
 ax[0,1].axhline(60,color='r',ls=':');ax[0,1].set(ylabel='Target measured pixels (%)',xlabel='Independent start');ax[0,1].legend(fontsize=8)
 for k in 'xyz':
  a=np.array([r[f'target_{k}_mm'] for r in rows]);ax[1,0].plot(x,a-a.mean(),'o-',label=k)
 ax[1,0].set(ylabel='Target deviation from mean (mm)',xlabel='Independent start');ax[1,0].legend()
 ax[1,1].plot(x,[r['width_mm'] for r in rows],'o-');ax[1,1].set(ylabel='Estimated width (mm)',xlabel='Independent start')
 fig.savefig(ROOT/'figures/startup_stability.png',dpi=170);plt.close(fig)
 # SDK software-device replay; inspected source only uses saved arrays.
 spec=importlib.util.spec_from_file_location('offline_sdk',REPO/'analysis/book_spine_depth_filter_comparison_20261205/scripts/replay_sdk.py');sdk=importlib.util.module_from_spec(spec);spec.loader.exec_module(sdk)
 p=ROOT/'captures/startup_10/trial_01';comp=ROOT/'captures/same_frame_comparison';comp.mkdir(exist_ok=True);mask=cv2.imread(str(p/'05_target_book_spine_mask.png'),0)>0
 fig,axes=plt.subplots(2,4,figsize=(16,7),constrained_layout=True);counts=[]
 for i,stage in enumerate(['startup','accepted']):
  d=p/f'measured_depth_{stage}';meta=read(d/'frame_metadata.json');a=np.load(d/'02_aligned_depth.npy');scale=meta['camera']['depth_scale'];legacy,_=sdk.replay(a,meta['camera'],scale,True);clean,valid,ab=clean_depth(a,scale)
  np.savez_compressed(comp/(stage+'.npz'),aligned=a,legacy_filtered=legacy,measured_only=clean,valid_mask=valid,target_mask=mask)
  axes[i,0].imshow(cv2.cvtColor(cv2.imread(str(d/'rgb.png')),cv2.COLOR_BGR2RGB));axes[i,0].contour(mask,levels=[.5],colors=['lime'],linewidths=.5);axes[i,0].set_title(stage+' RGB + fixed target mask')
  for j,(name,depth) in enumerate([('Aligned sensor',a),('Legacy spatial + hole',legacy),('Measured only',clean)],1):
   _,v,bad=clean_depth(depth,scale);view=plt.colormaps['turbo'](np.clip((depth*scale-.1)/.9,0,1));view[depth==0]=[0,0,0,1];view[bad]=[1,0,1,1];axes[i,j].imshow(view);axes[i,j].set_title(name)
   counts.append(dict(stage=stage,condition=name,zero_pixels=int((depth==0).sum()),sentinel_65535_pixels=int((depth==65535).sum()),abnormal_pixels=int(bad.sum()),target_valid_ratio=float(v[mask].mean()),target_abnormal_ratio=float(bad[mask].mean())))
  for ax in axes[i]:ax.axis('off')
 fig.suptitle('Same frames; Turbo 0.1-1.0 m; black=0; magenta=invalid/nonphysical; no filling in measured-only')
 fig.savefig(ROOT/'figures/depth_before_after.png',dpi=160);plt.close(fig);csvout(ROOT/'same_frame_depth_comparison.csv',counts)
 print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
