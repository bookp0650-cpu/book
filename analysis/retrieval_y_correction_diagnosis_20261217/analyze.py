#!/usr/bin/env python3
"""Saved-artifact analysis only. No camera, robot, service, or production imports.
Reproduce with .pro_hand_book_fixed/bin/python -B <this script>.
Missing quantities remain null/empty. Historical results are never inferred from images.
"""
from pathlib import Path
from collections import defaultdict,Counter
import json,csv,hashlib,ast,types,sys,dataclasses,math
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation
OUT=Path(__file__).resolve().parent;ROOT=OUT.parent.parent;TH=ROOT/'captures/thesis'
RUN=TH/'manip_100test_75mm_formal_A_restart_20261217_201515';SNAP=RUN/'preparation_evidence/source_snapshot'
CODE=SNAP/'captures/thesis/manip_100test/script/formal75';ISBN='9784789016278'
cv2.setNumThreads(1)
for n in ['graphs','images','replayed']:(OUT/n).mkdir(exist_ok=True)
def read(p):return json.loads(p.read_text()) if p.is_file() else {}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(n,x):(OUT/n).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else str(v))+'\n')
def csvwrite(n,rows):
 if not rows:return
 with (OUT/n).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader()
  for r in rows:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in r.items()})
def num(v):
 try:return float(v) if v not in ['',None] else None
 except (ValueError,TypeError):return None
def load_pure():
 tree=ast.parse((CODE/'experiment_tracking.py').read_text());keep={'TrackerConfig','_gray','_robust_line_slope','_fit_target_rectangle','_display_image','_right_edge_display','_line_x_at_y','_line_params','_refine_display_book_edge'}
 tree.body=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in keep]
 m=types.ModuleType('fixed_pure_edge');sys.modules[m.__name__]=m;m.__dict__.update(cv2=cv2,np=np,dataclass=dataclasses.dataclass)
 exec(compile(tree,str(CODE/'experiment_tracking.py'),'exec'),m.__dict__);return m
MOD=load_pure()
def root_for(p):
 for x in [p,*p.parents]:
  if (x/'experiment.json').is_file():return x
 return None

def inventory():
 groups=defaultdict(list);coverage=[]
 for p in sorted(TH.rglob('attempts.csv')):
  try:rows=list(csv.DictReader(p.open(encoding='utf-8-sig')))
  except Exception:continue
  hit=[x for x in rows if x.get('book_id')==ISBN or x.get('book_title')=='英語論文のミス100']
  coverage.append(dict(series_directory=str(p.parent),rows=len(rows),target_rows=len(hit),backup='backup' in str(p)))
  for r in hit:
   key=r.get('original_capture_path') or (r.get('timestamp','')+'_'+r['trial_id']+'_'+r.get('attempt_id',''))
   groups[key].append((p,r))
 rows=[];aliases=[];contexts=[]
 for idx,(key,items) in enumerate(sorted(groups.items())):
  cp,r=min(items,key=lambda x:('backup' in str(x[0]),len(str(x[0]))));series=cp.parent
  candidates=[Path(r.get('original_capture_path','!')),Path(r.get('capture_path','!'))]
  for csvp,ar in items:
   name=Path(ar.get('original_capture_path','')).name
   candidates += [csvp.parent/'raw_captures'/name]
   capture=ar.get('capture_path','')
   if '/trials/' in capture:candidates += [csvp.parent/'trials'/capture.split('/trials/',1)[1]]
  p=next((x for x in candidates if (x/'attempt_result.json').is_file()),None)
  if p is None:raise RuntimeError(key)
  a=read(p/'attempt_result.json');series_original=RUN.name if series==RUN else '90mm_retained'
  ident=f'{series_original}_{r["trial_id"]}_A{r.get("attempt_id",r.get("attempt"))}'
  rows.append(extract(p,r,series,ident));contexts.append((p,rows[-1]))
  for file,ar in items:aliases.append(dict(origin=key,attempt=ident,csv_source=str(file),selected_capture=str(p)))
 csvwrite('series_coverage.csv',coverage);csvwrite('deduplication.csv',aliases)
 # Additional selected-query records not represented by an attempt CSV.
 selected=[]
 for p in TH.rglob('sam3_refined_sam2_width_result.json'):
  d=read(p)
  if d.get('query')=='英語論文のミス100':selected.append(str(p.parent))
 write('selected_query_coverage.json',dict(selected_query_copies=len(selected),paths=selected,unique_csv_attempts=len(rows),dedup_key='original_capture_path; CSV backup copies do not create new attempts'))
 return rows,contexts

def extract(p,r,series,ident):
 a=read(p/'attempt_result.json');d=a.get('details',{});c=a.get('correction') or {};m=read(p/'tracking/reference_error_mm.json');s=read(p/'tracking/tracking_summary.json');g=read(p/'gripper_opening.json');ins=read(p/'experiment_insert_diagnostics.json')
 if not g:g=d.get('gripper_opening',{}).get('evidence',{})
 results=list(csv.DictReader((series/'results.csv').open(encoding='utf-8-sig'))) if (series/'results.csv').exists() else []
 final=next((x for x in results if x['trial_id']==r['trial_id']),{})
 book=next((b for b in read(series/'experiment.json').get('books',[]) if str(b.get('ISBN_number'))==str(r.get('book_id'))),{})
 cond=read(series/'experiment_conditions.json').get('conditions',{})
 row={**r,'attempt_key':ident,'series_root':str(series),'capture_read_from':str(p),'registered_width_mm':num(book.get('book_width')),
      'target_height_m':cond.get('target_height_m',read(p/'sam3_refined_sam2_width_result.json').get('target_longitudinal',{}).get('target_height_m')),'mechanism_state':cond.get('formal75_private',{}).get('mechanism_state'),'trial_manual_success':num(final.get('manual_success')),
      'trial_attempt_count':num(final.get('attempt_count')),'trial_retry_count':num(final.get('retry_count')),
      'reaching_roll_deg':c.get('reaching_adjusted_roll_deg',d.get('tcp_reaching_target',{}).get('adjusted_roll_deg')),
      'actual_tcp_pose_after_reaching_mm_rad':d.get('tcp_reaching_diagnostics',{}).get('actual_tcp_pose_after_motion'),
      'calibrated_width_mm':g.get('calibrated_width_mm'),'motor_position_before':g.get('position_before_command'),'motor_goal':g.get('target_position'),'motor_arrival':g.get('final_position'),
      'tcp_before_correction_mm_rad':c.get('pose_before_mm_rad',c.get('planning_pose_mm_rad')),'tcp_after_correction_mm_rad':c.get('pose_after_mm_rad'),
      'tracking_status':s.get('status'),'edge_line_display_A':m.get('current_line_x_of_y'),'tcp_projection_display':m.get('tcp_projection',{}).get('uv_display_px'),
      'signed_perpendicular_mm':m.get('signed_mean_perpendicular_distance_mm'),'max_abs_j1_A':(ins.get('max_abs_currents_A') or [None])[0],
      'current_threshold_detected_recorded':ins.get('current_threshold_detected',num(r.get('current_threshold_detected'))),
      'edge_refine_applied':m.get('edge_refinement',{}).get('accepted'),'edge_refine_offset_px':m.get('edge_refinement',{}).get('offset_px'),
      'edge_contrast':m.get('edge_refinement',{}).get('contrast'),'edge_block_support':m.get('edge_refinement',{}).get('block_support'),
      'edge_score_margin':m.get('edge_refinement',{}).get('score_margin'),'edge_refine_rejection_reason':m.get('edge_refinement',{}).get('reason'),
      'edge_line_display_B':m.get('edge_refinement',{}).get('raw_line_x_of_y'),'depth_plane_mean_mm':s.get('depth_plane',{}).get('mean_mm'),
      'correction_post_rgb':'disabled_by_protocol' if series==RUN else None}
 est=num(r.get('estimated_book_width_mm'));row['width_error_mm']=est-row['registered_width_mm'] if est is not None and row['registered_width_mm'] is not None else None
 rr=row['reaching_roll_deg'];row['book_tilt_left_negative_deg']=-rr if rr is not None else None
 for phase in ['00_start','99_final']:
  z=p/'tracking/raw'/f'{phase}.npz';meta=read(z.with_suffix('.json'))
  if z.exists():
   with np.load(z,allow_pickle=False) as f:
    row[phase+'_target_points']=len(f['target_points_xy']);row[phase+'_background_points']=len(f['background_points_xy'])
  row[phase+'_target_inliers']=meta.get('target_inliers')
 if m.get('edge_refinement') and rr is not None:
  slope=m['current_line_x_of_y'][0];scale=185/m['camera_fx_px'];sign=np.sign(c.get('camera_plus_x_in_robot_y',1));cos=abs(math.cos(math.radians(rr)))
  row['edge_refine_shift_perp_mm']=m['edge_refinement']['offset_px']/math.sqrt(1+slope*slope)*scale
  row['y_A_mm']=m['signed_mean_perpendicular_distance_mm']/cos*sign
  row['y_B_mm']=m['raw_signed_gap_mm']/cos*sign
  row['y_A_minus_B_mm']=row['y_A_mm']-row['y_B_mm']
  row['y_gain_05_mm']=row['y_A_mm']*.5
  for dead in [.5,1.,2.]:row[f'y_deadband_{dead}_mm']=row['y_A_mm'] if abs(row['y_A_mm'])>=dead else 0.
  strict=bool(row['edge_refine_applied']) and row['edge_block_support']==1 and row['edge_score_margin']>=10 and abs(row['edge_refine_offset_px'])<=5
  row['y_stricter_seam_example_mm']=row['y_A_mm'] if strict else row['y_B_mm']
  row['y_plane_depth_sensitivity_mm']=row['y_A_mm']*row['depth_plane_mean_mm']/185 if row['depth_plane_mean_mm'] else None
 return row

def replay(p,r):
 tr=p/'tracking';m=read(tr/'reference_error_mm.json');raw=tr/'raw';image=cv2.imread(str(raw/'99_final_rgb.png'));mask=cv2.imread(str(raw/'99_final_mask.png'),0)
 if image is None or mask is None or not m.get('edge_refinement'):return None
 cfg=MOD.TrackerConfig();fit=MOD._fit_target_rectangle(mask,'TRACKING');disp=MOD._display_image(image,cfg);h,w=disp.shape[:2];edge=MOD._right_edge_display(fit,cfg,w,h)
 pts=np.array(fit['corners_xy_px_original']);ys=h-1-pts[:,1];low=max(h*2/3,min(ys));high=min(h-1,max(ys))
 a,b,info=MOD._refine_display_book_edge(disp,edge,low,high,cfg)
 orig=m['current_line_x_of_y'];r['replayed_line_max_abs_error_px']=float(np.max(np.abs(np.array([a,b])-orig)));r['replayed_accepted_matches']=info['accepted']==m['edge_refinement']['accepted']
 r['search_y_min']=low;r['search_y_max']=high;r['tcp_extrapolation_below_image_px']=m['evaluation_y_px']-(h-1);r['tcp_extrapolation_below_fit_px']=m['evaluation_y_px']-max(ys)
 # Direct mask row boundary vs fitted rectangle at bottom third; image display rightmost foreground.
 dm=MOD._display_image(mask,cfg);rows=[]
 for y in range(math.ceil(low),math.floor(high)+1):
  xx=np.flatnonzero(dm[y]);
  if len(xx):rows.append([y,int(xx[-1]),float(orig[0]*(y-(h-1)/2)+m['edge_refinement']['raw_line_x_of_y'][1]),float(a*(y-(h-1)/2)+b)])
 csvwrite('replayed/'+r['attempt_key']+'_edge_rows.csv',[dict(y=q[0],mask_right_x=q[1],fitted_B_x=q[2],refined_A_x=q[3]) for q in rows])
 r['mask_to_B_boundary_mean_px']=float(np.mean([q[2]-q[1] for q in rows]));r['mask_to_B_boundary_max_abs_px']=float(np.max([abs(q[2]-q[1]) for q in rows]))
 # Pixel distribution is diagnostic only, not valid scene depth by assertion.
 with np.load(raw/'99_final.npz',allow_pickle=False) as f:
  depth=f['depth_mm'];v=depth[mask>0];good=v[np.isfinite(v)&(v>0)];r['mask_depth_valid_fraction']=float(len(good)/len(v))
  for pct in [10,50,90]:r[f'mask_depth_p{pct}_mm']=float(np.percentile(good,pct)) if len(good) else None
 # Full raw image in display convention, original intensities.
 key=r['attempt_key'];cv2.imwrite(str(OUT/'images'/f'{key}_final_display.png'),disp)
 # Target-cropped view with axes for independent manual boundary annotation.
 fig,ax=plt.subplots(figsize=(8,10));ax.imshow(cv2.cvtColor(disp,cv2.COLOR_BGR2RGB));center=float(np.mean(edge[:,0]));ax.set_xlim(center-110,center+90);ax.set_ylim(719,150);ax.set_xticks(np.arange(math.floor((center-110)/20)*20,center+90,20));ax.grid(alpha=.3);ax.set_title(key+'\nUnannotated final RGB; display (180 degree flip)');fig.tight_layout();fig.savefig(OUT/'images'/f'{key}_edge_inspection.png',dpi=140);plt.close(fig)
 return dict(p=p,r=r,display=disp,mask=dm,measurement=m)

def plots(rows,current):
 stats=[]
 for bid in sorted(set(r['book_id'] for r in current),key=lambda b:int(next(x['book_index'] for x in current if x['book_id']==b))):
  rs=[r for r in current if r['book_id']==bid];v=np.array([num(r['commanded_delta_y_mm']) for r in rs if num(r['commanded_delta_y_mm']) is not None]);f=np.array([r['edge_refine_shift_perp_mm'] for r in rs if r.get('edge_refine_shift_perp_mm') is not None]);first=[r for r in rs if int(r['attempt_id'])==1]
  stats.append(dict(book_index=rs[0]['book_index'],book_title=rs[0]['book_title'],attempts=len(rs),tasks=len(first),mean_abs_y_mm=float(np.mean(abs(v))),max_abs_y_mm=float(np.max(abs(v))),std_abs_y_mm=float(np.std(abs(v))),signed_mean_y_mm=float(np.mean(v)),std_signed_y_mm=float(np.std(v)),mean_edge_shift_mm=float(f.mean()) if len(f) else None,max_abs_edge_shift_mm=float(abs(f).max()) if len(f) else None,edge_refined_attempts=sum(bool(r.get('edge_refine_applied')) for r in rs),current_events=sum(num(r.get('current_threshold_detected'))==1 for r in rs),retry_tasks=sum(num(r.get('trial_retry_count'))>0 for r in first if num(r.get('trial_retry_count')) is not None),mean_width_error_mm=float(np.mean([r['width_error_mm'] for r in rs if r['width_error_mm'] is not None]))))
 csvwrite('book_statistics.csv',stats)
 fig,axs=plt.subplots(2,2,figsize=(12,8));xx=[int(s['book_index']) for s in stats]
 for ax,k,title in [(axs[0,0],'mean_abs_y_mm','Mean absolute command'),(axs[0,1],'signed_mean_y_mm','Mean signed command'),(axs[1,0],'max_abs_y_mm','Max absolute command'),(axs[1,1],'max_abs_edge_shift_mm','Max dark-seam shift')]:
  ax.bar(xx,[s[k] or 0 for s in stats],color=['crimson' if x==9 else 'steelblue' for x in xx]);ax.set_title(title);ax.set_xlabel('Book index (9 = English paper mistakes)');ax.set_ylabel('mm');ax.set_xticks(xx)
 fig.tight_layout();fig.savefig(OUT/'graphs/book_comparison.png',dpi=160);plt.close(fig)
 fig,axs=plt.subplots(2,2,figsize=(12,9))
 for ax,k in zip(axs.flat,['book_tilt_left_negative_deg','estimated_book_width_mm','max_abs_j1_A','edge_refine_shift_perp_mm']):
  for r in current:
   x=num(r.get(k));y=num(r.get('commanded_delta_y_mm'))
   if x is None or y is None:continue
   ax.scatter(x,y,c='crimson' if r['book_id']==ISBN else 'steelblue',marker='x' if num(r.get('current_threshold_detected'))==1 else 'o',alpha=.7)
  ax.set_xlabel(k);ax.set_ylabel('Y command [mm]');ax.axhline(0,c='gray',lw=.5)
 axs[1,0].axvline(2.8,c='orange',ls='--');fig.suptitle('Red: target book; x: current event; retries are repeated observations');fig.tight_layout();fig.savefig(OUT/'graphs/correction_relations.png',dpi=160);plt.close(fig)
 csvwrite('current_all_attempts.csv',current)
 return stats

def main():
 rows,contexts=inventory();current=[]
 for r in csv.DictReader((RUN/'attempts.csv').open()):
  ident='current_'+r['trial_id']+'_A'+r['attempt_id'];current.append(extract(Path(r['original_capture_path']),r,RUN,ident))
 replayed=[]
 for p,r in contexts:
  ret=replay(p,r)
  if ret:replayed.append(ret)
 csvwrite('target_all_attempts.csv',rows);stats=plots(rows,current)
 write('analysis_summary.json',dict(target_unique_attempts=len(rows),current_target_attempts=sum(r['series_root']==str(RUN) for r in rows),replayed=len(replayed),max_replayed_line_error=max(r['r']['replayed_line_max_abs_error_px'] for r in replayed),all_replay_decisions_match=all(r['r']['replayed_accepted_matches'] for r in replayed),book_statistics=stats))
 print(json.dumps(read(OUT/'analysis_summary.json'),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
