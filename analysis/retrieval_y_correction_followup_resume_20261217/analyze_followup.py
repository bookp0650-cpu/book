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
PREV=ROOT/'analysis/retrieval_y_correction_diagnosis_20261217'
def csvread(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def classify(c,i,tol=.5):
 if c*i>=0:return 'D'
 if abs(c+i)<=tol:return 'B'
 return 'A' if c*(c+i)>0 else 'C'
rows=csvread(PREV/'current_all_attempts.csv');geo={(r['trial'],r['attempt']):r for r in csvread(PREV/'geometry_saved_values.csv')}
for r in rows:
 p=Path(r['capture_read_from']);a=read(p/'attempt_result.json');d=a['details'];g=geo[(r['trial_id'],r['attempt_id'])];dg=d['tcp_reaching_diagnostics'];off=dg['approach_offsets_mm'];total=off['right_translation_y_plus_roll'];rot=off['right_roll_y_component'];target=d['tcp_reaching_target']['xyz_mm'];dy=num(r['commanded_delta_y_mm'])
 r.update(shelf_y_initial_target_mm=target[1],reaching_translation_calibration_y_mm=total-rot,reaching_roll_calibration_y_mm=rot,reaching_total_calibration_y_mm=total,image_y_command_mm=dy,combined_calibration_y_mm=total+dy,calibration_class=classify(total,dy),after_tcp_minus_initial_target_y_mm=num(g['y_after_minus_initial_recognition_target_mm']),opposite=total*dy<0,attempt_program_success=r['program_status']=='success',current_event=num(r['current_threshold_detected'])==1)
 for tol in [.1,.5,1]:r[f'class_tolerance_{tol}_mm']=classify(total,dy,tol)
 after=(a.get('correction') or {}).get('pose_after_mm_rad')
 r['initial_recognition_target_xyz_mm']=target
 r['after_tcp_minus_initial_target_xyz_mm']=[after[k]-target[k] for k in range(3)] if after is not None else None
 r['mechanism_state']=read(RUN/'experiment_conditions.json')['conditions']['formal75_private']['gripper_opening']['backlash_compensation']['mechanism_state']
 r['image_move_executed']=r['correction_status']=='completed'
 r['executed_class']=classify(total,num(r['actual_delta_y_mm'])) if num(r['actual_delta_y_mm']) is not None else 'NO_MOVE' if r['correction_status']=='skipped_below_threshold' else None
csvwrite('all_51_attempts.csv',rows)
stats=[]
for label,ss in [('first_attempts',[r for r in rows if r['attempt_id']=='1']),('all_attempts',rows)]:
 for cls in 'ABCD':
  q=[r for r in ss if r['calibration_class']==cls]
  stats.append(dict(population=label,category=cls,n=len(q),current_events=sum(r['current_event'] for r in q),program_successes=sum(r['attempt_program_success'] for r in q),program_failures=sum(not r['attempt_program_success'] for r in q),unique_tasks=len({r['trial_id'] for r in q}),final_success_tasks=len({r['trial_id'] for r in q if num(r['trial_manual_success'])==1}),final_failure_tasks=len({r['trial_id'] for r in q if num(r['trial_manual_success'])==0})))
csvwrite('classification_statistics.csv',stats)
sens=[]
for tol in [.1,.5,1.]:
 for label,ss in [('first_attempts',[r for r in rows if r['attempt_id']=='1']),('all_attempts',rows)]:
  for cls in 'ABCD':
   q=[r for r in ss if classify(r['reaching_total_calibration_y_mm'],r['image_y_command_mm'],tol)==cls];sens.append(dict(tolerance_mm=tol,population=label,category=cls,n=len(q),current_events=sum(r['current_event'] for r in q),program_successes=sum(r['attempt_program_success'] for r in q)))
csvwrite('classification_tolerance_sensitivity.csv',sens)
# Observed-range matches are descriptive, selected without outcomes of hypothetical controls.
target=[r for r in rows if r['trial_id']=='044'];others=[r for r in rows if r['book_id']!=ISBN and r['attempt_program_success']];matches=[]
criteria=[('Y_command', 'image_y_command_mm',0.),('signed_book_tilt','book_tilt_left_negative_deg',0.),('shelf_Y','shelf_y_initial_target_mm',20.)]
for label,k,pad in criteria:
 lo=min(num(r[k]) for r in target)-pad;hi=max(num(r[k]) for r in target)+pad
 for r in others:
  if lo<=num(r[k])<=hi:matches.append(dict(criterion=label,lower=lo,upper=hi,trial=r['trial_id'],attempt=r['attempt_id'],book=r['book_title'],value=num(r[k]),tilt=num(r['book_tilt_left_negative_deg']),command=r['image_y_command_mm'],shelf_y=r['shelf_y_initial_target_mm']))
# Nearest controls by predeclared scales, one per book.
center={k:np.mean([num(r[k]) for r in target]) for k in ['image_y_command_mm','book_tilt_left_negative_deg','shelf_y_initial_target_mm']}
rank=sorted(others,key=lambda r:sum(((num(r[k])-center[k])/s)**2 for k,s in [('image_y_command_mm',1),('book_tilt_left_negative_deg',5),('shelf_y_initial_target_mm',50)]))
controls=[];seen=set()
for r in rank:
 if r['book_id'] not in seen:controls.append(r);seen.add(r['book_id'])
 if len(controls)==4:break
csvwrite('matched_successes_by_criterion.csv',matches);csvwrite('matched_successes_joint_nearest.csv',controls)
# Four edge fits. A is saved current rectangle line without seam; A_actual is actual seam-refined.
# B/C/D isolate fitting support and use same width-filtered rows in DISPLAY coordinates.
edges=[];fitcache={}
for r in rows:
 p=Path(r['capture_read_from']);m=read(p/'tracking/reference_error_mm.json');mask=cv2.flip(cv2.imread(str(p/'tracking/raw/99_final_mask.png'),0),-1);im=cv2.flip(cv2.imread(str(p/'tracking/raw/99_final_rgb.png')),-1)
 yy,xx=np.nonzero(mask);lo,hi=np.percentile(yy,[3,97]);v=[]
 for y in range(math.ceil(lo),math.floor(hi)+1):
  xs=np.flatnonzero(mask[y]);
  if len(xs)>=4:v.append([y,xs[0],xs[-1]])
 v=np.array(v);w=v[:,2]-v[:,1];median=np.median(w);v=v[abs(w-median)<=max(3,3*1.4826*np.median(abs(w-median)),.22*median)]
 u,tcpy=m['tcp_projection']['uv_display_px'];scale=185/m['camera_fx_px']/abs(math.cos(math.radians(num(r['reaching_roll_deg']))));corr=read(p/'attempt_result.json')['correction'];scale*=np.sign(corr['camera_plus_x_in_robot_y']);raw_a,raw_b=m['edge_refinement']['raw_line_x_of_y'];aa,ab=m['current_line_x_of_y'];cache={}
 for variant,miny in [('A',0),('B',0),('C',360),('D',480)]:
  z=v[v[:,0]>=miny]
  if len(z)<12:continue
  s,b=(raw_a,raw_b-raw_a*359.5) if variant=='A' else MOD._robust_line_slope(z[:,0],z[:,2]);u719=s*719+b;utcp=s*tcpy+b;dy=(u-utcp)/math.sqrt(1+s*s)*scale;res=z[:,2]-(s*z[:,0]+b)
  edge=np.array([[s*lo+b,lo],[s*hi+b,hi]],np.float64);sa,sb,inf=MOD._refine_display_book_edge(im,edge,max(480,lo),min(719,hi),MOD.TrackerConfig());y_seam=(u-(sa*(tcpy-359.5)+sb))/math.sqrt(1+sa*sa)*scale
  rec=dict(trial=r['trial_id'],attempt=r['attempt_id'],book_index=r['book_index'],book=r['book_title'],program_success=r['attempt_program_success'],current_event=r['current_event'],variant=variant,n_fit_rows=len(z),fit_min_y=min(z[:,0]),fit_max_y=max(z[:,0]),slope_dx_dy=s,angle_from_vertical_deg=math.degrees(math.atan(s)),x_at_image_bottom=u719,x_at_tcp_height=utcp,extrapolation_bottom_to_tcp_px=utcp-u719,y_fit_only_mm=dy,y_same_seam_rule_mm=y_seam,seam_rule_accepted=inf['accepted'],actual_current_y_mm=r['image_y_command_mm'],delta_vs_actual_mm=dy-r['image_y_command_mm'],delta_vs_A_fit_mm=dy-(u-(raw_a*(tcpy-359.5)+raw_b))/math.sqrt(1+raw_a*raw_a)*scale,fit_rmse_px=float(np.sqrt(np.mean(res**2))),fit_median_abs_residual_px=float(np.median(abs(res))),lower_third_rmse_px=float(np.sqrt(np.mean((v[v[:,0]>=480,2]-(s*v[v[:,0]>=480,0]+b))**2))))
  edges.append(rec);cache[variant]=(s,b)
 cache['A_actual']=(aa,ab-aa*359.5);fitcache[r['attempt_key']]=cache
csvwrite('edge_fit_variants_all51.csv',edges)
# Numerically verify actual raw baseline against recorded formula before interpretation.
assert max(abs(e['y_same_seam_rule_mm']-e['actual_current_y_mm']) for e in edges if e['variant']=='A')<1e-7
# Stage figures: raw vs traced mask, all saved stages, exact raw masks (no invented replay frames).
assets=[];stages=[];selected=[r for r in rows if r['book_id']==ISBN]+controls
for r in selected:
 p=Path(r['capture_read_from']);key=r['attempt_key'];panels=[];frames=[('recognition',p/'after_init_rgb.png',p/'selected_mask_refined.png')]+[(x.name.removesuffix('_rgb.png'),x,x.with_name(x.name.replace('_rgb.png','_mask.png'))) for x in sorted((p/'tracking/raw').glob('*_rgb.png'))]
 for label,fp,mp in frames:
  if not fp.exists() or not mp.exists():assets.append(dict(key=key,stage=label,rgb=str(fp),mask=str(mp),exists=False));continue
  im=cv2.flip(cv2.imread(str(fp)),-1);mask=cv2.flip(cv2.imread(str(mp),0),-1);overlay=im.copy();overlay[mask>0]=(overlay[mask>0]*.75+np.array([0,255,0])*.25).astype(np.uint8);contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(overlay,contours,-1,(0,255,0),1)
  ys,xs=np.nonzero(mask);cx=int(np.percentile(xs,80));x0=max(0,min(1080,cx-110));y0=0
  pair=cv2.hconcat([im,overlay]);cv2.putText(pair,key+' / '+label+' | RAW (left), MASK (right), display rotated 180 deg',(10,25),0,.65,(0,0,255),2)
  crop=cv2.hconcat([im[:,x0:x0+220],overlay[:,x0:x0+220]])
  cv2.imwrite(str(OUT/'images'/f'{key}_{label}_pair.jpg'),pair);cv2.imwrite(str(OUT/'images'/f'{key}_{label}_edge_crop.png'),crop)
  small=cv2.resize(pair,(1024,288));panels.append(small)
  assets.append(dict(key=key,stage=label,rgb=str(fp),mask=str(mp),exists=True,rgb_sha256=sha(fp),mask_sha256=sha(mp),crop_x0=x0,crop_x1=x0+220))
  meta=read(fp.with_name(label+'.json')) if label!='recognition' else {};zpath=fp.with_name(label+'.npz');n=None
  if zpath.exists():
   with np.load(zpath,allow_pickle=False) as z:n=len(z['target_points_xy'])
  stages.append(dict(key=key,stage=label,mask_area_pixels=len(xs),bbox=[int(min(xs)),int(min(ys)),int(max(xs)),int(max(ys))],target_points=n,status=meta.get('status'),target_inliers=meta.get('target_inliers')))
 cv2.imwrite(str(OUT/'images'/f'{key}_stage_contact.jpg'),cv2.vconcat(panels))
 im=cv2.flip(cv2.imread(str(p/'tracking/raw/99_final_rgb.png')),-1);canvas=np.full((930,1280,3),35,np.uint8);canvas[:720]=im;colors={'A':(255,160,0),'B':(255,0,255),'C':(0,220,220),'D':(255,255,0),'A_actual':(0,220,0)}
 for name,(s,b) in fitcache[key].items():
  cv2.line(canvas,(round(s*100+b),100),(round(s*719+b),719),colors[name],1,cv2.LINE_AA)
  for y in range(720,900,16):cv2.line(canvas,(round(s*y+b),y),(round(s*(y+7)+b),y+7),colors[name],1,cv2.LINE_AA)
  cv2.putText(canvas,f'{name} slope={s:+.5f}',(15,28+list(colors).index(name)*27),0,.65,colors[name],2)
 m=read(p/'tracking/reference_error_mm.json');u,v=m['tcp_projection']['uv_display_px'];cv2.circle(canvas,(round(u),round(v)),5,(0,0,255),-1);cv2.line(canvas,(0,720),(1279,720),(160,160,160));cv2.putText(canvas,'Below y=719: extrapolation only. No physical ground truth or after-correction RGB.',(10,917),0,.55,(255,255,255),1)
 cv2.imwrite(str(OUT/'images'/f'{key}_edge_variants.png'),canvas);cv2.imwrite(str(OUT/'images'/f'{key}_edge_variants_crop.png'),canvas[:,450:750])
csvwrite('image_inventory.csv',assets);csvwrite('stage_mask_features.csv',stages)
# Plots
fig,axs=plt.subplots(1,2,figsize=(13,5))
for r in rows:
 c='crimson' if r['book_id']==ISBN else 'steelblue';mark='x' if r['current_event'] else 'o';axs[0].scatter(r['reaching_total_calibration_y_mm'],r['image_y_command_mm'],c=c,marker=mark);axs[1].scatter(num(r['book_tilt_left_negative_deg']),r['image_y_command_mm'],c=c,marker=mark)
axs[0].plot([-5,5],[5,-5],'k--',label='exact cancellation');axs[0].set(xlabel='Reaching calibration Y [mm]',ylabel='Image correction Y [mm]');axs[0].legend();axs[1].set(xlabel='Book tilt, left negative [deg]',ylabel='Image correction Y [mm]');fig.suptitle('Red: English book; blue: others; x: current event; repeated attempts are not independent');fig.tight_layout();fig.savefig(OUT/'graphs/calibration_vs_image.png',dpi=160);plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(11,4))
for ax,pop in zip(axs,['first_attempts','all_attempts']):
 ss=[r for r in stats if r['population']==pop];xx=np.arange(4);ax.bar(xx,[r['program_successes'] for r in ss],label='Program success');ax.bar(xx,[r['program_failures'] for r in ss],bottom=[r['program_successes'] for r in ss],label='Current stop');ax.set_xticks(xx,list('ABCD'));ax.set_title(pop);ax.legend()
fig.tight_layout();fig.savefig(OUT/'graphs/classification_outcomes.png',dpi=160);plt.close(fig)
plotrs=[r for r in rows if r['book_id']==ISBN]+controls;fig,ax=plt.subplots(figsize=(13,5));xx=np.arange(len(plotrs))
for variant in 'ABCD':ax.plot(xx,[next(e['y_fit_only_mm'] for e in edges if (e['trial'],e['attempt'],e['variant'])==(r['trial_id'],r['attempt_id'],variant)) for r in plotrs],'o-',label=variant+' fit only')
ax.plot(xx,[r['image_y_command_mm'] for r in plotrs],'k--',label='A actual incl seam');ax.set_xticks(xx,[r['trial_id']+'A'+r['attempt_id'] for r in plotrs],rotation=45);ax.set_ylabel('Calculated Y [mm]');ax.set_title('Edge-model sensitivity: no physical ground truth');ax.legend();fig.tight_layout();fig.savefig(OUT/'graphs/edge_variants.png',dpi=160);plt.close(fig)
summary=dict(attempts=len(rows),first_attempts=sum(r['attempt_id']=='1' for r in rows),opposite=sum(r['opposite'] for r in rows),opposite_success=sum(r['opposite'] and r['attempt_program_success'] for r in rows),near_or_over_cancel_success=sum(r['calibration_class'] in 'BC' and r['attempt_program_success'] for r in rows),small_command_current=[r['trial_id']+'A'+r['attempt_id'] for r in rows if abs(r['image_y_command_mm'])<.5 and r['current_event']],matched_counts=dict(Counter(x['criterion'] for x in matches)),image_controls=[r['trial_id']+'A'+r['attempt_id'] for r in controls],classifications=stats,edge_fit_samples=len(edges),images=len(list((OUT/'images').glob('*'))))
write('analysis_summary.json',summary);print(json.dumps(summary,ensure_ascii=False,indent=2))
