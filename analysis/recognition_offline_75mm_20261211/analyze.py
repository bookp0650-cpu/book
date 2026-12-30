"""Aggregate all 100 fixed scenes, render comparisons; never run SAM/OCR here."""
from pathlib import Path
import csv,json,math,shutil,sys,importlib.util
import numpy as np
import cv2
from prepare import sha,OUT,ROOT,OLD
from evaluate import stats,csvwrite,write,read
T=0.6469755661501788

def loadcsv(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig')))
def num(x):return float(x) if x not in (None,'','None') else None
def boolean(x):return x is True or x=='True'
def optional(p):return read(p) if p.exists() else {}
def iou(a,b):return float(np.count_nonzero(a&b)/np.count_nonzero(a|b)) if np.any(a|b) else 0.
def stringify(v):return json.dumps(v,ensure_ascii=False)
def vec(v):return np.asarray(v,dtype=float)
def equal_mask(p,q):return p.exists() and q.exists() and np.array_equal(cv2.imread(str(p),0),cv2.imread(str(q),0))
def ply(p):
 lines=p.read_text().splitlines();return np.atleast_2d(np.loadtxt(lines[lines.index('end_header')+1:]))[:,:3]
def summary(rows):
 n=len(rows); get=lambda k:[num(r.get(k)) for r in rows]
 valid_iou=[num(r.get('iou')) for r in rows if boolean(r.get('mask_valid'))]
 correct=sum(boolean(r.get('correct_selection_by_raw_gt_iou_ge_0_5')) for r in rows)
 w=get('width_signed_error_mm');w=[x for x in w if x is not None]
 return dict(total_cases=n,completed_count=sum(boolean(r['recognition_completed']) for r in rows),
  identification_success_count=correct,identification_failure_count=n-correct,identification_success_rate=correct/n,
  identification_definition='GT-overlap corroborated selection: raw selected mask IoU with target GT >= 0.5; no independent semantic re-annotation',
  ocr_match_count=sum(boolean(r['ocr_match_established']) for r in rows),
  misidentified_case_ids=[r['case_id'] for r in rows if not boolean(r['correct_selection_by_raw_gt_iou_ge_0_5'])],
  geometry_failure_count=sum(not boolean(r.get('target_success')) or not boolean(r['width_valid']) for r in rows),
  recognition_failure_count=sum(not boolean(r['recognition_completed']) for r in rows),
  iou=stats(get('iou')),iou_valid_only=stats(valid_iou),mask_valid_count=len(valid_iou),missing_mask_policy='missing prediction IoU=0 in fixed-population statistics',
  iou_threshold=T,iou_threshold_count=sum((num(r['iou']) or 0)>=T for r in rows),iou_threshold_rate=sum((num(r['iou']) or 0)>=T for r in rows)/n,
  iou_ge_0_90_count=sum((num(r['iou']) or 0)>=.9 for r in rows),iou_ge_0_90_rate=sum((num(r['iou']) or 0)>=.9 for r in rows)/n,
  width_absolute_error_mm=stats(get('width_abs_error_mm')),width_signed_error_mm=stats(w),width_rmse_mm=math.sqrt(np.mean(np.square(w))) if w else None,
  inclination_signed_deg=stats(get('inclination_camera_xy_deg')),inclination_absolute_deg=stats([abs(x) if x is not None else None for x in get('inclination_camera_xy_deg')]),
  selected_height_minus_setting_mm=stats(get('selected_height_minus_setting_mm')),selected_height_absolute_deviation_mm=stats([abs(x) if x is not None else None for x in get('selected_height_minus_setting_mm')]),
  recognition_time_s=stats(get('recognition_total_s')),target_success_count=sum(boolean(r.get('target_success')) for r in rows),
  target_height_verified_count=sum(num(r.get('applied_target_height_m'))==.075 for r in rows),fallback_count=sum(boolean(r.get('target_fallback_used')) for r in rows))

def enrich(r,d):
 r=dict(r);c=optional(d/'sam3_refined_sam2_width_result.json');g=c.get('target_longitudinal',{})
 origin=g.get('origin_m');up=g.get('book_up_vector');bottom=g.get('bottom_longitudinal_m')
 setting=g.get('target_height_m');selected=g.get('selected_height_from_bottom_m')
 r.update(mask_valid=(d/'selected_mask_refined.png').exists(),selected_mask_index=c.get('selected_mask_index'),
  inclination_camera_xy_deg=g.get('book_tilt_camera_xy_deg'),applied_target_height_m=setting,
  target_success=bool(c.get('point_3d')) and bool(g),target_uv=stringify(c.get('target_uv')),
  bottom_reference_point_m=stringify((vec(origin)+float(bottom)*vec(up)).tolist() if origin and up and bottom is not None else None),
  bottom_longitudinal_m=bottom,bottom_origin_m=stringify(origin),book_up_vector=stringify(up),bottom_percentile=g.get('bottom_percentile'),
  selected_height_from_bottom_m=selected,selected_height_minus_setting_mm=(selected-setting)*1000 if selected is not None and setting is not None else None,
  candidate_tolerance_m=g.get('candidate_tolerance_m'),used_tolerance_m=g.get('used_tolerance_m'),candidate_count=g.get('candidate_count'),
  target_fallback_method=g.get('fallback_method'),target_fallback_used=g.get('fallback_method') not in (None,'none','primary_band'),
  fallback_tolerances_m='[0.005, 0.008]',nearest_max_distance_m=.012,
  iou_ge_threshold=num(r['iou'])>=T)
 return r,c,g

def render(d,before,after,gt):
 rgb=cv2.imread(str(d/'after_init_rgb.png'));pred=cv2.imread(str(d/'selected_mask_refined.png'),0)
 pred=pred>0 if pred is not None else np.zeros(gt.shape,bool)
 cv2.imwrite(str(d/'gt_mask.png'),gt.astype('uint8')*255)
 shutil.copy2(d/'after_init_rgb.png',d/'input_rgb.png')
 cv2.imwrite(str(d/'prediction_mask.png'),pred.astype('uint8')*255)
 overlay=rgb.copy();color=np.zeros_like(rgb)
 color[gt&pred]=(0,190,0);color[gt&~pred]=(0,0,255);color[pred&~gt]=(255,0,0)
 union=gt|pred;overlay[union]=(0.45*rgb[union]+0.55*color[union]).astype('uint8')
 cv2.rectangle(overlay,(0,0),(760,38),(0,0,0),-1)
 cv2.putText(overlay,'Green: intersection  Red: GT only  Blue: prediction only',(10,26),cv2.FONT_HERSHEY_SIMPLEX,.58,(255,255,255),1)
 cv2.imwrite(str(d/'gt_prediction_comparison.png'),overlay)
 for src,dst in [('selected_mask_refined_overlay.png','recognition_result.png'),('sam2_width_debug/sam2_width_measurement_overlay.png','width_estimation.png')]:
  if (d/src).exists():shutil.copy2(d/src,d/dst)
 overlay=rgb.copy()
 for c,label,col in [(before,'90 mm',(0,180,255)),(after,'75 mm',(255,255,0))]:
  uv=c.get('target_uv')
  if uv:
   uv=tuple(map(int,uv));cv2.circle(overlay,uv,8,col,2);cv2.drawMarker(overlay,uv,col,cv2.MARKER_CROSS,15,2)
   label_xy=(uv[0]+16,uv[1]+(28 if label=='90 mm' else -14))
   cv2.putText(overlay,label,label_xy,cv2.FONT_HERSHEY_SIMPLEX,.65,(0,0,0),4)
   cv2.putText(overlay,label,label_xy,cv2.FONT_HERSHEY_SIMPLEX,.65,col,2)
 cv2.rectangle(overlay,(0,0),(640,50),(0,0,0),-1)
 cv2.putText(overlay,f'{d.name}  Orange: 90 mm',(12,31),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,180,255),2)
 cv2.putText(overlay,'Cyan: 75 mm',(330,31),cv2.FONT_HERSHEY_SIMPLEX,.7,(255,255,0),2)
 cv2.imwrite(str(OUT/'target_comparisons'/f'{d.name}.png'),overlay)
 target=rgb.copy()
 if after.get('target_uv'):cv2.drawMarker(target,tuple(after['target_uv']),(255,255,0),cv2.MARKER_CROSS,25,2)
 cv2.imwrite(str(d/'target_point_75mm.png'),target)
 return overlay

def main():
 rows=loadcsv(OUT/'full/recognition_results.csv');prior=loadcsv(OLD/'recognition_results.csv')
 assert [r['case_id'] for r in rows]==[f'{i:04d}' for i in range(1,101)]
 assert [r['case_id'] for r in prior]==[r['case_id'] for r in rows]
 # Load the pure target-selection function for saved-cloud causal controls only.
 path=ROOT/'detection/pro_handbook/sam_py_demo/modules/grip_point.py'
 spec=importlib.util.spec_from_file_location('target_selection_control',path);gp=importlib.util.module_from_spec(spec);spec.loader.exec_module(gp)
 (OUT/'target_comparisons').mkdir(exist_ok=False)
 new=[];old=[];comparisons=[];targets=[];inclinations=[];controls=[];images=[]
 colors={}
 for line in (ROOT/'captures/thesis/ret/thesis_ret/labelmap.txt').read_text().splitlines():
  if line.startswith('book spine:'):colors['gt']=tuple(map(int,line.split(':')[1].split(',')))
 for r,o in zip(rows,prior):
  cid=r['case_id'];d=OUT/'full'/cid;od=OLD/'full'/cid
  r,c,g=enrich(r,d);o,oc,og=enrich(o,od)
  assert r['target_title']==o['target_title'] and num(r['gt_width_mm'])==num(o['gt_width_mm'])
  gtrgb=cv2.cvtColor(cv2.imread(str(ROOT/f'captures/thesis/ret/thesis_ret/SegmentationClass/{cid}_rgb.png')),cv2.COLOR_BGR2RGB)
  gt=np.all(gtrgb==colors['gt'],axis=2)
  mask=cv2.imread(str(d/'selected_mask_refined.png'),0)
  calculated=iou(mask>0,gt) if mask is not None else 0.
  assert abs(calculated-num(r['iou']))<1e-12
  oldmask=cv2.imread(str(od/'selected_mask_refined.png'),0)
  assert abs(iou(oldmask>0,gt)-num(o['iou']))<1e-12
  raw=cv2.imread(str(d/'original_prediction_mask.png'),0)
  assert boolean(r['correct_selection_by_raw_gt_iou_ge_0_5'])==(iou(raw>0,gt)>=.5 if raw is not None else False)
  same_sam_masks=False
  if (d/'sam3_service_masks.npz').exists():
   with np.load(d/'sam3_service_masks.npz') as aa,np.load(od/'sam3_service_masks.npz') as bb:
    same_sam_masks=np.array_equal(aa['masks'],bb['masks'])
  new.append(r);old.append(o)
  comparisons.append(dict(case_id=cid,target_title=r['target_title'],selected_mask_index_90mm=oc.get('selected_mask_index'),selected_mask_index_75mm=c.get('selected_mask_index'),
   same_selected_raw_mask=equal_mask(d/'original_prediction_mask.png',od/'original_prediction_mask.png'),same_prediction_mask=equal_mask(d/'selected_mask_refined.png',od/'selected_mask_refined.png'),
   same_sam_candidate_masks=same_sam_masks,same_ocr_text=r['selected_ocr_text']==o['selected_ocr_text'],iou_90mm=num(o['iou']),iou_75mm=num(r['iou']),iou_delta=num(r['iou'])-num(o['iou']),
   width_90mm=num(o['pred_width_mm']),width_75mm=num(r['pred_width_mm']),width_delta_mm=num(r['pred_width_mm'])-num(o['pred_width_mm']) if num(r['pred_width_mm']) is not None and num(o['pred_width_mm']) is not None else None,
   inclination_90mm_deg=o['inclination_camera_xy_deg'],inclination_75mm_deg=r['inclination_camera_xy_deg'],inclination_delta_deg=r['inclination_camera_xy_deg']-o['inclination_camera_xy_deg'] if g and og else None,
   same_pca_cloud=(d/'pointcloud_sent_to_pca.ply').exists() and sha(d/'pointcloud_sent_to_pca.ply')==sha(od/'pointcloud_sent_to_pca.ply'),
   recognition_time_90mm_s=num(o['recognition_total_s']),recognition_time_75mm_s=num(r['recognition_total_s']),recognition_time_delta_s=num(r['recognition_total_s'])-num(o['recognition_total_s'])))
  tr=dict(case_id=cid,setting_90mm_m=.09,setting_75mm_m=.075,target_90mm_m=stringify(oc.get('point_3d')),target_75mm_m=stringify(c.get('point_3d')),uv_90mm=stringify(oc.get('target_uv')),uv_75mm=stringify(c.get('target_uv')),selected_height_90mm_m=og.get('selected_height_from_bottom_m'),selected_height_75mm_m=g.get('selected_height_from_bottom_m'))
  if g and og:
   delta=(vec(c['point_3d'])-vec(oc['point_3d']))*1000
   tr.update(delta_xyz_mm=stringify(delta.tolist()),displacement_3d_mm=float(np.linalg.norm(delta)),longitudinal_displacement_on_90mm_axis_mm=float(delta@vec(og['book_up_vector'])),
    selected_height_delta_mm=(g['selected_height_from_bottom_m']-og['selected_height_from_bottom_m'])*1000,
    bottom_reference_shift_mm=float(np.linalg.norm(vec(json.loads(r['bottom_reference_point_m']))-vec(json.loads(o['bottom_reference_point_m'])))*1000),
    pixel_displacement=float(np.linalg.norm(vec(c['target_uv'])-vec(oc['target_uv']))))
   # Hold each saved cloud and PCA direction fixed, change only target height.
   cloud=ply(d/'pointcloud_sent_to_pca.ply');a=gp.find_target_point_longitudinal(cloud,g['pc1_raw'],target_height_m=.075);b=gp.find_target_point_longitudinal(cloud,g['pc1_raw'],target_height_m=.09)
   if a['ok'] and b['ok']:
    controls.append(dict(case_id=cid,control='new_saved_cloud_fixed_axes',height_only_displacement_mm=float(np.linalg.norm(a['target_m']-b['target_m'])*1000),
      saved75_vs_replayed75_mm=float(np.linalg.norm(vec(c['point_3d'])-a['target_m'])*1000),
      rerun90_vs_baseline90_mm=float(np.linalg.norm(b['target_m']-vec(oc['point_3d']))*1000),
      height_only_longitudinal_mm=float((a['target_m']-b['target_m'])@vec(g['book_up_vector'])*1000)))
  targets.append(tr)
  inclinations.append(dict(case_id=cid,inclination_camera_xy_deg=r['inclination_camera_xy_deg'],absolute_inclination_deg=abs(r['inclination_camera_xy_deg']) if g else None,roll_rad=r['roll_rad'],definition='Estimated PCA longitudinal direction atan2(up_x,up_y); not measured ground truth'))
  images.append(render(d,oc,c,gt))
  print('Aggregated',cid,flush=True)
 csvwrite(OUT/'recognition_results.csv',new);csvwrite(OUT/'comparison_90mm_75mm.csv',comparisons);csvwrite(OUT/'target_point_comparison.csv',targets);csvwrite(OUT/'book_inclination.csv',inclinations);csvwrite(OUT/'same_cloud_height_controls.csv',controls)
 current=summary(new);baseline=summary(old)
 current['baseline_90mm']=baseline
 current['comparison']=dict(same_sam_candidate_masks_count=sum(r['same_sam_candidate_masks'] for r in comparisons),same_raw_mask_count=sum(r['same_selected_raw_mask'] for r in comparisons),same_prediction_mask_count=sum(r['same_prediction_mask'] for r in comparisons),same_ocr_text_count=sum(r['same_ocr_text'] for r in comparisons),same_pca_cloud_count=sum(r['same_pca_cloud'] for r in comparisons),
  iou_change_count=sum(abs(r['iou_delta'])>1e-12 for r in comparisons),width_change_count=sum(abs(r['width_delta_mm'] or 0)>1e-9 for r in comparisons),inclination_change_count=sum(abs(r['inclination_delta_deg'] or 0)>1e-9 for r in comparisons),
  target_displacement_3d_mm=stats(r.get('displacement_3d_mm') for r in targets),target_longitudinal_displacement_mm=stats(r.get('longitudinal_displacement_on_90mm_axis_mm') for r in targets),selected_height_delta_mm=stats(r.get('selected_height_delta_mm') for r in targets),
  same_cloud_height_only_displacement_mm=stats(r['height_only_displacement_mm'] for r in controls),same_cloud_75_replay_deviation_mm=stats(r['saved75_vs_replayed75_mm'] for r in controls),rerun90_vs_baseline90_mm=stats(r['rerun90_vs_baseline90_mm'] for r in controls))
 write(OUT/'recognition_summary.json',current)
 # All-scene overview plus representative cases selected by a fixed descriptive rule.
 def sheet(ids,name,columns=4):
  tiles=[]
  for i in ids:
   tile=cv2.resize(images[i],(480,270));tiles.append(tile)
  canvas=np.full((math.ceil(len(tiles)/columns)*270,columns*480,3),32,np.uint8)
  for j,t in enumerate(tiles):canvas[(j//columns)*270:(j//columns+1)*270,(j%columns)*480:(j%columns+1)*480]=t
  cv2.imwrite(str(OUT/name),canvas)
 sheet(list(range(100)),'contact_sheet_all_100.jpg',10)
 order=sorted(range(100),key=lambda i:targets[i].get('displacement_3d_mm',0));io=sorted(range(100),key=lambda i:float(new[i]['iou']))
 ids=list(dict.fromkeys([0,36,99,order[0],order[49],order[-1],io[0],io[-1]]))
 sheet(ids,'contact_sheet_representative.jpg')
 write(OUT/'representative_cases.json',dict(case_ids=[new[i]['case_id'] for i in ids],selection='0001/0037/0100; min/median/max 3D displacement; min/max IoU; duplicates omitted'))
 write_tables(current)
 print(json.dumps(current,ensure_ascii=False,indent=2))

def write_tables(s):
 b=s['baseline_90mm']
 specs=[('評価シーン数','',lambda x:x['total_cases'],0),('書籍名OCR照合成立率','%',lambda x:x['ocr_match_count']/x['total_cases']*100,1),('平均IoU','',lambda x:x['iou']['mean'],4),('最小IoU','',lambda x:x['iou']['min'],4),('IoU中央値','',lambda x:x['iou']['median'],4),('最大IoU','',lambda x:x['iou']['max'],4),('IoU母標準偏差','',lambda x:x['iou']['population_sd'],4),('幅MAE','mm',lambda x:x['width_absolute_error_mm']['mean'],2),('幅最大絶対誤差','mm',lambda x:x['width_absolute_error_mm']['max'],2),('幅絶対誤差母標準偏差','mm',lambda x:x['width_absolute_error_mm']['population_sd'],2),('幅符号付き誤差平均（Bias）','mm',lambda x:x['width_signed_error_mm']['mean'],2),('IoU閾値','',lambda x:x['iou_threshold'],3),('IoU閾値到達率','%',lambda x:x['iou_threshold_rate']*100,1),('平均認識時間','s',lambda x:x['recognition_time_s']['mean'],3)]
 md=['# Table V更新用（75 mm、100シーン）','','| 評価項目 | 75 mm | 単位 |','|---|---:|---|']
 tex=['% 75 mm; 100 fixed scenes; population SD; full-precision IoU threshold',r'\begin{tabular}{lr}',r'\hline',r'Metric & Value \\',r'\hline']
 labels=['Scenes','Title match rate','Mean IoU','Minimum IoU','Median IoU','Maximum IoU','IoU standard deviation','Width MAE (mm)','Maximum width error (mm)','Width absolute-error SD (mm)','Width bias (mm)','IoU threshold','IoU threshold attainment rate','Mean recognition time (s)']
 for (name,unit,f,digits),label in zip(specs,labels):
  val=f(s);formatted=f'{val:.{digits}f}' if val is not None else 'N/A';md.append(f'| {name} | {formatted} | {unit} |');tex.append(label+' & '+formatted+(r'\%' if unit=='%' else '')+r' \\')
 md.extend(['','書籍同定は対象GTと選択生マスクIoU≥0.5による照合。独立した書籍IDの意味的再注釈ではない。閾値は0.6469755661501788。IoU閾値到達率は実機出庫成功率ではない。'])
 tex.extend([r'\hline',r'\end{tabular}'])
 (OUT/'paper_table.md').write_text('\n'.join(md)+'\n');(OUT/'paper_table.tex').write_text('\n'.join(tex)+'\n')
 compare=['| 評価項目 | 90 mm | 75 mm | 差分（75−90） |','|---|---:|---:|---:|']
 for name,unit,f,_ in [('書籍同定成功率（GT重なり確認）','%',lambda x:x['identification_success_rate']*100,1)]+specs+[('IoU 0.90以上','%',lambda x:x['iou_ge_0_90_rate']*100,1)]:
  a=f(b);v=f(s);compare.append(f'| {name} {unit} | {a:.9f} | {v:.9f} | {v-a:+.9f} |')
 (OUT/'comparison_table.md').write_text('\n'.join(compare)+'\n')
if __name__=='__main__':main()
