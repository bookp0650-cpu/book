from analyze import *
# Snapshot and input identities, frame point evolution, current timing and limits of boundary fits.
frame_rows=[];edge_rows=[];current_rows=[];selection=[]
for r in csv.DictReader((OUT/'target_all_attempts.csv').open(encoding='utf-8-sig')):
 p=Path(r['capture_read_from']);key=r['attempt_key'];raw=p/'tracking/raw';summary=read(p/'tracking/tracking_summary.json');rec=read(p/'sam3_refined_sam2_width_result.json')
 with np.load(p/'sam3_service_masks.npz',allow_pickle=False) as masks:
  selected=masks['masks'][summary['selection']['mask_index']]>0
 actual=cv2.imread(str(p/'selected_mask_refined.png'),0)>0
 selection.append(dict(pixel_equal=bool(np.array_equal(selected,actual)),attempt_key=key,recognition_selected_index=rec.get('selected_mask_index'),tracking_selected_index=summary.get('selection',{}).get('mask_index'),recognition_raw_refined_equal=rec.get('raw_and_refined_mask_equal'),selection=summary.get('selection')))
 for fp in sorted(raw.glob('*_rgb.png')):
  name=fp.name.removesuffix('_rgb.png');meta=read(raw/(name+'.json'));data=dict(attempt_key=key,frame=name,status=meta.get('status'),target_inliers=meta.get('target_inliers'),background_inliers=meta.get('background_inliers'),mtime_save_only=fp.stat().st_mtime)
  if (raw/(name+'.npz')).exists():
   with np.load(raw/(name+'.npz'),allow_pickle=False) as z:data.update(target_points=len(z['target_points_xy']),background_points=len(z['background_points_xy']))
  frame_rows.append(data)
 mask=cv2.flip(cv2.imread(str(raw/'99_final_mask.png'),0),-1);ys,xs=np.nonzero(mask);lo,hi=np.percentile(ys,[3,97]);v=[]
 for y in range(math.ceil(lo),math.floor(hi)+1):
  xx=np.flatnonzero(mask[y]);
  if len(xx)>=4:v.append([y,xx[0],xx[-1]])
 v=np.array(v);width=v[:,2]-v[:,1];med=np.median(width);mad=np.median(abs(width-med));v=v[abs(width-med)<=max(3,3*1.4826*mad,med*.22)]
 al,bl=MOD._robust_line_slope(v[:,0],v[:,1]);ar,br=MOD._robust_line_slope(v[:,0],v[:,2]);m=read(p/'tracking/reference_error_mm.json');u,y=m['tcp_projection']['uv_display_px'];s,b=m['edge_refinement']['raw_line_x_of_y'];scale=185/m['camera_fx_px'];roll=num(r['reaching_roll_deg']);right_y=(u-ar*y-br)/math.sqrt(1+ar*ar)*scale/abs(math.cos(math.radians(roll)))
 edge_rows.append(dict(attempt_key=key,left_mask_slope=al,right_mask_slope=ar,average_used_slope=s,right_only_y_mm=right_y,current_B_y_mm=num(r['y_B_mm']),right_vs_B_at_TCP_px=(ar*y+br)-(s*(y-359.5)+b),B_x_at_y480=s*(480-359.5)+b,A_x_at_y480=m['current_line_x_of_y'][0]*(480-359.5)+m['current_line_x_of_y'][1],B_x_at_TCP=s*(y-359.5)+b,A_x_at_TCP=m['current_line_x_of_y'][0]*(y-359.5)+m['current_line_x_of_y'][1],slope_error_1deg_over_114_707px_mm=114.707*math.tan(math.radians(1))*scale))
 ins=read(p/'experiment_insert_diagnostics.json');samples=ins.get('joint_samples',[]);threshold=ins.get('j1_threshold_A',2.8)
 for x in samples:current_rows.append(dict(attempt_key=key,elapsed_s=x['elapsed_s'],j1_A=x['currents_A'][0],abs_j1_A=abs(x['currents_A'][0]),above_2_8=abs(x['currents_A'][0])>2.8))
 current=[x for x in current_rows if x['attempt_key']==key];ex=[x for x in current if x['above_2_8']]
 if current:edge_rows[-1].update(first_current_exceed_elapsed_s=ex[0]['elapsed_s'] if ex else None,current_max_elapsed_s=max(current,key=lambda x:x['abs_j1_A'])['elapsed_s'],current_duration_s=current[-1]['elapsed_s'])
csvwrite('target_frame_history.csv',frame_rows);csvwrite('edge_slope_and_current_timing.csv',edge_rows);csvwrite('target_insertion_current_samples.csv',current_rows);csvwrite('recognition_tracking_selection.csv',selection)
fig,axs=plt.subplots(3,5,figsize=(17,9))
for ax,key in zip(axs.flat,[r['attempt_key'] for r in selection]):
 ss=[r for r in current_rows if r['attempt_key']==key];ax.plot([r['elapsed_s'] for r in ss],[r['abs_j1_A'] for r in ss]);ax.axhline(2.8,color='red',ls='--');ax.set_title(('90_' if '90mm' in key else '75_')+key[-6:]);ax.set_ylim(0,6);ax.set_xlabel('Insertion monitor elapsed [s]');ax.set_ylabel('|J1| [A]')
fig.tight_layout();fig.savefig(OUT/'graphs/target_current_timelines.png',dpi=150);plt.close(fig)
# Correlation is descriptive and confounded by book/angle/sequence, not causal evidence.
rs=list(csv.DictReader((OUT/'current_all_attempts.csv').open(encoding='utf-8-sig')));corr=[]
for group,ss in [('all_attempts',rs),('first_attempts',[r for r in rs if r['attempt_id']=='1'])]:
 for k in ['book_tilt_left_negative_deg','estimated_book_width_mm','width_error_mm','max_abs_j1_A','current_threshold_detected','trial_retry_count']:
  pairs=[(num(r['commanded_delta_y_mm']),num(r.get(k))) for r in ss];pairs=[(abs(a),b) for a,b in pairs if a is not None and b is not None];v=np.array(pairs)
  corr.append(dict(group=group,x='abs_commanded_y_mm',y=k,n=len(v),pearson_r=float(np.corrcoef(v.T)[0,1]) if len(v)>1 and np.std(v[:,1]) else None))
csvwrite('descriptive_correlations.csv',corr)
# All 20 planned books included even though only first 9 have observations.
stats=list(csv.DictReader((OUT/'book_statistics.csv').open(encoding='utf-8-sig')));books=read(RUN/'experiment.json')['books']
for i,b in enumerate(books,1):
 if not any(int(x['book_index'])==i for x in stats):stats.append(dict(book_index=i,book_title=b['book_name'],attempts=0,tasks=0))
csvwrite('book_statistics_all20.csv',stats)
# Full local saved-source inventory: active runtime reference via two explicit read-only overlays.
inv=[]
for p in (SNAP).rglob('*'):
 if not p.is_file():continue
 rel=p.relative_to(SNAP);host=ROOT/rel;active=host
 if str(rel) in ['Dynamixel_win_pro_hand_book/config/Dynamixel_config.yaml','detection/pro_handbook/sam_py_demo/Storage_SAM3_image_merge.py']:active=Path(str(RUN)+'_runtime/frozen')/p.name
 inv.append(dict(relative_path=str(rel),snapshot_sha256=sha(p),runtime_reference=str(active),runtime_sha256=sha(active) if active.exists() else None,equal=sha(p)==sha(active) if active.exists() else False))
csvwrite('extended_source_snapshot_check.csv',inv)
write('supplement_summary.json',dict(local_sources=len(inv),equal=sum(r['equal'] for r in inv),target_frames=len(frame_rows),current_samples=len(current_rows),mask_selection_matches=all(x['recognition_selected_index']-1==x['tracking_selected_index'] and x['pixel_equal'] for x in selection),all_target_final_tracking=all(r['status']=='TRACKING' for r in frame_rows if r['frame']=='99_final'),reference_height_m_by_series={str(p.parent):read(p).get('conditions',{}).get('target_height_m') for p in [RUN/'experiment_conditions.json',TH/'manip_100test/experiment_conditions.json']}))
