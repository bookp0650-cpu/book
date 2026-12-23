"""Reproducible saved-data analysis. No hardware imports, no changes outside output/tmp."""
from pathlib import Path
import os,sys,json,csv,math,hashlib,ast,statistics,collections
R=Path(__file__).resolve().parents[2];O=Path(__file__).resolve().parent
D=R/'captures/thesis/manip_100test_75mm_formal_20261216';B=R/'captures/thesis/manip_100test_75mm_formal_20261216_backups/discontinued_20261216_014510'
S=B/'source_snapshot/captures/thesis/manip_100test/script/formal75';C=R/'Dynamixel_win_pro_hand_book/calibration_results'
sys.dont_write_bytecode=True;os.environ['MPLCONFIGDIR']='/tmp/formal75_opening_mpl';os.environ['MPLBACKEND']='Agg'
def allowed(p):return Path(os.fsdecode(p)).resolve().is_relative_to(O) or Path(os.fsdecode(p)).resolve().is_relative_to('/tmp')
def audit(event,args):
 if event=='import' and args[0].split('.')[0] in ('xarm','pyrealsense2','dynamixel_sdk','rclpy','paddle','torch'):raise RuntimeError('No hardware/model import')
 if event in ('socket.connect','socket.bind'):raise RuntimeError('No network')
 if event=='open' and isinstance(args[0],(str,bytes)):
  if str(args[0]).startswith(('/dev/tty','/dev/book','/dev/video','/dev/bus/usb')):raise RuntimeError('No device access')
  if (args[2] or 0)&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND) and not allowed(args[0]):raise RuntimeError('Write forbidden '+str(args[0]))
 if event in ('os.mkdir','os.remove','os.rmdir','os.chmod','os.chown','os.utime') and isinstance(args[0],(str,bytes)) and not allowed(args[0]):raise RuntimeError('Mutation forbidden')
 if event in ('os.rename','os.link','os.symlink') and any(isinstance(p,(str,bytes)) and not allowed(p) for p in args[:2]):raise RuntimeError('Mutation forbidden')
sys.addaudithook(audit)
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
(O/'graphs').mkdir(exist_ok=True);(O/'images').mkdir(exist_ok=True)
def read(p):return json.loads(p.read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def dump(name,v):(O/name).write_text(json.dumps(v,ensure_ascii=False,indent=2))
def csvout(name,rows):
 if not rows:return
 fields=list(dict.fromkeys(k for row in rows for k in row))
 with (O/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def inventory(root):return {str(p.relative_to(root)):{'size':p.stat().st_size,'sha256':sha(p)} for p in sorted(root.rglob('*')) if p.is_file()}
# All source and backup data are read-only; verify against the archival manifest.
manifest=read(B/'backup_manifest.json');before=inventory(D);backup_before=inventory(B)
assert before==manifest['experiment']['files']
assert inventory(B/'experiment')==before
sources=manifest['source_snapshot']['files'];assert all(sha(B/'source_snapshot'/p)==v['sha256'] for p,v in sources.items())
current_source_before={p:sha(R/p) for p in sources};assert all(current_source_before[p]==v['sha256'] for p,v in sources.items())
historical_before=inventory(C)
frozen=read(B/'experiment/experiment_conditions.json')['conditions'];master={str(x.get('ISBN_number',x.get('book_id'))):x for x in frozen['plan']['books']}
# Execute only four pure expressions AST-extracted from the archived formal opening code.
tree=ast.parse((S/'experiment_opening.py').read_text());names=['calibrated','asin_value','d_step','goal'];exprs={}
for n in ast.walk(tree):
 if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name) and n.targets[0].id in names:exprs[n.targets[0].id]=compile(ast.Expression(n.value),'<archived pure expression>','eval')
assert set(exprs)==set(names)
def inverse_current(p,ref,c):return 80*(math.sin((p-ref-c['backlash'])/(c['gear_ratio']*c['rad_to_step']))+c['theta_zero'])-20

def st(values):
 v=[float(x) for x in values if x is not None];return dict(n=len(v),mean=statistics.mean(v),min=min(v),max=max(v),std_population=statistics.pstdev(v),range=max(v)-min(v)) if v else {'n':0}
rows=[];all_samples=[];current_samples=[];records=[];checks=[]
for gp in sorted((D/'trials').glob('*/result.json')):
 g=read(gp)
 for a in g['attempts']:
  ar=a['row'];dt=a['details'];raw=Path(ar['original_capture_path']);op=read(raw/'gripper_opening.json');c=op['configuration'];rec=read(raw/'offline_recognition_result.json');key=f"{g['trial_id']}-A{ar['attempt']}";start=op['position_before_command'];goal=op['target_position'];final=op['final_position'];w=op['requested_width_mm'];width_ref=float(master[str(g['book_id'])]['book_width'])
  env=dict(math=math,config=c,width=w,initial=start)
  for name in names:env[name]=eval(exprs[name],{'__builtins__':{'float':float,'int':int,'min':min,'max':max}},env)
  model=(w-c['calib_b'])/c['calib_a'];delta=int(c['gear_ratio']*math.asin((model+20)/80-c['theta_zero'])*c['rad_to_step']+c['backlash']);fixed=max(c['close'],min(c['close']+delta,c['full_open']))
  older_same_model=c['close']+int(c['gear_ratio']*(math.asin((model+20)/80)-c['theta_zero'])*c['rad_to_step']+c['backlash'])
  old_wc=c['calib_a']*w+c['calib_b'];old_goal=max(c['close'],min(c['close']+int(c['gear_ratio']*(math.asin(max(-1.,min(1.,(old_wc+20)/80)))-c['theta_zero'])*c['rad_to_step']+c['backlash']),c['full_open']))
  closed_model=inverse_current(goal,c['close'],c);fixed_model=inverse_current(fixed,c['close'],c)
  joint=dt['insert_diagnostics']['joint_samples'];cross=next((j for j in joint if abs(j['currents_A'][0])>2.8),None)
  grasp=dt.get('grasp_result');success=ar['program_status']=='success';retry_in=dt.get('retry_capture_return',{}).get('retry_reason')
  next_retry=ar['program_status'] if ar['attempt']<len(g['attempts']) else None
  row=dict(trial_id=g['trial_id'],attempt=ar['attempt'],book_title=g['book_title'],book_id=g['book_id'],master_book_width_mm=width_ref,master_width_provenance='frozen master registration; independent measurement/date not present',estimated_book_width_mm=ar['estimated_book_width_mm'],estimated_minus_master_mm=ar['estimated_book_width_mm']-width_ref,requested_opening_mm=w,calibrated_model_input_mm=op['calibrated_width_mm'],pre_position_counts=start,pre_minus_close_counts=start-c['close'],computed_increment_counts=delta,commanded_increment_counts=op['commanded_delta_counts'],sent_target_counts=goal,final_position_counts=final,final_minus_target_counts=final-goal,opening_time_s=op['opening_time_s'],final_velocity_raw=op['final_velocity'],grasp_end_position_counts=grasp.get('position') if grasp else None,estimated_book_roll_deg=ar['estimated_book_roll_deg'],axis_angle_mod180_deg=ar['estimated_book_roll_deg']%180,axis_tilt_from_vertical_deg=(ar['estimated_book_roll_deg']%180)-90,reaching_adjusted_roll_deg=a['correction']['reaching_adjusted_roll_deg'],commanded_y_correction_mm=ar['commanded_delta_y_mm'],actual_y_correction_mm=ar['actual_delta_y_mm'],max_j1_abs_A=max(abs(j['currents_A'][0]) for j in joint),first_over_2p8_elapsed_s=cross['elapsed_s'] if cross else None,first_over_2p8_A=abs(cross['currents_A'][0]) if cross else None,current_monitor_duration_s=joint[-1]['elapsed_s'],retry_reason_entering_attempt=retry_in,retry_reason_for_next_attempt=next_retry,attempt_program_status=ar['program_status'],task_manual_success=g['result']['manual_success'],task_failure_reason=g['result']['failure_reason'],opening_success=op['success'],command_count=op['command_count'],clipped=goal!=start+delta,recomputed_target_counts=env['goal'],target_formula_error_counts=goal-env['goal'],fixed_close_target_counts=fixed,target_minus_fixed_close_counts=goal-fixed,theory_model_width_at_final_relative_start_mm=inverse_current(final,start,c),theory_model_width_at_goal_relative_close_mm=closed_model,theory_model_width_at_fixed_close_goal_mm=fixed_model,theory_model_width_start_shift_mm=closed_model-fixed_model,theory_affine_width_start_shift_mm=c['calib_a']*(closed_model-fixed_model),theory_affine_width_at_final_relative_close_mm=c['calib_a']*inverse_current(final,c['close'],c)+c['calib_b'],theory_affine_motor_tracking_error_mm=c['calib_a']*(inverse_current(final,c['close'],c)-inverse_current(goal,c['close'],c)),same_width_outer_theta_goal_counts=older_same_model,inside_vs_outside_theta_counts=fixed-older_same_model,ver2_with_current_yaml_target_counts=old_goal,physical_measured_jaw_gap_mm=None,physical_gap_reason='not recorded; do not replace with motor-derived model',raw_capture_path=str(raw.relative_to(R)),evidence_journal=str(gp.relative_to(R)))
  assert goal==start+delta==env['goal'] and abs(model-op['calibrated_width_mm'])<1e-12
  assert abs(ar['estimated_book_width_mm']-w)<1e-12 and abs(rec['pred_book_width_mm']-w)<1e-9
  assert op==dt['gripper_opening']['evidence'] and sha(raw/'gripper_opening.json')==sha(Path(ar['capture_path'])/'gripper_opening.json')
  assert op['command_count']==1 and all(abs(s['position']-goal)<150 and abs(s['velocity'])<20 for s in op['samples'][-3:])
  assert row['max_j1_abs_A']==dt['insert_result']['max_j1_current_abs']
  checks.append({'trial_attempt':key,'formula_exact':True,'clipped':row['clipped'],'command_count':op['command_count'],'stable_samples':[x['stable_samples'] for x in op['samples'][-3:]],'physical_gap_available':False})
  for sample in op['samples']:all_samples.append(dict(trial_id=g['trial_id'],attempt=ar['attempt'],attempt_program_status=ar['program_status'],target_counts=goal,**sample))
  for j in joint:current_samples.append(dict(trial_id=g['trial_id'],attempt=ar['attempt'],attempt_program_status=ar['program_status'],elapsed_s=j['elapsed_s'],**{f'J{i+1}_A':v for i,v in enumerate(j['currents_A'])}))
  rows.append(row);records.append((row,op,joint,raw))
assert len(rows)==18
csvout('all_18_attempts.csv',rows);csvout('opening_samples.csv',all_samples);csvout('joint_current_samples.csv',current_samples)
keys=['estimated_minus_master_mm','requested_opening_mm','calibrated_model_input_mm','pre_position_counts','pre_minus_close_counts','sent_target_counts','final_position_counts','final_minus_target_counts','opening_time_s','estimated_book_roll_deg','axis_tilt_from_vertical_deg','commanded_y_correction_mm','max_j1_abs_A','first_over_2p8_elapsed_s','theory_model_width_start_shift_mm','theory_affine_width_start_shift_mm','theory_affine_motor_tracking_error_mm','inside_vs_outside_theta_counts']
groups={'all18':rows,'initial15':[r for r in rows if r['attempt']==1],'retry3':[r for r in rows if r['attempt']>1],'011_014_success':[r for r in rows if 11<=int(r['trial_id'])<=14],'015_failure':[r for r in rows if r['trial_id']=='015']}
stats={name:{k:st([r[k] for r in group]) for k in keys} for name,group in groups.items()};dump('statistics.json',stats);csvout('group_statistics.csv',[dict(group=g,field=k,**v) for g,vals in stats.items() for k,v in vals.items()])
# Calculate pure starting-position range effect at the same width: no confounding by width variation.
c=records[0][1]['configuration'];sens=[]
for w in [14.8,18.,23.9]:
 model=(w-c['calib_b'])/c['calib_a'];delta=int(c['gear_ratio']*math.asin((model+20)/80-c['theta_zero'])*c['rad_to_step']+c['backlash'])
 pmin=min(r['pre_position_counts'] for r in rows);pmax=max(r['pre_position_counts'] for r in rows)
 mm=inverse_current(pmax+delta,c['close'],c)-inverse_current(pmin+delta,c['close'],c)
 sens.append(dict(fixed_request_mm=w,start_min=pmin,start_max=pmax,goal_range_counts=pmax-pmin,model_width_range_mm=mm,affine_model_width_range_mm=c['calib_a']*mm))
csvout('fixed_width_start_sensitivity.csv',sens)
# Explicitly retain missing historical physical measurements and separate each run/pose/formula.
history=[];hsummary=[]
for run in sorted(C.iterdir()):
 if not (run/'measurements.json').is_file():continue
 info=read(run/'settings_and_formulas.json');reg=read(run/'regression.json');measurements=read(run/'measurements.json')
 hsummary.append(dict(run=run.name,mode=info['mode'],pose_label=info['pose_label'],physical_measurement_count=sum(x.get('measured_mm') is not None for x in measurements),regression_status=reg['status'],new_A=reg.get('A'),new_B=reg.get('B'),source_provenance=info['source_provenance'],formula=info['formulas'],settings=info['settings']))
 for row in measurements:
  history.append(dict(run=run.name,**{k:v for k,v in row.items() if not isinstance(v,(dict,list))},exclusion_reasons=';'.join(row.get('exclusion_reasons',[]))))
csvout('historical_calibration.csv',history);dump('historical_calibration_provenance.json',hsummary)
# Plots are scientific diagnostics; all reconstructed quantities explicitly labelled theoretical.
plt.rcParams.update({'font.size':9,'axes.grid':True,'grid.alpha':.25})
def savefig(fig,name):
 fig.savefig(O/'graphs'/f'{name}.png',dpi=160,bbox_inches='tight');fig.savefig(O/'graphs'/f'{name}.pdf',bbox_inches='tight');plt.close(fig)
def color(r):return '#0072B2' if r['attempt_program_status']=='success' else '#D55E00'
for field,title,ylabel in [('position','Motor position','Encoder counts'),('velocity','Motor velocity','Raw Present Velocity')]:
 fig,axs=plt.subplots(6,3,figsize=(14,19),sharex=True)
 for ax,(r,o,j,raw) in zip(axs.flat,records):
  tt=[s['elapsed_s'] for s in o['samples']];vv=[s[field] for s in o['samples']];ax.plot(tt,vv,'.-',color=color(r),lw=1)
  if field=='position':
   ax.plot(0,r['pre_position_counts'],'x',color='black');ax.axhline(r['sent_target_counts'],ls='--',color='gray',lw=1);ax.plot(r['opening_time_s'],r['final_position_counts'],'o',mfc='none',mec='black')
  else:
   ax.axhline(20,ls='--',c='gray');ax.axhline(-20,ls='--',c='gray');ax.plot(r['opening_time_s'],r['final_velocity_raw'],'o',mfc='none',mec='black')
  ax.set_title(f"{r['trial_id']}/A{r['attempt']} {'SUCCESS' if r['attempt_program_status']=='success' else 'CURRENT FAIL'}");ax.set_xlabel('Seconds from command');ax.set_ylabel(ylabel)
 fig.suptitle(title+' - all 18 attempts (blue=success, orange=failure)',fontsize=14);fig.tight_layout(rect=(0,0,1,.98));savefig(fig,field+'_timeseries_all18')
fig,axs=plt.subplots(1,3,figsize=(17,5))
for r in rows:
 for ax,x,y in [(axs[0],r['sent_target_counts'],r['final_position_counts']),(axs[1],r['requested_opening_mm'],r['final_position_counts']),(axs[2],r['pre_position_counts'],r['final_position_counts'])]:
  ax.scatter(x,y,color=color(r));ax.annotate(f"{r['trial_id']}/{r['attempt']}",(x,y),xytext=(3,3),textcoords='offset points',fontsize=7)
lo=min(r['sent_target_counts'] for r in rows)-50;hi=max(r['sent_target_counts'] for r in rows)+50;axs[0].plot([lo,hi],[lo,hi],'--',color='gray')
for ax,xlabel in zip(axs,['Sent target [counts]','Requested opening [mm]','Position before command [counts]']):ax.set(xlabel=xlabel,ylabel='Final motor position [counts]')
fig.suptitle('Motor endpoints; no physical jaw-gap measurement');fig.tight_layout();savefig(fig,'endpoint_relations')
fig,axs=plt.subplots(2,2,figsize=(13,9));focus=[r for r in rows if int(r['trial_id'])>=11];labels=[f"{r['trial_id']}/{r['attempt']}" for r in focus]
for ax,k,label in zip(axs.flat,['estimated_minus_master_mm','pre_minus_close_counts','axis_tilt_from_vertical_deg','commanded_y_correction_mm'],['Estimated width - master [mm]','Start - configured close [counts]','PCA axis tilt from image vertical [deg]','Commanded Y correction [mm]']):
 ax.bar(labels,[r[k] for r in focus],color=[color(r) for r in focus]);ax.axhline(0,color='black',lw=.6);ax.set_ylabel(label);ax.tick_params(axis='x',rotation=40)
fig.tight_layout();savefig(fig,'focus_011_015_comparison')
fig,axs=plt.subplots(4,2,figsize=(12,13),sharex=True,sharey=True)
for ax,(r,o,j,raw) in zip(axs.flat,[x for x in records if int(x[0]['trial_id'])>=11]):
 ax.plot([x['elapsed_s'] for x in j],[abs(x['currents_A'][0]) for x in j],color=color(r));ax.axhline(2.8,ls='--',color='black');ax.set_title(f"{r['trial_id']}/A{r['attempt']} peak {r['max_j1_abs_A']:.3f} A");ax.set(xlabel='Seconds after async insertion call returned',ylabel='Absolute J1 current [A]')
fig.tight_layout();savefig(fig,'j1_current_focus_011_015')
fig,axs=plt.subplots(1,2,figsize=(13,5));labels=[f"{r['trial_id']}/{r['attempt']}" for r in rows]
axs[0].bar(labels,[r['target_minus_fixed_close_counts'] for r in rows],color=[color(r) for r in rows]);axs[0].set_ylabel('Sent goal - fixed-close hypothetical goal [counts]')
axs[1].bar(labels,[r['theory_affine_width_start_shift_mm'] for r in rows],color=[color(r) for r in rows]);axs[1].set_ylabel('Affine-model equivalent shift [mm], NOT measured')
for ax in axs:ax.tick_params(axis='x',rotation=90)
fig.tight_layout();savefig(fig,'start_position_effect')
# Saved-image evidence: all initial shots rotated 180 deg for readable spines only.
focus_records=[x for x in records if int(x[0]['trial_id'])>=11]
image_meta=[]
for kind,name in [('initial','initial_rgb_focus'),('crop','target_neighbours_focus'),('tracking','pre_correction_rgb_focus')]:
 fig,axs=plt.subplots(4,2,figsize=(16,20))
 for ax,(r,o,j,raw) in zip(axs.flat,focus_records):
  path=raw/('tracking/raw/99_final_rgb.png' if kind=='tracking' else 'after_init_rgb.png');im=np.asarray(Image.open(path));mask=np.asarray(Image.open(raw/'selected_mask_refined.png'))
  if mask.ndim==3:mask=np.any(mask!=0,axis=2)
  else:mask=mask>0
  if kind=='crop':
   yy,xx=np.where(mask);x0=max(0,int(xx.min())-120);x1=min(im.shape[1],int(xx.max())+121);y0=max(0,int(yy.min())-20);y1=min(im.shape[0],int(yy.max())+21)
   im=im[y0:y1,x0:x1];mask=mask[y0:y1,x0:x1];image_meta.append(dict(trial_id=r['trial_id'],attempt=r['attempt'],source=str(path.relative_to(R)),crop_xyxy=[x0,y0,x1,y1],display_rotation_deg=180))
  display=np.rot90(im,2);ax.imshow(display)
  if kind!='tracking':ax.contour(np.rot90(mask,2),levels=[.5],colors=['#00FFFF'],linewidths=.6)
  ax.axis('off');ax.set_title(f"{r['trial_id']}/A{r['attempt']} | {'success' if r['attempt_program_status']=='success' else 'current failure'} | tilt {r['axis_tilt_from_vertical_deg']:+.2f} deg",color=color(r))
 fig.suptitle(('Saved RGB, rotated 180 deg; cyan = saved target mask' if kind!='tracking' else 'Saved final tracking RGB, rotated 180 deg; before Y correction and insertion')+'\nNo jaw-gap or clearance metrology',fontsize=14);fig.tight_layout(rect=(0,0,1,.97));fig.savefig(O/'images'/f'{name}.png',dpi=125,bbox_inches='tight');plt.close(fig)
dump('image_evidence_metadata.json',image_meta)
# Readable tables split by topic; CSV retains all fields and exact values.
def table(cols,title):
 out=['## '+title,'','| '+' | '.join(label for key,label in cols)+' |','|'+'|'.join('---' for _ in cols)+'|']
 for r in rows:
  vals=[]
  for k,label in cols:
   v=r[k];vals.append('未取得' if v is None else f'{v:.6f}' if isinstance(v,float) else str(v))
  out.append('| '+' | '.join(vals)+' |')
 return '\n'.join(out)+'\n'
text='# 全18試行の一覧\n\n実測書籍幅欄は固定masterの登録値。実測時期・器具の証跡はなく今回再測定していない。推定幅誤差=推定−master。物理爪間隔は全件未取得。把持終了位置の未取得は015で対象把持段階に至らなかったことを表し、再試行用閉動作の位置を代用しない。CSV空欄は未取得/非該当であり0ではない。\n\n'
text+=table([('trial_id','実験'),('attempt','試行'),('book_title','対象書籍'),('master_book_width_mm','実測書籍幅登録値mm'),('estimated_book_width_mm','推定幅mm'),('estimated_minus_master_mm','推定幅誤差mm'),('requested_opening_mm','要求開口mm'),('calibrated_model_input_mm','校正後入力mm')],'書籍・要求幅')
text+='\n'+table([('trial_id','実験'),('attempt','試行'),('pre_position_counts','直前位置'),('pre_minus_close_counts','直前−閉'),('computed_increment_counts','目標増分'),('sent_target_counts','送信目標'),('final_position_counts','完了位置'),('final_minus_target_counts','完了−目標'),('opening_time_s','秒'),('final_velocity_raw','完了速度'),('grasp_end_position_counts','把持終了位置')],'開口・把持（位置counts、速度raw）')
text+='\n'+table([('trial_id','実験'),('attempt','試行'),('estimated_book_roll_deg','推定roll度'),('axis_tilt_from_vertical_deg','軸傾き度'),('commanded_y_correction_mm','Y指令mm'),('actual_y_correction_mm','実Y変位mm'),('max_j1_abs_A','最大J1絶対A'),('first_over_2p8_elapsed_s','閾値超過秒'),('retry_reason_entering_attempt','当該試行への再試行理由'),('retry_reason_for_next_attempt','次試行理由'),('attempt_program_status','試行内部結果'),('task_manual_success','最終成否1/0')],'姿勢・補正・電流・結果')
text+='\n'+table([('trial_id','実験'),('attempt','試行'),('fixed_close_target_counts','閉基準仮想目標'),('target_minus_fixed_close_counts','実目標−仮想counts'),('theory_model_width_at_goal_relative_close_mm','実目標のモデル幅mm'),('theory_model_width_at_fixed_close_goal_mm','仮想目標のモデル幅mm'),('theory_model_width_start_shift_mm','モデル幅差mm'),('theory_affine_width_start_shift_mm','係数適用後差mm')],'閉位置基準との比較（全て理論値・実測ではない）')
(O/'ALL_ATTEMPTS.md').write_text(text)
# Validate source preservation after generating every output.
assert inventory(D)==before;assert inventory(B)==backup_before;assert inventory(C)==historical_before
assert all(sha(R/p)==h for p,h in current_source_before.items())
verification=dict(attempt_count=18,formula_checks=checks,current_data_files_preserved=len(before),current_data_bytes=sum(x['size'] for x in before.values()),backup_files_preserved=len(backup_before),historical_files_preserved=len(historical_before),source_files_preserved=len(current_source_before),all_sha256_unchanged=True,hardware_connected=False,calibration_executed=False,settings_changed=False)
dump('verification.json',verification);dump('input_hashes.json',dict(experiment=before,calibration=historical_before,current_sources=current_source_before))
print(json.dumps({'stats':stats,'sensitivity':sens,'preservation':{k:v for k,v in verification.items() if k!='formula_checks'}},ensure_ascii=False,indent=2))
