"""Pure numeric camera/Y-motion checks and calibration sensitivity. Not robot simulation proof."""
from analyze import *
HE=SNAP/'xarm7/handeye_pairs/handeye_T_tcp_cam_20261026_233751.json'
T=np.array(read(HE)['T_cam_tcp']);R=T[:3,:3];t=T[:3,3]*1000;pt=(np.linalg.inv(T)@np.array([0,0,0,1]))[:3]*1000

def uv(p,K):return np.array([1279-(K['fx']*p[0]/p[2]+K['ppx']),719-(K['fy']*p[1]/p[2]+K['ppy'])])
def gap(line,u):return (u[0]-(line[0]*(u[1]-359.5)+line[1]))/math.sqrt(1+line[0]**2)
def new_line(line,K,depth,cam_delta):
 ys=np.array([480.,710.]);xs=line[0]*(ys-359.5)+line[1]
 pts=np.column_stack(((1279-xs-K['ppx'])*depth/K['fx'],(719-ys-K['ppy'])*depth/K['fy'],np.full(2,depth)))-cam_delta
 q=np.array([uv(p,K) for p in pts]);s=(q[1,0]-q[0,0])/(q[1,1]-q[0,1]);return [s,q[0,0]-s*(q[0,1]-359.5)]
rows=[];opening=[]
for r in csv.DictReader((RUN/'attempts.csv').open()):
 p=Path(r['original_capture_path']);a=read(p/'attempt_result.json');c=a.get('correction') or {};d=a.get('details',{});m=read(p/'tracking/reference_error_mm.json')
 if not m.get('current_line_x_of_y'):continue
 pose=np.array(c['planning_pose_mm_rad']);RB=Rotation.from_euler('xyz',pose[3:]).as_matrix();RC=RB@R;dy=c['delta_robot_y_mm'];K=m['tcp_projection']['camera_intrinsics'];line=m['current_line_x_of_y'];tip=np.array(m['tcp_projection']['uv_display_px']);camdy=RC.T@np.array([0,dy,0]);scale=185/K['fx'];oldgap=gap(line,tip)*scale
 # Expected sign/magnitude in ideal frontoparallel depth 185 mm scene.
 gl=new_line(line,K,185,camdy);aftergap=gap(gl,tip)*scale
 # Prior recognized target transformed to camera at reaching pose; not post-motion depth measurement.
 target=np.array(d['tcp_reaching_target']['xyz_mm']);pc=RC.T@(target-pose[:3]-RB@t)
 diag=d['tcp_reaching_diagnostics'];off=diag['approach_offsets_mm']['right_translation_y_plus_roll'];after=num(r.get('tcp_y_after_mm'))
 record=dict(trial=r['trial_id'],attempt=r['attempt_id'],book=r['book_title'],raw_gap_mm=oldgap,y_command_mm=dy,camera_X_base_Y=c['camera_plus_x_in_robot_y'],reaching_roll_deg=c['reaching_adjusted_roll_deg'],predicted_gap_after_at185_mm=aftergap,predicted_abs_gap_reduced=abs(aftergap)<abs(oldgap),initial_recognized_target_depth_at_reaching_mm=pc[2],initial_recognized_target_uv_display=uv(pc,K).tolist(),reaching_empirical_y_offset_mm=off,y_correction_opposes_reaching_offset=off*dy<0,correction_over_abs_empirical_offset=abs(dy/off) if off else None,y_after_minus_initial_recognition_target_mm=after-target[1] if after is not None else None,actual_y_minus_command_mm=num(r.get('actual_delta_y_mm'))-dy if num(r.get('actual_delta_y_mm')) is not None else None,empirical_offset_plus_command_mm=off+dy,
            projection_at_future_tcp_after_87mm_insert=uv(pt+RC.T@np.array([87.,0,0]),K).tolist())
 record['future_tcp_gap_against_current_edge_mm']=gap(line,record['projection_at_future_tcp_after_87mm_insert'])*scale
 rows.append(record)
 if r['book_id']==ISBN:
  g=read(p/'gripper_opening.json');cfg=g['configuration'];w=g['requested_width_mm'];q=[]
  for b in [-8.7664,-10.2664]:
   cw=(w-b)/cfg['calib_a'];inc=int(cfg['gear_ratio']*math.asin((cw+20)/80-cfg['theta_zero'])*cfg['rad_to_step']+cfg['backlash']);goal=max(cfg['close'],min(g['position_before_command']+inc,cfg['full_open']));q.append([cw,inc,goal])
  opening.append(dict(trial=r['trial_id'],attempt=r['attempt_id'],requested_width_mm=w,position_before=g['position_before_command'],frozen_B=-8.7664,host_B=-10.2664,calibrated_frozen_mm=q[0][0],calibrated_host_mm=q[1][0],calibrated_increase_mm=q[1][0]-q[0][0],goal_frozen=q[0][2],goal_host=q[1][2],goal_increase_counts=q[1][2]-q[0][2],recorded_goal=g['target_position'],recorded_goal_matches_frozen=q[0][2]==g['target_position'],physical_jaw_increase_mm=None))
csvwrite('geometry_saved_values.csv',rows);csvwrite('opening_B_sensitivity.csv',opening)
# Explicit signed tests, roll +/-20 and zero; synthetic aligned visible edge, no saved post-correction observation.
K=m['tcp_projection']['camera_intrinsics'];tip=np.array(m['tcp_projection']['uv_display_px']);tests=[]
for roll in [-20,0,20]:
 RB=Rotation.from_euler('xyz',[-3.12104+math.radians(roll),.001007,3.140004]).as_matrix();RC=RB@R
 for signgap in [-3.,3.]:
  line=[0,tip[0]-signgap*K['fx']/185];dy=signgap/abs(math.cos(math.radians(roll)))*np.sign(RC[1,0]);after=gap(new_line(line,K,185,RC.T@np.array([0,dy,0])),tip)*185/K['fx']
  tests.append(dict(reaching_roll_deg=roll,initial_gap_mm=signgap,command_y_mm=dy,predicted_gap_after_mm=after,reduced=abs(after)<abs(signgap)))
csvwrite('geometry_synthetic_sign_checks.csv',tests)
# Source view verification: exact fixed sources, overlay and host differences.
cond=read(RUN/'experiment_conditions.json')['conditions'];view=[]
for rel,h in cond['source_sha256'].items():
 active=ROOT/rel
 if rel=='Dynamixel_win_pro_hand_book/config/Dynamixel_config.yaml':active=Path(str(RUN)+'_runtime/frozen/Dynamixel_config.yaml')
 if rel=='detection/pro_handbook/sam_py_demo/Storage_SAM3_image_merge.py':active=Path(str(RUN)+'_runtime/frozen/Storage_SAM3_image_merge.py')
 view.append(dict(relative_path=rel,expected_sha256=h,snapshot_sha256=sha(SNAP/rel),runtime_reference=str(active),runtime_sha256=sha(active),runtime_matches=sha(active)==h,host_sha256=sha(ROOT/rel)))
csvwrite('source_view_verification.csv',view)
write('geometry_summary.json',dict(saved_tests=len(rows),saved_tests_direction_reduce=sum(x['predicted_abs_gap_reduced'] for x in rows),synthetic_tests=tests,source_count=len(view),source_matches=sum(x['runtime_matches'] for x in view),opening_goals_match=all(x['recorded_goal_matches_frozen'] for x in opening),T_inverse_residual=float(np.max(np.abs(T@np.array(read(HE)['T_tcp_cam'])-np.eye(4)))),tcp_point_camera_mm=pt.tolist(),notes='Pinhole idealized rigid scene at 185mm, no lens distortion; after values are predictions only. Initial recognition propagated depth is not measured final depth. Physical fixed-claw offset is unverified.'))
print(json.dumps(read(OUT/'geometry_summary.json'),indent=2))
