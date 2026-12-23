#!/usr/bin/env python3
"""Offline saved-record geometry only. Never import experiment, camera, robot or ROS code.
All distances in calculations are mm. Rotations: scipy extrinsic xyz, radians.
Use --pilot for the first five attempts; full run uses the fixed 113-record census.
"""
from pathlib import Path
import argparse, csv, hashlib, io, json, math, os, sys
from collections import Counter
import numpy as np
from scipy.spatial.transform import Rotation
import cv2

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
RUN=ROOT/'captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515'
RUNTIME=Path(str(RUN)+'_runtime')
HE=ROOT/'xarm7/handeye_pairs/handeye_T_tcp_cam_20261026_233751.json'
OUT=HERE
SEEN={}

def read(p):
    p=Path(p); b=p.read_bytes(); SEEN[str(p.relative_to(ROOT))]=(len(b),hashlib.sha256(b).hexdigest());return b
def js(p): return json.loads(read(p))
def cr(p): return list(csv.DictReader(io.StringIO(read(p).decode('utf-8-sig'))))
def dump(name,x): (OUT/name).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def cw(name,rows):
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def numbers(x): return json.dumps(np.asarray(x).tolist(),separators=(',',':'))
def pose(x):
    t=np.eye(4);t[:3,:3]=Rotation.from_euler('xyz',x[3:],degrees=False).as_matrix();t[:3,3]=x[:3];return t
def finite(v): return v is not None and math.isfinite(float(v))
def stat(v):
    v=np.array([x for x in v if finite(x)],float)
    if not len(v): return dict(n=0,mean=None,median=None,population_sd=None,min=None,max=None,p05=None,p95=None)
    return dict(n=len(v),mean=float(v.mean()),median=float(np.median(v)),population_sd=float(v.std(ddof=0)),min=float(v.min()),max=float(v.max()),p05=float(np.percentile(v,5)),p95=float(np.percentile(v,95)))
def angle(a,b): return float(np.degrees(np.arccos(np.clip(np.dot(a,b)/np.linalg.norm(a)/np.linalg.norm(b),-1,1))))
def action(cmd): return 'limit_rejected' if abs(cmd)>=10 else 'skipped' if abs(cmd)<.1 else 'move'
def ply(p):
    lines=read(p).decode().splitlines();end=lines.index('end_header');assert lines[1]=='format ascii 1.0'
    return np.loadtxt(io.StringIO('\n'.join(lines[end+1:])),usecols=(0,1,2))*1000

def regions(mask):
    yy,xx=np.nonzero(mask); lo,hi=np.percentile(yy,[0,100])
    core=cv2.erode(mask.astype('uint8'),np.ones((11,11),'uint8'),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
    for y in range(mask.shape[0]):
        xs=np.flatnonzero(mask[y])
        if len(xs):
            a=xs[0]+.2*(xs[-1]-xs[0]);b=xs[0]+.8*(xs[-1]-xs[0]);core[y,:int(np.ceil(a))]=False;core[y,int(np.floor(b))+1:]=False
    gy=np.indices(mask.shape)[0]
    out={'mask_interior':core}
    for name,percentiles in [('prior_15_85',(15,85)),('center_40_60',(40,60)),('upper_display_70_90_raw',(70,90))]:
        a,b=np.percentile(yy,percentiles);out[name]=core&(gy>=a)&(gy<=b)
    out['neighbor_ring_NOT_target']= (cv2.dilate(mask.astype('uint8'),np.ones((121,121),'uint8'))>0)&~(cv2.dilate(mask.astype('uint8'),np.ones((41,41),'uint8'))>0)
    return out

def depth_quality(dep,roi,sync_bad,neighbor=False):
    n=int(roi.sum());valid=roi&np.isfinite(dep)&(dep>0)&(dep<65535);v=dep[valid].astype(float)
    med=float(np.median(v)) if len(v) else None;mad=float(np.median(abs(v-med))) if len(v) else None
    band=max(5,3*1.4826*mad) if len(v) else None;keep=valid&(abs(dep-med)<=band) if len(v) else np.zeros_like(valid)
    vv=dep[keep];nr=int(np.count_nonzero(roi.sum(axis=1)));ns=int(np.count_nonzero(keep.sum(axis=1)>=3))
    reasons=[]
    if n<200:reasons.append('roi_below_200')
    if len(v)<.5*n:reasons.append('coverage_below_50pct')
    if len(vv)<200:reasons.append('retained_below_200')
    if len(v) and len(vv)/len(v)<.7:reasons.append('inliers_below_70pct')
    if nr and ns/nr<.5:reasons.append('supported_rows_below_50pct')
    if len(vv) and np.percentile(vv,90)-np.percentile(vv,10)>30:reasons.append('p90_p10_above_30mm')
    if sync_bad:reasons.append('rgb_depth_time_gap_above_half_frame')
    if neighbor:reasons.append('not_target_spine_no_coplanarity_evidence')
    return dict(roi_pixels=n,positive_pixels=len(v),positive_fraction=len(v)/n if n else 0,zero_pixels=int(np.sum(roi&(dep==0))),upper_code_pixels=int(np.sum(roi&(dep>=65535))),candidate_median_mm=med,candidate_mad_mm=mad,retained_points=len(vv),supported_rows=ns,total_rows=nr,
                candidate_p10_mm=float(np.percentile(v,10)) if len(v) else None,candidate_p90_mm=float(np.percentile(v,90)) if len(v) else None,
                usable=not reasons,reasons=';'.join(reasons),representative_depth_mm=float(np.median(vv)) if not reasons else None)

def main(pilot=False):
    global OUT
    if pilot: OUT=HERE/'pilot';OUT.mkdir(exist_ok=True)
    condition=js(RUN/'experiment_conditions.json'); sources=[]
    assert hashlib.sha256(read(RUN/'experiment_conditions.json')).hexdigest()=='5323abd1d4d4dfcc046464c1fe44505283da10cb5200ba707efc48cce447da72'
    for rel,expected in condition['conditions']['source_sha256'].items():
        path=ROOT/rel
        if rel in ('Dynamixel_win_pro_hand_book/config/Dynamixel_config.yaml','detection/pro_handbook/sam_py_demo/Storage_SAM3_image_merge.py'): path=RUNTIME/'frozen'/Path(rel).name
        h=hashlib.sha256(read(path)).hexdigest();host=hashlib.sha256(read(ROOT/rel)).hexdigest()
        sources.append(dict(path=rel,effective_path=str(path.relative_to(ROOT)),expected_sha256=expected,actual_sha256=h,matched=h==expected,host_sha256=host,host_matches=host==expected))
    assert all(x['matched'] for x in sources)
    cw('source_hashes.csv',sources)
    read(RUNTIME/'launch.py');read(RUNTIME/'snapshot_provenance.json')
    hh=js(HE);H=np.array(hh['T_cam_tcp'],float);H[:3,3]*=1000;tcp_cam=np.linalg.inv(H)[:3,3]
    inverse_stored=np.array(hh['T_tcp_cam']);inverse_stored[:3,3]*=1000
    assert np.max(abs(H@inverse_stored-np.eye(4)))<1e-9
    attempts=cr(RUN/'attempts.csv');tasks=cr(RUN/'results.csv'); taskmap={r['trial_id']:r for r in tasks}
    assert len(tasks)==100 and sorted(int(r['trial_id']) for r in tasks)==list(range(1,101))
    assert len(attempts)==113 and len({(r['trial_id'],r['attempt_id']) for r in attempts})==113
    assert len({r['original_capture_path'] for r in attempts})==113
    journals={}
    for task in tasks:
        j=js(Path(task['capture_path'])/'result.json');assert j['phase']=='recorded';journals[task['trial_id']]=j
    if pilot:attempts=attempts[:5]
    rows=[]; qrows=[];evidence=[]
    for row in attempts:
        p=Path(row['capture_path']);assert p.is_relative_to(RUN/'trials')
        key=dict(trial_id=row['trial_id'],attempt_id=int(row['attempt_id']))
        geom=js(p/'sam3_refined_sam2_width_result.json'); rec=js(p/'experiment_tcp_reaching.json'); target=js(p/'experiment_tcp_target.json')
        cor=js(p/'tracking/reprojection_y_correction.json');ref=js(p/'tracking/reference_error_mm.json');ar=js(p/'result.json');plog=js(p/'depth_flattening_result.json')
        capture=js(p/'recognition_capture.json');meta=js(p/'tracking/post_reaching_capture.json');camera=js(p/'camera_params.json')
        rawmeta=js(p/'tracking/raw/99_final.json')
        assert rawmeta['coordinate_frame']=='unflipped_camera_rgb' and rawmeta['depth_available']
        assert rawmeta['status']=='TRACKING' and meta['capture_error'] is None
        assert meta['trigger']=='tracker.stop_after_reaching_and_gripper_open'
        assert meta['depth_source']=='aligned_raw_depth_from_post_reaching_pair'
        assert meta['post_stop_rgb_depth_pairs']==meta['required_pairs']==3
        assert meta['final_pair_read_monotonic_ns']>meta['stop_requested_monotonic_ns']
        assert all(v==0 for v in meta['camera_intrinsics']['coeffs'])
        j=journals[row['trial_id']];assert len(j['attempts'])==int(taskmap[row['trial_id']]['attempt_count'])
        initial_capture=(ar['details'].get('retry_capture_return') or {}).get('pose_after_mm_rad',j['details']['initial_capture_pose_mm_rad'])
        initial_pose=rec['approach_pose_before_motion'];reach_pose=rec['actual_tcp_pose_after_motion'];plan_pose=cor['planning_pose_mm_rad'];command_pose=rec['commanded_tcp_pose']
        B0=pose(initial_pose)@H;Bc=pose(initial_capture)@H;Br=pose(reach_pose)@H;Bp=pose(plan_pose)@H
        p0=np.r_[np.array(geom['point_3d'])*1000,1];base_calc=B0@p0;base_saved=np.array(target['xyz_mm']);pt=np.linalg.inv(Br)@np.r_[base_saved,1]
        point_transform_error=float(np.linalg.norm(base_calc[:3]-base_saved));assert point_transform_error<.01
        initial_capture_error=float(np.linalg.norm((Bc@p0)[:3]-base_saved))
        Y=base_saved[1];phi=np.radians(cor['reaching_adjusted_roll_deg']);cx_emp=7e-5*Y**2+.0691*Y+18.852;cx=-15+cx_emp
        cy_trans=.0056*Y+.4879
        if -300<=Y<=-200:cy_trans+=-1.5*(1-((Y+250)/50)**2)
        cy_roll=(4.1523*phi+.3206)/np.cos(phi);cy=cy_trans+cy_roll
        offsets=rec['approach_offsets_mm'];assert abs(cx_emp-offsets['right_translation_x'])<1e-9
        assert abs(cy-offsets['right_translation_y_plus_roll'])<1e-9
        command_calc=np.array(initial_pose,float);command_calc[:3]=base_saved+np.array([cx,cy,0]);command_calc[3]+=phi
        command_error=float(np.linalg.norm(command_calc[:3]-np.array(command_pose[:3])))
        command_R_error=float(np.degrees(Rotation.from_matrix(pose(command_calc)[:3,:3].T@pose(command_pose)[:3,:3]).magnitude()))
        before_shift=float(np.linalg.norm(np.array(plan_pose[:3])-np.array(reach_pose[:3])))
        before_rot=float(np.degrees(Rotation.from_matrix(pose(reach_pose)[:3,:3].T@pose(plan_pose)[:3,:3]).magnitude()))
        norm_info=plog.get('normal_ransac',{});pl=np.array(norm_info['plane_model'],float);pl[3]*=1000;pl/=np.linalg.norm(pl[:3])
        if pl[2]<0:pl=-pl
        cloud=ply(p/'pointcloud_sent_to_pca.ply');res=cloud@pl[:3]+pl[3]
        planeB=np.linalg.inv(B0).T@pl;planeR=Br.T@planeB;planeR/=np.linalg.norm(planeR[:3]);
        if planeR[2]<0:planeR=-planeR
        planeP=Bp.T@planeB;planeP/=np.linalg.norm(planeP[:3])
        ray=tcp_cam/tcp_cam[2];den=float(planeR[:3]@ray)
        zray=float(-planeR[3]/den);qray=ray*zray
        signed=float(planeR[:3]@tcp_cam+planeR[3]);normal_gap=-signed
        insert_cam=Br[:3,:3].T@np.array([1.,0,0]);gap_insert=float(-signed/(planeR[:3]@insert_cam));gap_optical=float(-signed/planeR[2])
        zray_plan=float(-planeP[3]/(planeP[:3]@ray))
        qi0=np.linalg.inv(B0)@Br@np.r_[qray,1];u0=camera['fx']*qi0[0]/qi0[2]+camera['ppx'];v0=camera['fy']*qi0[1]/qi0[2]+camera['ppy']
        mask0=cv2.imdecode(np.frombuffer(read(p/'selected_mask_refined.png'),np.uint8),0)>0
        inimage=0<=round(u0)<mask0.shape[1] and 0<=round(v0)<mask0.shape[0];inmask=bool(mask0[round(v0),round(u0)]) if inimage else False
        nearest=float(np.min(np.linalg.norm(cloud-qi0[:3],axis=1)))
        # Saved plane quality is reported; this is a model estimate, not independent verification.
        plane_reasons=[]
        if not norm_info.get('used'):plane_reasons.append('saved_ransac_not_used')
        if len(cloud)<100:plane_reasons.append('fewer_than_100_saved_inliers')
        if not np.all(np.isfinite(planeR)) or abs(den)<1e-6 or zray<=0:plane_reasons.append('invalid_intersection')
        if np.percentile(abs(res),95)>8.01:plane_reasons.append('saved_points_inconsistent_with_8mm_plane')
        predicted=float(np.sign(cor['camera_plus_x_in_robot_y'])*ref['signed_mean_perpendicular_distance_px']*185/ref['camera_fx_px']/abs(np.cos(phi)))
        eqerr=abs(predicted-float(row['commanded_delta_y_mm']));assert eqerr<1e-10
        task=taskmap[row['trial_id']]
        rr=dict(**key,book_id=row['book_id'],book_title=row['book_title'],book_width_mm=float(row['estimated_book_width_mm']),raw_pca_roll_deg=float(row['estimated_book_roll_deg']),adjusted_roll_deg=float(cor['reaching_adjusted_roll_deg']),
                task_manual_success=int(task['manual_success']),attempt_program_status=row['program_status'],task_attempt_count=int(task['attempt_count']),task_has_retry=int(task['attempt_count'])>1,is_retry=int(row['attempt_id'])>1,correction_status=row['correction_status'],
                capture_path=str(p.relative_to(ROOT)),initial_point_camera_mm=numbers(p0[:3]),initial_capture_tcp_pose_mm_rad=numbers(initial_capture),transform_pose_before_reaching_mm_rad=numbers(initial_pose),
                recognized_point_base_mm=numbers(base_saved),recognized_base_Y_mm=float(Y),reaching_command_tcp_pose_mm_rad=numbers(command_pose),reaching_actual_tcp_pose_mm_rad=numbers(reach_pose),pre_correction_tcp_pose_mm_rad=numbers(plan_pose),
                handeye_file=str(HE.relative_to(ROOT)),handeye_T_TCP_C_mm=numbers(H),initial_plane_n_d_mm=numbers(pl),reaching_plane_n_d_mm=numbers(planeR),point_in_reaching_camera_mm=numbers(pt[:3]),
                fixed_x_offset_mm=-15.,empirical_x_offset_mm=float(cx_emp),total_x_offset_mm=float(cx),negative_total_x_offset_mm=float(-cx),y_translation_offset_mm=float(cy_trans),y_roll_offset_mm=float(cy_roll),total_y_offset_mm=float(cy),
                initial_transform_reconstruction_error_mm=point_transform_error,initial_capture_pose_reconstruction_error_mm=initial_capture_error,command_formula_position_error_mm=command_error,command_formula_orientation_error_deg=command_R_error,
                reaching_command_actual_error_mm=float(np.linalg.norm(np.array(command_pose[:3])-np.array(reach_pose[:3]))),reaching_to_pre_correction_position_change_mm=before_shift,reaching_to_pre_correction_rotation_change_deg=before_rot,
                A_target_point_depth_mm=float(pt[2]),B_TCP_ray_plane_depth_mm=zray if not plane_reasons else None,C_signed_point_plane_distance_mm=signed,C_forward_normal_clearance_mm=normal_gap,D_insertion_direction_clearance_mm=gap_insert,E_optical_axis_clearance_mm=gap_optical,
                A_target_minus_TCP_Z_mm=float(pt[2]-tcp_cam[2]),B_depth_minus_TCP_Z_mm=float(zray-tcp_cam[2]),B_pre_correction_plane_depth_mm=zray_plan,
                B_valid=not plane_reasons,B_missing_reason=';'.join(plane_reasons),plane_inlier_count=len(cloud),saved_plane_inlier_ratio=norm_info.get('inlier_ratio'),plane_residual_rms_mm=float(np.sqrt(np.mean(res**2))),plane_residual_abs_p95_mm=float(np.percentile(abs(res),95)),
                target_signed_plane_residual_mm=float(pl@p0),ray_intersection_initial_u_px=float(u0),ray_intersection_initial_v_px=float(v0),ray_intersection_within_initial_mask=inmask,ray_intersection_nearest_saved_point_mm=nearest,
                optical_axis_to_insertion_angle_deg=angle(Br[:3,:3][:,2],[1,0,0]),plane_normal_to_optical_angle_deg=angle(planeR[:3],[0,0,1]),reaching_tcp_roll_deg=float(np.degrees(reach_pose[3])),reaching_tcp_roll_unwrapped_deg=float(np.degrees(initial_pose[3]+np.arctan2(np.sin(reach_pose[3]-initial_pose[3]),np.cos(reach_pose[3]-initial_pose[3])))),reaching_tcp_pitch_deg=float(np.degrees(reach_pose[4])),reaching_tcp_yaw_deg=float(np.degrees(reach_pose[5])),
                error_px=float(ref['signed_mean_perpendicular_distance_px']),fx_px=float(ref['camera_fx_px']),cos_phi=float(cor['cos_reaching_adjusted_roll']),gamma=float(cor['camera_plus_x_in_robot_y']),saved_command_mm=float(row['commanded_delta_y_mm']),equation6_reproduction_error_mm=eqerr,
                recognition_timestamp=capture['rgbd_acquired_at'],post_reaching_timestamp=meta['capture_timestamp'],post_reaching_frame_numbers_rgb_depth=numbers(meta['frame_numbers_rgb_depth']),
                post_reaching_timestamps_rgb_depth_ms=numbers(meta['realsense_timestamps_rgb_depth_ms']),post_reaching_intrinsics=json.dumps(meta['camera_intrinsics'],separators=(',',':')),
                final_raw_coordinate_frame=rawmeta['coordinate_frame'],final_tracking_status=rawmeta['status'],final_depth_source=meta['depth_source'])
        rows.append(rr)
        dep=np.load(io.BytesIO(read(p/'tracking/raw/99_final.npz')),allow_pickle=False)['depth_mm'];mask=cv2.imdecode(np.frombuffer(read(p/'tracking/raw/99_final_mask.png'),np.uint8),0)>0
        finalrgb=cv2.imdecode(np.frombuffer(read(p/'tracking/raw/99_final_rgb.png'),np.uint8),cv2.IMREAD_COLOR)
        sync=abs(meta['realsense_timestamps_rgb_depth_ms'][0]-meta['realsense_timestamps_rgb_depth_ms'][1]);assert dep.shape==mask.shape==finalrgb.shape[:2]==(720,1280)
        for name,roi in regions(mask).items():
            qrows.append(dict(**key,region=name,rgb_depth_timestamp_difference_ms=sync,**depth_quality(dep,roi,sync>1000/15/2,name.startswith('neighbor'))))
    cw('depth_estimation_all_113.csv',rows);cw('independent_depth_regions.csv',qrows)
    groups={'all_113':rows,'correction_moved_111':[r for r in rows if r['correction_status']=='completed'],'first_attempt_100':[r for r in rows if r['attempt_id']==1]}
    metrics=['A_target_point_depth_mm','B_TCP_ray_plane_depth_mm','C_signed_point_plane_distance_mm','C_forward_normal_clearance_mm','D_insertion_direction_clearance_mm','E_optical_axis_clearance_mm','negative_total_x_offset_mm','A_target_minus_TCP_Z_mm','B_depth_minus_TCP_Z_mm']
    statsrows=[]
    for group,rs in groups.items():
        for metric in metrics:
            vals=[r[metric] for r in rs if finite(r[metric])];ss=stat(vals);depth_metric=metric in metrics[:2];arr=np.array(vals)
            statsrows.append(dict(group=group,metric=metric,total=len(rs),valid=len(vals),missing=len(rs)-len(vals),missing_reasons=';'.join(sorted({r['B_missing_reason'] for r in rs if not finite(r[metric])})),**{k:v for k,v in ss.items() if k!='n'},
                difference_from_185_mean_mm=float(np.mean(arr-185)) if depth_metric and len(arr) else None,absolute_difference_from_185_mean_mm=float(np.mean(abs(arr-185))) if depth_metric and len(arr) else None,
                absolute_difference_from_185_max_mm=float(np.max(abs(arr-185))) if depth_metric and len(arr) else None,within_185_plus_minus_5_count=int(np.sum(abs(arr-185)<=5)) if depth_metric else None,within_185_plus_minus_5_fraction=float(np.mean(abs(arr-185)<=5)) if depth_metric else None,
                within_185_plus_minus_10_count=int(np.sum(abs(arr-185)<=10)) if depth_metric else None,within_185_plus_minus_10_fraction=float(np.mean(abs(arr-185)<=10)) if depth_metric else None))
    cw('depth_statistics.csv',statsrows)
    rayvals=[r['B_TCP_ray_plane_depth_mm'] for r in rows if finite(r['B_TCP_ray_plane_depth_mm'])];meanZ=float(np.mean(rayvals));medZ=float(np.median(rayvals))
    sensitivity=[]
    for r in rows:
        for name,z in [('A_fixed_185',185.),('B_TCP_origin_Z',float(tcp_cam[2])),('C_attempt_plane_ray',r['B_TCP_ray_plane_depth_mm']),('D_fixed_all_mean',meanZ),('E_fixed_all_median',medZ),('supplement_attempt_target_point',r['A_target_point_depth_mm'])]:
            cmd=(r['saved_command_mm'] if name=='A_fixed_185' else r['saved_command_mm']*z/185) if finite(z) else None
            sensitivity.append(dict(trial_id=r['trial_id'],attempt_id=r['attempt_id'],correction_status=r['correction_status'],condition=name,depth_mm=z,command_mm=cmd,absolute_command_mm=abs(cmd) if finite(cmd) else None,
                signed_difference_from_A_mm=cmd-r['saved_command_mm'] if finite(cmd) else None,absolute_difference_from_A_mm=abs(cmd-r['saved_command_mm']) if finite(cmd) else None,absolute_difference_over_0p6mm_claw_thickness=abs(cmd-r['saved_command_mm'])/.6 if finite(cmd) else None,
                action_A=action(r['saved_command_mm']),counterfactual_action=action(cmd) if finite(cmd) else None))
    cw('correction_sensitivity.csv',sensitivity);sstat=[]
    for group,rs in groups.items():
        keys={(r['trial_id'],r['attempt_id']) for r in rs}
        for name in dict.fromkeys(r['condition'] for r in sensitivity):
            ss=[r for r in sensitivity if (r['trial_id'],r['attempt_id']) in keys and r['condition']==name];valid=[r for r in ss if finite(r['command_mm'])];ab=np.array([r['absolute_difference_from_A_mm'] for r in valid]);ac=np.array([r['absolute_command_mm'] for r in valid])
            sstat.append(dict(group=group,condition=name,total=len(ss),valid=len(valid),missing=len(ss)-len(valid),absolute_command_mean_mm=float(ac.mean()),absolute_command_max_mm=float(ac.max()),absolute_difference_from_A_mean_mm=float(ab.mean()),absolute_difference_from_A_max_mm=float(ab.max()),
                difference_gt_0p1_count=int(np.sum(ab>.1)),difference_gt_0p3_count=int(np.sum(ab>.3)),difference_gt_0p6_count=int(np.sum(ab>.6)),skip_decision_changes=sum((r['action_A']=='skipped')!=(r['counterfactual_action']=='skipped') for r in valid),limit_decision_changes=sum((r['action_A']=='limit_rejected')!=(r['counterfactual_action']=='limit_rejected') for r in valid),
                mean_difference_over_claw_thickness=float(ab.mean()/.6),max_difference_over_claw_thickness=float(ab.max()/.6)))
    cw('correction_sensitivity_summary.csv',sstat)
    correlations=[];strata=[]
    variables=['recognized_base_Y_mm','adjusted_roll_deg','book_width_mm','reaching_tcp_roll_unwrapped_deg','reaching_tcp_pitch_deg','reaching_tcp_yaw_deg','total_x_offset_mm']
    for group,rs in groups.items():
        for metric in metrics[:2]:
            for v in variables:
                pairs=np.array([[r[v],r[metric]] for r in rs if finite(r[v]) and finite(r[metric])]);nonconstant=len(pairs)>1 and np.ptp(pairs[:,0])>1e-10 and np.ptp(pairs[:,1])>1e-10
                correlations.append(dict(group=group,depth_metric=metric,variable=v,n=len(pairs),pearson_r=float(np.corrcoef(pairs.T)[0,1]) if nonconstant else None,reason='' if nonconstant else 'constant_or_insufficient',interpretation='descriptive; repeated books/tasks and control-law dependence; not causal'))
            for variable in ['task_manual_success','attempt_program_status','task_has_retry','is_retry','book_id']:
                for value in sorted({str(r[variable]) for r in rs}):
                    subset=[r[metric] for r in rs if str(r[variable])==value];strata.append(dict(group=group,depth_metric=metric,stratification=variable,value=value,**stat(subset)))
    cw('depth_correlations.csv',correlations);cw('depth_strata.csv',strata)
    qq={name:dict(total=sum(r['region']==name for r in qrows),usable=sum(r['region']==name and r['usable'] for r in qrows),coverage=stat([r['positive_fraction'] for r in qrows if r['region']==name]),reasons=dict(Counter(x for r in qrows if r['region']==name for x in r['reasons'].split(';') if x))) for name in dict.fromkeys(r['region'] for r in qrows)}
    summary=dict(pilot=pilot,task_count=len(tasks),attempt_count=len(rows),groups={k:len(v) for k,v in groups.items()},source_hash_matches=len(sources),source_hash_mismatches=0,host_mismatches=[r['path'] for r in sources if not r['host_matches']],
        tcp_origin_camera_mm=tcp_cam.tolist(),camera_TCP_euclidean_distance_mm=float(np.linalg.norm(tcp_cam)),handeye_inverse_max_error=float(np.max(abs(H@inverse_stored-np.eye(4)))),
        mean_plane_ray_depth_mm=meanZ,median_plane_ray_depth_mm=medZ,plane_ray_within_initial_mask=sum(r['ray_intersection_within_initial_mask'] for r in rows),plane_missing=sum(not r['B_valid'] for r in rows),independent_depth=qq,
        max_initial_transform_reconstruction_error_mm=max(r['initial_transform_reconstruction_error_mm'] for r in rows),max_initial_capture_pose_reconstruction_error_mm=max(r['initial_capture_pose_reconstruction_error_mm'] for r in rows),
        max_command_formula_error_mm=max(r['command_formula_position_error_mm'] for r in rows),max_equation6_error_mm=max(r['equation6_reproduction_error_mm'] for r in rows),
        checks={k:stat([r[k] for r in rows]) for k in ['empirical_x_offset_mm','negative_total_x_offset_mm','reaching_command_actual_error_mm','reaching_to_pre_correction_position_change_mm','reaching_to_pre_correction_rotation_change_deg','optical_axis_to_insertion_angle_deg','plane_normal_to_optical_angle_deg','ray_intersection_nearest_saved_point_mm','plane_residual_rms_mm','target_signed_plane_residual_mm']},
        geometry_depth_statistics=statsrows,sensitivity_summary=sstat,
        statistical_note='Population SD ddof=0; percentile numpy linear; thresholds applied before rounding; 3 groups retained; no independence or causal inference.',
        environment=dict(python=sys.version,numpy=np.__version__,opencv=cv2.__version__))
    dump('summary.json',summary)
    if not pilot: figures(rows,sensitivity,summary)
    verify=[]
    for path,(size,h) in SEEN.items():
        b=(ROOT/path).read_bytes();h2=hashlib.sha256(b).hexdigest();verify.append(dict(path=path,bytes_before=size,bytes_after=len(b),sha256_before=h,sha256_after=h2,unchanged=h==h2 and size==len(b)))
    assert all(r['unchanged'] for r in verify);cw('input_integrity.csv',verify)
    print(json.dumps({k:summary[k] for k in ['attempt_count','groups','source_hash_mismatches','mean_plane_ray_depth_mm','median_plane_ray_depth_mm','max_initial_transform_reconstruction_error_mm','max_initial_capture_pose_reconstruction_error_mm','plane_missing','max_equation6_error_mm']},indent=2))

def figures(rows,sens,summary):
    os.environ['MPLCONFIGDIR']=str(OUT/'mplconfig')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({'figure.facecolor':'white','axes.facecolor':'white','font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    figdir=OUT/'figures';figdir.mkdir(exist_ok=True)
    def save(fig,name):
        fig.tight_layout();fig.savefig(figdir/(name+'.png'),dpi=220,facecolor='white');fig.savefig(figdir/(name+'.pdf'),facecolor='white');plt.close(fig)
    t=np.array([int(r['trial_id'])+.12*(r['attempt_id']-1) for r in rows]);za=np.array([r['A_target_point_depth_mm'] for r in rows]);zb=np.array([r['B_TCP_ray_plane_depth_mm'] for r in rows]);isretry=np.array([r['is_retry'] for r in rows]);roll=np.array([r['adjusted_roll_deg'] for r in rows]);yy=np.array([r['recognized_base_Y_mm'] for r in rows])
    fig,ax=plt.subplots(figsize=(8.2,4.7));ax.scatter(t,za,s=16,label='Propagated target point',alpha=.7);ax.scatter(t,zb,s=19,marker='x',label='Plane / TCP-ray intersection');ax.axhline(185,color='black',ls='--',label='Fixed 185 mm');ax.set(xlabel='Task number (retry offset for visibility)',ylabel='Estimated camera depth Z (mm)');ax.set_title('Post-reaching geometry from initial recognition (113 attempts)',pad=36);ax.legend(fontsize=8,ncol=3,loc='lower center',bbox_to_anchor=(.5,1.01));k=int(np.argmax(zb));ax.annotate('032 / A1',(t[k],zb[k]),xytext=(t[k]+7,zb[k]-.5),arrowprops={'arrowstyle':'-','lw':.7},fontsize=8);save(fig,'01_depth_by_task')
    fig,ax=plt.subplots(figsize=(6.5,4));bins=np.linspace(min(za.min(),zb.min(),185)-.5,max(za.max(),zb.max())+.5,20);ax.hist(zb,bins=bins,alpha=.65,label='Plane / TCP ray');ax.hist(za,bins=bins,histtype='step',lw=1.8,label='Target point');ax.axvline(185,color='black',ls='--',label='185 mm');ax.set(xlabel='Estimated camera depth Z (mm)',ylabel='Attempts',title='Geometric estimates, not final measured depth');ax.legend();save(fig,'02_depth_histogram')
    for x,xlabel,name in [(yy,'Recognized target base Y (mm)','03_depth_vs_shelf_y'),(roll,'Adjusted reaching roll (deg)','04_depth_vs_roll')]:
        fig,ax=plt.subplots(figsize=(6.5,4));ax.scatter(x,za,s=15,label='Target point',alpha=.7);ax.scatter(x,zb,s=22,marker='x',label='Plane / TCP ray');ax.axhline(185,color='black',ls='--');ax.set(xlabel=xlabel,ylabel='Estimated camera depth Z (mm)');ax.legend();save(fig,name)
    fig,ax=plt.subplots(figsize=(7.2,4));cols=['C_forward_normal_clearance_mm','D_insertion_direction_clearance_mm','E_optical_axis_clearance_mm'];ax.boxplot([[r[k] for r in rows] for k in cols],tick_labels=['Surface normal','Insertion (+base X)','Optical axis (+camera Z)'],showmeans=True);ax.axhline(7,color='black',ls='--',label='7 mm hypothesis');ax.set(ylabel='Estimated TCP-to-plane clearance (mm)',title='Positive toward the fitted spine plane');ax.legend();save(fig,'05_tcp_plane_clearance')
    sr=[r for r in sens if r['condition']=='C_attempt_plane_ray'];a=np.array([r['saved_command_mm'] for r in rows]);c=np.array([r['command_mm'] for r in sr]);diff=c-a
    fig,ax=plt.subplots(figsize=(5.4,5));ax.scatter(a,c,s=22,c=np.where(isretry,'#d95f02','#1f77b4'));limits=[min(a.min(),c.min())-.3,max(a.max(),c.max())+.3];ax.plot(limits,limits,'k--',label='Equal command');ax.set(xlim=limits,ylim=limits,xlabel='Command with fixed 185 mm (mm)',ylabel='Command with estimated ray depth (mm)',title='Depth-only command sensitivity');ax.legend(handles=[Line2D([],[],color='black',ls='--',label='Equal command'),Line2D([],[],color='#1f77b4',marker='o',ls='',label='First attempt'),Line2D([],[],color='#d95f02',marker='o',ls='',label='Retry')],fontsize=8);ax.set_aspect('equal');save(fig,'06_correction_comparison')
    fig,axes=plt.subplots(1,2,figsize=(9,3.8));axes[0].hist(diff,bins=20,color='#377eb8');axes[0].axvline(0,color='black',ls='--');axes[0].set(xlabel='Signed command change C - A (mm)',ylabel='Attempts');axes[1].hist(abs(diff),bins=18,color='#377eb8');
    for value,color in [(.1,'#e69f00'),(.3,'#d55e00'),(.6,'black')]:axes[1].axvline(value,color=color,ls='--',label=f'{value:.1f} mm')
    axes[1].set(xlabel='Absolute command change (mm)',ylabel='Attempts');axes[1].legend(fontsize=8);fig.suptitle('Command sensitivity; not residual positioning error');save(fig,'07_command_difference')
    # Coordinate-consistent Y-Z section; claw location is intentionally not invented.
    fig,(ax,notes)=plt.subplots(1,2,figsize=(10,4.8),gridspec_kw={'width_ratios':[1.5,1]});q=np.array(summary['tcp_origin_camera_mm']);z=summary['mean_plane_ray_depth_mm'];end=q*z/q[2]
    ax.plot([0,end[2]],[0,end[1]],color='#555555',ls=':',label='TCP projection ray');ax.scatter([0],[0],c='black',s=45);ax.annotate('Camera optical center',(0,0),xytext=(8,8),textcoords='offset points');ax.scatter([q[2]],[q[1]],c='#377eb8',s=48);ax.annotate('TCP origin\n(calibration-derived)',(q[2],q[1]),xytext=(-120,-35),textcoords='offset points',arrowprops={'arrowstyle':'-','color':'#377eb8'});
    ax.axvline(185,color='#e69f00',ls='--',label='185 mm setting');ax.plot([z,z],[-125,12],color='#4daf4a',lw=2,label='Spine depth (estimated mean)');ax.scatter([end[2]],[end[1]],c='#4daf4a',marker='x',s=50)
    ax.annotate('',xy=(q[2],-45),xytext=(0,-45),arrowprops={'arrowstyle':'<->','color':'#377eb8'});ax.text(65,-42,f'TCP Z = {q[2]:.3f} mm',color='#377eb8',fontsize=9)
    ax.set(xlim=(-8,220),ylim=(-140,30),xlabel='Camera Z (mm)',ylabel='Camera Y (mm)',title='Schematic Y-Z section');ax.legend(loc='lower left',fontsize=7)
    notes.axis('off');notes.text(0,1,'Evidence classes\n\nCalibration-derived (blue):\nTCP origin relative to camera.\n\nConfigured (orange):\nFixed conversion depth = 185 mm.\n\nGeometric estimate (green):\nInitial spine plane propagated using\nsaved TCP poses; static-book model.\nA vertical line is schematic only.\n\nUnverified (not positioned):\nPhysical fixed-claw tip / TCP offset.\nNo direct gap measurement is claimed.\n\nUser-supplied dimension:\nEach claw thickness = 0.6 mm.',va='top',fontsize=10)
    save(fig,'08_camera_tcp_spine_geometry')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--pilot',action='store_true');args=ap.parse_args();main(args.pilot)
