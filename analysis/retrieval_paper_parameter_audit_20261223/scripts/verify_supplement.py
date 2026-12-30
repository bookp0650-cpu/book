#!/usr/bin/env python3
"""Supplementary static/saved-data checks; no application imports or device use."""
from pathlib import Path
import argparse, ast, csv, hashlib, json, math, subprocess
import numpy as np
from audit_saved_parameters import ROOT,OFF,FORM,SNAP,read,blob,rows,save,writecsv,READS,ast_function

def rxyz(v):
    r,p,y=v;cr,sr=math.cos(r),math.sin(r);cp,sp=math.cos(p),math.sin(p);cy,sy=math.cos(y),math.sin(y)
    return np.array([[cy,-sy,0],[sy,cy,0],[0,0,1]]) @ np.array([[cp,0,sp],[0,1,0],[-sp,0,cp]]) @ np.array([[1,0,0],[0,cr,-sr],[0,sr,cr]])

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);out=ap.parse_args().output.resolve()
    orig=rows(out/'evidence_files_sha256.csv');READS.clear()
    conditions=read(FORM/'experiment_conditions.json')['conditions']
    source=rows(out/'source_provenance.csv');READS.pop(str(out/'source_provenance.csv'),None)
    for r in source:
        r['fixed_manifest_sha256']=conditions['source_sha256'].get(r['relative_path'])
        r['snapshot_matches_fixed_manifest']=r['snapshot_sha256']==r['fixed_manifest_sha256']
        origin=json.loads(r['source_origin']);r['snapshot_matches_origin']=r['snapshot_sha256']==origin.get('sha256')
    writecsv(out/'source_provenance.csv',source)
    extra=[];settings=[]
    old=rows(OFF/'book_inclination.csv')
    data=[('recognition',r['case_id'],'',Path(r['artifact_dir'])) for r in rows(OFF/'full/recognition_results.csv')]
    data += [('retrieval',r['trial_id'],r['attempt_id'],Path(r['capture_path'])) for r in rows(FORM/'attempts.csv')]
    T=np.array(read(SNAP/'xarm7/handeye_pairs/handeye_T_tcp_cam_20261026_233751.json')['T_cam_tcp'])
    for ds,i,a,d in data:
        core=read(d/'offline_recognition_result.json')
        for f in ['ocr_result_0deg.json','ocr_result_p030.json','ocr_result_m030.json']:
            x=read(d/f);x=x.get('res',x)
            settings.append(dict(dataset=ds,id=i,attempt_id=a,file=f,recognition_confidence_threshold=x.get('text_rec_score_thresh'),
                model_settings=json.dumps(x.get('model_settings'),ensure_ascii=False),source=str(d/f)))
        if ds=='retrieval':
            c=read(d/'attempt_result.json')['correction'];reach=read(d/'experiment_tcp_reaching.json')
            rot=rxyz(c['planning_pose_mm_rad'][3:]);gamma=(rot@T[:3,:3])[1,0]
            capture_rot=rxyz(reach['approach_pose_before_motion'][3:])@T[:3,:3]
            extra.append(dict(trial_id=i,attempt_id=a,saved_gamma=c['camera_plus_x_in_robot_y'],gamma_from_snapshot=gamma,
                gamma_error=abs(gamma-c['camera_plus_x_in_robot_y']),capture_camera_X_robot_Y=capture_rot[1,0],
                capture_camera_Y_robot_Z=capture_rot[2,1],capture_camera_Z_robot_X=capture_rot[0,2]))
    writecsv(out/'ocr_confidence_check.csv',settings);writecsv(out/'coordinate_transform_check.csv',extra)
    shared=SNAP/'detection/pro_handbook/sam_py_demo'
    private=SNAP/'captures/thesis/manip_100test/script/formal75'
    funcs=[]
    for common,formal,names in [('get_book_points_sam3_refined_median_depth.py','experiment_median.py',['_depth_and_pca','_target_longitudinal_log','run_capture_and_pca_offline_sam3_refined_median_depth']),
         ('get_book_points_sam3_refined_sam2_width.py','experiment_width.py',['run_capture_and_pca_offline_sam3_refined_sam2_width'])]:
        for name in names:
            funcs.append(dict(common=str(shared/common),formal=str(private/formal),function=name,
                ast_identical=ast_function(shared/common,name)==ast_function(private/formal,name)))
    writecsv(out/'private_common_function_comparison.csv',funcs)
    # Hash library source inspected for mathematical definitions; current evidence only.
    lib=ROOT/'.pro_hand_book_fixed/lib/python3.10/site-packages/rapidfuzz'
    for f in ['__init__.py','fuzz.py','fuzz_py.py','distance/Indel_py.py','distance/LCSseq_py.py']:
        blob(lib/f)
    for f in (lib.parent/'rapidfuzz-3.14.5.dist-info').glob('METADATA'):blob(f)
    blob(ROOT/'Retrieval_integration_SAM3.py');blob(OFF/'analyze.py')
    for f in ['launch.py','snapshot_provenance.json','README.md']:blob(Path(str(FORM)+'_runtime')/f)
    # Boundary examples are numerical documentation, never commands to a device.
    boundary=[]
    for alpha in [-180,-110,-90,-80,0,80,90,110,180]:
        phi=-(alpha-90) if alpha>90 else (-(alpha+90) if alpha < -90 else 0)
        theta=alpha%180-90
        boundary.append(dict(raw_roll_deg=alpha,tilt_mod180_deg=theta,adjusted_branch_deg=phi,
            relation_exact=theta==-phi,reachable_with_nonzero_xy_pc1_x_nonpositive=abs(alpha)>=90))
    writecsv(out/'angle_boundary_examples.csv',boundary)
    outsummary=dict(ocr_raw_angle_files=len(settings),text_rec_score_thresholds=sorted(set(r['recognition_confidence_threshold'] for r in settings)),
        snapshot_manifest_matches=sum(r['snapshot_matches_fixed_manifest'] for r in source),snapshot_manifest_total=len(source),
        original_recognition_inclination=dict(min=min(old,key=lambda r:float(r['inclination_camera_xy_deg'])),max=max(old,key=lambda r:float(r['inclination_camera_xy_deg']))),
        max_gamma_error=max(r['gamma_error'] for r in extra),gamma_range=[min(r['saved_gamma'] for r in extra),max(r['saved_gamma'] for r in extra)],
        capture_axis_correspondence={key:[min(r[key] for r in extra),max(r[key] for r in extra)] for key in ['capture_camera_X_robot_Y','capture_camera_Y_robot_Z','capture_camera_Z_robot_X']},
        function_comparison=funcs)
    save(out/'supplement_summary.json',outsummary)
    combined={r['path']:r for r in orig};combined.update(READS)
    writecsv(out/'evidence_files_sha256.csv',list(combined.values()))
    changed=[p for p,r in combined.items() if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=r['sha256']]
    verification=json.loads((out/'verification.json').read_text());verification.update(inputs_unchanged=not changed,changed_inputs=changed,files_checked=len(combined),
        all_639_ocr_recognition_thresholds_zero=outsummary['text_rec_score_thresholds']==[0.0],all_snapshot_files_match_fixed_manifest=all(r['snapshot_matches_fixed_manifest'] for r in source))
    now=subprocess.check_output(['git','status','--short','--untracked-files=no'],cwd=ROOT)
    (out/'git_status_after.txt').write_bytes(now)
    if (out/'git_status_before.txt').exists():verification['tracked_git_status_unchanged']=now==(out/'git_status_before.txt').read_bytes()
    save(out/'verification.json',verification)
    print(json.dumps(outsummary,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
