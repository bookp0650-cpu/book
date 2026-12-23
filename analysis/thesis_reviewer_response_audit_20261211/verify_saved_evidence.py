#!/usr/bin/env python3
"""Verify saved masks, source snapshots and earliest executions; never infer or control hardware."""
import argparse, csv, hashlib, io, json, math, statistics, subprocess
from pathlib import Path
import numpy as np
from PIL import Image

ROOT=Path('/home/book/pro_book_SAM3/pro_hand_book_python')
ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
OUT=args.output.resolve();manifest={}
def read(p):
    p=ROOT/p if not Path(p).is_absolute() else Path(p)
    b=p.read_bytes();manifest[str(p)]={'path':str(p),'size':len(b),'sha256':hashlib.sha256(b).hexdigest()};return b
def js(p):return json.loads(read(p))
def rows(p):return list(csv.DictReader(io.StringIO(read(p).decode('utf-8-sig'))))
def save(n,d):
    with (OUT/n).open('x',encoding='utf-8') as f:json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False)
def csvsave(n,rr):
    keys=list(dict.fromkeys(k for r in rr for k in r))
    with (OUT/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rr)
def image(p,rgb=False):
    im=Image.open(io.BytesIO(read(p)));return np.array(im.convert('RGB' if rgb else 'L'))
def stats(v):
    a=[float(x) for x in v if x is not None]
    return dict(n=len(a),mean=statistics.mean(a) if a else None,median=statistics.median(a) if a else None,
        min=min(a) if a else None,max=max(a) if a else None,population_sd=statistics.pstdev(a) if a else None)

mask_checks=[]
for r in rows('captures/thesis/ROC/ret/results/trials.csv'):
    fallback=ROOT/'captures/thesis/ROC/ret/captures'/r['trial_id']
    gtpath=r['gt_mask_path'] or fallback/'gt_mask.png'
    predpath=r['artificial_mask_path'] or fallback/'artificial_mask.png'
    gt=image(gtpath)>0; pred=image(predpath)>0
    assert gt.shape==pred.shape and np.any(gt)
    iou=float(np.sum(gt&pred)/np.sum(gt|pred))
    mask_checks.append(dict(dataset='ROC75',id=r['trial_id'],stored_iou=float(r['actual_iou']),recomputed_iou=iou,
        difference=iou-float(r['actual_iou']),gt_path=str(gtpath),mask_path=str(predpath),
        reference_fallback=not bool(r['gt_mask_path'])))
read('captures/thesis/ret/thesis_ret/labelmap.txt')
for r in rows('analysis/recognition_offline_current_20261210/recognition_results.csv'):
    gtpath=ROOT/'captures/thesis/ret/thesis_ret/SegmentationClass'/f"{r['case_id']}_rgb.png"
    gp=image(gtpath,True);gt=np.all(gp==[189,233,64],axis=2);assert np.any(gt)
    predpath=Path(r['artifact_dir'])/'selected_mask_refined.png';pred=image(predpath)>0
    iou=float(np.sum(gt&pred)/np.sum(gt|pred))
    mask_checks.append(dict(dataset='recognition90',id=r['case_id'],stored_iou=float(r['iou']),recomputed_iou=iou,
        difference=iou-float(r['iou']),gt_path=str(gtpath),mask_path=str(predpath)))
csvsave('saved_mask_iou_verification.csv',mask_checks)
assert all(abs(r['difference'])<1e-12 for r in mask_checks)

M=ROOT/'captures/thesis/manip_100test'
current=rows(M/'results.csv'); historical={r['trial_id']:Path(r['capture_path']) for r in current}
for folder in ['partial_reset_021_025_20261209_173223','partial_reset_061_066_20261209_211111']:
    for p in (M/'backups'/folder/'original_trials').iterdir():historical[p.name[:3]]=p
pre=M/'backups/correction_098_099_20261209_222129'
for tid in ['098','099']:historical[tid]=pre/f'original_{tid}_trial'
historical_attempts=[]
for tid,p in sorted(historical.items()):
    g=js(p/'result.json'); final=(g.get('result') or {}).get('manual_success')
    if tid=='098':final=0
    for a in g['attempts']:
        row=a['row']; d=p/str(row['attempt_id']);geo=d/'sam3_refined_sam2_width_result.json'
        if not geo.exists() and row.get('original_capture_path'):
            geo=Path(row['original_capture_path'])/'sam3_refined_sam2_width_result.json'
        target=js(geo).get('target_longitudinal',{}) if geo.exists() else {}
        cmd=row.get('commanded_delta_y_mm')
        historical_attempts.append(dict(trial_id=tid,attempt_id=row['attempt_id'],timestamp=row['timestamp'],
            phase=g['phase'],program_status=row['program_status'],final_manual_success=final,
            first_attempt=row['attempt_id']==1,command_mm=cmd,actual_y_mm=row.get('actual_delta_y_mm'),
            correction_status=row.get('correction_status'),estimated_tilt_deg=target.get('book_tilt_camera_xy_deg'),
            target_height_m=target.get('target_height_m'),source=str(d),geometry_source=str(geo),
            attempt_success=(final if row['attempt_id']==len(g['attempts']) else 0),
            command_over_limit_from_error_message=(tid=='066' and '-11.14 mm' in str(row.get('failure_reason')))))
csvsave('historical_attempt_geometry.csv',historical_attempts)
hs=[];hbins=[];hcbins=[]
for scope,rs in [('earliest_execution_all_attempts',historical_attempts),('earliest_execution_first_attempts',[r for r in historical_attempts if r['first_attempt']])]:
    for key in ['command_mm','actual_y_mm','estimated_tilt_deg']:
        vals=[abs(r[key]) for r in rs if r[key] is not None]
        hs.append(dict(scope=scope,metric='abs_'+key,**stats(vals),total_rows=len(rs),
            note='旧025/066の未確定値を含む計測量。未記録指令をエラー文字列の丸め値から補完しない'))
    hs.append(dict(scope=scope,metric='over_10mm_abort_from_message',n=sum(r['command_over_limit_from_error_message'] for r in rs),total_rows=len(rs)))
    hs.append(dict(scope=scope,metric='signed_estimated_tilt_deg',**stats([r['estimated_tilt_deg'] for r in rs]),total_rows=len(rs)))
    hs.append(dict(scope=scope,metric='motion_completed',n=sum(r['correction_status']=='completed' for r in rs),total_rows=len(rs)))
    hs.append(dict(scope=scope,metric='command_below_0_10',n=sum(r['command_mm'] is not None and abs(r['command_mm'])<.1 for r in rs),total_rows=len(rs)))
    for lo,hi in [(0,.1),(.1,.5),(.5,1),(1,2),(2,3),(3,math.inf)]:
        valid=[abs(r['actual_y_mm']) for r in rs if r['actual_y_mm'] is not None];n=sum(lo<=x<hi for x in valid)
        hcbins.append(dict(scope=scope,bin_mm=f'[{lo},{hi})',n=n,denominator=len(valid),fraction=n/len(valid)))
    for lo,hi in [(0,5),(5,10),(10,15),(15,20),(20,math.inf)]:
        rr=[r for r in rs if r['estimated_tilt_deg'] is not None and lo<=abs(r['estimated_tilt_deg'])<hi]
        known=[r for r in rr if r['attempt_success'] is not None];fk=[r for r in rr if r['final_manual_success'] is not None]
        hbins.append(dict(scope=scope,bin_deg=f'[{lo},{hi})',geometry_count=len(rr),known_attempt_outcomes=len(known),
            attempt_success=sum(r['attempt_success'] for r in known),attempt_success_rate=sum(r['attempt_success'] for r in known)/len(known) if known else None,
            pending_outcomes=len(rr)-len(known),known_final_outcomes=len(fk) if scope.endswith('first_attempts') else None,
            final_success_rate=sum(r['final_manual_success'] for r in fk)/len(fk) if fk and scope.endswith('first_attempts') else None,
            note='率の分母は判定確定数。Pendingを失敗または成功に補完しない'))
csvsave('historical_geometry_summary.csv',hs)
csvsave('historical_correction_bins.csv',hcbins)
csvsave('historical_inclination_bins.csv',hbins)

# Snapshot source evidence, with exact line numbers and hashes, is kept local.
files=[
 'captures/thesis/manip_100test/script/retrieval_100test.py',
 'captures/thesis/manip_100test/script/retrieval_100test_worker.py',
 'captures/thesis/manip_100test/script/experiment_runtime.py',
 'captures/thesis/manip_100test/script/experiment_recognition.py',
 'captures/thesis/manip_100test/script/experiment_tracking.py',
 'captures/thesis/manip_100test/script/retry_capture.py',
 'captures/thesis/manip_100test/script/experiment_arm.py',
 'captures/thesis/manip_100test/backups/test_run_20261209_152105/script/retrieval_100test_worker.py',
 'captures/thesis/manip_100test/backups/test_run_20261209_152105/script/experiment_runtime.py',
 'captures/thesis/manip_100test/script/experiment_history_20261209_211111_restart_061.json',
 'captures/thesis/manip_100test/script/experiment_history_20261209_222129_correction_098_099.json',
 'detection/pro_handbook/sam_py_demo/get_book_points_sam3_refined_median_depth.py',
 'detection/pro_handbook/sam_py_demo/get_book_points_sam3_refined_sam2_width.py',
 'detection/pro_handbook/sam_py_demo/get_book_points_no_mask_merge_no_side_filter.py',
 'detection/pro_handbook/sam_py_demo/modules/grip_point.py',
 'detection/pro_handbook/thesis/thesis_ret.py','Retrieval_integration_ROC.py','Retrieval_integration.yaml',
 'xarm7/control/xarm7.py','Dynamixel_win_pro_hand_book/config/Dynamixel_config.yaml',
 'Dynamixel_win_pro_hand_book/HandBook_Retrieval.py',
 'detection/pro_handbook/sam3_runtime/models/candidates/sam3_bookspine_expE_ck16/sam3_bookspine_expE_ck16_inference.metadata.json',
 'detection/pro_handbook/sam3_runtime/service/settings.py']
with (OUT/'source_evidence.txt').open('x',encoding='utf-8') as f:
    for p in files:
        text=read(p).decode();f.write('\nFILE '+p+'\nSHA256 '+manifest[str(ROOT/p)]['sha256']+'\n')
        f.write(''.join(f'{i:5}: {line}\n' for i,line in enumerate(text.splitlines(),1)))
source_history=[]
exp=js(M/'experiment.json')
history=js(M/'script/experiment_history_20261209_211111_restart_061.json')
for p in sorted(M.rglob('retrieval_100test_worker.py')):
    b=read(p);h=hashlib.sha256(b).hexdigest()
    source_history.append(dict(path=str(p),sha256=h,matches_initial_experiment_hash=h==exp['worker_sha256'],
        matches_restart061_hash=h==history['script_sha256']['retrieval_100test_worker.py']))
csvsave('worker_snapshot_hashes.csv',source_history)

# Examine all target-height values in saved retrieval geometry, including archives.
height_inventory=[]
for root in [M,ROOT/'captures/retrieval',ROOT/'analysis/recognition_offline_current_20261210']:
    for p in root.rglob('sam3_refined_sam2_width_result.json'):
        j=js(p); t=j.get('target_longitudinal',{})
        height_inventory.append(dict(path=str(p),target_height_m=t.get('target_height_m'),
            query=j.get('query'),data_role='archive_or_duplicate' if '/backups/' in str(p) else 'saved_geometry'))
csvsave('saved_target_height_inventory.csv',height_inventory)

shelf=[]
for r in current:
    d=Path(r['capture_path'])/'1'
    intr=js(d/'camera_intrinsics.json') if (d/'camera_intrinsics.json').exists() else {}
    meta=js(d/'realsense_capture_metadata.json') if (d/'realsense_capture_metadata.json').exists() else {}
    geo=js(d/'sam3_refined_sam2_width_result.json') if (d/'sam3_refined_sam2_width_result.json').exists() else {}
    z=geo.get('width_info',{}).get('representative_depth_m');fx=intr.get('fx')
    shelf.append(dict(trial_id=r['trial_id'],fx=fx,fy=intr.get('fy'),cx=intr.get('ppx',intr.get('cx')),
        cy=intr.get('ppy',intr.get('cy')),depth_scale_m=meta.get('depth_scale'),representative_depth_m=z,
        approximate_mm_per_horizontal_pixel=1000*z/fx if z and fx else None,
        target_height_m=geo.get('target_longitudinal',{}).get('target_height_m'),
        all_instance_masks=(d/'sam3_service_masks.npz').exists(),
        actual_physical_gap_mm=None,physical_gap_reason='隣接面の真値・爪掃引体積・接触記録なし',source=str(d)))
csvsave('shelf_saved_data_inventory.csv',shelf)
changed=[p for p,x in manifest.items() if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=x['sha256']]
save('supplemental_input_manifest.json',list(manifest.values()))
save('supplemental_verification.json',dict(mask_checks=len(mask_checks),max_mask_iou_difference=max(abs(r['difference']) for r in mask_checks),
    historical_attempts=len(historical_attempts),historical_summary=hs,
    target_height_inventory_count=len(height_inventory),
    input_files=len(manifest),changed=changed,hardware_imports=False,inference=False))
assert not changed
print(json.dumps(dict(mask_checks=len(mask_checks),input_files=len(manifest),geometry_records=len(height_inventory),changed=changed),ensure_ascii=False))
