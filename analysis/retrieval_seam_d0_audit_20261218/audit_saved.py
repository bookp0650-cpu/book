#!/usr/bin/env python3
"""Read-only saved-data audit. Never imports project, SDK, ROS or camera modules.
Outputs are confined to this script's new audit directory. No seam replay.
Dependencies: Python standard library, numpy, cv2 (image files/morphology only).
"""
from pathlib import Path
import csv
import hashlib
import json
import math
import sys
from collections import Counter
import numpy as np
import cv2

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
RUN = ROOT / 'captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515'
RUNTIME = Path(str(RUN) + '_runtime')
SCRIPT = ROOT / 'captures/thesis/manip_100test/script/formal75'
seen = {}

def track(p):
    p = Path(p)
    b = p.read_bytes()
    seen[str(p.relative_to(ROOT))] = (len(b), hashlib.sha256(b).hexdigest())
    return b

def js(p):
    return json.loads(track(p))

def csvread(p):
    return list(csv.DictReader(track(p).decode('utf-8-sig').splitlines()))

def writecsv(name, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

def stats(v):
    v = np.asarray(v, float)
    return dict(n=len(v), mean=float(v.mean()), median=float(np.median(v)),
                population_sd=float(v.std(ddof=0)), minimum=float(v.min()), maximum=float(v.max())) if len(v) else dict(n=0, mean=None, median=None, population_sd=None, minimum=None, maximum=None)

def summarize_depth(rows):
    good = [r for r in rows if r['depth_usable']]
    z = [r['representative_depth_mm'] for r in good]
    return dict(total=len(rows), files_missing=sum(bool(r.get('missing_files')) for r in rows),
                usable=len(good), rejected=len(rows)-len(good),
                rejection_reasons=dict(Counter(x for r in rows for x in r['rejection_reasons'].split(';') if x)),
                depth_mm=stats(z), abs_difference_from_185_mm=stats([abs(x-185) for x in z]),
                signed_correction_difference_mm=stats([r['sensitivity_delta_mm'] for r in good]),
                absolute_correction_difference_mm=stats([abs(r['sensitivity_delta_mm']) for r in good]),
                diagnostic_candidate_median_mm_NOT_validated_depth=stats([r['candidate_median_mm'] for r in rows if r.get('candidate_median_mm') is not None]),
                positive_fraction_in_roi=stats([r['positive_fraction'] for r in rows if 'positive_fraction' in r]))

def main():
    cond = js(RUN / 'experiment_conditions.json')
    for p in [RUNTIME/'launch.py', RUNTIME/'snapshot_provenance.json', RUNTIME/'README.md']:
        track(p)
    sources = []
    for name, expected in cond['conditions']['source_sha256'].items():
        p = ROOT/name
        if name in ('detection/pro_handbook/sam_py_demo/Storage_SAM3_image_merge.py', 'Dynamixel_win_pro_hand_book/config/Dynamixel_config.yaml'):
            p = RUNTIME/'frozen'/Path(name).name
        actual = hashlib.sha256(track(p)).hexdigest() if p.is_file() else None
        sources.append(dict(manifest_path=name, effective_path=str(p.relative_to(ROOT)), expected_sha256=expected, actual_sha256=actual, matches=actual==expected))
    writecsv('source_hashes.csv', sources)
    assert all(r['matches'] for r in sources)
    attempts = csvread(RUN/'attempts.csv')
    results = csvread(RUN/'results.csv')
    assert len(results)==100 and {int(r['trial_id']) for r in results}==set(range(1,101))
    assert len(attempts)==113 and len({(r['trial_id'],r['attempt_id']) for r in attempts})==113
    assert sum(int(r['attempt_count']) for r in results)==113
    assert len({r['original_capture_path'] for r in attempts})==113
    for r in results:
        assert len([a for a in attempts if a['trial_id']==r['trial_id']])==int(r['attempt_count'])
        assert r['manual_success'] in ('0','1')
        journal=js(Path(r['capture_path'])/'result.json')
        assert journal['phase']=='recorded' and journal['trial_id']==r['trial_id']
        assert len(journal['attempts'])==int(r['attempt_count'])
    launch_records=[]
    for p in sorted((RUN/'launches').glob('*.json')):
        j=js(p)
        if 'conditions_sha256' in j:
            assert j['conditions_sha256']==hashlib.sha256(track(RUN/'experiment_conditions.json')).hexdigest()
            launch_records.append(dict(path=str(p.relative_to(ROOT)), **j))
    seam, depth, checks = [], [], []
    for row in attempts:
        p=Path(row['capture_path'])
        assert p.is_relative_to(RUN/'trials')
        t=p/'tracking'
        key=dict(trial_id=row['trial_id'], attempt_id=row['attempt_id'], correction_status=row['correction_status'], capture_path=str(p.relative_to(ROOT)))
        ref=js(t/'reference_error_mm.json')
        cor=js(t/'reprojection_y_correction.json')
        e=ref.get('edge_refinement')
        status=('unknown' if not e else 'not_executed' if e.get('reason')=='disabled' else 'accepted' if e.get('accepted') else 'rejected' if 'accepted' in e else 'unknown')
        seam.append(dict(**key, classification=status, record_source=str((t/'reference_error_mm.json').relative_to(ROOT)),
                         **{k:e.get(k) if e else None for k in ('reason','accepted','candidate_offset_px','offset_px','contrast','block_support','score_margin','sampled_rows')},
                         saved_error_px=ref['signed_mean_perpendicular_distance_px'], saved_raw_error_px=ref['raw_signed_gap_px']))
        pred=np.sign(cor['camera_plus_x_in_robot_y'])*ref['fixed_depth_mm']*ref['signed_mean_perpendicular_distance_px']/ref['camera_fx_px']/abs(cor['cos_reaching_adjusted_roll'])
        checks.append(dict(**key, d0_mm=ref['fixed_depth_mm'], fx_px=ref['camera_fx_px'], adjusted_roll_deg=cor['reaching_adjusted_roll_deg'],
                           gamma=cor['camera_plus_x_in_robot_y'], equation6_recomputed_from_saved_scalars_mm=float(pred), saved_command_mm=float(row['commanded_delta_y_mm']),
                           absolute_equation_difference_mm=abs(float(pred)-float(row['commanded_delta_y_mm'])),
                           tcp_u_display=ref['tcp_projection']['uv_display_px'][0], tcp_v_display=ref['tcp_projection']['uv_display_px'][1]))
        required=['raw/99_final.npz','raw/99_final_rgb.png','raw/99_final_mask.png','raw/99_final.json','post_reaching_capture.json','final_rectangle_fit.json']
        missing=[f for f in required if not (t/f).is_file()]
        drow=dict(**key, missing_files=';'.join(missing), depth_usable=False, representative_depth_mm=None, sensitivity_delta_mm=None, rejection_reasons='')
        if missing:
            drow['rejection_reasons']='missing_files'; depth.append(drow); continue
        for f in required: track(t/f)
        meta=js(t/'post_reaching_capture.json'); raw=js(t/'raw/99_final.json'); fit=js(t/'final_rectangle_fit.json')
        rgb=cv2.imread(str(t/'raw/99_final_rgb.png'),cv2.IMREAD_COLOR)
        mask=cv2.imread(str(t/'raw/99_final_mask.png'),cv2.IMREAD_GRAYSCALE)>0
        with np.load(t/'raw/99_final.npz',allow_pickle=False) as z: dep=z['depth_mm'].copy()
        reasons=[]
        if not (rgb.shape[:2]==mask.shape==dep.shape==(meta['camera_intrinsics']['height'],meta['camera_intrinsics']['width'])): reasons.append('shape_mismatch')
        if raw['coordinate_frame']!='unflipped_camera_rgb' or fit['saved_image_flip_code']!=-1: reasons.append('coordinate_mismatch')
        if meta['capture_error'] is not None or meta['post_stop_rgb_depth_pairs']<meta['required_pairs'] or meta['final_pair_read_monotonic_ns']<=meta['stop_requested_monotonic_ns']: reasons.append('capture_provenance_invalid')
        if meta!=ref['post_reaching_capture']: reasons.append('metadata_mismatch')
        if raw['status']!='TRACKING': reasons.append('tracking_invalid')
        if abs(meta['realsense_timestamps_rgb_depth_ms'][0]-meta['realsense_timestamps_rgb_depth_ms'][1])>1000/15/2:
            reasons.append('rgb_depth_timestamp_gap_above_half_frame')
        # Audit-only ROI, identical for all 113 attempts; no tuning toward 185 mm.
        # Erode mask by 5 px; retain y 15th--85th percentiles and middle 60% of each row.
        yy,xx=np.nonzero(mask); ylo,yhi=np.percentile(yy,[15,85]); roi=cv2.erode(mask.astype('uint8'),np.ones((11,11),'uint8'),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
        grid=np.indices(mask.shape)[0]; roi &= (grid>=ylo)&(grid<=yhi)
        for y in range(mask.shape[0]):
            xs=np.flatnonzero(mask[y])
            if len(xs):
                lo=xs[0]+.2*(xs[-1]-xs[0]); hi=xs[0]+.8*(xs[-1]-xs[0])
                roi[y,:int(math.ceil(lo))]=False; roi[y,int(math.floor(hi))+1:]=False
        n=int(roi.sum()); finite=np.isfinite(dep); positive=roi & finite & (dep>0) & (dep<65535)
        v=dep[positive].astype(float); frac=len(v)/n if n else 0
        candidate=float(np.median(v)) if len(v) else None
        mad=float(np.median(abs(v-candidate))) if len(v) else None
        band=max(5.,3*1.4826*mad) if mad is not None else None
        retained=positive & (abs(dep-candidate)<=band) if candidate is not None else np.zeros_like(roi)
        rv=dep[retained].astype(float)
        rows_total=int(np.count_nonzero(roi.sum(axis=1))); rows_supported=int(np.count_nonzero(retained.sum(axis=1)>=3))
        # Quality gates describe audit usability, not the formal runtime algorithm.
        if n<200: reasons.append('roi_too_small')
        if frac<.50: reasons.append('positive_coverage_below_50pct')
        if len(rv)<200: reasons.append('retained_points_below_200')
        if len(v) and len(rv)/len(v)<.70: reasons.append('robust_inlier_fraction_below_70pct')
        if rows_total and rows_supported/rows_total<.50: reasons.append('supported_rows_below_50pct')
        if len(rv) and np.percentile(rv,90)-np.percentile(rv,10)>30: reasons.append('robust_p90_p10_above_30mm')
        drow.update(capture_timestamp=meta['capture_timestamp'], frame_rgb=meta['frame_numbers_rgb_depth'][0],frame_depth=meta['frame_numbers_rgb_depth'][1],
                    timestamp_rgb_ms=meta['realsense_timestamps_rgb_depth_ms'][0], timestamp_depth_ms=meta['realsense_timestamps_rgb_depth_ms'][1],
                    rgb_depth_timestamp_abs_difference_ms=abs(meta['realsense_timestamps_rgb_depth_ms'][0]-meta['realsense_timestamps_rgb_depth_ms'][1]),
                    stop_to_final_read_ms=(meta['final_pair_read_monotonic_ns']-meta['stop_requested_monotonic_ns'])/1e6,
                    fx_px=meta['camera_intrinsics']['fx'], coordinate_frame=raw['coordinate_frame'], saved_depth_unit='mm_float32_from_runtime_sensor_scale',
                    mask_pixels=int(mask.sum()),roi_pixels=n,positive_pixels=len(v),positive_fraction=frac,
                    zero_pixels=int(np.count_nonzero(roi & (dep==0))),saturation_pixels=int(np.count_nonzero(roi & (dep>=65535))),nonfinite_pixels=int(np.count_nonzero(roi & ~finite)),
                    candidate_median_mm=candidate,candidate_mad_mm=mad,robust_band_mm=band,robust_retained_points=len(rv),
                    robust_candidate_median_mm=float(np.median(rv)) if len(rv) else None,
                    diagnostic_p10_mm=float(np.percentile(v,10)) if len(v) else None,diagnostic_p90_mm=float(np.percentile(v,90)) if len(v) else None,
                    rows_in_roi=rows_total,supported_rows=rows_supported,
                    saved_plane_center_mm=(fit.get('depth_plane') or {}).get('center_mm'),
                    rejection_reasons=';'.join(reasons),depth_usable=not reasons)
        if not reasons:
            z=float(np.median(rv)); drow['representative_depth_mm']=z
            drow['sensitivity_delta_mm']=float(row['commanded_delta_y_mm'])*(z/185.-1.)
        depth.append(drow)
    writecsv('seam_by_attempt.csv',seam); writecsv('depth_by_attempt.csv',depth); writecsv('equation_by_attempt.csv',checks)
    mainrows=[r for r in depth if r['correction_status']=='completed']
    summary=dict(population=dict(finalized_experiments=len(results),attempts=len(attempts),correction_status=dict(Counter(r['correction_status'] for r in attempts))),
                 source_files_checked=len(sources),source_hash_mismatches=sum(not s['matches'] for s in sources),launch_records=launch_records,
                 seam_saved_counts={k:sum(r['classification']==k for r in seam) for k in ('accepted','rejected','not_executed','unknown')},seam_saved_reasons=dict(Counter(r.get('reason') or 'accepted' for r in seam)),
                 seam_completed_counts=dict(Counter(r['classification'] for r in seam if r['correction_status']=='completed')),
                 fixed_depth_mm=sorted({r['d0_mm'] for r in checks}),fx_px=sorted({r['fx_px'] for r in checks}),
                 max_equation6_difference_mm=max(r['absolute_equation_difference_mm'] for r in checks),
                 tcp_display_uv_unique=sorted({(r['tcp_u_display'],r['tcp_v_display']) for r in checks}),
                 depth_all=summarize_depth(depth),depth_correction_completed=summarize_depth(mainrows),
                 timestamp_difference_ms=stats([r['rgb_depth_timestamp_abs_difference_ms'] for r in depth]),
                 stop_to_final_read_ms=stats([r['stop_to_final_read_ms'] for r in depth]),
                 environment=dict(python=sys.version,numpy=np.__version__,opencv=cv2.__version__))
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    verification=[]
    for name,(size,h) in seen.items():
        b=(ROOT/name).read_bytes(); h2=hashlib.sha256(b).hexdigest()
        verification.append(dict(path=name,bytes_before=size,sha256_before=h,bytes_after=len(b),sha256_after=h2,unchanged=h==h2 and size==len(b)))
    writecsv('input_integrity.csv',verification)
    assert all(r['unchanged'] for r in verification)
    print(json.dumps({k:v for k,v in summary.items() if k not in ('launch_records','environment')},ensure_ascii=False,indent=2))

if __name__=='__main__': main()
