#!/usr/bin/env python3
"""Read saved artifacts only. No project imports, inference, services, or hardware.

Run with .pro_hand_book_fixed/bin/python -B; --output must be a fresh directory
or this audit's initially empty output directory. Only derived outputs are written.
"""
from __future__ import annotations
import argparse
import ast
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from collections import Counter
import importlib.metadata
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from rapidfuzz import fuzz

ROOT = Path(__file__).resolve().parents[3]
OFF = ROOT / 'analysis/recognition_offline_75mm_20261211'
FORM = ROOT / 'captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515'
SNAP = FORM / 'preparation_evidence/source_snapshot'
READS = {}

def blob(path):
    path = Path(path).resolve()
    b = path.read_bytes()
    h = hashlib.sha256(b).hexdigest()
    if str(path) in READS:
        assert READS[str(path)]['sha256'] == h, f'Input changed: {path}'
    READS[str(path)] = dict(path=str(path), size_bytes=len(b), sha256=h)
    return b

def read(path):
    return json.loads(blob(path))

def rows(path):
    return list(csv.DictReader(io.StringIO(blob(path).decode('utf-8-sig'))))

def arr(path):
    return np.load(io.BytesIO(blob(path)), allow_pickle=False)

def picture(path):
    return Image.open(io.BytesIO(blob(path))).copy()

def writecsv(path, data):
    assert data, path
    keys = list(dict.fromkeys(k for d in data for k in d))
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(data)

def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n')

def lcs(a,b):
    # Independent dynamic programming, no RapidFuzz calls.
    prev=[0]*(len(b)+1)
    for ca in a:
        nxt=[0]
        for j,cb in enumerate(b):
            nxt.append(prev[j]+1 if ca==cb else max(prev[j+1],nxt[-1]))
        prev=nxt
    return prev[-1]

def partial_indel(a,b):
    """Exact short-needle overlap search (including truncated boundary overlaps).
    Equal-length inputs are searched in both directions, as RapidFuzz does.
    All saved needles must be <=64 Unicode characters.
    """
    if not a or not b:return 0.0
    if len(a)>len(b):a,b=b,a
    assert len(a)<=64
    def one(x,y):
        m,n=len(x),len(y)
        candidates=[y[:i] for i in range(1,m)]
        candidates += [y[i:i+m] for i in range(n-m)]
        candidates += [y[i:] for i in range(n-m,n)]
        return max(100.0*(1.0-(len(x)+len(z)-2*lcs(x,z))/(len(x)+len(z))) for z in candidates)
    value=one(a,b)
    if len(a)==len(b):value=max(value,one(b,a))
    return value

def adjusted(alpha):
    return -(alpha-90) if alpha>90 else (-(alpha+90) if alpha < -90 else 0.0)

def wrap(x):return (x+180)%360-180

def ast_function(path,name):
    t=ast.parse(blob(path).decode('utf-8-sig'))
    f=next(n for n in ast.walk(t) if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name==name)
    return ast.dump(f,include_attributes=False)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    if (out/'audit_summary.json').exists():raise SystemExit('Refusing to overwrite a completed audit; choose a fresh --output')
    (out/'figures').mkdir(exist_ok=True)
    offline=rows(OFF/'full/recognition_results.csv');attempts=rows(FORM/'attempts.csv');results=rows(FORM/'results.csv')
    assert [r['case_id'] for r in offline]==[f'{i:04d}' for i in range(1,101)]
    assert len(attempts)==113 and len(results)==100
    assert sum(int(r['attempt_id'])==1 for r in attempts)==100
    conditions=read(FORM/'experiment_conditions.json')['conditions']
    manifest=read(OFF/'evaluation_manifest.json');read(OFF/'input_manifest.json')
    env=read(OFF/'environment.json');pkg=json.loads(env['environments']['parent']['stdout'])['packages']
    similarities=[];selections=[];angle_rows=[];checks=[];depths=[];annotations=[]
    datasets=[('recognition',r['case_id'],'',Path(r['artifact_dir']),r) for r in offline]
    datasets += [('retrieval',r['trial_id'],r['attempt_id'],Path(r['capture_path']),r) for r in attempts]
    for dataset,ident,attempt,d,table_row in datasets:
        prefix=dict(dataset=dataset,id=ident,attempt_id=attempt)
        core=read(d/'offline_recognition_result.json');sim=read(d/'similarity_scores.json')
        geom=read(d/'sam3_refined_sam2_width_result.json');assert geom['roll_rad']==core['roll_rad']
        assignments=read(d/'text_mask_iou_debug.json');ocr=read(d/'ocr_result.json');runtime=read(d/'ocr_runtime_info.json')
        assert sim['scoring_mode']=='max_independent_angle_scores'
        per_angle=assignments['per_angle_assignments']
        for candidate in sim['scores']:
            scores=[]
            for angle,tf,sf in [('0deg','text_0deg','score_0deg'),('+30deg','text_plus30','score_plus30'),('-30deg','text_minus30','score_minus30')]:
                q=str(sim['query']).strip();t=str(candidate[tf]).strip()
                calc=fuzz.partial_ratio(q,t) if q and t else 0.0
                independent=partial_indel(q,t)
                joined=' '.join(x['text'] for x in per_angle[angle] if x.get('matched')==candidate['name'])
                similarity=dict(**prefix,mask=candidate['name'],angle=angle,target_title=sim['query'],ocr_text=candidate[tf],
                    saved_score=candidate[sf],rapidfuzz_float=calc,recomputed_integer=int(calc),
                    independent_lcs_float=independent,independent_float_error=abs(calc-independent),
                    independent_integer=int(independent),integer_match=int(calc)==candidate[sf],
                    assignment_join_match=joined==candidate[tf],query_length=len(q),ocr_length=len(t),
                    selected_mask=candidate['name']==f"mask_{core['selected_mask_index']}",source=str(d/'similarity_scores.json'))
                similarities.append(similarity);scores.append((int(calc),angle))
            best=max(scores,key=lambda x:x[0])
            assert best==(candidate['final_score'],candidate['final_score_source_angle'])
        ranked=sorted(sim['scores'],key=lambda x:(-x['final_score'],int(x['name'].split('_')[1])))
        accepted=[r for r in ranked if r['final_score']>sim['threshold']]
        chosen=accepted[0]['name'] if accepted else None
        selections.append(dict(**prefix,threshold=sim['threshold'],scoring_mode=sim['scoring_mode'],
            target_title=sim['query'],selected_mask=core['selected_mask_index'],recomputed_mask=chosen,
            match=chosen==f"mask_{core['selected_mask_index']}",selected_score=accepted[0]['final_score'] if accepted else None,
            selected_angle=accepted[0]['final_score_source_angle'] if accepted else None,
            top_tie_count=sum(r['final_score']==ranked[0]['final_score'] for r in ranked),
            selected_concatenated_text=accepted[0]['text'] if accepted else '',
            geometry_anchor_text=core['selected_ocr_text'],angles=json.dumps(runtime['extra_angles_deg']),
            source=str(d/'offline_recognition_result.json')))
        alpha=math.degrees(core['roll_rad']);theta=alpha%180-90;phi=adjusted(alpha)
        pc=np.array(core['target_longitudinal']['pc1_raw']);alpha_pc=math.degrees(math.atan2(pc[1],pc[0]))
        angle=dict(**prefix,raw_roll_rad=core['roll_rad'],raw_roll_deg=alpha,pc1_x=pc[0],pc1_y=pc[1],pc1_z=pc[2],
            pc1_atan2_deg=alpha_pc,pc1_angle_error_deg=abs(wrap(alpha-alpha_pc)),tilt_deg=theta,
            adjusted_roll_from_branch_deg=phi,book_tilt_camera_xy_deg=core['target_longitudinal']['book_tilt_camera_xy_deg'],
            source=str(d/'offline_recognition_result.json'))
        if dataset=='retrieval':
            adj=read(d/'adjusted_roll.json');target=read(d/'experiment_tcp_target.json');reach=read(d/'experiment_tcp_reaching.json')
            attempt_data=read(d/'attempt_result.json');corr=attempt_data.get('correction') or {}
            meas=read(d/'tracking/reference_error_mm.json') if (d/'tracking/reference_error_mm.json').exists() else {}
            saved_phi=adj['adjusted_roll_deg'];before=reach['approach_pose_before_motion'][3];command=reach['commanded_tcp_pose'][3];actual=reach['actual_tcp_pose_after_motion'][3]
            correction_phi=corr.get('reaching_adjusted_roll_deg');delta=corr.get('delta_robot_y_mm')
            eq6=None
            if correction_phi is not None and meas:
                eq6=math.copysign(1,corr['camera_plus_x_in_robot_y'])*meas['fixed_depth_mm']*meas['signed_mean_perpendicular_distance_px']/meas['camera_fx_px']/abs(math.cos(math.radians(correction_phi)))
            angle.update(adjusted_roll_deg=saved_phi,recognized_book_roll_deg=target['adjusted_roll_deg'],
                reaching_roll_deg=math.degrees(command-before),correction_phi_deg=correction_phi,
                tcp_before_roll_rad=before,tcp_command_roll_rad=command,tcp_actual_roll_rad=actual,
                tcp_actual_relative_roll_deg=wrap(math.degrees(actual-before)),command_actual_wrap_error_deg=abs(wrap(math.degrees(command-actual))),
                correction_status=table_row['correction_status'],eq6_recalculated_delta_mm=eq6,
                saved_planned_delta_mm=delta,eq6_error_mm=abs(eq6-delta) if eq6 is not None else None,
                capture_path=str(d))
            errors=dict(theta_plus_adjusted_error_deg=abs(theta+saved_phi),branch_error_deg=abs(phi-saved_phi),
                recognized_error_deg=abs(target['adjusted_roll_deg']-saved_phi),
                reaching_relative_error_deg=abs(math.degrees(command-before)-saved_phi),
                correction_phi_error_deg=abs(correction_phi-saved_phi) if correction_phi is not None else None,
                raw_csv_error_deg=abs(float(table_row['estimated_book_roll_deg'])-alpha),
                sign_mismatch=(theta*saved_phi>0),eq6_error_mm=angle['eq6_error_mm'])
            checks.append(dict(**prefix,**errors))
        angle_rows.append(angle)
        camera=read(d/'camera_params.json');intr=read(d/'camera_intrinsics.json');s=camera['depth_scale']
        depth=arr(d/'after_init_depth.npy');raw=arr(d/'after_init_depth_raw.npy');filtered=arr(d/'refine_only_median_depth_filter_depth_masked.npy')
        mask=np.array(picture(d/'selected_mask_refined.png'))>0
        values=depth[mask & (depth>0)];median_float=float(np.median(values));median=int(median_float)
        expected=np.where(mask & (depth>0) & (depth>=median-30) & (depth<=median+30),depth,0)
        p=core['point_3d'];u,v=core['target_uv'];target_count=int(depth[v,u]);z_expected=target_count*s
        dr=dict(**prefix,scale_m_per_count=s,mm_per_count=1000*s,threshold_mm=30*1000*s,
            dtype=str(depth.dtype),shape=str(depth.shape),raw_equals_input=bool(np.array_equal(raw,depth)),
            median_raw_float=median_float,median_raw_int=median,half_count_truncated=median_float!=median,
            depth_band_match=bool(np.array_equal(expected,filtered)),mismatched_pixels=int(np.count_nonzero(expected!=filtered)),
            valid_before=int(values.size),valid_after=int(np.count_nonzero(filtered)),target_depth_count=target_count,
            target_z_m=p[2],target_z_error_m=abs(p[2]-z_expected),target_z_over_count_m=p[2]/target_count,
            camera_intrinsics_scale_match=intr['depth_scale']==s,source=str(d/'camera_params.json'))
        if dataset=='recognition':
            meta=read(ROOT/f'captures/thesis/ret/{int(ident)}/{ident}_metadata.json')
            original=arr(ROOT/f'captures/thesis/ret/{int(ident)}/{ident}_depth_filtered.npy')
            dr.update(capture_metadata_scale=meta.get('depth_scale'),metadata_matches=meta.get('depth_scale')==s,
                original_filtered_depth_equals_input=bool(np.array_equal(original,depth)),capture_date=meta.get('captured_at'))
        else:
            meta=read(d/'realsense_capture_metadata.json')
            dr.update(capture_metadata_scale=meta['depth_scale'],metadata_matches=meta['depth_scale']==s,
                capture_date=meta['capture_timestamp'],device=meta['realsense_device_name'])
        depths.append(dr)
    rec=[r for r in angle_rows if r['dataset']=='recognition'];ret=[r for r in angle_rows if r['dataset']=='retrieval'];first=[r for r in ret if r['attempt_id']=='1']
    for name,data in [('recognition_angles_100.csv',rec),('retrieval_angles_113.csv',ret),('angle_conversion_check.csv',checks),
        ('similarity_examples.csv',similarities),('similarity_selection_check.csv',selections),('depth_scale_check.csv',depths)]:writecsv(out/name,data)

    # Source provenance: saved experiment snapshot, Dec 11 recorded hashes, current files.
    source_comparison=read(OFF/'source_comparison.json')['sources'];origins=read(FORM/'preparation_evidence/source_origins.json')
    sources=[]
    wanted=['detection/pro_handbook/sam_py_demo/get_book_points.py','detection/pro_handbook/sam_py_demo/OCR/only_one_tilted.py',
        'detection/pro_handbook/sam_py_demo/OCR/only_one_tilted_gpu.py','detection/pro_handbook/sam_py_demo/OCR/paddle_ocr_dual_angle.py',
        'detection/pro_handbook/sam_py_demo/OCR/paddle_ocr_worker.py','detection/pro_handbook/sam_py_demo/OCR/paddle_ocr_test.py',
        'detection/pro_handbook/sam_py_demo/modules/pca_vector.py','detection/pro_handbook/sam_py_demo/modules/sam2_compatible_geometry.py',
        'detection/pro_handbook/sam_py_demo/get_book_points_sam3_refined_median_depth.py',
        'detection/pro_handbook/sam_py_demo/get_book_points_sam3_refined_sam2_width.py',
        'xarm7/control/xarm7.py','xarm7/control/robot_base_coordinate.py','xarm7/handeye_pairs/handeye_T_tcp_cam_20261026_233751.json']
    wanted += ['captures/thesis/manip_100test/script/formal75/'+f for f in ['experiment_recognition.py','experiment_width.py','experiment_median.py','experiment_ocr_bridge.py','experiment_ocr_client.py','experiment_tracking.py','retrieval_100test_worker.py','experiment_backlash.py']]
    for rel in wanted:
        p=SNAP/rel;b=blob(p);h=hashlib.sha256(b).hexdigest();cur=ROOT/rel
        current_h=hashlib.sha256(blob(cur)).hexdigest() if cur.exists() else None
        old=source_comparison.get(str(cur),{}).get('actual')
        sources.append(dict(relative_path=rel,saved_snapshot_path=str(p),snapshot_sha256=h,current_sha256=current_h,
            current_equals_snapshot=h==current_h,dec11_recorded_sha256=old,dec11_equals_snapshot=h==old if old else None,
            fixed_manifest_sha256=conditions['source_sha256'].get(rel),source_origin=json.dumps(origins.get(rel),ensure_ascii=False)))
    writecsv(out/'source_provenance.csv',sources)
    # Figures from saved RGB, with direction projected onto camera XY (not new PCA).
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',21)
    for ds,data in [('recognition',rec),('retrieval',first)]:
        examples=[('near_vertical',min(data,key=lambda r:abs(r['tilt_deg']))),('left',min(data,key=lambda r:r['tilt_deg'])),('right',max(data,key=lambda r:r['tilt_deg']))]
        for label,r in examples:
            d=Path(r['source']).parent;rgb=picture(d/'after_init_rgb.png').convert('RGB').transpose(Image.Transpose.ROTATE_180)
            mask=np.array(picture(d/'selected_mask_refined.png'))>0;vv,uu=np.where(mask);cx=rgb.width-1-float(uu.mean());cy=rgb.height-1-float(vv.mean())
            camera=read(d/'camera_params.json');pc=np.array([r['pc1_x'],r['pc1_y']]);pc=pc if pc[1]>=0 else -pc
            direction=-pc*np.array([camera['fx'],camera['fy']]);direction/=np.linalg.norm(direction)
            draw=ImageDraw.Draw(rgb,'RGBA');length=155
            draw.line([(cx,cy+length),(cx,cy-length)],fill=(255,220,40,255),width=4)
            draw.line([(cx-length*direction[0],cy-length*direction[1]),(cx+length*direction[0],cy+length*direction[1])],fill=(0,255,255,255),width=5)
            draw.ellipse((cx-5,cy-5,cx+5,cy+5),fill=(255,255,255,255))
            lines=[f"{ds} {r['id']} {label}: theta={r['tilt_deg']:+.4f} deg",f"phi={r['adjusted_roll_from_branch_deg']:+.4f} deg"+(' (derived; no motion)' if ds=='recognition' else ' (saved control increment)'),
                'Yellow: image vertical | Cyan: saved PCA direction in camera XY','RGB rotated 180 deg; direction includes fx/fy scaling']
            draw.rectangle((0,0,rgb.width,122),fill=(0,0,0,205))
            for i,t in enumerate(lines):draw.text((14,8+27*i),t,font=font,fill='white')
            name=f'{ds}_{r["id"]}_{label}.png';rgb.save(out/'figures'/name)
            annotations.append(dict(dataset=ds,id=r['id'],kind=label,theta_deg=r['tilt_deg'],phi_deg=r['adjusted_roll_from_branch_deg'],
                source_rgb=str(d/'after_init_rgb.png'),source_geometry=r['source'],figure='figures/'+name))
    writecsv(out/'figure_index.csv',annotations)
    def extrema(data):return {k:{x:r[x] for x in ['id','attempt_id','raw_roll_deg','tilt_deg']} for k,r in [('min',min(data,key=lambda r:r['tilt_deg'])),('max',max(data,key=lambda r:r['tilt_deg']))]}
    def maxval(data,key):return max(abs(r[key]) for r in data if r.get(key) is not None)
    summary=dict(counts=dict(recognition=len(rec),retrieval=len(ret),retrieval_first=len(first),similarity_angle_rows=len(similarities)),
        versions=dict(dec11_rapidfuzz=pkg.get('RapidFuzz'),current_rapidfuzz=importlib.metadata.version('rapidfuzz'),current_function_module=fuzz.partial_ratio.__module__,formal_recorded_packages=conditions['python_package_versions']),
        angles=dict(recognition=extrema(rec),retrieval_first=extrema(first),retrieval_all=extrema(ret),
            max_conversion_errors={k:maxval(checks,k) for k in ['theta_plus_adjusted_error_deg','branch_error_deg','recognized_error_deg','reaching_relative_error_deg','correction_phi_error_deg','raw_csv_error_deg','eq6_error_mm']},
            correction_phi_available=sum(r.get('correction_phi_error_deg') is not None for r in checks),
            sign_mismatches=sum(r['sign_mismatch'] for r in checks),max_actual_tcp_command_error_deg=maxval(ret,'command_actual_wrap_error_deg'),
            max_pc1_raw_atan2_error_deg=maxval(angle_rows,'pc1_angle_error_deg'),tcp_before_roll_rad_values=sorted(set(r['tcp_before_roll_rad'] for r in ret))),
        similarity=dict(score_mismatches=sum(not r['integer_match'] for r in similarities),join_mismatches=sum(not r['assignment_join_match'] for r in similarities),
            selection_mismatches=sum(not r['match'] for r in selections),max_independent_error=maxval(similarities,'independent_float_error'),
            independent_integer_mismatches=sum(r['independent_integer']!=r['saved_score'] for r in similarities),
            max_shorter_length=max(min(r['query_length'],r['ocr_length']) for r in similarities),
            thresholds=dict(Counter(r['threshold'] for r in selections)),top_ties=sum(r['top_tie_count']>1 for r in selections),
            selected_score_ranges={ds:[min(r['selected_score'] for r in selections if r['dataset']==ds),max(r['selected_score'] for r in selections if r['dataset']==ds)] for ds in ['recognition','retrieval']}),
        depth=dict(scales=sorted(set(r['scale_m_per_count'] for r in depths)),metadata_mismatches=sum(not r['metadata_matches'] for r in depths),
            band_mismatches=sum(not r['depth_band_match'] for r in depths),half_count_medians=sum(r['half_count_truncated'] for r in depths),
            raw_input_mismatches=sum(not r['raw_equals_input'] for r in depths),max_target_z_error_m=maxval(depths,'target_z_error_m')),
        performance=dict(tasks=len(results),attempts=len(attempts),retries=len(attempts)-len(results),successes=sum(r['manual_success']=='1' for r in results),
            first_successes=sum(r['manual_success']=='1' and int(r['attempt_count'])==1 for r in results)),
        read_file_count=len(READS))
    save(out/'audit_summary.json',summary)
    writecsv(out/'evidence_files_sha256.csv',list(READS.values()))
    changed=[p for p,h in READS.items() if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h['sha256']]
    save(out/'verification.json',dict(inputs_unchanged=not changed,changed_inputs=changed,files_checked=len(READS),
        saved_scores_match=summary['similarity']['score_mismatches']==0,selected_masks_match=summary['similarity']['selection_mismatches']==0,
        depth_filters_match=summary['depth']['band_mismatches']==0,angle_signs_match=summary['angles']['sign_mismatches']==0,
        no_project_imports=True,no_inference=True,no_hardware=True))
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
