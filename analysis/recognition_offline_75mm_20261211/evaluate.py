#!/usr/bin/env python3
"""Saved RGB-D only; call the exact offline API exported by experiment_recognition.

Run with .pro_hand_book_fixed/bin/python -B -u <this file> --phase pilot|full.
No live worker, robot, camera, or training entry point is imported or called.
The initial two input reads are replaced with preloaded arrays, in memory only.
All subsequent common-function I/O, including OCR-worker input reads, is timed.
"""
from __future__ import annotations
import argparse
import csv
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import sys
import time
import traceback
import urllib.request
from contextlib import contextmanager, redirect_stdout, redirect_stderr

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
DATA = ROOT / 'captures/thesis/ret'
OLD = ROOT / 'analysis/recognition_offline_current_20261210'
sys.path[:0] = [str(ROOT), str(ROOT/'detection/pro_handbook/sam_py_demo'),
                str(ROOT/'captures/thesis/manip_100test/script')]
os.environ.update(BOOK_SEGMENTATION_BACKEND='sam3', BOOK_OCR_DEVICE='gpu',
                  BOOK_OCR_RELOAD_EACH_SEQUENCE='1', BOOK_OCR_GPU_SAFE='1',
                  PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1',
                  TRANSFORMERS_OFFLINE='1')
# Explicitly preserve the experiment's default angles and service endpoint.
os.environ['BOOK_OCR_ANGLES'] = '0,30,-30'
os.environ['SAM3_ENDPOINT'] = 'http://127.0.0.1:18765'

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))

def write(p, d):
    Path(p).write_text(json.dumps(d, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20), b''): h.update(b)
    return h.hexdigest()

def csvwrite(p, rows):
    if not rows: return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with Path(p).open('w', newline='', encoding='utf-8-sig') as f:
        w=csv.DictWriter(f, fieldnames=fields);w.writeheader();w.writerows(rows)

def stats(values):
    v=[float(x) for x in values if x is not None and math.isfinite(float(x))]
    return dict(count=len(v), mean=statistics.mean(v) if v else None,
                median=statistics.median(v) if v else None,
                min=min(v) if v else None, max=max(v) if v else None,
                population_sd=statistics.pstdev(v) if v else None)

def service_info():
    endpoint=os.environ['SAM3_ENDPOINT'].rstrip('/')
    return {name:json.load(urllib.request.urlopen(endpoint+'/'+name,timeout=10))
            for name in ['health','model-info']}

class Instrument:
    """Inclusive wall timers around existing calls; no algorithm changes."""
    def __init__(self):
        self.timing={};self.events=[];self.stage=None;self.worker_timing={};self.worker_pid=None
    def wrap(self, module, name, label, after=None):
        original=getattr(module,name)
        @functools.wraps(original)
        def call(*a, **kw):
            if label=='ocr_shutdown' and getattr(module,'_worker_proc',None) is None:
                return original(*a,**kw)
            self.stage=label
            started=time.perf_counter()
            self.events.append(dict(event='start',stage=label,t=started))
            try:
                result=original(*a,**kw)
                if after:after(result)
                return result
            finally:
                ended=time.perf_counter();self.timing[label+'_s']=self.timing.get(label+'_s',0)+(ended-started)
                self.events.append(dict(event='end',stage=label,t=ended))
        setattr(module,name,call)

@contextmanager
def preloaded_initial_reads(case, rgb, depth, cv2, np):
    imread,load=cv2.imread,np.load
    remaining={'rgb':True,'depth':True}
    def image(path,*a,**kw):
        if remaining['rgb'] and Path(path)==case/'after_init_rgb.png':
            remaining['rgb']=False;return rgb
        return imread(path,*a,**kw)
    def array(path,*a,**kw):
        if remaining['depth'] and isinstance(path,(str,Path)) and Path(path)==case/'after_init_depth.npy':
            remaining['depth']=False;return depth
        return load(path,*a,**kw)
    cv2.imread,np.load=image,array
    try:yield remaining
    finally:cv2.imread,np.load=imread,load

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=['pilot','full'],required=True)
    args=parser.parse_args()
    from verify_inputs import verify
    verify()
    phase=OUT/args.phase
    phase.mkdir(exist_ok=False)
    # Readiness only: reuse the pre-existing service; never stop another process.
    before=service_info()
    assert before['health']['ready'] and before['model-info']['device']=='cuda'
    write(phase/'service_before.json',before)
    import cv2
    import numpy as np
    import pyrealsense2 as rs
    from experiment_recognition import run_capture_and_pca_offline_sam3_refined_sam2_width as recognize
    from detection.pro_handbook.sam_py_demo import get_book_points_sam3_refined_median_depth as refined
    from detection.pro_handbook.sam_py_demo import get_book_points_sam3_refined_sam2_width as width
    from detection.pro_handbook.sam_py_demo import ocr_worker_client as ocr
    from detection.pro_handbook.thesis import thesis_ret as evaluation
    # Fail if a future common-code change tries to acquire a camera.
    def no_camera(*a,**kw):raise RuntimeError('Camera acquisition prohibited in offline evaluation')
    rs.pipeline=no_camera
    refined.current.depth_filter_like_viewer=no_camera
    current=refined.current
    timer=Instrument()
    def capture_job(job):
        timer.worker_timing=job.timing or {};timer.worker_pid=getattr(ocr._worker_proc,'pid',None)
    timer.wrap(current,'start_ocr_subprocess','ocr_start_request',capture_job)
    def capture_wait(response):pass
    timer.wrap(ocr,'_apply_response_timing','ocr_response_timing',lambda timing:setattr(timer,'worker_timing',dict(timing)))
    timer.wrap(ocr,'shutdown_ocr_worker','ocr_shutdown')
    timer.wrap(current,'wait_ocr_subprocess','ocr_wait_including_shutdown')
    timer.wrap(current,'_infer_masks_compat','sam3_client_including_ipc_and_saves')
    timer.wrap(current,'merge_ocr_and_masks','target_identification')
    timer.wrap(refined,'refine_selected_sam3_mask','mask_refinement')
    timer.wrap(refined,'_depth_and_pca','depth_and_geometry_including_saves')
    timer.wrap(current,'save_masked_and_cropped','depth_range_including_saves')
    timer.wrap(current,'_mask_depth_to_points_uv_for_plane_filter','depth_pointcloud')
    timer.wrap(current,'_fit_plane_ransac_open3d_for_spine','ransac')
    timer.wrap(refined,'pca_axes_fix_dir','pca_axes')
    timer.wrap(refined,'estimate_book_width','initial_width_estimation')
    timer.wrap(refined,'find_target_point_longitudinal','target_point')
    timer.wrap(width,'estimate_sam2_compatible_geometry','terminal_width_including_saves')
    intr,scale,payload=evaluation._load_intrinsics(DATA/'camera_intrinsics.json')
    target_color=evaluation._parse_labelmap(DATA/'thesis_ret/labelmap.txt')['book spine']
    previous=list(csv.DictReader((OLD/'recognition_results.csv').open(encoding='utf-8-sig')))
    assert [r['case_id'] for r in previous]==[f'{i:04d}' for i in range(1,101)]
    ids=[1,37,100] if args.phase=='pilot' else list(range(1,101))
    rows=[];times=[]
    for number in ids:
        old=previous[number-1];cid=old['case_id'];case=phase/cid;case.mkdir()
        rgbpath=DATA/str(number)/f'{cid}_rgb.png'
        depthpath=DATA/str(number)/f'{cid}_depth_filtered.npy'
        gtpath=DATA/'thesis_ret/SegmentationClass'/f'{cid}_rgb.png'
        # Only RGB, Depth and actual camera metadata are inputs to recognition.
        shutil.copy2(rgbpath,case/'after_init_rgb.png');shutil.copy2(depthpath,case/'after_init_depth.npy')
        shutil.copy2(DATA/'camera_intrinsics.json',case/'camera_intrinsics.json')
        rgb=cv2.imread(str(rgbpath));depth=np.load(depthpath,allow_pickle=False)
        gt=evaluation._load_gt_mask(gtpath,target_color)
        assert rgb.shape[:2]==depth.shape==gt.shape and gt.any()
        timer.timing={};timer.events=[];timer.worker_timing={};timer.worker_pid=None;timer.stage='entry'
        core={};error='';elapsed=None;failure_stage=''
        with (case/'console.log').open('w',encoding='utf-8') as log:
            with redirect_stdout(log),redirect_stderr(log):
                try:
                    with preloaded_initial_reads(case,rgb,depth,cv2,np) as remaining:
                        started=time.perf_counter()
                        try:
                            core=recognize(query=old['target_title'],shot_dir=case,sam_device='gpu',
                                           intr=intr,depth_scale=scale,target_height_m=0.075)
                        finally:elapsed=time.perf_counter()-started
                        assert not any(remaining.values())
                except Exception as e:
                    error=f'{type(e).__name__}: {e}';failure_stage=timer.stage;traceback.print_exc()
                finally:
                    # Only this evaluator's OCR worker may be stopped.
                    ocr.shutdown_ocr_worker()
        raw_iou=0.;iou=0.;pred=None
        rawpath=case/'original_prediction_mask.png';maskpath=case/'selected_mask_refined.png'
        if rawpath.exists():raw_iou=evaluation._mask_iou(cv2.imread(str(rawpath),0)>0,gt)
        if maskpath.exists():iou=evaluation._mask_iou(cv2.imread(str(maskpath),0)>0,gt)
        if core:
            value=float(core['pred_book_width_mm'])
            if math.isfinite(value) and value>0:pred=value
        valid=pred is not None;gtwidth=float(old['gt_width_mm']);signed=pred-gtwidth if valid else None
        runtime=read(case/'ocr_runtime_info.json') if (case/'ocr_runtime_info.json').exists() else {}
        match=read(case/'similarity_scores.json') if (case/'similarity_scores.json').exists() else {}
        service=read(case/'sam3_service_inference.json').get('service_metadata',{}) if (case/'sam3_service_inference.json').exists() else {}
        wtim=timer.worker_timing
        trow=dict(case_id=cid,recognition_total_s=elapsed,**timer.timing,
                  ocr_worker_pid=runtime.get('worker_pid'),ocr_worker_absent_after=not ocr._worker_alive(),
                  sam3_model_predict_s=service.get('model_predict_seconds'),
                  sam3_server_inference_s=service.get('inference_seconds'),
                  ocr_model_initialization_s=wtim.get('model_load_seconds'),
                  ocr_worker_start_to_model_ready_s=wtim.get('worker_start_to_model_ready_seconds'),
                  ocr_predict_0_s=runtime.get('predict_seconds',{}).get('0.0'),
                  ocr_predict_plus30_s=runtime.get('predict_seconds',{}).get('30.0'),
                  ocr_predict_minus30_s=runtime.get('predict_seconds',{}).get('-30.0'),
                  error_reason=error)
        if trow['ocr_worker_start_to_model_ready_s'] is not None and trow['ocr_model_initialization_s'] is not None:
            trow['ocr_startup_before_model_initialization_s']=max(0,trow['ocr_worker_start_to_model_ready_s']-trow['ocr_model_initialization_s'])
        row=dict(case_id=cid,book_index=old['book_index'],target_title=old['target_title'],
                 gt_width_mm=gtwidth,pred_width_mm=pred,width_valid=valid,width_signed_error_mm=signed,
                 width_abs_error_mm=abs(signed) if valid else None,ocr_match_established=rawpath.exists(),
                 correct_selection_by_raw_gt_iou_ge_0_5=raw_iou>=0.5,raw_iou=raw_iou,iou=iou,
                 iou_ge_threshold=iou>=0.6469755661501788,recognition_completed=bool(core) and not error,
                 selected_ocr_text=core.get('selected_ocr_text'),
                 similarity_score=(match.get('scores') or [{}])[0].get('score'),
                 roll_rad=core.get('roll_rad'),target_point_m=json.dumps(core.get('point_3d')),
                 target_height_m=0.075,recognition_total_s=elapsed,
                 ocr_gpu_verified=runtime.get('device',{}).get('gpu_verified'),
                 failure_stage=failure_stage,error_reason=error,artifact_dir=str(case))
        rows.append(row);times.append(trow)
        write(case/'measurement.json',dict(result=row,timing=trow,worker_response_timing=wtim,events=timer.events))
        csvwrite(phase/'recognition_results.csv',rows);csvwrite(phase/'timing_per_scene.csv',times)
        print(f"{args.phase} {cid}: completed={bool(core)} IoU={iou:.6f} width={pred} total={elapsed:.3f}s {error}",flush=True)
        if args.phase=='pilot' and (error or not row['ocr_gpu_verified']):
            raise RuntimeError('Pilot failed; inspect isolated artifacts before full evaluation')
    write(phase/'service_after.json',service_info())
    summary=dict(total_cases=len(rows),completed_count=sum(r['recognition_completed'] for r in rows),
                 ocr_match_count=sum(r['ocr_match_established'] for r in rows),
                 correct_selection_by_raw_gt_iou_ge_0_5_count=sum(r['correct_selection_by_raw_gt_iou_ge_0_5'] for r in rows),
                 iou=stats(r['iou'] for r in rows),iou_ge_threshold_count=sum(r['iou_ge_threshold'] for r in rows),
                 iou_ge_threshold_rate=sum(r['iou_ge_threshold'] for r in rows)/len(rows),
                 width_absolute_error_mm=stats(r['width_abs_error_mm'] for r in rows),
                 width_signed_error_mm=stats(r['width_signed_error_mm'] for r in rows),
                 timing={k:stats(r.get(k) for r in times) for k in dict.fromkeys(k for r in times for k in r) if k.endswith('_s')},
                 failure_count=sum(bool(r['error_reason']) for r in rows),
                 selection_definition='Automatically corroborated target selection: selected raw mask IoU with single target GT >= 0.5; not independent manual semantic annotation',
                 timing_definition='perf_counter around full common recognition API; initial parent RGB/Depth reads supplied from preloaded memory; all internal writes, OCR-worker reads, IPC, OCR startup/init/inference/shutdown and terminal width included')
    write(phase/'summary.json',summary)
    csvwrite(phase/'timing_summary.csv',[dict(stage=k,unit='s',**v) for k,v in summary['timing'].items()])
    if args.phase=='full':
        for name in ['recognition_results.csv','timing_per_scene.csv','timing_summary.csv','summary.json']:
            shutil.copy2(phase/name,OUT/name)
    return 0

if __name__=='__main__':raise SystemExit(main())
