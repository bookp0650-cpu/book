"""Compare vertical and front-edge ROI on saved RGB-D and saved SAM masks only."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from offline_100test_storage_space_sam3 import load_npz
from storage.front_edge_roi import roi_mask
from detection.pro_handbook.sam_py_demo.Storage_SAM3 import (
    intrinsics_from_camera_params, run_from_rgbd, storage_geometry_run_kwargs,
)
from storage.enod import recognize as recognize_enod


ROOT = Path(__file__).resolve().parents[3] / 'captures' / 'thesis' / 'stor'
DEFAULT_CASES = (
    ('without_HeldBook', '0015', 'view1'),
    ('without_HeldBook', '0015', 'view2'),
    ('with_HeldBook', '0015', 'view1'),
    ('with_HeldBook', '0015', 'view2'),
    ('without_HeldBook', '0011', 'view1'),
    ('with_HeldBook', '0011', 'view1'),
    ('without_HeldBook', '0025', 'view1'),
    ('without_HeldBook', '0026', 'view1'),
    ('with_HeldBook', '0026', 'view1'),
    ('without_HeldBook', '0008', 'view1'),
    ('without_HeldBook', '0019', 'view1'),
    ('without_HeldBook', '0019', 'view2'),
)


def _save(path, rgb):
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(path)


def _tint(rgb, mask, color, alpha=.38):
    out = rgb.copy()
    out[mask] = ((1-alpha)*out[mask] + alpha*np.asarray(color)).astype(np.uint8)
    return out


def _line(rgb, a, b, color, thickness=3, dashed=False):
    if not dashed:
        cv2.line(rgb, tuple(map(int,a)), tuple(map(int,b)), color, thickness, cv2.LINE_AA)
        return
    a=np.asarray(a,float); b=np.asarray(b,float)
    distance=np.linalg.norm(b-a)
    for start in np.arange(0,distance,20):
        p=a+(b-a)*start/max(distance,1)
        q=a+(b-a)*min(start+11,distance)/max(distance,1)
        cv2.line(rgb,tuple(np.rint(p).astype(int)),tuple(np.rint(q).astype(int)),color,thickness,cv2.LINE_AA)


def _outline(rgb, roi, color, dashed=False):
    if roi is None:
        return
    y1,y2=roi[1],roi[3]
    for side in ('left','right'):
        x=lambda y: int(roi.row_left[y] if side=='left' else roi.row_right[y]-1) if hasattr(roi,'row_left') else int(roi[0] if side=='left' else roi[2]-1)
        _line(rgb,(x(y1),y1),(x(y2-1),y2-1),color,3,dashed)
    x1=lambda y: int(roi.row_left[y]) if hasattr(roi,'row_left') else int(roi[0])
    x2=lambda y: int(roi.row_right[y]-1) if hasattr(roi,'row_right') else int(roi[2]-1)
    _line(rgb,(x1(y1),y1),(x2(y1),y1),color,3,dashed)
    _line(rgb,(x1(y2-1),y2-1),(x2(y2-1),y2-1),color,3,dashed)


def _edge_overlay(rgb, determination, include_roi=None, old_roi=None):
    out=rgb.copy()
    if include_roi is not None:
        out=_tint(out,roi_mask(include_roi,rgb.shape[:2]),(255,220,0),.13)
        _outline(out,include_roi,(255,230,0))
    if old_roi is not None:
        _outline(out,old_roi,(255,255,255),True)
    estimates=determination.get('front_edge_estimation',{})
    for side in ('left','right'):
        record=estimates.get(side,{})
        candidate=next((item for item in record.get('candidates',[]) if item.get('status')=='selected_front_edge'),None)
        if candidate:
            points=candidate.get('fit_points_xy',[])
            for x,y in points[::max(1,len(points)//150)]:
                cv2.circle(out,(int(x),int(y)),3,(255,0,0),-1)
            m=candidate['slope_dx_dy']; b=candidate['intercept_x']
            ys=[max(0,min(p[1] for p in points)),min(rgb.shape[0]-1,max(p[1] for p in points))]
            _line(out,(m*ys[0]+b,ys[0]),(m*ys[1]+b,ys[1]),(255,0,0),4)
        anchor=determination.get(f'{side}_book_end_boundary',{}).get('selected_point')
        if anchor:
            cv2.circle(out,tuple(map(int,anchor)),9,(180,0,255),-1)
            cv2.circle(out,tuple(map(int,anchor)),9,(255,255,255),2)
        angle=(f"{candidate['angle_from_vertical_deg']:.2f}deg" if candidate else 'vertical')
        status='adopted' if candidate and record.get('status')=='selected' else 'fallback:'+str(record.get('reason'))
        cv2.putText(out,f'{side}: {angle} {status}',(20,48 if side=='left' else 90),cv2.FONT_HERSHEY_SIMPLEX,.85,(255,255,255),3,cv2.LINE_AA)
        cv2.putText(out,f'{side}: {angle} {status}',(20,48 if side=='left' else 90),cv2.FONT_HERSHEY_SIMPLEX,.85,(0,0,0),1,cv2.LINE_AA)
    return out


def _panel(rgb, title):
    small=cv2.resize(rgb,(640,360),interpolation=cv2.INTER_AREA)
    canvas=np.zeros((395,640,3),dtype=np.uint8)
    canvas[:35]=(28,28,28)
    canvas[35:]=small
    cv2.putText(canvas,title,(10,26),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2,cv2.LINE_AA)
    return canvas


def _iou(a,b):
    union=np.count_nonzero(a|b)
    return float(np.count_nonzero(a&b)/union) if union else 1.0


def _bounds(roi):
    if roi is None:
        return None
    y1,y2=roi[1],roi[3]
    def at(y):
        if hasattr(roi,'row_left'):
            return [int(roi.row_left[y]),int(roi.row_right[y])]
        return [int(roi[0]),int(roi[2])]
    return {'top':at(y1),'bottom':at(y2-1),'y_top':y1,'y_bottom_exclusive':y2}


def _line_intersections(roi, determination):
    """Continuous line intersections at the original Y bounds (bottom exclusive)."""
    if roi is None:
        return None
    y1,y2=int(roi[1]),int(roi[3])
    result={}
    estimates=determination.get('front_edge_estimation',{})
    for side in ('left','right'):
        record=estimates.get(side,{})
        chosen=next((c for c in record.get('candidates',[])
                     if c.get('status')=='selected_front_edge'),None)
        anchor=determination.get(f'{side}_book_end_boundary',{}).get('selected_point')
        if chosen and anchor:
            xp,yp=anchor
            slope=chosen['slope_dx_dy']
            values=[float(xp+slope*(y-yp)) for y in (y1,y2)]
        else:
            x=float(determination.get('legacy_vertical_roi_xyxy',roi)[0 if side=='left' else 2])
            values=[x,x]
        result[side]={'at_y_top_xy':[values[0],y1],
                      'at_y_bottom_exclusive_xy':[values[1],y2]}
    return result


def _sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def evaluate_one(case, output):
    condition,scene,view=case
    matches=sorted((ROOT/condition/f'scene_{scene}'/view).glob('*/storage_recognition_metadata.json'))
    if len(matches)!=1:
        raise RuntimeError(f'expected exactly one source view, found {len(matches)}: {case}')
    source=matches[0].parent
    inputs={name:source/name for name in ('input_rgb.npy','depth_u16_raw.npy','camera_intrinsics.json','book_spine_masks.npz','book_end_masks.npz')}
    for path in inputs.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    rgb=np.load(inputs['input_rgb.npy'],allow_pickle=False)
    depth=np.load(inputs['depth_u16_raw.npy'],allow_pickle=False)
    params=json.loads(inputs['camera_intrinsics.json'].read_text())
    intr=intrinsics_from_camera_params(params)
    spines=load_npz(inputs['book_spine_masks.npz'])
    ends=load_npz(inputs['book_end_masks.npz'])
    folder=output/f'{condition}_scene_{scene}_{view}'
    folder.mkdir(exist_ok=True)
    _save(folder/'source_rgb.png',rgb)
    results={};errors={}
    for mode in ('vertical','front_edge_parallel'):
        try:
            result=run_from_rgbd(rgb,depth,intr,params['depth_scale'],shot_dir=folder/mode,
                spine_instances=spines,end_instances=ends,recognition_profile='E_noD',
                roi_boundary_mode=mode,apply_legacy_depth_ignore=False,target_3d_mode='depth_ref')
            results[mode]=result[2]
        except Exception as exc:
            errors[mode]=f'{type(exc).__name__}: {exc}'
            # Geometry cannot run without a selected candidate.  Recover the
            # actual perception result from the same saved masks for the
            # required empty-result comparison; do not invent a target.
            source_metadata=json.loads(matches[0].read_text())
            held=set(source_metadata.get('held_book_spine_indices',[]))
            try:
                recognition=recognize_enod(rgb,depth,intr,params['depth_scale'],
                    spines,ends,held,{},storage_geometry_run_kwargs(),
                    roi_boundary_mode=mode)
                results[mode]={'_storage_recognition_result':recognition,
                               'selected_space_mask':recognition.selected_space_mask}
            except Exception as recovery_exc:
                errors[mode]+='; perception recovery: '+str(recovery_exc)
    if len(results)!=2:
        return {'scene_id':scene,'view_id':view,'condition':condition,'status':'replay_error',
                'errors':json.dumps(errors,ensure_ascii=False),'source_dir':str(source)}
    old=results['vertical']['_storage_recognition_result']
    new=results['front_edge_parallel']['_storage_recognition_result']
    old_roi=roi_mask(old.roi,rgb.shape[:2]);new_roi=roi_mask(new.roi,rgb.shape[:2])
    old_final=np.asarray(results['vertical']['selected_space_mask'],bool)
    new_final=np.asarray(results['front_edge_parallel']['selected_space_mask'],bool)
    detail=new.roi_determination
    bookends=np.any(ends.masks,axis=0) if len(ends.masks) else np.zeros(rgb.shape[:2],bool)
    old_im=_tint(rgb,old_roi,(255,230,0),.22);_outline(old_im,old.roi,(255,230,0))
    new_im=_edge_overlay(rgb,detail,new.roi,old.roi)
    diff=rgb.copy()
    diff=_tint(diff,old_roi&~new_roi,(255,0,0),.7)
    diff=_tint(diff,new_roi&~old_roi,(0,160,255),.7)
    diff=_tint(diff,old_roi&new_roi,(70,70,70),.15)
    old_space=_tint(rgb,old_final,(255,0,0),.55)
    new_space=_tint(rgb,new_final,(255,0,0),.55)
    composite=np.concatenate([
        _panel(rgb,'1 RGB'),_panel(_edge_overlay(_tint(rgb,bookends,(0,220,255),.4),detail),'2 Bookend / front edge'),
        _panel(old_im,'3 Vertical ROI'),_panel(new_im,'4 Front-edge ROI'),
        _panel(diff,'5 ROI diff red=removed blue=added'),
        _panel(old_space,'6 Vertical final space'),_panel(new_space,'7 Front-edge final space')],axis=1)
    _save(folder/'comparison_7_panel.png',composite)
    _save(folder/'roi_overlay.png',new_im)
    evidence={key:{'source':str(path),'sha256':_sha(path)} for key,path in inputs.items()}
    (folder/'input_manifest.json').write_text(json.dumps(evidence,indent=2))
    status='ok' if not errors else 'no_candidate_both' if len(errors)==2 and old.selected_space_id is None and new.selected_space_id is None else 'perception_only'
    row={'scene_id':scene,'view_id':view,'condition':condition,'status':status,'source_dir':str(source),
         'comparison_image':str(folder/'comparison_7_panel.png'),
         'old_roi_area_px':int(old_roi.sum()),'new_roi_area_px':int(new_roi.sum()),'roi_iou':_iou(old_roi,new_roi),
         'old_roi_bounds':json.dumps(_bounds(old.roi)),'new_roi_bounds':json.dumps(_bounds(new.roi)),
         'old_roi_line_intersections':json.dumps(_line_intersections(old.roi,old.roi_determination)),
         'new_roi_line_intersections':json.dumps(_line_intersections(new.roi,new.roi_determination)),
         'old_candidate_count':len(old.spaces),'new_candidate_count':len(new.spaces),
         'old_selected_space_id':old.selected_space_id,'new_selected_space_id':new.selected_space_id,
         'old_final_area_px':int(old_final.sum()),'new_final_area_px':int(new_final.sum()),
         'final_mask_iou':_iou(old_final,new_final),
         'old_roi_bookend_overlap_px':int((old_roi&bookends).sum()),
         'new_roi_bookend_overlap_px':int((new_roi&bookends).sum()),
         'errors':json.dumps(errors,ensure_ascii=False)}
    for side in ('left','right'):
        anchor=detail.get(f'{side}_book_end_boundary',{}).get('selected_point')
        estimation=detail.get('front_edge_estimation',{}).get(side,{})
        adopted=next((x for x in estimation.get('candidates',[]) if x.get('status')=='selected_front_edge'),None)
        row[f'{side}_reference_point_xy']=json.dumps(anchor)
        row[f'{side}_angle_from_vertical_deg']=adopted.get('angle_from_vertical_deg') if adopted else None
        row[f'{side}_fallback']=not bool(adopted and estimation.get('status')=='selected')
        row[f'{side}_fallback_reason']=estimation.get('reason')
        row[f'{side}_fit_median_abs_residual_px']=adopted.get('median_abs_residual_px') if adopted else None
        row[f'{side}_depth_valid_fraction']=adopted.get('depth_valid_fraction') if adopted else None
    (folder/'front_edge_diagnostics.json').write_text(json.dumps(detail.get('front_edge_estimation',{}),indent=2))
    return row


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--case',action='append',help='condition:scene:view; repeat for multiple cases')
    parser.add_argument('--resume',action='store_true',help='retry failed cases in this dedicated output directory')
    args=parser.parse_args()
    if args.output_dir.exists() and not args.resume:
        parser.error(f'output directory already exists: {args.output_dir}')
    cases=[tuple(item.split(':')) for item in args.case] if args.case else DEFAULT_CASES
    if any(len(item)!=3 for item in cases):
        parser.error('case format is condition:scene:view')
    args.output_dir.mkdir(parents=True,exist_ok=args.resume)
    prior={}
    csv_path=args.output_dir/'comparison.csv'
    if args.resume and csv_path.exists():
        with csv_path.open(newline='') as file:
            prior={(row['condition'],row['scene_id'],row['view_id']):row
                   for row in csv.DictReader(file)}
        for case,row in prior.items():
            if row['status']=='ok':
                folder=args.output_dir/f'{case[0]}_scene_{case[1]}_{case[2]}'
                for mode,prefix in (('vertical','old'),('front_edge_parallel','new')):
                    meta=json.loads((folder/mode/'storage_recognition_metadata.json').read_text())
                    row[f'{prefix}_roi_line_intersections']=json.dumps(
                        _line_intersections(meta['roi_xyxy'],meta['roi_determination']))
    rows=[]
    for case in cases:
        if case in prior and prior[case]['status']=='ok':
            rows.append(prior[case])
            continue
        try:
            row=evaluate_one(case,args.output_dir)
        except Exception as exc:
            row={'scene_id':case[1],'view_id':case[2],'condition':case[0],
                 'status':'error','errors':f'{type(exc).__name__}: {exc}'}
        rows.append(row)
        print(case,row['status'],row.get('errors',''),flush=True)
    fields=sorted(set().union(*(row.keys() for row in rows)))
    with (args.output_dir/'comparison.csv').open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=fields)
        writer.writeheader();writer.writerows(rows)
    (args.output_dir/'summary.json').write_text(json.dumps({'cases':len(rows),
        'completed':sum(row['status'] in ('ok','no_candidate_both','perception_only') for row in rows),
        'input_source':'saved RGB-D and saved SAM masks; no SAM inference or hardware',
        'iou_interpretation':'old-vs-new change, not accuracy'},indent=2))


if __name__=='__main__':
    main()
