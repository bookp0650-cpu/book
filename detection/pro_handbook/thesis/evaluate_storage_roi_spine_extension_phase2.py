"""Phase 2: A=saved official, B=new ROI, C=new ROI+extension, D=old four-point.

All writes are restricted to a fresh investigation directory and temporary
geometry folders. Phase-1 algorithms and normal recognition stay untouched.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
from datetime import datetime
import json
from pathlib import Path
import shutil
import tempfile
import traceback
import cv2
import numpy as np
from PIL import Image, ImageDraw

import offline_100test_storage_space_sam3 as recognition
from detection.pro_handbook.thesis import evaluate_occlusion_policy_b as base
from detection.pro_handbook.thesis import evaluate_storage_roi_inner_boundary as previous
from detection.pro_handbook.thesis import storage_roi_bookend_spine_constraint as roi_method
from detection.pro_handbook.thesis import storage_spine_axis_extension as extension
from detection.pro_handbook.thesis import evaluate_storage_roi_bookend_spine_constraint as roi_eval
from detection.pro_handbook.thesis import evaluate_storage_spine_axis_extension as ext_eval
from detection.pro_handbook.thesis import diagnose_storage_roi_spine_contact as diagnostic

ROOT = Path(__file__).resolve().parents[3]
STOR = ROOT / 'captures/thesis/stor'
ROI_PHASE1 = STOR / 'investigations/roi_bookend_spine_constraint_phase1_20261112_184150'
EXT_PHASE1 = STOR / 'investigations/spine_axis_extension_scene0001_20261112_192439'
CONDITIONS = ('with_HeldBook', 'without_HeldBook')
VIEWS = ('view1', 'view2', 'view3')
IMAGE_NAMES = ('book_end_overlay.png', 'book_spine_overlay.png', 'held_book_spine_overlay.png',
               'bookend_vertices_overlay.png', 'spine_constraints_overlay.png', 'selected_roi_point.png',
               'roi_boundary_overlay.png', 'book_spine_original_overlay.png', 'book_spine_extended_overlay.png',
               'spine_extension_only_overlay.png', 'all_space_candidates_before.png', 'all_space_candidates_after.png',
               'final_space_before_after.png', 'final_space_overlay.png', 'selected_space_change_overlay.png',
               'diagnostic_contact_sheet.png')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
    base._write_json(path, value)


def csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    base._write_csv(path, rows, tuple(fields) if fields else ('status',))


def hashes(paths):
    return {str(p.relative_to(ROOT)): base._sha256(p)
            for root in paths for p in sorted(root.rglob('*')) if p.is_file()}


def save(path, rgb):
    Image.fromarray(np.asarray(rgb, np.uint8)).save(path)


def title(rgb, text):
    # Put identification outside the source image rather than obscuring corners.
    im = Image.new('RGB', (rgb.shape[1], rgb.shape[0]+30), (15,15,15))
    im.paste(Image.fromarray(rgb), (0,30))
    ImageDraw.Draw(im).text((8,8), text, fill=(255,255,255))
    return np.asarray(im)


def choose_views(candidates):
    first = [candidates[v] for v in ('view1','view2') if v in candidates]
    selected, reason = base._select(first)
    required = selected is None
    if required and 'view3' in candidates:
        selected, reason = base._select(first+[candidates['view3']])
    return selected, required, reason


def evaluate(mode, condition, view, shot, held, metadata, temp):
    with ExitStack() as stack:
        if mode in ('B','C'):
            stack.enter_context(roi_method.validation_roi_mode(held))
        cache = stack.enter_context(extension.validation_obstacle_extension(held)) if mode == 'C' else None
        captured = stack.enter_context(diagnostic._capture_recognition_result())
        candidate, summary, result = base._evaluate_view(
            condition=condition, view=view, shot=shot, policy_name=f'phase2_{mode}',
            policy_value=base.POLICIES['B'], temp_root=temp/mode, scene_metadata=metadata)
    result = captured[0] if captured else result
    if result is None:
        raise RuntimeError(f'no 2D result: {condition}/{view}/{mode}: {summary}')
    return candidate, summary, result, cache


def reason(result, summary, trace):
    if result.roi_error:
        return 4, 'ROI_UNDETERMINED', result.roi_error
    return diagnostic._reason_code(result, summary, trace)


def regression_roi():
    rows=[]
    for condition, sid, view, _ in roi_eval.CASES:
        shot = previous._shot(STOR/condition/f'scene_{sid:04d}', view)
        sp = recognition.load_npz(shot/'book_spine_masks.npz')
        en = recognition.load_npz(shot/'book_end_masks.npz')
        held = base._held_indices(read(shot/'storage_recognition_metadata.json'), condition)
        left,right,_ = recognition.select_book_end_pair(sp.masks,en)
        rgb = np.load(shot/'input_rgb.npy',allow_pickle=False)
        roi,error,details = roi_method.create_roi(sp.masks,en.masks,left,right,rgb.shape[:2],excluded=held)
        prior = read(ROI_PHASE1/'cases'/condition/f'scene_{sid:04d}'/view/'vertices_and_roi.json')
        checks={'roi':roi == prior['new_roi'], 'entire_roi_details':details == prior['roi_determination']}
        rows.append({'condition':condition,'scene_id':sid,'view':view,'checks':checks,'match':all(checks.values())})
    if not all(r['match'] for r in rows):
        raise RuntimeError(f'Phase 1 ROI regression failed: {rows}')
    return rows


def regression_extension(condition, view, rb, rc, cache, mc):
    prior = EXT_PHASE1/'cases'/condition/'scene_0001'/view
    if not prior.is_dir():
        return None
    with np.load(prior/'comparison_masks.npz',allow_pickle=False) as z:
        checks = {
            'B_residual':np.array_equal(rb.residual,z['before_residual']),
            'B_labels':np.array_equal(rb.final_labels,z['before_labels']),
            'C_residual':np.array_equal(rc.residual,z['after_residual']),
            'C_labels':np.array_equal(rc.final_labels,z['after_labels']),
            'C_selected_mask':np.array_equal(rc.selected_space_mask,z['after_selected']),
            'effective_obstacles':np.array_equal(cache['effective_masks'],z['effective_obstacle_spines']),
            'held_occlusion':np.array_equal(rc.held_book_occlusion_mask,z['held_occlusion']),
        }
    old = read(prior/'comparison.json')
    checks.update(roi=rc.roi==old['after']['roi'],candidate_count=len(rc.spaces)==old['after']['retained_candidate_count'],
                  selected_id=rc.selected_space_id==old['after']['selected_space_id'],
                  bookend_overlap=mc['selected_bookend_overlap_px']==old['after']['selected_bookend_overlap_px'])
    row={'condition':condition,'scene_id':1,'view':view,'checks':checks,'match':all(checks.values())}
    if not row['match']:
        raise RuntimeError(f'Phase 1 extension regression failed: {row}')
    return row


def render_view(folder, label, rgb, sp, en, held, a, rb, rc, rd, cache, mb, mc, stages):
    # Reuse both Phase-1 image renderers; final required images are C unless
    # explicitly labelled before/after (B/C). No mask is inferred from a final mask.
    roi_eval.images(folder,rgb,sp,en,rc,a['roi'],rd.roi,None)
    ext_eval.save_images(folder,rgb,sp,cache,rb,rc,mb,mc)
    held_mask = np.any(sp.masks[sorted(held)],axis=0) if held else np.zeros(rgb.shape[:2],bool)
    held_image = recognition.overlay_masks(rgb,held_mask[None])
    save(folder/'held_book_spine_overlay.png',ext_eval.caption(held_image,[
        f'held indices={sorted(held)}; not extended' if held else 'HELD BOOK: NOT APPLICABLE' if 'without' in label else 'HELD BOOK: no detected indices']))
    save(folder/'roi_boundary_overlay.png',recognition.draw_selected_space(rgb,None,rc.final_labels,rc.roi))
    only=rgb.copy()
    added=np.any(cache['effective_masks'] & ~sp.masks,axis=0)
    only[added]=(.2*rgb[added]+.8*np.array([255,140,20])).astype(np.uint8)
    save(folder/'spine_extension_only_overlay.png',ext_eval.caption(only,[f'Orange=actual extension union {int(added.sum())} px; no original SAM pixels changed']))
    for name in IMAGE_NAMES:
        path=folder/name
        if name=='diagnostic_contact_sheet.png':
            continue
        if not path.is_file():
            raise RuntimeError(f'missing diagnostic image {path}')
        with Image.open(path) as im:
            array=np.asarray(im.convert('RGB'))
        stage_text=f'{label}; C first failed stage={stages[0]} reason={stages[1]}'
        save(path,title(array,stage_text))
    panels=[]
    for name in ['book_end_overlay.png','selected_roi_point.png','book_spine_extended_overlay.png',
                 'all_space_candidates_before.png','all_space_candidates_after.png','final_space_overlay.png']:
        with Image.open(folder/name) as im:
            panels.append(np.asarray(im.resize((640,400))))
    sheet=np.concatenate([np.concatenate(panels[:3],axis=1),np.concatenate(panels[3:],axis=1)],axis=0)
    save(folder/'diagnostic_contact_sheet.png',title(sheet,label+'; B=new ROI only; C=new ROI+extension'))


def run(output):
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    # Snapshot every pre-existing investigation, including earlier incomplete
    # diagnostic runs, plus ROC and all officially published storage artifacts.
    prior_roots=[p for p in (STOR/'investigations').iterdir() if p.is_dir() and p.resolve()!=output]
    protected_before={'official':previous._official_hashes(), 'prior_results':hashes(prior_roots),
                      'ROC':hashes([ROOT/'captures/thesis/ROC'])}
    sources=[Path(recognition.__file__),Path(roi_method.__file__),Path(extension.__file__),
             ROOT/'detection/pro_handbook/sam_py_demo/Storage_SAM3.py',ROOT/'storage/planner.py',
             ROOT/'detection/pro_handbook/thesis/storage_roi_spine_contact.py',Path(base.__file__)]
    source_hashes={str(p.relative_to(ROOT)):base._sha256(p) for p in sources}
    write(output/'protected_before.json',protected_before)
    write(output/'code_provenance.json',{'existing_code_sha256':source_hashes,
        'new_evaluator_sha256':base._sha256(Path(__file__)), 'new_evaluator':str(Path(__file__).relative_to(ROOT)),
        'ROI_height_constraint':roi_method.ENDPOINT_Y_TOLERANCE_RATIO,
        'POLICIES':base.POLICIES,'book_width_mm':base.TEST_BOOK_WIDTH_MM})
    for p in sources+[Path(__file__)]:
        dest=output/'source_snapshot'/p.relative_to(ROOT)
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(p,dest)
    originals=(recognition.create_roi,recognition.residual_from_roi,recognition.build_obstacle_sequence,recognition.recognize_storage_space)
    inventory=[]
    for condition in CONDITIONS:
        scenes=sorted((STOR/condition).glob('scene_[0-9][0-9][0-9][0-9]'))
        for scene in scenes:
            views={v:previous._shot(scene,v) for v in VIEWS}
            for v,shot in views.items():
                if shot:
                    required=['input_rgb.npy','depth_u16_raw.npy','camera_intrinsics.json','book_spine_masks.npz','book_end_masks.npz','storage_recognition_metadata.json']
                    missing=[f for f in required if not (shot/f).is_file()]
                    if missing:raise RuntimeError(f'missing inputs {shot}: {missing}')
            inventory.append((condition,int(scene.name.split('_')[1]),scene,views))
    write(output/'inventory.json',[{'condition':c,'scene_id':sid,'views':{v:None if p is None else str(p.relative_to(ROOT)) for v,p in views.items()}} for c,sid,_,views in inventory])
    regression={'roi_phase1':regression_roi(),'extension_phase1':[]}
    write(output/'regression.json',regression)
    scene_rows=[];view_rows=[];vertex_rows=[];extension_rows=[];suspicious=[];no_selected=[];requirements=[];overlaps=[];correction_errors=[]
    for number,(condition,sid,scene,views) in enumerate(inventory,1):
        print(f'[PHASE2 {number}/{len(inventory)}] {condition}/scene_{sid:04d}',flush=True)
        metadata=read(scene/'scene_metadata.json') if (scene/'scene_metadata.json').is_file() else None
        old_records=previous._old_candidate_records(metadata,None)
        a_status,a_selected,a_required=previous._old_scene_state(metadata,None)
        candidates={m:{} for m in 'BCD'}
        scene_folder=output/'cases'/condition/f'scene_{sid:04d}'
        scene_folder.mkdir(parents=True)
        per_view={};scene_view_rows=[]
        with tempfile.TemporaryDirectory(prefix=f'phase2-{condition}-{sid:04d}-') as tmp:
            temp=Path(tmp)
            for view,shot in views.items():
                if shot is None:continue
                folder=scene_folder/view;folder.mkdir()
                rgb=np.load(shot/'input_rgb.npy',allow_pickle=False)
                depth=np.load(shot/'depth_u16_raw.npy',allow_pickle=False)
                sp=recognition.load_npz(shot/'book_spine_masks.npz');en=recognition.load_npz(shot/'book_end_masks.npz')
                if depth.shape!=rgb.shape[:2] or sp.masks.shape[1:]!=rgb.shape[:2] or en.masks.shape[1:]!=rgb.shape[:2]:
                    raise RuntimeError(f'input shape mismatch {shot}')
                original_masks=sp.masks.copy()
                held=base._held_indices(read(shot/'storage_recognition_metadata.json'),condition)
                a=previous._old_view_summary(shot,old_records.get(view))
                data={};results={};summaries={};traces={};caches={};cc_labels={}
                for mode in 'BCD':
                    cand,summary,result,cache=evaluate(mode,condition,view,shot,held,metadata,temp)
                    candidates[mode][view]=cand;results[mode]=result;summaries[mode]=summary;caches[mode]=cache
                    trace=diagnostic._replay_candidate_trace(result,held)
                    traces[mode]=trace
                    metrics,labels=ext_eval.metrics(result,trace,np.any(en.masks,axis=0))
                    stage,code,detail=reason(result,summary,trace)
                    data[mode]={'metrics_2d':metrics,'evaluation':summary,'first_failed_stage':stage,'reason_code':code,'reason_detail':detail}
                    cc_labels[mode]=labels
                rb,rc,rd=[results[m] for m in 'BCD'];cache=caches['C'];mb=data['B']['metrics_2d'];mc=data['C']['metrics_2d']
                assert np.array_equal(original_masks,sp.masks)
                assert all(np.array_equal(cache['effective_masks'][i],sp.masks[i]) for i in held)
                added=np.any(cache['effective_masks'] & ~sp.masks,axis=0)
                preservation=ext_eval.preservation(rb,rc,cc_labels['B'],cc_labels['C'],added,np.any(en.masks,axis=0))
                for key in ['roi_equal','roi_determination_equal','obstacle_order_equal','held_front_equal','held_band_equal','held_occlusion_equal','held_policy_equal']:
                    if not preservation[key]:raise RuntimeError(f'invariant failed {key}: {shot}')
                if sid==1:
                    check=regression_extension(condition,view,rb,rc,cache,mc)
                    if check:regression['extension_phase1'].append(check)
                def mask_metrics(mask):return previous._mask_metrics(mask,rc.selected_space_mask,a['roi'])
                ac=mask_metrics(a['selected_mask']);bc=previous._mask_metrics(rb.selected_space_mask,rc.selected_space_mask,rb.roi)
                a_no_mask={k:v for k,v in a.items() if k!='selected_mask'}
                row={'condition':condition,'scene_id':sid,'view':view,
                     'A_usable':a['usable'],'A_roi':a['roi'],'A_selected_mask_available':a['selected_mask'] is not None,
                     'A_candidate_count':a['space_candidate_count'],'A_final_area_px':a['selected_mask_area_px'],
                     'A_bookend_overlap_px':None if a['selected_mask'] is None else int(np.count_nonzero(a['selected_mask'] & np.any(en.masks,axis=0))),
                     'A_C_mask_iou':ac['selected_mask_iou'],'B_C_mask_iou':bc['selected_mask_iou'],
                     'C_roi_changed_from_A':a['roi']!=rc.roi,'C_final_changed_from_A':ac['selected_mask_iou']!=1.,
                     'B_C_final_changed':bc['selected_mask_iou']!=1.,'B_C_connectivity_changed':mb['residual_component_count']!=mc['residual_component_count'],
                     'spines_extended':sum(s['status']=='EXTENDED' for s in cache['logs']),
                     'spines_not_extended':sum(s['status']!='EXTENDED' and s['status']!='HELD_BOOK_EXCLUDED' for s in cache['logs']),
                     'added_obstacle_union_px':int(added.sum()),
                     'nonbookend_core_retention_B_C':preservation['selected_nonbookend_core_retention_ratio'],
                     'C_reason_code':data['C']['reason_code'],'C_failure_detail':data['C']['reason_detail'],
                     'visual_status':'NEEDS_REVIEW'}
                for mode in 'BCD':
                    met=data[mode]['metrics_2d'];ev=summaries[mode]
                    row.update({f'{mode}_usable':ev['usable'],f'{mode}_roi':results[mode].roi,
                                f'{mode}_roi_error':results[mode].roi_error,f'{mode}_candidate_count':met['retained_candidate_count'],
                                f'{mode}_raw_component_count':met['raw_pair_component_count'],f'{mode}_residual_components':met['residual_component_count'],
                                f'{mode}_final_area_px':met['selected_area_px'],f'{mode}_selected_space_id':met['selected_space_id'],
                                f'{mode}_bookend_overlap_px':met['selected_bookend_overlap_px'],
                                f'{mode}_upper_reach':ev['upper_reach_valid'],f'{mode}_physical_bottleneck_mm':ev['physical_bottleneck_mm'],
                                f'{mode}_classification':ev['classification'],f'{mode}_planning':ev['plan_decision'],f'{mode}_reason_code':data[mode]['reason_code']})
                issues=[]
                if rc.roi is None:issues.append('ROI_UNDETERMINED')
                elif (rc.roi[2]-rc.roi[0])/rgb.shape[1]<.25 or (rc.roi[2]-rc.roi[0])/rgb.shape[1]>.95:issues.append('ROI_WIDTH_HEURISTIC_0.25_0.95')
                if any(s.get('warnings') for s in cache['logs']):issues.append('EXTENSION_WARNING_OR_REJECTED_DIRECTION')
                if rb.selected_space_id is not None and rc.selected_space_id is None:issues.append('EXTENSION_FINAL_SPACE_DISAPPEARED')
                if bc['selected_mask_iou'] is None or bc['selected_mask_iou']<.8:issues.append('LARGE_FINAL_CHANGE_B_C_IOU_LT_0.8')
                if mc['selected_bookend_overlap_px']>0:issues.append('BOOKEND_OVERLAP_REMAINS')
                if summaries['B']['usable'] and not summaries['C']['usable']:issues.append('USABLE_B_TO_C_REGRESSION')
                if a['usable'] is True and not summaries['C']['usable']:issues.append('USABLE_A_TO_C_REGRESSION')
                if preservation['selected_nonbookend_core_retention_ratio'] is not None and preservation['selected_nonbookend_core_retention_ratio']<.95:issues.append('SELECTED_CORE_RETENTION_BELOW_0.95')
                for issue in issues:suspicious.append({'condition':condition,'scene_id':sid,'view':view,'issue':issue,'status':'NEEDS_REVIEW'})
                for side in ['left','right']:
                    d=rc.roi_determination.get(side+'_book_end_boundary')
                    if d:
                        for vertex in d.get('vertices',[{}]):
                            vertex_rows.append({'condition':condition,'scene_id':sid,'view':view,'side':side,
                                'bookend_index':d.get('book_end_index'),'vertex_count':d.get('extraction',{}).get('vertex_count'),
                                'spine_index':d.get('spine_index'),'spine_top_y':d.get('spine_y_top'),'spine_bottom_y':d.get('spine_y_bottom'),
                                'selected_vertex_id':d.get('selected_vertex_id'),'selected_point':d.get('selected_point'),
                                'status':d.get('status'),'reason':d.get('reason'),**vertex})
                for log in cache['logs']:
                    extension_rows.append({'condition':condition,'scene_id':sid,'view':view,
                        'original_area_px':int(sp.masks[log['spine_index']].sum()),**log})
                if mc['selected_bookend_overlap_px'] or row['A_bookend_overlap_px'] or mb['selected_bookend_overlap_px']:
                    overlaps.append({'condition':condition,'scene_id':sid,'view':view,'A_overlap_px':row['A_bookend_overlap_px'],
                                     'B_overlap_px':mb['selected_bookend_overlap_px'],'C_overlap_px':mc['selected_bookend_overlap_px']})
                render_view(folder,f'{condition} scene_{sid:04d} {view}',rgb,sp,en,held,a,rb,rc,rd,cache,mb,mc,
                            (data['C']['first_failed_stage'],data['C']['reason_code']))
                write(folder/'comparison.json',{'condition':condition,'scene_id':sid,'view':view,'A':a_no_mask,**data,
                     'roi_vertex_details':rc.roi_determination,'preservation_B_C':preservation,'issues':issues,
                     'source_shot':str(shot.relative_to(ROOT)),'original_masks_unchanged':True,'held_not_extended':True,
                     'stage_note':'view masks are 2D pre-selected-view correction; scene-selected artifacts include existing post-selection correction'})
                write(folder/'extension_logs.json',cache['logs'])
                np.savez_compressed(folder/'comparison_masks.npz',B_residual=rb.residual,C_residual=rc.residual,
                    B_labels=rb.final_labels,C_labels=rc.final_labels,D_labels=rd.final_labels,
                    B_selected=rb.selected_space_mask,C_selected=rc.selected_space_mask,D_selected=rd.selected_space_mask,
                    effective_obstacles=cache['effective_masks'],extension_union=added,held_occlusion=rc.held_book_occlusion_mask)
                for mode in 'BCD':
                    write(folder/f'{mode}_candidate_evaluation.json',data[mode])
                per_view[view]={'row':row,'folder':folder,'A':a_no_mask}
                view_rows.append(row);scene_view_rows.append(row)
                write(output/'regression.json',regression)
                write(output/'progress.json',{'status':'running','completed_scenes':number-1,'completed_views':len(view_rows),
                      'current_scene':f'{condition}/scene_{sid:04d}','current_view':view})
                # Do not retain 207x masks in memory; serialized records suffice.
                del traces,cc_labels,results,caches,cache
            scene_row={'condition':condition,'scene_id':sid,'A_status':a_status,'A_selected_view':a_selected,
                       'A_view3_required':a_required,'view3_available':views['view3'] is not None}
            selected_images={}
            for mode in 'BCD':
                selected,required,selection_reason=choose_views(candidates[mode])
                name=None if selected is None else selected.label
                scene_row.update({f'{mode}_status':'success' if selected is not None else 'failure',f'{mode}_selected_view':name,
                                  f'{mode}_view3_required':required,f'{mode}_selection_reason':selection_reason})
                requirements.append({'condition':condition,'scene_id':sid,'method':mode,'view1_usable':candidates[mode]['view1'].usable,
                    'view2_usable':candidates[mode]['view2'].usable,'view3_available':views['view3'] is not None,'view3_required':required,
                    'view3_eligible_for_selection':required and views['view3'] is not None,'selected_view':name,
                    'missing_required_view3':required and views['view3'] is None})
                if name=='view3' and not required:raise RuntimeError('unnecessary view3 selected')
                if selected is None:
                    image=roi_eval._placeholder((720,1280),'NO SELECTED VIEW') if hasattr(roi_eval,'_placeholder') else np.full((720,1280,3),30,np.uint8)
                    selected_images[mode]=ext_eval.caption(image,[f'{mode}: NO SELECTED VIEW',selection_reason[:300]])
                else:
                    selected_summary={}
                    try:
                        base._persist_selected_artifacts(output_dir=output,condition=condition,scene_id=sid,
                                                        policy_name=mode,candidate=selected,summary=selected_summary)
                        art=output/'selected_artifacts'/condition/f'scene_{sid:04d}'/mode
                        with Image.open(art/'final_space_overlay.png') as im:image=np.asarray(im.convert('RGB'))
                        # Publish corrected scene mask separately; preserve pre-correction view mask.
                        with np.load(art/'selected_space_mask.npz') as z:corrected=np.asarray(z['selected_space_mask'],bool)
                        en=recognition.load_npz(views[name]/'book_end_masks.npz')
                        selected_summary['corrected_bookend_overlap_px']=int(np.count_nonzero(corrected & np.any(en.masks,axis=0)))
                        write(art/'selected_summary.json',selected_summary)
                    except Exception as exc:
                        correction_errors.append({'condition':condition,'scene_id':sid,'method':mode,'error':str(exc)})
                        suspicious.append({'condition':condition,'scene_id':sid,'view':name,'issue':'POST_SELECTION_CORRECTION_ERROR','status':'NEEDS_REVIEW'})
                        with Image.open(per_view[name]['folder']/'final_space_overlay.png') as im:image=np.asarray(im.convert('RGB'))
                        selected_summary['post_selection_error']=str(exc)
                    scene_row[f'{mode}_selected_artifacts']=selected_summary
                    selected_images[mode]=ext_eval.caption(image,[f'{mode}: selected={name}; post-selection correction status is in selected summary'])
            scene_row.update(C_selected_changed_from_A=None if a_status=='unknown' else a_selected!=scene_row['C_selected_view'],
                             C_selected_changed_from_B=scene_row['B_selected_view']!=scene_row['C_selected_view'],
                             C_new_view3_from_A=None if a_required is None else not a_required and scene_row['C_view3_required'],
                             C_new_view3_from_B=not scene_row['B_view3_required'] and scene_row['C_view3_required'],
                             C_missing_required_view3=scene_row['C_view3_required'] and views['view3'] is None,
                             category='NEEDS_REVIEW')
            for key in ['C_selected_changed_from_A','C_selected_changed_from_B','C_new_view3_from_A','C_new_view3_from_B']:
                if scene_row[key]:suspicious.append({'condition':condition,'scene_id':sid,'view':'scene','issue':key,'status':'NEEDS_REVIEW'})
            if not scene_row['C_selected_view']:
                for v in per_view:
                    no_selected.append({'condition':condition,'scene_id':sid,'view':v,'C_reason_code':per_view[v]['row']['C_reason_code'],
                        'C_reason_detail':per_view[v]['row']['C_failure_detail'],'view3_available':views['view3'] is not None,
                        'missing_required_view3':scene_row['C_missing_required_view3']})
            # A uses the saved selected view and overlay, not an offline guess.
            ash=views.get(a_selected) if a_selected else None
            if ash and (ash/'final_space_overlay.png').is_file():
                with Image.open(ash/'final_space_overlay.png') as im:aim=np.asarray(im.convert('RGB'))
                selected_images['A']=ext_eval.caption(aim,[f'A saved official selected={a_selected}'])
            else:
                selected_images['A']=ext_eval.caption(np.full((720,1280,3),30,np.uint8),['A saved selection UNKNOWN / unavailable' if a_status=='unknown' else 'A NO SELECTED VIEW'])
            panels=[]
            for mode in 'ABCD':
                image=title(selected_images[mode],f'{condition} scene_{sid:04d}; {mode}')
                panels.append(np.asarray(Image.fromarray(image).resize((960,600))))
            sheet=np.concatenate([np.concatenate(panels[:2],axis=1),np.concatenate(panels[2:],axis=1)],axis=0)
            save(scene_folder/'scene_comparison.png',sheet)
            write(scene_folder/'scene_comparison.json',scene_row)
        scene_rows.append(scene_row)
        csv(output/'scene_comparison.csv',scene_rows);csv(output/'view_comparison.csv',view_rows)
        write(output/'progress.json',{'status':'running','completed_scenes':number,'completed_views':len(view_rows)})
    return finalize(output,inventory,protected_before,prior_roots,source_hashes,originals,regression,
                    scene_rows,view_rows,vertex_rows,extension_rows,suspicious,no_selected,requirements,overlaps,correction_errors)


def finalize(output,inventory,before,prior_roots,source_hashes,originals,regression,scenes,views,vertices,extensions,suspicious,no_selected,requirements,overlaps,correction_errors):
    csv(output/'roi_vertex_details.csv',vertices);csv(output/'spine_extension_details.csv',extensions)
    csv(output/'suspicious_cases.csv',suspicious);csv(output/'no_selected_view_analysis.csv',no_selected)
    csv(output/'view3_requirements.csv',requirements);csv(output/'bookend_overlap_analysis.csv',overlaps)
    csv(output/'selected_view_changes.csv',[s for s in scenes if s['C_selected_changed_from_A'] or s['C_selected_changed_from_B']])
    protected_after={'official':previous._official_hashes(),'prior_results':hashes(prior_roots),'ROC':hashes([ROOT/'captures/thesis/ROC'])}
    differences={category:[k for k in sorted(set(before[category])|set(after)) if before[category].get(k)!=after.get(k)]
                 for category,after in protected_after.items()}
    source_changes=[p for p,sha in source_hashes.items() if base._sha256(ROOT/p)!=sha]
    restored=all(a is b for a,b in zip(originals,(recognition.create_roi,recognition.residual_from_roi,recognition.build_obstacle_sequence,recognition.recognize_storage_space)))
    image_count=sum((output/'cases'/r['condition']/f'scene_{r["scene_id"]:04d}'/r['view']/n).is_file() for r in views for n in IMAGE_NAMES)
    counts={}
    for condition in CONDITIONS:
        ss=[s for s in scenes if s['condition']==condition];vv=[v for v in views if v['condition']==condition]
        ee=[e for e in extensions if e['condition']==condition]
        counts[condition]={
            'scene_count':len(ss),'view_count':len(vv),
            'methods':{m:{'success_scenes':sum(s[f'{m}_status']=='success' for s in ss),
                          'failure_scenes':sum(s[f'{m}_status']=='failure' for s in ss),
                          'unknown_scenes':sum(s[f'{m}_status']=='unknown' for s in ss),
                          'usable_views':sum(v.get(f'{m}_usable') is True for v in vv),
                          'unknown_usable_views':sum(v.get(f'{m}_usable') is None for v in vv)} for m in 'ABCD'},
            'C_roi_undetermined_views':sum(v['C_roi'] is None for v in vv),
            'C_roi_changed_from_A_views':sum(v['C_roi_changed_from_A'] for v in vv),
            'C_selected_view_changed_from_A':sum(s['C_selected_changed_from_A'] is True for s in ss),
            'C_selected_view_changed_from_B':sum(s['C_selected_changed_from_B'] for s in ss),
            'extension_success_instances':sum(e['status']=='EXTENDED' for e in ee),
            'extension_skip_instances':sum(e['status']!='EXTENDED' and e['status']!='HELD_BOOK_EXCLUDED' for e in ee),
            'held_excluded_instances':sum(e['status']=='HELD_BOOK_EXCLUDED' for e in ee),
            'extension_warning_instances':sum(bool(e.get('warnings')) for e in ee),
            'B_C_connectivity_changed_views':sum(v['B_C_connectivity_changed'] for v in vv),
            'B_C_final_changed_views':sum(v['B_C_final_changed'] for v in vv),
            'C_final_changed_from_A_views':sum(v['C_final_changed_from_A'] for v in vv),
            'C_bookend_overlap_views':sum(v['C_bookend_overlap_px']>0 for v in vv),
            'B_bookend_overlap_sum_px':sum(v['B_bookend_overlap_px'] for v in vv),
            'C_bookend_overlap_sum_px':sum(v['C_bookend_overlap_px'] for v in vv),
            'C_view3_required_scenes':sum(s['C_view3_required'] for s in ss),
            'C_missing_view3_scenes':sum(s['C_missing_required_view3'] for s in ss),
            'C_new_view3_from_A_scenes':sum(s['C_new_view3_from_A'] is True for s in ss),
            'C_new_view3_from_B_scenes':sum(s['C_new_view3_from_B'] for s in ss),
            'B_to_C_usable_regression_views':sum(v['B_usable'] and not v['C_usable'] for v in vv),
            'B_to_C_usable_recovery_views':sum(not v['B_usable'] and v['C_usable'] for v in vv),
            'C_no_selected_reasons':dict(Counter(v['C_reason_code'] for v in vv if any(s['scene_id']==v['scene_id'] and not s['C_selected_view'] for s in ss))),
        }
    summary={'status':'COMPLETE_AWAITING_USER_VISUAL_REVIEW','scene_count':len(scenes),'view_count':len(views),
             'counts':counts,'required_view_image_count':image_count,'expected_view_image_count':16*len(views),
             'scene_comparison_image_count':sum((output/'cases'/s['condition']/f'scene_{s["scene_id"]:04d}'/'scene_comparison.png').is_file() for s in scenes),
             'ROI_phase1_regression_matches':sum(r['match'] for r in regression['roi_phase1']),
             'extension_phase1_regression_matches':sum(r['match'] for r in regression['extension_phase1']),
             'protected_file_counts':{k:len(v) for k,v in before.items()},'protected_changed_files':differences,
             'existing_source_changed_files':source_changes,'normal_functions_restored':restored,
             'post_selection_correction_errors':correction_errors,
             'suspicious_rows':len(suspicious),'no_selected_scenes':[f'{s["condition"]}/scene_{s["scene_id"]:04d}' for s in scenes if not s['C_selected_view']],
             'missing_required_view3_scenes':[f'{s["condition"]}/scene_{s["scene_id"]:04d}' for s in scenes if s['C_missing_required_view3']],
             'all_semantic_classifications':'NEEDS_REVIEW; usable is algorithmic feasibility, not GT correctness',
             'hardware_live_sam3_executed':False,'formal_replacement_executed':False}
    write(output/'summary.json',summary);write(output/'protected_after.json',protected_after)
    make_reports(output,summary,scenes,views,suspicious)
    if any(differences.values()) or source_changes or not restored:raise RuntimeError('protection/invariant failure')
    if image_count!=16*len(views) or len(regression['extension_phase1'])!=4:raise RuntimeError('missing output/regression')
    write(output/'progress.json',{'status':summary['status'],'completed_scenes':len(scenes),'completed_views':len(views)})
    return summary


def make_reports(output,summary,scenes,views,suspicious):
    prioritized={(r['condition'],r['scene_id']) for r in suspicious}
    manual=['# Phase 2 manual review','',
            'A=saved official, B=new ROI only, C=new ROI plus tilted spine extension, D=old four-point replay.',
            'All cases are NEEDS_REVIEW pending user inspection. View images are pre-selected-view correction; scene images use the existing selected-view correction.','',
            '## Priority scenes','']
    for s in scenes:
        if (s['condition'],s['scene_id']) in prioritized:
            rel=Path('cases')/s['condition']/f'scene_{s["scene_id"]:04d}'
            issues=sorted({r['issue'] for r in suspicious if r['condition']==s['condition'] and r['scene_id']==s['scene_id']})
            manual.append(f'- [{s["condition"]}/scene_{s["scene_id"]:04d}]({rel/"scene_comparison.png"}): '+', '.join(issues))
    manual+=['','## All 100 condition scenes','']
    for s in scenes:
        rel=Path('cases')/s['condition']/f'scene_{s["scene_id"]:04d}'
        manual += [f'### {s["condition"]}/scene_{s["scene_id"]:04d}','',
                   f'A selected={s["A_selected_view"]}; B={s["B_selected_view"]}; C={s["C_selected_view"]}; D={s["D_selected_view"]}; C view3 required={s["C_view3_required"]}, missing={s["C_missing_required_view3"]}.','',
                   f'- [Scene comparison]({rel/"scene_comparison.png"}) / [scene JSON]({rel/"scene_comparison.json"})']
        for v in [r for r in views if r['condition']==s['condition'] and r['scene_id']==s['scene_id']]:
            vr=rel/v['view']
            manual.append(f'- {v["view"]}: {v["C_reason_code"]}; [sheet]({vr/"diagnostic_contact_sheet.png"}), [vertex]({vr/"selected_roi_point.png"}), [extension]({vr/"book_spine_extended_overlay.png"}), [change]({vr/"selected_space_change_overlay.png"}), [details]({vr/"comparison.json"})')
        manual.append('')
    (output/'manual_review.md').write_text('\n'.join(manual)+'\n',encoding='utf-8')
    report=['# Phase 2: new Bookend ROI + tilted Spine extension','',
            '## Scope and fixed algorithms','',
            '100 saved conditions and all available views. Phase-1 ROI and extension modules are imported without edits. ROI endpoint tolerance=10%; polygon epsilon=1%; extension thresholds unchanged. Saved RGB-D/SAM only. No SAM inference or hardware.',
            'A is read-only official saved evidence, B/C/D are replayed with the same existing geometry/planner settings. Held-book width is 15mm. An unavailable capture pose is a logged offline placeholder used only to satisfy the candidate type, not to infer robot state.',
            '', 'View1 and view2 alone determine whether view3 is required. Saved view3 is evaluated for diagnostics but never selected when either first view is usable. Existing post-selection triangular correction is executed only after ranking and saved separately under selected_artifacts; it never reranks views.',
            '', 'All mask comparisons in view_comparison.csv use pre-selected-view-correction 2D masks. Official saved mask/overlay stages can differ; A is not silently normalized into a replay. In particular unavailable official scene metadata is UNKNOWN rather than failure.',
            '', '## Counts by condition','', '```json',json.dumps(summary['counts'],ensure_ascii=False,indent=2),'```','',
            '## Regression and protection','',
            f'ROI Phase 1: {summary["ROI_phase1_regression_matches"]}/7 exact entire ROI details. Extension Phase 1: {summary["extension_phase1_regression_matches"]}/4 exact masks, labels, ROI, candidates, final ID and overlap.',
            f'Protected counts: {summary["protected_file_counts"]}. Changed files: {summary["protected_changed_files"]}. Existing source changes: {summary["existing_source_changed_files"]}.',
            f'All {summary["required_view_image_count"]}/{summary["expected_view_image_count"]} required view images and {summary["scene_comparison_image_count"]} scene comparisons saved.',
            '', '## Interpretation and limits','',
            'Usable=true is algorithmic feasibility, not ground-truth correctness. The greater number of separated free-region components can indicate closed wraparound, but topology alone does not prove a correct storage space. Lost/gained final masks and same-pair central retention are recorded for manual inspection.',
            'suspicious_cases.csv thresholds are reporting heuristics only (ROI width outside 25%-95% of image; B/C final IoU below 0.8; central non-Bookend retention below 95%). They do not modify any recognition decision. Every remaining Bookend overlap, rejected extension direction, usable regression and selected-view/view3 change is flagged.',
            'Automatic semantic improvement/degradation counts are intentionally not invented without aligned per-view GT. comparisons/needs_review contains all scene comparisons; improved/unchanged/degraded are reserved for later user review. Empty groups do not mean zero real improvements.',
            '',f'Post-selection correction errors: {summary["post_selection_correction_errors"]}',
            '', '## C no selected view','']
    report += ['- '+s for s in summary['no_selected_scenes']]
    report += ['', '## Missing required view3','']+['- '+s for s in summary['missing_required_view3_scenes']]
    report += ['', '[Open all scene images](manual_review.md). Stop for user review; official RGB, metadata and logs were not replaced.']
    (output/'report.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    for group in ['improved','unchanged','degraded','needs_review']:
        (output/'comparisons'/group).mkdir(parents=True,exist_ok=True)
    for s in scenes:
        shutil.copy2(output/'cases'/s['condition']/f'scene_{s["scene_id"]:04d}'/'scene_comparison.png',
                     output/'comparisons/needs_review'/f'{s["condition"]}_scene_{s["scene_id"]:04d}.png')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path)
    args=parser.parse_args()
    output=args.output_dir or STOR/'investigations'/('roi_bookend_spine_extension_phase2_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    try:
        result=run(output.resolve())
        print(json.dumps(result,ensure_ascii=False,indent=2))
    except Exception:
        if output.exists():
            write(output/'run_exception.json',{'error':traceback.format_exc(),'status':'FAILED_WITH_CHECKPOINTS'})
        raise
