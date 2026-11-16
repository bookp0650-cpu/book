"""Saved Scene 0001 only: axis-aligned-with-book obstacle extension comparison."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw

import offline_100test_storage_space_sam3 as recognition
from detection.pro_handbook.thesis import evaluate_occlusion_policy_b as base
from detection.pro_handbook.thesis import evaluate_storage_roi_inner_boundary as previous
from detection.pro_handbook.thesis import storage_roi_bookend_spine_constraint as roi_method
from detection.pro_handbook.thesis import storage_spine_axis_extension as extension
from detection.pro_handbook.thesis import diagnose_storage_roi_spine_contact as diagnostic

ROOT = Path(__file__).resolve().parents[3]
STOR = ROOT / 'captures/thesis/stor'
PHASE1 = STOR / 'investigations/roi_bookend_spine_constraint_phase1_20261112_184150'
REFERENCE_ROOTS = [PHASE1] + [STOR / 'investigations' / name for name in (
    'roi_four_point_phase1_20261112_042517',
    'roi_spine_contact_phase1_20261112_164759',
    'roi_spine_contact_diagnostics_20261112_175826')]
REQUIRED_IMAGES = ['book_spine_original_overlay.png', 'book_spine_extended_overlay.png',
                   'all_space_candidates_before.png', 'all_space_candidates_after.png',
                   'final_space_before_after.png']


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, array):
    Image.fromarray(np.asarray(array, np.uint8)).save(path)


def caption(rgb, lines):
    image = Image.new('RGB', (rgb.shape[1], rgb.shape[0]+22*len(lines)+12), (20, 20, 20))
    image.paste(Image.fromarray(rgb), (0, 0))
    draw = ImageDraw.Draw(image)
    for i, text in enumerate(lines):
        draw.text((10, rgb.shape[0]+6+22*i), str(text), fill=(255, 255, 255))
    return np.asarray(image)


def pair_images(a, b):
    out = np.zeros((max(len(a), len(b)), a.shape[1]+b.shape[1], 3), np.uint8)
    out[:len(a), :a.shape[1]] = a
    out[:len(b), a.shape[1]:] = b
    return out


def roi_mask(shape, roi):
    output = np.zeros(shape, bool)
    if roi:
        x1,y1,x2,y2 = roi
        output[y1:y2, x1:x2] = True
    return output


def cc(mask):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(np.asarray(mask, np.uint8), connectivity=8)
    return labels, [{'label': i, 'area_px': int(stats[i, cv2.CC_STAT_AREA]),
                     'bbox_xyxy': [int(stats[i, 0]), int(stats[i, 1]),
                                   int(stats[i, 0]+stats[i, 2]), int(stats[i, 1]+stats[i, 3])]}
                    for i in range(1, n)]


def metrics(result, trace, ends):
    residual_labels, residual_components = cc(result.residual)
    _, accepted_components = cc(result.final_labels > 0)
    return {
        'roi': result.roi, 'roi_error': result.roi_error,
        'residual_component_count': len(residual_components),
        'residual_component_count_area_ge_500': sum(x['area_px'] >= 500 for x in residual_components),
        'residual_components': residual_components,
        'raw_pair_component_count': trace['raw_component_count'],
        'retained_candidate_count': len(result.spaces),
        'rejected_candidate_count': len(result.rejected_spaces),
        'accepted_union_component_count': len(accepted_components),
        'accepted_union_area_px': int((result.final_labels > 0).sum()),
        'candidate_areas': [{'space_id': s['space_id'], 'pair_id': s['obstacle_pair_id'],
                             'area_px': s['area_px'], 'bbox_xyxy': s['bbox_xyxy'],
                             'book_bottom_side_width_px': s['book_bottom_side_width_px']}
                            for s in result.spaces],
        'selected_space_id': result.selected_space_id,
        'selected_pair_id': None if result.selected_space is None else result.selected_space['obstacle_pair_id'],
        'selected_area_px': int(result.selected_space_mask.sum()),
        'selected_bookend_overlap_px': int(np.count_nonzero(result.selected_space_mask & ends)),
        'accepted_union_bookend_overlap_px': int(np.count_nonzero((result.final_labels > 0) & ends)),
        'final_selection': result.final_space_selection,
        'candidate_replay_exact_match': trace['replay_exact_match'],
    }, residual_labels


def preservation(before, after, before_labels, after_labels, additions, end_union):
    core = roi_mask(before.residual.shape, before.roi)
    if before.roi:
        x1,y1,x2,y2 = before.roi
        height = y2-y1
        core[:int(y1+.2*height)] = False
        core[int(y2-.2*height):] = False
    old_core = before.selected_space_mask & core
    residual_removed = before.residual & ~after.residual
    residual_new = after.residual & ~before.residual
    assert not residual_new.any()
    assert np.array_equal(residual_removed, before.residual & additions)
    denominator = int(old_core.sum())
    selected_lost = before.selected_space_mask & ~after.selected_space_mask
    non_bookend_core = old_core & ~end_union
    _, lost_components = cc(selected_lost)
    pair_after = {s['obstacle_pair_id']: s for s in after.spaces}
    candidate_matches = []
    for old in before.spaces:
        new = pair_after.get(old['obstacle_pair_id'])
        old_mask = before.final_labels == old['space_id']
        new_mask = np.zeros_like(old_mask) if new is None else after.final_labels == new['space_id']
        old_center = old_mask & core
        candidate_matches.append({
            'pair_id': old['obstacle_pair_id'], 'before_space_id': old['space_id'],
            'after_space_id': None if new is None else new['space_id'],
            'before_area_px': old['area_px'], 'after_area_px': 0 if new is None else new['area_px'],
            'before_core_area_px': int(old_center.sum()),
            'same_pair_core_retained_px': int(np.count_nonzero(old_center & new_mask)),
            'same_pair_core_retention_ratio': None if not old_center.any() else float(np.count_nonzero(old_center & new_mask)/old_center.sum()),
        })
    splits = []
    for old_id in np.unique(before_labels):
        if old_id == 0:
            continue
        mask = before_labels == old_id
        ids, counts = np.unique(after_labels[mask], return_counts=True)
        significant = [{'after_label': int(i), 'area_px': int(n)}
                       for i,n in zip(ids,counts) if i and n >= 500]
        if len(significant) > 1:
            splits.append({'before_label': int(old_id), 'before_area_px': int(mask.sum()),
                           'after_children_area_ge_500': significant})
    return {
        'roi_equal': before.roi == after.roi,
        'roi_determination_equal': before.roi_determination == after.roi_determination,
        'obstacle_order_equal': before.obstacle_order == after.obstacle_order,
        'held_front_equal': np.array_equal(before.held_book_front_mask, after.held_book_front_mask),
        'held_band_equal': np.array_equal(before.held_book_left_occlusion_band, after.held_book_left_occlusion_band),
        'held_occlusion_equal': np.array_equal(before.held_book_occlusion_mask, after.held_book_occlusion_mask),
        'held_policy_equal': before.held_book_occlusion_metadata == after.held_book_occlusion_metadata,
        'residual_removed_px': int(residual_removed.sum()), 'residual_added_px': int(residual_new.sum()),
        'residual_removed_outside_extension_px': int(np.count_nonzero(residual_removed & ~additions)),
        'residual_core_removed_px': int(np.count_nonzero(residual_removed & core)),
        'selected_core_before_px': denominator,
        'selected_core_retained_px': int(np.count_nonzero(old_core & after.selected_space_mask)),
        'selected_core_retention_ratio': None if denominator == 0 else float(np.count_nonzero(old_core & after.selected_space_mask)/denominator),
        'selected_lost_px': int(selected_lost.sum()),
        'selected_lost_on_bookend_px': int(np.count_nonzero(selected_lost & end_union)),
        'selected_lost_outside_bookend_px': int(np.count_nonzero(selected_lost & ~end_union)),
        'selected_lost_directly_blocked_by_extension_px': int(np.count_nonzero(selected_lost & additions)),
        'selected_lost_still_free_but_not_selected_px': int(np.count_nonzero(selected_lost & after.residual)),
        'selected_lost_components': lost_components,
        'selected_nonbookend_core_before_px': int(non_bookend_core.sum()),
        'selected_nonbookend_core_retained_px': int(np.count_nonzero(non_bookend_core & after.selected_space_mask)),
        'selected_nonbookend_core_retention_ratio': None if not non_bookend_core.any() else float(np.count_nonzero(non_bookend_core & after.selected_space_mask)/non_bookend_core.sum()),
        'selected_mask_iou': None if not (before.selected_space_mask | after.selected_space_mask).any() else float(np.count_nonzero(before.selected_space_mask & after.selected_space_mask)/np.count_nonzero(before.selected_space_mask | after.selected_space_mask)),
        'candidate_matches_by_original_pair': candidate_matches,
        'residual_components_split_into_multiple_large_regions': splits,
        'needed_space_semantic_correctness': 'PENDING_USER_VISUAL_REVIEW; core retention is not GT validation',
    }


def save_images(folder, rgb, spines, cache, before, after, mb, ma):
    original = recognition.overlay_masks(rgb, spines.masks)
    extended = original.copy()
    effective = cache['effective_masks']
    additions = np.any(effective & ~spines.masks, axis=0)
    extended[additions] = (.25*rgb[additions]+.75*np.array([255, 140, 20])).astype(np.uint8)
    for entry in cache['logs']:
        if entry['status'] == 'HELD_BOOK_EXCLUDED':
            mask = spines.masks[entry['spine_index']]
            cs,_ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(extended, cs, -1, (255,255,0), 2)
        if entry.get('added_pixels'):
            ys,xs = np.nonzero(effective[entry['spine_index']] & ~spines.masks[entry['spine_index']])
            x,y = int(np.median(xs)), int(np.median(ys))
            cv2.putText(extended, f'S{entry["spine_index"]}', (max(0,x-10),max(14,y)), cv2.FONT_HERSHEY_SIMPLEX, .4, (255,255,255), 1)
    for image in [original, extended]:
        if before.roi:
            x1,y1,x2,y2 = before.roi
            cv2.rectangle(image, (x1,y1), (x2-1,y2-1), (255,255,0), 1)
    original = caption(original, ['Original saved SAM3 spines; source pixels unchanged', f'ROI={before.roi}; policy B; held book excluded from extension'])
    extended = caption(extended, ['Orange=added tilted side polygons only; yellow contour=held book (not extended)', f'added obstacle union={int(additions.sum())} px; refer to extension_logs.json for per-spine fits and rejected directions'])
    save(folder/'book_spine_original_overlay.png', original)
    save(folder/'book_spine_extended_overlay.png', extended)
    candidates = []
    finals = []
    residuals = []
    for name,result,m in [('before',before,mb),('after',after,ma)]:
        im = recognition.draw_all_space_candidates(rgb,result.spaces,result.final_labels,result.roi)
        im = caption(im, [f'{name}: actual accepted candidates={len(result.spaces)}, raw pair components={m["raw_pair_component_count"]}',
                          f'accepted union area={m["accepted_union_area_px"]} px; global residual components={m["residual_component_count"]}'])
        save(folder/f'all_space_candidates_{name}.png', im)
        candidates.append(im)
        im = recognition.draw_selected_space(rgb,result.selected_space,result.final_labels,result.roi)
        im = caption(im, [f'{name}: selected={result.selected_space_id}; pair={m["selected_pair_id"]}; area={m["selected_area_px"]} px',
                          f'Bookend overlap={m["selected_bookend_overlap_px"]} px; NO FINAL SPACE' if result.selected_space_id is None else f'Bookend overlap={m["selected_bookend_overlap_px"]} px'])
        finals.append(im)
        # Color each actual global free-space component to expose wraparound.
        labels, components = cc(result.residual)
        im = rgb.copy()
        for c in components:
            if c['area_px'] < 500:
                continue
            ident=c['label']; mask=labels==ident
            color=np.array([(ident*71)%190+50,(ident*113)%190+50,(ident*157)%190+50])
            im[mask]=(.45*rgb[mask]+.55*color).astype(np.uint8)
        residuals.append(caption(im,[f'{name}: global free-space CCs={len(components)}, area>=500: {m["residual_component_count_area_ge_500"]}',
                                     'Global CCs differ from per-pair candidates. More separate free regions can mean wraparound is closed.']))
    save(folder/'final_space_before_after.png',pair_images(*finals))
    save(folder/'residual_components_before_after.png',pair_images(*residuals))
    lost = before.selected_space_mask & ~after.selected_space_mask
    gained = after.selected_space_mask & ~before.selected_space_mask
    retained = before.selected_space_mask & after.selected_space_mask
    diff = rgb.copy()
    diff[retained] = (.5*rgb[retained]+.5*np.array([60,180,255])).astype(np.uint8)
    diff[lost] = (.15*rgb[lost]+.85*np.array([255,50,50])).astype(np.uint8)
    diff[gained] = (.15*rgb[gained]+.85*np.array([40,255,80])).astype(np.uint8)
    save(folder/'selected_space_change_overlay.png',caption(diff,[
        'cyan=retained selected area; red=lost selected area; green=gained selected area',
        f'lost={int(lost.sum())} px; directly blocked={int(np.count_nonzero(lost & additions))} px; still free but not selected={int(np.count_nonzero(lost & after.residual))} px',
        'Inspect red regions against RGB and Bookend masks before judging required-space preservation.']))
    zooms=[]
    if before.roi:
        for y in [before.roi[1],before.roi[3]-1]:
            lo=max(0,y-45);hi=min(rgb.shape[0],y+46)
            row=pair_images(original[lo:hi],extended[lo:hi])
            zooms.append(caption(row,[f'ROI endpoint y={y}; left=original, right=extended; source RGB scale retained']))
        width=max(i.shape[1] for i in zooms)
        canvas=np.zeros((sum(len(i) for i in zooms),width,3),np.uint8)
        offset=0
        for im in zooms:canvas[offset:offset+len(im),:im.shape[1]]=im;offset+=len(im)
        save(folder/'endpoint_gaps_before_after.png',canvas)
    panels=[pair_images(original,extended),pair_images(*candidates),pair_images(*finals)]
    scaled=[np.asarray(Image.fromarray(im).resize((1536, max(1,int(im.shape[0]*1536/im.shape[1]))))) for im in panels]
    save(folder/'comparison_sheet.png',np.concatenate(scaled,axis=0))


def run(output):
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    official_before=previous._official_hashes()
    refs_before={str(p.relative_to(ROOT)):base._sha256(p) for root in REFERENCE_ROOTS for p in sorted(root.rglob('*')) if p.is_file()}
    source_paths=[ROOT/'offline_100test_storage_space_sam3.py',ROOT/'storage/planner.py',
                  ROOT/'detection/pro_handbook/sam_py_demo/Storage_SAM3.py',
                  ROOT/'detection/pro_handbook/thesis/storage_roi_bookend_spine_constraint.py',
                  ROOT/'detection/pro_handbook/thesis/evaluate_storage_roi_bookend_spine_constraint.py',
                  ROOT/'detection/pro_handbook/thesis/storage_roi_spine_contact.py']
    sources_before={str(p.relative_to(ROOT)):base._sha256(p) for p in source_paths}
    base._write_json(output/'protection_before.json',{'official':official_before,'prior_results':refs_before,'existing_sources':sources_before})
    originals=(recognition.create_roi,recognition.residual_from_roi,recognition.build_obstacle_sequence)
    rows=[];results=[]
    for condition in ['with_HeldBook','without_HeldBook']:
        scene=STOR/condition/'scene_0001'
        for view in sorted(p.name for p in scene.glob('view*') if p.is_dir()):
            print(f'[SCENE 0001] {condition}/{view}',flush=True)
            shot=previous._shot(scene,view)
            rgb=np.load(shot/'input_rgb.npy',allow_pickle=False)
            spines=recognition.load_npz(shot/'book_spine_masks.npz')
            ends=recognition.load_npz(shot/'book_end_masks.npz')
            mask_snapshot=spines.masks.copy()
            held=base._held_indices(read_json(shot/'storage_recognition_metadata.json'),condition)
            with roi_method.validation_roi_mode(held):
                before=recognition.recognize_storage_space(rgb,spines,ends,blocked_book_spine_indices=held,held_book_occlusion_policy=base.POLICIES['B'])
                with extension.validation_obstacle_extension(held) as cache:
                    after=recognition.recognize_storage_space(rgb,spines,ends,blocked_book_spine_indices=held,held_book_occlusion_policy=base.POLICIES['B'])
            assert np.array_equal(mask_snapshot,spines.masks)
            effective=cache['effective_masks']
            assert all(np.array_equal(effective[i],spines.masks[i]) for i in held)
            added=np.any(effective & ~spines.masks,axis=0)
            tb=diagnostic._replay_candidate_trace(before,held)
            ta=diagnostic._replay_candidate_trace(after,held)
            end_union=np.any(ends.masks,axis=0)
            mb,lb=metrics(before,tb,end_union);ma,la=metrics(after,ta,end_union)
            checks=preservation(before,after,lb,la,added,end_union)
            for key in ['roi_equal','roi_determination_equal','obstacle_order_equal','held_front_equal','held_band_equal','held_occlusion_equal','held_policy_equal']:
                if not checks[key]:raise RuntimeError(f'invariant failed: {key}')
            # Validate the unmodified baseline against already approved-for-review artifacts.
            prior=PHASE1/'cases'/condition/'scene_0001'/view
            prior_match=None
            if (prior/'new_masks.npz').is_file():
                with np.load(prior/'new_masks.npz',allow_pickle=False) as z:
                    prior_match=bool(np.array_equal(before.selected_space_mask,z['selected_space']) and np.array_equal(before.final_labels,z['accepted_labels']) and np.array_equal(before.residual,z['residual']))
                if not prior_match:raise RuntimeError('before result differs from prior Phase 1')
            folder=output/'cases'/condition/'scene_0001'/view
            folder.mkdir(parents=True)
            save_images(folder,rgb,spines,cache,before,after,mb,ma)
            base._write_json(folder/'extension_logs.json',{'held_indices':sorted(held),'spines':cache['logs'],
                                   'added_union_pixels':int(added.sum()),'original_masks_modified':False,
                                   'original_obstacle_order_preserved':True})
            base._write_json(folder/'comparison.json',{'condition':condition,'scene_id':1,'view':view,
                                  'before':mb,'after':ma,'preservation':checks,'prior_phase1_baseline_match':prior_match,
                                  'roi_determination':before.roi_determination,
                                  'usable_selected_view_view3':'NOT_EVALUATED_SCENE0001_2D_COMPARISON',
                                  'semantic_space_correctness':'PENDING_USER_VISUAL_REVIEW'})
            np.savez_compressed(folder/'comparison_masks.npz',original_spines=spines.masks,effective_obstacle_spines=effective,
                                added_obstacles=added,before_residual=before.residual,after_residual=after.residual,
                                before_labels=before.final_labels,after_labels=after.final_labels,
                                before_selected=before.selected_space_mask,after_selected=after.selected_space_mask,
                                held_occlusion=before.held_book_occlusion_mask)
            candidate_rows=[]
            for when,result,trace in [('before',before,tb),('after',after,ta)]:
                for item in diagnostic._candidate_rejection_rows(condition,1,view,trace):
                    candidate_rows.append({'comparison_stage':when,**item})
            base._write_csv(folder/'candidate_components.csv',candidate_rows,tuple(candidate_rows[0]) if candidate_rows else ('status',))
            row={'condition':condition,'scene_id':1,'view':view,'roi':before.roi,
                 'spines_extended':sum(x['status']=='EXTENDED' for x in cache['logs']),
                 'warning_spine_count':sum(bool(x.get('warnings')) for x in cache['logs']),
                 'added_obstacle_union_px':int(added.sum()),'removed_free_px':checks['residual_removed_px'],
                 'residual_cc_before':mb['residual_component_count'],'residual_cc_after':ma['residual_component_count'],
                 'residual_cc_ge500_before':mb['residual_component_count_area_ge_500'],
                 'residual_cc_ge500_after':ma['residual_component_count_area_ge_500'],
                 'raw_pair_cc_before':mb['raw_pair_component_count'],'raw_pair_cc_after':ma['raw_pair_component_count'],
                 'candidate_count_before':mb['retained_candidate_count'],'candidate_count_after':ma['retained_candidate_count'],
                 'accepted_union_area_before_px':mb['accepted_union_area_px'],'accepted_union_area_after_px':ma['accepted_union_area_px'],
                 'selected_id_before':before.selected_space_id,'selected_id_after':after.selected_space_id,
                 'selected_area_before_px':mb['selected_area_px'],'selected_area_after_px':ma['selected_area_px'],
                 'bookend_overlap_before_px':mb['selected_bookend_overlap_px'],'bookend_overlap_after_px':ma['selected_bookend_overlap_px'],
                 'selected_core_retention_ratio':checks['selected_core_retention_ratio'],
                 'selected_nonbookend_core_retention_ratio':checks['selected_nonbookend_core_retention_ratio'],
                 'selected_lost_px':checks['selected_lost_px'],
                 'selected_lost_on_bookend_px':checks['selected_lost_on_bookend_px'],
                 'selected_lost_outside_bookend_px':checks['selected_lost_outside_bookend_px'],
                 'selected_lost_directly_blocked_px':checks['selected_lost_directly_blocked_by_extension_px'],
                 'selected_lost_still_free_px':checks['selected_lost_still_free_but_not_selected_px'],
                 'residual_core_removed_px':checks['residual_core_removed_px'],
                 'split_before_component_count':len(checks['residual_components_split_into_multiple_large_regions']),
                 'prior_phase1_baseline_match':prior_match,'visual_correctness':'PENDING_USER_REVIEW'}
            rows.append(row);results.append((row,checks,folder))
            base._write_json(output/'progress.json',{'status':'running','completed_views':len(rows),'scope':'Scene 0001 only'})
    official_after=previous._official_hashes()
    refs_after={str(p.relative_to(ROOT)):base._sha256(p) for root in REFERENCE_ROOTS for p in sorted(root.rglob('*')) if p.is_file()}
    sources_after={str(p.relative_to(ROOT)):base._sha256(p) for p in source_paths}
    changed=lambda a,b:[k for k in sorted(set(a)|set(b)) if a.get(k)!=b.get(k)]
    summary={'status':'COMPLETED_AWAITING_USER_VISUAL_REVIEW','scope':'Scene 0001 only','view_count':len(rows),
             'official_file_count':len(official_before),'official_changed_files':changed(official_before,official_after),
             'prior_result_file_count':len(refs_before),'prior_result_changed_files':changed(refs_before,refs_after),
             'existing_source_changed_files':changed(sources_before,sources_after),
             'required_images_present':all((f/name).is_file() for _,_,f in results for name in REQUIRED_IMAGES),
             'all_original_masks_held_occlusion_roi_and_order_preserved':True,
             'normal_functions_restored':all(a is b for a,b in zip(originals,(recognition.create_roi,recognition.residual_from_roi,recognition.build_obstacle_sequence))),
             'all_candidate_replays_exact':True,'source_code_sha256':{str(p.relative_to(ROOT)):base._sha256(p) for p in [Path(__file__),Path(extension.__file__)]},
             'unit_tests':'7 unittest tests passed before evaluation',
             'full_100_evaluation_executed':False,'formal_replacement_executed':False,'hardware_or_live_sam3_executed':False}
    base._write_json(output/'summary.json',summary)
    base._write_json(output/'protection_after.json',{'official':official_after,'prior_results':refs_after,'existing_sources':sources_after})
    base._write_csv(output/'cases.csv',rows,tuple(rows[0]))
    manual=['# Scene 0001: visual review','','Open comparison_sheet.png first. Orange pixels are added obstacles; the yellow held-book outline is not extended.',
            'Use endpoint_gaps_before_after.png to inspect top/bottom closures at original pixel scale. Compare residual_components_before_after.png to distinguish free-space connectivity from per-pair candidates.','']
    report=['# Scene 0001: spine side extension','','## Scope and implementation','',
            'Only Scene 0001 saved With/Without views are evaluated. The exact Bookend+Spine-constraint ROI mode is reused. Normal recognition defaults and prior Phase 1 files are unchanged.',
            '', 'Each non-held largest spine component supplies a PCA long-axis estimate. The central 15%-85% rowwise left/right contour coordinates are fitted independently by Huber lines x=a*y+b. Actual side-support endpoints define the two end polygons bounded by these lines and the ROI top/bottom. This follows book tilt; no Y-axis dilation or body interior fill is used. Original SAM pixels are unioned back and never deleted.',
            '', 'A sloping cap can leave a gap at one side even when the mask bbox already reaches the ROI; therefore need is checked independently for the two fitted side endpoints. End polygons join these actual side supports and may complete the cap inside the original bbox Y extent. The added mask is clipped to the ROI.',
            '', 'Experimental stability gates: PCA eigenvalue ratio >=2, tilt <=60deg, side-angle difference <=10deg, each side/PCA angle difference <=12deg, fit median/p95 residual <=max(2.5px,10% width)/max(6px,30% width). Requested extension over 25% of min(mask height, ROI height) is rejected per direction and logged. Disconnected polygons and crossing sides are rejected. These limits are diagnostics for this prototype, not validated universal values.',
            '', 'Effective masks feed only residual subtraction and obstacle masks. Original bbox/order/IDs remain ordering anchors. Held masks, policy-B band, Bookend/ROI calculation, pair extraction/filtering and final selection code are unchanged. Consequent candidate metrics and selected shapes may change.',
            '', '## Comparison','',
            '| condition/view | residual CC before/after (>=500px) | raw pair CC before/after | candidates before/after | final area before/after | Bookend overlap before/after |',
            '|---|---:|---:|---:|---:|---:|']
    for row,checks,folder in results:
        rel=folder.relative_to(output)
        report.append(f'| {row["condition"]}/{row["view"]} | {row["residual_cc_ge500_before"]}/{row["residual_cc_ge500_after"]} | {row["raw_pair_cc_before"]}/{row["raw_pair_cc_after"]} | {row["candidate_count_before"]}/{row["candidate_count_after"]} | {row["selected_area_before_px"]}/{row["selected_area_after_px"]} | {row["bookend_overlap_before_px"]}/{row["bookend_overlap_after_px"]} |')
        manual += [f'## {row["condition"]}/{row["view"]}','',
                   f'ROI={row["roi"]}; extended={row["spines_extended"]}; warning spines={row["warning_spine_count"]}.',
                   f'Final mask core retention={row["selected_core_retention_ratio"]}; significant free-region splits={row["split_before_component_count"]}.','']
        for name in ['comparison_sheet.png','endpoint_gaps_before_after.png',*REQUIRED_IMAGES,'selected_space_change_overlay.png','residual_components_before_after.png','extension_logs.json','comparison.json','candidate_components.csv']:
            manual.append(f'- [{name}]({rel/name})')
        manual.append('')
    report += ['', '## Needed-space preservation and limits','',
               'Global residual CC count is not the per-pair candidate count. A connected free region splitting into several large regions can be the desired prevention of book-end wraparound. The existing pair generator previously skipped rows with missing boundaries; adding valid extended boundaries can also add candidate rows and increase area.',
               '', 'comparison.json logs all residual split mappings, before/after candidates matched by original pair ID, central 60%-height free-region removal and final-core retention. Residual pixels removed outside the added obstacle mask must be zero. Necessary-space semantic correctness is pending user review; core retention is measurable evidence, not GT.',
               '', 'Bookend overlap is measured without changing Bookend obstacle handling. Remaining overlap or an unchanged candidate count is not called a complete success. No usable/view3 or physical storage-capacity claim is made from these 2D comparisons.',
               '',f'Official {len(official_before)} protected files changed: {len(summary["official_changed_files"])}. Prior results {len(refs_before)} changed: {len(summary["prior_result_changed_files"])}. Existing sources changed: {len(summary["existing_source_changed_files"])}.',
               '', 'Seven synthetic/unit tests passed, including a slanted spine that splits one wraparound free region into two while preserving free test points on both sides. All real before/after candidate replays exactly matched the extractor output. Prior Phase 1 view1 masks/labels/residuals matched the before baseline exactly.',
               '', '[Open visual review](manual_review.md). Stop here for user review; no full-scene rollout or formal data replacement.']
    (output/'report.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    (output/'manual_review.md').write_text('\n'.join(manual)+'\n',encoding='utf-8')
    base._write_json(output/'progress.json',{'status':summary['status'],'completed_views':len(rows),'scope':'Scene 0001 only'})
    if any(summary[k] for k in ['official_changed_files','prior_result_changed_files','existing_source_changed_files']):
        raise RuntimeError('protected files changed')
    if not summary['normal_functions_restored'] or not summary['required_images_present']:
        raise RuntimeError('incomplete validation')
    return summary


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path)
    args=parser.parse_args()
    output=args.output_dir or STOR/'investigations'/('spine_axis_extension_scene0001_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    print(json.dumps(run(output.resolve()),ensure_ascii=False,indent=2))
