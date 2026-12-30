"""Isolated, saved-input upper-reach sweep; never publishes formal results.

Run with PYTHONDONTWRITEBYTECODE=1 and python -m <this module>. Geometry is
replayed once at T, validated against Phase 2, then frozen for pure candidate
evaluation / planning / conditional view selection at each threshold.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
from datetime import datetime
import hashlib
import json
import pickle
from pathlib import Path
import shutil
import traceback

import cv2
import numpy as np
from PIL import Image, ImageDraw

from storage import analysis
from detection.pro_handbook.thesis import evaluate_storage_roi_spine_extension_phase2 as phase2

base = phase2.base
ROOT, STOR = phase2.ROOT, phase2.STOR
REFERENCE = STOR / 'investigations/roi_bookend_spine_extension_phase2_20261112_193655'
DELTAS = (0, 5, 10, 20, 30, 40)
FOCUS = (1, 47, 49, 50)
read, write, csv = phase2.read, phase2.write, phase2.csv


@contextmanager
def threshold_only(delta_px):
    """Invoke the unchanged formula with a per-view equivalent ratio.

    H*(1-(.90-d/H)) = H*.10+d. No changes to measured Y, detections,
    mask, formula, or the no-reference failure path. Globals restored even
    on exceptions. This scope is serial, validation-only, never production.
    """
    original = analysis.evaluate_storage_space_upper_reach
    nominal = analysis.STORAGE_SPACE_UPPER_REACH_RATIO

    def evaluate(metadata):
        initial = original(metadata)
        height = initial['storage_space_upper_reach_reference_height_px']
        if height is not None and height > 0 and delta_px:
            try:
                analysis.STORAGE_SPACE_UPPER_REACH_RATIO = nominal - delta_px / height
                check = original(metadata)
            finally:
                analysis.STORAGE_SPACE_UPPER_REACH_RATIO = nominal
        else:
            check = initial
        check['sweep_nominal_ratio'] = nominal
        check['sweep_delta_px'] = delta_px
        check['sweep_baseline_required_y_px'] = initial['storage_space_upper_reach_required_y_px']
        return check

    analysis.evaluate_storage_space_upper_reach = evaluate
    try:
        yield
    finally:
        analysis.evaluate_storage_space_upper_reach = original
        analysis.STORAGE_SPACE_UPPER_REACH_RATIO = nominal


def digest(mask):
    return hashlib.sha256(np.asarray(mask, bool).tobytes()).hexdigest()


def protection(output):
    # Include every current formal storage file (not just the known layouts),
    # all other investigations, ROC, and every pre-existing Python source.
    paths = [STOR / c for c in phase2.CONDITIONS]
    paths += [STOR / 'cvat', ROOT / 'captures/thesis/ROC']
    paths += [p for p in (STOR / 'investigations').iterdir()
              if p.is_dir() and p.resolve() != output.resolve()]
    result = phase2.hashes(paths)
    for p in STOR.iterdir():
        if p.is_file():
            result[str(p.relative_to(ROOT))] = base._sha256(p)
    source_roots = [ROOT / 'storage', ROOT / 'detection/pro_handbook/thesis',
                    ROOT / 'detection/pro_handbook/sam_py_demo']
    sources = {p for r in source_roots for p in r.rglob('*.py')}
    sources |= set(ROOT.glob('*.py'))
    sources |= set((ROOT / 'detection/pro_handbook').rglob('*.yaml'))
    for p in sources:
        result[str(p.relative_to(ROOT))] = base._sha256(p)
    return result


def record(candidate, summary, old, result2d, diagnostic_width):
    metadata = candidate.result[2] if candidate.result else {}
    value = dict(summary)
    value.update({k: v for k, v in metadata.items()
                  if k.startswith('storage_space_upper_reach_') or k.startswith('sweep_')})
    ymax = value.get('selected_space_y_max')
    required = value.get('upper_reach_required_y')
    value.update(
        threshold_margin_px=None if ymax is None or required is None else ymax-required,
        before_extension_y_max=old['B']['evaluation'].get('selected_space_y_max'),
        before_extension_required_y=old['B']['evaluation'].get('upper_reach_required_y'),
        before_extension_upper_reach_valid=old['B']['evaluation'].get('upper_reach_valid'),
        candidate_height_px=summary['selected_space_height_px'] or None,
        mask_sha256=digest(result2d.selected_space_mask),
        selected_bookend_overlap_px=old['C']['metrics_2d']['selected_bookend_overlap_px'],
        candidate_area_px=old['C']['metrics_2d']['selected_area_px'],
        retained_candidate_count=old['C']['metrics_2d']['retained_candidate_count'],
        diagnostic_physical_bottleneck_mm=diagnostic_width.get('bottleneck_mm'),
        diagnostic_physical_max_width_mm=diagnostic_width.get('max_width_mm'),
        diagnostic_width_error=diagnostic_width.get('error'),
        held_reference_override=metadata.get('held_book_use_limited_to_ransac_exclusion', False),
    )
    if not candidate.recognition_success:
        code = old['C']['reason_code']
    elif value.get('upper_reach_valid') is False:
        code = 'UPPER_REACH_FAILED'
    elif value.get('plan_decision') == 'no_storage_space':
        code = 'PHYSICAL_WIDTH_FAILED'
    elif value.get('classification') in (None, 'unsupported'):
        code = 'CLASSIFICATION_FAILED'
    elif not candidate.plan_feasible:
        code = 'PLANNING_FAILED'
    else:
        code = 'SUCCESS' if candidate.usable else 'VIEW_NOT_USABLE'
    value['reason_code'] = code
    return value


def width_diagnostic(candidate):
    if not candidate.result:
        return {'error': 'geometry unavailable; physical width unknown'}
    try:
        widths = analysis.estimate_selected_space_row_widths_mm(deepcopy(candidate.result[2]))
        return {'bottleneck_mm': analysis.calculate_bottleneck_percentile_mm(widths['row_widths_mm']),
                'max_width_mm': widths['row_width_max_mm']}
    except Exception as exc:
        return {'error': f'{type(exc).__name__}: {exc}'}


def inventory():
    result = []
    for condition in phase2.CONDITIONS:
        for scene in sorted((STOR/condition).glob('scene_[0-9][0-9][0-9][0-9]')):
            views = {v: phase2.previous._shot(scene, v) for v in phase2.VIEWS}
            result.append((condition, int(scene.name.split('_')[1]), scene, views))
    assert len(result) == 100
    assert sum(p is not None for _, _, _, vs in result for p in vs.values()) == 207
    return result


def checkpoint_path(output, condition, sid, view):
    return output/'cache'/condition/f'scene_{sid:04d}'/view/'baseline.pkl'


def baseline(output, entries):
    checks, scene_checks = [], []
    counts = {c: 0 for c in phase2.CONDITIONS}
    for number, (condition, sid, scene, views) in enumerate(entries, 1):
        print(f'[BASELINE {number}/100] {condition}/scene_{sid:04d}', flush=True)
        metadata = read(scene/'scene_metadata.json') if (scene/'scene_metadata.json').exists() else None
        candidates = {}
        for view, shot in views.items():
            if shot is None:
                continue
            path = checkpoint_path(output, condition, sid, view)
            old = read(REFERENCE/'cases'/condition/f'scene_{sid:04d}'/view/'comparison.json')
            if path.exists():
                with path.open('rb') as stream:
                    item = pickle.load(stream)  # Only this run's local checkpoint.
            else:
                folder = path.parent
                folder.mkdir(parents=True, exist_ok=True)
                held = base._held_indices(read(shot/'storage_recognition_metadata.json'), condition)
                with (folder/'baseline_execution.log').open('w') as log, redirect_stdout(log):
                    candidate, summary, result, cache = phase2.evaluate(
                        'C', condition, view, shot, held, metadata, folder/'geometry')
                    width = width_diagnostic(candidate)
                item = {'candidate': candidate, 'summary': summary, 'result2d': result,
                        'diagnostic_width': width}
                with path.open('wb') as stream:
                    pickle.dump(item, stream, protocol=pickle.HIGHEST_PROTOCOL)
            candidate, summary, result = item['candidate'], item['summary'], item['result2d']
            candidates[view] = candidate
            original = old['C']['evaluation']
            equal = {k: summary[k] == original[k] for k in (
                'usable', 'recognition_success', 'selected_space_id', 'upper_reach_valid',
                'upper_reach_required_y', 'selected_space_y_max', 'classification',
                'plan_feasible', 'plan_decision', 'selected_space_height_px')}
            a, b = summary.get('physical_bottleneck_mm'), original.get('physical_bottleneck_mm')
            equal['physical_bottleneck_mm'] = a == b or (a is not None and b is not None and abs(a-b) < 1e-6)
            with np.load(REFERENCE/'cases'/condition/f'scene_{sid:04d}'/view/'comparison_masks.npz') as masks:
                for name, actual in [('C_residual', result.residual), ('C_labels', result.final_labels),
                                     ('C_selected', result.selected_space_mask)]:
                    equal[name] = np.array_equal(masks[name], actual)
            equal['roi'] = list(result.roi) == old['C']['metrics_2d']['roi'] if result.roi else old['C']['metrics_2d']['roi'] is None
            checks.append({'condition': condition, 'scene_id': sid, 'view': view,
                           'checks': equal, 'match': all(equal.values())})
            if not checks[-1]['match']:
                write(output/'baseline_regression.json', {'views': checks, 'scenes': scene_checks, 'passed': False})
                raise RuntimeError(f'Baseline mismatch; sweep prohibited: {checks[-1]}')
        selected, required, _ = phase2.choose_views(candidates)
        name = selected.label if selected else None
        old_scene = read(REFERENCE/'cases'/condition/f'scene_{sid:04d}'/'scene_comparison.json')
        match = name == old_scene['C_selected_view'] and required == old_scene['C_view3_required']
        scene_checks.append({'condition': condition, 'scene_id': sid, 'selected_view': name,
                             'view3_required': required, 'match': match})
        if not match:
            write(output/'baseline_regression.json', {'views': checks, 'scenes': scene_checks, 'passed': False})
            raise RuntimeError(f'Baseline scene mismatch; sweep prohibited: {scene_checks[-1]}')
        counts[condition] += selected is not None
        write(output/'progress.json', {'stage': 'baseline', 'completed_scenes': number, 'completed_views': len(checks)})
    assert counts == {'with_HeldBook': 43, 'without_HeldBook': 47}, counts
    write(output/'baseline_regression.json', {'views': checks, 'scenes': scene_checks, 'counts': counts, 'passed': True})
    print(f'[BASELINE VERIFIED] 207 views / 100 scenes: {counts}', flush=True)


def fresh_candidate(candidate, delta):
    if candidate.result is None:
        return deepcopy(candidate)
    before = digest(candidate.result[2]['selected_space_mask'])
    with threshold_only(delta):
        new = base.evaluate_storage_capture_candidate(
            label=candidate.label, capture_index=candidate.capture_index,
            result=deepcopy(candidate.result), capture_tcp_pose=candidate.capture_tcp_pose,
            book_width_mm=15.0)
    assert before == digest(new.result[2]['selected_space_mask'])
    return new


def persist_selected(output, condition, sid, delta, candidate):
    if candidate is None:
        return {'selected_mask_sha256': None, 'corrected_bookend_overlap_px': None,
                'postcorrection_extension_overlap_px': None}
    selected = deepcopy(candidate)
    src = Path(selected.result[2]['shot_dir'])
    dst = output/'selected_work'/condition/f'scene_{sid:04d}'/f'T_minus_{delta}'
    # Copy, never link, because the existing correction writes inside shot_dir.
    if dst.exists():
        raise FileExistsError(dst)
    shutil.copytree(src, dst)
    selected.result[2]['shot_dir'] = str(dst)
    summary = {}
    base._persist_selected_artifacts(output_dir=output, condition=condition, scene_id=sid,
                                    policy_name=f'T_minus_{delta}', candidate=selected, summary=summary)
    art = output/'selected_artifacts'/condition/f'scene_{sid:04d}'/f'T_minus_{delta}'
    with np.load(art/'selected_space_mask.npz') as z:
        mask = np.asarray(z['selected_space_mask'], bool)
    old_folder = REFERENCE/'cases'/condition/f'scene_{sid:04d}'/candidate.label
    old = read(old_folder/'comparison.json')
    shot = ROOT/old['source_shot']
    ends = phase2.recognition.load_npz(shot/'book_end_masks.npz')
    with np.load(old_folder/'comparison_masks.npz') as z:
        extension = z['extension_union']
    summary.update(selected_mask_sha256=digest(mask),
                   corrected_bookend_overlap_px=int(np.count_nonzero(mask & np.any(ends.masks, axis=0))),
                   postcorrection_extension_overlap_px=int(np.count_nonzero(mask & extension)))
    if delta == 0:
        with np.load(REFERENCE/'selected_artifacts'/condition/f'scene_{sid:04d}'/'C'/'selected_space_mask.npz') as z:
            assert np.array_equal(mask, z['selected_space_mask']), f'post-correction baseline mismatch {condition}/{sid}'
    write(art/'selected_summary.json', summary)
    return summary


def sweep(output, entries):
    view_rows, scene_rows, newly, suspicious = [], [], [], []
    for number, (condition, sid, scene, views) in enumerate(entries, 1):
        print(f'[SWEEP {number}/100] {condition}/scene_{sid:04d}', flush=True)
        folder = output/'cases'/condition/f'scene_{sid:04d}'
        done = folder/'scene_results.json'
        if done.exists():
            saved = read(done)
            view_rows.extend(saved['views']); scene_rows.extend(saved['scenes'])
            newly.extend(saved['newly']); suspicious.extend(saved['suspicious'])
            continue
        folder.mkdir(parents=True, exist_ok=True)
        baseline_items = {}
        olds = {}
        for view, shot in views.items():
            if shot is None:
                continue
            with checkpoint_path(output, condition, sid, view).open('rb') as stream:
                baseline_items[view] = pickle.load(stream)
            olds[view] = read(REFERENCE/'cases'/condition/f'scene_{sid:04d}'/view/'comparison.json')
        sv, ss, sn, sp = [], [], [], []
        baseline_scene = None
        for delta in DELTAS:
            candidates, records = {}, {}
            with (folder/f'T_minus_{delta}_execution.log').open('w') as log, redirect_stdout(log):
                for view, item in baseline_items.items():
                    candidate = fresh_candidate(item['candidate'], delta)
                    summary = base._candidate_summary(candidate, item['summary']['pose_source'])
                    candidates[view] = candidate
                    row = record(candidate, summary, olds[view], item['result2d'], item['diagnostic_width'])
                    row.update(condition=condition, scene_id=sid, view=view, delta_px=delta,
                               threshold_label='T' if delta == 0 else f'T-{delta}px')
                    row['newly_usable'] = not item['candidate'].usable and candidate.usable
                    row['old_success_new_failure'] = item['candidate'].usable and not candidate.usable
                    assert not row['old_success_new_failure'], row
                    assert row['mask_sha256'] == digest(item['result2d'].selected_space_mask)
                    records[view] = row
                selected, required, selection_reason = phase2.choose_views(candidates)
                selected_name = selected.label if selected else None
                assert not required or not any(candidates[v].usable for v in ('view1', 'view2'))
                assert selected_name != 'view3' or required
                artifact = persist_selected(output, condition, sid, delta, selected)
            if delta == 0:
                baseline_scene = {'selected_view': selected_name, 'view3_required': required, **artifact}
            srow = dict(condition=condition, scene_id=sid, delta_px=delta,
                        threshold_label='T' if delta == 0 else f'T-{delta}px',
                        selected_view=selected_name, baseline_selected_view=baseline_scene['selected_view'],
                        success=selected is not None, baseline_success=baseline_scene['selected_view'] is not None,
                        view3_required=required, baseline_view3_required=baseline_scene['view3_required'],
                        view3_available=views['view3'] is not None,
                        missing_required_view3=required and views['view3'] is None,
                        new_view3_required=required and not baseline_scene['view3_required'],
                        selected_view_changed=selected_name != baseline_scene['selected_view'],
                        old_failure_new_success=selected is not None and baseline_scene['selected_view'] is None,
                        old_success_new_failure=selected is None and baseline_scene['selected_view'] is not None,
                        final_space_changed=artifact['selected_mask_sha256'] != baseline_scene['selected_mask_sha256']
                            or selected_name != baseline_scene['selected_view'],
                        selection_reason=selection_reason, **artifact)
            for view, row in records.items():
                row.update(selected_view=selected_name, selected_this_view=selected_name == view,
                           view3_eligible=required and views['view3'] is not None,
                           view3_required=required)
                issues = []
                if row['newly_usable'] and row['selected_bookend_overlap_px']:
                    issues.append('NEWLY_USABLE_BOOKEND_OVERLAP')
                if row['newly_usable'] and row['diagnostic_physical_bottleneck_mm'] is None:
                    issues.append('NEWLY_USABLE_PHYSICAL_WIDTH_UNKNOWN')
                if row['newly_usable'] and row['selected_this_view'] and artifact['postcorrection_extension_overlap_px']:
                    issues.append('NEWLY_SELECTED_POSTCORRECTION_EXTENSION_OVERLAP')
                row['geometry_suspicion'] = bool(issues)
                row['semantic_status'] = 'NEEDS_VISUAL_REVIEW_NO_ALIGNED_GT' if row['newly_usable'] else 'NOT_REASSESSED_BY_GT'
                for issue in issues:
                    sp.append({**row, 'issue': issue})
                if row['newly_usable']:
                    sn.append(row.copy())
                sv.append(row)
            ss.append(srow)
        write(done, {'views': sv, 'scenes': ss, 'newly': sn, 'suspicious': sp})
        view_rows.extend(sv); scene_rows.extend(ss); newly.extend(sn); suspicious.extend(sp)
        write(output/'progress.json', {'stage': 'sweep', 'completed_scenes': number,
                                     'completed_view_threshold_pairs': len(view_rows)})
    csv(output/'view_comparison.csv', view_rows)
    csv(output/'scene_comparison.csv', scene_rows)
    csv(output/'newly_accepted_candidates.csv', newly)
    csv(output/'suspicious_cases.csv', suspicious)
    return view_rows, scene_rows, newly, suspicious


def panel(rgb, mask, row, title):
    result = rgb.copy()
    if mask is not None:
        mask = np.asarray(mask, bool)
        result[mask] = (.45*result[mask]+.55*np.array([30,220,70])).astype(np.uint8)
    y = row.get('selected_space_y_max')
    threshold = row.get('upper_reach_required_y')
    if y is not None:
        cv2.line(result, (0, int(y)), (result.shape[1]-1, int(y)), (0,255,255), 2)
    if threshold is not None:
        for x in range(0, result.shape[1], 24):
            cv2.line(result, (x, int(round(threshold))), (x+12, int(round(threshold))), (255,60,50), 2)
    label = [title, f"measured ymax={y} required={threshold} margin={row.get('threshold_margin_px')} px",
             f"height={row.get('candidate_height_px')} px bottleneck={row.get('diagnostic_physical_bottleneck_mm')} mm",
             f"usable={row.get('usable')} reason={row.get('reason_code')} selected={row.get('selected_view')}",
             f"Bookend overlap={row.get('selected_bookend_overlap_px')} px; green=candidate, cyan=ymax, dashed red=threshold"]
    return phase2.ext_eval.caption(result, label)


def contact(images, columns=2):
    thumbs = []
    for image in images:
        im = Image.fromarray(image)
        # Uniform tiles, preserve annotation proportions, no cropped labels.
        im.thumbnail((960, 660))
        tile = Image.new('RGB', (960, 660), (20,20,20))
        tile.paste(im, (0,0))
        thumbs.append(np.asarray(tile))
    while len(thumbs) % columns:
        thumbs.append(np.zeros_like(thumbs[0]))
    return np.concatenate([np.concatenate(thumbs[i:i+columns], axis=1)
                           for i in range(0, len(thumbs), columns)], axis=0)


def images(output, views, scenes):
    grouped = {}
    scene_group = {}
    for row in views:
        grouped.setdefault((row['condition'], row['scene_id'], row['view']), []).append(row)
    for row in scenes:
        scene_group.setdefault((row['condition'], row['scene_id']), []).append(row)
    paths = []
    for (condition, sid, view), rows in grouped.items():
        rows.sort(key=lambda r:r['delta_px'])
        scene_changed = any(r['selected_view_changed'] for r in scene_group[condition,sid])
        if sid not in FOCUS and not scene_changed and not any(r['newly_usable'] or r['upper_reach_valid'] != rows[0]['upper_reach_valid'] for r in rows):
            continue
        print(f'[RENDER] {condition}/{sid:04d}/{view}', flush=True)
        folder = output/'cases'/condition/f'scene_{sid:04d}'/view
        folder.mkdir(parents=True, exist_ok=True)
        old_folder = REFERENCE/'cases'/condition/f'scene_{sid:04d}'/view
        old = read(old_folder/'comparison.json')
        rgb = np.load(ROOT/old['source_shot']/'input_rgb.npy', allow_pickle=False)
        with np.load(old_folder/'comparison_masks.npz') as z:
            current, before = np.asarray(z['C_selected'], bool), np.asarray(z['B_selected'], bool)
        rendered = [panel(rgb,current,r,f"{condition} {sid:04d} {view} {r['threshold_label']}") for r in rows]
        phase2.save(folder/'upper_reach_threshold_comparison.png', contact(rendered))
        phase2.save(folder/'candidate_metrics.png', contact(rendered))
        phase2.save(folder/'final_space_overlay.png', contact(rendered))
        # The before/after is extension B vs C at unchanged T, not a false
        # suggestion that the threshold changed the mask or measured reach.
        b = old['B']['evaluation']
        before_row = dict(rows[0], selected_space_y_max=b.get('selected_space_y_max'),
                          upper_reach_required_y=b.get('upper_reach_required_y'),
                          threshold_margin_px=None if b.get('selected_space_y_max') is None or b.get('upper_reach_required_y') is None
                          else b['selected_space_y_max']-b['upper_reach_required_y'],
                          usable=b.get('usable'), reason_code=old['B']['reason_code'],
                          diagnostic_physical_bottleneck_mm=b.get('physical_bottleneck_mm'),
                          candidate_height_px=b.get('selected_space_height_px'))
        phase2.save(folder/'upper_reach_before_after.png', contact([
            panel(rgb,before,before_row,'BEFORE EXTENSION B at T (different geometry/mask)'),
            rendered[0], *rendered[1:]]))
        write(folder/'candidate_metrics.json', rows)
        paths.append(str(folder.relative_to(output)))
    for (condition,sid), records in scene_group.items():
        if sid not in FOCUS and not any(r['selected_view_changed'] for r in records):
            continue
        records.sort(key=lambda r:r['delta_px'])
        panels=[]
        for row in records:
            view=row['selected_view']
            if view:
                art=output/'selected_artifacts'/condition/f'scene_{sid:04d}'/f"T_minus_{row['delta_px']}"
                with Image.open(art/'final_space_overlay.png') as im:
                    rgb=np.asarray(im.convert('RGB'))
            else:
                rgb=np.full((720,1280,3),30,np.uint8)
            panels.append(phase2.ext_eval.caption(rgb,[
                f"{condition} {sid:04d} {row['threshold_label']} selected={view}",
                f"view3 required={row['view3_required']} missing={row['missing_required_view3']}",
                f"post-correction Bookend={row['corrected_bookend_overlap_px']} extension={row['postcorrection_extension_overlap_px']} px",
                'No aligned GT: usable is not proof of recognition correctness']))
        sheet=contact(panels)
        scene_folder=output/'cases'/condition/f'scene_{sid:04d}'
        phase2.save(scene_folder/'selected_view_comparison.png',sheet)
        for path in paths:
            p=Path(path)
            if p.parts[1]==condition and p.parts[2]==f'scene_{sid:04d}':
                shutil.copy2(scene_folder/'selected_view_comparison.png',output/p/'selected_view_comparison.png')
    write(output/'image_index.json', paths)


def reports(output, views, scenes, newly, suspicious):
    aggregates=[]
    for delta in DELTAS:
        for condition in phase2.CONDITIONS:
            vs=[r for r in views if r['delta_px']==delta and r['condition']==condition]
            ss=[r for r in scenes if r['delta_px']==delta and r['condition']==condition]
            aggregates.append(dict(delta_px=delta,condition=condition,scene_count=len(ss),view_count=len(vs),
                selected_scenes=sum(r['success'] for r in ss),usable_views=sum(r['usable'] for r in vs),
                upper_reach_failed_views=sum(r['upper_reach_valid'] is False for r in vs),
                old_failure_new_success=sum(r['old_failure_new_success'] for r in ss),
                old_success_new_failure=sum(r['old_success_new_failure'] for r in ss),
                selected_view_changes=sum(r['selected_view_changed'] for r in ss),
                final_space_changes=sum(r['final_space_changed'] for r in ss),
                per_view_candidate_mask_changes=0,
                bookend_overlap_views=sum(r['selected_bookend_overlap_px']>0 for r in vs),
                bookend_overlap_sum_px=sum(r['selected_bookend_overlap_px'] for r in vs),
                newly_usable_bookend_overlap_views=sum(r['newly_usable'] and r['selected_bookend_overlap_px']>0 for r in vs),
                selected_bookend_overlap_scenes=sum((r['corrected_bookend_overlap_px'] or 0)>0 for r in ss),
                selected_bookend_overlap_sum_px=sum(r['corrected_bookend_overlap_px'] or 0 for r in ss),
                view3_required=sum(r['view3_required'] for r in ss),
                missing_required_view3=sum(r['missing_required_view3'] for r in ss),
                new_view3_required=sum(r['new_view3_required'] for r in ss),
                newly_usable_geometry_suspicions=sum(r['newly_usable'] and r['geometry_suspicion'] for r in vs),
                newly_selected_geometry_suspicions=sum(r['newly_usable'] and r['geometry_suspicion'] and r['selected_this_view'] for r in vs)))
    csv(output/'threshold_comparison.csv',aggregates)
    focus=[r for r in views if r['scene_id'] in FOCUS]
    csv(output/'focus_view_metrics.csv',focus)
    # Provisional, smallest relaxation covering the visually acceptable target
    # scenes in both conditions without a newly flagged selected geometry.
    eligible=[]
    for delta in DELTAS[1:]:
        targets=[r for r in scenes if r['delta_px']==delta and r['scene_id'] in (47,50)]
        agg=[r for r in aggregates if r['delta_px']==delta]
        if all(r['success'] for r in targets) and not any(r['old_success_new_failure'] or r['newly_selected_geometry_suspicions'] for r in agg):
            eligible.append(delta)
    recommended=eligible[0] if eligible else None
    summary={'status':'COMPLETE_AWAITING_USER_VISUAL_REVIEW','scene_count':100,'view_count':207,
             'threshold_deltas_px':DELTAS,'baseline_ratio':0.9,'baseline_reproduced':True,
             'thresholds':aggregates,'provisional_recommended_delta_px':recommended,
             'recommendation_status':'VISUAL_REVIEW_REQUIRED_NOT_APPROVED',
             'semantic_improvement_count':None,'semantic_regression_count':None,
             'aligned_gt_available':False,'normal_threshold_changed':False,'formal_results_published':False,
             'newly_usable_unique_views':len({(r['condition'],r['scene_id'],r['view']) for r in newly}),
             'geometry_suspicion_unique_views':len({(r['condition'],r['scene_id'],r['view']) for r in suspicious})}
    write(output/'summary.json',summary)
    table=['| relaxation | condition | selected | usable views | upper fail | recover | regress | view changes | view3 / missing | geometry suspicion |',
           '|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for a in aggregates:
        table.append(f"| T−{a['delta_px']}px | {a['condition']} | {a['selected_scenes']}/50 | {a['usable_views']}/{a['view_count']} | {a['upper_reach_failed_views']} | {a['old_failure_new_success']} | {a['old_success_new_failure']} | {a['selected_view_changes']} | {a['view3_required']} / {a['missing_required_view3']} | {a['newly_usable_geometry_suspicions']} |")
    report='''# Upper-reach 閾値比較（正式未適用）

## 仕様・根拠

`storage/config.py:35` の `STORAGE_SPACE_UPPER_REACH_RATIO=0.90` を `storage/analysis.py:1295–1435` が使用する。
各参照Spineのhalf-open bboxから `y_max=y2−1`, `height=y2−y1` を求め、
`R=median(y_max)`, `H=median(height)`, `T=R−0.10H`。
候補実測値 `Y=max(maskの有効行)` が `Y>=T` なら合格。これは画像座標の最大Yを使う基準であり、画像上端minYや候補高さそのものの90%ではない。
保存撮影系では画像上側が物理的書籍底側という既存座標規約を使う。画像は回転していない。
有効な参照がなければ不合格のまま。`held_book_use_limited_to_ransac_exclusion` が真の場合のみheld bboxも参照に含める現行例外をそのまま維持した（各viewのフラグをCSV記録）。

0.90は相対的な画像形状の閾値であり、把持本のmm高さ・深度・カメラ内パラメータはこの計算へ入力されない。
Git HEADにも0.90が存在するが、0.90を導いた校正・物理的根拠の記録は確認できない。従って物理的収納高さ保証とはみなさない。
別工程のBOOK_HEIGHT_MM=210や15mm厚さ条件は変更していない。

処理順序は、ROI/Spine延長/方式B→2D候補・final選択→RGB-D幾何→upper-reach→分類→物理幅→planning→view1/2選択→両方unusable時のみview3→既存選択後三角形補正。
閾値不合格時は物理幅計算に到達しないため、比較用の幅だけ同じ物理幅関数で独立計算し `diagnostic_` 列に区別した。採否には使用していない。

## 比較方法・回帰確認

まず全207viewをC方式で再計算し、Phase 2とROI・残差・候補labels・選択マスクの画素一致、採否・分類・planning・upper値・物理幅を照合した。
全100sceneの採用view/view3要求も一致し、With43/Without47を再現した後にスイープを開始した。`baseline_regression.json`参照。
固定した同一RGB-D幾何結果を各閾値へdeep-copyし、候補評価・分類・幅・planning・view選択を毎回実行する。usableフラグの事後書換えはない。
検証プロセス内だけで `ratio_eff=.90−delta/H` を設定し、元のupper関数をそのまま実行する。これは `T_new=T−delta` と等価（浮動小数点丸めのみ）。終了/例外時は必ず復元し通常設定ファイルには書き込まない。
参照高さ依存のため固定比率一つへの提案ではない。各viewの実効比率とTを保存した。
Spine延長後の全候補と2D final maskは全閾値で同一。sceneのfinal変更はviewの変更・採用追加と既存選択後補正による。未撮影view3の成功は推測しない。

## 全条件の結果

'''+ '\n'.join(table)+f'''

## 推奨（仮・承認待ち）

目視済み対象47/50の両条件が採用可能となり、新規の選択済み幾何警告がない最小緩和は `{recommended}` px。
これは正解GTによる性能最適値ではなく、今回の固定px候補内の最小必要緩和という暫定提案である。
さらに大きい緩和の追加採用は全件目視対象。Scene49の未達・別理由棄却も隠さずfocus CSVに記録する。
usable回復は認識改善の証明ではない。GTを当該view候補へ対応付ける検証はしていないため、改善・悪化の正解ベース件数は不明。
幾何警告ゼロも誤検出ゼロを保証しない。今回の自動疑義は新規usableのBookend重複、物理幅不明、選択後の延長障害物再侵入を検出する限定的なもの。
既存の三角形補正が延長障害物へ再侵入する既知の別問題も `postcorrection_extension_overlap_px` に保持し、本スイープでは変更しない。

## 保存先と安全性

- `focus_view_metrics.csv`: 0001/0047/0049/0050の全保存view、全閾値。
- `newly_accepted_candidates.csv`: Tで不可→閾値緩和後usableの全候補（閾値ごとの重複あり）。
- `scene_comparison.csv`: 最終採用view、view3要求と未撮影、最終マスクSHA。
- `cases/<condition>/scene_NNNN/viewN/`: 比較画像、メトリクスJSON。
- `selected_artifacts/`: 既存選択後補正も適用したscene最終マスク・overlay。
- `cache/`: Tで再計算した幾何結果と元候補のローカルpickle（この解析専用、外来pickle禁止）。
- `protected_before.json`, `protected_after.json`, `protection_check.json`: 正式・過去調査・ROC・既存ソースのSHA-256と集合一致を確認。

実機、RealSense、ROS、xArm、Dynamixel、ライブSAM3を起動しない。新規撮影・正式反映・通常閾値変更は実施しない。
新規ファイル `detection/pro_handbook/thesis/evaluate_upper_reach_threshold_sweep.py` とそのテストだけを追加し、既存認識ソースは編集しない。
'''
    (output/'report.md').write_text(report,encoding='utf-8')
    lines=['# 目視確認待ち（正式適用禁止）','',
           '## 優先確認一覧','',
           '- With/Without 0047・0049・0050: 全保存viewの全閾値、特に新規採用候補。',
           '- With/Without 0001: 候補と採用viewの回帰確認。',
           '- 下記の新規usable一覧を全件確認。usableは正解判定ではない。',
           '- suspicious_cases.csvの幾何警告は優先確認。警告なしでも誤検出否定にはならない。','',
           '| condition | scene | view | first relaxed threshold | actual Y | required Y | margin px | width mm | selected | suspicion |',
           '|---|---:|---|---|---:|---:|---:|---:|---|---|']
    unique={}
    for row in newly:
        key=row['condition'],row['scene_id'],row['view']
        if key not in unique or row['delta_px']<unique[key]['delta_px']:
            unique[key]=row
    for (condition,sid,view),r in sorted(unique.items()):
        lines.append(f"| {condition} | {sid:04d} | {view} | T−{r['delta_px']}px | {r['selected_space_y_max']} | {r['upper_reach_required_y']} | {r['threshold_margin_px']} | {r['diagnostic_physical_bottleneck_mm']} | {r['selected_view']} | {r['geometry_suspicion']} |")
    lines+=['','## 採用viewの変更一覧（Noneは採用なし）','',
            '| condition | scene | relaxation px | old view | new view |','|---|---:|---:|---|---|']
    for r in scenes:
        if r['selected_view_changed']:
            lines.append(f"| {r['condition']} | {r['scene_id']:04d} | {r['delta_px']} | {r['baseline_selected_view']} | {r['selected_view']} |")
    lines+=['','## 未撮影view3（閾値別）','']
    for delta in DELTAS:
        for c in phase2.CONDITIONS:
            ids=[f"{r['scene_id']:04d}" for r in scenes if r['delta_px']==delta and r['condition']==c and r['missing_required_view3']]
            lines.append(f"- T−{delta}px {c}: {', '.join(ids) or 'なし'}")
    lines+=['','## 画像の見方','',
            '`cases/<condition>/scene_NNNN/viewN/upper_reach_threshold_comparison.png` は同じ延長後候補に対する全閾値。',
            '`upper_reach_before_after.png` の先頭はB（延長前）で、その後Cの閾値比較。閾値だけで形状が変わったとの意味ではない。',
            '`final_space_overlay.png` は全閾値のviewレベル候補。`selected_view_comparison.png` はscene採用後の補正済み結果。',
            '緑=候補、シアン=実測最大Y、赤破線=閾値。数値はピクセルとmmを区別。','',
            '正式反映・バックアップ置換は未実施。目視確認とユーザー承認まで停止する。']
    (output/'manual_review.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return summary


def run(output):
    output=output.resolve()
    if output.parent != (STOR/'investigations').resolve() or not output.name.startswith('upper_reach_threshold_sweep_'):
        raise RuntimeError('output must be a new dedicated investigation; no official target allowed')
    output.mkdir(parents=True,exist_ok=True)
    before_path=output/'protected_before.json'
    print('[PROTECTION] hashing protected inputs before any evaluation',flush=True)
    if not before_path.exists():
        write(before_path,protection(output))
    before=read(before_path)
    try:
        entries=inventory()
        baseline(output,entries)
        views,scenes,newly,suspicious=sweep(output,entries)
        images(output,views,scenes)
        summary=reports(output,views,scenes,newly,suspicious)
        write(output/'progress.json',{'stage':'complete','scenes':100,'views':207,'thresholds':len(DELTAS)})
        print(json.dumps(summary,ensure_ascii=False),flush=True)
    except Exception:
        write(output/'error.json',{'traceback':traceback.format_exc(),'status':'FAILED_NO_PUBLICATION'})
        raise
    finally:
        print('[PROTECTION] hashing protected inputs after evaluation',flush=True)
        after=protection(output)
        write(output/'protected_after.json',after)
        changed=[p for p in sorted(before.keys()|after.keys()) if before.get(p)!=after.get(p)]
        write(output/'protection_check.json',{'unchanged':not changed,'before_count':len(before),
                                             'after_count':len(after),'changed':changed})
        if changed:
            raise RuntimeError(f'Protected file changes detected: {changed}')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=STOR/'investigations'/f'upper_reach_threshold_sweep_{datetime.now():%Y%m%d_%H%M%S}')
    args=parser.parse_args()
    run(args.output)
