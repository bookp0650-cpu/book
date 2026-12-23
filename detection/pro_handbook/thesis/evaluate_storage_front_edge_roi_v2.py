"""Three-way saved-data replay of vertical, original, and improved front-edge ROI.

Only saved RGB-D and saved SAM masks are loaded.  All outputs must go into a
new directory; the script refuses an existing destination.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from offline_100test_storage_space_sam3 import load_npz
from storage.front_edge_roi import roi_mask
from storage.enod import recognize as recognize_enod
from detection.pro_handbook.sam_py_demo.Storage_SAM3 import (
    intrinsics_from_camera_params, run_from_rgbd, storage_geometry_run_kwargs,
)
from detection.pro_handbook.thesis.evaluate_storage_front_edge_roi import (
    DEFAULT_CASES, ROOT, _save, _tint, _outline, _edge_overlay, _panel,
    _iou, _bounds, _line_intersections, _sha,
)

MODES = ('vertical', 'front_edge_parallel', 'front_edge_parallel_v2')


def _run(mode, rgb, depth, intr, params, spines, ends, source_meta, folder):
    error = None
    try:
        result = run_from_rgbd(
            rgb, depth, intr, params['depth_scale'], shot_dir=folder / mode,
            spine_instances=spines, end_instances=ends, recognition_profile='E_noD',
            roi_boundary_mode=mode, apply_legacy_depth_ignore=False,
            target_3d_mode='depth_ref',
        )[2]
        return result, error
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
        held = set(source_meta.get('held_book_spine_indices', []))
        recognition = recognize_enod(
            rgb, depth, intr, params['depth_scale'], spines, ends, held, {},
            storage_geometry_run_kwargs(), roi_boundary_mode=mode,
        )
        return {'_storage_recognition_result': recognition,
                'selected_space_mask': recognition.selected_space_mask}, error


def evaluate_one(case, output):
    condition, scene, view = case
    matches = sorted((ROOT / condition / f'scene_{scene}' / view).glob(
        '*/storage_recognition_metadata.json'))
    if len(matches) != 1:
        raise RuntimeError(f'expected one saved source, found {len(matches)}: {case}')
    source = matches[0].parent
    inputs = {name: source / name for name in (
        'input_rgb.npy', 'depth_u16_raw.npy', 'camera_intrinsics.json',
        'book_spine_masks.npz', 'book_end_masks.npz')}
    for path in inputs.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    rgb = np.load(inputs['input_rgb.npy'], allow_pickle=False)
    depth = np.load(inputs['depth_u16_raw.npy'], allow_pickle=False)
    params = json.loads(inputs['camera_intrinsics.json'].read_text())
    intr = intrinsics_from_camera_params(params)
    spines = load_npz(inputs['book_spine_masks.npz'])
    ends = load_npz(inputs['book_end_masks.npz'])
    source_meta = json.loads(matches[0].read_text())
    folder = output / f'{condition}_scene_{scene}_{view}'
    folder.mkdir()
    _save(folder / 'source_rgb.png', rgb)
    (folder / 'input_manifest.json').write_text(json.dumps({
        key: {'source': str(path), 'sha256': _sha(path)}
        for key, path in inputs.items()}, indent=2))
    results = {}
    errors = {}
    for mode in MODES:
        results[mode], error = _run(mode, rgb, depth, intr, params, spines,
                                    ends, source_meta, folder)
        if error:
            errors[mode] = error
    recognition = {mode: results[mode]['_storage_recognition_result'] for mode in MODES}
    masks = {mode: roi_mask(recognition[mode].roi, rgb.shape[:2]) for mode in MODES}
    final = {mode: np.asarray(results[mode]['selected_space_mask'], bool) for mode in MODES}
    ends_mask = np.any(ends.masks, axis=0) if len(ends.masks) else np.zeros(rgb.shape[:2], bool)
    v2 = recognition['front_edge_parallel_v2']
    detail = v2.roi_determination
    old = recognition['vertical']
    prior = recognition['front_edge_parallel']
    old_image = _tint(rgb, masks['vertical'], (255, 230, 0), .22)
    _outline(old_image, old.roi, (255, 255, 255), True)
    prior_image = _edge_overlay(rgb, prior.roi_determination, prior.roi, old.roi)
    new_image = _edge_overlay(rgb, detail, v2.roi, old.roi)
    diff = rgb.copy()
    diff = _tint(diff, masks['vertical'] & ~masks['front_edge_parallel_v2'], (255, 0, 0), .7)
    diff = _tint(diff, masks['front_edge_parallel_v2'] & ~masks['vertical'], (0, 160, 255), .7)
    panels = [
        _panel(rgb, '1 RGB'),
        _panel(_edge_overlay(_tint(rgb, ends_mask, (0, 220, 255), .4), detail), '2 Bookend and both fitted edges'),
        _panel(old_image, '3 Vertical ROI'),
        _panel(prior_image, '4 Original front-edge ROI'),
        _panel(new_image, '5 Improved front-edge ROI'),
        _panel(diff, '6 Vertical / improved ROI difference'),
    ]
    for i, mode in enumerate(MODES, 7):
        panels.append(_panel(_tint(rgb, final[mode], (255, 0, 0), .55),
                             f'{i} {mode} final space'))
    _save(folder / 'comparison_9_panel.png', np.concatenate(panels, axis=1))
    _save(folder / 'improved_roi_overlay.png', new_image)
    (folder / 'front_edge_diagnostics_v2.json').write_text(json.dumps(
        detail.get('front_edge_estimation', {}), indent=2))
    row = {'scene_id': scene, 'view_id': view, 'condition': condition,
           'source_dir': str(source), 'comparison_image': str(folder / 'comparison_9_panel.png'),
           'status': 'ok' if not errors else 'perception_only',
           'errors': json.dumps(errors, ensure_ascii=False)}
    for mode, prefix in zip(MODES, ('vertical', 'prior', 'improved')):
        r = recognition[mode]
        row.update({
            f'{prefix}_roi_area_px': int(masks[mode].sum()),
            f'{prefix}_roi_bookend_overlap_px': int((masks[mode] & ends_mask).sum()),
            f'{prefix}_roi_bounds': json.dumps(_bounds(r.roi)),
            f'{prefix}_roi_line_intersections': json.dumps(_line_intersections(r.roi, r.roi_determination)),
            f'{prefix}_candidate_count': len(r.spaces),
            f'{prefix}_selected_space_id': r.selected_space_id,
            f'{prefix}_final_area_px': int(final[mode].sum()),
        })
    for a, b in (('vertical', 'prior'), ('vertical', 'improved'), ('prior', 'improved')):
        row[f'{a}_{b}_roi_iou'] = _iou(masks[MODES[('vertical', 'prior', 'improved').index(a)]],
                                      masks[MODES[('vertical', 'prior', 'improved').index(b)]])
        row[f'{a}_{b}_final_iou'] = _iou(final[MODES[('vertical', 'prior', 'improved').index(a)]],
                                        final[MODES[('vertical', 'prior', 'improved').index(b)]])
    for side in ('left', 'right'):
        previous = prior.roi_determination.get('front_edge_estimation', {}).get(side, {})
        current = detail.get('front_edge_estimation', {}).get(side, {})
        candidate = next((c for c in current.get('candidates', [])
                          if c.get('status') == 'selected_front_edge'), None)
        row.update({
            f'{side}_reference_point_xy': json.dumps(detail.get(f'{side}_book_end_boundary', {}).get('selected_point')),
            f'{side}_prior_fallback': previous.get('status') != 'selected',
            f'{side}_prior_reason': previous.get('reason'),
            f'{side}_improved_fallback': current.get('status') != 'selected',
            f'{side}_improved_reason': current.get('reason'),
            f'{side}_selection_method': current.get('selection_method'),
            f'{side}_angle_deg': candidate.get('angle_from_vertical_deg') if candidate else None,
            f'{side}_contour_side': candidate.get('contour_side') if candidate else None,
            f'{side}_fit_points_xy': json.dumps(candidate.get('fit_points_xy', []) if candidate else []),
            f'{side}_fit_line_slope_dx_dy': candidate.get('slope_dx_dy') if candidate else None,
            f'{side}_fit_line_intercept_x': candidate.get('intercept_x') if candidate else None,
            f'{side}_fit_median_residual_px': candidate.get('median_abs_residual_px') if candidate else None,
            f'{side}_fit_p95_residual_px': candidate.get('p95_abs_residual_px') if candidate else None,
            f'{side}_depth_valid_fraction': candidate.get('depth_valid_fraction') if candidate else None,
        })
    row['both_improved_edges_adopted'] = all(
        detail.get('front_edge_estimation', {}).get(side, {}).get('status') == 'selected'
        for side in ('left', 'right'))
    return row


def write_fallback_audit(rows, output, previous_output):
    audit = []
    for row in rows:
        folder = f"{row['condition']}_scene_{row['scene_id']}_{row['view_id']}"
        old_file = previous_output / folder / 'front_edge_diagnostics.json'
        old = json.loads(old_file.read_text())
        current = json.loads((output / folder / 'front_edge_diagnostics_v2.json').read_text())
        for side in ('left', 'right'):
            former = old[side]
            if former.get('status') == 'selected':
                continue
            present = current[side]
            audit.append({
                'scene_id': row['scene_id'], 'view_id': row['view_id'],
                'condition': row['condition'], 'side': side,
                'prior_fallback_reason': former.get('reason'),
                'prior_contour_rejections': json.dumps([
                    {'side': c.get('contour_side'), 'status': c.get('status'),
                     'reason': c.get('reason'), 'point_count': c.get('point_count'),
                     'depth_valid_fraction': c.get('depth_valid_fraction'),
                     'depth_median_m': c.get('depth_median_m')}
                    for c in former.get('candidates', [])], ensure_ascii=False),
                'improved_status': present.get('status'),
                'improved_reason': present.get('reason'),
                'improved_selection_method': present.get('selection_method'),
                'improved_contour_side': present.get('selected_contour_side'),
                'improved_angle_deg': row[f'{side}_angle_deg'],
                'improved_outer_shape_qualified': present.get('outer_shape_qualified'),
                'improved_depth_separation_m': present.get('depth_separation_m'),
            })
    if len(audit) != 14:
        raise RuntimeError(f'expected 14 prior fallback sides, found {len(audit)}')
    with (output / 'fallback_audit_14_sides.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(audit[0]))
        writer.writeheader()
        writer.writerows(audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--prior-output-dir', type=Path,
                        default=ROOT / 'investigations' / 'front_edge_roi_offline_20261126_final')
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f'output directory already exists: {args.output_dir}')
    args.output_dir.mkdir(parents=True)
    rows = []
    for case in DEFAULT_CASES:
        row = evaluate_one(case, args.output_dir)
        rows.append(row)
        print(case, row['status'], row['both_improved_edges_adopted'], flush=True)
    fields = sorted(set().union(*(row.keys() for row in rows)))
    with (args.output_dir / 'comparison.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (args.output_dir / 'summary.json').write_text(json.dumps({
        'cases': len(rows), 'input_source': 'saved RGB-D and saved SAM masks',
        'modes': MODES, 'hardware_used': False,
        'iou_interpretation': 'change between methods, not accuracy',
    }, indent=2))
    write_fallback_audit(rows, args.output_dir, args.prior_output_dir)


if __name__ == '__main__':
    main()
