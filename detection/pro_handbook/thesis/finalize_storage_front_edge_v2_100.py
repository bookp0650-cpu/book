"""Apply the unchanged selected-view post-classification correction offline.

The raw per-view replay is retained as pre_selection_space_mask.png.  This
second pass updates only selected views, the same stage as thesis_stor.py.
Completed correction markers allow interruption and resume.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
from PIL import Image

from offline_100test_storage_space_sam3 import load_npz
from storage.planner import evaluate_storage_capture_candidate
from detection.pro_handbook.sam_py_demo.Storage_SAM3 import (
    apply_selected_triangular_space_mask_correction,
    intrinsics_from_camera_params, run_from_rgbd,
)
from detection.pro_handbook.thesis.evaluate_storage_front_edge_roi import _panel, _tint, _iou
from detection.pro_handbook.thesis.reevaluate_storage_front_edge_v2_100 import (
    ROOT, CONDITIONS, GT_ROOT, finalize, load_mask, metric, save_png, scene_gt_iou,
    source_view, verify_outputs, write_csv, write_json,
)


def rerun_corrected(source, shot, mode, pose):
    rgb = np.load(source / 'input_rgb.npy', allow_pickle=False)
    depth = np.load(source / 'depth_u16_raw.npy', allow_pickle=False)
    params = json.loads((source / 'camera_intrinsics.json').read_text())
    result = run_from_rgbd(
        rgb, depth, intrinsics_from_camera_params(params), params['depth_scale'],
        shot_dir=shot, spine_instances=load_npz(source / 'book_spine_masks.npz'),
        end_instances=load_npz(source / 'book_end_masks.npz'),
        recognition_profile='E_noD', roi_boundary_mode=mode,
        apply_legacy_depth_ignore=False, target_3d_mode='depth_ref',
    )
    candidate = evaluate_storage_capture_candidate(
        label='selected', capture_index=1, result=result,
        capture_tcp_pose=pose if pose is not None else [0.0] * 6,
    )
    if candidate.decision is None:
        raise RuntimeError(f'{source}: selected result lacks classification')
    space_type = candidate.decision.classification
    target_cam, updated = apply_selected_triangular_space_mask_correction(
        result[2], result[1], space_type=space_type,
    )
    before = np.asarray(result[2]['selected_space_mask'], bool)
    after = np.asarray(updated['selected_space_mask'], bool)
    return rgb, before, after, updated, space_type


def save_target(folder, rgb, mask, metadata):
    overlay = _tint(rgb, mask, (255, 0, 0), .55)
    target = overlay.copy()
    xy = metadata.get('first_target_px_selected') or metadata.get('first_target_px')
    if xy is not None:
        point = tuple(int(round(float(value))) for value in xy)
        cv2.circle(target, point, 12, (255, 0, 255), -1)
        cv2.circle(target, point, 12, (255, 255, 255), 2)
    save_png(folder / 'final_space_overlay.png', overlay)
    save_png(folder / 'target_point.png', target)
    return overlay, target, xy


def update_one(output, condition, scene_id):
    scene = ROOT / condition / f'scene_{scene_id}'
    evaluation = output / condition / f'scene_{scene_id}'
    scene_result = json.loads((evaluation / 'complete.json').read_text())
    view = scene_result['new_selected_view']
    if view is None:
        raise RuntimeError(f'no selected view: {condition} {scene_id}')
    source = source_view(scene, view)
    source_scene = json.loads((scene / 'scene_metadata.json').read_text())
    pose = next(item['capture_tcp_pose'] for item in source_scene['views'] if item['view_id'] == view)
    new_dir = evaluation / view
    vertical_dir = output / 'same_code_vertical_control' / condition / f'scene_{scene_id}'
    vertical_dir.mkdir(parents=True, exist_ok=True)
    old_formal = load_mask(source / 'final_space_mask.png', (720, 1280))
    gt = load_mask(GT_ROOT / 'evaluation_masks' / condition / f'scene_{scene_id}' / 'gt.png', old_formal.shape)
    outcomes = {}
    for mode, folder, shot in (
        ('front_edge_parallel_v2', new_dir, new_dir / 'recognition'),
        ('vertical', vertical_dir, vertical_dir / 'recognition_vertical'),
    ):
        rgb, before, after, metadata, space_type = rerun_corrected(source, shot, mode, pose)
        save_png(folder / 'pre_selection_space_mask.png', before.astype(np.uint8) * 255)
        save_png(folder / 'final_space_mask.png', after.astype(np.uint8) * 255)
        overlay, target, target_xy = save_target(folder, rgb, after, metadata)
        outcomes[mode] = {'before': before, 'after': after, 'rgb': rgb,
                          'overlay': overlay, 'target': target,
                          'target_xy': target_xy, 'space_type': space_type,
                          'correction': metadata.get('triangular_space_mask_correction')}
    new = outcomes['front_edge_parallel_v2']
    old = outcomes['vertical']
    view_result_path = new_dir / 'view_result.json'
    view_result = json.loads(view_result_path.read_text())
    view_result['pre_selection_final_area_px'] = int(new['before'].sum())
    view_result['new_final_area_px'] = int(new['after'].sum())
    view_result['old_new_final_iou'] = _iou(old_formal, new['after'])
    view_result['new_final_mask_stage'] = 'after_selected_triangular_space_mask_correction'
    view_result['selected_space_classification'] = new['space_type']
    view_result['selected_mask_correction'] = new['correction']
    view_result['selected_target_xy'] = new['target_xy']
    write_json(view_result_path, view_result)
    rgb = new['rgb']
    old_roi = np.asarray(Image.open(new_dir / 'vertical_roi.png').convert('RGB'))
    new_roi = np.asarray(Image.open(new_dir / 'front_edge_v2_roi.png').convert('RGB'))
    edge = np.asarray(Image.open(new_dir / 'bookend_front_edges.png').convert('RGB'))
    candidates = np.asarray(Image.open(new_dir / 'candidates.png').convert('RGB'))
    five = np.concatenate([
        _panel(rgb, 'RGB'), _panel(old_roi, 'Historical vertical ROI'),
        _panel(new_roi, 'Front edge v2 ROI'),
        _panel(_tint(rgb, old_formal, (255, 0, 0), .55), 'Historical final'),
        _panel(new['overlay'], 'Front edge v2 final')], axis=1)
    save_png(new_dir / 'comparison_5_panel.png', five)
    seven = np.concatenate([
        _panel(rgb, 'RGB'), _panel(edge, 'Bookend / front edges'),
        _panel(old_roi, 'Historical vertical ROI'), _panel(new_roi, 'Front edge v2 ROI'),
        _panel(candidates, 'Candidates'), _panel(new['overlay'], 'Final space'),
        _panel(new['target'], 'Target')], axis=1)
    save_png(new_dir / 'details.png', seven)
    side_by_side = np.concatenate([
        _panel(rgb, 'RGB'),
        _panel(_tint(rgb, old_formal, (255, 0, 0), .55), 'Historical vertical'),
        _panel(old['overlay'], 'Current vertical after correction'),
        _panel(new['overlay'], 'Current front edge v2 after correction'),
        _panel(_tint(rgb, gt, (0, 255, 0), .45), 'Approved GT')], axis=1)
    save_png(vertical_dir / 'same_code_comparison.png', side_by_side)
    control_row = {
        'condition': condition, 'scene_id': scene_id, 'view_id': view,
        'status': 'ok', 'historical_vertical_iou': _iou(old_formal, gt),
        'current_vertical_iou': _iou(old['after'], gt),
        'front_edge_v2_iou': _iou(new['after'], gt),
        'historical_current_different_pixels': int(np.count_nonzero(old_formal != old['after'])),
        'current_v2_different_pixels': int(np.count_nonzero(old['after'] != new['after'])),
        'current_v2_mask_iou': _iou(old['after'], new['after']),
        'historical_vertical_area_px': int(old_formal.sum()),
        'current_vertical_area_px': int(old['after'].sum()),
        'v2_area_px': int(new['after'].sum()),
        'vertical_correction_applied': old['correction'].get('mask_correction_applied') if old['correction'] else None,
        'v2_correction_applied': new['correction'].get('mask_correction_applied') if new['correction'] else None,
        'vertical_classification': old['space_type'], 'v2_classification': new['space_type'],
    }
    write_json(vertical_dir / 'complete.json', control_row)
    shutil.copyfile(new_dir / 'final_space_mask.png', output / 'selected_mask' / f'{condition}_scene_{scene_id}.png')
    shutil.copyfile(new_dir / 'comparison_5_panel.png', output / 'comparison' / f'{condition}_scene_{scene_id}.png')
    view_rows = {name: json.loads((evaluation / name / 'view_result.json').read_text())
                 for name in scene_result['view_results']}
    scene_result['evaluation_A'] = scene_gt_iou(condition, scene_id, scene_result['old_selected_view'], view_rows, scene, output)
    scene_result['evaluation_B'] = scene_gt_iou(condition, scene_id, view, view_rows, scene, output)
    scene_result['final_mask_stage'] = 'after_selected_triangular_space_mask_correction'
    scene_result['selected_target_xy'] = new['target_xy']
    write_json(evaluation / 'complete.json', scene_result)
    write_json(evaluation / 'postcorrection_complete.json', {
        'condition': condition, 'scene_id': scene_id, 'selected_view': view,
        'v2_classification': new['space_type'], 'vertical_classification': old['space_type'],
        'v2_mask_correction': new['correction'], 'vertical_mask_correction': old['correction'],
        'v2_iou': control_row['front_edge_v2_iou'],
        'current_vertical_iou': control_row['current_vertical_iou'],
        'historical_vertical_iou': control_row['historical_vertical_iou'],
    })
    return control_row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path,
                        default=ROOT / 'front_edge_parallel_v2_evaluation')
    parser.add_argument('--case', action='append', help='condition:scene_id; repeatable')
    args = parser.parse_args()
    output = args.output_dir.resolve()
    cases = [tuple(value.split(':')) for value in args.case] if args.case else [
        (condition, f'{index:04d}') for condition in CONDITIONS for index in range(1, 51)]
    for condition, scene_id in cases:
        marker = output / condition / f'scene_{scene_id}' / 'postcorrection_complete.json'
        if marker.is_file():
            print('SKIP', condition, scene_id, flush=True)
            continue
        row = update_one(output, condition, scene_id)
        print('DONE', condition, scene_id, row['historical_current_different_pixels'],
              row['current_v2_different_pixels'], flush=True)
    if not args.case:
        control = output / 'same_code_vertical_control'
        rows = [json.loads(path.read_text()) for condition in CONDITIONS
                for path in sorted((control / condition).glob('scene_*/complete.json'))]
        if len(rows) != 100:
            raise RuntimeError(f'expected 100 corrected vertical controls, found {len(rows)}')
        write_csv(control / 'same_code_comparison.csv', rows)
        control_summary = {}
        for condition in CONDITIONS:
            group = [row for row in rows if row['condition'] == condition]
            control_summary[condition] = {
                'scenes': len(group),
                'historical_current_changed': sum(row['historical_current_different_pixels'] > 0 for row in group),
                'current_vertical_v2_changed': sum(row['current_v2_different_pixels'] > 0 for row in group),
                'historical_vertical': metric([row['historical_vertical_iou'] for row in group]),
                'current_vertical': metric([row['current_vertical_iou'] for row in group]),
                'front_edge_v2': metric([row['front_edge_v2_iou'] for row in group]),
                'v2_improved_scenes': [row['scene_id'] for row in group if row['front_edge_v2_iou'] > row['current_vertical_iou'] + 1e-12],
                'v2_worsened_scenes': [row['scene_id'] for row in group if row['front_edge_v2_iou'] < row['current_vertical_iou'] - 1e-12],
            }
        write_json(control / 'summary.json', control_summary)
        finalize(output)
        verify_outputs(output)
        report = output / 'REPORT.md'
        with report.open('a') as stream:
            stream.write('\n## 同一コードの vertical 対照\n\n')
            stream.write('選択済み100視点を同一入力と同一コードで vertical と front_edge_parallel_v2 に再処理し、両方に選択後補正を適用した。\n\n')
            for condition in CONDITIONS:
                value = control_summary[condition]
                stream.write(f'- {condition}: 旧正式/現行vertical不一致 {value["historical_current_changed"]}、現行vertical/v2不一致 {value["current_vertical_v2_changed"]}、v2改善 {value["v2_improved_scenes"]}、v2悪化 {value["v2_worsened_scenes"]}\n')
                stream.write(f'  - 現行vertical IoU: {value["current_vertical"]}\n')
                stream.write(f'  - v2 IoU: {value["front_edge_v2"]}\n')


if __name__ == '__main__':
    main()
