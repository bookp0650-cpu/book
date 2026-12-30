"""Same-code vertical control on the 100 selected saved storage views.

This is an offline attribution check for the front-edge-v2 thesis evaluation.
It writes only below the dedicated evaluation directory and resumes by scene.
"""
from __future__ import annotations

import csv
import argparse
import json
from pathlib import Path
import statistics
import traceback

import numpy as np
from PIL import Image

from offline_100test_storage_space_sam3 import load_npz
from storage.enod import recognize as recognize_enod
from detection.pro_handbook.sam_py_demo.Storage_SAM3 import (
    intrinsics_from_camera_params, run_from_rgbd, storage_geometry_run_kwargs,
)
from detection.pro_handbook.thesis.evaluate_storage_front_edge_roi import _panel, _tint, _iou
from detection.pro_handbook.thesis.reevaluate_storage_front_edge_v2_100 import (
    ROOT, GT_ROOT, CONDITIONS, load_mask, save_png, source_view, write_csv, write_json,
)


def run_one(condition, scene_id, view, output, evaluation_root):
    scene = ROOT / condition / f'scene_{scene_id}'
    source = source_view(scene, view)
    rgb = np.load(source / 'input_rgb.npy', allow_pickle=False)
    depth = np.load(source / 'depth_u16_raw.npy', allow_pickle=False)
    params = json.loads((source / 'camera_intrinsics.json').read_text())
    intr = intrinsics_from_camera_params(params)
    spines = load_npz(source / 'book_spine_masks.npz')
    ends = load_npz(source / 'book_end_masks.npz')
    source_meta = json.loads((source / 'storage_recognition_metadata.json').read_text())
    folder = output / condition / f'scene_{scene_id}'
    folder.mkdir(parents=True, exist_ok=True)
    error = None
    try:
        result = run_from_rgbd(
            rgb, depth, intr, params['depth_scale'], shot_dir=folder / 'recognition_vertical',
            spine_instances=spines, end_instances=ends,
            recognition_profile='E_noD', roi_boundary_mode='vertical',
            apply_legacy_depth_ignore=False, target_3d_mode='depth_ref',
        )
        mask = np.asarray(result[2]['selected_space_mask'], bool)
        recognition = result[2]['_storage_recognition_result']
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
        try:
            held = set(source_meta.get('held_book_spine_indices', []))
            recognition = recognize_enod(
                rgb, depth, intr, params['depth_scale'], spines, ends, held, {},
                storage_geometry_run_kwargs(), roi_boundary_mode='vertical',
            )
            mask = np.asarray(recognition.selected_space_mask, bool)
        except Exception:
            mask = np.zeros(rgb.shape[:2], bool)
            recognition = None
            error += '\n' + traceback.format_exc()
    save_png(folder / 'final_space_mask.png', mask.astype(np.uint8) * 255)
    historical = load_mask(source / 'final_space_mask.png', mask.shape)
    v2_file = evaluation_root / condition / f'scene_{scene_id}' / view / 'final_space_mask.png'
    v2 = load_mask(v2_file, mask.shape)
    gt = load_mask(GT_ROOT / 'evaluation_masks' / condition / f'scene_{scene_id}' / 'gt.png', mask.shape)
    panels = [_panel(rgb, 'RGB'),
              _panel(_tint(rgb, historical, (255, 0, 0), .55), 'Historical vertical'),
              _panel(_tint(rgb, mask, (255, 0, 0), .55), 'Current vertical'),
              _panel(_tint(rgb, v2, (255, 0, 0), .55), 'Current front edge v2'),
              _panel(_tint(rgb, gt, (0, 255, 0), .45), 'Approved GT')]
    save_png(folder / 'same_code_comparison.png', np.concatenate(panels, axis=1))
    row = {
        'condition': condition, 'scene_id': scene_id, 'view_id': view,
        'status': 'ok' if recognition is not None and error is None else 'perception_only' if recognition is not None else 'error',
        'error': error, 'current_vertical_area_px': int(mask.sum()),
        'historical_vertical_area_px': int(historical.sum()),
        'v2_area_px': int(v2.sum()),
        'historical_vertical_iou': _iou(historical, gt),
        'current_vertical_iou': _iou(mask, gt) if mask.any() else 0.0,
        'front_edge_v2_iou': _iou(v2, gt) if v2.any() else 0.0,
        'historical_current_different_pixels': int(np.count_nonzero(historical != mask)),
        'current_v2_different_pixels': int(np.count_nonzero(mask != v2)),
        'current_v2_mask_iou': _iou(mask, v2),
    }
    write_json(folder / 'complete.json', row)
    return row


def stats(values):
    return {'n': len(values), 'mean': statistics.mean(values), 'minimum': min(values),
            'maximum': max(values), 'median': statistics.median(values),
            'population_std': statistics.pstdev(values)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path,
                        default=ROOT / 'front_edge_parallel_v2_evaluation')
    args = parser.parse_args()
    evaluation_root = args.output_dir.resolve()
    output = evaluation_root / 'same_code_vertical_control'
    output.mkdir(exist_ok=True)
    rows = []
    for condition in CONDITIONS:
        for scene_id in (f'{n:04d}' for n in range(1, 51)):
            new_scene = evaluation_root / condition / f'scene_{scene_id}'
            selected = json.loads((new_scene / 'complete.json').read_text())['new_selected_view']
            if selected is None:
                raise RuntimeError(f'no v2 selected view: {condition}/{scene_id}')
            marker = output / condition / f'scene_{scene_id}' / 'complete.json'
            if marker.is_file():
                row = json.loads(marker.read_text())
                print('SKIP', condition, scene_id, flush=True)
            else:
                row = run_one(condition, scene_id, selected, output, evaluation_root)
                print('DONE', condition, scene_id, row['historical_current_different_pixels'], row['current_v2_different_pixels'], flush=True)
            rows.append(row)
            write_csv(output / 'same_code_comparison.csv', rows)
    summary = {}
    for condition in CONDITIONS:
        group = [r for r in rows if r['condition'] == condition]
        summary[condition] = {
            'scenes': len(group),
            'historical_current_changed': sum(r['historical_current_different_pixels'] > 0 for r in group),
            'current_vertical_v2_changed': sum(r['current_v2_different_pixels'] > 0 for r in group),
            'historical_vertical': stats([r['historical_vertical_iou'] for r in group]),
            'current_vertical': stats([r['current_vertical_iou'] for r in group]),
            'front_edge_v2': stats([r['front_edge_v2_iou'] for r in group]),
            'v2_improved_scenes': [r['scene_id'] for r in group if r['front_edge_v2_iou'] > r['current_vertical_iou'] + 1e-12],
            'v2_worsened_scenes': [r['scene_id'] for r in group if r['front_edge_v2_iou'] < r['current_vertical_iou'] - 1e-12],
        }
    write_json(output / 'summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
