"""Offline 100-scene E_noD/front-edge-v2 replay from saved RGB-D and SAM masks.

No camera, robot, or SAM inference entry point is called.  Existing formal
outputs are read only.  A scene marker is written last so interrupted runs can
resume without repeating completed scenes.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import traceback
from datetime import datetime

import cv2
import numpy as np
from PIL import Image, ImageDraw

from offline_100test_storage_space_sam3 import load_npz
from storage.planner import evaluate_storage_capture_candidate, select_best_storage_capture, StorageCaptureCandidate
from storage.enod import recognize as recognize_enod
from storage.front_edge_roi import roi_mask
from detection.pro_handbook.sam_py_demo.Storage_SAM3 import (
    intrinsics_from_camera_params, run_from_rgbd, storage_geometry_run_kwargs,
)
from detection.pro_handbook.thesis.evaluate_storage_front_edge_roi import (
    _edge_overlay, _outline, _panel, _tint, _iou, _bounds,
)

ROOT = Path(__file__).resolve().parents[3] / 'captures/thesis/stor'
GT_ROOT = ROOT / 'iou_evaluation/run_20261116_approved_gt'
CONDITIONS = ('with_HeldBook', 'without_HeldBook')


def sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str))
    os.replace(tmp, path)


def write_csv(path, rows):
    if not rows:
        return
    keys = sorted(set().union(*(row.keys() for row in rows)))
    tmp = Path(str(path) + '.tmp')
    with tmp.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def save_png(path, pixels):
    Image.fromarray(np.asarray(pixels, dtype=np.uint8)).save(path)


def load_mask(path, shape):
    if not path.is_file():
        return np.zeros(shape, bool)
    mask = np.asarray(Image.open(path)) > 0
    if mask.shape != shape:
        raise RuntimeError(f'mask shape mismatch: {path}: {mask.shape} != {shape}')
    return mask


def rgb_matches_gt_view(rgb, scene_dir):
    official = np.asarray(Image.open(scene_dir / 'selected_rgb.png').convert('RGB'))
    return bool(official.shape == rgb.shape and np.array_equal(official, rgb))


def old_selected(scene_dir):
    return json.loads((scene_dir / 'scene_metadata.json').read_text())['selected_view']


def source_view(scene_dir, view):
    matches = list((scene_dir / view).glob('*/storage_recognition_metadata.json'))
    if len(matches) != 1:
        raise RuntimeError(f'expected one saved source for {scene_dir}/{view}, found {len(matches)}')
    return matches[0].parent


def candidate_for_failure(view, pose, error):
    return StorageCaptureCandidate(label=view, capture_index=int(view[-1]),
                                   capture_tcp_pose=pose, recognition_error=error)


def replay_view(condition, scene_id, view, source, pose, out):
    out.mkdir(parents=True, exist_ok=True)
    src = {name: source / name for name in (
        'input_rgb.npy', 'depth_u16_raw.npy', 'camera_intrinsics.json',
        'book_spine_masks.npz', 'book_end_masks.npz',
        'storage_recognition_metadata.json', 'final_space_mask.png')}
    for path in src.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    rgb = np.load(src['input_rgb.npy'], allow_pickle=False)
    depth = np.load(src['depth_u16_raw.npy'], allow_pickle=False)
    intr_dict = json.loads(src['camera_intrinsics.json'].read_text())
    intr = intrinsics_from_camera_params(intr_dict)
    spines = load_npz(src['book_spine_masks.npz'])
    ends = load_npz(src['book_end_masks.npz'])
    old_meta = json.loads(src['storage_recognition_metadata.json'].read_text())
    old_roi = old_meta['roi_xyxy']
    old_roi_mask = roi_mask(old_roi, rgb.shape[:2])
    old_final = load_mask(src['final_space_mask.png'], rgb.shape[:2])
    result = None
    error = None
    try:
        result = run_from_rgbd(
            rgb, depth, intr, intr_dict['depth_scale'], shot_dir=out / 'recognition',
            spine_instances=spines, end_instances=ends,
            recognition_profile='E_noD', roi_boundary_mode='front_edge_parallel_v2',
            apply_legacy_depth_ignore=False, target_3d_mode='depth_ref',
        )
        recognition = result[2]['_storage_recognition_result']
        final = np.asarray(result[2]['selected_space_mask'], bool)
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
        held = set(old_meta.get('held_book_spine_indices', []))
        recognition = recognize_enod(
            rgb, depth, intr, intr_dict['depth_scale'], spines, ends, held, {},
            storage_geometry_run_kwargs(), roi_boundary_mode='front_edge_parallel_v2',
        )
        final = np.asarray(recognition.selected_space_mask, bool)
    new_roi_mask = roi_mask(recognition.roi, rgb.shape[:2])
    bookends = np.any(ends.masks, axis=0) if len(ends.masks) else np.zeros(rgb.shape[:2], bool)
    detail = recognition.roi_determination
    old_roi_image = _tint(rgb, old_roi_mask, (255, 230, 0), .2)
    _outline(old_roi_image, old_roi, (255, 255, 255), True)
    new_roi_image = _edge_overlay(rgb, detail, recognition.roi, old_roi)
    edge_image = _edge_overlay(_tint(rgb, bookends, (0, 220, 255), .4), detail)
    candidate_image = np.asarray(Image.open(out / 'recognition/all_space_candidates_overlay.png').convert('RGB')) if (out / 'recognition/all_space_candidates_overlay.png').is_file() else rgb
    final_image = _tint(rgb, final, (255, 0, 0), .55)
    target_image = np.asarray(Image.open(out / 'recognition/final_space_target_point.png').convert('RGB')) if (out / 'recognition/final_space_target_point.png').is_file() else final_image
    panels = [
        _panel(rgb, 'RGB'), _panel(edge_image, 'Bookend / front edges'),
        _panel(old_roi_image, 'Vertical ROI'), _panel(new_roi_image, 'Front edge v2 ROI'),
        _panel(candidate_image, 'Candidates'), _panel(final_image, 'Final space'),
        _panel(target_image, 'Target'),
    ]
    save_png(out / 'details.png', np.concatenate(panels, axis=1))
    save_png(out / 'source_rgb.png', rgb)
    save_png(out / 'bookend_mask.png', bookends.astype(np.uint8) * 255)
    save_png(out / 'vertical_roi_mask.png', old_roi_mask.astype(np.uint8) * 255)
    save_png(out / 'front_edge_v2_roi_mask.png', new_roi_mask.astype(np.uint8) * 255)
    save_png(out / 'bookend_front_edges.png', edge_image)
    save_png(out / 'vertical_roi.png', old_roi_image)
    save_png(out / 'front_edge_v2_roi.png', new_roi_image)
    save_png(out / 'candidates.png', candidate_image)
    save_png(out / 'final_space_mask.png', final.astype(np.uint8) * 255)
    save_png(out / 'final_space_overlay.png', final_image)
    save_png(out / 'target_point.png', target_image)
    compare = np.concatenate([
        _panel(rgb, 'RGB'), _panel(old_roi_image, 'Vertical ROI'),
        _panel(new_roi_image, 'Front edge v2 ROI'),
        _panel(_tint(rgb, old_final, (255, 0, 0), .55), 'Vertical final'),
        _panel(final_image, 'Front edge v2 final'),
    ], axis=1)
    save_png(out / 'comparison_5_panel.png', compare)
    edge = detail.get('front_edge_estimation', {})
    sides = {}
    for side in ('left', 'right'):
        record = edge.get(side, {})
        chosen = next((c for c in record.get('candidates', []) if c.get('status') == 'selected_front_edge'), None)
        sides[side] = {
            'reference_point': detail.get(f'{side}_book_end_boundary', {}).get('selected_point'),
            'adopted': bool(record.get('status') == 'selected' and chosen),
            'fallback_reason': record.get('reason'),
            'angle_deg': chosen.get('angle_from_vertical_deg') if chosen else None,
            'fit_points_xy': chosen.get('fit_points_xy', []) if chosen else [],
            'fit_slope_dx_dy': chosen.get('slope_dx_dy') if chosen else None,
            'fit_median_residual_px': chosen.get('median_abs_residual_px') if chosen else None,
            'depth_valid_fraction': chosen.get('depth_valid_fraction') if chosen else None,
        }
    write_json(out / 'edge_diagnostics.json', edge)
    row = {
        'condition': condition, 'scene_id': scene_id, 'view_id': view,
        'source_dir': str(source), 'status': 'ok' if result is not None else 'perception_only',
        'recognition_error': error, 'old_roi_area_px': int(old_roi_mask.sum()),
        'new_roi_area_px': int(new_roi_mask.sum()), 'roi_iou': _iou(old_roi_mask, new_roi_mask),
        'old_roi_bookend_overlap_px': int((old_roi_mask & bookends).sum()),
        'new_roi_bookend_overlap_px': int((new_roi_mask & bookends).sum()),
        'old_roi_bounds': _bounds(old_roi), 'new_roi_bounds': _bounds(recognition.roi),
        'old_candidate_count': old_meta.get('space_candidate_count'),
        'new_candidate_count': len(recognition.spaces),
        'old_selected_space_id': old_meta.get('selected_space_id'),
        'new_selected_space_id': recognition.selected_space_id,
        'old_final_area_px': int(old_final.sum()), 'new_final_area_px': int(final.sum()),
        'old_new_final_iou': _iou(old_final, final),
        'rgb_matches_old_selected': rgb_matches_gt_view(rgb, source.parent.parent),
        'left': sides['left'], 'right': sides['right'],
        'source_sha256': {name: sha(path) for name, path in src.items()},
    }
    write_json(out / 'view_result.json', row)
    if result is None:
        candidate = candidate_for_failure(view, pose, error)
    else:
        try:
            candidate = evaluate_storage_capture_candidate(
                label=view, capture_index=int(view[-1]), result=result,
                # Saved formal migration uses this placeholder solely because
                # planner validation reshapes a pose; ranking never reads it.
                capture_tcp_pose=pose if pose is not None else [0.0] * 6,
            )
        except Exception as exc:
            row['candidate_evaluation_error'] = f'{type(exc).__name__}: {exc}'
            candidate = candidate_for_failure(view, pose, row['candidate_evaluation_error'])
    row['usable'] = bool(candidate.usable)
    row['candidate_failure_reason'] = candidate.failure_reason
    row['physical_bottleneck_mm'] = candidate.physical_bottleneck_mm
    row['capture_tcp_pose_available'] = pose is not None
    row['capture_tcp_pose_source'] = 'saved_scene_metadata' if pose is not None else 'unavailable_placeholder_for_offline_selection_only'
    write_json(out / 'view_result.json', row)
    return row, candidate, rgb, final


def scene_gt_iou(condition, scene_id, view, row, scene_dir, output):
    gt_file = GT_ROOT / 'evaluation_masks' / condition / f'scene_{scene_id}' / 'gt.png'
    if not gt_file.is_file():
        return {'status': 'gt_missing', 'iou': None}
    if view is None:
        return {'status': 'recognition_failure', 'iou': 0.0}
    view_row = row[view]
    if not view_row['rgb_matches_old_selected']:
        return {'status': 'additional_gt_needed', 'iou': None}
    prediction = load_mask(output / condition / f'scene_{scene_id}' / view / 'final_space_mask.png', (720, 1280))
    gt = load_mask(gt_file, prediction.shape)
    if not np.any(prediction):
        return {'status': 'recognition_failure', 'iou': 0.0}
    return {'status': 'evaluated', 'iou': _iou(prediction, gt)}


def process_scene(condition, scene_id, output):
    scene_dir = ROOT / condition / f'scene_{scene_id}'
    out = output / condition / f'scene_{scene_id}'
    out.mkdir(parents=True, exist_ok=True)
    scene_meta = json.loads((scene_dir / 'scene_metadata.json').read_text())
    old_view = scene_meta['selected_view']
    view_info = {item['view_id']: item for item in scene_meta['views']}
    rows, candidates = {}, {}
    for view in ('view1', 'view2', 'view3'):
        if not (scene_dir / view).is_dir():
            continue
        source = source_view(scene_dir, view)
        pose = view_info[view]['capture_tcp_pose']
        try:
            row, candidate, _, _ = replay_view(condition, scene_id, view, source, pose, out / view)
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
            row = {'condition': condition, 'scene_id': scene_id, 'view_id': view,
                   'status': 'error', 'recognition_error': error, 'traceback': traceback.format_exc(),
                   'source_dir': str(source), 'usable': False}
            write_json(out / view / 'view_result.json', row)
            candidate = candidate_for_failure(view, pose, error)
        rows[view], candidates[view] = row, candidate
    first_two = [candidates[v] for v in ('view1', 'view2') if v in candidates]
    view3_required = not any(c.usable for c in first_two)
    selection_pool = first_two + ([candidates['view3']] if view3_required and 'view3' in candidates else [])
    selected_view = None
    reason = None
    if view3_required and 'view3' not in candidates:
        reason = 'view1/view2 unusable; saved view3 missing; additional capture required'
    else:
        try:
            selected, reason = select_best_storage_capture(selection_pool)
            selected_view = selected.label
        except Exception as exc:
            reason = f'{type(exc).__name__}: {exc}'
    a = scene_gt_iou(condition, scene_id, old_view, rows, scene_dir, output)
    b = scene_gt_iou(condition, scene_id, selected_view, rows, scene_dir, output)
    if selected_view is not None:
        selected_dir = out / selected_view
        shutil.copyfile(selected_dir / 'source_rgb.png', output / 'selected_img' / f'{condition}_scene_{scene_id}.png')
        shutil.copyfile(selected_dir / 'final_space_mask.png', output / 'selected_mask' / f'{condition}_scene_{scene_id}.png')
        shutil.copyfile(selected_dir / 'comparison_5_panel.png', output / 'comparison' / f'{condition}_scene_{scene_id}.png')
    result = {
        'condition': condition, 'scene_id': scene_id, 'old_selected_view': old_view,
        'new_selected_view': selected_view, 'selection_reason': reason,
        'view_changed': bool(selected_view and selected_view != old_view),
        'view3_required': view3_required, 'view3_saved': 'view3' in rows,
        'processed_views': len(rows), 'recognition_success': selected_view is not None,
        'evaluation_A': a, 'evaluation_B': b,
        'view_results': {key: {'status': item['status'], 'usable': item.get('usable'),
                              'left_adopted': item.get('left', {}).get('adopted'),
                              'right_adopted': item.get('right', {}).get('adopted'),
                              'candidate_count': item.get('new_candidate_count'),
                              'error': item.get('recognition_error')}
                         for key, item in rows.items()},
    }
    write_json(out / 'complete.json', result)
    return result


def metric(values):
    return {'n': len(values), 'mean': statistics.mean(values) if values else None,
            'minimum': min(values) if values else None,
            'maximum': max(values) if values else None,
            'median': statistics.median(values) if values else None,
            'population_std': statistics.pstdev(values) if values else None}


def make_contact_sheet(condition, results, output):
    w, h, cols = 360, 235, 5
    sheet = Image.new('RGB', (cols * w, 10 * h), (25, 25, 25))
    draw = ImageDraw.Draw(sheet)
    for index, row in enumerate(results):
        sid = row['scene_id']
        chosen = row['new_selected_view']
        path = (output / condition / f'scene_{sid}' / chosen / 'final_space_overlay.png') if chosen else Path('/nonexistent')
        if path.is_file():
            im = Image.open(path).convert('RGB')
            im.thumbnail((w, h - 27))
            sheet.paste(im, ((index % cols) * w, (index // cols) * h + 27))
        draw.text(((index % cols) * w + 5, (index // cols) * h + 5),
                  f'{sid} {row["old_selected_view"]}->{row["new_selected_view"]} B:{row["evaluation_B"]["iou"]}',
                  fill=(255, 255, 255))
    sheet.save(output / f'{condition}_contact_sheet.png')


def make_changed_view_comparisons(scenes, output):
    folder = output / 'comparison' / 'changed_selected_view'
    folder.mkdir(exist_ok=True)
    for row in scenes:
        if not row['view_changed']:
            continue
        base = output / row['condition'] / f"scene_{row['scene_id']}"
        panels = []
        for view in (row['old_selected_view'], row['new_selected_view']):
            for name, title in (('source_rgb.png', f'{view} RGB'),
                                ('final_space_overlay.png', f'{view} final')):
                path = base / view / name
                if path.is_file():
                    panels.append(_panel(np.asarray(Image.open(path).convert('RGB')), title))
        if len(panels) == 4:
            save_png(folder / f"{row['condition']}_scene_{row['scene_id']}.png",
                     np.concatenate(panels, axis=1))


def finalize(output):
    scenes = [json.loads(path.read_text()) for cond in CONDITIONS
              for path in sorted((output / cond).glob('scene_*/complete.json'))]
    views = [json.loads(path.read_text()) for cond in CONDITIONS
             for path in sorted((output / cond).glob('scene_*/view*/view_result.json'))]
    flat_scenes = []
    for row in scenes:
        flat = {k: v for k, v in row.items() if k not in ('evaluation_A', 'evaluation_B', 'view_results')}
        for tag in ('A', 'B'):
            flat[f'{tag}_status'] = row[f'evaluation_{tag}']['status']
            flat[f'{tag}_iou'] = row[f'evaluation_{tag}']['iou']
        flat_scenes.append(flat)
    write_csv(output / 'summary.csv', flat_scenes)
    flat_views = []
    for row in views:
        flat = {k: v for k, v in row.items() if k not in ('source_sha256', 'left', 'right', 'traceback')}
        for side in ('left', 'right'):
            for k, v in row.get(side, {}).items():
                flat[f'{side}_{k}'] = json.dumps(v) if isinstance(v, (dict, list)) else v
        flat_views.append(flat)
    write_csv(output / 'views.csv', flat_views)
    old_iou = {}
    with (GT_ROOT / 'paired_comparison.csv').open(newline='', encoding='utf-8-sig') as stream:
        for old in csv.DictReader(stream):
            sid = old['scene_id']
            old_iou[('with_HeldBook', sid)] = float(old['with_iou'])
            old_iou[('without_HeldBook', sid)] = float(old['without_iou'])
    comparison = []
    summary = {}
    for cond in CONDITIONS:
        group = [r for r in scenes if r['condition'] == cond]
        group_views = [r for r in views if r['condition'] == cond]
        for row in group:
            comparison.append({
                'condition': cond, 'scene_id': row['scene_id'],
                'old_iou': old_iou.get((cond, row['scene_id'])),
                'A_iou': row['evaluation_A']['iou'], 'A_status': row['evaluation_A']['status'],
                'B_iou': row['evaluation_B']['iou'], 'B_status': row['evaluation_B']['status'],
                'old_view': row['old_selected_view'], 'new_view': row['new_selected_view'],
            })
        selected_counts = {v: sum(r['new_selected_view'] == v for r in group) for v in ('view1', 'view2', 'view3')}
        edge_counts = {'both': 0, 'one': 0, 'none': 0}
        for row in group:
            chosen = row['new_selected_view']
            if chosen:
                detail = json.loads((output / cond / f"scene_{row['scene_id']}" / chosen / 'view_result.json').read_text())
                count = int(detail.get('left', {}).get('adopted', False)) + int(detail.get('right', {}).get('adopted', False))
                edge_counts[('none', 'one', 'both')[count]] += 1
        summary[cond] = {
            'scenes': len(group), 'processed_views': len(group_views),
            'recognition_success': sum(r['recognition_success'] for r in group),
            'recognition_failure': sum(not r['recognition_success'] for r in group),
            'views_with_candidates': sum((r.get('new_candidate_count') or 0) > 0 for r in group_views),
            'scenes_with_candidates': sum(any((v.get('candidate_count') or 0) > 0
                                              for v in r['view_results'].values()) for r in group),
            'selected_view_distribution': selected_counts,
            'changed_selected_view': sum(r['view_changed'] for r in group),
            'edge_adoption_on_selected_view': edge_counts,
            'evaluation_A': metric([r['evaluation_A']['iou'] for r in group if r['evaluation_A']['iou'] is not None]),
            'evaluation_B': metric([r['evaluation_B']['iou'] for r in group if r['evaluation_B']['iou'] is not None]),
            'old_formal': metric([old_iou[(cond, r['scene_id'])] for r in group if (cond, r['scene_id']) in old_iou]),
            'old_on_A_common': metric([old_iou[(cond, r['scene_id'])] for r in group
                                       if r['evaluation_A']['iou'] is not None and (cond, r['scene_id']) in old_iou]),
            'old_on_B_common': metric([old_iou[(cond, r['scene_id'])] for r in group
                                       if r['evaluation_B']['iou'] is not None and (cond, r['scene_id']) in old_iou]),
            'A_on_B_common': metric([r['evaluation_A']['iou'] for r in group
                                     if r['evaluation_B']['iou'] is not None and r['evaluation_A']['iou'] is not None]),
            'additional_gt_needed': [r['scene_id'] for r in group if r['evaluation_B']['status'] == 'additional_gt_needed'],
            'additional_capture_needed': [r['scene_id'] for r in group if r['view3_required'] and not r['view3_saved']],
            'recognition_failed_scenes': [r['scene_id'] for r in group if not r['recognition_success']],
        }
        make_contact_sheet(cond, group, output)
    write_csv(output / 'accuracy_comparison.csv', comparison)
    make_changed_view_comparisons(scenes, output)
    write_json(output / 'summary.json', summary)
    lines = ['# front_edge_parallel_v2 全100シーン オフライン再評価', '',
             '保存済み RGB-D、SAM3マスク、姿勢を使用。認識方式 E_noD / front_edge_parallel_v2。',
             '旧結果は保存済み正式 E_noD の垂直 ROI 結果。GT は承認済みの book spine 解釈に基づく二値 GT。',
             'A は旧採用視点、B は新採用視点。B で視点が変わり GT がない場合は IoU を算出しない。',
             '最終マスクは視点選択後に既存の三角形補正と目標点更新を適用したもの。補正前マスクは各視点の pre_selection_space_mask.png に保存。',
             '旧正式結果との比較は過去の保存結果との比較。同一コードで ROI 方向だけを切り分けた比較は same_code_vertical_control/ を参照。',
             '旧新マスク間 IoU は変更量であり認識精度ではない。', '']
    for cond in CONDITIONS:
        s = summary[cond]
        lines += [f'## {cond}', '', f'- シーン: {s["scenes"]}、視点: {s["processed_views"]}',
                  f'- 成功: {s["recognition_success"]}、失敗: {s["recognition_failure"]}',
                  f'- 採用視点: {s["selected_view_distribution"]}、変更: {s["changed_selected_view"]}',
                  f'- ROI両側/片側/なし: {s["edge_adoption_on_selected_view"]}',
                  f'- A IoU: {s["evaluation_A"]}', f'- B IoU: {s["evaluation_B"]}',
                  f'- 旧正式 IoU: {s["old_formal"]}',
                  f'- B共通対象の旧正式 IoU: {s["old_on_B_common"]}',
                  f'- 追加GT: {s["additional_gt_needed"]}',
                  f'- 追加撮影: {s["additional_capture_needed"]}',
                  f'- 認識失敗: {s["recognition_failed_scenes"]}', '']
    lines += ['各視点の詳細は `views.csv` と各 `view_result.json`、新旧比較は `comparison/`。',
              '完了シーンは `complete.json` で管理し、再開時に再処理しない。',
              'ロボット・カメラ接続、SAM3再推論は実施しない。']
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    return summary


def verify_outputs(output):
    """Read-only audit of source artifacts, GT correspondence, and saved replay."""
    records = [json.loads(path.read_text()) for cond in CONDITIONS
               for path in sorted((output / cond).glob('scene_*/view*/view_result.json'))]
    completed = [json.loads(path.read_text()) for cond in CONDITIONS
                 for path in sorted((output / cond).glob('scene_*/complete.json'))]
    errors = []
    source_files = 0
    for record in records:
        source = Path(record['source_dir'])
        for name, expected in record.get('source_sha256', {}).items():
            source_files += 1
            actual = sha(source / name) if (source / name).is_file() else None
            if actual != expected:
                errors.append(f'source hash changed: {source / name}')
        folder = output / record['condition'] / f"scene_{record['scene_id']}" / record['view_id']
        for name in ('source_rgb.png', 'bookend_mask.png', 'bookend_front_edges.png',
                     'vertical_roi_mask.png', 'front_edge_v2_roi_mask.png', 'vertical_roi.png',
                     'front_edge_v2_roi.png', 'candidates.png', 'final_space_mask.png',
                     'final_space_overlay.png', 'target_point.png', 'comparison_5_panel.png'):
            if not (folder / name).is_file():
                errors.append(f'missing visual: {folder / name}')
        meta = folder / 'recognition/storage_recognition_metadata.json'
        if meta.is_file():
            info = json.loads(meta.read_text()).get('inference_metadata', {}).get('enod_profile', {})
            if info.get('method') != 'E_noD' or info.get('candidate_bottom_extrapolation') != 'original_ON':
                errors.append(f'wrong E_noD/original_ON provenance: {meta}')
            if info.get('roi_boundary_mode') not in (None, 'front_edge_parallel_v2'):
                errors.append(f'wrong ROI mode: {meta}')
    with (GT_ROOT / 'scene_verification.csv').open(newline='', encoding='utf-8-sig') as stream:
        gt_rows = list(csv.DictReader(stream))
    verified = {(r['condition'], f"{int(r['scene_id']):04d}"): r for r in gt_rows}
    for row in completed:
        key = (row['condition'], row['scene_id'])
        prior = verified.get(key)
        if prior is None or prior['verified'] != 'True' or prior['selected_view'] != row['old_selected_view']:
            errors.append(f'prior GT view verification mismatch: {key}')
        chosen = row['old_selected_view']
        detail = json.loads((output / key[0] / f'scene_{key[1]}' / chosen / 'view_result.json').read_text())
        if detail.get('rgb_matches_old_selected') is not True:
            errors.append(f'old selected RGB differs from approved GT RGB: {key}')
    prior_root = ROOT / 'investigations/front_edge_roi_v2_offline_20261126'
    prior_cases = 0
    prior_exact = 0
    for case in prior_root.glob('*_scene_*_view*'):
        tokens = case.name.split('_scene_')
        if len(tokens) != 2:
            continue
        cond, rest = tokens
        sid, view = rest.split('_', 1)
        view_dir = output / cond / f'scene_{sid}' / view
        current = (view_dir / 'pre_selection_space_mask.png'
                   if (view_dir / 'pre_selection_space_mask.png').is_file()
                   else view_dir / 'final_space_mask.png')
        previous = case / 'front_edge_parallel_v2/storage_masks.npz'
        if current.is_file() and previous.is_file():
            prior_cases += 1
            with np.load(previous) as masks:
                old = np.asarray(masks['selected_space_mask'], bool)
            now = load_mask(current, old.shape)
            prior_exact += int(np.array_equal(old, now))
    if len(completed) != 100 or len(records) != 207:
        errors.append(f'incomplete: {len(completed)} scenes / {len(records)} views')
    report = {'completed_scenes': len(completed), 'processed_views': len(records),
              'source_files_hash_checked': source_files,
              'approved_gt_view_records_checked': len(completed),
              'previous_v2_cases_checked': prior_cases,
              'previous_v2_masks_pixel_exact': prior_exact,
              'errors': errors}
    write_json(output / 'verification.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.exists() and not args.resume:
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        original = output
        output = original.with_name(f'{original.name}_{stamp}')
        counter = 1
        while output.exists():
            output = original.with_name(f'{original.name}_{stamp}_{counter}')
            counter += 1
        print(f'Existing output preserved; writing to {output}', flush=True)
    if args.resume and not (output / 'run_manifest.json').is_file():
        parser.error('resume requires this script\'s run_manifest.json')
    if not output.exists():
        output.mkdir(parents=True)
        for name in (*CONDITIONS, 'comparison', 'selected_img', 'selected_mask'):
            (output / name).mkdir()
        write_json(output / 'run_manifest.json', {
            'recognition_profile': 'E_noD', 'roi_boundary_mode': 'front_edge_parallel_v2',
            'original_ON': True, 'source_root': str(ROOT), 'gt_root': str(GT_ROOT),
            'saved_masks_only': True, 'hardware_used': False,
            'label_interpretation_sha256': sha(GT_ROOT / 'label_interpretation.json'),
        })
    for cond in CONDITIONS:
        scenes = sorted((ROOT / cond).glob('scene_[0-9][0-9][0-9][0-9]'))
        if len(scenes) != 50:
            raise RuntimeError(f'{cond}: expected 50 scenes, found {len(scenes)}')
        for scene in scenes:
            sid = scene.name[-4:]
            marker = output / cond / scene.name / 'complete.json'
            if marker.is_file():
                print(f'SKIP {cond} {sid}', flush=True)
                continue
            result = process_scene(cond, sid, output)
            print(f'DONE {cond} {sid}: {result["new_selected_view"]} A={result["evaluation_A"]} B={result["evaluation_B"]}', flush=True)
            finalize(output)
    summary = finalize(output)
    verification = verify_outputs(output)
    print(json.dumps(verification, ensure_ascii=False, indent=2), flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
