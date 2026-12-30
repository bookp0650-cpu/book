"""Exercise the paired storage ROC recognition and artificial-mask geometry offline."""
from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from detection.pro_handbook.sam_py_demo.Storage_SAM3 import (
    HeldBookDetectionConfig, recognize_storage_space, run_from_rgbd,
)
from detection.pro_handbook.thesis.verify_storage_roi_default_v2 import _load_case
from storage.config import storage_geometry_run_kwargs


CASES = (('with_HeldBook', '0015', 'view1'),
         ('without_HeldBook', '0015', 'view1'))


def check_case(case, output):
    source, inputs, rgb, depth, params, intr, spines, ends, _ = _load_case(case)
    condition = case[0]
    folder = output / condition
    folder.mkdir()
    (folder / 'recognition').mkdir()
    effects = condition == 'with_HeldBook'
    config = HeldBookDetectionConfig(enabled=True)
    with (folder / 'recognition.log').open('w') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        recognition, spines, ends, inference = recognize_storage_space(
            rgb, depth_u16=depth, intr=intr, depth_scale=params['depth_scale'],
            spine_instances=spines, end_instances=ends,
            output_dir=folder / 'recognition', held_book_config=config,
            held_book_effects_for_space_candidates=effects,
            allow_missing_selected_space=True, recognition_profile='E_noD',
            roi_boundary_mode='front_edge_parallel_v2',
        )
    if not effects:
        from storage_roc.current_adapter import CurrentRecognition1011Adapter
        inference = CurrentRecognition1011Adapter._without_ransac_false_positive_policy(inference)
    original = np.asarray(recognition.selected_space_mask, bool).copy()
    if not original.any() or recognition.selected_space_id is None:
        raise RuntimeError(f'ROC fixture has no selected candidate: {case}')
    mask = original.copy()
    yy, xx = np.nonzero(mask)
    mask[yy[:min(100, len(yy)//20)], xx[:min(100, len(xx)//20)]] = False
    if np.array_equal(mask, original):
        raise RuntimeError('artificial test mask was not changed')
    np.save(folder / 'artificial_input_mask.npy', mask, allow_pickle=False)
    with (folder / 'normal_geometry.log').open('w') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        normal = run_from_rgbd(
            rgb, depth, intr, params['depth_scale'], shot_dir=folder / 'normal_geometry',
            spine_instances=spines, end_instances=ends,
            precomputed_recognition=recognition,
            precomputed_inference_metadata=inference,
            held_book_config=config,
            held_book_effects_for_space_candidates=effects,
            roi_boundary_mode='front_edge_parallel_v2',
            **storage_geometry_run_kwargs(),
        )[2]
    with (folder / 'artificial_geometry.log').open('w') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        artificial = run_from_rgbd(
            rgb, depth, intr, params['depth_scale'], shot_dir=folder / 'artificial_geometry',
            spine_instances=spines, end_instances=ends,
            precomputed_recognition=recognition,
            precomputed_inference_metadata=inference,
            held_book_config=config,
            held_book_effects_for_space_candidates=effects,
            selected_space_mask_override=mask,
            selected_space_mask_override_source='roc_artificial_mask',
            selected_space_mask_override_expected_space_id=int(recognition.selected_space_id),
            roi_boundary_mode='front_edge_parallel_v2',
            **storage_geometry_run_kwargs(),
        )[2]
    saved_mask = np.asarray(Image.open(folder / 'artificial_geometry' /
                                       'artificial_mask_used_for_geometry.png')) > 0
    stored_selected = np.asarray(artificial['selected_space_mask'], bool)
    override_meta = json.loads((folder / 'artificial_geometry' /
                                'selected_space_mask_override_metadata.json').read_text())
    geometry_meta = json.loads((folder / 'artificial_geometry' / 'geometry_metadata.json').read_text())
    checks = {
        'condition': condition, 'source_dir': str(source),
        'recognition_mode': recognition._enod_profile.get('roi_boundary_mode'),
        'normal_geometry_mode': normal.get('enod_profile', {}).get('roi_boundary_mode'),
        'artificial_geometry_mode': artificial.get('enod_profile', {}).get('roi_boundary_mode'),
        'persisted_geometry_mode': geometry_meta.get('enod_profile', {}).get('roi_boundary_mode'),
        'normal_candidate_id': recognition.selected_space_id,
        'artificial_candidate_id': artificial.get('selected_space_id'),
        'input_mask_area_px': int(mask.sum()),
        'saved_mask_pixel_exact': bool(np.array_equal(mask, saved_mask)),
        'selected_mask_pixel_exact': bool(np.array_equal(mask, stored_selected)),
        'original_recognition_unchanged': bool(np.array_equal(original, recognition.selected_space_mask)),
        'override_source': override_meta.get('source'),
        'candidate_view_reselection': override_meta.get('candidate_and_view_selection_recomputed'),
        'recognition_reused': artificial.get('sam3_inference_metadata', {}).get(
            'recognition_reused_without_candidate_reselection'),
    }
    (folder / 'verification.json').write_text(json.dumps(checks, indent=2))
    if not all((checks['recognition_mode'] == 'front_edge_parallel_v2',
                checks['normal_geometry_mode'] == 'front_edge_parallel_v2',
                checks['artificial_geometry_mode'] == 'front_edge_parallel_v2',
                checks['persisted_geometry_mode'] == 'front_edge_parallel_v2',
                checks['normal_candidate_id'] == checks['artificial_candidate_id'],
                checks['saved_mask_pixel_exact'], checks['selected_mask_pixel_exact'],
                checks['original_recognition_unchanged'],
                checks['override_source'] == 'roc_artificial_mask',
                checks['candidate_view_reselection'] is False,
                checks['recognition_reused'] is True)):
        raise AssertionError(checks)
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f'output directory exists: {args.output_dir}')
    args.output_dir.mkdir(parents=True)
    report = [check_case(case, args.output_dir) for case in CASES]
    (args.output_dir / 'summary.json').write_text(json.dumps(
        {'cases': report, 'hardware_used': False, 'sam_inference_used': False}, indent=2))
    print('ROC offline recognition and artificial geometry: 2/2 passed')


if __name__ == '__main__':
    main()
