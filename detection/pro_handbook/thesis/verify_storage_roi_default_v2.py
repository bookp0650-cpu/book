"""Replay the 12 saved RGB-D views after making front_edge_parallel_v2 default.

No SAM inference or device connection is performed.  The destination must be
new, and the earlier comparison directory is read only.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import json
from pathlib import Path

import numpy as np

from offline_100test_storage_space_sam3 import load_npz
from storage.enod import recognize as recognize_enod
from storage.front_edge_roi import roi_mask
from detection.pro_handbook.sam_py_demo.Storage_SAM3 import (
    intrinsics_from_camera_params, run_from_rgbd, storage_geometry_run_kwargs,
)
from detection.pro_handbook.thesis.evaluate_storage_front_edge_roi import (
    DEFAULT_CASES, ROOT, _sha,
)


REFERENCE = ROOT / 'investigations' / 'front_edge_roi_v2_offline_20261126'
MODES = ('default', 'explicit_v2', 'explicit_vertical')


def _same_arrays(a: Path, b: Path) -> bool:
    with np.load(a, allow_pickle=False) as left, np.load(b, allow_pickle=False) as right:
        return left.files == right.files and all(
            np.array_equal(left[key], right[key]) for key in left.files)


def _load_case(case):
    condition, scene, view = case
    matches = sorted((ROOT / condition / f'scene_{scene}' / view).glob(
        '*/storage_recognition_metadata.json'))
    if len(matches) != 1:
        raise RuntimeError(f'expected one source, found {len(matches)}: {case}')
    source = matches[0].parent
    names = ('input_rgb.npy', 'depth_u16_raw.npy', 'camera_intrinsics.json',
             'book_spine_masks.npz', 'book_end_masks.npz')
    inputs = {name: source / name for name in names}
    rgb = np.load(inputs['input_rgb.npy'], allow_pickle=False)
    depth = np.load(inputs['depth_u16_raw.npy'], allow_pickle=False)
    params = json.loads(inputs['camera_intrinsics.json'].read_text())
    return source, inputs, rgb, depth, params, intrinsics_from_camera_params(params), \
        load_npz(inputs['book_spine_masks.npz']), load_npz(inputs['book_end_masks.npz']), \
        json.loads(matches[0].read_text())


def replay(case, output, reference_csv):
    condition, scene, view = case
    source, inputs, rgb, depth, params, intr, spines, ends, source_meta = _load_case(case)
    name = f'{condition}_scene_{scene}_{view}'
    folder = output / name
    folder.mkdir()
    hashes = {key: _sha(path) for key, path in inputs.items()}
    (folder / 'input_sha256.json').write_text(json.dumps(hashes, indent=2))
    reference_folder = REFERENCE / name
    reference_hashes = {key: value['sha256'] for key, value in
                        json.loads((reference_folder / 'input_manifest.json').read_text()).items()}
    if hashes != reference_hashes:
        raise RuntimeError(f'saved input changed: {name}')
    results = {}
    errors = {}
    for mode in MODES:
        kwargs = {} if mode == 'default' else {
            'roi_boundary_mode': 'front_edge_parallel_v2' if mode == 'explicit_v2' else 'vertical'}
        shot = folder / mode
        shot.mkdir()
        with (shot / 'run.log').open('w') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            try:
                result = run_from_rgbd(
                    rgb, depth, intr, params['depth_scale'], shot_dir=shot,
                    spine_instances=spines, end_instances=ends,
                    recognition_profile='E_noD', apply_legacy_depth_ignore=False,
                    target_3d_mode='depth_ref', **kwargs,
                )[2]
                results[mode] = result['_storage_recognition_result']
            except Exception as exc:
                errors[mode] = f'{type(exc).__name__}: {exc}'
                held = set(source_meta.get('held_book_spine_indices', []))
                results[mode] = recognize_enod(
                    rgb, depth, intr, params['depth_scale'], spines, ends, held,
                    {}, storage_geometry_run_kwargs(), **kwargs,
                )
    default = results['default']
    explicit = results['explicit_v2']
    vertical = results['explicit_vertical']
    same_default_explicit = (
        np.array_equal(roi_mask(default.roi, rgb.shape[:2]),
                       roi_mask(explicit.roi, rgb.shape[:2]))
        and np.array_equal(default.selected_space_mask, explicit.selected_space_mask)
        and np.array_equal(default.final_labels, explicit.final_labels)
        and default.selected_space_id == explicit.selected_space_id
        and len(default.spaces) == len(explicit.spaces)
        and default.roi_determination == explicit.roi_determination
    )
    if all((folder / mode / 'storage_masks.npz').exists() for mode in ('default', 'explicit_v2')):
        same_default_explicit &= _same_arrays(
            folder / 'default' / 'storage_masks.npz',
            folder / 'explicit_v2' / 'storage_masks.npz')
    prior = reference_csv[(condition, scene, view)]
    row = {'condition': condition, 'scene_id': scene, 'view_id': view,
           'source_dir': str(source), 'source_hashes_match_prior': True,
           'default_vs_explicit_v2_pixel_exact': bool(same_default_explicit),
           'default_profile_mode': default._enod_profile.get('roi_boundary_mode'),
           'explicit_profile_mode': explicit._enod_profile.get('roi_boundary_mode'),
           'vertical_profile_mode': vertical._enod_profile.get('roi_boundary_mode'),
           'errors': json.dumps(errors, ensure_ascii=False)}
    for mode, result, prefix in (('default', default, 'default'),
                                 ('explicit_v2', explicit, 'explicit_v2'),
                                 ('explicit_vertical', vertical, 'vertical')):
        mask = roi_mask(result.roi, rgb.shape[:2])
        row[f'{prefix}_roi_area_px'] = int(mask.sum())
        row[f'{prefix}_final_area_px'] = int(np.asarray(result.selected_space_mask, bool).sum())
        row[f'{prefix}_candidate_count'] = len(result.spaces)
        row[f'{prefix}_selected_space_id'] = result.selected_space_id
        metadata = folder / mode / 'geometry_metadata.json'
        row[f'{prefix}_geometry_provenance_mode'] = (
            json.loads(metadata.read_text()).get('enod_profile', {}).get('roi_boundary_mode')
            if metadata.exists() else 'no_geometry_candidate')
    row['prior_v2_metrics_reproduced'] = all((
        row['explicit_v2_roi_area_px'] == int(prior['improved_roi_area_px']),
        row['explicit_v2_final_area_px'] == int(prior['improved_final_area_px']),
        row['explicit_v2_candidate_count'] == int(prior['improved_candidate_count']),
        str(row['explicit_v2_selected_space_id'] or '') == prior['improved_selected_space_id'],
    ))
    row['prior_vertical_metrics_reproduced'] = all((
        row['vertical_roi_area_px'] == int(prior['vertical_roi_area_px']),
        row['vertical_final_area_px'] == int(prior['vertical_final_area_px']),
        row['vertical_candidate_count'] == int(prior['vertical_candidate_count']),
        str(row['vertical_selected_space_id'] or '') == prior['vertical_selected_space_id'],
    ))
    for mode, old_mode, column in (
        ('explicit_v2', 'front_edge_parallel_v2', 'prior_v2_masks_pixel_exact'),
        ('explicit_vertical', 'vertical', 'prior_vertical_masks_pixel_exact'),
    ):
        old_masks = reference_folder / old_mode / 'storage_masks.npz'
        new_masks = folder / mode / 'storage_masks.npz'
        row[column] = (_same_arrays(old_masks, new_masks) if old_masks.exists() and new_masks.exists()
                       else 'no_geometry_candidate' if not old_masks.exists() and not new_masks.exists()
                       else False)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f'output directory exists: {args.output_dir}')
    if not REFERENCE.is_dir():
        parser.error(f'previous v2 comparison is unavailable: {REFERENCE}')
    args.output_dir.mkdir(parents=True)
    with (REFERENCE / 'comparison.csv').open(newline='') as f:
        prior = {(r['condition'], r['scene_id'], r['view_id']): r for r in csv.DictReader(f)}
    rows = []
    for case in DEFAULT_CASES:
        row = replay(case, args.output_dir, prior)
        rows.append(row)
        print(case, row['default_vs_explicit_v2_pixel_exact'],
              row['prior_v2_metrics_reproduced'], row['prior_vertical_metrics_reproduced'],
              flush=True)
    fields = sorted(set().union(*(row.keys() for row in rows)))
    with (args.output_dir / 'verification.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary = {'cases': len(rows),
               'default_explicit_pixel_exact': sum(r['default_vs_explicit_v2_pixel_exact'] for r in rows),
               'previous_v2_metrics_reproduced': sum(r['prior_v2_metrics_reproduced'] for r in rows),
               'previous_vertical_metrics_reproduced': sum(r['prior_vertical_metrics_reproduced'] for r in rows),
               'previous_v2_masks_pixel_exact': sum(r['prior_v2_masks_pixel_exact'] is True for r in rows),
               'previous_vertical_masks_pixel_exact': sum(r['prior_vertical_masks_pixel_exact'] is True for r in rows),
               'perception_only_cases': sum(r['prior_v2_masks_pixel_exact'] == 'no_geometry_candidate' for r in rows),
               'all_default_provenance_v2': all(r['default_profile_mode'] == 'front_edge_parallel_v2' for r in rows),
               'all_vertical_provenance_vertical': all(r['vertical_profile_mode'] == 'vertical' for r in rows),
               'hardware_used': False, 'sam_inference_used': False}
    (args.output_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
    if not all((summary['default_explicit_pixel_exact'] == 12,
                summary['previous_v2_metrics_reproduced'] == 12,
                summary['previous_vertical_metrics_reproduced'] == 12,
                summary['all_default_provenance_v2'],
                summary['all_vertical_provenance_vertical'])):
        raise AssertionError(summary)


if __name__ == '__main__':
    main()
