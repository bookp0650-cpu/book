#!/usr/bin/env python3
"""Read saved results; run only AST-isolated numeric target selectors.

No production modules, robot/camera interfaces, inference, or RANSAC are run.
All outputs are confined to this script's directory. Original data are hashed.
"""
from __future__ import annotations

import ast
from collections import Counter
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
from zoneinfo import ZoneInfo

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
SRC = ROOT / 'detection/pro_handbook/sam_py_demo'
ROC = ROOT / 'captures/thesis/ROC/ret'
MANIP = ROOT / 'captures/thesis/manip_100test'
RET = ROOT / 'captures/thesis/ret'
FORMAL = RET / 'final_results/20261103/selected_result_ft_expE_ck16_3angle_remove_islands/1~100'
OLD = RET / 'retrieval_results_ft_expE_ck16_per_angle_max_3angle'
NOV = RET / 'reevaluation_sam3_latest_20261130_180905'
INPUTS = {}
REPLAY = []
ISSUES = []
EXAMPLES = []


def relative(p):
    p = Path(p).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def note(p):
    p = Path(p)
    key = relative(p)
    if key not in INPUTS:
        INPUTS[key] = {'sha256': sha(p), 'size': p.stat().st_size}
    return p


def js(p):
    return json.loads(note(p).read_text())


def maybe(p):
    return js(p) if Path(p).is_file() else {}


def arr(p):
    return np.load(note(p), allow_pickle=False)


def csvrows(p):
    with note(p).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def convert(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, Path):
        return relative(v)
    raise TypeError(type(v).__name__)


def dump(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                      default=convert, allow_nan=False) + '\n')


def csvout(name, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: json.dumps(v, ensure_ascii=False, default=convert)
                        if isinstance(v, (list, dict, np.ndarray)) else v
                        for k, v in r.items()})


def pure(path, names, namespace):
    tree = ast.parse(note(path).read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in nodes} == set(names)
    module = ast.Module(body=[ast.ImportFrom(module='__future__',
                        names=[ast.alias(name='annotations')], level=0), *nodes],
                        type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), 'exec'), namespace)


NS = {'np': np}
pure(SRC / 'modules/grip_point.py', ['find_target_point_longitudinal', 'find_target_point'], NS)
pure(SRC / 'modules/pca_vector.py', ['pca_axes_fix_dir'], NS)
SELECT = NS['find_target_point_longitudinal']
PCA = NS['pca_axes_fix_dir']


def longitudinal_fields(d):
    t = d.get('target_longitudinal', {})
    h, selected = t.get('target_height_m'), t.get('selected_height_from_bottom_m')
    return {
        'height_definition': 'PCA_longitudinal_bottom_percentile_0.5',
        'configured_height_mm': None if h is None else h * 1000,
        'configured_height_evidence': 'saved_target_longitudinal.target_height_m' if h is not None else None,
        'selected_height_mm': None if selected is None else selected * 1000,
        'selected_minus_configured_mm': None if h is None or selected is None else (selected - h) * 1000,
        'selected_height_missing_reason': None if selected is not None else 'target_not_recorded',
        'candidate_tolerance_mm': None if t.get('candidate_tolerance_m') is None else t['candidate_tolerance_m'] * 1000,
        'used_tolerance_mm': None if t.get('used_tolerance_m') is None else t['used_tolerance_m'] * 1000,
        'fallback_method': t.get('fallback_method'),
        'height_fallback_used': t.get('fallback_method') != 'primary_band' if t else None,
        'fallback_tolerances_mm_from_current_code': [5, 8],
        'nearest_max_distance_mm_from_current_code': 12,
        'candidate_count': t.get('candidate_count'),
        'book_tilt_camera_xy_deg': t.get('book_tilt_camera_xy_deg'),
        'raw_pca_roll_deg': None if d.get('roll_rad') is None else float(np.degrees(d['roll_rad'])),
        'target_camera_m': d.get('point_3d'),
        'target_uv': d.get('target_uv'),
        'bottom_percentile': t.get('bottom_percentile'),
    }


def read_ply(p):
    lines = note(p).read_text().splitlines()
    return np.atleast_2d(np.loadtxt(lines[lines.index('end_header') + 1:], usecols=(0, 1, 2)))


def projection(pts, I):
    return np.column_stack((pts[:, 0] / pts[:, 2] * I['fx'] + I['ppx'],
                            pts[:, 1] / pts[:, 2] * I['fy'] + I['ppy']))


def restore_points(shot):
    """Preserve saved RANSAC membership and order; undo only PLY rounding."""
    I = js(shot / 'camera_intrinsics.json')
    rounded = read_ply(shot / 'pointcloud_sent_to_pca.ply')
    uv = np.rint(projection(rounded, I)).astype(int)
    assert np.all((uv[:, 0] >= 0) & (uv[:, 0] < I['width']))
    assert np.all((uv[:, 1] >= 0) & (uv[:, 1] < I['height']))
    assert len(np.unique(uv, axis=0)) == len(uv)
    depth = arr(shot / 'refine_only_median_depth_filter_depth_masked.npy')
    z = depth[uv[:, 1], uv[:, 0]].astype(float) * I['depth_scale']
    assert np.all(z > 0)
    pts = np.column_stack(((uv[:, 0] - I['ppx']) / I['fx'] * z,
                           (uv[:, 1] - I['ppy']) / I['fy'] * z, z))
    error = float(np.max(np.abs(pts - rounded)))
    assert error <= 0.000000501, error
    return pts, uv, I, error


def robot_rotation(capture_pose, matrix):
    return Rotation.from_euler('xyz', capture_pose[3:]).as_matrix() @ np.asarray(matrix)[:3, :3]


def verify_base_point(capture_pose, matrix, camera_point, saved_base):
    Rt = Rotation.from_euler('xyz', capture_pose[3:]).as_matrix()
    matrix = np.asarray(matrix)
    computed = (Rt @ (matrix[:3, :3] @ np.asarray(camera_point) + matrix[:3, 3])) * 1000 + np.asarray(capture_pose[:3])
    err = float(np.max(np.abs(computed - np.asarray(saved_base))))
    assert err < 1e-7, err
    return err


def replay(dataset, trial, attempt, pts, uv, I, source, saved=None,
           Rbase=None, base_saved=None, side='right', adjusted_roll_deg=None,
           representation='exact_saved_arrays', ply_error=None):
    _, pc1, _ = PCA(pts)
    result = {h: SELECT(pts, pc1, target_height_m=h / 1000) for h in [75, 90]}
    r = {'dataset': dataset, 'trial_id': trial, 'attempt_id': attempt,
         'source_pointcloud': relative(source), 'point_count': len(pts),
         'input_representation': representation, 'max_ply_restoration_error_m': ply_error,
         'saved_target_reproduced': None, 'saved_height_reproduced': None}
    if saved:
        t = saved['target_longitudinal']
        rr = result[int(round(t['target_height_m'] * 1000))]
        r['saved_target_reproduced'] = bool(np.max(np.abs(rr['target_m'] - t['target_xyz_m'])) < 1e-12)
        r['saved_height_reproduced'] = bool(abs(rr['selected_height_from_bottom_m'] - t['selected_height_from_bottom_m']) < 1e-12)
        assert r['saved_target_reproduced'] and r['saved_height_reproduced']
        assert rr['candidate_count'] == t['candidate_count']
        assert rr['fallback_method'] == t['fallback_method']
    for h, rr in result.items():
        r[f'ok_{h}'] = rr['ok']
        r[f'reason_{h}'] = rr['reason']
        r[f'fallback_{h}'] = rr.get('fallback_method')
        r[f'used_tolerance_{h}_mm'] = None if rr.get('used_tolerance_m') is None else rr['used_tolerance_m'] * 1000
        r[f'height_{h}_mm'] = None if rr.get('selected_height_from_bottom_m') is None else rr['selected_height_from_bottom_m'] * 1000
        r[f'point_{h}_camera_m'] = rr.get('target_m')
        r[f'uv_{h}'] = uv[rr['target_index']].tolist() if rr['ok'] else None
    if all(rr['ok'] for rr in result.values()):
        a, b = result[75], result[90]
        delta = (b['target_m'] - a['target_m']) * 1000
        duv = uv[b['target_index']] - uv[a['target_index']]
        r.update(delta_camera_mm=delta, delta_camera_norm_mm=float(np.linalg.norm(delta)),
                 delta_uv_px=duv, delta_uv_norm_px=float(np.linalg.norm(duv)),
                 delta_longitudinal_mm=(b['selected_height_from_bottom_m'] - a['selected_height_from_bottom_m']) * 1000,
                 book_tilt_camera_xy_deg=float(np.degrees(np.arctan2(a['book_up_vector'][0], a['book_up_vector'][1]))))
        if Rbase is not None:
            delta_base = Rbase @ delta
            r['delta_base_mm'] = delta_base
            if base_saved is not None:
                refh = int(round(saved['target_longitudinal']['target_height_m'] * 1000))
                base75 = np.asarray(base_saved) + Rbase @ ((a['target_m'] - result[refh]['target_m']) * 1000)
                base90 = base75 + delta_base
                r['base_point_75_mm'] = base75
                r['base_point_90_mm'] = base90
                # Current move_to_target_xyz_and_roll, fixed orientation and same side.
                def calib(y):
                    if side != 'right':
                        return np.zeros(2)
                    x = 7e-5 * y*y + 0.0691*y + 18.852
                    yy = 0.0056*y + 0.4879
                    if -300 <= y <= -200:
                        yy += -1.5 * (1 - ((y + 250) / 50)**2)
                    return np.array([x, yy])
                dd = delta_base.copy()
                dd[:2] += calib(base90[1]) - calib(base75[1])
                r['delta_reaching_current_code_mm'] = dd
                r['delta_reaching_rpy_rad'] = [0, 0, 0]
                r['adjusted_roll_deg_fixed'] = adjusted_roll_deg
    REPLAY.append(r)
    if dataset == 'manip_current' and trial in ['001', '066', '098'] and attempt == '1' and saved:
        EXAMPLES.append((r.copy(), relative(Path(source).parent / 'after_init_rgb.png')))
    return result


def stats(rows):
    d = {'row_count': len(rows), 'configured_height_mm_counts': dict(Counter(str(r.get('configured_height_mm')) for r in rows)),
         'fallback_counts': dict(Counter(str(r.get('fallback_method')) for r in rows)),
         'selected_height_count': sum(r.get('selected_height_mm') is not None for r in rows),
         'selected_height_missing_count': sum(r.get('selected_height_mm') is None for r in rows)}
    for key in ['selected_height_mm', 'selected_minus_configured_mm', 'book_tilt_camera_xy_deg', 'selected_longitudinal_height_mm_aux']:
        values = [r[key] for r in rows if r.get(key) is not None]
        if values:
            d[key] = {'n': len(values), 'min': min(values), 'max': max(values),
                      'mean': float(np.mean(values)), 'median': float(np.median(values))}
    return d


def main():
    roc_rows = []
    for row in csvrows(ROC / 'results/trials.csv'):
        trial = row['trial_id']
        dp = Path(row['downstream_result_path']) if row['downstream_result_path'] else ROC / 'captures' / trial / 'downstream_result.json'
        mp = Path(row['trial_metadata_path']) if row['trial_metadata_path'] else ROC / 'captures' / trial / 'trial_metadata.json'
        d, meta = js(dp), js(mp)
        t = d['target_longitudinal']
        shot = Path(d['returned_shot_dir'])
        record = {'dataset': 'ROC_final_100', 'trial_id': trial, 'book_id': row['book_id'],
                  'book_title': None, 'book_title_missing_reason': 'ROC ordinal book_id has no saved title/ISBN mapping',
                  'task_success': row['success'], 'success_source': relative(ROC / 'results/trials.csv'),
                  'recognition_success': d.get('success'), 'timestamp': row['timestamp'],
                  'result_json': relative(dp), 'result_resolution': 'CSV_reference' if row['downstream_result_path'] else 'root_saved_result_CSV_reference_missing',
                  'metadata_task_success': meta.get('task_success'),
                  'metadata_task_result_recorded': meta.get('task_result_recorded'),
                  'actual_iou': float(row['actual_iou']), 'error_type': row['error_type'],
                  **longitudinal_fields(d)}
        if trial == '0007':
            ISSUES.append({'trial': 'ROC_0007', 'issue': 'Final CSV labels false; saved root metadata is incomplete and CSV result paths are empty. Height is independently available in root downstream_result.json; do not treat as recognition failure.'})
        roc_rows.append(record)
        pts, uv, I, pe = restore_points(shot)
        pd = maybe(dp.parent / 'position_diagnostics.json')
        he = pd.get('hand_eye', {})
        rot = robot_rotation(he['capture_tcp_pose'], he['handeye_matrix_used']) if he else None
        grasp = meta.get('calculated_grasp_position') or {}
        if he:
            record['base_transform_reproduction_max_error_mm'] = verify_base_point(
                he['capture_tcp_pose'], he['handeye_matrix_used'], d['point_3d'], grasp['robot_mm'])
        replay('ROC_final_100', trial, '', pts, uv, I, shot / 'pointcloud_sent_to_pca.ply', d,
               rot, grasp.get('robot_mm'), adjusted_roll_deg=grasp.get('roll_deg'),
               representation='saved_PLY_membership_exact_saved_depth', ply_error=pe)
    csvout('roc_final_100_heights.csv', roc_rows)
    assert len(roc_rows) == 100

    results = csvrows(MANIP / 'results.csv')
    final_map = {r['trial_id']: r for r in results}
    mrows = []
    he = js(ROOT / 'xarm7/handeye_pairs/handeye_T_tcp_cam_20261026_233751.json')['T_cam_tcp']
    for row in csvrows(MANIP / 'attempts.csv'):
        shot = Path(row['capture_path'])
        d = maybe(shot / 'offline_recognition_result.json')
        r = {'dataset': 'manip_current', 'trial_id': row['trial_id'], 'attempt_id': row['attempt_id'],
             'book_id': row['book_id'], 'book_title': row['book_title'],
             'timestamp': row['timestamp'], 'program_status': row['program_status'],
             'final_trial_manual_success': final_map[row['trial_id']]['manual_success'],
             'is_final_attempt': (shot.parent == Path(final_map[row['trial_id']]['capture_path'])
                                  and int(row['attempt_id']) == int(final_map[row['trial_id']]['attempt'])),
             'recognition_success': bool(d), 'result_json': relative(shot / 'offline_recognition_result.json') if d else None,
             'capture_path': relative(shot), 'failure_reason': row['failure_reason'],
             **longitudinal_fields(d)}
        if not d:
            r.update(configured_height_mm=90.0,
                     configured_height_evidence='worker.py:762 explicit call; restart history and matching worker snapshot; no saved target measurement',
                     selected_height_missing_reason='width_estimation_failed_before_target_selection',
                     candidate_tolerance_mm=3.0)
            mrows.append(r)
            continue
        mrows.append(r)
        pts, uv, I, pe = restore_points(shot)
        reaching = maybe(shot / 'experiment_tcp_reaching.json')
        target = maybe(shot / 'experiment_tcp_target.json')
        capture_pose = reaching.get('approach_pose_before_motion')
        rot = robot_rotation(capture_pose, he) if capture_pose else None
        if capture_pose:
            r['base_transform_reproduction_max_error_mm'] = verify_base_point(
                capture_pose, he, d['point_3d'], target['xyz_mm'])
        replay('manip_current', row['trial_id'], row['attempt_id'], pts, uv, I,
               shot / 'pointcloud_sent_to_pca.ply', d, rot, target.get('xyz_mm'),
               target.get('side', 'right'), target.get('adjusted_roll_deg'),
               'saved_PLY_membership_exact_saved_depth', pe)
    csvout('manip_all_111_attempt_heights.csv', mrows)
    mfinal = [r for r in mrows if r['is_final_attempt']]
    csvout('manip_final_100_heights.csv', mfinal)
    assert len(mrows) == 111 and len(mfinal) == 100

    archives = []
    for p in sorted(MANIP.rglob('offline_recognition_result.json')):
        if p.is_relative_to(MANIP / 'trials'):
            continue
        d = js(p)
        archives.append({'dataset': 'manip_archived_not_current_denominator', 'path': relative(p),
                         'query': d.get('query'), **longitudinal_fields(d)})
    csvout('manip_archived_recognition_results.csv', archives)

    # The original experiment.json predates the 061 restart: document drift,
    # then verify the height in both the original and restart snapshots.
    experiment = js(MANIP / 'experiment.json')
    history = js(MANIP / 'script/experiment_history_20261209_211111_restart_061.json')
    worker = MANIP / 'script/retrieval_100test_worker.py'
    original_worker = MANIP / 'backups/test_run_20261209_152105/script/retrieval_100test_worker.py'
    restart_worker = MANIP / 'backups/partial_reset_061_066_20261209_211111/snapshot/captures/thesis/manip_100test/script/retrieval_100test_worker.py'
    for p in [worker, original_worker, restart_worker]:
        note(p)
        assert 'target_height_m=0.09' in p.read_text()
    assert sha(original_worker) == experiment['worker_sha256']
    assert sha(restart_worker) == sha(worker)
    dump('worker_snapshot_provenance.json', {
        'experiment_worker_sha256': experiment['worker_sha256'],
        'current_worker_sha256': sha(worker),
        'experiment_metadata_matches_current_worker': sha(worker) == experiment['worker_sha256'],
        'matching_original_snapshot': relative(original_worker),
        'matching_current_snapshot': relative(restart_worker),
        'restart_history': relative(MANIP / 'script/experiment_history_20261209_211111_restart_061.json'),
        'restart_effective_from_trial': history['effective_from_trial'],
        'both_snapshots_explicit_target_height_m': 0.09})

    evalsets = {}
    original_records = {}
    for label, base in [('recognition_original_20261017', OLD), ('recognition_reevaluation_20261130', NOV)]:
        rows = []
        for row in csvrows(base / 'results.csv'):
            case = Path(row['case_artifacts_dir'])
            saved = js(case / 'result.json')
            shot = Path(saved['source_case_log_dir'])
            pts, uv = arr(shot / 'final_points_xyz_m.npy'), arr(shot / 'final_points_uv.npy')
            I = js(shot / 'camera_params.json')
            target = np.array(saved['grasp_point'])
            old = NS['find_target_point'](pts)
            assert old['ok'] and np.max(np.abs(target - old['target_m'])) < 1e-12
            _, pc1, _ = PCA(pts)
            b = pc1.astype(float) / np.linalg.norm(pc1.astype(float))
            if b[1] < 0:
                b = -b
            s = (pts - pts.mean(axis=0)) @ b
            bottom = float(np.percentile(s, 0.5))
            chosen = float(target[1] - pts[:, 1].min()) * 1000
            long_height = float((target - pts.mean(axis=0)) @ b - bottom) * 1000
            r = {'dataset': label, 'trial_id': row['case_id'], 'book_title': row['target_title'],
                 'height_definition': 'camera_Y_minus_min_Y', 'configured_height_mm': 100.0,
                 'configured_height_evidence': 'legacy_find_target_point default, reproduced from saved exact point arrays',
                 'selected_height_mm': chosen, 'selected_minus_configured_mm': chosen - 100,
                 'selected_longitudinal_height_mm_aux': long_height,
                 'aux_longitudinal_definition': 'current_PCA_axis_and_bottom_percentile_0.5_diagnostic_only',
                 'candidate_tolerance_mm': 3.0, 'used_tolerance_mm': 3.0,
                 'candidate_count': old['num_candidates'], 'fallback_method': 'none_in_legacy_selector',
                 'height_fallback_used': False, 'book_tilt_camera_xy_deg': float(np.degrees(np.arctan2(b[0], b[1]))),
                 'raw_pca_roll_deg': float(np.degrees(float(saved['book_angle']))),
                 'recognition_success': row['recognition_success'], 'task_success': None,
                 'task_success_missing_reason': 'recognition_only_no_live_retrieval',
                 'target_camera_m': target, 'target_uv': uv[np.argmin(np.linalg.norm(pts - target, axis=1))],
                 'saved_point_reproduced': True, 'iou': row['iou'], 'iou_threshold': row['iou_threshold'],
                 'source': relative(case / 'result.json'), 'pointcloud': relative(shot / 'final_points_xyz_m.npy')}
            rows.append(r)
            replay(label, row['case_id'], '', pts, uv, I, shot / 'final_points_xyz_m.npy')
        evalsets[label] = rows
        csvout(label + '_heights.csv', rows)
        if base == OLD:
            original_records = {r['trial_id']: r for r in rows}

    formalrows = []
    for row in csvrows(FORMAL / 'results.csv'):
        case = FORMAL / row['case_id']
        refine, result = js(case / 'refinement_info.json'), js(case / 'result.json')
        r = dict(original_records[row['case_id']])
        r.update(dataset='recognition_formal_remove_islands_100', iou=row['after_iou'],
                 iou_threshold=row['iou_threshold'], recognition_success=row['recognition_success_after'],
                 source=relative(case / 'refinement_info.json'))
        if refine['final_recognition_regenerated']:
            r.update(target_camera_m=refine['target_point_after_m'], target_uv=refine['target_pixel_after'],
                     configured_height_evidence='export_remove_islands_refined.py:236 legacy default y_offset_m=0.1; post-cleanup cloud not saved',
                     selected_height_mm=None, selected_minus_configured_mm=None,
                     selected_longitudinal_height_mm_aux=None, book_tilt_camera_xy_deg=None,
                     raw_pca_roll_deg=None, candidate_count=None, pointcloud=None,
                     saved_point_reproduced=None,
                     selected_height_missing_reason='13 postprocess-replayed cases did not save the new PCA cloud/bottom; geometry_result.json is inherited pre-cleanup')
        else:
            r['selected_height_missing_reason'] = None
        formalrows.append(r)
    csvout('recognition_formal_remove_islands_100_heights.csv', formalrows)

    inventory = []
    for p in sorted(RET.glob('*/results.csv')):
        rr = csvrows(p)
        inventory.append({'results_csv': relative(p), 'rows': len(rr),
                          'columns': list(rr[0]) if rr else [],
                          'scope': 'primary_audited' if p.parent in [OLD, NOV] else 'other_saved_evaluation_not_substituted_for_formal_baseline'})
    csvout('ret_result_directory_inventory.csv', inventory)

    summaries = {'created_at_jst': datetime.now(ZoneInfo('Asia/Tokyo')).isoformat(),
                 'ROC_final_100': stats(roc_rows), 'manip_current_all_attempts': stats(mrows),
                 'manip_current_final_100': stats(mfinal), 'manip_archives': stats(archives),
                 'recognition_formal_remove_islands_100': stats(formalrows),
                 **{k: stats(v) for k, v in evalsets.items()}, 'issues': ISSUES}
    for label in dict.fromkeys(r['dataset'] for r in REPLAY):
        rows = [r for r in REPLAY if r['dataset'] == label]
        s = {'row_count': len(rows), 'both_heights_ok': sum(r['ok_75'] and r['ok_90'] for r in rows),
             '75_fallback_counts': dict(Counter(str(r.get('fallback_75')) for r in rows)),
             '90_fallback_counts': dict(Counter(str(r.get('fallback_90')) for r in rows)),
             'saved_target_verified_count': sum(r['saved_target_reproduced'] is True for r in rows),
             'base_delta_count': sum(r.get('delta_base_mm') is not None for r in rows)}
        for key in ['delta_camera_norm_mm', 'delta_longitudinal_mm', 'delta_uv_norm_px']:
            vs = [r[key] for r in rows if key in r]
            if vs:
                s[key] = {'min': min(vs), 'max': max(vs), 'mean': float(np.mean(vs)), 'median': float(np.median(vs))}
        summaries.setdefault('offline_75_vs_90', {})[label] = s
    csvout('offline_same_cloud_75_vs_90.csv', REPLAY)
    dump('offline_example_inputs.json', EXAMPLES)
    dump('summary.json', summaries)
    dump('issues.json', ISSUES)
    dump('input_manifest_before.json', INPUTS)
    changes = {p: {'before': v['sha256'], 'after': sha(ROOT / p)}
               for p, v in INPUTS.items() if sha(ROOT / p) != v['sha256']}
    source_before = json.loads((OUT / 'protected_sources_before.json').read_text())
    source_changes = {p: {'before': h, 'after': sha(ROOT / p)} for p, h in source_before.items() if sha(ROOT / p) != h}
    dump('integrity_verification.json', {'inputs_checked': len(INPUTS), 'changed_inputs': changes,
                                        'protected_sources_checked': len(source_before), 'changed_sources': source_changes,
                                        'robot_camera_inference_ransac_executed': False,
                                        'numeric_function_execution': 'AST extracted PCA and two selectors only',
                                        'output_directory': str(OUT)})
    assert not changes and not source_changes
    print(json.dumps(summaries, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
