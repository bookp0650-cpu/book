"""Saved-file analysis only. No project imports, hardware or service calls.

Run with the project's Python: python -B analysis/.../analyze.py
CSV empty cells mean not recorded, NOT zero. Outputs stay beside this script.
"""
import ast
import csv
import difflib
import hashlib
import json
import math
import os
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
PILOT = ROOT / 'captures/thesis/manip_100test_75mm_pilot_linear_D_20261216'
CODE = ROOT / 'captures/thesis/manip_100test/script/formal75'
PRE = ROOT / 'analysis/retrieval_backlash_linear_D_20261216/source_before'
BACKUP = ROOT / 'captures/thesis/manip_100test_75mm_formal_20261216_backups/discontinued_20261216_014510'
OLD90 = ROOT / 'captures/thesis/manip_100test/backups/partial_reset_061_066_20261209_211111'

def read(p):
    return json.loads(p.read_text())

def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def save(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')

def csvsave(name, rows):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def delta(a, b):
    return (datetime.fromisoformat(a) - datetime.fromisoformat(b)).total_seconds() if a and b else None

conditions = read(PILOT / 'experiment_conditions.json')
source_paths = [ROOT / s for s in conditions['conditions']['source_sha256']]
source_paths += [ROOT / 'Retrieval_integration_from_capture_roop.py']
source_paths += list(PRE.rglob('*.py'))
source_paths += list((BACKUP / 'source_snapshot').rglob('*.py'))
source_paths += [OLD90 / 'snapshot/Dynamixel_win_pro_hand_book/HandBook_Retrieval.py']
protected = sorted(set(p for p in [*PILOT.rglob('*'), *source_paths] if p.is_file()))
before = {str(p.relative_to(ROOT)): dict(size=p.stat().st_size, sha256=digest(p)) for p in protected}
save('input_manifest.json', before)
source_checks = {s: dict(expected=h, actual=digest(ROOT / s), match=digest(ROOT / s) == h)
                 for s, h in conditions['conditions']['source_sha256'].items()}

rows, sample_rows, timeline, gaps, read_durations, poll_durations = [], [], [], [], [], []
for result_path in sorted((PILOT / 'trials').glob('*/result.json')):
    trial = read(result_path)
    for attempt in trial['attempts']:
        r, d = attempt['row'], attempt['details']
        o = d['gripper_opening']['evidence']
        b = o['backlash']
        stages = d['execution_stages']
        insert_stage = next((s['at'] for s in stages if s['stage'] == 'inserting'), None)
        archived = Path(r['capture_path'])
        raw = Path(r['original_capture_path'])
        assert read(archived / 'gripper_opening.json') == o == read(raw / 'gripper_opening.json')
        correction = read(archived / 'tracking/reprojection_y_correction.json')
        tracking = read(archived / 'tracking/tracking_summary.json')
        post_capture = tracking.get('post_reaching_capture', {}).get('capture_timestamp')
        pose = b.get('tcp_pose_before_opening_mm_rad')
        ins = d['insert_diagnostics']
        j1s = [abs(s['currents_A'][0]) for s in ins['joint_samples']]
        max_j1 = max(j1s) if j1s else None
        assert max_j1 == ins['max_abs_currents_A'][0]
        gap = delta(insert_stage, o['completed_at'])
        gaps.append(gap)
        row = dict(trial_id=r['trial_id'], attempt_id=r['attempt_id'], book_title=r['book_title'],
            theta_deg_left_negative=b['theta_deg'], raw_pca_roll_deg=b['raw_pca_roll_deg'],
            recognized_relative_roll_deg=b['recognized_book_roll_deg'],
            actual_tcp_pose_before_opening_mm_rad=json.dumps(pose),
            actual_tcp_roll_deg=math.degrees(pose[3]) if pose else None,
            actual_relative_tcp_roll_deg=b['actual_relative_roll_deg'],
            requested_width_mm=o['requested_width_mm'], calibrated_width_mm=o['calibrated_width_mm'],
            effective_backlash_counts=b['effective_backlash_counts'],
            position_before_command=o['position_before_command'], goal_position_sent=o['target_position'],
            opening_completed_position=o['final_position'], target_minus_completed_counts=o['target_position']-o['final_position'],
            command_called_at=o['command_called_at'], command_returned_at=o['command_returned_at'],
            opening_completed_at=o['completed_at'], opening_duration_s=o['opening_time_s'],
            last_position_sample_started_at=o['samples'][-1]['at'],
            opening_completed_velocity_raw=o['final_velocity'], opening_status=o['status'],
            opening_command_count=o['command_count'], tracking_final_capture_at=post_capture,
            y_correction_start_at=None, y_correction_end_at=None,
            y_start_gripper_position=None, y_end_gripper_position=None,
            commanded_y_correction_mm=r['commanded_delta_y_mm'], actual_tcp_y_delta_mm=r['actual_delta_y_mm'],
            tcp_pose_before_y_mm_rad=json.dumps(correction.get('pose_before_mm_rad')),
            tcp_pose_after_y_mm_rad=json.dumps(correction.get('pose_after_mm_rad')),
            y_motion_duration_s=r['correction_motion_time_s'],
            preinsert_gripper_position=None, preinsert_gripper_velocity=None,
            actual_insertion_started_at=None, inserting_stage_recorded_at=insert_stage,
            opening_to_inserting_stage_s=gap, opening_to_actual_insertion_s=None,
            postopening_motor_delta_counts=None, torque_enable_readback=None, goal_position_readback=None,
            max_abs_J1_A=max_j1, current_threshold_detected=r['current_threshold_detected'],
            attempt_program_status=r['program_status'], failure_reason=r['failure_reason'],
            entered_retry_reason=(d.get('retry_capture_return') or {}).get('retry_reason'),
            retried_after_this_attempt=(r['attempt_id'] < len(trial['attempts'])),
            final_task_manual_success=trial['result']['manual_success'],
            grasp_position_after_new_closing_command=(d.get('grasp_result') or {}).get('position'),
            source_result=str(result_path.relative_to(ROOT)), source_opening=str((archived/'gripper_opening.json').relative_to(ROOT)))
        rows.append(row)
        timeline.append(dict(trial_id=r['trial_id'], attempt_id=r['attempt_id'],
            execution_stages=stages, insert_events=ins.get('events'),
            opening_command_called_at=o['command_called_at'], opening_completed_at=o['completed_at'],
            final_tracking_capture_at=post_capture, inserting_stage_at=insert_stage,
            physical_insertion_timestamp_available=False))
        for i, s in enumerate(o['samples']):
            sample_rows.append(dict(trial_id=r['trial_id'], attempt_id=r['attempt_id'],
                at=s['at'], elapsed_from_command_s=s['elapsed_s'], read_completed_elapsed_s=s['read_completed_elapsed_s'],
                position=s['position'], velocity_raw=s['velocity'], goal_position=o['target_position'],
                stable_samples=s['stable_samples'], attempt_status=r['program_status']))
            read_durations.append(s['read_completed_elapsed_s'] - s['elapsed_s'])
            if i:
                poll_durations.append(s['elapsed_s'] - o['samples'][i-1]['elapsed_s'])
csvsave('all_attempts.csv', rows)
csvsave('opening_samples.csv', sample_rows)
save('timeline.json', timeline)

comparisons = {}
for name in ['experiment_hand.py', 'experiment_opening.py', 'retrieval_100test_worker.py']:
    old, new = (PRE / name).read_text(), (CODE / name).read_text()
    (OUT / (name + '.diff.txt')).write_text(''.join(difflib.unified_diff(old.splitlines(True), new.splitlines(True), fromfile=str(PRE/name), tofile=str(CODE/name))))
    if name == 'experiment_opening.py':
        anchor = '        _returned(dxl.write_position'
        comparisons['opening_from_goal_write_to_return_identical'] = old[old.index(anchor):] == new[new.index(anchor):]
    if name == 'experiment_hand.py':
        def fn(s, n):
            return ast.dump(next(x for x in ast.parse(s).body if isinstance(x, ast.FunctionDef) and x.name == n), include_attributes=False)
        comparisons['grasp_ast_identical_before_after_D'] = fn(old, 'grasp') == fn(new, 'grasp')
        saved = BACKUP / 'source_snapshot' / (CODE/name).relative_to(ROOT)
        comparisons['preD_hand_equals_discontinued_snapshot'] = digest(PRE/name) == digest(saved)
    if name == 'experiment_opening.py':
        saved = BACKUP / 'source_snapshot' / (CODE/name).relative_to(ROOT)
        comparisons['preD_opening_equals_discontinued_snapshot'] = digest(PRE/name) == digest(saved)
oldkey = 'Dynamixel_win_pro_hand_book/HandBook_Retrieval.py'
comparisons['old90_hand_snapshot_matches_backup_manifest'] = digest(OLD90/'snapshot'/oldkey) == read(OLD90/'backup_manifest.json')['files'][oldkey]['sha256']
frozen75 = read(BACKUP/'experiment/experiment_conditions.json')['conditions']['source_sha256']
comparisons['preD_snapshot_matches_formal_frozen_hash'] = {
    str((CODE/n).relative_to(ROOT)): digest(BACKUP/'source_snapshot'/(CODE/n).relative_to(ROOT)) == frozen75[str((CODE/n).relative_to(ROOT))]
    for n in ['experiment_hand.py','experiment_opening.py','retrieval_100test_worker.py']}
save('source_comparison.json', comparisons)
save('frozen_source_verification.json', source_checks)

# Plots deliberately leave the unobserved post-opening interval blank.
os.environ.setdefault('MPLCONFIGDIR', '/tmp/gripper_holding_diagnosis_mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
(OUT/'graphs').mkdir(exist_ok=True)
fig, axes = plt.subplots(3, 3, figsize=(14, 9), constrained_layout=True)
for ax, r in zip(axes.flat, rows):
    ss = [s for s in sample_rows if (s['trial_id'],s['attempt_id']) == (r['trial_id'],r['attempt_id'])]
    ts = [s['elapsed_from_command_s'] - r['opening_duration_s'] for s in ss]
    color = 'tab:green' if r['attempt_program_status'] == 'success' else 'tab:red'
    ax.plot(ts, [s['position'] for s in ss], '.-', color=color, label='Saved encoder samples')
    ax.hlines(r['goal_position_sent'], min(ts), 0, color='black', linestyle=':', label='Sent goal')
    ax.axvline(0, color='grey', linestyle='--')
    ax.axvspan(0, r['opening_to_inserting_stage_s'], color='grey', alpha=.12)
    ax.axvline(r['opening_to_inserting_stage_s'], color='tab:blue', linestyle=':')
    ax.text(.98,.08,'No encoder samples\nafter completion',ha='right', transform=ax.transAxes, fontsize=8)
    ax.set_title(f"{r['trial_id']} A{r['attempt_id']} / tilt {r['theta_deg_left_negative']:.2f} deg")
    ax.set_xlabel('Seconds relative to opening completion'); ax.set_ylabel('Motor encoder counts')
fig.suptitle('Opening encoder records; blue line = inserting stage BEFORE SDK motion call')
fig.savefig(OUT/'graphs/opening_position_and_missing_interval.png', dpi=180)
plt.close(fig)
fig, axes = plt.subplots(3, 3, figsize=(14, 9), constrained_layout=True)
for ax, r in zip(axes.flat, rows):
    ss = [s for s in sample_rows if (s['trial_id'],s['attempt_id']) == (r['trial_id'],r['attempt_id'])]
    ax.plot([s['elapsed_from_command_s'] for s in ss],[s['velocity_raw'] for s in ss],'.-')
    ax.axhline(20,color='grey',linestyle=':');ax.axhline(-20,color='grey',linestyle=':')
    ax.set_title(f"{r['trial_id']} A{r['attempt_id']}");ax.set_xlabel('Seconds from goal command');ax.set_ylabel('Present Velocity raw counts')
fig.savefig(OUT/'graphs/opening_velocity.png',dpi=180);plt.close(fig)

after = {str(p.relative_to(ROOT)): dict(size=p.stat().st_size, sha256=digest(p)) for p in protected}
changed = [p for p in before if before[p] != after[p]]
pilot_paths_after = {p for p in PILOT.rglob('*') if p.is_file()}
new_pilot = [str(p.relative_to(ROOT)) for p in pilot_paths_after-set(protected)]
save('verification.json', dict(at=datetime.now().astimezone().isoformat(),
    source_files_checked=len(source_checks), frozen_sources_all_match=all(x['match'] for x in source_checks.values()),
    protected_file_count=len(before), protected_bytes=sum(v['size'] for v in before.values()),
    changed_protected_files=changed, added_pilot_files=new_pilot,
    tasks=len(list((PILOT/'trials').glob('*/result.json'))), attempts=len(rows),
    all_openings_completed=all(r['opening_status']=='completed' for r in rows),
    all_opening_goal_arrival_errors_zero=all(r['target_minus_completed_counts']==0 for r in rows),
    all_opening_final_velocities_zero=all(r['opening_completed_velocity_raw']==0 for r in rows),
    all_single_opening_commands=all(r['opening_command_count']==1 for r in rows),
    opening_to_inserting_stage_s=dict(min=min(gaps),max=max(gaps),mean=sum(gaps)/len(gaps)),
    saved_opening_poll_spacing_s=dict(min=min(poll_durations),max=max(poll_durations),mean=sum(poll_durations)/len(poll_durations)),
    saved_position_velocity_read_and_checks_s=dict(min=min(read_durations),max=max(read_durations),mean=sum(read_durations)/len(read_durations)),
    postopening_encoder_samples_available=False,
    actual_insertion_start_timestamp_available=False))
assert not changed and not new_pilot
assert all(x['match'] for x in source_checks.values())
print(json.dumps(read(OUT/'verification.json'), ensure_ascii=False, indent=2))
