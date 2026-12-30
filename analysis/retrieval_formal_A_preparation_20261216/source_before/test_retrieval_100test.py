"""Offline regression harness: no integration imports and no hardware SDKs."""
import ast
import contextlib
import csv
from datetime import datetime
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.dont_write_bytecode = True
SCRIPT = Path(__file__).resolve().parent
ROOT = SCRIPT.parents[4]
sys.path.insert(0, str(SCRIPT))
import experiment_runtime as rt
import retry_capture
import retrieval_100test as entry
SOURCE = SCRIPT / 'retrieval_100test_worker.py'
BEFORE = ROOT / 'Retrieval_integration_from_capture_roop.py'
spec = importlib.util.spec_from_file_location('old_experiment_logs', ROOT / 'retrieval_experiment_logging.py')
logs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(logs)
import numpy as np
from scipy.spatial.transform import Rotation

def functions(source):
    tree = ast.parse(source)
    wanted = {'_require_float', '_optional_float', '_sample_tcp_for_experiment',
              '_plan_tcp_reprojection_y_correction', 'main_sequence'}
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    nodes += [n for n in tree.body if isinstance(n, ast.Assign) and any(
        isinstance(t, ast.Name) and (t.id.startswith('REPROJECTION_') or t.id in (
            'MAX_CURRENT_INSERT_ATTEMPTS', 'EMPTY_GRASP_POSITION_MIN', 'EMPTY_GRASP_POSITION_MAX'))
        for t in n.targets)]
    future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
    return compile(ast.fix_missing_locations(ast.Module(body=[future] + nodes, type_ignores=[])), str(SOURCE), 'exec')


BOOKS = [{'book_name': f'book-{i + 1}', 'ISBN_number': f'id-{i + 1}', 'bookshelf_ID': 'shelf', 'book_width': 25.} for i in range(20)]
NEW = functions(SOURCE.read_text())
OLD = functions(BEFORE.read_text())


class Clock:
    def __init__(self): self.value = 0.
    def perf_counter(self): return self.value
    def sleep(self, delta): self.value += delta


class Regression(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='book_experiment_mock_')
        self.root = Path(self.temp.name)
        self.out = self.root / 'formal_mock_only'
        self.addCleanup(self.temp.cleanup)

    def rows(self, root=None):
        with ((root or self.out) / 'results.csv').open(newline='', encoding='utf-8') as f:
            return list(csv.DictReader(f))

    def run_sequence(self, code=NEW, scenario='success', automatic=True, gap=2.5, *, output=None, fatal_monitor=False, answers=None, reasons=None, review=True,
                     gaps=None, current_attempts=(), empty_attempts=(), tracker_start=None, post_capture=None, opening_fn=None,
                     recognition_tilts=None):
        clock = Clock()
        poses = [np.array([100., 200., 300., -3.121040, .001007, 3.140004])]
        motions = []
        attempts = []
        state = dict(attempt=0, active_path=None, safe_label=None, retreated=False)
        callbacks = []
        retry_move_indices = []
        recognitions = []
        captures_dir = self.root / ('new_captures' if code is NEW else 'old_captures')
        captures_dir.mkdir(exist_ok=True)
        calibration = self.root / 'calibration.json'
        matrix = np.eye(4)
        matrix[:3, :3] = [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]
        calibration.write_text(json.dumps({'matrix': matrix.tolist()}))
        monitor = SimpleNamespace(on_abnormal=None, auto_stop=False,
            is_abnormal=lambda: scenario == 'insert_monitor_abnormal' or (state['retreated'] and scenario.endswith('retry_monitor_abnormal')),
            get_status=lambda: (None, 0, 0) if scenario == 'insert_monitor_unready' or (state['retreated'] and scenario.endswith('retry_monitor_unready')) else ((4, 0, 0) if scenario == 'insert_monitor_stopped' else (0, 0, 0)))

        class Legacy(logs._RetrievalAttemptLog):
            def finish(self, *args, **kwargs):
                self.finished = True
        class Attempt(rt.TrialLog):
            def __init__(self, *args):
                super().__init__(*args)
                attempts.append(self)
            def finish(self, **kwargs):
                callbacks.append(('finish', kwargs.get('background', False)))
                super().finish(**kwargs)

        class Arm:
            def emergency_stop(self): callbacks.append(('emergency_stop',))
            def get_tcp_pose(self, **kwargs):
                clock.sleep(.25)
                if scenario == 'drift' and state['safe_label'] == 'tcp_reprojection_y_correction':
                    poses[0][1] += .4
                if scenario == 'tcp_logging_failure' and state['safe_label'] == 'tcp_reprojection_y_correction':
                    raise OSError('mock TCP logging read failure')
                return poses[0].copy()
            def _moveL(self, target, **kwargs):
                if state['safe_label'] == 'retry_capture_return':
                    retry_move_indices.append(len(motions))
                motions.append(('moveL', tuple(target), tuple(sorted(kwargs.items()))))
                if state['safe_label'] == 'retry_capture_return':
                    clock.sleep(.8)
                    if scenario.endswith('retry_return_sdk_error'): return 7
                    if scenario.endswith('retry_return_exception'): raise RuntimeError('mock return failure')
                if state['safe_label'] == 'tcp_reprojection_y_correction':
                    clock.sleep(6.)
                    if scenario == 'motion_failure':
                        poses[0][1] += .3
                        raise RuntimeError('mock partial correction')
                    if scenario == 'motion_return_error':
                        return 7
                if state['safe_label'] == 'correction_limit_retreat':
                    if scenario == 'correction_retreat_communication': raise OSError('mock retreat communication failure')
                    if scenario == 'correction_retreat_sdk_error': return 7
                    if scenario == 'correction_retreat_false': return False
                poses[0] = np.array(target, dtype=float)
                if state['safe_label'] == 'empty_grasp_retry':
                    state['retreated'] = True
                    callbacks.append(('original_retreat_completed',))
                if state['safe_label'] == 'correction_limit_retreat':
                    state['retreated'] = True
                    callbacks.append(('preinsert_retreat_completed',))
                    if scenario == 'correction_retreat_mismatch': poses[0][0] += 10.
                if state['safe_label'] == 'retry_capture_return':
                    if scenario.endswith('retry_return_position_mismatch'): poses[0][0] += 10.
                    if scenario.endswith('retry_return_orientation_mismatch'): poses[0][3] += .05
                    if scenario.endswith('retry_return_nonfinite'): poses[0][0] = np.nan
                    callbacks.append(('capture_return_command_finished',))
                return 0
            def move_to_target_xyz_and_roll(self, **kwargs):
                motions.append(('reach', tuple(kwargs['p_robot_mm']), kwargs['d_roll_rad'], kwargs['side']))
                clock.sleep(3.)
                before_pose = poses[0].copy()
                poses[0][:3] = kwargs['p_robot_mm']
                poses[0][3] += kwargs['d_roll_rad']
                if scenario.startswith('correction'):
                    poses[0][0] += 200.  # Shelf is ahead of the capture X.
                if scenario == 'reaching_failure': raise RuntimeError('mock reaching failure')
                if kwargs.get('diagnostic_callback'):
                    kwargs['diagnostic_callback']({'commanded_tcp_pose': poses[0].tolist(),
                        'approach_pose_before_motion': before_pose.tolist(), 'approach_side': kwargs['side'],
                        'approach_sdk_return': 0,
                        'actual_tcp_pose_after_motion': poses[0].tolist()})
            def moveL_to_insert_right_with_current_monitor(self, **kwargs):
                motions.append(('insert_right',))
                path = Path(kwargs['log_dir']) / 'joint_current_log_mock.csv'
                path.write_text('event,j1_A\ncompleted,0.4\n')
                current = state['attempt'] in current_attempts or scenario == 'current_exhausted' or (scenario.startswith('current_retry') and state['attempt'] == 1)
                retreat_pose = list(kwargs['retry_capture_pose'])
                retreat_pose[1] = kwargs['retry_capture_y_mm']
                if current:
                    callbacks.append(('original_stop',))
                    motions.append(('original_current_retreat', tuple(retreat_pose)))
                    poses[0] = np.array(retreat_pose)
                    state['retreated'] = True
                    callbacks.append(('original_retreat_completed',))
                return {'ok': not current, 'reason': 'current_threshold' if current else 'completed',
                        'retry_target_pose': retreat_pose} 
            def moveL_post_grasp_right(self): motions.append(('post_grasp_right',))
            def moveL_to_insert_left(self): motions.append(('insert_left',))
            def moveL_post_grasp_left(self): motions.append(('post_grasp_left',))
        arm = Arm()

        def safe_motion(action, monitor, where):
            state['safe_label'] = where
            callbacks.append(('safe_motion', where))
            try:
                if where == 'retry_capture_return' and scenario.endswith('retry_return_skipped'):
                    return
                if where == 'correction_limit_retreat' and scenario == 'correction_retreat_skipped':
                    return
                if scenario == 'safe_stop' and where == 'tcp_reprojection_y_correction':
                    monitor.on_abnormal('mock monitor stop')
                    if fatal_monitor:
                        os._exit(9)  # mock process only, after archiver handoff
                    return
                try:
                    result = action()
                except Exception as error:
                    monitor.on_abnormal(str(error))
                    return
                if result == 7:
                    monitor.on_abnormal('mock API error')
                return result
            finally:
                state['safe_label'] = None

        def recognize(**kwargs):
            callbacks.append(('recognize',))
            recognitions.append({'pose': poses[0].copy(), 'shot_dir': str(kwargs.get('shot_dir')),
                                 'target_height_m': kwargs.get('target_height_m')})
            state['attempt'] += 1
            clock.sleep(7.)
            folder = Path(kwargs.get('shot_dir', captures_dir / f"old-{state['attempt']}"))
            folder.mkdir(parents=True, exist_ok=False)
            state['active_path'] = folder
            for filename, data in [('after_init_rgb.png', f'RGB-{state["attempt"]}'.encode()), ('selected_mask_refined.png', b'MASK'),
                                   ('after_init_depth.npy', f'DEPTH-{state["attempt"]}'.encode()), ('camera_params.json', b'{"fx": 600}')]:
                (folder / filename).write_bytes(data)
            metadata = {'capture_request_id': kwargs.get('capture_request_id'),
                        'rgbd_acquired_at': datetime.now().astimezone().isoformat(),
                        'rgb_frame_number': state['attempt'], 'rgb_frame_timestamp_ms': state['attempt'] * 1000.,
                        'depth_frame_number': state['attempt'], 'depth_frame_timestamp_ms': state['attempt'] * 1000.}
            if scenario.endswith('retry_stale_metadata') and state['attempt'] > 1:
                metadata['capture_request_id'] = 'old-request'
            (folder / 'realsense_capture_metadata.json').write_text(json.dumps(metadata))
            if scenario == 'recognition_exception':
                raise RuntimeError('mock recognition failed after saving RGB-D')
            if scenario == 'correction_recognition_failed' and state['attempt'] > 1:
                raise RuntimeError('mock fresh recognition failed')
            roll = None if scenario == 'recognition_none' else np.radians(90.)
            if recognition_tilts is not None:
                theta = recognition_tilts[state['attempt']-1]
                raw = 90.+theta if theta >= 0 else -90.+theta
                return np.radians(raw), np.array([.1, .2, .3]), 25., folder
            if scenario.startswith(('current_', 'empty_')):
                roll = np.radians(92 + state['attempt'])
                return roll, np.array([.1, .24 + state['attempt'] * .01, .3]), 25. + state['attempt'], folder
            if scenario.startswith('correction'):
                return roll, np.array([.1, .24 + state['attempt'] * .01, .3]), 25. + state['attempt'], folder
            return roll, np.array([.1, .2, .3]), 25., folder

        class Tracker:
            def __init__(self, shot_dir):
                self.shot_dir = Path(shot_dir)
                self._thread = SimpleNamespace(is_alive=lambda: scenario == 'tracking_thread_alive')
            def start(self):
                clock.sleep(2.)
                (self.shot_dir / 'tracking').mkdir()
                if tracker_start is not None:
                    tracker_start()
                if scenario == 'tracking_start_failure': raise RuntimeError('mock tracking startup failure')
                return self
            def stop(self):
                callbacks.append(('tracker_stop',))
                clock.sleep(5.)
                (self.shot_dir / 'tracking' / 'tracking_summary.json').write_text('{"writer_finished": true}')
                if scenario == 'tracking_stop_failure': raise RuntimeError('mock tracker stop failure')
                if scenario == 'tracking_invalid': return {'reference_measurement': {'error': 'mock LOST'}}
                measured_gap = gaps[state['attempt'] - 1] if gaps is not None else gap
                return {'status': 'LOST' if scenario == 'correction_tracking_lost' else 'TRACKING', 'reference_measurement': {
                    'measurement_type': 'tcp_reprojection_to_tracked_book_parallel_gap',
                    'tcp_projection': {'valid': scenario != 'projection_invalid'},
                    'mean_absolute_perpendicular_distance_mm': abs(measured_gap),
                    'signed_mean_perpendicular_distance_mm': measured_gap,
                    'signed_mean_perpendicular_distance_px': measured_gap * 3.,
                }}

        def grasp(*args):
            callbacks.append(('hand_close',))
            if scenario == 'correction_hand_communication': raise OSError('mock hand communication failure')
            empty = state['attempt'] in empty_attempts or scenario == 'empty_exhausted' or (scenario.startswith('empty_retry') and state['attempt'] == 1)
            return {'position': 3500 if empty else 2000}
        def open_width(*args, **kwargs):
            callbacks.append(('opening_command',))
            if opening_fn is not None:
                opening_result = opening_fn(*args, **kwargs)
            else:
                clock.sleep(4.)
                opening_result = {'success': True, 'status': 'completed'}
            callbacks.append(('opening_complete',))
            return opening_result
        hand = SimpleNamespace(open_until_width=open_width, grasp=grasp, open_until_full=lambda *args: None,
                               GRIPPER_ID=1)
        motor = Mock()
        def legacy_log(**kwargs):
            callbacks.append(('legacy', kwargs['result']))
            if kwargs['shot_dir']:
                with (Path(kwargs['shot_dir']) / 'legacy_mock_result.jsonl').open('a') as f:
                    f.write(json.dumps({'result': kwargs['result']}) + '\n')
        manual_answers = iter(answers if answers is not None else ['Y'] * 10)
        manual_reasons = iter(reasons if reasons is not None else [''] * 10)
        def input_fn(prompt):
            callbacks.append(('input', prompt))
            if 'STOP' in prompt: return 'STOP'
            if '再配架' in prompt:
                clock.sleep(500.)
                return ''
            if '[Y/N]' in prompt:
                clock.sleep(1000.)
                answer = next(manual_answers)
                if isinstance(answer, BaseException): raise answer
                return answer
            if '失敗理由' in prompt: return next(manual_reasons)
            if scenario == 'operator_skip' and '【挿入前確認】' in prompt:
                raise EOFError('mock insertion input EOF')
            if '【補正前確認】' in prompt:
                clock.sleep(100.)
                if scenario == 'operator_skip': raise EOFError('mock EOF')
                # Distinguish the fresh pre-command sample from the planning pose.
                if scenario == 'manual_drift': poses[0][1] += .4
            else:
                clock.sleep(200.)
            return ''
        session = rt.Session(self.out, input_fn=input_fn,
                             stopped_check=lambda: callbacks.append(('verified_stopped',)),
                             stop_fn=arm.emergency_stop)
        session.register_master(BOOKS, 4)
        session.load()
        session.current_book_index = session.cursor['book_index']
        rt.configure(session)
        ns = dict(np=np, math=math, json=json, Path=Path, Rotation=Rotation,
                  datetime=datetime, time=clock, traceback=SimpleNamespace(print_exc=lambda: None),
                  sys=sys, signal=signal, os=SimpleNamespace(
                      environ={'BOOK_AUTO_Y_CORRECTION': '1'} if automatic else {},
                      getpid=lambda: 12345, kill=lambda *args: callbacks.append(('kill',))),
                  _RetrievalAttemptLog=Attempt if code is NEW else Legacy, RETRIEVAL_CAPTURES_DIR=captures_dir,
                  _EXPERIMENT=session,
                  HANDEYE_JSON_PATH=calibration, HANDEYE_KEY_FOR_TCP_FROM_CAMERA='matrix',
                  run_capture_and_pca_sam3_refined_sam2_width=recognize,
                  ReachingBookTracker=Tracker, safe_motion=safe_motion,
                  return_to_initial_capture=retry_capture.return_to_initial_capture,
                  retreat_before_insertion=retry_capture.retreat_before_insertion,
                  CorrectionLimitExceeded=retry_capture.CorrectionLimitExceeded,
                  capture_post_correction_rgb=post_capture or (lambda *a,**k: {'success':True}),
                  HandBook_retrieval=hand, print_camera_debug_info=lambda *args: None,
                  cam_mm_to_robot_mm=lambda arm, point: point.copy(),
                  write_log=legacy_log, input=input_fn,
                  Bool=lambda: SimpleNamespace(data=None), rclpy=SimpleNamespace(spin_once=lambda *args, **kwargs: None))
        exec(code, ns)
        planner = ns['_plan_tcp_reprojection_y_correction']
        def timed_plan(*args):
            clock.sleep(.75)
            return planner(*args)
        ns['_plan_tcp_reprojection_y_correction'] = timed_plan
        shelf = SimpleNamespace(resolve_shelf_id=lambda _: ('right', 100., 0.), received=True)
        node = SimpleNamespace(get_logger=lambda: SimpleNamespace(info=lambda *args: None))
        with contextlib.redirect_stdout(output or io.StringIO()), patch.object(rt, 'time', clock), patch.object(retry_capture, 'time', clock):
            result = None
            try:
                result = ns['main_sequence']({}, BOOKS[session.current_book_index]['book_name'], 'code', 'shelf', 0., 25., None,
                                             node, arm, None, shelf, monitor, Mock(),
                                             [100., 200., 300., -3.121040, .001007, 3.140004], motor)
                if code is NEW and review and session.pending and not session.halted:
                    entry.review_pending(session, probe=lambda: callbacks.append(('verified_stopped',)))
            except rt.ExperimentPending:
                callbacks.append(('outcome_pending',))  # New administrative outcome; never simulate a decision.
        return dict(motions=motions, attempts=attempts, callbacks=callbacks, result=result, session=session,
                    retry_move_indices=retry_move_indices, recognitions=recognitions)

    def compare(self, scenario, **kwargs):
        old = self.run_sequence(OLD, scenario, **kwargs)
        new = self.run_sequence(NEW, scenario, **kwargs)
        self.assertEqual(old['motions'], [m for i, m in enumerate(new['motions']) if i not in new['retry_move_indices']], scenario)
        self.assertEqual(old['result'], new['result'], scenario)
        self.assertEqual([x for x in old['callbacks'] if x[0] in ('legacy', 'kill')],
                         [x for x in new['callbacks'] if x[0] in ('legacy', 'kill')], scenario)
        return new

    def attempt_rows(self):
        with (self.out / 'attempts.csv').open(newline='', encoding='utf-8') as stream:
            return list(csv.DictReader(stream))

    def fresh(self, input_fn=None):
        session = rt.Session(self.out,
            input_fn=input_fn or (lambda p: 'Y' if '[Y/N]' in p else ''),
            stopped_check=lambda: None)
        session.register_master(BOOKS, 4)
        session.load()
        rt.configure(session)
        return session

    def dummy(self, session, attempt=1, status='success', actual=None):
        session.current_book_index = session.cursor['book_index']
        rt.configure(session)
        log = rt.TrialLog(BOOKS[min(session.current_book_index, 19)]['book_name'], attempt,
                          self.root / 'dummy_original')
        log.shot_dir.mkdir(parents=True)
        (log.shot_dir / 'rgb.bin').write_bytes(b'RGB-D mock only')
        if status == 'success': log.row['retrieval_status'] = 'success'
        else: log.fail(status, f'mock {status}')
        if actual is not None:
            log.row['commanded_delta_y_mm'] = 2.5
            log.before_pose([1., 200., 3., 0., 0., 0.])
            log.after_pose([1., 200. + actual, 3., 0., 0., 0.])
            log.row['correction_status'] = 'completed'
        log.end_motion()
        return log

    def test_success_timings_and_entire_attempt_copy(self):
        result = self.compare('success')
        row, = self.attempt_rows()
        self.assertEqual(list(row), rt.ATTEMPT_FIELDS)
        self.assertEqual(float(row['recognition_time_s']), 7.)
        self.assertEqual(float(row['tracking_time_s']), 14.25)
        self.assertEqual(float(row['correction_calculation_time_s']), 1.)
        self.assertEqual(float(row['tracking_to_correction_time_s']), 15.25)
        self.assertEqual(float(row['correction_motion_time_s']), 6.)
        # No insertion wait; manual Y/N (1000 s) and restoration Enter (500 s) are excluded.
        self.assertEqual(float(row['retrieval_total_time_s']), 32.)
        original, copied = Path(row['original_capture_path']), Path(row['capture_path'])
        self.assertEqual(copied.name, '1')
        for file in original.rglob('*'):
            if file.is_file(): self.assertEqual(file.read_bytes(), (copied / file.relative_to(original)).read_bytes())
        correction = json.loads((copied / 'tracking/reprojection_y_correction.json').read_text())
        self.assertEqual(correction['pose_after_mm_rad'][1] - correction['pose_before_mm_rad'][1], 2.5)
        self.assertEqual(len(correction['pose_before_mm_rad']), 6)
        self.assertTrue((copied / 'joint_current_log_mock.csv').exists())
        self.assertTrue((copied / 'experiment_grasp_result.json').exists())
        final, = self.rows()
        self.assertEqual(final['attempt_count'], '1')
        self.assertEqual(final['book_index'], '1')
        self.assertEqual(final['book_id'], 'id-1')
        self.assertEqual(final['repetition'], '1')
        self.assertEqual(final['manual_success'], '1')
        self.assertEqual(float(final['retrieval_total_time_s']), 32.)
        self.assertTrue((Path(final['capture_path']) / 'result.json').exists())
        result['attempts'][0].finish()
        self.assertEqual(len(self.rows()), 1)

    def test_auto_correction_even_without_environment_flag(self):
        result = self.run_sequence(automatic=False)
        prompts = [event[1] for event in result['callbacks'] if event[0] == 'input']
        self.assertFalse(any('【補正前確認】' in p for p in prompts))
        self.assertEqual(sum('【挿入前確認】' in p for p in prompts), 0)

    def test_actual_uses_tcp_samples_and_deviation_is_command_minus_actual(self):
        self.compare('drift')
        row, = self.attempt_rows()
        self.assertEqual(float(row['commanded_delta_y_mm']), 2.5)
        self.assertAlmostEqual(float(row['actual_delta_y_mm']), 2.1)
        self.assertAlmostEqual(float(row['correction_deviation_mm']), .4)

    def test_negative_correction_absolute_value(self):
        self.compare('success', gap=-2.5)
        row, = self.attempt_rows()
        self.assertEqual(float(row['actual_delta_y_mm']), -2.5)
        self.assertEqual(float(row['abs_actual_delta_y_mm']), 2.5)

    def test_tiny_correction_is_separate_and_missing_actual_is_empty(self):
        self.compare('success', gap=.099)
        row, = self.attempt_rows()
        self.assertEqual(row['correction_status'], 'skipped_below_threshold')
        self.assertEqual(row['actual_delta_y_mm'], '')
        self.assertEqual(row['correction_motion_time_s'], '')
        self.assertNotEqual(row['commanded_delta_y_mm'], '')

    def test_minimum_boundary_moves(self):
        self.compare('success', gap=.1)
        self.assertEqual(self.attempt_rows()[0]['correction_status'], 'completed')

    def test_maximum_boundary_retries(self):
        self.run_sequence(scenario='correction', gap=10., answers=['N'])
        self.assertEqual(len(self.attempt_rows()), 4)
        self.assertTrue(all(row['correction_status'] == 'correction_limit_exceeded' for row in self.attempt_rows()))

    def test_limit_rejection_is_recorded_without_moving(self):
        result = self.run_sequence(scenario='correction', gap=10.01, answers=['N'])
        self.assertNotIn(('insert_right',), result['motions'])
        for row in self.attempt_rows():
            self.assertEqual(row['correction_status'], 'correction_limit_exceeded')
            self.assertEqual(float(row['commanded_delta_y_mm']), 10.01)
            for key in ('actual_delta_y_mm', 'correction_motion_time_s'):
                self.assertEqual(row[key], '')
            for key in ('correction_calculation_time_s', 'tracking_to_correction_time_s'):
                self.assertGreater(float(row[key]), 0.)

    def test_recognition_failure_keeps_partial_rgbd(self):
        self.compare('recognition_exception', answers=['N'])
        row, = self.attempt_rows()
        self.assertEqual(row['program_status'], 'recognition_failed')
        self.assertEqual(row['recognition_time_s'], '')
        self.assertTrue((Path(row['capture_path']) / 'after_init_rgb.png').exists())

    def test_recognition_none(self):
        self.compare('recognition_none', answers=['N'])
        self.assertEqual(self.attempt_rows()[0]['program_status'], 'recognition_failed')

    def test_tracking_start_failure(self):
        self.compare('tracking_start_failure', answers=['N'])
        row, = self.attempt_rows()
        self.assertEqual(row['correction_status'], 'tracking_failed')
        self.assertEqual(row['tracking_time_s'], '')

    def test_tracking_stop_failure(self):
        self.compare('tracking_stop_failure', answers=['N'])
        self.assertEqual(self.attempt_rows()[0]['tracking_time_s'], '')

    def test_invalid_tracking(self):
        self.compare('tracking_invalid', answers=['N'])
        row, = self.attempt_rows()
        self.assertEqual(row['tracking_time_s'], '14.25')
        self.assertEqual(row['correction_calculation_time_s'], '')
        self.assertEqual(row['correction_status'], 'tracking_failed')

    def test_invalid_projection(self):
        self.compare('projection_invalid', answers=['N'])
        self.assertEqual(self.attempt_rows()[0]['correction_status'], 'calculation_failed')

    def test_partial_motion_keeps_actual_and_incomplete_time_empty(self):
        self.compare('motion_failure', answers=['N'])
        row, = self.attempt_rows()
        self.assertEqual(row['correction_status'], 'failed')
        self.assertAlmostEqual(float(row['actual_delta_y_mm']), .3)
        self.assertEqual(row['correction_motion_time_s'], '')

    def test_safe_stop_keeps_internal_and_manual_results_separate(self):
        result = self.run_sequence(scenario='safe_stop', answers=['N'])
        self.assertNotIn(('insert_right',), result['motions'])
        self.assertFalse((self.out / 'results.csv').exists())
        self.assertEqual(len(result['session'].pending), 1)
        row, = self.attempt_rows()
        self.assertEqual(row['program_status'], 'safe_stop')
        self.assertIn(('outcome_pending',), result['callbacks'])

    def test_two_attempt_current_retry_same_experiment_one_manual_question(self):
        result = self.compare('current_retry')
        rows = self.attempt_rows()
        self.assertEqual([r['trial_id'] for r in rows], ['001', '001'])
        self.assertEqual([r['attempt_id'] for r in rows], ['1', '2'])
        self.assertEqual([r['book_id'] for r in rows], ['id-1', 'id-1'])
        self.assertEqual([r['program_status'] for r in rows], ['current_threshold', 'success'])
        self.assertEqual([Path(r['capture_path']).name for r in rows], ['1', '2'])
        final, = self.rows()
        self.assertEqual(final['attempt_count'], '2')
        self.assertEqual(final['retry_count'], '1')
        events = result['callbacks']
        manual = [i for i, e in enumerate(events) if e[0] == 'input' and '[Y/N]' in e[1]]
        recognizes = [i for i, e in enumerate(events) if e[0] == 'recognize']
        self.assertEqual(len(manual), 1)
        self.assertGreater(manual[0], recognizes[1])
        self.assertTrue(all((Path(r['capture_path']) / 'joint_current_log_mock.csv').exists() for r in rows))

    def test_empty_retry_same_experiment(self):
        self.compare('empty_retry')
        self.assertEqual([r['program_status'] for r in self.attempt_rows()], ['empty_grasp', 'success'])
        self.assertEqual(len(self.rows()), 1)
        self.assertEqual(json.loads((self.out / 'summary.json').read_text())['empty_grasp_detection_count'], 1)

    def test_current_limit_keeps_four_attempts_one_manual(self):
        result = self.compare('current_exhausted', answers=['N'])
        self.assertEqual(len(self.attempt_rows()), 4)
        self.assertEqual(len(self.rows()), 1)
        self.assertEqual(self.rows()[0]['attempt_count'], '4')
        self.assertEqual(sum(e[0] == 'input' and '[Y/N]' in e[1] for e in result['callbacks']), 1)

    def test_empty_limit_keeps_four_attempts_one_manual(self):
        result = self.compare('empty_exhausted', answers=['N'])
        self.assertEqual(len(self.attempt_rows()), 4)
        self.assertEqual(self.rows()[0]['retry_count'], '3')
        self.assertEqual(sum(e[0] == 'input' and '[Y/N]' in e[1] for e in result['callbacks']), 1)

    def test_invalid_yn_never_counts_as_a_decision(self):
        result = self.run_sequence(answers=['', 'yes', 'x', 'y'])
        self.assertEqual(sum(e[0] == 'input' and '[Y/N]' in e[1] for e in result['callbacks']), 4)
        self.assertEqual(len(self.rows()), 1)

    def test_manual_n_overrides_program_success(self):
        self.compare('success', answers=['N'], reasons=['drop'])
        row, = self.rows()
        self.assertEqual(row['program_status'], 'success')
        self.assertEqual(row['manual_success'], '0')
        summary = json.loads((self.out / 'summary.json').read_text())
        self.assertEqual(summary['success_rate'], 0.)
        self.assertEqual(summary['failure_reason_counts'], {'drop': 1})

    def test_restore_question_is_after_result_and_attempt_commit(self):
        observed = []
        def input_fn(prompt):
            if '[Y/N]' in prompt:
                observed.append(('manual', len(self.attempt_rows()), len(self.rows()) if (self.out / 'results.csv').exists() else 0))
                return 'Y'
            if '再配架' in prompt:
                observed.append(('restore', len(self.attempt_rows()), len(self.rows())))
                return ''
            return ''
        session = self.fresh(input_fn)
        with contextlib.redirect_stdout(io.StringIO()): self.dummy(session).finish()
        self.assertEqual(observed, [('manual', 1, 0), ('restore', 1, 1)])
        session.load()
        self.assertIsNone(session.needs_restoration)

    def test_100_experiments_fixed20x5_with_retries_and_two_statistics_sets(self):
        manual = []
        restored = []
        def input_fn(prompt):
            if '[Y/N]' in prompt:
                manual.append(True)
                return 'Y'
            if '再配架' in prompt:
                restored.append(True)
                return ''
            return ''
        session = self.fresh(input_fn)
        with contextlib.redirect_stdout(io.StringIO()):
            for i in range(100):
                if i % 10 == 0:
                    self.dummy(session, 1, 'current_threshold', actual=1.).finish(retry=True)
                    self.dummy(session, 2, 'empty_grasp', actual=2.).finish(retry=True)
                    final = self.dummy(session, 3, actual=3.)
                else:
                    final = self.dummy(session, 1, actual=4.)
                if i == 99:
                    with self.assertRaises(rt.ExperimentComplete): final.finish()
                else:
                    final.finish()
            with self.assertRaises(rt.ExperimentComplete): self.dummy(session)
        results, attempts = self.rows(), self.attempt_rows()
        self.assertEqual(len(results), 100)
        self.assertEqual(len(attempts), 120)
        self.assertEqual(len(manual), 100)
        self.assertEqual(len(restored), 99)
        self.assertEqual([int(r['book_index']) for r in results], [i // 5 + 1 for i in range(100)])
        self.assertEqual([int(r['repetition']) for r in results], [i % 5 + 1 for i in range(100)])
        self.assertEqual([r['book_id'] for r in results], [f'id-{i // 5 + 1}' for i in range(100)])
        for row in results:
            group = Path(row['capture_path'])
            self.assertTrue((group / 'result.json').exists())
            self.assertEqual(len([d for d in group.iterdir() if d.is_dir() and d.name.isdigit()]), int(row['attempt_count']))
        summary = json.loads((self.out / 'summary.json').read_text())
        self.assertEqual(summary['total_attempt_count'], 120)
        self.assertEqual(summary['total_retry_count'], 20)
        self.assertEqual(summary['first_attempt_success_count'], 90)
        self.assertEqual(summary['after_retry_success_count'], 10)
        self.assertEqual(summary['current_threshold_detection_count'], 10)
        self.assertEqual(summary['empty_grasp_detection_count'], 10)
        self.assertEqual(summary['all_attempts']['row_count'], 120)
        self.assertEqual(summary['final_attempts']['row_count'], 100)
        self.assertNotEqual(summary['all_attempts']['mean_abs_actual_delta_y_mm'], summary['final_attempts']['mean_abs_actual_delta_y_mm'])
        output = io.StringIO()
        with contextlib.redirect_stdout(output): rt.print_summary(summary)
        self.assertIn('100冊中100冊成功', output.getvalue())
        self.assertIn('計120試行', output.getvalue())
        self.assertIn('総リトライ回数：20回', output.getvalue())
        with (self.out / 'book_summary.csv').open(encoding='utf-8', newline='') as stream:
            per_book = list(csv.DictReader(stream))
        self.assertEqual(len(per_book), 20)
        self.assertEqual([int(r['completed_trials']) for r in per_book], [5] * 20)
        self.assertEqual(sum(int(r['total_attempt_count']) for r in per_book), 120)
        self.assertEqual(sum(int(r['total_retry_count']) for r in per_book), 20)
        self.assertEqual(sum(int(r['final_attempts_row_count']) for r in per_book), 100)

    def test_eof_before_yn_stays_unconfirmed_and_new_motion_is_blocked(self):
        with self.assertRaises(rt.ExperimentHalt): self.run_sequence(answers=[EOFError()])
        session = rt.Session(self.out)
        session.load()
        self.assertEqual(len(session.rows), 0)
        self.assertEqual(len(session.attempt_rows), 1)
        self.assertIsNone(session.pending[0]['result'])
        with self.assertRaises(RuntimeError): session.preflight()

    def test_interrupted_retry_does_not_advance_experiment_or_replay(self):
        session = self.fresh()
        with contextlib.redirect_stdout(io.StringIO()):
            first = self.dummy(session, 1, 'current_threshold')
            first.finish(retry=True)
        self.assertFalse((self.out / 'results.csv').exists())
        new = rt.Session(self.out)
        new.load()
        self.assertEqual(new.pending[0]['trial_id'], '001')
        self.assertEqual(new.pending[0]['book_index'], 1)
        self.assertEqual(len(new.pending[0]['attempts']), 1)
        with self.assertRaises(RuntimeError): new.preflight()
        # Explicit stopped review finalizes only the observed experiment.
        new.input_fn = Mock(side_effect=['STOP', 'N', '', ''])
        probe = Mock()
        with contextlib.redirect_stdout(io.StringIO()): entry.review_pending(new, probe=probe)
        self.assertEqual(len(self.rows()), 1)
        self.assertEqual(len(self.attempt_rows()), 1)
        self.assertEqual(new.cursor['book_index'], 0)
        self.assertFalse(new.pending)

    def test_pending_review_records_same_id_without_any_motion_replay(self):
        with self.assertRaises(rt.ExperimentHalt): self.run_sequence(answers=[EOFError()])
        session = rt.Session(self.out, input_fn=Mock(side_effect=['STOP', 'N', 'wrong_book', '']))
        session.load()
        with contextlib.redirect_stdout(io.StringIO()): entry.review_pending(session, probe=Mock())
        self.assertEqual(self.rows()[0]['trial_id'], '001')
        self.assertEqual(self.rows()[0]['manual_success'], '0')
        self.assertEqual(len(self.attempt_rows()), 1)
        self.assertEqual(session.cursor['book_index'], 0)  # repetition 2 of book 1 next

    def test_restore_eof_keeps_valid_result_and_blocks_next_experiment(self):
        def answer(prompt):
            if '[Y/N]' in prompt: return 'Y'
            if '再配架' in prompt: raise EOFError()
            return ''
        session = self.fresh(answer)
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(rt.ExperimentHalt): self.dummy(session).finish()
        new = rt.Session(self.out)
        new.load()
        self.assertEqual(len(new.rows), 1)
        self.assertIsNotNone(new.needs_restoration)
        with self.assertRaises(RuntimeError): new.preflight()
        new.input_fn, new.stopped_check = lambda _: '', lambda: None
        with contextlib.redirect_stdout(io.StringIO()): new.confirm_restored(new.needs_restoration)
        self.assertIsNone(new.needs_restoration)
        self.assertEqual(len(self.rows()), 1)

    def test_copy_failure_halts_before_retry_and_recovers_attempt_once(self):
        with patch.object(rt.shutil, 'copytree', side_effect=OSError('mock disk full')):
            with self.assertRaises(rt.ExperimentHalt): self.run_sequence(scenario='current_retry')
        new = rt.Session(self.out)
        new.load()
        self.assertEqual(len(new.pending[0]['attempts']), 1)
        self.assertIsNone(new.pending[0]['result'])
        with contextlib.redirect_stdout(io.StringIO()): new.recover_decisions()
        self.assertEqual(len(new.attempt_rows), 1)
        self.assertEqual(len(new.rows), 0)
        original = Path(new.attempt_rows[0]['capture_path']) / 'after_init_rgb.png'
        first = original.read_bytes()
        with contextlib.redirect_stdout(io.StringIO()): new.recover_decisions()
        self.assertEqual(original.read_bytes(), first)
        self.assertEqual(len(new.attempt_rows), 1)

    def test_correction_log_failure_stops_without_next_physical_attempt(self):
        original = rt.atomic_json
        def faulty(path, value):
            if Path(path).name == 'reprojection_y_correction.json': raise OSError('mock log failure')
            return original(path, value)
        with patch.object(rt, 'atomic_json', side_effect=faulty):
            with self.assertRaises(rt.ExperimentHalt): self.run_sequence(scenario='current_retry')
        session = rt.Session(self.out)
        session.load()
        self.assertEqual(len(session.pending[0]['attempts']), 1)
        self.assertEqual(session.pending[0]['attempts'][0]['row']['correction_status'], 'planned')
        self.assertIsNone(session.pending[0]['result'])

    def test_precommand_tcp_pose_is_durable_even_if_its_source_json_save_fails(self):
        original = rt.atomic_json
        def faulty(path, value):
            if (Path(path).name == 'reprojection_y_correction.json'
                    and value.get('pose_before_mm_rad') is not None):
                raise OSError('mock pre-command log failure')
            return original(path, value)
        with patch.object(rt, 'atomic_json', side_effect=faulty):
            with self.assertRaises(rt.ExperimentHalt): self.run_sequence()
        session = rt.Session(self.out)
        session.load()
        row = session.pending[0]['attempts'][0]['row']
        self.assertEqual(row['tcp_y_before_mm'], 200.)
        self.assertIsNone(row['actual_delta_y_mm'])
        self.assertIsNone(row['correction_motion_time_s'])

    def test_valid_n_survives_optional_reason_input_interruption(self):
        with self.assertRaises(rt.ExperimentHalt): self.run_sequence(answers=['N'], reasons=[])
        session = rt.Session(self.out)
        session.load()
        self.assertEqual(session.pending[0]['result']['manual_success'], 0)
        with contextlib.redirect_stdout(io.StringIO()): session.recover_decisions()
        self.assertEqual(len(session.rows), 1)
        self.assertEqual(session.rows[0]['manual_success'], '0')
        self.assertIsNotNone(session.needs_restoration)

    def test_summary_failure_after_result_csv_append_does_not_duplicate(self):
        session = self.fresh()
        original = rt.atomic_json
        def faulty(path, value):
            if Path(path).name == 'summary.json' and value['completed_trials'] == 1:
                raise OSError('mock summary failure')
            return original(path, value)
        with contextlib.redirect_stdout(io.StringIO()), patch.object(rt, 'atomic_json', side_effect=faulty):
            with self.assertRaises(rt.ExperimentHalt): self.dummy(session).finish()
        new = rt.Session(self.out)
        with contextlib.redirect_stdout(io.StringIO()): new.recover_decisions()
        self.assertEqual(len(new.rows), 1)
        self.assertEqual(len(new.attempt_rows), 1)

    def test_csv_torn_append_is_backed_up_and_recovered_from_valid_decision(self):
        session = self.fresh()
        with contextlib.redirect_stdout(io.StringIO()): self.dummy(session).finish()
        path = self.out / 'results.csv'
        complete = path.read_bytes()
        path.write_bytes(complete[:-5])
        with rt.Session(self.out) as new, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(len(new.rows), 0)
            new.recover_decisions()
            self.assertEqual(len(new.rows), 1)
        self.assertEqual(path.read_bytes(), complete)
        backups = list(self.out.glob('results.csv.torn.*.bak'))
        self.assertEqual(len(backups), 1)
        self.assertEqual(backups[0].read_bytes(), complete[:-5])

    def test_csv_unrelated_corruption_is_not_overwritten(self):
        session = self.fresh()
        with contextlib.redirect_stdout(io.StringIO()): self.dummy(session).finish()
        path = self.out / 'results.csv'
        raw = path.read_bytes() + b'UNRELATED,DATA\n'
        path.write_bytes(raw)
        with self.assertRaises(RuntimeError):
            with rt.Session(self.out): pass
        self.assertEqual(path.read_bytes(), raw)

    def test_stop_verification_reads_only_and_fails_closed(self):
        api = SimpleNamespace(get_is_moving=Mock(return_value=(0, False)), get_state=Mock(return_value=(0, 4)))
        hand = SimpleNamespace(read_velocity=Mock(return_value=0))
        rt.require_stopped(api, hand, 1, 10.)
        api.get_is_moving.return_value = False  # repository SDK's actual return type
        rt.require_stopped(api, hand, 1, 10.)
        api.get_is_moving.return_value = True
        with self.assertRaises(RuntimeError): rt.require_stopped(api, hand, 1, 10.)
        api.get_is_moving.return_value = (0, True)
        with self.assertRaises(RuntimeError): rt.require_stopped(api, hand, 1, 10.)
        api.get_is_moving.return_value = (1, False)
        with self.assertRaises(RuntimeError): rt.require_stopped(api)
        api.get_is_moving.return_value = (0, False)
        hand.read_velocity.return_value = 20.
        with self.assertRaises(RuntimeError): rt.require_stopped(api, hand, 1, 10.)

    def test_lock_excludes_second_session_and_survives_parent_descriptor_close(self):
        with rt.Session(self.out) as session:
            with self.assertRaises(BlockingIOError):
                with rt.Session(self.out): pass
            child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(0.3)'], pass_fds=(session._lock.fileno(),))
        try:
            with self.assertRaises(BlockingIOError):
                with rt.Session(self.out): pass
        finally: child.wait(timeout=5.)
        with rt.Session(self.out): pass

    def test_monitor_thread_log_failure_routes_to_existing_sigint_handler(self):
        events = []
        session = rt.Session(self.out, stop_fn=lambda: events.append('stop'), abort_worker_fn=lambda: events.append('signal'))
        def action():
            try: session.halt('mock monitor writer failure')
            except rt.ExperimentHalt: events.append('halt')
        with contextlib.redirect_stdout(io.StringIO()):
            thread = threading.Thread(target=action)
            thread.start()
            thread.join(timeout=3.)
        self.assertEqual(events, ['stop', 'signal', 'halt'])

    def test_exact_master_length_and_order_are_required(self):
        session = rt.Session(self.out)
        with self.assertRaises(RuntimeError): session.register_master(BOOKS[:19], 4)
        session.register_master(BOOKS, 4)
        with self.assertRaises(RuntimeError): session.register_master(list(reversed(BOOKS)), 4)
        with self.assertRaises(RuntimeError): session.register_master(BOOKS, 5)

    def test_experiment_plan_contains_exact_100_rows_and_is_not_rewritten_on_restart(self):
        books = [dict(book) for book in BOOKS]
        books[0]['book_name'] = '書名, "引用"\n改行'
        session = rt.Session(self.out)
        session.register_master(books, 4)
        path = self.out / 'experiment_plan.csv'
        with path.open(encoding='utf-8', newline='') as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 100)
        self.assertEqual(list(rows[0]), rt.PLAN_FIELDS)
        for i, row in enumerate(rows):
            expected = rt.plan_for(i + 1, books)
            self.assertEqual(row, {k: str(expected[k]) for k in rt.PLAN_FIELDS})
        before = path.read_bytes(), path.stat().st_mtime_ns
        restarted = rt.Session(self.out)
        restarted.load()
        restarted.register_master(books, 4)
        self.assertEqual((path.read_bytes(), path.stat().st_mtime_ns), before)

    def test_changed_experiment_plan_is_rejected_without_overwrite(self):
        session = self.fresh()
        path = self.out / 'experiment_plan.csv'
        corrupted = path.read_bytes() + b'UNRELATED,DATA\n'
        path.write_bytes(corrupted)
        with self.assertRaisesRegex(RuntimeError, 'experiment_plan.csv differs'):
            session.register_master(BOOKS, 4)
        self.assertEqual(path.read_bytes(), corrupted)

    def test_book_summary_has_20_rows_with_missing_measurements_empty_before_experiment(self):
        self.fresh()
        with (self.out / 'book_summary.csv').open(encoding='utf-8', newline='') as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 20)
        self.assertEqual(list(rows[0]), rt.BOOK_SUMMARY_FIELDS)
        for i, row in enumerate(rows, 1):
            self.assertEqual(row['book_index'], str(i))
            self.assertEqual(row['book_id'], f'id-{i}')
            self.assertEqual(row['planned_trials'], '5')
            self.assertEqual(row['completed_trials'], '0')
            self.assertEqual(row['remaining_trials'], '5')
            self.assertEqual(row['success_rate'], '')
            self.assertEqual(row['all_attempts_mean_abs_actual_delta_y_mm'], '')
            self.assertEqual(row['final_attempts_mean_recognition_time_s'], '')

    def test_book_summary_updates_on_retry_and_manual_decision_and_recovers(self):
        session = self.fresh(lambda p: 'N' if '[Y/N]' in p else '')
        def read():
            with (self.out / 'book_summary.csv').open(encoding='utf-8', newline='') as stream:
                return list(csv.DictReader(stream))
        with contextlib.redirect_stdout(io.StringIO()):
            first = self.dummy(session, status='current_threshold', actual=1.)
            first.row['recognition_time_s'] = 2.
            first.finish(retry=True)
            pending = read()[0]
            self.assertEqual(pending['completed_trials'], '0')
            self.assertEqual(pending['total_attempt_count'], '1')
            self.assertEqual(pending['final_attempts_row_count'], '0')
            self.assertEqual(pending['success_rate'], '')
            self.dummy(session, attempt=2, actual=3.).finish()
        row, unused = read()[:2]
        self.assertEqual(row['completed_trials'], '1')
        self.assertEqual(row['remaining_trials'], '4')
        self.assertEqual(row['failure_count'], '1')
        self.assertEqual(row['success_count'], '0')
        self.assertEqual(float(row['success_rate']), 0.)
        self.assertEqual(row['total_attempt_count'], '2')
        self.assertEqual(row['total_retry_count'], '1')
        self.assertEqual(row['current_threshold_detection_count'], '1')
        self.assertEqual(float(row['all_attempts_mean_abs_actual_delta_y_mm']), 2.)
        self.assertEqual(float(row['all_attempts_std_abs_actual_delta_y_mm']), 1.)
        self.assertEqual(float(row['final_attempts_mean_abs_actual_delta_y_mm']), 3.)
        self.assertEqual(row['all_attempts_recognition_time_s_sample_count'], '1')
        self.assertEqual(float(row['all_attempts_mean_recognition_time_s']), 2.)
        self.assertEqual(row['final_attempts_mean_recognition_time_s'], '')
        self.assertEqual(unused['completed_trials'], '0')
        expected = (self.out / 'book_summary.csv').read_bytes()
        (self.out / 'book_summary.csv').unlink()
        with contextlib.redirect_stdout(io.StringIO()):
            rt.Session(self.out).recover_decisions()
        self.assertEqual((self.out / 'book_summary.csv').read_bytes(), expected)

    def test_book_summary_save_failure_halts_before_retry_without_yn(self):
        prompts, stops = [], []
        session = self.fresh(lambda p: prompts.append(p) or 'Y')
        session.stop_fn = lambda: stops.append(True)
        log = self.dummy(session, status='current_threshold')
        with patch.object(rt, 'write_book_summary', side_effect=OSError('mock book CSV failure')), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(rt.ExperimentHalt): log.finish(retry=True)
        self.assertTrue(session.halted)
        self.assertEqual(stops, [True])
        self.assertEqual(prompts, [])
        restarted = rt.Session(self.out)
        restarted.load()
        self.assertEqual(len(restarted.pending[0]['attempts']), 1)
        self.assertEqual(len(restarted.rows), 0)
        with self.assertRaises(RuntimeError): restarted.preflight()

    def test_restart_after_five_repetitions_selects_second_book_without_overwrite(self):
        session = self.fresh()
        with contextlib.redirect_stdout(io.StringIO()):
            for _ in range(5): self.dummy(session).finish()
        existing = {path: path.read_bytes() for path in (self.out / 'trials').rglob('*') if path.is_file()}
        restarted = rt.Session(self.out, input_fn=lambda p: 'Y' if '[Y/N]' in p else '',
                                stopped_check=lambda: None)
        with contextlib.redirect_stdout(io.StringIO()):
            restarted.recover_decisions()
            self.dummy(restarted).finish()
        last = self.rows()[-1]
        self.assertEqual((last['trial_id'], last['book_index'], last['repetition']), ('006', '2', '1'))
        for path, data in existing.items(): self.assertEqual(path.read_bytes(), data)

    def test_attempt_csv_torn_append_recovers_without_a_result_or_motion(self):
        session = self.fresh()
        with contextlib.redirect_stdout(io.StringIO()):
            self.dummy(session, status='current_threshold').finish(retry=True)
        path = self.out / 'attempts.csv'
        original = path.read_bytes()
        path.write_bytes(original[:-3])
        with rt.Session(self.out) as restarted, contextlib.redirect_stdout(io.StringIO()):
            restarted.recover_decisions()
            self.assertEqual(len(restarted.rows), 0)
            self.assertEqual(len(restarted.attempt_rows), 1)
            with self.assertRaises(RuntimeError): restarted.preflight()
        self.assertEqual(path.read_bytes(), original)

    def test_insertion_guard_blocks_existing_unsafe_monitor_states(self):
        for scenario in ('insert_monitor_abnormal', 'insert_monitor_unready', 'insert_monitor_stopped'):
            with self.subTest(scenario=scenario):
                # Separate journals for each independent mocked experiment.
                self.out = self.root / scenario
                result = self.run_sequence(scenario=scenario, answers=['N'])
                self.assertNotIn(('insert_right',), result['motions'])
                self.assertFalse((self.out / 'results.csv').exists())
                self.assertEqual(len(result['session'].pending), 1)

    def test_restore_ctrl_c_preserves_committed_result(self):
        def answer(prompt):
            if '[Y/N]' in prompt: return 'Y'
            raise KeyboardInterrupt()
        session = self.fresh(answer)
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(rt.ExperimentHalt):
            self.dummy(session).finish()
        new = rt.Session(self.out)
        new.load()
        self.assertEqual(len(new.rows), 1)
        self.assertIsNotNone(new.needs_restoration)

    def test_restore_invalid_inputs_cannot_start_next_experiment(self):
        answers = iter(['Y', 'READY', 'not yet', ''])
        prompts = []
        def input_fn(prompt):
            prompts.append(prompt)
            return next(answers)
        session = self.fresh(input_fn)
        with contextlib.redirect_stdout(io.StringIO()): self.dummy(session).finish()
        self.assertEqual(sum('再配架' in p for p in prompts), 3)
        self.assertEqual(len(self.rows()), 1)
        self.assertEqual(len(self.attempt_rows()), 1)

    def test_supervisor_reviews_an_exited_mock_worker_and_never_restarts_it(self):
        child_code = '''
import os, sys, json
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import experiment_runtime as rt
import retry_capture
s = rt.Session(sys.argv[2])
s.register_master(json.loads(sys.argv[3]), 4)
rt.configure(s)
t = rt.TrialLog('book-1', 1, Path(sys.argv[2]) / 'mock_original')
t.shot_dir.mkdir(parents=True)
(t.shot_dir / 'image.bin').write_bytes(b'mock RGB-D')
t.fail('safe_stop', 'mock safety stop completed')
t.end_motion()
t.finish(background=True, wait_for_exit=True)
os._exit(1)
'''
        launches = []
        def mock_worker(session):
            session.preflight()
            launches.append(True)
            return subprocess.run([sys.executable, '-c', child_code, str(SCRIPT), str(self.out),
                                   json.dumps(BOOKS)], pass_fds=(session._lock.fileno(),)).returncode
        original_review = entry.review_pending
        probe = Mock()
        with patch.object(entry, 'run_worker', side_effect=mock_worker), \
                patch.object(entry, 'review_pending', side_effect=lambda s: original_review(s, probe=probe)), \
                patch.object(sys, 'stdin', io.StringIO('STOP\nN\n\n\n')), \
                contextlib.redirect_stdout(io.StringIO()):
            code = entry.main(['--results-root', str(self.out)])
        self.assertEqual(code, 2)  # Unknown physical outcome stays Pending.
        self.assertEqual(len(launches), 1)
        self.assertEqual(self.rows(), [])
        session = rt.Session(self.out); session.load()
        self.assertEqual(len(session.pending), 1)
        result, = self.attempt_rows()
        self.assertEqual(result['program_status'], 'safe_stop')
        self.assertEqual((Path(result['capture_path']) / 'image.bin').read_bytes(), b'mock RGB-D')
        self.assertEqual(len(self.attempt_rows()), 1)

    def test_summary_ignores_unknown_values_and_separates_final_attempts(self):
        a = dict.fromkeys(rt.ATTEMPT_FIELDS)
        a.update(trial_id='001', attempt_id=1, abs_actual_delta_y_mm=1., actual_delta_y_mm=-1., recognition_time_s=2.)
        b = {**a, 'attempt_id': 2, 'abs_actual_delta_y_mm': 3., 'actual_delta_y_mm': 3., 'recognition_time_s': None}
        result = dict.fromkeys(rt.RESULT_FIELDS)
        result.update(trial_id='001', attempt_count=2, manual_success=1)
        summary = rt.summary_for([result], [a, b])
        self.assertEqual(summary['all_attempts']['mean_abs_actual_delta_y_mm'], 2.)
        self.assertEqual(summary['all_attempts']['std_abs_actual_delta_y_mm'], 1.)
        self.assertEqual(summary['all_attempts']['mean_times_s']['recognition_time_s'], 2.)
        self.assertEqual(summary['final_attempts']['mean_abs_actual_delta_y_mm'], 3.)
        self.assertIsNone(summary['final_attempts']['mean_times_s']['recognition_time_s'])

    def test_status_and_help_from_other_working_directory_have_no_hardware_imports(self):
        for option in ('--status', '--help'):
            result = subprocess.run([sys.executable, str(SCRIPT / 'retrieval_100test.py'), option,
                                     '--results-root', str(self.out)], cwd='/tmp', text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse((self.out / 'results.csv').exists())

    def test_direct_worker_is_blocked_before_hardware_import(self):
        env = {k: v for k, v in os.environ.items() if k != 'BOOK_100TEST_LOCK_FD'}
        result = subprocess.run([sys.executable, str(SOURCE)], env=env, cwd='/tmp', text=True, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('direct worker execution is disabled', result.stderr)

    def test_planner_emergency_functions_and_source_limits_are_identical(self):
        new, old = ast.parse(SOURCE.read_text()), ast.parse(BEFORE.read_text())
        for name in ('sigint_handler', 'hard_disconnect'):
            a = next(n for n in new.body if isinstance(n, ast.FunctionDef) and n.name == name)
            b = next(n for n in old.body if isinstance(n, ast.FunctionDef) and n.name == name)
            if name=='sigint_handler':
                # Verify the original emergency sequence remains intact; the two
                # new private cleanup blocks are tested with failing mocks too.
                added=a.body[2:4]
                self.assertEqual(len(added),2)
                self.assertIn('disable_torque',ast.unparse(added[0]))
                self.assertIn('abort_owned_worker',ast.unparse(added[1]))
                del a.body[2:4]
            self.assertEqual(ast.dump(a), ast.dump(b), name)
        for name in ('REPROJECTION_MAX_Y_CORRECTION_MM', 'REPROJECTION_MIN_CORRECTION_MM',
                     'REPROJECTION_Y_AXIS_MIN_ALIGNMENT', 'MAX_CURRENT_INSERT_ATTEMPTS',
                     'EMPTY_GRASP_POSITION_MIN', 'EMPTY_GRASP_POSITION_MAX'):
            def assignment(tree):
                return next(n for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets))
            self.assertEqual(ast.dump(assignment(new)), ast.dump(assignment(old)), name)


if __name__ == '__main__':
    unittest.main(verbosity=2)
