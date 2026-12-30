"""Offline only: extracted worker functions and fake motion/capture adapters."""
import ast
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import retry_capture as rc
import experiment_runtime as rt
import test_retrieval_100test as harness


class CorrectionRetry(unittest.TestCase):
    def run_case(self, **kwargs):
        h = harness.Regression(methodName='runTest')
        h.setUp()
        self.addCleanup(h.doCleanups)
        r = h.run_sequence(scenario=kwargs.pop('scenario', 'correction'), **kwargs)
        return h, r

    def test_signed_boundaries(self):
        for delta in (-11.14, -10., -9.9, 9.9, 10., 11.14):
            with self.subTest(delta=delta):
                blocked = abs(delta) >= 10.
                h, r = self.run_case(gap=delta, answers=['N' if blocked else 'Y'])
                rows = h.attempt_rows()
                self.assertEqual(len(rows), 4 if blocked else 1)
                corrections = [e for e in r['callbacks'] if e == ('safe_motion', 'tcp_reprojection_y_correction')]
                self.assertEqual(len(corrections), 0 if blocked else 1)
                self.assertEqual(r['motions'].count(('insert_right',)), 0 if blocked else 1)
                for row in rows:
                    self.assertAlmostEqual(float(row['commanded_delta_y_mm']), delta)
                    if blocked:
                        self.assertEqual(row['program_status'], 'correction_limit_exceeded')
                        for key in ('actual_delta_y_mm', 'abs_actual_delta_y_mm', 'tcp_y_after_mm',
                                    'correction_motion_time_s', 'correction_deviation_mm'):
                            self.assertEqual(row[key], '')
                        data = json.loads((Path(row['capture_path']) / 'tracking/reprojection_y_correction.json').read_text())
                        self.assertEqual(data['requested_delta_y_mm'], delta)
                        self.assertEqual(data['abs_requested_delta_y_mm'], abs(delta))
                        self.assertEqual(data['correction_limit_mm'], 10.)
                        self.assertEqual(data['retry_reason'], 'correction_limit_exceeded')
                        self.assertEqual(data['attempt_id'], int(row['attempt_id']))
                        self.assertFalse(data['correction_motion_executed'])
                    else:
                        self.assertAlmostEqual(float(row['actual_delta_y_mm']), delta)

    def test_new_capture_after_verified_retreat_close_return(self):
        h, r = self.run_case(gaps=[-11.14, 2.5])
        self.assertEqual(len(r['recognitions']), 2)
        self.assertEqual(r['motions'].count(('insert_right',)), 1)
        events = r['callbacks']
        retreat = events.index(('preinsert_retreat_completed',))
        close = events.index(('hand_close',))
        returning = events.index(('safe_motion', 'retry_capture_return'))
        captures = [i for i, e in enumerate(events) if e == ('recognize',)]
        self.assertLess(retreat, close)
        self.assertLess(close, returning)
        self.assertLess(returning, captures[1])
        self.assertEqual(r['recognitions'][0]['pose'].tolist(), r['recognitions'][1]['pose'].tolist())
        paths = [Path(row['capture_path']) for row in h.attempt_rows()]
        provenance = [json.loads((p / 'recognition_capture.json').read_text()) for p in paths]
        self.assertNotEqual(provenance[0]['capture_request_id'], provenance[1]['capture_request_id'])
        for name in ('after_init_rgb.png', 'after_init_depth.npy'):
            self.assertNotEqual(provenance[0]['artifacts'][name]['sha256'], provenance[1]['artifacts'][name]['sha256'])
        self.assertEqual(provenance[1]['recognition_result'], 'completed')
        self.assertEqual(provenance[1]['retry_reason'], 'correction_limit_exceeded')
        self.assertIsNot(r['attempts'][0].tracker, r['attempts'][1].tracker)
        self.assertIsNot(r['attempts'][0].correction, r['attempts'][1].correction)
        targets = [json.loads((p / 'experiment_tcp_target.json').read_text()) for p in paths]
        self.assertNotEqual(targets[0]['xyz_mm'], targets[1]['xyz_mm'])
        self.assertNotEqual(h.attempt_rows()[0]['estimated_book_width_mm'], h.attempt_rows()[1]['estimated_book_width_mm'])
        retreat_data = r['attempts'][0].entry['details']['correction_limit_retreat']
        self.assertEqual(retreat_data['status'], 'completed')
        self.assertEqual(retreat_data['retreat_target_pose_mm_rad'][1:], retreat_data['pose_before_mm_rad'][1:])
        returned = json.loads((paths[1] / 'retry_capture_return.json').read_text())
        self.assertEqual(returned['status'], 'completed')
        self.assertEqual(returned['source_attempt_id'], 1)
        self.assertEqual(returned['attempt_id'], 2)
        row = h.rows()[0]
        self.assertEqual((row['attempt_count'], row['retry_count']), ('2', '1'))
        self.assertAlmostEqual(float(row['retrieval_total_time_s']),
                               sum(float(a['retrieval_total_time_s']) for a in h.attempt_rows()))
        stats = json.loads((h.out / 'summary.json').read_text())
        self.assertEqual(stats['correction_limit_exceeded_count'], 1)
        self.assertEqual(stats['all_attempts']['actual_correction_sample_count'], 1)

    def test_all_reasons_share_four_attempts_in_both_orders(self):
        for gaps, currents, empties, statuses in (
            ([11.14, 2.5, 2.5, 2.5], (2,), (3,), ['correction_limit_exceeded', 'current_threshold', 'empty_grasp', 'success']),
            ([2.5, -10., 2.5, 11.14], (1,), (3,), ['current_threshold', 'correction_limit_exceeded', 'empty_grasp', 'correction_limit_exceeded']),
        ):
            with self.subTest(statuses=statuses):
                h, r = self.run_case(gaps=gaps, current_attempts=currents, empty_attempts=empties, answers=['N'])
                self.assertEqual([a['program_status'] for a in h.attempt_rows()], statuses)
                self.assertEqual(len(r['recognitions']), 4)
                self.assertEqual(h.rows()[0]['retry_count'], '3')
                self.assertEqual(sum(e[0] == 'input' and '[Y/N]' in e[1] for e in r['callbacks']), 1)
                stats = json.loads((h.out / 'summary.json').read_text())
                self.assertEqual(stats['current_threshold_detection_count'], 1)
                self.assertEqual(stats['empty_grasp_detection_count'], 1)
                self.assertEqual(stats['total_attempt_count'], 4)
                self.assertEqual(stats['total_retry_count'], 3)

    def test_four_limits_return_safely_without_fifth_capture(self):
        h, r = self.run_case(gap=-11.14, answers=['N'])
        self.assertEqual(len(r['recognitions']), 4)
        self.assertEqual(len(r['retry_move_indices']), 4)  # Three retries + final safe return.
        self.assertEqual(h.rows()[0]['attempt_count'], '4')
        self.assertEqual(h.rows()[0]['retry_count'], '3')
        self.assertEqual(h.rows()[0]['manual_success'], '0')
        self.assertEqual(sum(e[0] == 'input' and '[Y/N]' in e[1] for e in r['callbacks']), 1)
        self.assertTrue(r['attempts'][-1].manifest['restoration_confirmed'])
        stats = json.loads((h.out / 'summary.json').read_text())
        self.assertEqual(stats['correction_limit_exceeded_count'], 4)
        self.assertEqual(stats['all_attempts']['actual_correction_sample_count'], 0)
        self.assertIsNone(stats['all_attempts']['mean_abs_actual_delta_y_mm'])

    def test_failed_return_blocks_fresh_capture_and_insertion(self):
        for failure in ('position_mismatch', 'orientation_mismatch', 'nonfinite', 'sdk_error', 'exception', 'skipped'):
            with self.subTest(failure=failure):
                h, r = self.run_case(scenario='correction_retry_return_' + failure, gap=11.14, answers=['N'], review=False)
                self.assertEqual(len(r['recognitions']), 1)
                self.assertNotIn(('insert_right',), r['motions'])
                self.assertIn(('kill',), r['callbacks'])
                self.assertEqual(len(r['session'].pending), 1)
                data = r['attempts'][-1].entry['details']['retry_capture_return']
                self.assertEqual(data['status'], 'failed')

    def test_retreat_and_hand_failures_stop(self):
        for failure in ('retreat_communication', 'retreat_sdk_error', 'retreat_false', 'retreat_skipped',
                        'retreat_mismatch', 'hand_communication'):
            with self.subTest(failure=failure):
                h, r = self.run_case(scenario='correction_' + failure, gap=11.14, answers=['N'], review=False)
                self.assertEqual(len(r['recognitions']), 1)
                self.assertEqual(len(r['retry_move_indices']), 0)
                self.assertNotIn(('insert_right',), r['motions'])
                self.assertIn(('kill',), r['callbacks'])
                self.assertEqual(r['attempts'][0].entry['details']['correction_limit_retreat']['status'], 'failed')
                if failure.startswith('retreat_'):
                    self.assertNotIn(('hand_close',), r['callbacks'])

    def test_fresh_recognition_failure_recorded_and_not_retried(self):
        h, r = self.run_case(scenario='correction_recognition_failed', gaps=[11.14, 2.5], answers=['N'])
        self.assertEqual(len(r['recognitions']), 2)
        self.assertEqual(sum(m[0] == 'reach' for m in r['motions']), 1)
        row = h.attempt_rows()[-1]
        self.assertEqual(row['program_status'], 'recognition_failed')
        data = json.loads((Path(row['capture_path']) / 'recognition_capture.json').read_text())
        self.assertEqual(data['recognition_result'], 'failed')

    def test_stale_recognition_and_lost_tracking_are_not_limit_retries(self):
        h, r = self.run_case(scenario='correction_retry_stale_metadata', gaps=[11.14, 2.5], answers=['N'])
        self.assertEqual(len(r['recognitions']), 2)
        self.assertEqual(sum(m[0] == 'reach' for m in r['motions']), 1)
        self.assertEqual(h.attempt_rows()[-1]['program_status'], 'recognition_failed')
        h, r = self.run_case(scenario='correction_tracking_lost', gap=11.14, answers=['N'])
        self.assertEqual(len(r['recognitions']), 1)
        self.assertNotIn(('safe_motion', 'correction_limit_retreat'), r['callbacks'])

    def test_sigint_during_retry_exits_mock_worker_and_preserves_pending(self):
        # Run the real extracted SIGINT handler in a child with a fake arm.
        # os._exit must actually bypass finally/manual prompts, just as live.
        program = '''
import ast, os, signal, sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import test_retrieval_100test as h
import retry_capture as rc
root = Path(sys.argv[1])
case = h.Regression(methodName='runTest')
case.root = root
case.out = root / 'formal_mock_only'
node = next(n for n in ast.parse(h.SOURCE.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == 'sigint_handler')
env = {'arm': SimpleNamespace(emergency_stop=lambda: (root / 'emergency_stop').write_text('called')), 'os': os}
exec(compile(ast.Module(body=[node], type_ignores=[]), '<mock SIGINT>', 'exec'), env)
signal.signal(signal.SIGINT, env['sigint_handler'])
original = rc.return_to_initial_capture
def interrupted_return(*args, **kwargs):
    (root / 'retry_entered').write_text('called')
    os.kill(os.getpid(), signal.SIGINT)
    raise AssertionError('SIGINT handler returned')
with patch.object(rc, 'return_to_initial_capture', interrupted_return):
    case.run_sequence(scenario='correction', gaps=[11.14, 2.5], review=False)
'''
        with tempfile.TemporaryDirectory(prefix='correction_sigint_mock_') as tmp:
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
            child = subprocess.run([sys.executable, '-B', '-c', program, tmp], cwd=harness.SCRIPT,
                                   env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(child.returncode, 1, child.stderr)
            root = Path(tmp)
            self.assertTrue((root / 'retry_entered').exists())
            self.assertTrue((root / 'emergency_stop').exists())
            session = rt.Session(root / 'formal_mock_only')
            session.load()
            self.assertEqual(len(session.pending), 1)
            self.assertEqual(len(session.rows), 0)
            self.assertEqual(len(session.attempt_rows), 1)
            self.assertEqual(len(list((root / 'new_captures').glob('*/after_init_rgb.png'))), 1)
            with self.assertRaises(RuntimeError): session.preflight()

    def test_nonfinite_and_tracking_failure_never_enter_retry(self):
        for delta in (math.nan, math.inf, -math.inf):
            h, r = self.run_case(gap=delta, answers=['N'])
            self.assertEqual(len(r['recognitions']), 1)
            self.assertNotIn(('safe_motion', 'correction_limit_retreat'), r['callbacks'])
            self.assertEqual(h.attempt_rows()[0]['correction_status'], 'calculation_failed')
        h, r = self.run_case(scenario='tracking_invalid', gap=11.14, answers=['N'])
        self.assertEqual(len(r['recognitions']), 1)
        self.assertNotIn(('safe_motion', 'correction_limit_retreat'), r['callbacks'])


class RecoveryGates(unittest.TestCase):
    def fixture(self, *, interrupt=None, fault=None):
        events = []
        pose = [300., 250., 300., .1, 0., 0.]
        before = pose.copy()
        capture = [100., 200., 290., 0., 0., 0.]
        records = []
        def move(target, **kwargs):
            events.append('move')
            if interrupt == 'retreat': raise KeyboardInterrupt()
            pose[:] = target
            return 0
        def stopped():
            events.append('stopped')
            if fault == 'communication': raise OSError('SDK read failed')
        def close():
            events.append('close')
            if interrupt == 'close': raise KeyboardInterrupt()
            return {'position': 3500, 'velocity': 0}
        arm = SimpleNamespace(get_tcp_pose=lambda **k: pose.copy(), _moveL=move)
        monitor = SimpleNamespace(is_abnormal=lambda: fault == 'abnormal',
                                  get_status=lambda: (None, 0, 0) if fault == 'unready' else (0, 0, 0))
        reaching = {'commanded_tcp_pose': before, 'approach_sdk_return': 7 if fault == 'reaching' else 0}
        if fault == 'pose': reaching['commanded_tcp_pose'] = [320., *before[1:]]
        args = (arm, monitor, lambda f, *args: f(), capture, before, reaching,
                'right', stopped, close, records.append)
        return args, events, records

    def test_prechecks_block_retreat_and_hand_closure(self):
        for fault in ('communication', 'abnormal', 'unready', 'reaching', 'pose'):
            with self.subTest(fault=fault):
                args, events, records = self.fixture(fault=fault)
                with self.assertRaises((RuntimeError, OSError)): rc.retreat_before_insertion(*args)
                self.assertNotIn('move', events)
                self.assertNotIn('close', events)
                self.assertEqual(records[0]['status'], 'failed')

    def test_ctrl_c_propagates_at_retreat_close_and_capture_return(self):
        for stage in ('retreat', 'close'):
            with self.subTest(stage=stage):
                args, events, records = self.fixture(interrupt=stage)
                with self.assertRaises(KeyboardInterrupt): rc.retreat_before_insertion(*args)
                self.assertEqual(records[0]['status'], 'failed')
                self.assertIn('KeyboardInterrupt', records[0]['error'])
                if stage == 'retreat': self.assertNotIn('close', events)
        args, events, records = self.fixture()
        retreat = rc.retreat_before_insertion(*args)
        def interrupted_move(*a, **k): raise KeyboardInterrupt()
        args[0]._moveL = interrupted_move
        with self.assertRaises(KeyboardInterrupt):
            rc.return_to_initial_capture(*args[:4], {'retreat_target_pose_mm_rad': retreat}, args[7], records.append)
        self.assertEqual(records[-1]['status'], 'failed')
        self.assertIn('KeyboardInterrupt', records[-1]['error'])

    def test_sigint_handler_still_emergency_stops_and_exits(self):
        node = next(n for n in ast.parse(harness.SOURCE.read_text()).body
                    if isinstance(n, ast.FunctionDef) and n.name == 'sigint_handler')
        events = []
        def terminate(code):
            events.append(('exit', code))
            raise SystemExit(code)
        env = {'arm': SimpleNamespace(emergency_stop=lambda: events.append('stop')),
               'os': SimpleNamespace(_exit=terminate)}
        exec(compile(ast.Module(body=[node], type_ignores=[]), '<mock SIGINT>', 'exec'), env)
        with self.assertRaises(SystemExit): env['sigint_handler'](2, None)
        self.assertEqual(events, ['stop', ('exit', 1)])


if __name__ == '__main__':
    unittest.main(verbosity=2)
