"""Offline tests: execute production function ASTs with fake I/O, never import SDK."""
import ast
import contextlib
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from Dynamixel_win_pro_hand_book import HandBook_Retrieval_calibration as cal

HERE = Path(__file__).resolve().parent
CFG = {'GRIPPER_ID': 1, 'GRIPPER_CALIB_A': .9284, 'GRIPPER_CALIB_B': -8.7664,
       'GRIPPER_CLOSE': 3425, 'GRIPPER_FULL_OPEN': 12415, 'GRIPPER_BL': 800,
       'GRIPPER_THETA_0': .252680, 'GRIPPER_R2S': 651.8986, 'GRIPPER_GR': 20,
       'VELOCITY_THRESHOLD': 20, 'POSITION_THRESHOLD': 150, 'PORT': 'MOCK_ONLY', 'BAUDRATE': 57600}


class Clock:
    def __init__(self): self.value = 0.
    def monotonic(self): return self.value
    def sleep(self, seconds): self.value += seconds


class FakeMotor:
    def __init__(self, *, position=3425, failure=None, stalled=False, moving=False):
        self.position = position
        self.failure, self.stalled, self.moving = failure, stalled, moving
        self.events = []
        self.after_write = False

    def invoke(self, name, mid=None, value=None):
        if mid is not None:
            assert mid == 1, 'no spacer I/O'
        self.events.append((name, mid, value))
        if self.failure == name:
            raise OSError('mock communication failure')

    def read_position(self, mid):
        self.invoke('read_position', mid)
        return self.position

    def read_velocity(self, mid):
        self.invoke('read_velocity', mid)
        return 30 if self.moving and self.after_write else 0

    def write_position(self, mid, goal):
        self.invoke('write_position', mid, goal)
        self.after_write = True
        if not self.stalled:
            self.position = goal

    def enable_torque(self, mid): self.invoke('enable_torque', mid)
    def disable_torque(self, mid): self.invoke('disable_torque', mid)
    def set_mode_ex_position(self, mid): self.invoke('set_mode_ex_position', mid)
    def close_port(self): self.invoke('close_port')


def production_module(clock):
    # Execute the ORIGINAL functions, without any imports or top-level initializers.
    wanted = {'calib_width', 'open_until_width', 'grasp', '_cleanup_dynamixel'}
    tree = ast.parse((HERE / 'HandBook_Retrieval.py').read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
    recover = Mock(side_effect=AssertionError('production bus recovery must never run'))
    ns = {**CFG, 'math': math, 'time': clock, '_DXL_IO_LOCK': contextlib.nullcontext(),
          'DXL_MONITOR_INTERVAL_SEC': .05, 'log_dynamixel_voltage': lambda *a, **k: {},
          '_log_exception_voltage': lambda *a, **k: None, '_format_exception': str,
          '_recover_dynamixel_object_with_ping': recover,
          '_dxl_retry': lambda label, operation, **kwargs: operation()}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, *nodes], type_ignores=[])),
                 '<production-functions-offline>', 'exec'), ns)
    return SimpleNamespace(**ns), recover


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='hand_calibration_mock_')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.clock = Clock()
        self.module, self.recover = production_module(self.clock)

    def journal(self, mode='normal'):
        return cal.Journal(self.root, mode, CFG.copy(), 'mock_pose', {})

    def session(self, mode='normal', answers=None, motor=None):
        if answers is None:
            answers = ('',) if mode == 'normal' else ('', '18.5')
        answers = iter(answers)
        ask = lambda prompt: next(answers)
        journal = self.journal(mode)
        hand = cal.GripperOnly(motor or FakeMotor(), CFG.copy(), journal, ask)
        session = cal.MeasurementSession(self.module, hand, journal, ask, self.clock)
        return session, hand, journal

    def quiet_measure(self, session, width=15.):
        with contextlib.redirect_stdout(io.StringIO()):
            return session.measure(width)

    def test_source_contract_and_unmodified_production_direct_call(self):
        self.assertEqual(cal.verify_source(HERE / 'HandBook_Retrieval.py'), cal.SOURCE_CONTRACT)
        session, hand, journal = self.session()
        original = self.module.open_until_width
        with patch.object(self.module, 'open_until_width', wraps=original) as call:
            row = self.quiet_measure(session)
        call.assert_called_once_with(hand, 15., gravity=False)
        self.assertEqual(row['sent_target_steps'], 8434)
        writes = [event for event in hand.raw.events if event[0] == 'write_position']
        self.assertEqual(writes, [('write_position', 1, row['sent_target_steps'])])
        for key in ('measured_mm', 'signed_error_mm', 'absolute_error_mm'):
            self.assertIsNone(row[key])
        with (journal.directory / 'measurements.csv').open() as stream:
            saved = next(csv.DictReader(stream))
        self.assertEqual(saved['measured_mm'], '')
        self.assertEqual(saved['signed_error_mm'], '')
        self.assertEqual(saved['absolute_error_mm'], '')
        self.assertEqual(row['arrival_status'], 'reached_and_stopped')
        self.assertEqual(row['start_steps'], 3425)
        self.assertEqual(json.loads((journal.directory / 'measurements.json').read_text())[0], row)
        self.recover.assert_not_called()

    def test_calibration_bypasses_coefficients_and_matches_original_model(self):
        session, hand, _ = self.session('calibration')
        with patch.object(self.module, 'open_until_width', side_effect=AssertionError('calibration must bypass A/B')):
            row = self.quiet_measure(session)
        # Compare against actual production code with identity A/B in a separate fake namespace.
        module, _ = production_module(self.clock)
        module.open_until_width.__globals__['GRIPPER_CALIB_A'] = 1.
        module.open_until_width.__globals__['GRIPPER_CALIB_B'] = 0.
        raw = FakeMotor()
        with contextlib.redirect_stdout(io.StringIO()):
            module.open_until_width(raw, 15., gravity=False)
        self.assertEqual(row['corrected_width_mm'], 15.)
        self.assertEqual(row['sent_target_steps'], raw.position)
        self.assertAlmostEqual(row['w_hat_mm'], 15., delta=.007)

    def test_forward_inverse_round_trip_for_different_starts(self):
        for start in (3425, 3600, 5000):
            for width in (0., 5., 15., 25.):
                plan = cal.plan_motion(width, start, CFG)
                if not plan['clipped']:
                    self.assertAlmostEqual(cal.inverse_width(plan['target_steps'], start, CFG), width, delta=.007)
        with self.assertRaises(ValueError): cal.plan_motion(1000, 3425, CFG)
        with self.assertRaises(ValueError): cal.plan_motion(float('nan'), 3425, CFG)

    def test_position_is_previewed_and_confirmed_before_send(self):
        session, hand, journal = self.session('calibration', answers=())
        def ask(prompt):
            if 'Enterで開口' in prompt:
                self.assertFalse(any(e[0] == 'write_position' for e in hand.raw.events))
                saved = json.loads((journal.directory / 'measurements.json').read_text())[0]
                self.assertIsNotNone(saved['target_steps'])
                return ''
            self.assertEqual(journal.rows[0]['arrival_status'], 'reached_and_stopped')
            return '18.5'
        session.ask = hand.ask = ask
        self.quiet_measure(session)

    def test_cancel_and_interrupt_never_send_or_recover(self):
        for cancel in ('NO', KeyboardInterrupt(), EOFError()):
            with self.subTest(cancel=cancel):
                session, hand, _ = self.session(answers=())
                def ask(prompt):
                    if isinstance(cancel, BaseException): raise cancel
                    return cancel
                session.ask = hand.ask = ask
                with self.assertRaises((cal.MeasurementAbort, KeyboardInterrupt, EOFError)):
                    self.quiet_measure(session)
                self.assertFalse(any(e[0] == 'write_position' for e in hand.raw.events))
                self.recover.assert_not_called()

    def test_communication_failure_is_not_retried_by_production_function(self):
        session, hand, journal = self.session(motor=FakeMotor(failure='write_position'))
        with self.assertRaises(cal.MeasurementAbort): self.quiet_measure(session)
        self.assertEqual(sum(e[0] == 'write_position' for e in hand.raw.events), 1)
        self.assertIsNone(journal.rows[0]['sent_target_steps'])
        self.assertEqual(journal.rows[0]['send_status'], 'unconfirmed')
        self.recover.assert_not_called()

    def test_arrival_requires_both_position_and_velocity(self):
        for motor in (FakeMotor(stalled=True), FakeMotor(moving=True)):
            session, _, journal = self.session(answers=('',), motor=motor)
            with self.assertRaises(cal.MeasurementAbort): self.quiet_measure(session)
            self.assertEqual(journal.rows[0]['arrival_status'], 'timeout')
            self.assertIsNone(journal.rows[0]['measured_mm'])

    def test_start_drift_blocks_send(self):
        session, hand, journal = self.session(answers=())
        def ask(prompt):
            hand.raw.position += 50
            return ''
        session.ask = hand.ask = ask
        with self.assertRaises(cal.MeasurementAbort): self.quiet_measure(session)
        self.assertFalse(any(e[0] == 'write_position' for e in hand.raw.events))
        self.assertIn('start_moved_during_confirmation', journal.rows[0]['exclusion_reasons'])

    def test_clipping_is_logged_but_excluded(self):
        session, hand, journal = self.session('calibration')
        row = self.quiet_measure(session, 60)
        self.assertTrue(row['clipped'])
        self.assertEqual(row['sent_target_steps'], CFG['GRIPPER_FULL_OPEN'])
        self.assertIn('range_clipped', cal.exclusion_reasons(row))
        self.assertEqual(cal.fit_rows(journal.rows, CFG)['included_ids'], [])

    def test_changed_calibration_start_blocks_next_opening(self):
        session, hand, journal = self.session('calibration')
        self.quiet_measure(session)
        with self.assertRaises(cal.MeasurementAbort):
            self.quiet_measure(session)
        self.assertIn('start_not_closed', journal.rows[1]['exclusion_reasons'])
        self.assertEqual(sum(e[0] == 'write_position' for e in hand.raw.events), 1)

    def test_existing_grasp_only_after_explicit_close_then_confirm_arrival(self):
        session, hand, _ = self.session('calibration', answers=('', '', '16'), motor=FakeMotor(position=5000))
        original = self.module.grasp
        with patch.object(self.module, 'grasp', wraps=original) as grasp:
            row = self.quiet_measure(session)
        grasp.assert_called_once_with(hand)
        self.assertEqual(row['start_steps'], CFG['GRIPPER_CLOSE'])
        self.assertEqual([e for e in hand.raw.events if e[0] == 'write_position'][0], ('write_position', 1, CFG['GRIPPER_CLOSE']))

    def test_regression_direction_exclusions_and_empty_results(self):
        rows = [{'measurement_id': i, 'w_hat_mm': float(x), 'measured_mm': 1.2*x+2.3,
                 'status': 'measured', 'conditions_confirmed': True,
                 'arrival_status': 'reached_and_stopped', 'exclusion_reasons': []}
                for i, x in enumerate((5., 10., 15.), 1)]
        rows.append({**rows[0], 'measurement_id': 4, 'measured_mm': 1000., 'exclusion_reasons': ['range_clipped']})
        fit = cal.fit_rows(rows, CFG)
        self.assertAlmostEqual(fit['A'], 1.2)
        self.assertAlmostEqual(fit['B'], 2.3)
        # Production correction recovers w_hat from desired measured width.
        self.assertAlmostEqual(((1.2*10+2.3)-fit['B'])/fit['A'], 10.)
        self.assertEqual(fit['included_ids'], [1, 2, 3])
        self.assertIsNone(cal.fit_rows([], CFG)['A'])
        self.assertIsNone(cal.fit_rows([rows[0], rows[0]], CFG)['A'])

    def test_cleanup_on_ctrl_c_no_automatic_grasp_no_spacer(self):
        journal = self.journal()
        raw = FakeMotor()
        grasp = Mock(side_effect=AssertionError('must not grasp on exit'))
        self.module.grasp = grasp
        ask = Mock(side_effect=KeyboardInterrupt)
        with patch.object(cal, 'save_plots'), contextlib.redirect_stdout(io.StringIO()):
            code = cal.run_interactive(self.module, CFG, journal, ask, factory=lambda **k: raw, clock=self.clock)
        self.assertEqual(code, 2)
        grasp.assert_not_called()
        self.assertFalse(any(e[0] == 'write_position' for e in raw.events))
        self.assertEqual([e[0] for e in raw.events][-2:], ['disable_torque', 'close_port'])
        self.assertTrue((journal.directory / 'regression.json').exists())

    def test_cleanup_torque_failure_still_closes_port(self):
        journal = self.journal()
        raw = FakeMotor(failure='disable_torque')
        with patch.object(cal, 'save_plots'), contextlib.redirect_stdout(io.StringIO()):
            code = cal.run_interactive(self.module, CFG, journal, lambda p: 'q', factory=lambda **k: raw, clock=self.clock)
        self.assertEqual(code, 2)
        self.assertIn(('close_port', None, None), raw.events)
        self.assertTrue(json.loads((journal.directory / 'exit_status.json').read_text())['cleanup_errors'])

    def test_no_next_measurement_after_send_failure(self):
        raw = FakeMotor(failure='write_position')
        journal = self.journal()
        answers = iter(('',))
        with patch.object(cal, 'save_plots'), contextlib.redirect_stdout(io.StringIO()):
            code = cal.run_interactive(self.module, CFG, journal, lambda p: next(answers), factory=lambda **k: raw, clock=self.clock)
        self.assertEqual(code, 2)
        self.assertEqual(len(journal.rows), 1)
        self.assertEqual(sum(e[0] == 'write_position' for e in raw.events), 1)
        self.recover.assert_not_called()

    def test_confirmed_close_failure_blocks_opening(self):
        session, raw_hand, journal = self.session('calibration', answers=('',), motor=FakeMotor(position=5000, stalled=True))
        with self.assertRaises(cal.MeasurementAbort):
            self.quiet_measure(session)
        self.assertEqual([e for e in raw_hand.raw.events if e[0] == 'write_position'], [('write_position', 1, 3425)])
        self.assertIsNone(journal.rows[0]['sent_target_steps'])

    def test_journal_failure_before_send_prevents_motion_and_recovery(self):
        session, hand, journal = self.session()
        save = journal.save
        def faulty():
            if journal.rows and journal.rows[0].get('send_status') == 'attempting':
                raise OSError('mock disk full')
            return save()
        with patch.object(journal, 'save', side_effect=faulty):
            with self.assertRaises((cal.MeasurementAbort, OSError)):
                self.quiet_measure(session)
        self.assertFalse(any(e[0] == 'write_position' for e in hand.raw.events))
        self.recover.assert_not_called()

    def test_drift_during_manual_measurement_is_excluded(self):
        session, hand, journal = self.session('calibration', answers=())
        def ask(prompt):
            if 'Enterで開口' in prompt: return ''
            hand.raw.position += 50
            return '18.5'
        session.ask = hand.ask = ask
        with self.assertRaises(cal.MeasurementAbort): self.quiet_measure(session)
        self.assertIn('moved_during_measurement', journal.rows[0]['exclusion_reasons'])

    def test_restricted_proxy_rejects_spacer_and_unconfirmed_writes(self):
        _, hand, _ = self.session()
        with self.assertRaises(cal.MeasurementAbort): hand.enable_torque(2)
        with self.assertRaises(cal.MeasurementAbort): hand.write_position(3, 5000)
        with self.assertRaises(cal.MeasurementAbort): hand.write_position(1, 5000)
        self.assertFalse(hand.raw.events)

    def test_four_graphs_and_both_mode_outputs_without_hardware(self):
        for mode in ('normal', 'calibration'):
            session, _, journal = self.session(mode)
            self.quiet_measure(session)
            fit = cal.fit_rows(journal.rows, CFG)
            journal.json('regression.json', fit)
            cal.save_plots(journal, fit)
            self.assertEqual(len(list(journal.directory.glob('*.png'))), 4)
            self.assertTrue((journal.directory / 'measurements.csv').exists())
            self.assertEqual(json.loads((journal.directory / 'settings_and_formulas.json').read_text())['formulas'], cal.FORMULAS)

    def test_normal_flow_has_only_two_enters_and_uses_constant(self):
        journal, raw = self.journal(), FakeMotor()
        ask = Mock(side_effect=('', ''))
        original = self.module.open_until_width
        with patch.object(cal, 'TEST_WIDTH_MM', 12.0), patch.object(cal, 'save_plots'), \
                patch.object(self.module, 'open_until_width', wraps=original) as opened, \
                contextlib.redirect_stdout(io.StringIO()):
            code = cal.run_interactive(self.module, CFG, journal, ask,
                                       factory=lambda **k: raw, clock=self.clock)
        self.assertEqual(code, 0)
        self.assertEqual(ask.call_count, 2)
        prompts = [call.args[0] for call in ask.call_args_list]
        self.assertIn('Enterで開口', prompts[0])
        self.assertIn('Enterでハンド閉鎖', prompts[1])
        self.assertEqual(opened.call_args.args[1], 12.0)
        self.assertEqual(opened.call_args.kwargs, {'gravity': False})
        row = journal.rows[0]
        self.assertIsNone(row['measured_mm'])
        self.assertEqual(row['close_status'], 'reached_and_stopped')
        self.assertEqual([e[2] for e in raw.events if e[0] == 'write_position'],
                         [row['sent_target_steps'], CFG['GRIPPER_CLOSE']])

    def test_calibration_loop_closes_between_points_and_fits_on_q(self):
        journal, raw = self.journal('calibration'), FakeMotor()
        ask = Mock(side_effect=('10', '', '12', '', '20', '', '24', '', 'q'))
        with patch.object(cal, 'save_plots') as plots, contextlib.redirect_stdout(io.StringIO()):
            code = cal.run_interactive(self.module, CFG, journal, ask,
                                       factory=lambda **k: raw, clock=self.clock)
        self.assertEqual(code, 0)
        prompts = [call.args[0] for call in ask.call_args_list]
        for offset in (0, 4):
            self.assertEqual(prompts[offset], '開きたい幅(mm) or q: ')
            self.assertIn('Enterで開口', prompts[offset+1])
            self.assertEqual(prompts[offset+2], '実測値(mm): ')
            self.assertIn('Enterでハンド閉鎖', prompts[offset+3])
        self.assertEqual([r['start_steps'] for r in journal.rows], [3425, 3425])
        self.assertTrue(all(r['close_status'] == 'reached_and_stopped' for r in journal.rows))
        fit = json.loads((journal.directory / 'regression.json').read_text())
        self.assertEqual(fit['included_ids'], [1, 2])
        self.assertEqual(fit['status'], 'fit')
        self.assertAlmostEqual(fit['A'], 1.2, delta=.003)
        plots.assert_called_once()

    def test_interrupt_at_close_confirmation_never_auto_closes(self):
        for mode, answers in (('normal', ('', KeyboardInterrupt())),
                              ('calibration', ('15', '', '18', KeyboardInterrupt()))):
            with self.subTest(mode=mode):
                journal, raw = self.journal(mode), FakeMotor()
                with patch.object(cal, 'save_plots'), contextlib.redirect_stdout(io.StringIO()):
                    code = cal.run_interactive(self.module, CFG, journal, Mock(side_effect=answers),
                                               factory=lambda **k: raw, clock=self.clock)
                self.assertEqual(code, 2)
                self.assertEqual(sum(e[0] == 'write_position' for e in raw.events), 1)
                self.assertEqual([e[0] for e in raw.events][-2:], ['disable_torque', 'close_port'])

    def test_normal_arrival_failure_does_not_prompt_or_close(self):
        journal, raw = self.journal(), FakeMotor(stalled=True)
        ask = Mock(return_value='')
        with patch.object(cal, 'save_plots'), contextlib.redirect_stdout(io.StringIO()):
            code = cal.run_interactive(self.module, CFG, journal, ask,
                                       factory=lambda **k: raw, clock=self.clock)
        self.assertEqual(code, 2)
        self.assertEqual(ask.call_count, 1)
        self.assertEqual(sum(e[0] == 'write_position' for e in raw.events), 1)

    def test_calibration_close_failure_stops_loop(self):
        journal, raw = self.journal('calibration'), FakeMotor()
        def ask(prompt):
            if prompt.startswith('開きたい幅'): return '15'
            if prompt.startswith('実測値'): return '18'
            if 'ハンド閉鎖' in prompt: raw.stalled = True
            return ''
        with patch.object(cal, 'save_plots'), contextlib.redirect_stdout(io.StringIO()):
            code = cal.run_interactive(self.module, CFG, journal, ask,
                                       factory=lambda **k: raw, clock=self.clock)
        self.assertEqual(code, 2)
        self.assertEqual(len(journal.rows), 1)
        self.assertEqual(journal.rows[0]['close_status'], 'aborted')
        self.assertEqual(sum(e[0] == 'write_position' for e in raw.events), 2)

    def test_calibration_first_close_requires_strict_start_tolerance(self):
        # Existing arrival tolerance is 150, but calibration starts must agree
        # within 5 steps. A close that only reaches CLOSE+20 cannot start a point.
        class OffsetCloseMotor(FakeMotor):
            def write_position(self, mid, goal):
                super().write_position(mid, goal)
                if goal == CFG['GRIPPER_CLOSE']: self.position += 20
        session, hand, journal = self.session('calibration', answers=('',),
                                            motor=OffsetCloseMotor(position=5000))
        with self.assertRaises(cal.MeasurementAbort): self.quiet_measure(session)
        self.assertIn('start_not_closed', journal.rows[0]['exclusion_reasons'])
        self.assertEqual(sum(e[0] == 'write_position' for e in hand.raw.events), 1)

    def test_main_only_prompts_mode_and_accepts_optional_pose_label(self):
        import Dynamixel_win_pro_hand_book as package
        self.module.CFG_PATH = HERE / 'config/Dynamixel_config.yaml'
        self.module.ENABLE_DXL_VOLTAGE_DIAGNOSTICS = False
        self.module.DXL_RETRIES = 1
        for supplied in (None, 'fixed_pose'):
            argv = ['--output-root', str(self.root)]
            if supplied: argv += ['--pose-label', supplied]
            with patch.object(package, 'HandBook_Retrieval', self.module, create=True), \
                    patch('builtins.input', return_value='1') as ask, \
                    patch.object(cal, 'run_interactive', return_value=0) as run, \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cal.main(argv), 0)
            ask.assert_called_once_with('mode: ')
            label = run.call_args.args[2].metadata['pose_label']
            if supplied: self.assertEqual(label, supplied)
            else: self.assertTrue(label.startswith('auto_'))

    def test_help_and_import_do_not_load_hardware_sdk(self):
        command = [sys.executable, '-B', '-m', 'Dynamixel_win_pro_hand_book.HandBook_Retrieval_calibration', '--help']
        result = subprocess.run(command, cwd=HERE.parent, text=True, capture_output=True, check=True)
        self.assertIn('--output-root', result.stdout)
        self.assertIn('--pose-label', result.stdout)
        self.assertNotIn('dynamixel_sdk', sys.modules)
        self.assertNotIn('Dynamixel_win_pro_hand_book.HandBook_Retrieval', sys.modules)


if __name__ == '__main__':
    unittest.main(verbosity=2)
