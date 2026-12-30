"""Single-command hand motion simulation; never imports a device SDK."""
import ast
import contextlib
import io
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import yaml

import experiment_opening as opening
import experiment_backlash as backlash
import experiment_runtime as rt
import test_retrieval_100test as harness

ROOT = Path(__file__).resolve().parents[5]


def configuration():
    c=yaml.safe_load((ROOT/'Dynamixel_win_pro_hand_book/config/Dynamixel_config.yaml').read_text())
    g=c['pos']['gripper']
    return dict(gripper_id=c['id']['gripper'], close=g['close'],
        full_open=g['close']+g['range']+g['backlash'], velocity_threshold=c['thresh']['vel'],
        position_threshold=c['thresh']['pos'], calib_a=g['calib_width_a'], calib_b=g['calib_width_b'],
        theta_zero=g['theta_zero'], gear_ratio=g['gear_ratio'], rad_to_step=g['rad_to_step'], backlash=g['backlash'])


class Clock:
    def __init__(self): self.t=0.
    def monotonic(self): return self.t
    def sleep(self,dt): self.t+=dt


class Motor:
    def __init__(self, samples, *, failure=None, initial=3425):
        self.initial=initial;self.goal=None;self.samples=samples;self.i=0;self.failure=failure;self.events=[]
    def enable_torque(self,i):
        self.events.append(('enable',i))
        if self.failure=='enable': raise OSError('enable communication error')
    def disable_torque(self,i):
        self.events.append(('off',i))
    def write_position(self,i,goal):
        self.events.append(('command',i,goal));self.goal=goal
        if self.failure=='command': raise OSError('reply lost after possible command delivery')
        if self.failure=='command_return': return 7
    def current(self):
        fraction,velocity=self.samples[min(self.i,len(self.samples)-1)]
        return round(self.initial+(self.goal-self.initial)*fraction),velocity
    def read_position(self,i):
        if self.goal is None:
            if self.failure=='initial':raise OSError('initial read error')
            return self.initial
        if self.failure=='position':raise OSError('position read error')
        p,v=self.current();self.events.append(('position',p));return p
    def read_velocity(self,i):
        if self.failure=='velocity':raise OSError('velocity read error')
        p,v=self.current();self.i+=1;self.events.append(('velocity',v));return v


class Opening(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/'gripper_opening.json'
        self.config=configuration();self.clock=Clock()
        self.monitor=SimpleNamespace(is_abnormal=lambda:False,get_status=lambda:(0,0,0))

    def run_open(self,samples,*,failure=None,expect=None,width=14.345109329783545):
        m=Motor(samples,failure=failure);self.motor=m
        args=dict(config=self.config,monitor=self.monitor,log_path=self.path,clock=self.clock)
        if expect:
            with self.assertRaisesRegex(Exception,expect):opening.open_verified(m,width,**args)
            result=json.loads(self.path.read_text());self.assertFalse(result['success'])
        else:
            result=opening.open_verified(m,width,**args);self.assertTrue(result['success'])
        self.assertLessEqual(sum(e[0]=='command' for e in m.events),1)
        return result

    def test_pilot002_velocity_300_then_normal_completion(self):
        r=self.run_open([(.1,300),(.5,300),(1,0)])
        self.assertEqual(r['samples'][0]['velocity'],300)
        self.assertEqual(r['samples'][-1]['stable_samples'],3)
        self.assertEqual(r['command_count'],1);self.assertEqual(r['final_position'],r['target_position'])
        self.assertIn('command_called_at',r);self.assertIn('completed_at',r)
        self.assertEqual(r['velocity_threshold'],20);self.assertEqual(r['position_threshold'],150)

    def test_initial_zero_does_not_complete_before_motion(self):
        r=self.run_open([(0,0),(0,0),(.2,300),(1,0)])
        self.assertFalse(r['samples'][0]['motion_observed'])
        self.assertEqual(r['samples'][1]['stable_samples'],0)

    def test_initial_zero_even_inside_position_tolerance_requires_motion(self):
        self.config['full_open']=3475
        r=self.run_open([(0,0),(0,0),(0,0),(.5,300),(1,0)])
        self.assertEqual(r['samples'][2]['stable_samples'],0)

    def test_stopped_before_goal_is_failure(self):
        r=self.run_open([(.2,300),(.3,0)],expect='stopped_before_target')
        self.assertTrue(r['failure_torque_off']['success'])
        self.assertEqual(self.motor.events[-1],('off',1))

    def test_no_motion_times_out(self):
        r=self.run_open([(0,0)],expect='opening_timeout')
        self.assertGreaterEqual(r['command_elapsed_s'],r['timeout_s'])

    def test_near_goal_but_continuously_moving_times_out(self):
        self.run_open([(1,300)],expect='opening_timeout')

    def test_interrupted_stable_samples_restart_counter(self):
        r=self.run_open([(.5,300),(1,0),(1,0),(1,25),(1,0)])
        self.assertEqual([s['stable_samples'] for s in r['samples']],[0,1,2,0,1,2,3])

    def test_threshold_boundary_is_not_relaxed(self):
        self.run_open([(1,20)],expect='opening_timeout')

    def test_communication_failure_never_reissues_command(self):
        for failure in ('enable','initial','command','command_return','position','velocity'):
            with self.subTest(failure=failure):
                self.path.unlink(missing_ok=True)
                self.run_open([(.1,300),(1,0)],failure=failure,expect='error|lost|failed')

    def test_monitor_abnormal_during_wait(self):
        self.monitor.is_abnormal=lambda:self.clock.t>=.05
        self.run_open([(.1,300),(1,0)],expect='monitor_abnormal')

    def test_monitor_unready_prevents_device_write(self):
        self.monitor.get_status=lambda:(None,0,0)
        self.run_open([(1,0)],expect='monitor_not_ready')
        self.assertEqual(self.motor.events,[])

    def test_wrong_direction_or_overshoot_halts(self):
        for fraction in (-.2,1.3):
            with self.subTest(fraction=fraction):
                self.path.unlink(missing_ok=True)
                self.run_open([(fraction,300)],expect='outside_commanded_travel')

    def test_second_call_same_attempt_refused_without_write(self):
        self.run_open([(1,0)]);before=list(self.motor.events)
        with self.assertRaisesRegex(opening.OpeningError,'second relative command'):
            opening.open_verified(self.motor,14.,config=self.config,monitor=self.monitor,log_path=self.path,clock=self.clock)
        self.assertEqual(self.motor.events,before)

    def test_journal_failure_before_command_blocks_write(self):
        motor=Motor([(1,0)])
        with patch.object(opening,'atomic_json',side_effect=OSError('disk full')):
            with self.assertRaises(OSError):opening.open_verified(motor,14.,config=self.config,monitor=self.monitor,log_path=self.path,clock=self.clock)
        self.assertEqual(motor.events,[])

    def test_zero_distance_at_limit_needs_stable_samples(self):
        self.config['full_open']=3425
        r=self.run_open([(1,0)])
        self.assertEqual(len(r['samples']),3)

    def test_deadline_includes_read_time(self):
        original=Motor.read_velocity
        def delayed(m,i):
            value=original(m,i);self.clock.t+=100;return value
        with patch.object(Motor,'read_velocity',delayed):
            self.run_open([(1,0)],expect='timeout_during_read')

    def test_position_threshold_boundary_is_not_relaxed(self):
        def position(m,i):
            return m.initial if m.goal is None else m.goal-150
        with patch.object(Motor,'read_position',position):
            self.run_open([(.1,300),(1,0)],expect='stopped_before_target')

    def test_invalid_velocity_cannot_complete(self):
        self.run_open([(1,float('nan'))],expect='invalid_velocity')

    def test_failed_torque_off_is_visible_and_original_failure_propagates(self):
        with patch.object(Motor,'disable_torque',side_effect=OSError('OFF communication failure')):
            r=self.run_open([(.1,300),(.2,0)],expect='stopped_before_target')
        self.assertFalse(r['failure_torque_off']['success'])
        self.assertIn('OFF communication failure',r['failure_torque_off']['error'])

    def test_goal_matches_shared_algorithm_and_clamp(self):
        source=(ROOT/'Dynamixel_win_pro_hand_book/HandBook_Retrieval.py').read_text()
        nodes=[n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name in ('calib_width','open_until_width')]
        tree=ast.Module(body=[ast.parse('from __future__ import annotations').body[0]]+nodes,type_ignores=[])
        c=self.config
        env=dict(math=math,GRIPPER_CALIB_A=c['calib_a'],GRIPPER_CALIB_B=c['calib_b'],
            GRIPPER_THETA_0=c['theta_zero'],GRIPPER_GR=c['gear_ratio'],GRIPPER_R2S=c['rad_to_step'],
            GRIPPER_BL=c['backlash'],GRIPPER_CLOSE=c['close'],GRIPPER_FULL_OPEN=c['full_open'],GRIPPER_ID=1,
            _cancel_grasp_hold=lambda:None,log_dynamixel_voltage=lambda *a,**k:None,
            _dxl_retry=lambda label,fn,**kw:fn())
        exec(compile(tree,'<shared opening AST>','exec'),env)
        for width in (14.345109329783545,25.,60.):
            with self.subTest(width=width),contextlib.redirect_stdout(io.StringIO()):
                old=Motor([(1,0)]);env['open_until_width'](old,width,False)
                self.path.unlink(missing_ok=True);r=self.run_open([(1,0)],width=width)
                self.assertEqual(r['target_position'],old.goal)
                self.assertEqual(r['calibrated_width_mm'],env['calib_width'](width))

    def test_timeout_is_distance_based_not_success_sleep(self):
        short=opening.wait_budget(100,150,20);long=opening.wait_budget(1000,150,20)
        self.assertGreater(long,short)
        self.assertAlmostEqual(long,(1000+300)/(20*.229*4096/60)+.15)


class Integration(unittest.TestCase):
    def setUp(self):
        self.h=harness.Regression();self.h.setUp();self.addCleanup(self.h.doCleanups)

    def adapter(self,samples,*,failure=None):
        motors=[]
        def call(dxl,width,*,gravity,monitor,log_path,opening_context):
            m=Motor(samples,failure=failure);motors.append(m)
            b=backlash.prepare(configuration()['backlash'], **opening_context)
            return opening.open_verified(m,width,config=configuration(),monitor=monitor,log_path=log_path,clock=Clock(),
                effective_backlash_counts=b.get('effective_backlash_counts'),backlash_metadata=b)
        return call,motors

    def test_real_wait_with_300_precedes_tracking_correction_and_insertion(self):
        call,motors=self.adapter([(.1,300),(.5,300),(1,0)])
        r=self.h.run_sequence(opening_fn=call,post_capture=Mock(side_effect=AssertionError('camera')))
        self.assertTrue(any(e[0]=='insert_right' for e in r['motions']))
        self.assertLess(r['callbacks'].index(('opening_complete',)),r['callbacks'].index(('tracker_stop',)))
        self.assertEqual(len(motors),1)
        log=json.loads(next((self.h.out/'trials').glob('*/*/gripper_opening.json')).read_text())
        self.assertTrue(log['success'])

    def test_abnormal_opening_never_corrects_or_inserts_and_preserves_pending(self):
        call,motors=self.adapter([(.1,300),(.2,0)])
        with self.assertRaises(rt.ExperimentHalt):self.h.run_sequence(opening_fn=call,review=False)
        s=rt.Session(self.h.out);s.load();g,=s.pending
        self.assertEqual(len(g['attempts']),1);self.assertEqual(len(s.rows),0)
        a=g['attempts'][0];self.assertIn('stopped_before_target',g['halt_reason'])
        self.assertFalse(any(x['stage']=='inserting' for x in a['details']['execution_stages']))
        self.assertIsNone(a['row']['actual_delta_y_mm'])
        self.assertFalse((Path(a['row']['original_capture_path'])/'tracking/reprojection_y_correction.json').exists())

    def test_tracker_must_still_be_closed_without_photo(self):
        with self.assertRaisesRegex(rt.ExperimentHalt,'Tracking camera did not stop'):
            self.h.run_sequence(scenario='tracking_thread_alive',review=False)
        s=rt.Session(self.h.out);s.load()
        self.assertIsNone(s.pending[0]['attempts'][0]['row']['actual_delta_y_mm'])

    def test_communication_exception_uses_existing_emergency_stop(self):
        call,motors=self.adapter([(.1,300),(1,0)],failure='velocity')
        events=[]
        original=rt.Session.halt
        def halt(session,reason):
            stop=session.stop_fn
            session.stop_fn=lambda:(events.append('emergency_stop'),stop())
            return original(session,reason)
        with patch.object(rt.Session,'halt',halt):
            with self.assertRaises(rt.ExperimentHalt):self.h.run_sequence(opening_fn=call,review=False)
        self.assertEqual(events,['emergency_stop'])
        self.assertEqual(motors[0].events[-1],('off',1))

    def test_opening_on_every_automatic_retry_with_unique_logs(self):
        call,motors=self.adapter([(.1,300),(1,0)])
        r=self.h.run_sequence(opening_fn=call,current_attempts=(1,),empty_attempts=(2,))
        self.assertEqual(len(r['recognitions']),3);self.assertEqual(len(motors),3)
        self.assertEqual(len(list((self.h.out/'trials').glob('*/*/gripper_opening.json'))),3)
        self.assertTrue(all(sum(e[0]=='command' for e in m.events)==1 for m in motors))


if __name__=='__main__': unittest.main()
