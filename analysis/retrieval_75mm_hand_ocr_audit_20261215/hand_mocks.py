"""Execute AST-extracted production hand functions against fake motors/timers only."""
import ast, contextlib, io, json, math, threading, time, unittest
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[2]
HAND=ROOT/'Dynamixel_win_pro_hand_book/HandBook_Retrieval.py'

class Timer:
    def __init__(self, sec, fn): self.sec,self.fn,self.cancelled,self.started=sec,fn,False,False
    def start(self): self.started=True
    def cancel(self): self.cancelled=True
    def fire(self): self.fn()  # Deliberately run even a canceled callback to exercise the identity guard.

class Motor:
    def __init__(self):
        self.events=[];self.goal=3500;self.torque=False;self.closed=False;self.fail=''
    def enable_torque(self, ident): self.events.append('enable');self.torque=True
    def disable_torque(self, ident):
        self.events.append('off')
        if self.closed or self.fail=='off': raise OSError('mock OFF communication failure')
        self.torque=False
    def write_position(self, ident, goal):
        self.events.append(('write',goal))
        if self.fail=='write':raise OSError('mock write failure')
        self.goal=goal
    def read_velocity(self, ident):
        if self.fail=='velocity':raise OSError('mock read failure')
        return 0
    def read_position(self, ident):return 3500
    def _read4(self,*args):
        self.events.append('read_goal')
        if self.closed or self.fail=='goal':raise OSError('mock goal read failure')
        return self.goal
    def close_port(self):self.closed=True;self.events.append('close')
    def reopen_port(self,**kwargs):self.events.append('reopen')


def load():
    names={'_dxl_retry','_cancel_grasp_hold','_start_grasp_hold','grasp','open_until_full','open_until_width'}
    nodes=[n for n in ast.parse(HAND.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names]
    future=ast.parse('from __future__ import annotations').body[0]
    env=dict(math=math,threading=SimpleNamespace(Timer=Timer),time=SimpleNamespace(sleep=lambda s:None,monotonic=time.monotonic),
        _DXL_IO_LOCK=threading.RLock(),_GRASP_HOLD_TIMER=None,GRASP_HOLD_SEC=3.,GRIPPER_ID=1,
        GRIPPER_CLOSE=3700,GRIPPER_FULL_OPEN=4500,VELOCITY_THRESHOLD=5,POSITION_THRESHOLD=10,
        DXL_RETRIES=1,DXL_RETRY_WAIT_SEC=0,DXL_MONITOR_INTERVAL_SEC=.05,
        GRIPPER_THETA_0=0,GRIPPER_GR=1,GRIPPER_R2S=100,GRIPPER_BL=0,
        calib_width=lambda w:w,log_dynamixel_voltage=lambda *a,**k:None,_log_exception_voltage=lambda *a,**k:None)
    exec(compile(ast.Module(body=[future]+nodes,type_ignores=[]),str(HAND),'exec'),env)
    return env

class HandTests(unittest.TestCase):
    def setUp(self):
        self.e=load();self.d=Motor();self.stdout=io.StringIO()
        self.cm=contextlib.redirect_stdout(self.stdout);self.cm.__enter__();self.addCleanup(self.cm.__exit__,None,None,None)
    def grasp(self):
        result=self.e['grasp'](self.d);return result,self.e['_GRASP_HOLD_TIMER']
    def test_detect_holds_position_returns_before_three_seconds_then_off(self):
        r,t=self.grasp();self.assertEqual(r['position'],3500);self.assertTrue(self.d.torque)
        self.assertEqual(self.d.goal,3500);self.assertEqual(t.sec,3.);self.assertTrue(t.daemon)
        self.assertNotIn('off',self.d.events);t.fire();self.assertFalse(self.d.torque)
    def test_cancel_before_width_open_blocks_old_callback(self):
        _,t=self.grasp();self.e['open_until_width'](self.d,15,worker_mode=True)
        before=list(self.d.events);t.fire();self.assertEqual(before,self.d.events);self.assertTrue(t.cancelled)
    def test_cancel_before_full_open_blocks_old_callback(self):
        _,t=self.grasp();self.e['open_until_full'](self.d,asynchronous=True,worker_mode=True)
        before=list(self.d.events);t.fire();self.assertEqual(before,self.d.events)
    def test_next_grasp_same_position_cannot_be_released_by_old_timer(self):
        _,old=self.grasp();_,new=self.grasp();old.fire()
        self.assertTrue(self.d.torque);self.assertIs(self.e['_GRASP_HOLD_TIMER'],new)
        new.fire();self.assertFalse(self.d.torque)
    def test_callback_waiting_for_lock_is_invalidated_by_cancel(self):
        _,old=self.grasp();done=threading.Event()
        with self.e['_DXL_IO_LOCK']:
            thread=threading.Thread(target=lambda:(old.fire(),done.set()));thread.start()
            self.e['_cancel_grasp_hold']()
        thread.join(2);self.assertTrue(done.is_set());self.assertTrue(self.d.torque)
    def test_callback_already_running_finishes_before_new_full_open(self):
        _,old=self.grasp();inside=threading.Event();release=threading.Event();opened=threading.Event()
        read=self.d._read4
        def held_read(*a):inside.set();release.wait(2);return read(*a)
        self.d._read4=held_read
        timer=threading.Thread(target=old.fire);timer.start();self.assertTrue(inside.wait(2))
        def op():self.e['open_until_full'](self.d,asynchronous=True);opened.set()
        command=threading.Thread(target=op);command.start();self.assertFalse(opened.wait(.03))
        release.set();timer.join(2);command.join(2);self.assertTrue(opened.is_set());self.assertTrue(self.d.torque)
        self.assertLess(self.d.events.index('off'),len(self.d.events)-2)
    def test_changed_goal_skips_off_but_leaves_torque_on(self):
        _,old=self.grasp();self.d.goal=4000;old.fire();self.assertTrue(self.d.torque)
        self.assertIsNone(self.e['_GRASP_HOLD_TIMER']);self.assertIn('release skipped',self.stdout.getvalue())
    def test_timer_can_release_during_long_extraction_or_empty_retry_retreat(self):
        _,t=self.grasp();self.d.events.append('arm_motion_still_active');t.fire()
        self.assertFalse(self.d.torque)  # There is no extraction-completion dependency.
    def test_off_and_goal_read_errors_are_print_only_and_clear_timer(self):
        for error in ('off','goal'):
            self.e=load();self.d=Motor();_,t=self.grasp();self.d.fail=error
            t.fire();self.assertTrue(self.d.torque);self.assertIsNone(self.e['_GRASP_HOLD_TIMER'])
        self.assertIn('Torque OFF not confirmed',self.stdout.getvalue())
    def test_synchronous_grasp_error_cancels_and_attempts_off_then_raises(self):
        _,t=self.grasp();self.d.fail='velocity'
        with self.assertRaises(RuntimeError):self.e['grasp'](self.d)
        self.assertTrue(t.cancelled);self.assertFalse(self.d.torque);self.assertIsNone(self.e['_GRASP_HOLD_TIMER'])
    def test_current_monitor_retry_new_grasp_cancels_prior_hold(self):
        _,old=self.grasp();self.d.events.extend(['J1_threshold','arm_stop','arm_retreat'])
        _,new=self.grasp();old.fire();self.assertTrue(self.d.torque);new.fire();self.assertFalse(self.d.torque)
    def test_worker_style_close_does_not_cancel_timer(self):
        _,t=self.grasp();self.d.disable_torque(1);self.d.close_port();t.fire()
        self.assertIn('Torque OFF not confirmed',self.stdout.getvalue())
    def test_worker_sigint_does_not_call_hand_cleanup(self):
        p=ROOT/'captures/thesis/manip_100test/script/retrieval_100test_worker.py'
        n=next(n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='sigint_handler')
        _,timer=self.grasp();events=[]
        class Exit(BaseException):pass
        def exit(code):events.append('os._exit');raise Exit()
        env={'arm':SimpleNamespace(emergency_stop=lambda:events.append('arm_stop')),'os':SimpleNamespace(_exit=exit)}
        exec(compile(ast.Module(body=[n],type_ignores=[]),str(p),'exec'),env)
        with self.assertRaises(Exit):env[n.name](2,None)
        self.assertEqual(events,['arm_stop','os._exit']);self.assertTrue(self.d.torque);self.assertFalse(timer.cancelled)
    def test_same_connection_driver_serializes_transactions(self):
        p=ROOT/'Dynamixel_win_pro_hand_book/dynamixel_cross_platform.py'
        tree=ast.parse(p.read_text());decorator=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_serialized_io')
        from functools import wraps
        env={'wraps':wraps};exec(compile(ast.Module(body=[decorator],type_ignores=[]),str(p),'exec'),env)
        active=0;peak=0;guard=threading.Lock()
        def op(self):
            nonlocal active,peak
            with guard:active+=1;peak=max(peak,active)
            time.sleep(.01)
            with guard:active-=1
        obj=SimpleNamespace(_io_lock=threading.RLock());wrapped=env['_serialized_io'](op)
        ts=[threading.Thread(target=wrapped,args=(obj,)) for _ in range(4)]
        for t in ts:t.start()
        for t in ts:t.join(2)
        self.assertEqual(peak,1)
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Dynamixel')
        for name in ('_read4','_write1','_write4','close_port','reopen_port'):
            fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name==name)
            self.assertIn('_serialized_io',[ast.unparse(d) for d in fn.decorator_list])

if __name__=='__main__':unittest.main(verbosity=2)
