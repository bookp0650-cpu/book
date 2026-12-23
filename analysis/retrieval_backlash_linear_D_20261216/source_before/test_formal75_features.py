"""Formal75 changes, hardware-free AST/mocks. Real SDK imports are forbidden by runner."""
import ast
import contextlib
import csv
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import numpy as np
import cv2
import experiment_logs as logs
import experiment_runtime as rt
import retrieval_100test as cli
import test_ocr_lifecycle as lifecycle
import test_progress_gaps as gaps

SCRIPT=Path(__file__).parent
ROOT=SCRIPT.parents[4]

def function(path,name):
    return next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name==name)

class Evidence(unittest.TestCase):
    def test_baselines_match_immutable_frozen_manifest(self):
        frozen=json.loads((ROOT/'captures/thesis/manip_100test_75mm_20261211/experiment_conditions.json').read_text())['conditions']['source_sha256']
        for name,meta in json.loads((SCRIPT/'baseline/manifest.json').read_text()).items():
            self.assertEqual(hashlib.sha256((SCRIPT/'baseline'/name).read_bytes()).hexdigest(),meta['sha256'])
            self.assertEqual(meta['sha256'],frozen[meta['frozen_manifest_key']])

    def test_private_recognition_computations_identical_to_common(self):
        for local,common in [('experiment_width.py','get_book_points_sam3_refined_sam2_width.py'),('experiment_median.py','get_book_points_sam3_refined_median_depth.py')]:
            # Check every function/class, constants and executable statement.
            # Only imports and relocated PROJECT_ROOT are permitted to differ.
            def normalized(path):
                tree=ast.parse(path.read_text())
                tree.body=[n for n in tree.body if not isinstance(n,(ast.Import,ast.ImportFrom)) and not (isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='PROJECT_ROOT' for t in n.targets))]
                class RelativeImports(ast.NodeTransformer):
                    def visit_ImportFrom(self,n):
                        if n.level:
                            n.module='detection.pro_handbook.sam_py_demo.'+n.module;n.level=0
                        return n
                return ast.dump(RelativeImports().visit(tree))
            self.assertEqual(normalized(SCRIPT/local),normalized(ROOT/'detection/pro_handbook/sam_py_demo'/common))
        source=(SCRIPT/'experiment_median.py').read_text()
        self.assertLess(source.index('current.start_ocr_subprocess(shot_dir)'),source.index('current.wait_ocr_subprocess('))
        bridge=(SCRIPT/'experiment_ocr_bridge.py').read_text()
        self.assertIn('from experiment_ocr_client import start_book_ocr, wait_book_ocr',bridge)
        self.assertNotIn('setattr',bridge)

class Hand(unittest.TestCase):
    def run_grasp(self,path,failure=None):
        events=[];clock=[0.]
        def call(name,value=None):
            def f(*args):
                events.append((name,args))
                if name==failure:raise OSError('mock '+name)
                return value
            return f
        def sleep(sec):clock[0]+=sec;events.append(('sleep',sec))
        motor=SimpleNamespace(enable_torque=call('enable'),disable_torque=call('off'),write_position=call('write'),read_velocity=call('velocity',0),read_position=call('position',3500))
        ns={'time':SimpleNamespace(sleep=sleep,monotonic=lambda:clock[0]),'GRIPPER_ID':1,'GRIPPER_CLOSE':3700,
            'GRIPPER_FULL_OPEN':4500,'POSITION_THRESHOLD':10,'VELOCITY_THRESHOLD':5,'DXL_MONITOR_INTERVAL_SEC':.05,
            '_DXL_IO_LOCK':threading.RLock(),'_dxl_retry':lambda name,fn,**kw:fn(),
            '_cancel_grasp_hold':Mock(side_effect=AssertionError('timer API called')),
            '_start_grasp_hold':Mock(side_effect=AssertionError('timer API called'))}
        tree=ast.Module(body=[ast.parse('from __future__ import annotations').body[0],function(path,'grasp')],type_ignores=[])
        exec(compile(tree,str(path),'exec'),ns)
        with contextlib.redirect_stdout(io.StringIO()):
            try:result=ns['grasp'](motor)
            except BaseException as exc:result=exc
        return events,result

    def test_roc_success_trace_and_no_timer(self):
        roc=ROOT/'backups/roc_full_code_20261116_formal/Dynamixel_win_pro_hand_book/HandBook_Retrieval.py'
        self.assertEqual(hashlib.sha256(roc.read_bytes()).hexdigest(),'1dd26b01bbe52e82b443d7e7261b4b81df4c018258e1607061b47c4f1c6d9d52')
        old,r1=self.run_grasp(roc);new,r2=self.run_grasp(SCRIPT/'experiment_hand.py')
        self.assertEqual(old,new);self.assertEqual([e[0] for e in new],['enable','write','sleep','velocity','position','off'])
        for key in ('position','velocity','reason'):self.assertEqual(r1[key],r2[key])
        self.assertFalse(any(isinstance(n,ast.Attribute) and n.attr=='Timer' for n in ast.walk(ast.parse((SCRIPT/'experiment_hand.py').read_text()))))

    def test_off_failure_propagates_after_cleanup_retry(self):
        events,result=self.run_grasp(SCRIPT/'experiment_hand.py','off')
        self.assertIsInstance(result,OSError);self.assertEqual(sum(e[0]=='off' for e in events),2)

    def test_read_or_command_failure_preserves_current_cleanup(self):
        for failure in ('enable','write','velocity','position'):
            with self.subTest(failure=failure):
                events,result=self.run_grasp(SCRIPT/'experiment_hand.py',failure)
                self.assertIsInstance(result,OSError);self.assertEqual(events[-1][0],'off')

    def test_common_three_seconds_unmodified(self):
        source=ROOT/'Dynamixel_win_pro_hand_book/HandBook_Retrieval.py'
        self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(),'65449354048e533192ee5eb922936d68ea6e2e3ccb936b851d6353bccb9f1600')
        # Execute the existing asynchronous code with fake timers/motors.
        spec=importlib.util.spec_from_file_location('audit_hand',ROOT/'analysis/retrieval_75mm_hand_ocr_audit_20261215/hand_mocks.py')
        m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
        env=m.load();motor=m.Motor()
        with contextlib.redirect_stdout(io.StringIO()):env['grasp'](motor)
        self.assertTrue(motor.torque);self.assertEqual(env['_GRASP_HOLD_TIMER'].sec,3.)

class OCRFailure(lifecycle.ClientLifecycle):
    def test_termination_failure_blocks_new_worker_and_preserves_reference(self):
        m,events,procs,response,sockets=self.setup_client()
        job=m.start_book_ocr(Path('/tmp/case'));p=procs[0]
        p.terminate=Mock(side_effect=PermissionError('mock stop denied'))
        with self.assertRaises(m.OCRWorkerShutdownError):m.wait_book_ocr(job,timeout=120)
        self.assertIs(m._worker_proc,p)
        with self.assertRaises(m.OCRWorkerShutdownError):m.start_book_ocr(Path('/tmp/retry'))
        self.assertEqual(len(procs),1)
        p.code=-9;m.shutdown_ocr_worker();self.assertIsNone(m._worker_proc)
        m.start_book_ocr(Path('/tmp/retry'));self.assertEqual(len(procs),2);m.shutdown_ocr_worker()

    def test_kill_timeout_keeps_owner_and_blocks_replacement(self):
        m,events,procs,_,_=self.setup_client();m.start_book_ocr(Path('/tmp/case'));p=procs[0]
        p.timeout_terminate=True;p.kill=Mock()
        with self.assertRaises(m.OCRWorkerShutdownError):m.shutdown_ocr_worker()
        self.assertIs(m._worker_proc,p);p.kill.assert_called_once()
        with self.assertRaises(m.OCRWorkerShutdownError):m.ensure_ocr_worker()
        self.assertEqual(len(procs),1)

    def test_journal_survives_parent_and_never_signals_previous_process(self):
        m,events,procs,_,_=self.setup_client()
        with tempfile.TemporaryDirectory() as tmp,patch.object(logs,'_ROOT',None):
            m._process_identity=lambda pid:'1234'
            m.configure_owner(tmp);m.start_book_ocr(Path(tmp)/'case')
            procs[0].terminate=Mock(side_effect=OSError('failed'))
            with self.assertRaises(m.OCRWorkerShutdownError):m.shutdown_ocr_worker()
            record=json.loads((Path(tmp)/'logs/ocr_worker_owner.json').read_text())
            self.assertEqual(record['status'],'shutdown_unconfirmed')
            m._worker_proc=None
            with self.assertRaises(m.OCRWorkerShutdownError):m.ensure_ocr_worker()
            self.assertEqual(len(procs),1)
            self.assertIn('ocr_shutdown_unconfirmed',(Path(tmp)/'logs/ocr_lifecycle.jsonl').read_text())
            # PID reuse is not treated as our child and is never signalled.
            m._process_identity=lambda pid:'5678';m._assert_no_unresolved_worker()

    def test_full_worker_environment_paths_and_book_algorithm_match_history(self):
        a,*_=self.setup_client(lifecycle.HISTORICAL);b,*_=self.setup_client()
        self.assertEqual(a._build_worker_env(),b._build_worker_env())
        for name in ('OCR_PY','OCR_DIR','OCR_WORKER_SCRIPT'):
            self.assertEqual(getattr(a,name),getattr(b,name))
        current=ROOT/'detection/pro_handbook/sam_py_demo/OCR/paddle_ocr_worker.py'
        old=current.with_name('paddle_ocr_worker.py.bak.20261212_174535')
        self.assertEqual(ast.dump(function(current,'run_book_ocr')),ast.dump(function(old,'run_book_ocr')))
        saved=json.loads((ROOT/'analysis/recognition_offline_75mm_20261211/source_comparison.json').read_text())['sources']
        for path in (lifecycle.HISTORICAL,old):
            key=str(path).split('.bak.')[0]
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),saved[key]['actual'])
        tilted=ROOT/'detection/pro_handbook/sam_py_demo/OCR/only_one_tilted.py'
        self.assertEqual(hashlib.sha256(tilted.read_bytes()).hexdigest(),saved[str(tilted)]['actual'])

    def test_emergency_signals_only_current_owned_child(self):
        m,events,procs,_,_=self.setup_client();m.abort_owned_worker();self.assertFalse(events)
        m.start_book_ocr(Path('/tmp/case'));m.abort_owned_worker()
        self.assertIn(('kill',100),events);self.assertIs(m._worker_proc,procs[0])
        m.shutdown_ocr_worker();self.assertIsNone(m._worker_proc)

class PhotoDisabled(unittest.TestCase):
    def test_capture_not_imported_or_called(self):
        source=(SCRIPT/'retrieval_100test_worker.py').read_text()
        self.assertNotIn('capture_post_correction_rgb',source)
        self.assertNotIn('from post_correction_capture',source)

    def test_disabled_is_not_failure(self):
        h=self._harness();result=h.run_sequence()
        details=result['attempts'][0].entry['details']['post_correction_capture']
        self.assertEqual(details['status'],'disabled_by_protocol')
        self.assertFalse(details['enabled']);self.assertIsNone(details['additional_capture_time_s'])
        self.assertNotIn('error',details)

    def _harness(self):
        import test_retrieval_100test as harness
        h=harness.Regression();h.setUp();self.addCleanup(h.doCleanups);return h

    def test_camera_failure_trap_never_called(self):
        trap=Mock(side_effect=AssertionError('additional camera must never start'))
        self._harness().run_sequence(post_capture=trap);trap.assert_not_called()

    def test_no_post_correction_image_or_directory(self):
        h=self._harness();h.run_sequence()
        self.assertFalse(list(h.root.rglob('rgb_after_correction.png')))
        self.assertFalse(list(h.root.rglob('post_correction')))

    def test_small_correction_keeps_stop_check_without_camera(self):
        trap=Mock(side_effect=AssertionError('camera'))
        r=self._harness().run_sequence(gap=.01,post_capture=trap)
        trap.assert_not_called()
        self.assertEqual(r['attempts'][0].row['correction_status'],'skipped_below_threshold')
        self.assertIn(('verified_stopped',),r['callbacks'])

class Pause(unittest.TestCase):
    def test_q_after_020_commits_then_restoration_resumes_021(self):
        fixture=gaps.GapProgress();fixture.setUp()
        try:
            s=fixture.seed(range(1,20));s.input_fn=lambda p:'Y' if '[Y/N]' in p else 'q'
            with self.assertRaises(rt.ExperimentPaused):fixture.attempt(s).finish()
            restored=rt.Session(fixture.root,stopped_check=Mock());restored.load()
            self.assertEqual(len(restored.rows),20);self.assertEqual(restored.needs_restoration['trial_id'],'020')
            self.assertEqual(restored.next_plan['trial_id'],'021');self.assertIsNone(restored.active)
            self.assertFalse(any(p.name.startswith('021') for p in (fixture.root/'trials').iterdir()))
            with self.assertRaises(RuntimeError):restored.preflight()
            restored.input_fn=lambda p:'';restored.confirm_restored(restored.needs_restoration)
            restored.preflight();self.assertIsNone(restored.needs_restoration)
            self.assertEqual(fixture.attempt(restored).row['trial_id'],'021')
        finally:fixture.doCleanups()

    def test_mock_worker_normal_exit_waited_and_lock_inode_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'results';child=None
            with rt.Session(root) as s:
                inode=(root/'.experiment.lock').stat().st_ino
                real_popen=subprocess.Popen
                def spawn(*args,**kwargs):
                    nonlocal child
                    # Real OS child, no project imports, no hardware, owns inherited lock.
                    child=real_popen([sys.executable,'-c','import sys; sys.exit(0)'],env=kwargs['env'],pass_fds=kwargs['pass_fds'])
                    return child
                with patch.object(cli.conditions,'validate_prepared'),patch.object(cli.conditions,'record_launch'),patch.object(s,'preflight'),patch.object(cli.subprocess,'Popen',side_effect=spawn):
                    self.assertEqual(cli.run_worker(s),0)
                self.assertEqual(child.poll(),0)
            self.assertEqual((root/'.experiment.lock').stat().st_ino,inode)
            with rt.Session(root):pass # No leftover worker-held flock / BlockingIOError.

class Integration(unittest.TestCase):
    def test_unconfirmed_opening_blocks_insertion_and_automatic_retry(self):
        import test_retrieval_100test as harness
        h=harness.Regression();h.setUp()
        try:
            with self.assertRaises(rt.ExperimentHalt):
                h.run_sequence(opening_fn=lambda *a,**k:{'success':False,'status':'waiting'},review=False)
            s=rt.Session(h.out);s.load()
            self.assertEqual(len(s.pending),1)
            self.assertIn('Hand opening failed',s.pending[0]['halt_reason'])
            self.assertFalse((h.out/'results.csv').exists())
        finally:h.doCleanups()

    def test_opening_and_safety_gate_order(self):
        source=(SCRIPT/'retrieval_100test_worker.py').read_text()
        opening=source.index('opening = HandBook_retrieval.open_until_width(')
        tracking=source.index('tracking_result = tracker.stop()')
        correction=source.index('corrected_pose = np.asarray(arm.get_tcp_pose')
        gate=source.index('_EXPERIMENT.checked_stopped()',correction)
        inserting=source.index('insert_result = arm.moveL_to_insert_right_with_current_monitor(')
        self.assertLess(opening,tracking);self.assertLess(tracking,correction)
        self.assertLess(correction,gate);self.assertLess(gate,inserting)
        self.assertIn('time.sleep(1.0)',source[gate:inserting])

    def test_pause_unwinds_existing_worker_cleanup(self):
        import experiment_shutdown
        main=function(SCRIPT/'retrieval_100test_worker.py','main')
        old=function(SCRIPT/'baseline/retrieval_100test_worker.py','main')
        def cleanup(n):return next(x.finalbody for x in n.body if isinstance(x,ast.Try) and x.finalbody)
        traces=[]
        with tempfile.TemporaryDirectory() as tmp:
            for body in (cleanup(old),cleanup(main)):
                events=[]
                env=dict(HandMotors_retrieval=SimpleNamespace(disable_torque=lambda i:events.append('off'),close_port=lambda:events.append('close')),
                    HandBook_retrieval=SimpleNamespace(GRIPPER_ID=1),tp=SimpleNamespace(destroy_node=lambda:events.append('destroy_tp')),
                    node=SimpleNamespace(get_logger=lambda:SimpleNamespace(info=lambda s:None),destroy_node=lambda:events.append('destroy_node')),
                    rclpy=SimpleNamespace(shutdown=lambda:events.append('ros_shutdown')),
                    _EXPERIMENT=SimpleNamespace(root=tmp),cleanup_main=experiment_shutdown.cleanup_main)
                with self.assertRaises(rt.ExperimentPaused):
                    try:raise rt.ExperimentPaused()
                    finally:exec(compile(ast.Module(body=body,type_ignores=[]),'<cleanup>','exec'),env)
                traces.append(events)
            self.assertEqual(traces[0],traces[1])
            self.assertEqual(traces[1],['off','close','destroy_tp','destroy_node','ros_shutdown'])
            record=json.loads(next((Path(tmp)/'logs/shutdown').glob('main_*.json')).read_text())
            self.assertTrue(record['success'])

    def test_emergency_preserves_arm_stop_when_private_cleanup_fails(self):
        events=[]
        def fail(label):
            events.append(label);raise OSError(label)
        env=dict(arm=SimpleNamespace(emergency_stop=lambda:events.append('arm_stop')),
            _formal_hand=SimpleNamespace(disable_torque=lambda i:fail('hand_off')),
            HandBook_retrieval=SimpleNamespace(GRIPPER_ID=1),
            experiment_ocr_client=SimpleNamespace(abort_owned_worker=lambda:fail('ocr_abort')),
            _sam3_service_session=SimpleNamespace(stop_if_owned=lambda:events.append('service_owned_only')),
            os=SimpleNamespace(_exit=lambda code:events.append(('exit',code))))
        node=function(SCRIPT/'retrieval_100test_worker.py','sigint_handler')
        exec(compile(ast.Module(body=[node],type_ignores=[]),'<emergency>','exec'),env)
        with contextlib.redirect_stdout(io.StringIO()):env['sigint_handler'](2,None)
        self.assertEqual(events,['arm_stop','hand_off','ocr_abort','service_owned_only',('exit',1)])

class Logs(unittest.TestCase):
    def test_csv_three_paths_are_private_and_no_fallback(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(logs,'_ROOT',None):
            with self.assertRaises(RuntimeError):logs.log_path('retrieval_log.csv')
            logs.configure(tmp)
            for name in ('retrieval_log.csv','j1_current_summary.csv','j1_current_summary_v2.csv'):
                path=logs.append_csv(name,['x'],[1]);logs.append_csv(name,['x'],[2])
                self.assertTrue(path.is_relative_to(tmp));self.assertEqual(list(csv.reader(path.open())),[['x'],['1'],['2']])
            with self.assertRaises(ValueError):logs.log_path('../../escape.csv')
            body=ast.unparse(function(SCRIPT/'retrieval_100test_worker.py','write_log'))
            self.assertIn("experiment_logs.append_csv('retrieval_log.csv'",body)
            for forbidden in ('ods','open(', 'config['):self.assertNotIn(forbidden,body)

if __name__=='__main__':unittest.main()
