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
import post_correction_capture as photo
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

class Photo(unittest.TestCase):
    def exercise(self,*,failure=None,status='completed',thread_live=False):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'tracking/raw').mkdir(parents=True)
            cv2.imwrite(str(root/'tracking/raw/99_final_rgb.png'),np.zeros((3,4,3),np.uint8))
            (root/'tracking/post_reaching_capture.json').write_text(json.dumps({'capture_error':None,'frame_numbers_rgb_depth':[11,12],'capture_timestamp':'before','camera_intrinsics':{'fx':900}}))
            old=(root/'tracking/raw/99_final_rgb.png').read_bytes()
            arm=SimpleNamespace(get_tcp_pose=Mock(side_effect=[[0.,2,0,0,0,0],[0.,4 if failure=='moved' else 2,0,0,0,0]]))
            monitor=SimpleNamespace(is_abnormal=lambda:failure=='monitor',get_status=lambda:(0,0,0))
            def capture(check):
                check()
                if failure=='capture':raise TimeoutError('no fresh image')
                return np.full((3,4,3),100,np.uint8),{'frame_id':23,'acquired_at':'after','camera_intrinsics':{'fx':900}}
            kwargs=dict(arm=arm,monitor=monitor,stopped_check=Mock(),correction_before_pose=[0.]*6,
                planned_delta_y_mm=2.,correction_status=status,tracker=SimpleNamespace(_thread=SimpleNamespace(is_alive=lambda:thread_live)),capture_fn=capture)
            if failure=='save':kwargs['save_fn']=lambda *a:False
            expect_fail=failure or thread_live or status=='failed'
            if expect_fail:
                with self.assertRaises(Exception):photo.capture_post_correction_rgb(root,**kwargs)
            else:photo.capture_post_correction_rgb(root,**kwargs)
            record=json.loads((root/'post_correction/capture.json').read_text())
            self.assertEqual(record['success'],not bool(expect_fail))
            self.assertEqual(old,(root/'tracking/raw/99_final_rgb.png').read_bytes())
            self.assertEqual((root/'post_correction/rgb_after_correction.png').exists(),not bool(expect_fail))
            self.assertGreaterEqual(record['additional_capture_time_s'],0)
            if not expect_fail:
                self.assertEqual(record['actual_tcp_delta_mm_rad'],[0.,2,0,0,0,0])
                self.assertEqual(record['after_capture']['frame_id'],23)
                self.assertEqual(record['commanded_delta_y_mm'],0 if status=='skipped_below_threshold' else 2)
    def test_record_success_and_no_correction_reentry(self):self.exercise()
    def test_record_skipped_small_correction(self):self.exercise(status='skipped_below_threshold')
    def test_failure_never_substitutes_previous_frame(self):
        for failure in ('capture','save','monitor','moved'):
            with self.subTest(failure=failure):self.exercise(failure=failure)
    def test_requires_correction_complete_and_tracking_camera_closed(self):
        self.exercise(status='failed');self.exercise(thread_live=True)

    def test_new_pipeline_three_fresh_frames_repeated_frame_and_timeout(self):
        node=function(SCRIPT/'post_correction_capture.py','_fresh_rgb')
        node.body=[n for n in node.body if not isinstance(n,ast.Import)]
        for kind in ('success','repeat','timeout'):
            count=[0];t=[0.];events=[]
            intr=SimpleNamespace(width=1280,height=720,fx=900,fy=900,ppx=640,ppy=360,model='mock',coeffs=[0.]*5)
            frame=SimpleNamespace(get_frame_number=lambda:1 if kind=='repeat' else count[0],get_data=lambda:np.zeros((720,1280,3),np.uint8),get_profile=lambda:SimpleNamespace(as_video_stream_profile=lambda:SimpleNamespace(get_intrinsics=lambda:intr)),get_timestamp=lambda:100.,get_frame_timestamp_domain=lambda:'hardware_clock')
            def wait(**kw):
                events.append(('wait',kw));count[0]+=1;t[0]+=.1
                if kind=='timeout':raise RuntimeError('mock timeout')
                return SimpleNamespace(get_color_frame=lambda:frame)
            pipe=SimpleNamespace(start=lambda cfg:SimpleNamespace(get_device=lambda:SimpleNamespace(get_info=lambda k:'serial')),wait_for_frames=wait,stop=lambda:events.append(('stop',)))
            rs=SimpleNamespace(pipeline=lambda:pipe,config=lambda:SimpleNamespace(enable_stream=lambda *a:events.append(('stream',a))),stream=SimpleNamespace(color='color'),format=SimpleNamespace(bgr8='bgr8'),camera_info=SimpleNamespace(serial_number='serial'))
            ns=dict(photo.__dict__,rs=rs,time=SimpleNamespace(perf_counter=lambda:t[0],monotonic_ns=lambda:int(t[0]*1e9)))
            exec(compile(ast.Module(body=[node],type_ignores=[]),'<fresh camera mock>','exec'),ns)
            if kind=='success':
                rgb,meta=ns['_fresh_rgb'](lambda:None,timeout_s=.5)
                self.assertEqual(meta['frame_id'],3);self.assertEqual(meta['fresh_frames'],3)
            else:
                with self.assertRaises(photo.PostCorrectionCaptureError):ns['_fresh_rgb'](lambda:None,timeout_s=.5)
            self.assertEqual(events[-1],('stop',))
            self.assertTrue(all(e[1]['timeout_ms']<=100 for e in events if e[0]=='wait'))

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
    def test_photo_failure_blocks_insertion_and_automatic_retry(self):
        import test_retrieval_100test as harness
        h=harness.Regression();h.setUp()
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                result=h.run_sequence(post_capture=Mock(side_effect=photo.PostCorrectionCaptureError('new frame unavailable')),review=False)
            self.assertEqual(len(result['recognitions']),1)
            self.assertFalse(any(e[0] in ('insert_right','insert_left','post_grasp_right','post_grasp_left') for e in result['motions']))
            self.assertTrue(result['session'].pending)
            self.assertFalse((h.out/'results.csv').exists())
            self.assertIn('new frame unavailable',json.dumps(result['session'].pending))
        finally:h.doCleanups()

    def test_photo_order_after_arrival_and_before_insertion(self):
        source=(SCRIPT/'retrieval_100test_worker.py').read_text()
        a=source.index('corrected_pose = np.asarray(arm.get_tcp_pose')
        b=source.index('Y correction target mismatch')
        c=source.index('post_capture = capture_post_correction_rgb(')
        d=source.index('insert_result = arm.moveL_to_insert_right_with_current_monitor(')
        self.assertLess(a,b);self.assertLess(b,c);self.assertLess(c,d)
        self.assertIn("correction_before_pose=attempt_log.correction.get('pose_before_mm_rad')",source)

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
