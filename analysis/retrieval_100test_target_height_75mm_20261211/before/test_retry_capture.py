"""Offline retry sequence, arrival gate and capture-provenance tests."""
import ast
import contextlib
from datetime import datetime
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import retry_capture as rc
import test_retrieval_100test as harness

SCRIPT=Path(__file__).resolve().parent
ROOT=SCRIPT.parents[3]

class RetrySequence(unittest.TestCase):
    def new_harness(self):
        h=harness.Regression(methodName='runTest');h.setUp();self.addCleanup(h.doCleanups)
        return h

    def test_both_retry_routes_retreat_return_recapture_order(self):
        for reason,prefix in [('current_threshold','current'),('empty_grasp','empty')]:
            with self.subTest(reason=reason):
                h=self.new_harness();r=h.run_sequence(scenario=prefix+'_retry')
                self.assertEqual(len(r['recognitions']),2)
                np.testing.assert_array_equal(r['recognitions'][0]['pose'],r['recognitions'][1]['pose'])
                self.assertEqual(len(r['retry_move_indices']),1)
                events=r['callbacks'];retreat=next(i for i,e in enumerate(events) if e[0]=='original_retreat_completed')
                returning=next(i for i,e in enumerate(events) if e==('safe_motion','retry_capture_return'))
                capture=[i for i,e in enumerate(events) if e[0]=='recognize']
                self.assertLess(retreat,returning);self.assertLess(returning,capture[1])
                if prefix=='current':self.assertLess(events.index(('original_stop',)),retreat)
                manual=[i for i,e in enumerate(events) if e[0]=='input' and '[Y/N]' in e[1]]
                self.assertEqual(len(manual),1);self.assertGreater(manual[0],capture[1])
                paths=[Path(row['capture_path']) for row in h.attempt_rows()]
                records=[json.loads((p/'recognition_capture.json').read_text()) for p in paths]
                self.assertNotEqual(records[0]['capture_request_id'],records[1]['capture_request_id'])
                self.assertNotEqual(records[0]['artifacts']['after_init_rgb.png']['sha256'],records[1]['artifacts']['after_init_rgb.png']['sha256'])
                self.assertNotEqual(records[0]['artifacts']['after_init_depth.npy']['sha256'],records[1]['artifacts']['after_init_depth.npy']['sha256'])
                self.assertEqual(records[1]['retry_reason'],reason)
                self.assertEqual(records[1]['recognition_time_s'],7.)
                data=json.loads((paths[1]/'retry_capture_return.json').read_text())
                self.assertEqual(data['status'],'completed')
                self.assertEqual(data['source_attempt_id'],1)
                self.assertNotEqual(data['pose_before_mm_rad'],data['pose_after_mm_rad'])
                self.assertEqual(data['pose_after_mm_rad'],r['recognitions'][0]['pose'].tolist())
                self.assertAlmostEqual(data['capture_return_time_s'],1.3)
                self.assertFalse((paths[0]/'retry_capture_return.json').exists())
                targets=[json.loads((p/'experiment_tcp_target.json').read_text()) for p in paths]
                self.assertNotEqual(targets[0]['xyz_mm'],targets[1]['xyz_mm'])
                self.assertNotEqual(targets[0]['adjusted_roll_deg'],targets[1]['adjusted_roll_deg'])
                # Every attempt owns its own tracker, correction state and artifacts.
                self.assertIsNot(r['attempts'][0].tracker,r['attempts'][1].tracker)
                self.assertIsNot(r['attempts'][0].correction,r['attempts'][1].correction)
                self.assertEqual(len(h.rows()),1)

    def test_failed_return_never_recognizes_or_inserts_again(self):
        for prefix in ('current','empty'):
            for failure in ('return_position_mismatch','return_orientation_mismatch','return_nonfinite',
                            'return_sdk_error','return_exception','return_skipped','monitor_abnormal','monitor_unready'):
                with self.subTest(prefix=prefix,failure=failure):
                    h=self.new_harness();r=h.run_sequence(scenario=f'{prefix}_retry_{failure}',answers=['N'])
                    self.assertEqual(len(r['recognitions']),1)
                    self.assertEqual(r['motions'].count(('insert_right',)),1)
                    rows=h.attempt_rows();self.assertEqual(len(rows),2)
                    self.assertIn(rows[-1]['program_status'],('retry_capture_return_failed','safe_stop'))
                    data=json.loads((Path(rows[-1]['capture_path'])/'retry_capture_return.json').read_text())
                    self.assertEqual(data['status'],'failed')
                    self.assertFalse((Path(rows[-1]['capture_path'])/'after_init_rgb.png').exists())
                    self.assertEqual(rows[-1]['recognition_time_s'],'')

    def test_retry_limit_four_and_three_capture_returns(self):
        for reason in ('current','empty'):
            with self.subTest(reason=reason):
                h=self.new_harness();r=h.run_sequence(scenario=reason+'_exhausted',answers=['N'])
                self.assertEqual(len(r['recognitions']),4)
                self.assertEqual(len(r['retry_move_indices']),3)
                self.assertEqual(len(h.attempt_rows()),4)
                self.assertEqual(h.rows()[0]['retry_count'],'3')
                self.assertEqual(sum(e[0]=='input' and '[Y/N]' in e[1] for e in r['callbacks']),1)

    def test_stale_capture_request_blocks_second_reaching(self):
        for prefix in ('current','empty'):
            with self.subTest(prefix=prefix):
                h=self.new_harness();r=h.run_sequence(scenario=prefix+'_retry_stale_metadata',answers=['N'])
                self.assertEqual(len(r['recognitions']),2)
                self.assertEqual(sum(e[0]=='reach' for e in r['motions']),1)
                self.assertEqual(h.attempt_rows()[-1]['program_status'],'recognition_failed')

    def test_capture_path_reuse_is_blocked_without_overwrite(self):
        h=self.new_harness();session=h.fresh();log=h.dummy(session)
        before=(log.shot_dir/'rgb.bin').read_bytes()
        with contextlib.redirect_stdout(io.StringIO()),self.assertRaises(harness.rt.ExperimentHalt):log.begin_capture()
        self.assertEqual((log.shot_dir/'rgb.bin').read_bytes(),before)

class ReturnGate(unittest.TestCase):
    def test_unfinished_retreat_blocks_new_move(self):
        for pose in ([110.,200.,300.,0.,0.,0.],[100.,200.,300.,.1,0.,0.]):
            records=[];moves=[]
            arm=SimpleNamespace(get_tcp_pose=lambda **k:pose,_moveL=lambda *a,**k:moves.append(a))
            monitor=SimpleNamespace(is_abnormal=lambda:False,get_status=lambda:(0,0,0))
            target=[100.,200.,300.,0.,0.,0.]
            with self.assertRaises(RuntimeError):rc.return_to_initial_capture(arm,monitor,lambda f,*a:f(),target,
                {'retry_reason':'current_threshold','retreat_target_pose_mm_rad':target},lambda:None,records.append)
            self.assertEqual(moves,[]);self.assertEqual(records[0]['status'],'failed')

    def test_stopped_verification_failure_blocks_move(self):
        moves=[];records=[]
        arm=SimpleNamespace(_moveL=lambda *a,**k:moves.append(a))
        monitor=SimpleNamespace(is_abnormal=lambda:False,get_status=lambda:(0,0,0))
        def failed():raise RuntimeError('still moving')
        with self.assertRaises(RuntimeError):rc.return_to_initial_capture(arm,monitor,lambda f,*a:f(),[0.]*6,
            {'retreat_target_pose_mm_rad':[0.]*6},failed,records.append)
        self.assertEqual(moves,[]);self.assertIsNone(records[0]['pose_before_mm_rad'])

    def test_wrapped_orientation_comparison(self):
        position,angles=rc.pose_error([0,0,0,np.pi,0,0],[0,0,0,-np.pi,0,0])
        self.assertEqual(position,0.);self.assertLess(max(map(abs,angles)),1.e-10)

class CaptureImplementation(unittest.TestCase):
    def node(self,path,name):
        return next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name==name)

    def test_capture_and_recognition_operations_unchanged(self):
        for filename,name in [
            ('get_book_points_no_mask_merge_no_side_filter.py','capture_rgbd_once_no_mask_merge_no_side_filter'),
            ('get_book_points_sam3_refined_sam2_width.py','run_capture_and_pca_sam3_refined_sam2_width')]:
            old=self.node(ROOT/'detection/pro_handbook/sam_py_demo'/filename,name)
            new=self.node(SCRIPT/'experiment_recognition.py',name)
            idx=next(i for i,a in enumerate(new.args.kwonlyargs) if a.arg=='capture_request_id')
            del new.args.kwonlyargs[idx];del new.args.kw_defaults[idx]
            class StripProvenance(ast.NodeTransformer):
                def visit_Assign(self,n):
                    if any(isinstance(a,ast.Name) and a.id=='rgbd_acquired_at' for a in n.targets):return None
                    return self.generic_visit(n)
                def visit_Expr(self,n):
                    if isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Attribute) and n.value.func.attr=='update' and isinstance(n.value.func.value,ast.Name) and n.value.func.value.id=='metadata':return None
                    return self.generic_visit(n)
                def visit_Call(self,n):
                    n=self.generic_visit(n)
                    if isinstance(n.func,ast.Name) and n.func.id=='capture_rgbd_once_no_mask_merge_no_side_filter':
                        n.func=ast.Attribute(value=ast.Name(id='stable',ctx=ast.Load()),attr=n.func.id,ctx=ast.Load())
                        n.keywords=[k for k in n.keywords if k.arg!='capture_request_id']
                    return n
            self.assertEqual(ast.dump(old),ast.dump(StripProvenance().visit(new)),name)

    def test_real_capture_function_with_mock_realsense(self):
        # Execute only the extracted capture function with a fake camera; no SDK import.
        node=self.node(SCRIPT/'experiment_recognition.py','capture_rgbd_once_no_mask_merge_no_side_filter')
        events=[];state={'frame':0}
        intr=SimpleNamespace(width=8,height=6,fx=1.,fy=1.,ppx=1.,ppy=1.,model='mock',coeffs=[0.]*5)
        class Frame:
            def __init__(self,depth):self.depth=depth
            def get_data(self):return np.full((6,8) if self.depth else (6,8,3),state['frame'],np.uint16 if self.depth else np.uint8)
            def get_profile(self):return SimpleNamespace(get_intrinsics=lambda:intr)
            def get_frame_number(self):return state['frame']
            def get_timestamp(self):return state['frame']*1000.
        frames=SimpleNamespace(get_depth_frame=lambda:Frame(True),get_color_frame=lambda:Frame(False))
        class Pipe:
            def start(self,cfg):events.append('start');return SimpleNamespace(get_device=lambda:SimpleNamespace(first_depth_sensor=lambda:SimpleNamespace(get_depth_scale=lambda:.001)))
            def wait_for_frames(self):state['frame']+=1;events.append('frame');return frames
            def stop(self):events.append('stop')
        rs=SimpleNamespace(pipeline=Pipe,config=lambda:SimpleNamespace(enable_stream=lambda *a:None),
            align=lambda *a:SimpleNamespace(process=lambda f:f),stream=SimpleNamespace(color=1,depth=2),
            format=SimpleNamespace(bgr8=1,z16=2),video_stream_profile=lambda p:p,
            camera_info=SimpleNamespace(name=1,serial_number=2,firmware_version=3))
        metadata=[]
        env={'Path':Path,'datetime':datetime,'np':np,'rs':rs,
            'current':SimpleNamespace(depth_filter_like_viewer=lambda f:f),
            'cv2':SimpleNamespace(imwrite=lambda path,a:Path(path).write_bytes(a.tobytes())),
            '_write_json':lambda p,d:(p.write_text(json.dumps(d)),metadata.append(d)),
            '_device_info':lambda *a:'mock'}
        exec(compile(ast.Module(body=[node],type_ignores=[]),'<mock capture>','exec'),env)
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            for i in range(2):
                dest=Path(tmp)/str(i);dest.mkdir();before=datetime.now().astimezone()
                env[node.name](dest,width=8,height=6,capture_request_id=f'request-{i}')
                data=json.loads((dest/'realsense_capture_metadata.json').read_text())
                self.assertEqual(data['capture_request_id'],f'request-{i}')
                self.assertLessEqual(before,datetime.fromisoformat(data['rgbd_acquired_at']))
                self.assertEqual(data['rgb_frame_number'],(i+1)*11)
            self.assertNotEqual((Path(tmp)/'0/after_init_rgb.png').read_bytes(),(Path(tmp)/'1/after_init_rgb.png').read_bytes())
        self.assertEqual(events.count('start'),2);self.assertEqual(events.count('frame'),22);self.assertEqual(events.count('stop'),2)

if __name__=='__main__':unittest.main(verbosity=2)
