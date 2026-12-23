"""Offline tests for saved diagnostics; no SDK imports or camera startup."""
import ast
import copy
import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import cv2
import experiment_runtime as rt

SCRIPT=Path(__file__).resolve().parent
ROOT=SCRIPT.parents[4]

def method(path, cls, name):
    tree=ast.parse(path.read_text())
    return next(n for c in tree.body if isinstance(c,ast.ClassDef) and c.name==cls
                for n in c.body if isinstance(n,ast.FunctionDef) and n.name==name)

class RemoveLogAdditions(ast.NodeTransformer):
    def visit_FunctionDef(self,node):
        if node.name=='_save_raw_snapshot':return None
        return self.generic_visit(node)
    def visit_Expr(self,node):
        if any(isinstance(n,ast.Attribute) and n.attr=='_save_raw_snapshot' for n in ast.walk(node)):return None
        if any(isinstance(n,ast.Name) and n.id=='diagnostics' for n in ast.walk(node)):return None
        return self.generic_visit(node)
    def visit_Assign(self,node):
        if any((isinstance(n,ast.Name) and n.id=='diagnostics') or
               (isinstance(n,ast.Attribute) and n.attr=='_experiment_insert_diagnostics') for n in ast.walk(node)):
            return None
        return self.generic_visit(node)

class Diagnostics(unittest.TestCase):
    def test_tracker_all_original_code_identical_except_save_calls(self):
        old=ast.parse((SCRIPT/'baseline/experiment_tracking.py').read_text())
        class AddedMetadata(ast.NodeTransformer):
            def visit_ImportFrom(self,n):
                return None if n.module=='datetime' else n
            def visit_Assign(self,n):
                if any(isinstance(t,ast.Name) and t.id=='last_pair_capture_at' for t in n.targets):return None
                return self.generic_visit(n)
            def visit_Dict(self,n):
                n=self.generic_visit(n)
                if any(isinstance(k,ast.Constant) and k.value=='capture_timestamp' for k in n.keys):
                    pairs=[(k,v) for k,v in zip(n.keys,n.values) if not(isinstance(k,ast.Constant) and k.value in ('capture_timestamp','camera_intrinsics'))]
                    n.keys=[k for k,v in pairs];n.values=[v for k,v in pairs]
                return n
        new=AddedMetadata().visit(ast.parse((SCRIPT/'experiment_tracking.py').read_text()))
        self.assertEqual(ast.dump(old),ast.dump(new))

    def test_insertion_motion_and_safety_ast_unchanged(self):
        old=method(SCRIPT/'baseline/experiment_arm.py','XArm7','moveL_to_insert_right_with_current_monitor')
        class LogDestination(ast.NodeTransformer):
            def visit_Call(self,n):
                if isinstance(n.func,ast.Name) and n.func.id=='log_path':
                    self_outer.assertIn(n.args[0].value,('j1_current_summary.csv','j1_current_summary_v2.csv'))
                    return ast.Call(func=ast.Name(id='_Path',ctx=ast.Load()),args=[ast.Constant(value=str(ROOT/'captures'/n.args[0].value))],keywords=[])
                return self.generic_visit(n)
        self_outer=self
        new=LogDestination().visit(method(SCRIPT/'experiment_arm.py','XArm7','moveL_to_insert_right_with_current_monitor'))
        self.assertEqual(ast.dump(old),ast.dump(new))

    def test_raw_rgb_depth_mask_points_roundtrip_and_no_input_mutation(self):
        node=method(SCRIPT/'experiment_tracking.py','ReachingBookTracker','_save_raw_snapshot')
        env={'cv2':cv2,'np':np,'json':json}
        exec(compile(ast.Module(body=[node],type_ignores=[]),'<snapshot-test>','exec'),env)
        rgb=np.arange(6*8*3,dtype=np.uint8).reshape(6,8,3)
        depth=np.arange(48,dtype=np.float32).reshape(6,8)
        mask=np.zeros((6,8),np.uint8);mask[1:5,2:6]=255
        flow=SimpleNamespace(mask=mask,target=np.array([[2.,3.]],np.float32),background=np.array([[1.,1.]],np.float32),status='TRACKING',target_inliers=1,background_inliers=1)
        before=[a.copy() for a in (rgb,depth,mask)]
        with tempfile.TemporaryDirectory() as tmp:
            obj=SimpleNamespace(directory=Path(tmp));save=env['_save_raw_snapshot']
            save(obj,'00_start',rgb,depth,flow);save(obj,'99_final',rgb,None,flow)
            for name in ('00_start','99_final'):
                p=Path(tmp)/'raw'
                np.testing.assert_array_equal(cv2.imread(str(p/f'{name}_rgb.png')),rgb)
                np.testing.assert_array_equal(cv2.imread(str(p/f'{name}_mask.png'),0),mask)
                with np.load(p/f'{name}.npz') as z:
                    np.testing.assert_array_equal(z['target_points_xy'],flow.target)
                    np.testing.assert_array_equal(z['background_points_xy'],flow.background)
                    if name=='00_start':np.testing.assert_array_equal(z['depth_mm'],depth)
                    else:self.assertNotIn('depth_mm',z.files)
            with patch.object(cv2,'imwrite',return_value=False),self.assertRaises(RuntimeError):
                save(obj,'failure',rgb,depth,flow)
        for a,b in zip((rgb,depth,mask),before):np.testing.assert_array_equal(a,b)

    def test_current_sampling_stop_and_retreat_use_same_motion_calls(self):
        for outcome in ('completed','current_threshold','threshold_stop_failure','timeout','bad_current'):
            def run(path):
                node=method(path,'XArm7','moveL_to_insert_right_with_current_monitor')
                # Only replace CSV I/O and clock import. No robot implementation is imported.
                class Isolate(ast.NodeTransformer):
                    def visit_Import(self,n):
                        return None if any(a.name=='time' for a in n.names) else n
                    def visit_FunctionDef(self,n):
                        if n.name=='save_current_log':
                            n.body=[ast.Pass()];return n
                        return self.generic_visit(n)
                node=ast.fix_missing_locations(Isolate().visit(node))
                calls=[];clock=[0.];pose=[1.,2.,3.,0.,0.,0.]
                def sleep(t):clock[0]+=t
                def sdk(name):
                    def call(*a,**kw):
                        calls.append((name,a,kw))
                        return 7 if outcome=='threshold_stop_failure' and name=='state' and a==(4,) else 0
                    return call
                currents=[3.1 if outcome in ('current_threshold','threshold_stop_failure') else .5,1.,2.,3.,4.,5.,6.]
                if outcome=='bad_current':currents=None
                arm=SimpleNamespace(connected=True,error_code=0,currents=currents,
                    set_report_tau_or_i=sdk('report'),set_state=sdk('state'),
                    motion_enable=sdk('enable'),set_mode=sdk('mode'),
                    get_is_moving=lambda:outcome=='timeout')
                obj=SimpleNamespace(arm=arm,get_tcp_pose=lambda **kw:pose[:],
                    moveL_to_insert_right=sdk('insert'),moveL_to_insert_left=sdk('left'),_moveL=sdk('retreat'))
                env={'TCP_VEL_1':50.,'TCP_ACC_2':20.,'time':SimpleNamespace(monotonic=lambda:clock[0],sleep=sleep)}
                exec(compile(ast.Module(body=[node],type_ignores=[]),'<insertion-mock>','exec'),env)
                with contextlib.redirect_stdout(io.StringIO()):
                    try:result=env[node.name](obj,'right',pose,7.,timeout=1.1)
                    except RuntimeError as exc:result=str(exc)
                return calls,result,getattr(obj,'_experiment_insert_diagnostics',None)
            with self.subTest(outcome=outcome):
                old=run(SCRIPT/'baseline/xarm7.py');new=run(SCRIPT/'experiment_arm.py')
                self.assertEqual(old[:2],new[:2])
                diag=new[2]
                if outcome=='bad_current':self.assertEqual(diag['joint_samples'],[])
                else:self.assertEqual(diag['joint_samples'][0]['currents_A'][1:],[1.,2.,3.,4.,5.,6.])
                if outcome=='current_threshold':
                    self.assertEqual([e['operation'] for e in diag['events']],['stop_motion','retry_retreat'])
                if outcome=='timeout':self.assertEqual(diag['events'][0]['operation'],'stop_motion')
                if outcome=='threshold_stop_failure':self.assertTrue(diag['current_threshold_detected'])

    def test_insert_diagnostics_saved_and_missing_joint_not_zero(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            root=Path(tmp);s=rt.Session(root/'out',input_fn=lambda p:'Y' if '[Y/N]' in p else '',stopped_check=lambda:None)
            s.register_master([{'book_name':str(i)} for i in range(20)],4);rt.configure(s)
            log=rt.TrialLog('0',1,root/'source');log.shot_dir.mkdir(parents=True)
            log.entry['details']['insert_diagnostics']={'joint_samples':[{'elapsed_s':.1,'currents_A':[1.,-2.,None,0.,3.,4.,5.]}]}
            log.record_insert_result({'ok':False,'reason':'unknown'})
            self.assertIsNone(log.row['current_threshold_detected'])
            log.row['retrieval_status']='success';log.end_motion();log.finish()
            data=json.loads((Path(log.row['capture_path'])/'experiment_insert_diagnostics.json').read_text())
            self.assertEqual(data['max_abs_currents_A'],[1.,2.,None,0.,3.,4.,5.])

if __name__=='__main__':unittest.main(verbosity=2)
