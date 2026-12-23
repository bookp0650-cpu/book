"""D policy, actual dedicated adapter and retry path; hardware-free mocks only."""
import ast
import contextlib
import io
import json
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import experiment_backlash as b
import experiment_opening as opening
import experiment_runtime as rt
import test_opening as old


def context(theta=0.):
    before=[100.,200.,300.,*b.REFERENCE_RPY_RAD]
    commanded=before.copy();commanded[3]+=math.radians(-theta)
    actual=commanded.copy();actual[3]=(actual[3]+math.pi)%(2*math.pi)-math.pi
    return dict(raw_pca_roll_deg=90.+theta if theta>=0 else -90.+theta,
        recognized_book_roll_deg=-theta, tcp_pose_before_opening_mm_rad=actual,
        reaching_diagnostics=dict(approach_pose_before_motion=before,commanded_tcp_pose=commanded,
            approach_side='right',approach_sdk_return=0),side='right')


def adapter():
    """Execute the production adapter function without importing SDK/shared code."""
    c=old.configuration()
    src=Path(__file__).with_name('experiment_hand.py').read_text()
    node=next(n for n in ast.parse(src).body if isinstance(n,ast.FunctionDef) and n.name=='open_until_width')
    shared=SimpleNamespace(GRIPPER_CALIB_A=c['calib_a'],GRIPPER_CALIB_B=c['calib_b'],
        GRIPPER_THETA_0=c['theta_zero'],GRIPPER_GR=c['gear_ratio'],GRIPPER_R2S=c['rad_to_step'],GRIPPER_BL=c['backlash'])
    ns=dict(GRIPPER_ID=c['gripper_id'],GRIPPER_CLOSE=c['close'],GRIPPER_FULL_OPEN=c['full_open'],
        VELOCITY_THRESHOLD=c['velocity_threshold'],POSITION_THRESHOLD=c['position_threshold'],shared=shared,
        prepare_backlash=b.prepare,
        open_verified=lambda *a,**kw:opening.open_verified(*a,**kw,clock=old.Clock()))
    exec(compile(ast.Module(body=[node],type_ignores=[]),'<real formal75 adapter>','exec'),ns)
    return ns['open_until_width']


class Backlash(unittest.TestCase):
    setUp = old.Opening.setUp
    def run_policy(self,theta=0.,*,ctx=None,initial=3425,width=18.,samples=None,failure=None):
        self.motor=old.Motor(samples or [(.1,300),(1,0)],initial=initial,failure=failure)
        with contextlib.redirect_stdout(io.StringIO()):
            return adapter()(self.motor,width,gravity=False,monitor=self.monitor,log_path=self.path,
                             opening_context=context(theta) if ctx is None else ctx)

    def test_d_boundaries_and_derived_nominal(self):
        for theta,expected in [(20,800),(10,800),(0,800),(-5,800),(-10,800),(-11,640),(-12,480),(-13,320),(-14,160),(-15,0),(-20,0)]:
            self.assertEqual(b.schedule(theta,800)['effective_backlash_counts'],expected)
        self.assertEqual(b.schedule(-12,1000)['effective_backlash_counts'],600)

    def test_monotonic_fractional_rounding(self):
        vals=[b.schedule(-20+i*.01,800)['effective_backlash_counts'] for i in range(4001)]
        self.assertEqual(vals,sorted(vals))
        for theta in [-14.97261727841403,-12.33333,-10.003125,-14.996875]:
            self.assertEqual(b.schedule(theta,800)['effective_backlash_counts'],round(800*max(0,min(1,(theta+15)/5))))

    def test_angle_error_one_two_degrees(self):
        for theta in [-20,-15,-14,-12,-10,-5,0,20]:
            for e in [-2,-1,1,2]:
                delta=abs(b.schedule(theta+e,800)['effective_backlash_counts']-b.schedule(theta,800)['effective_backlash_counts'])
                self.assertLessEqual(delta,160*abs(e))
        self.assertEqual(b.schedule(-12,800)['effective_backlash_counts']-b.schedule(-14,800)['effective_backlash_counts'],320)

    def test_bad_settings(self):
        for kw in [dict(policy='bad'),dict(start=-15,end=-10),dict(start=-10,end=-10),dict(start=1),dict(end=-90),dict(start=float('nan'))]:
            with self.subTest(kw=kw),self.assertRaises(ValueError):b.schedule(-12,800,**kw)
        for n in [-1,1.1,float('inf'),True]:
            with self.assertRaises(ValueError):b.schedule(-12,n)

    def test_missing_nonfinite_and_wrong_units_fail_before_enable(self):
        for value in [None,float('nan'),float('inf'),True,'14',180]:
            ctx=context(-14);ctx['recognized_book_roll_deg']=value
            with self.subTest(value=value),self.assertRaises(opening.OpeningError):self.run_policy(ctx=ctx)
            self.assertEqual(self.motor.events,[])
            self.assertFalse(json.loads(self.path.read_text())['success']);self.path.unlink()
        ctx=context(-14);ctx['raw_pca_roll_deg']=math.radians(ctx['raw_pca_roll_deg'])
        with self.assertRaisesRegex(opening.OpeningError,'PCA_axis'):self.run_policy(ctx=ctx)
        self.assertEqual(self.motor.events,[])

    def test_pca_180_flip_is_axis_invariant_but_legacy_branch_must_match(self):
        self.assertAlmostEqual(b.validate_recognition_angles(-104.,14.),-14.)
        self.assertAlmostEqual(b.validate_recognition_angles(76.,14.),-14.)
        with self.assertRaises(ValueError):b.validate_recognition_angles(76.,0.)
        for raw in [-90.,90.]:self.assertEqual(b.validate_recognition_angles(raw,0.),0.)

    def test_pose_wrap_matches_actual_relative_roll(self):
        m=b.evaluate(800,**context(20.))
        self.assertAlmostEqual(m['actual_relative_roll_deg'],-20.)
        self.assertLess(max(abs(x) for x in m['actual_orientation_error_deg']),1e-9)
        self.assertGreater(m['tcp_pose_before_opening_mm_rad'][3],0.)

    def test_unsupported_pose_side_missing_diagnostics_and_mounting(self):
        contexts=[]
        c=context();c['side']='left';contexts.append(c)
        c=context();c['reaching_diagnostics']=None;contexts.append(c)
        c=context();c['reaching_diagnostics']['approach_sdk_return']=False;contexts.append(c)
        c=context();c['reaching_diagnostics']['approach_pose_before_motion'][3]=0.;contexts.append(c)
        c=context();c['tcp_pose_before_opening_mm_rad'][4]+=.03;contexts.append(c)
        c=context(-14);c['tcp_pose_before_opening_mm_rad'][3]=math.degrees(c['tcp_pose_before_opening_mm_rad'][3]);contexts.append(c)
        c=context(-14);c['reaching_diagnostics']['commanded_tcp_pose'][3]+=.01;contexts.append(c)
        for c in contexts:
            with self.assertRaises(opening.OpeningError):self.run_policy(ctx=c)
            self.assertEqual(self.motor.events,[]);self.path.unlink()
        with patch.object(b,'HAND_MOUNTING','unknown'),self.assertRaises(opening.OpeningError):self.run_policy()
        self.assertEqual(self.motor.events,[])

    def test_constant_and_right_upright_are_exact_old_formula(self):
        c=self.config
        for policy,theta in [('constant',-14),('linear_D',0),('linear_D',20),('linear_D',-10)]:
            with patch.object(b,'BACKLASH_POLICY',policy):r=self.run_policy(theta)
            expected=int(c['gear_ratio']*math.asin(((18-c['calib_b'])/c['calib_a']+20)/80-c['theta_zero'])*c['rad_to_step']+c['backlash'])+3425
            self.assertEqual(r['target_position'],expected);self.assertEqual(r['baseline_target_position'],expected)
            self.path.unlink()

    def test_partial_and_zero_are_removed_once_before_clamp(self):
        for theta in [-12,-15]:
            r=self.run_policy(theta)
            self.assertEqual(r['target_before_clamp'],r['baseline_target_before_clamp']-r['backlash']['removed_backlash_counts'])
            self.assertEqual(r['target_position'],self.motor.goal)
            self.assertEqual(r['final_position'],self.motor.goal)
            self.assertEqual(sum(e[0]=='command' for e in self.motor.events),1)
            self.assertEqual(r['samples'][-1]['stable_samples'],3)
            self.assertEqual(r['samples'][-1]['position_error_counts'],0)
            self.assertEqual(r['timeout_s'],opening.wait_budget(self.motor.goal-self.motor.initial,150,20))
            self.path.unlink()

    def test_zero_counts_matches_shared_gravity_true_including_clamp(self):
        src=(old.ROOT/'Dynamixel_win_pro_hand_book/HandBook_Retrieval.py').read_text()
        nodes=[n for n in ast.parse(src).body if isinstance(n,ast.FunctionDef) and n.name in ('calib_width','open_until_width')]
        c=self.config
        ns=dict(math=math,GRIPPER_CALIB_A=c['calib_a'],GRIPPER_CALIB_B=c['calib_b'],
            GRIPPER_THETA_0=c['theta_zero'],GRIPPER_GR=c['gear_ratio'],GRIPPER_R2S=c['rad_to_step'],
            GRIPPER_BL=c['backlash'],GRIPPER_CLOSE=c['close'],GRIPPER_FULL_OPEN=c['full_open'],GRIPPER_ID=c['gripper_id'],
            _cancel_grasp_hold=lambda:None,log_dynamixel_voltage=lambda *a,**kw:None,
            _dxl_retry=lambda label,fn,**kw:fn())
        tree=ast.Module(body=[ast.parse('from __future__ import annotations').body[0]]+nodes,type_ignores=[])
        exec(compile(tree,'<shared gravity true AST>','exec'),ns)
        for initial,width in [(3425,18.),(12000,18.),(0,.01),(3425,60.)]:
            m=old.Motor([(1,0)],initial=initial)
            with contextlib.redirect_stdout(io.StringIO()):ns['open_until_width'](m,width,True)
            r=self.run_policy(-15,initial=initial,width=width)
            self.assertEqual(r['target_position'],m.goal)
            self.path.unlink()

    def test_upper_and_lower_clamps(self):
        for initial,width,target in [(12000,18,self.config['full_open']),(0,.01,self.config['close'])]:
            r=self.run_policy(-14,initial=initial,width=width)
            self.assertEqual(r['target_position'],target);self.assertTrue(r['target_clamped'])
            self.assertEqual(r['target_after_clamp'],self.motor.goal);self.path.unlink()

    def test_bool_gravity_cannot_apply_second_correction(self):
        m=old.Motor([(1,0)])
        for g in [True,.2,160,0,0.0,None]:
            with self.assertRaises(ValueError):adapter()(m,18,gravity=g,monitor=self.monitor,log_path=self.path,opening_context=context())
        self.assertEqual(m.events,[])

    def test_metadata_and_counts_must_agree(self):
        m=old.Motor([(1,0)]);meta=b.evaluate(800,**context(-14))
        with self.assertRaisesRegex(opening.OpeningError,'inconsistent_backlash_metadata'):
            opening.open_verified(m,18,config=self.config,monitor=self.monitor,log_path=self.path,
                effective_backlash_counts=0,backlash_metadata=meta,clock=self.clock)
        self.assertEqual(m.events,[])

    def test_partial_without_context_is_rejected(self):
        with self.assertRaisesRegex(opening.OpeningError,'requires_validated_pose'):
            opening.open_verified(old.Motor([(1,0)]),18,config=self.config,monitor=self.monitor,
                log_path=self.path,effective_backlash_counts=0,clock=self.clock)

    def test_new_policy_retains_communication_monitor_and_timeout_failures(self):
        cases=[dict(failure='velocity'),dict(samples=[(.1,300),(.2,0)]),dict(samples=[(0,0)])]
        for kw in cases:
            with self.assertRaises((OSError,opening.OpeningError)):self.run_policy(-14,**kw)
            self.assertFalse(json.loads(self.path.read_text())['success'])
            self.assertEqual(self.motor.events[-1],('off',1));self.path.unlink()
        self.monitor.is_abnormal=lambda:True
        with self.assertRaisesRegex(opening.OpeningError,'monitor_abnormal'):self.run_policy(-14)
        self.assertFalse(any(e[0]=='command' for e in self.motor.events))

    def test_required_log_fields_and_configuration_are_preserved(self):
        r=self.run_policy(-14)
        for key in ['policy','policy_version','raw_pca_roll_deg','recognized_book_roll_deg','theta_deg','tcp_pose_before_opening_mm_rad','start_angle_deg','end_angle_deg','k','nominal_backlash_counts','effective_backlash_counts','removed_backlash_counts','mechanism_state']:
            self.assertIn(key,r['backlash'])
        for key in ['baseline_target_position','corrected_target_position','target_before_clamp','target_after_clamp','target_clamped','requested_width_mm','calibrated_width_mm','position_before_command','target_position','final_position','samples','opening_time_s']:
            self.assertIn(key,r)
        self.assertEqual(r['configuration'],self.config)
        self.assertEqual(r['velocity_threshold'],20);self.assertEqual(r['position_threshold'],150)
        self.assertEqual(json.loads(self.path.read_text())['backlash']['effective_backlash_counts'],160)


class RetryPolicy(unittest.TestCase):
    def setUp(self):
        self.h=old.harness.Regression();self.h.setUp();self.addCleanup(self.h.doCleanups)

    def test_fresh_angles_for_current_empty_correction_and_fourth_attempt(self):
        motors=[]
        def call(dxl,width,**kwargs):
            m=old.Motor([(.1,300),(1,0)]);motors.append(m)
            return adapter()(m,width,**kwargs)
        r=self.h.run_sequence(scenario='correction',opening_fn=call,current_attempts=(1,),empty_attempts=(2,),
            gaps=[2.5,2.5,10.1,2.5],recognition_tilts=[-11,-12,-13,-14])
        logs=sorted((self.h.out/'trials').glob('*/*/gripper_opening.json'))
        self.assertEqual(len(logs),4);self.assertEqual(len(r['recognitions']),4)
        data=[json.loads(p.read_text()) for p in logs]
        self.assertEqual([d['backlash']['effective_backlash_counts'] for d in data],[640,480,320,160])
        self.assertEqual([round(d['backlash']['theta_deg']) for d in data],[-11,-12,-13,-14])
        self.assertTrue(all(sum(e[0]=='command' for e in m.events)==1 for m in motors))
        self.assertTrue(all(d['success'] for d in data))
        self.assertEqual(len([x for x in r['motions'] if x[0]=='insert_right']),3)

    def test_bad_fresh_recognition_never_reaches_or_opens(self):
        calls=[]
        with self.assertRaisesRegex(rt.ExperimentHalt,'Invalid backlash recognition context'):
            self.h.run_sequence(recognition_tilts=[float('nan')],opening_fn=lambda *a,**k:calls.append(k),review=False)
        self.assertEqual(calls,[])

if __name__=='__main__':unittest.main()
