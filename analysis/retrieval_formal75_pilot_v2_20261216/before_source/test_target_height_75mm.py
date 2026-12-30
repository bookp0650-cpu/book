"""Offline tests: AST-extracted worker, synthetic points, and temporary journals only."""
import ast
import contextlib
import copy
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import experiment_conditions as cond
import experiment_runtime as rt
import retrieval_100test as cli
import test_retrieval_100test as harness


class HeightPaths(unittest.TestCase):
    def case(self, **kwargs):
        h = harness.Regression(methodName='runTest')
        h.setUp(); self.addCleanup(h.doCleanups)
        result = h.run_sequence(**kwargs)
        for r in result['recognitions']:
            self.assertEqual(r['target_height_m'], 0.075)
        for log in result['attempts']:
            data = json.loads((Path(log.manifest['trial_directory']) / 'result.json').read_text())
            self.assertTrue(all(a['details']['requested_target_height_m'] == 0.075 for a in data['attempts']))
        return h, result

    def test_initial_recognition(self):
        h, r = self.case()
        self.assertEqual(len(r['recognitions']), 1)

    def test_all_three_retry_reasons_in_one_four_attempt_sequence(self):
        h, r = self.case(scenario='correction', gaps=[11.14, 2.5, 2.5, 2.5], current_attempts=(2,), empty_attempts=(3,))
        self.assertEqual(len(r['recognitions']), 4)
        self.assertEqual([a['program_status'] for a in h.attempt_rows()],
                         ['correction_limit_exceeded', 'current_threshold', 'empty_grasp', 'success'])
        self.assertEqual(h.rows()[0]['retry_count'], '3')

    def test_exhaustion_never_adds_fifth_attempt(self):
        for scenario, kwargs in [('current_exhausted', {}), ('empty_exhausted', {}), ('correction', {'gap': 10.})]:
            with self.subTest(scenario=scenario):
                h, r = self.case(scenario=scenario, answers=['N'], **kwargs)
                self.assertEqual(len(r['recognitions']), 4)

    def test_recognition_failure_does_not_become_a_retry(self):
        h, r = self.case(scenario='recognition_exception', answers=['N'])
        self.assertEqual(len(r['recognitions']), 1)
        self.assertEqual(h.attempt_rows()[0]['program_status'], 'recognition_failed')

    def test_live_wrapper_forwards_height_to_offline_api(self):
        source = (harness.SCRIPT / 'experiment_recognition.py').read_text()
        node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == 'run_capture_and_pca_sam3_refined_sam2_width')
        called = []
        def offline(*args, **kwargs):
            called.append(kwargs)
            return {'roll_rad': 0., 'point_3d': [0., .075, .4], 'pred_book_width_mm': 15.}
        class DisabledROC:
            @staticmethod
            def active(*args): return False
        # Remove the optional ROC import from this isolated wrapper only.
        node.body = [n for n in node.body if not isinstance(n, ast.ImportFrom)]
        env = dict(Path=Path, np=np, DEFAULT_MASK_PCA_WIDTH_MODE='slice_minmax_median',
                   capture_rgbd_once_no_mask_merge_no_side_filter=lambda *a, **k: (None, None, object(), .001, {}),
                   run_capture_and_pca_offline_sam3_refined_sam2_width=offline, roc_live=DisabledROC,
                   ocr_worker_client=SimpleNamespace(shutdown_ocr_worker=lambda: None))
        exec(compile(ast.Module(body=[node], type_ignores=[]), '<wrapper-only>', 'exec'), env)
        with tempfile.TemporaryDirectory() as t:
            for i in range(4):
                env[node.name]('book', shot_dir=Path(t)/str(i), target_height_m=.075)
        self.assertEqual([r['target_height_m'] for r in called], [.075]*4)

    def test_longitudinal_definition_tolerance_and_roc_default(self):
        module = cond.PROJECT_ROOT/'detection/pro_handbook/sam_py_demo/modules/grip_point.py'
        tree = ast.parse(module.read_text())
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'find_target_point_longitudinal')
        env = {'np': np}
        future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[future,node],type_ignores=[])), '<synthetic-geometry>', 'exec'), env)
        up = np.array([.6,.8,0.])
        points = np.array([np.array([0.,0.,.4])+x*up for x in [0.,0.,0.,.079,.2,.2,.2]])
        result = env[node.name](points, up)
        self.assertEqual(result['target_height_m'], .075)
        self.assertEqual(result['fallback_method'], 'expanded_band')
        self.assertAlmostEqual(result['selected_height_from_bottom_m'], .079)
        self.assertNotAlmostEqual(result['target_m'][1], .075)
        roc = ast.parse((cond.PROJECT_ROOT/'Retrieval_integration_ROC.py').read_text())
        calls = [n for n in ast.walk(roc) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='_depth_and_pca']
        self.assertEqual(len(calls), 1)
        self.assertNotIn('target_height_m', [k.arg for k in calls[0].keywords])
        depth = ast.parse((cond.PROJECT_ROOT/'detection/pro_handbook/sam_py_demo/get_book_points_sam3_refined_median_depth.py').read_text())
        function = next(n for n in depth.body if isinstance(n,ast.FunctionDef) and n.name=='_depth_and_pca')
        defaults=dict(zip([a.arg for a in function.args.args][-len(function.args.defaults):],function.args.defaults))
        defaults.update(dict(zip([a.arg for a in function.args.kwonlyargs],function.args.kw_defaults)))
        self.assertEqual(ast.literal_eval(defaults['target_height_m']), .075)


class Conditions(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)/'new75'
        self.value={'target_height_m':.075,'plan':{'books':harness.BOOKS},
                    'retry_rules':{'maximum_attempts_including_initial':4}}
        self.patch=patch.object(cond,'collect_conditions',return_value=self.value)
        self.patch.start();self.addCleanup(self.patch.stop)

    def prepare(self):
        with rt.Session(self.root) as session:
            return cond.prepare(session)

    def test_prepare_plan_conditions_not_started_and_idempotent(self):
        self.prepare();before=(self.root/cond.CONDITIONS_FILE).read_bytes()
        self.assertEqual(cond.validate_prepared(self.root)['conditions']['target_height_m'],.075)
        self.prepare();self.assertEqual(before,(self.root/cond.CONDITIONS_FILE).read_bytes())
        self.assertFalse((self.root/'experiment_start.json').exists())
        self.assertFalse((self.root/'results.csv').exists())
        self.assertEqual(len((self.root/'experiment_plan.csv').read_text().splitlines()),101)

    def test_legacy_and_symlink_destination_rejected(self):
        for root in (cond.LEGACY_ROOT,cond.LEGACY_ROOT/'nested',cond.LEGACY_ROOT.parent):
            with self.assertRaises(RuntimeError):cond.check_destination(root)
        link=Path(self.temp.name)/'alias';link.symlink_to(cond.LEGACY_ROOT,target_is_directory=True)
        with self.assertRaises(RuntimeError):cond.check_destination(link)

    def test_unknown_records_are_not_adopted_or_modified(self):
        self.root.mkdir();data=self.root/'results.csv';data.write_bytes(b'old 90 data')
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main(['--prepare','--results-root',str(self.root)]),2)
        self.assertEqual(data.read_bytes(),b'old 90 data')
        self.assertFalse((self.root/'.experiment.lock').exists())

    def test_changed_conditions_or_plan_rejected(self):
        self.prepare()
        changed=copy.deepcopy(self.value);changed['target_height_m']=.09
        with patch.object(cond,'collect_conditions',return_value=changed):
            with self.assertRaisesRegex(RuntimeError,'Frozen'):cond.validate_prepared(self.root)
        (self.root/'experiment_plan.csv').write_text('changed')
        with self.assertRaisesRegex(RuntimeError,'plan'):cond.validate_prepared(self.root)

    def test_unprepared_worker_launch_is_blocked_before_subprocess(self):
        self.root.mkdir()
        with patch.object(cli.subprocess,'Popen') as popen:
            with self.assertRaisesRegex(RuntimeError,'not prepared'):cli.run_worker(rt.Session(self.root))
            popen.assert_not_called()

    def test_start_time_saved_only_on_launch_and_never_replaced(self):
        self.prepare();cond.record_launch(self.root)
        first=(self.root/'experiment_start.json').read_bytes();cond.record_launch(self.root)
        self.assertEqual(first,(self.root/'experiment_start.json').read_bytes())
        self.assertEqual(len(list((self.root/'launches').glob('*.json'))),2)
        self.assertIn('+09:00',json.loads(first)['launch_requested_at'])

    def test_status_is_read_only_and_displays_saved_height(self):
        self.prepare()
        before={str(p):p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        with contextlib.redirect_stdout(io.StringIO()) as stream:
            self.assertEqual(cli.main(['--status','--results-root',str(self.root)]),0)
        self.assertIn('0.075',stream.getvalue());self.assertIn('未開始',stream.getvalue())
        self.assertEqual(before,{str(p):p.read_bytes() for p in self.root.rglob('*') if p.is_file()})


if __name__=='__main__':unittest.main(verbosity=2)
