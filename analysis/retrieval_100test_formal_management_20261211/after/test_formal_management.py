"""Administrative and timeout regression tests; temporary files and fake hardware only."""
import ast
import copy
import contextlib
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import experiment_runtime as rt
import experiment_adjudication as adjud
import experiment_conditions as conditions
import retrieval_100test as cli
import test_retrieval_100test as harness


class FormalManagement(unittest.TestCase):
    def setUp(self):
        self.h = harness.Regression(methodName='runTest')
        self.h.setUp()
        self.addCleanup(self.h.doCleanups)
        self.evidence = self.h.root / 'operator_observation.txt'
        self.evidence.write_text('Mock evidence only: correct book and final holding position observed.')

    def run_case(self, **kw):
        self.h.out = self.h.root / ('case_' + str(len(list(self.h.root.glob('case_*')))))
        return self.h.run_sequence(**kw)

    def snapshot(self, root):
        return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in root.rglob('*') if p.is_file()}

    def test_known_failures_reject_y_preserve_attempts(self):
        for scenario in ('recognition_exception', 'tracking_start_failure', 'tracking_invalid',
                         'current_exhausted', 'empty_exhausted', 'correction'):
            with self.subTest(scenario=scenario):
                r = self.run_case(scenario=scenario, gap=10 if scenario == 'correction' else 2.5, answers=['Y','N'])
                self.assertEqual(self.h.rows()[0]['manual_success'], '0')
                g = r['session'].manifests[0]
                self.assertEqual(len(g['rejected_success_inputs']), 1)
                expected = 4 if scenario in ('current_exhausted','empty_exhausted','correction') else 1
                self.assertEqual(len(g['attempts']), expected)
                self.assertEqual(len(r['recognitions']), expected)

    def test_startup_frame_timeout_executes_original_fragment_and_cancels_reaching(self):
        tree = ast.parse((harness.SCRIPT/'experiment_tracking.py').read_text())
        cls = next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='ReachingBookTracker')
        run = next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_run')
        body = next(n for n in run.body if isinstance(n,ast.Try)).body
        begin = next(i for i,n in enumerate(body) if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='frames')
        end = next(i for i,n in enumerate(body) if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='current')
        code = compile(ast.Module(body=body[begin:end],type_ignores=[]),'<actual startup fragment>','exec')
        calls = []
        def wait(**kw):
            calls.append(kw)
            raise RuntimeError("Frame didn't arrive within 3000")
        def startup():
            exec(code, {'pipe':SimpleNamespace(wait_for_frames=wait), 'align':SimpleNamespace(process=lambda x:x)})
        r = self.run_case(tracker_start=startup, answers=['Y','N'])
        self.assertEqual(calls,[{'timeout_ms':3000}])
        self.assertFalse(any(m[0] in ('reach','insert_right','insert_left') for m in r['motions']))
        self.assertTrue(any(c[0]=='kill' for c in r['callbacks']))
        self.assertEqual(self.h.rows()[0]['manual_success'],'0')
        self.assertEqual(self.h.attempt_rows()[0]['program_status'],'tracking_failed')
        self.assertEqual(len(r['session'].manifests[0]['attempts']),1)

    def test_unknown_motion_outcome_keeps_pending_without_asking_yn(self):
        for scenario in ('safe_stop','motion_failure','insert_monitor_unready'):
            with self.subTest(scenario=scenario):
                r = self.run_case(scenario=scenario, answers=['Y'])
                self.assertEqual(len(r['session'].pending),1)
                self.assertIsNone(r['session'].pending[0]['result'])
                self.assertFalse(any(c[0]=='input' and '[Y/N]' in c[1] for c in r['callbacks']))
                with self.assertRaises(RuntimeError): r['session'].preflight()

    def test_missing_width_cannot_be_success(self):
        s = self.h.fresh(input_fn=lambda p:'N' if '[Y/N]' in p else '')
        t = self.h.dummy(s)
        t.record_recognition_geometry(float('nan'), 0.)
        t.checkpoint()
        self.assertEqual(adjud.outcome_gate(t.manifest),'failure_only')

    def test_correct_both_directions_and_all_derived_files(self):
        self.run_case(answers=['N'], reasons=['wrong input'])
        attempts = (self.h.out/'attempts.csv').read_bytes()
        g = json.loads(next((self.h.out/'trials').glob('*/result.json')).read_text())
        raw = self.snapshot(Path(g['trial_directory'])/'1')
        with rt.Session(self.h.out) as s:
            for value in (1,0,1):
                event = adjud.administrative_decision(s,'001',1,value,'operator input error',[self.evidence])
                self.assertEqual(s.rows[0]['manual_success'],str(value))
                self.assertEqual(s.manifests[0]['result']['manual_success'],value)
                summary = json.loads((s.root/'summary.json').read_text())
                self.assertEqual(summary['success_count'],value)
                self.assertEqual(summary['completed_trials'],1)
                self.assertEqual(summary['total_attempt_count'],1)
                import csv
                with (s.root/'book_summary.csv').open() as f: book = next(csv.DictReader(f))
                self.assertEqual(book['success_count'],str(value))
                saved = s.root/'adjudications'/event['event_id']
                self.assertTrue((saved/'committed.json').exists())
                self.assertEqual((saved/event['evidence'][0]['saved_file']).read_bytes(),self.evidence.read_bytes())
            self.assertEqual(len(s.manifests[0]['decision_history']),3)
            self.assertEqual(s.manifests[0]['original_decision']['manual_success'],0)
        self.assertEqual((self.h.out/'attempts.csv').read_bytes(),attempts)
        self.assertEqual(self.snapshot(Path(g['trial_directory'])/'1'),raw)

    def test_reassignment_missing_evidence_and_known_failure_corrections_rejected(self):
        self.run_case(scenario='current_exhausted',answers=['N'])
        with rt.Session(self.h.out) as s:
            before = self.snapshot(s.root)
            for trial,attempt,evidence in [('002',4,[self.evidence]),('001',1,[self.evidence]),('001',4,[])]:
                with self.assertRaises(ValueError): adjud.administrative_decision(s,trial,attempt,1,'reason',evidence)
            with self.assertRaises(ValueError): adjud.administrative_decision(s,'001',4,1,'reason',[self.evidence])
            self.assertEqual(before,self.snapshot(s.root))

    def test_administrative_transaction_recovers_each_write_boundary(self):
        for break_at in range(1,5):
            with self.subTest(break_at=break_at):
                self.run_case(answers=['N'])
                with rt.Session(self.h.out) as s:
                    real = rt.atomic_bytes; writes=[]
                    def interrupted(path,data):
                        if (s.root/'adjudications/pending.json').exists() and 'adjudications' not in Path(path).relative_to(s.root).parts:
                            writes.append(path)
                            if len(writes)==break_at: raise OSError('mock power interruption')
                        return real(path,data)
                    with patch.object(rt,'atomic_bytes',side_effect=interrupted):
                        with self.assertRaises(OSError): adjud.administrative_decision(s,'001',1,1,'correction',[self.evidence])
                with rt.Session(self.h.out) as recovered:
                    self.assertEqual(recovered.rows[0]['manual_success'],'1')
                    self.assertEqual(json.loads((recovered.root/'summary.json').read_text())['success_count'],1)
                    self.assertEqual(len(recovered.manifests[0]['decision_history']),1)
                    self.assertFalse((recovered.root/'adjudications/pending.json').exists())

    def test_corrupt_transaction_never_overwrites_unrelated_data(self):
        self.run_case(answers=['N'])
        with rt.Session(self.h.out) as s:
            with patch.object(adjud,'recover_transaction',side_effect=OSError('interruption')):
                with self.assertRaises(OSError): adjud.administrative_decision(s,'001',1,1,'reason',[self.evidence])
        (self.h.out/'results.csv').write_bytes(b'unrelated content')
        with self.assertRaises(RuntimeError):
            with rt.Session(self.h.out): pass
        self.assertEqual((self.h.out/'results.csv').read_bytes(),b'unrelated content')

    def test_pending_resolution_requires_evidence_and_preserves_attempt(self):
        r = self.run_case(scenario='safe_stop')
        before = (self.h.out/'attempts.csv').read_bytes()
        with rt.Session(self.h.out) as s:
            with self.assertRaises(ValueError): adjud.administrative_decision(s,'001',1,1,'uncertain',[self.evidence],resolve_pending=True)
            self.assertEqual(len(s.pending),1)
            event=adjud.administrative_decision(s,'001',1,0,'Confirmed external power interruption, no extraction',[self.evidence],resolve_pending=True,category='external_interruption')
            self.assertIsNone(event['before_success'])
            self.assertEqual(s.rows[0]['manual_success'],'0')
            self.assertFalse(s.pending)
            self.assertEqual(json.loads((s.root/'summary.json').read_text())['failure_count'],1)
        self.assertEqual((self.h.out/'attempts.csv').read_bytes(),before)

    def test_task_failure_cannot_be_external_interruption(self):
        self.run_case(scenario='tracking_start_failure',review=False)
        with rt.Session(self.h.out) as s:
            s.prepare_stopped_review(s.pending[0])
            with self.assertRaises(ValueError): adjud.administrative_decision(s,'001',1,0,'exclude failure',[self.evidence],resolve_pending=True,category='external_interruption')
            self.assertEqual(len(s.pending),1)

    def test_unknown_after_extraction_needs_evidence_for_success(self):
        s=self.h.fresh();t=self.h.dummy(s,status='interrupted')
        t.record_execution_stage('extraction_returned')
        t.finish(background=True)
        s.prepare_stopped_review(t.manifest)
        with self.assertRaises(rt.ExperimentPending): s.collect_manual(t.manifest)
        with rt.Session(self.h.out) as locked:
            with self.assertRaises(ValueError): adjud.administrative_decision(locked,'001',1,1,'observed success',[],resolve_pending=True)
            adjud.administrative_decision(locked,'001',1,1,'Video confirms prescribed holding position',[self.evidence],resolve_pending=True)
            self.assertEqual(locked.rows[0]['manual_success'],'1')

    def test_cli_admin_invalid_arguments_never_launch_worker(self):
        with patch.object(cli,'run_worker') as worker, patch.object(cli,'stopped_probe') as probe:
            self.assertEqual(cli.main(['--decision','Y','--results-root',str(self.h.out)]),2)
            self.assertEqual(cli.main(['--correct-result','001','--results-root',str(self.h.out)]),2)
            worker.assert_not_called(); probe.assert_not_called()

    def test_refreeze_started_or_reserved_experiment_is_forbidden(self):
        self.run_case()
        with rt.Session(self.h.out) as s:
            before=self.snapshot(s.root)
            with self.assertRaises(RuntimeError): conditions.refreeze(s)
            self.assertEqual(before,self.snapshot(s.root))

    def test_refreeze_archives_old_preparation_and_rejects_unrelated_changes(self):
        value={'target_height_m':.075,'plan':{'books':harness.BOOKS},
               'retry_rules':{'maximum_attempts_including_initial':4},
               'source_sha256':{'unrelated.py':'same'}}
        with rt.Session(self.h.out) as s:
            with patch.object(conditions,'collect_conditions',return_value=value): conditions.prepare(s)
            old=(s.root/conditions.CONDITIONS_FILE).read_bytes()
            changed=copy.deepcopy(value);changed['source_sha256']['unrelated.py']='different'
            with patch.object(conditions,'collect_conditions',return_value=changed):
                with self.assertRaises(RuntimeError):conditions.refreeze(s)
            self.assertEqual((s.root/conditions.CONDITIONS_FILE).read_bytes(),old)
            changed=copy.deepcopy(value)
            changed['source_sha256'][str((harness.SCRIPT/'experiment_runtime.py').relative_to(conditions.PROJECT_ROOT))]='new'
            with patch.object(conditions,'collect_conditions',return_value=changed): saved=conditions.refreeze(s)
            archive=Path(saved['previous_preparation_directory'])
            self.assertEqual((archive/conditions.CONDITIONS_FILE).read_bytes(),old)
            self.assertFalse(s.pending);self.assertEqual(s.rows,[]);self.assertEqual(s.attempt_rows,[])
            self.assertEqual(s.next_plan['trial_id'],'001')
            self.assertFalse((s.root/'experiment_start.json').exists())

    def test_before_motion_interruption_is_not_automatically_decided(self):
        s=self.h.fresh();t=self.h.dummy(s,status='interrupted')
        t.record_execution_stage('before_retrieval_motion');t.finish(background=True)
        s.prepare_stopped_review(t.manifest)
        with self.assertRaises(rt.ExperimentPending):s.collect_manual(t.manifest)
        self.assertIsNone(s.pending[0]['result'])
        with rt.Session(self.h.out) as locked:
            adjud.administrative_decision(locked,'001',1,0,'Confirmed no extraction',[self.evidence],resolve_pending=True)
            with self.assertRaises(ValueError):adjud.administrative_decision(locked,'001',1,1,'Cannot infer success',[self.evidence])
            self.assertEqual(locked.rows[0]['manual_success'],'0')

    def test_cli_correction_never_touches_hardware_or_changes_plan(self):
        self.run_case(answers=['N'])
        plan=(self.h.out/'experiment_plan.csv').read_bytes()
        with patch.object(cli,'run_worker') as worker, patch.object(cli,'stopped_probe') as probe:
            self.assertEqual(cli.main(['--results-root',str(self.h.out),'--correct-result','001',
                '--attempt-id','1','--decision','Y','--reason','mistyped N','--evidence',str(self.evidence)]),0)
            worker.assert_not_called();probe.assert_not_called()
        self.assertEqual(self.h.rows()[0]['manual_success'],'1')
        self.assertEqual((self.h.out/'experiment_plan.csv').read_bytes(),plan)


if __name__=='__main__': unittest.main()
