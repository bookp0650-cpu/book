"""Cleanup failures must remain visible and must not skip later cleanup."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import experiment_shutdown as shut
import experiment_conditions as conditions
from experiment_runtime import ExperimentPaused, ExperimentComplete, ExperimentHalt

class Shutdown(unittest.TestCase):
    def test_each_failure_still_runs_every_step_and_is_durable(self):
        names=['hand_torque_off','hand_close_port','destroy_target_publisher','destroy_main_node','ros_shutdown']
        for failure in [None,*names]:
            with self.subTest(failure=failure),tempfile.TemporaryDirectory() as tmp:
                events=[]
                def action(name):
                    def run(*args):
                        events.append(name)
                        if name==failure:raise OSError('mock '+name)
                    return run
                hand=SimpleNamespace(disable_torque=action(names[0]),close_port=action(names[1]))
                tp=SimpleNamespace(destroy_node=action(names[2]));node=SimpleNamespace(destroy_node=action(names[3]))
                ros=SimpleNamespace(shutdown=action(names[4]))
                with contextlib.redirect_stderr(io.StringIO()) as err:
                    if failure:
                        with self.assertRaises(shut.ShutdownError):shut.cleanup_main(tmp,hand,1,tp,node,ros)
                        self.assertIn(failure,err.getvalue())
                    else:shut.cleanup_main(tmp,hand,1,tp,node,ros)
                self.assertEqual(events,names)
                record=json.loads(next((Path(tmp)/'logs/shutdown').glob('main_*.json')).read_text())
                self.assertEqual(record['success'],failure is None)
                self.assertEqual([s['operation'] for s in record['steps']],names)
                self.assertEqual([s['operation'] for s in record['steps'] if not s['success']],[] if failure is None else [failure])

    def test_multiple_failures_and_bad_sdk_return_are_all_reported(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaisesRegex(shut.ShutdownError,'first.*second'):
                shut.cleanup_steps(tmp,'main',[('first',lambda:False),('second',lambda:7),('last',lambda:None)])
            record=json.loads(next((Path(tmp)/'logs/shutdown').glob('*.json')).read_text())
            self.assertTrue(record['steps'][-1]['success'])

    def test_log_save_failure_is_non_success_after_cleanup(self):
        events=[]
        with tempfile.TemporaryDirectory() as tmp,patch.object(shut,'atomic_json',side_effect=OSError('disk full')),contextlib.redirect_stderr(io.StringIO()) as err:
            with self.assertRaisesRegex(shut.ShutdownError,'shutdown_record'):
                shut.cleanup_steps(tmp,'main',[('off',lambda:events.append('off')),('close',lambda:events.append('close'))])
        self.assertEqual(events,['off','close']);self.assertIn('disk full',err.getvalue())

    def test_pause_or_complete_success_notice_only_after_ocr_cleanup(self):
        for event in (ExperimentPaused,ExperimentComplete):
            with tempfile.TemporaryDirectory() as tmp:
                def run():raise event()
                def cleanup():self.assertEqual(output.getvalue(),'')
                with contextlib.redirect_stdout(io.StringIO()) as output:shut.worker_lifecycle(run,cleanup,tmp)
                self.assertIn('[EXPERIMENT]',output.getvalue())

    def test_ocr_failure_suppresses_pause_and_complete_notices(self):
        for event in (ExperimentPaused,ExperimentComplete):
            with tempfile.TemporaryDirectory() as tmp:
                def run():raise event()
                def cleanup():raise OSError('OCR still running')
                with contextlib.redirect_stdout(io.StringIO()) as output,contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(shut.ShutdownError):shut.worker_lifecycle(run,cleanup,tmp)
                self.assertEqual(output.getvalue(),'')
                record=json.loads(next((Path(tmp)/'logs/shutdown').glob('ocr_*.json')).read_text())
                self.assertFalse(record['success'])

    def test_main_cleanup_failure_and_interrupt_are_not_success(self):
        for error in (shut.ShutdownError('hand off failed'),ExperimentHalt('halt'),KeyboardInterrupt(),RuntimeError('init failed')):
            with tempfile.TemporaryDirectory() as tmp:
                events=[]
                def run():raise error
                with contextlib.redirect_stdout(io.StringIO()) as output:
                    with self.assertRaises(type(error)):shut.worker_lifecycle(run,lambda:events.append('ocr'),tmp)
                self.assertEqual(events,['ocr']);self.assertEqual(output.getvalue(),'')

    def test_frozen_ocr_model_dictionary_rejects_changed_hash(self):
        with patch.object(conditions,'sha256',return_value='changed'):
            with self.assertRaisesRegex(RuntimeError,'model or dictionary'):
                conditions.verified_recognition_models()

    def test_default_root_is_new_pilot_v2_root(self):
        self.assertEqual(conditions.DEFAULT_RESULTS_ROOT.name,'manip_100test_75mm_pilot_v2_20261216')

if __name__=='__main__':unittest.main()
