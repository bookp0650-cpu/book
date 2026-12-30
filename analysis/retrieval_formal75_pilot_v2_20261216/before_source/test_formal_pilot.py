"""Preparation and pilot progress must never write the formal experiment."""
import contextlib,hashlib,io,json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import experiment_conditions as cond
import experiment_runtime as rt
import test_progress_gaps as gaps
import inspect_saved_run

class SeparateRoots(unittest.TestCase):
    def test_new_prepare_same_conditions_plan_and_pilot_q_preserves_formal_001(self):
        fixture=gaps.GapProgress();fixture.setUp()
        try:
            base=Path(fixture.temp.name);formal=base/'formal';pilot=base/'pilot'
            value={'target_height_m':.075,'plan':{'books':gaps.BOOKS},'retry_rules':{'maximum_attempts_including_initial':4}}
            with patch.object(cond,'collect_conditions',return_value=value):
                for root in (formal,pilot):
                    with rt.Session(root) as s:cond.prepare(s)
                    cond.validate_prepared(root)
            self.assertEqual((formal/'experiment_plan.csv').read_bytes(),(pilot/'experiment_plan.csv').read_bytes())
            def snapshot(root):return {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file()}
            before=snapshot(formal)
            fixture.root=pilot;s=rt.Session(pilot,stopped_check=lambda:None);s.load()
            s.input_fn=lambda p:'Y' if '[Y/N]' in p else 'q'
            with self.assertRaises(rt.ExperimentPaused):fixture.attempt(s).finish()
            self.assertEqual(before,snapshot(formal))
            f=rt.Session(formal);f.load();self.assertEqual(f.next_plan['trial_id'],'001')
            self.assertEqual(f.rows,[]);self.assertEqual(f.attempt_rows,[]);self.assertFalse(f.pending);self.assertIsNone(f.needs_restoration)
            p=rt.Session(pilot);p.load();self.assertEqual(p.next_plan['trial_id'],'002');self.assertEqual(len(p.rows),1)
            before_p=snapshot(pilot)
            with contextlib.redirect_stdout(io.StringIO()):inspect_saved_run.inspect(pilot)
            self.assertEqual(before_p,snapshot(pilot))
        finally:fixture.doCleanups()

if __name__=='__main__':unittest.main()
