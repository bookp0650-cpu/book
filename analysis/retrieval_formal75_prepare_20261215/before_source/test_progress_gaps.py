"""Offline gap/recovery tests. Fixtures and all device callbacks are mocks."""
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import experiment_runtime as rt
import retrieval_100test as cli

BOOKS = [{'book_name': f'book-{i}', 'ISBN_number': f'isbn-{i}'} for i in range(20)]


class GapProgress(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'experiment'
        self.output = io.StringIO()
        self.quiet = contextlib.redirect_stdout(self.output)
        self.quiet.__enter__()
        self.addCleanup(self.quiet.__exit__, None, None, None)

    def seed(self, ids, unrestored=()):
        s = rt.Session(self.root, stopped_check=Mock())
        s.register_master(BOOKS, 4)
        groups = []
        for i in ids:
            plan = rt.plan_for(i, BOOKS)
            p = self.root / 'trials' / f'{i:03d}_mock'
            (p / '1').mkdir(parents=True)
            row = dict.fromkeys(rt.ATTEMPT_FIELDS)
            row.update(plan, attempt=1, attempt_id=1, timestamp=f'2026-01-01T00:{i//60:02d}:{i%60:02d}+09:00',
                       original_capture_path=str(p / 'original'), capture_path=str(p / '1'),
                       program_status='success', correction_status='not_reached', retrieval_total_time_s=1.)
            a = {'row': row, 'phase': 'recorded', 'correction': {}, 'details': {}}
            result = {k: row.get(k) for k in rt.RESULT_FIELDS}
            result.update(manual_success=1, attempt_count=1, retry_count=0, capture_path=str(p))
            g = {**plan, 'trial_directory': str(p), 'timestamp': row['timestamp'], 'max_attempts': 4,
                 'phase': 'recorded', 'restoration_confirmed': i not in unrestored,
                 'attempts': [a], 'result': result, 'details': {}, 'experiment_total_time_s': 1.}
            rt.atomic_json(p / 'result.json', g)
            rt.atomic_json(p / '1/attempt_result.json', a)
            groups.append(g)
        rt.atomic_bytes(self.root / 'results.csv', rt.csv_bytes(rt.RESULT_FIELDS) + b''.join(
            rt.csv_bytes(rt.RESULT_FIELDS, g['result']) for g in groups))
        rt.atomic_bytes(self.root / 'attempts.csv', rt.csv_bytes(rt.ATTEMPT_FIELDS) + b''.join(
            rt.csv_bytes(rt.ATTEMPT_FIELDS, g['attempts'][0]['row']) for g in groups))
        s.load()
        return s

    def attempt(self, s, attempt=1, failure=None):
        rt.configure(s)
        s.current_book_index = s.cursor['book_index']
        t = rt.TrialLog(BOOKS[s.current_book_index]['book_name'], attempt, self.root.parent / 'captures')
        t.shot_dir.mkdir(parents=True)
        (t.shot_dir / 'mock.bin').write_bytes(b'mock only')
        if failure:
            t.fail('recognition_failed', failure)
        else:
            t.row['retrieval_status'] = 'success'
        t.end_motion()
        return t

    def test_normal_start_and_resume(self):
        s = self.seed([])
        self.assertEqual(s.next_plan['trial_id'], '001')
        s.input_fn = lambda p: 'Y' if '[Y/N]' in p else ''
        self.attempt(s).finish()
        restarted = rt.Session(self.root); restarted.load()
        self.assertEqual(restarted.next_plan['trial_id'], '002')
        self.assertFalse(restarted.pending)
        self.assertIsNone(restarted.needs_restoration)

    def test_099_gap_and_100_restoration_gate_without_rewriting_100(self):
        s = self.seed([*range(1, 99), 100], unrestored=(100,))
        p = Path(s.manifests[-1]['trial_directory']) / 'result.json'
        original = p.read_bytes()
        self.assertEqual(s.next_plan['trial_id'], '099')
        self.assertEqual(s.needs_restoration['trial_id'], '100')
        with self.assertRaises(RuntimeError):s.preflight()
        with self.assertRaises(rt.ExperimentHalt):self.attempt(s)
        self.assertEqual(p.read_bytes(), original)
        self.assertFalse(s.pending)
        real_session = rt.Session
        with patch.object(cli, 'stopped_probe', Mock()), patch.object(cli, 'run_worker') as worker, \
             patch.object(cli, 'Session', side_effect=lambda root: real_session(root, input_fn=lambda p: 'NO')):
            self.assertEqual(cli.main(['--results-root', str(self.root)]), 2)
            worker.assert_not_called()
        self.assertEqual(p.read_bytes(), original)
        with patch.object(cli, 'stopped_probe', Mock()), patch.object(cli, 'run_worker') as worker, \
             patch('builtins.input', create=True):
            # Session captures its input default at import; inject it explicitly.
            real_session = rt.Session
            inputs = iter(['STOP', ''])
            with patch.object(cli, 'Session', side_effect=lambda root: real_session(root, input_fn=lambda p: next(inputs))):
                self.assertEqual(cli.main(['--results-root', str(self.root)]), 0)
            worker.assert_not_called()
        s.load()
        self.assertIsNone(s.needs_restoration)
        self.assertEqual(s.next_plan['trial_id'], '099')

    def test_finish_099_sorts_rows_and_never_repeats_100(self):
        s = self.seed([*range(1, 99), 100])
        original = (self.root / 'trials/100_mock/result.json').read_bytes()
        s.input_fn = lambda p: 'Y' if '[Y/N]' in p else ''
        with self.assertRaises(rt.ExperimentComplete):self.attempt(s).finish()
        s.load()
        self.assertTrue(s.complete)
        self.assertIsNone(s.next_plan)
        self.assertEqual([r['trial_id'] for r in s.rows], [f'{i:03d}' for i in range(1, 101)])
        self.assertEqual([r['trial_id'] for r in s.attempt_rows], [f'{i:03d}' for i in range(1, 101)])
        self.assertEqual((self.root / 'trials/100_mock/result.json').read_bytes(), original)
        with patch.object(cli, 'run_worker') as worker, patch.object(cli, 'stopped_probe') as probe:
            self.assertEqual(cli.main(['--results-root', str(self.root)]), 0)
            worker.assert_not_called();probe.assert_not_called()

    def test_interrupted_099_is_reviewed_without_physical_replay(self):
        s = self.seed([*range(1, 99), 100])
        t = self.attempt(s)
        # Reserve/running journal exists; process stops before finishing.
        restarted = rt.Session(self.root)
        restarted.load()
        self.assertEqual([g['trial_id'] for g in restarted.pending], ['099'])
        self.assertEqual(restarted.next_plan['trial_id'], '099')
        with self.assertRaises(RuntimeError):restarted.preflight()
        answers = iter(['STOP', 'N', 'interrupted mock'])
        restarted.input_fn = lambda p: next(answers)
        probe = Mock()
        with self.assertRaises(rt.ExperimentPending):
            cli.review_pending(restarted, probe=probe)
        restarted.load()
        self.assertFalse(restarted.complete)
        self.assertEqual([g['trial_id'] for g in restarted.pending], ['099'])
        self.assertFalse(any(r['trial_id'] == '099' for r in restarted.rows))
        self.assertEqual(restarted.pending[0]['attempts'][-1]['row']['program_status'], 'interrupted')
        self.assertTrue(probe.called)

    def test_gap_journal_decision_recovers_after_atomic_csv_write_failure(self):
        s = self.seed([*range(1, 99), 100])
        s.input_fn = lambda p: 'Y' if '[Y/N]' in p else ''
        t = self.attempt(s)
        original = rt.atomic_bytes
        def fail_result(path, content):
            if Path(path) == self.root / 'results.csv':raise OSError('mock atomic commit failure')
            original(path, content)
        with patch.object(rt, 'atomic_bytes', side_effect=fail_result):
            with self.assertRaises(rt.ExperimentHalt):t.finish()
        with rt.Session(self.root) as restarted:
            restarted.recover_decisions()
            self.assertTrue(restarted.complete)
            self.assertEqual(len(restarted.rows), 100)
            self.assertEqual(len(restarted.attempt_rows), 100)
        self.assertEqual([r['trial_id'] for r in restarted.rows][-2:], ['099', '100'])

    def test_duplicate_id_and_changed_committed_row_are_rejected(self):
        s = self.seed([1, 3])
        g = copy.deepcopy(s.manifests[-1]);p = self.root / 'trials/003_duplicate';p.mkdir()
        g['trial_directory'] = str(p);g['attempts'][0]['row']['capture_path'] = str(p/'1')
        rt.atomic_json(p/'result.json', g)
        with self.assertRaisesRegex(RuntimeError, 'Duplicate'):s.load()
        (p/'result.json').unlink();p.rmdir()
        csv = self.root/'results.csv'
        csv.write_bytes(csv.read_bytes().replace(b'book-0', b'changed', 1))
        with self.assertRaisesRegex(RuntimeError, 'durable journal'):s.load()

    def test_gap_attempt_csv_commit_failure_recovers_without_duplicate(self):
        s = self.seed([*range(1, 99), 100])
        t = self.attempt(s)
        original = rt.atomic_bytes
        def fail_attempt(path, content):
            if Path(path) == self.root / 'attempts.csv':raise OSError('mock atomic attempt failure')
            original(path, content)
        with patch.object(rt, 'atomic_bytes', side_effect=fail_attempt):
            with self.assertRaises(rt.ExperimentHalt):t.finish()
        with rt.Session(self.root) as restarted:
            restarted.recover_decisions()
            self.assertEqual(len(restarted.rows), 99)
            self.assertEqual(len(restarted.attempt_rows), 100)
            self.assertEqual([g['trial_id'] for g in restarted.pending], ['099'])
            self.assertEqual([r['trial_id'] for r in restarted.attempt_rows][-2:], ['099', '100'])
            restarted.recover_decisions()
            self.assertEqual(len(restarted.attempt_rows), 100)

    def test_gap_retry_counts_and_null_metrics(self):
        s = self.seed([*range(1, 99), 100]);s.input_fn=lambda p:'Y' if '[Y/N]' in p else ''
        self.attempt(s, failure='book width estimation failed: no_valid_slices').finish(retry=True)
        with self.assertRaises(rt.ExperimentComplete):self.attempt(s, 2).finish()
        stats=rt.summary_for(s.rows,s.attempt_rows)
        self.assertEqual(stats['total_attempt_count'],101)
        self.assertEqual(stats['total_retry_count'],1)
        rows=[r for r in s.attempt_rows if r['trial_id']=='099']
        self.assertEqual([r['attempt_id'] for r in rows],['1','2'])
        self.assertEqual(rows[0]['actual_delta_y_mm'],'')

    def test_lock_and_stopped_verification_still_block(self):
        self.seed([1])
        with rt.Session(self.root):
            with self.assertRaises(BlockingIOError):
                with rt.Session(self.root):pass
        stop=Mock();s=rt.Session(self.root, stopped_check=Mock(side_effect=RuntimeError('moving')),stop_fn=stop)
        with self.assertRaises(rt.ExperimentHalt):s.checked_stopped()
        stop.assert_called_once()


if __name__ == '__main__':unittest.main(verbosity=2)
