"""Offline geometry logging, historical extraction and CSV compatibility tests."""
import contextlib
import io
import json
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import collect_saved_book_geometry as audit
import experiment_runtime as rt
import test_retrieval_100test as harness


class GeometryLogging(unittest.TestCase):
    def fresh(self):
        h = harness.Regression(methodName='runTest')
        h.setUp()
        self.addCleanup(h.doCleanups)
        return h

    def test_retry_values_match_actual_gripper_argument_and_raw_recognition(self):
        for scenario in ('current_retry', 'empty_retry'):
            with self.subTest(scenario=scenario):
                h = self.fresh()
                result = h.run_sequence(scenario=scenario)
                rows = h.attempt_rows()
                for i, row in enumerate(rows, 1):
                    self.assertEqual(float(row['estimated_book_width_mm']), 25 + i)
                    self.assertAlmostEqual(float(row['estimated_book_roll_deg']), 92 + i)
                    self.assertEqual(float(row['commanded_gripper_opening_mm']), 25 + i)
                    folder = Path(row['capture_path'])
                    saved = json.loads((folder / 'result.json').read_text())
                    self.assertEqual(saved, json.loads((folder / 'attempt_result.json').read_text()))
                    group = json.loads((folder.parent / 'result.json').read_text())
                    for field in rt.GEOMETRY_FIELDS:
                        self.assertEqual(saved['row'][field], group['attempts'][i - 1]['row'][field])
                        self.assertEqual(float(row[field]), saved['row'][field])
                    self.assertEqual(saved['details']['gripper_opening']['status'], 'call_returned')
                # Existing regression compares actual mock motion arguments with base.
                self.assertEqual(len(result['recognitions']), 2)

    def test_unreached_or_failed_opening_is_unknown(self):
        h = self.fresh()
        h.run_sequence(scenario='tracking_start_failure', answers=['N'])
        row, = h.attempt_rows()
        self.assertEqual(float(row['estimated_book_width_mm']), 25.)
        self.assertEqual(row['commanded_gripper_opening_mm'], '')
        h = self.fresh()
        h.run_sequence(scenario='recognition_exception', answers=['N'])
        row, = h.attempt_rows()
        self.assertTrue(all(row[field] == '' for field in rt.GEOMETRY_FIELDS))
        h = self.fresh()
        session = h.fresh()
        attempt = h.dummy(session)
        attempt.record_gripper_opening(27., completed=False)
        self.assertIsNone(attempt.row['commanded_gripper_opening_mm'])
        self.assertEqual(attempt.entry['details']['gripper_opening']['status'], 'call_started')

    def legacy_fixture(self):
        h = self.fresh()
        h.run_sequence()
        path = next((h.out / 'trials').glob('*/result.json'))
        group = json.loads(path.read_text())
        for e in group['attempts']:
            for field in rt.GEOMETRY_FIELDS:
                e['row'].pop(field, None)
            for directory in (Path(e['row']['capture_path']), Path(e['row']['original_capture_path'])):
                for filename in ('attempt_result.json', 'result.json'):
                    artifact = directory / filename
                    saved = json.loads(artifact.read_text())
                    for field in rt.GEOMETRY_FIELDS:
                        saved['row'].pop(field, None)
                    artifact.write_text(json.dumps(saved))
        path.write_text(json.dumps(group))
        csv_path = h.out / 'attempts.csv'
        raw = rt.csv_bytes(rt.LEGACY_ATTEMPT_FIELDS) + b''.join(
            rt.csv_bytes(rt.LEGACY_ATTEMPT_FIELDS, e['row']) for e in group['attempts'])
        csv_path.write_bytes(raw)
        return h, path, csv_path, raw

    def test_old_csv_read_only_and_locked_upgrade_preserve_journal(self):
        h, manifest, path, old = self.legacy_fixture()
        journal = manifest.read_bytes()
        rt.Session(h.out).load()
        self.assertEqual(path.read_bytes(), old)
        with rt.Session(h.out) as session:
            self.assertEqual(len(session.attempt_rows), 1)
            self.assertTrue(all(session.attempt_rows[0][key] == '' for key in rt.GEOMETRY_FIELDS))
        self.assertEqual(manifest.read_bytes(), journal)
        backup, = h.out.glob('attempts.csv.pre_geometry.*.bak')
        self.assertEqual(backup.read_bytes(), old)
        migrated = path.read_bytes()
        with rt.Session(h.out):
            pass
        self.assertEqual(path.read_bytes(), migrated)
        h.run_sequence()
        self.assertEqual(len(h.attempt_rows()), 2)
        self.assertEqual(h.attempt_rows()[1]['estimated_book_width_mm'], '25.0')

    def test_corrupt_legacy_csv_is_not_upgraded(self):
        h, _, path, old = self.legacy_fixture()
        path.write_bytes(old + b'UNRELATED,DATA\n')
        with self.assertRaises(RuntimeError):
            with rt.Session(h.out):
                pass
        self.assertEqual(path.read_bytes(), old + b'UNRELATED,DATA\n')
        self.assertFalse(list(h.out.glob('attempts.csv.pre_geometry.*.bak')))

    def test_torn_legacy_append_upgrades_only_complete_rows_then_recovers(self):
        h, _, path, old = self.legacy_fixture()
        path.write_bytes(old[:-10])
        with rt.Session(h.out) as session, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(session.attempt_rows, [])
            session.recover_decisions()
            self.assertEqual(len(session.attempt_rows), 1)
        backup, = h.out.glob('attempts.csv.torn.*.bak')
        self.assertEqual(backup.read_bytes(), old[:-10])

    def audit_fixture(self):
        h = self.fresh()
        h.run_sequence()
        row, = h.attempt_rows()
        directory = Path(row['capture_path'])
        value = {'success': True, 'query': row['book_title'],
                 'returned_shot_dir': row['original_capture_path'],
                 'pred_book_width_mm': 13.9, 'roll_rad': -1.88,
                 'current_sam3_width_mm': 99.}
        for name in ('sam3_refined_sam2_width_result.json', 'offline_recognition_result.json'):
            (directory / name).write_text(json.dumps(value))
        manifest = directory.parent / 'result.json'
        group = json.loads(manifest.read_text())
        group['attempts'][0]['row'].pop('commanded_gripper_opening_mm')
        manifest.write_text(json.dumps(group))
        return h, directory, value

    def test_saved_extraction_uses_selected_width_and_does_not_infer_command(self):
        h, directory, value = self.audit_fixture()
        rows, evidence = audit.collect(h.out)
        self.assertEqual(rows[0]['estimated_book_width_mm'], 13.9)
        self.assertAlmostEqual(rows[0]['estimated_book_roll_deg'], math.degrees(-1.88))
        self.assertIsNone(rows[0]['commanded_gripper_opening_mm'])
        self.assertEqual(rows[0]['commanded_gripper_opening_mm_status'], 'not_recorded')
        self.assertIn('sha256', evidence[0]['sources']['offline_recognition_result.json'])

    def test_disagreement_identity_mismatch_and_nan_are_not_filled(self):
        for kind in ('disagree', 'identity', 'nan'):
            with self.subTest(kind=kind):
                h, directory, value = self.audit_fixture()
                if kind == 'disagree':
                    value['pred_book_width_mm'] = 14.
                elif kind == 'identity':
                    value['query'] = 'wrong book'
                else:
                    value['pred_book_width_mm'] = float('nan')
                    (directory / 'sam3_refined_sam2_width_result.json').write_text(json.dumps(value))
                (directory / 'offline_recognition_result.json').write_text(json.dumps(value))
                rows, _ = audit.collect(h.out)
                self.assertIsNone(rows[0]['estimated_book_width_mm'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
