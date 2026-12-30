from __future__ import annotations

from storage_roc.baseline import (
    ENTRYPOINT,
    verify_1011_motion_contract,
    verify_current_recognition_contract,
    verify_source_contract,
)
import unittest


class ContractTests(unittest.TestCase):
    def test_current_recognition_contract_is_not_a_1011_comparison(self) -> None:
        report = verify_current_recognition_contract()
        self.assertTrue(report["ok"], report["missing_markers"])
        self.assertIs(report["compared_with_1011"], False)

    def test_combined_contract_separates_recognition_and_motion(self) -> None:
        report = verify_source_contract()
        self.assertTrue(report["ok"], report["missing_markers"])
        self.assertIs(report["recognition_1011_match_required"], False)
        self.assertIn("recognition", report)
        self.assertIn("motion_1011", report)

    def test_fixed_history_and_log_evidence_is_present(self) -> None:
        report = verify_1011_motion_contract()
        self.assertTrue(report["source_markers_ok"], report["missing_markers"])
        self.assertIs(report["live_ready"], False)
        counts = report["historical_log_evidence"]["counts"]
        self.assertGreater(counts["terminal_logs"], 0)
        self.assertEqual(counts["completed_cycles"], 0)
        self.assertEqual(counts["gripper_release_confirmed"], 0)
        self.assertEqual(counts["post_release_retreat_confirmed"], 0)
        self.assertGreaterEqual(counts["sp_lin_back_completed"], 1)
        self.assertEqual(report["source_implemented_step_numbers"], list(range(1, 11)))
        self.assertEqual(
            report["live_success_confirmed_step_numbers"],
            [1, 2, 3, 4, 7, 8],
        )
        self.assertEqual(counts["sp_rot_reset_468_completed"], 1)

    def test_live_0911_fallback_is_explicitly_prohibited(self) -> None:
        from storage_roc.live import LiveExecutionBlocked, run_live_trial
        with self.assertRaisesRegex(LiveExecutionBlocked, "0911"):
            run_live_trial()

    def test_live_block_is_motion_not_recognition_1011_match(self) -> None:
        from storage_roc.live import LiveExecutionBlocked, run_live_trial
        with self.assertRaises(LiveExecutionBlocked) as caught:
            run_live_trial()
        message = str(caught.exception)
        self.assertIn("Current recognition is accepted", message)
        self.assertIn("source-parity primitives exist", message)
        self.assertIn("Hand open/close/grasp is outside", message)
        self.assertNotIn("byte-identical 2026-10-11 source and its artificial-mask", message)
