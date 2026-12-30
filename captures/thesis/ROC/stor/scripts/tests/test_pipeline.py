from __future__ import annotations

from storage_roc.dry_run import MockStorageRocAdapter, synthetic_points
from storage_roc.pipeline import run_trial
from storage_roc.plan import generate_plan
import unittest
import tempfile
from pathlib import Path


class PipelineTests(unittest.TestCase):
    def test_both_conditions_use_same_function_and_view_policy(self) -> None:
        pair = generate_plan()[:2]
        outputs, calls = [], []
        for row in pair:
            adapter = MockStorageRocAdapter()
            outputs.append(run_trial(row, adapter, annotator=synthetic_points, execute_motion=False))
            calls.append(adapter.calls)
        self.assertEqual(outputs[0]["captured_view_ids"], outputs[1]["captured_view_ids"])
        self.assertEqual(outputs[0]["selection_basis"], "current_storage_recognition_not_gt")
        self.assertEqual(outputs[1]["selection_basis"], "current_storage_recognition_not_gt")
        self.assertTrue(calls[0][0].startswith("prepare:"))
        self.assertTrue(calls[1][0].startswith("prepare:"))
        self.assertEqual(calls[0][1:], calls[1][1:])
        self.assertIs(outputs[0]["method_e"]["executed"], True)
        self.assertIs(outputs[1]["method_e"]["executed"], True)

    def test_view3_common_rule_for_both_pair_members(self) -> None:
        pair = generate_plan()[12:14]
        outputs = [
            run_trial(row, MockStorageRocAdapter(), annotator=synthetic_points, execute_motion=False)
            for row in pair
        ]
        self.assertTrue(all(output["captured_view_ids"] == ["view1", "view2", "view3"] for output in outputs))

    def test_without_prepares_book_only_after_target_freeze_when_motion_enabled(self) -> None:
        row = generate_plan()[0]
        adapter = MockStorageRocAdapter()
        output = run_trial(row, adapter, annotator=synthetic_points, execute_motion=True)
        self.assertIs(output["selection_frozen_before_artificial_error"], True)
        self.assertLess(adapter.calls.index("recalculate"), adapter.calls.index("prepare_book_after_without"))
        self.assertLess(adapter.calls.index("prepare_book_after_without"), adapter.calls.index("mock_motion"))

    def test_mask_artifacts_are_saved_per_trial(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = run_trial(
                generate_plan()[0], MockStorageRocAdapter(),
                annotator=synthetic_points, execute_motion=False,
                artifact_dir=Path(directory) / "masks",
            )
            paths = output["mask_artifacts"]
            for key in (
                "rgb_path", "gt_mask_path", "artificial_mask_path",
                "comparison_overlay_path",
            ):
                self.assertTrue(Path(paths[key]).is_file(), key)
