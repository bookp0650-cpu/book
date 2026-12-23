from __future__ import annotations

import tempfile
from pathlib import Path
import unittest

from storage_roc.analysis import analyze
from storage_roc.dry_run import MockStorageRocAdapter, synthetic_points
from storage_roc.motion_1011_verified import Verified1011MotionPrimitives
from storage_roc.motion_sequence import execute_1011_motion_sequence
from storage_roc.pipeline import run_trial
from storage_roc.plan import read_plan
from storage_roc.records import append_trial_result, read_rows


class _Arm:
    def __init__(self):
        self.pose = [260.0, -500.0, -120.0, -3.1, 0.0, 3.1]
        self.arm = type("State", (), {"error_code": 0, "warn_code": 0})()

    def get_tcp_pose(self, *, is_radian): return list(self.pose)
    def get_state(self): return 2
    def moveL(self, pose, **kwargs): self.pose = list(pose); return 0
    def _moveL(self, pose, velocity, acceleration, asynchronous): self.pose = list(pose); return 0
    def moveL_relative(self, delta, **kwargs): self.pose = [a+b for a, b in zip(self.pose, delta)]; return 0
    def moveJ_to_capture_right(self, **kwargs): return 0


class _MotionAdapter(MockStorageRocAdapter):
    def __init__(self, motion_log: Path) -> None:
        super().__init__()
        self.motion_log = motion_log

    def execute_1011_storage_motion(self, selected, geometry, row):
        self.calls.append("1011_motion_sequence")
        return execute_1011_motion_sequence(
            Verified1011MotionPrimitives(xarm=_Arm(), sleep=lambda _s: None),
            reach_target_xyz_mm=list(geometry.target_position),
            classification="direct_insert",
            spacer_required=False,
            spacer_command_angle_deg=None,
            right_arm_travel_y_mm=None,
            release_confirmation=lambda: True,
            log_path=self.motion_log,
        )


class EndToEndMockTests(unittest.TestCase):
    def test_recognition_gt_error_geometry_motion_record_and_analysis(self) -> None:
        plan = read_plan()[:4]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trials = root / "synthetic_e2e_trials.csv"
            for index, row in enumerate(plan):
                trial_dir = root / row["trial_id"]
                adapter = _MotionAdapter(trial_dir / "motion_1011.json")
                output = run_trial(
                    row,
                    adapter,
                    annotator=synthetic_points,
                    execute_motion=True,
                    artifact_dir=trial_dir / "masks",
                )
                success = index >= 2
                append_trial_result(
                    {
                        **row,
                        "status": "success" if success else "failure",
                        "iou_bin": row["target_iou_bin"],
                        "iou_actual": output["actual_iou"],
                        "selected_view": output["selected_view"],
                        "captured_view_ids": output["captured_view_ids"],
                        "method_e_executed": True,
                        "geometry_usable": output["geometry_usable"],
                        "motion_executed": output["motion_executed"],
                        "layout_restore_confirmed": "true",
                        "layout_restore_evidence": "synthetic fixture",
                        "motion_log_path": str(trial_dir / "motion_1011.json"),
                        "gt_mask_path": output["mask_artifacts"]["gt_mask_path"],
                        "artificial_mask_path": output["mask_artifacts"]["artificial_mask_path"],
                        "outcome_source": "synthetic_test_only",
                    },
                    path=trials,
                )
                self.assertIn("1011_motion_sequence", adapter.calls)
                self.assertTrue((trial_dir / "motion_1011.json").is_file())
            self.assertEqual(len(read_rows(trials)), 4)
            summary = analyze(
                results_path=trials,
                output_dir=root / "synthetic_analysis",
            )
            self.assertEqual(summary["valid_trial_count"], 4)
            self.assertEqual(summary["complete_pair_count"], 2)
            self.assertTrue(summary["roc"]["with_held_book"]["computable"])
            self.assertTrue(summary["roc"]["without_held_book"]["computable"])


if __name__ == "__main__":
    unittest.main()
