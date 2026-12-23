from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from storage_roc.plan import PLAN_PATH, read_plan, sha256_file
from storage_roc.records import append_trial_result, read_rows


def _result(status: str) -> dict[str, object]:
    row = read_plan()[0]
    return {
        "trial_id": row["trial_id"],
        "pair_id": row["pair_id"],
        "condition": row["condition"],
        "status": status,
        "target_iou_bin": row["target_iou_bin"],
        "actual_iou": 0.35,
        "error_type": row["error_type"],
        "random_seed": row["random_seed"],
        "motion_executed": False,
    }


class RecordTests(unittest.TestCase):
    def test_interrupted_attempt_can_resume_without_plan_mutation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            trials = Path(directory) / "trials.csv"
            before = sha256_file(PLAN_PATH)
            append_trial_result(_result("interrupted"), path=trials)
            append_trial_result(_result("success"), path=trials)
            rows = read_rows(trials)
            self.assertEqual([row["attempt_id"] for row in rows], ["T001-A01", "T001-A02"])
            self.assertEqual(sha256_file(PLAN_PATH), before)

    def test_second_pair_member_requires_layout_restore_evidence(self) -> None:
        row = read_plan()[1]
        result = {
            "trial_id": row["trial_id"], "pair_id": row["pair_id"],
            "condition": row["condition"], "status": "success",
            "target_iou_bin": row["target_iou_bin"], "actual_iou": 0.35,
            "error_type": row["error_type"], "random_seed": row["random_seed"],
        }
        with tempfile.TemporaryDirectory() as directory:
            trials = Path(directory) / "trials.csv"
            with self.assertRaisesRegex(ValueError, "restoration evidence"):
                append_trial_result(result, path=trials)
            result["layout_restore_confirmed"] = "true"
            result["layout_restore_evidence"] = "operator photo and layout ID checked"
            append_trial_result(result, path=trials)
            self.assertEqual(len(read_rows(trials)), 1)
