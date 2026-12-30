from __future__ import annotations

import tempfile
from pathlib import Path
import unittest

from storage_roc.analysis import analyze, calculate_roc
from storage_roc.plan import read_plan
from storage_roc.records import append_trial_result


class AnalysisTests(unittest.TestCase):
    def _append_pair(self, path: Path, pair_rows, *, iou: float, success: bool) -> None:
        for row in pair_rows:
            append_trial_result(
                {
                    **row,
                    "status": "success" if success else "failure",
                    "iou_bin": row["target_iou_bin"],
                    "iou_actual": iou,
                    "layout_restore_confirmed": "true",
                    "layout_restore_evidence": "synthetic test fixture",
                    "outcome_source": "synthetic_test_only",
                },
                path=path,
            )

    def test_roc_auc_plots_bins_and_pairs_from_separate_synthetic_results(self) -> None:
        plan = read_plan()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            results = root / "synthetic_trials.csv"
            self._append_pair(results, plan[0:2], iou=0.31, success=False)
            self._append_pair(results, plan[2:4], iou=0.59, success=True)
            summary = analyze(results_path=results, output_dir=root / "analysis")
            self.assertEqual(summary["valid_trial_count"], 4)
            self.assertEqual(summary["complete_pair_count"], 2)
            for condition in ("with_held_book", "without_held_book"):
                self.assertTrue(summary["roc"][condition]["computable"])
                self.assertAlmostEqual(summary["roc"][condition]["auc"], 1.0)
                self.assertAlmostEqual(
                    summary["roc"][condition]["youden"]["threshold"], 0.59
                )
            for name in ("roc_with.png", "roc_without.png", "roc_comparison.png"):
                self.assertTrue((root / "analysis" / name).is_file(), name)
                self.assertTrue((root / "analysis" / name.replace(".png", ".pdf")).is_file())

    def test_one_class_and_zero_results_are_not_fabricated(self) -> None:
        one = calculate_roc([0.9, 0.8], [True, True])
        self.assertFalse(one["computable"])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            summary = analyze(
                results_path=root / "missing.csv",
                output_dir=root / "analysis",
            )
            self.assertEqual(summary["analysis_status"], "no_valid_results")
            self.assertEqual(summary["plots_created"], [])

    def test_technical_invalid_is_excluded(self) -> None:
        row = read_plan()[0]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trials.csv"
            append_trial_result(
                {
                    **row,
                    "status": "technical_invalid",
                    "iou_bin": row["target_iou_bin"],
                    "failure_reason": "synthetic controller error",
                },
                path=path,
            )
            summary = analyze(
                results_path=path,
                output_dir=Path(directory) / "analysis",
            )
            self.assertEqual(summary["valid_trial_count"], 0)
            self.assertEqual(summary["excluded_latest_attempts"]["technical_invalid"], 1)


if __name__ == "__main__":
    unittest.main()
