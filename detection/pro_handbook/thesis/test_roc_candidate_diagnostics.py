from __future__ import annotations

import contextlib
import io
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from detection.pro_handbook.thesis import roc_experiment as roc


class RocCandidateDiagnosticsTest(unittest.TestCase):
    def test_partial_holes_failure_prints_all_candidate_iou_statistics(self):
        gt = np.ones((4, 4), dtype=bool)
        actual_ious = [0.61, 0.72, 0.83]
        output = io.StringIO()

        with (
            patch.object(
                roc,
                "generate_candidate",
                return_value=(gt.copy(), {}),
            ),
            patch.object(roc, "mask_iou", side_effect=actual_ious),
            contextlib.redirect_stdout(output),
            self.assertRaisesRegex(
                RuntimeError,
                "no partial_holes candidate reached IoU bin 2",
            ),
        ):
            roc.generate_for_bin(
                gt,
                "partial_holes",
                2,
                seed=59,
                max_attempts=len(actual_ious),
            )

        text = output.getvalue()
        self.assertIn("[ROC PARTIAL-HOLES CANDIDATE FAILURE]", text)
        self.assertIn("candidate_count = 3", text)
        self.assertIn("actual_iou_min  = 0.61", text)
        self.assertIn("actual_iou_max  = 0.83", text)
        self.assertIn("actual_iou_mean = 0.72", text)

    def test_partial_holes_success_prints_no_failure_diagnostics(self):
        gt = np.ones((4, 4), dtype=bool)
        output = io.StringIO()

        with (
            patch.object(
                roc,
                "generate_candidate",
                return_value=(gt.copy(), {}),
            ),
            patch.object(roc, "mask_iou", side_effect=[0.61, 0.50]),
            contextlib.redirect_stdout(output),
        ):
            result = roc.generate_for_bin(
                gt,
                "partial_holes",
                2,
                seed=59,
                max_attempts=3,
            )

        self.assertEqual(result.attempts, 2)
        self.assertEqual(result.iou, 0.50)
        self.assertNotIn("CANDIDATE FAILURE", output.getvalue())

    def test_local_addition_keeps_its_existing_diagnostic_path(self):
        gt = np.zeros((4, 4), dtype=bool)
        gt[1:3, 1:3] = True
        candidate = np.ones_like(gt)
        output = io.StringIO()

        with (
            patch.object(
                roc,
                "generate_candidate",
                return_value=(candidate, {}),
            ),
            patch.object(roc, "mask_iou", side_effect=[0.20, 0.30]),
            contextlib.redirect_stdout(output),
            self.assertRaises(roc.CandidateGenerationError),
        ):
            roc.generate_for_bin(
                gt,
                "local_region_addition",
                2,
                seed=59,
                max_attempts=2,
            )

        text = output.getvalue()
        self.assertIn("[ROC LOCAL-ADDITION CANDIDATE FAILURE]", text)
        self.assertNotIn("[ROC PARTIAL-HOLES CANDIDATE FAILURE]", text)


class RocShapeAdaptiveGenerationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(roc.PROJECT_ROOT) / "captures/thesis/ROC/severity_config_common.json"
        cls.severity_config = json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def synthetic_mask(width: int, height: int) -> np.ndarray:
        mask = np.zeros((256, 256), dtype=bool)
        x0 = (mask.shape[1] - width) // 2
        y0 = (mask.shape[0] - height) // 2
        mask[y0:y0 + height, x0:x0 + width] = True
        return mask

    def test_five_shapes_reach_all_error_type_and_bin_combinations(self):
        shapes = {
            "very_thin_vertical": self.synthetic_mask(12, 180),
            "thick_vertical": self.synthetic_mask(70, 180),
            "horizontal": self.synthetic_mask(180, 30),
            "small": self.synthetic_mask(20, 30),
            "large": self.synthetic_mask(160, 160),
        }
        for shape_index, (shape_name, gt) in enumerate(shapes.items()):
            for error_index, error_type in enumerate(roc.ERROR_TYPES):
                for bin_id, low, high, high_inclusive in roc.IOU_BINS:
                    with self.subTest(
                        shape=shape_name,
                        error_type=error_type,
                        bin=bin_id,
                    ):
                        result = roc.generate_for_bin(
                            gt,
                            error_type,
                            bin_id,
                            seed=1000 + shape_index * 100 + error_index * 10 + bin_id,
                            severity_ranges=self.severity_config,
                            max_attempts=1,
                        )
                        self.assertGreaterEqual(result.iou, low)
                        if high_inclusive:
                            self.assertLessEqual(result.iou, high)
                        else:
                            self.assertLess(result.iou, high)
                        if error_type in {"expansion", "local_region_addition"}:
                            self.assertTrue(np.all(gt <= result.mask))
                            self.assertTrue(np.any(result.mask & ~gt))
                        else:
                            self.assertTrue(np.all(result.mask <= gt))
                            self.assertTrue(np.any(gt & ~result.mask))

    def test_seed_reproducibility_for_all_error_types_and_bins(self):
        gt = self.synthetic_mask(12, 180)
        for error_type in roc.ERROR_TYPES:
            for bin_id, _low, _high, _inclusive in roc.IOU_BINS:
                first = roc.generate_for_bin(
                    gt,
                    error_type,
                    bin_id,
                    seed=20261025,
                    severity_ranges=self.severity_config,
                    max_attempts=1,
                )
                second = roc.generate_for_bin(
                    gt,
                    error_type,
                    bin_id,
                    seed=20261025,
                    severity_ranges=self.severity_config,
                    max_attempts=1,
                )
                self.assertTrue(np.array_equal(first.mask, second.mask))
                self.assertEqual(first.iou, second.iou)
                self.assertEqual(first.parameters, second.parameters)
                self.assertEqual(first.attempts, second.attempts)

    def test_thin_partial_holes_bin2_reaches_bin_by_attempt_33(self):
        gt = self.synthetic_mask(12, 180)
        result = roc.generate_for_bin(
            gt,
            "partial_holes",
            2,
            seed=59,
            severity_ranges=self.severity_config,
            max_attempts=64,
        )
        repeated = roc.generate_for_bin(
            gt,
            "partial_holes",
            2,
            seed=59,
            severity_ranges=self.severity_config,
            max_attempts=64,
        )
        self.assertGreaterEqual(result.iou, 0.45)
        self.assertLess(result.iou, 0.60)
        self.assertLessEqual(result.attempts, 33)
        self.assertTrue(np.array_equal(result.mask, repeated.mask))
        self.assertEqual(result.parameters, repeated.parameters)
        self.assertEqual(result.attempts, repeated.attempts)


if __name__ == "__main__":
    unittest.main()
