from __future__ import annotations

import numpy as np
import unittest

from storage_roc.method_e import decide_ransac_exclusion, exclude_ransac_points


class MethodETests(unittest.TestCase):
    def test_without_positive_is_recorded_but_not_excluded(self) -> None:
        decision = decide_ransac_exclusion(
            condition="without_held_book", detected_indices=[3],
            detection_executed=True, detection_validated_for_exclusion=True,
        )
        self.assertIs(decision.false_positive, True)
        self.assertEqual(decision.ransac_excluded_indices, ())
        self.assertTrue(exclude_ransac_points(np.array([1, 3, 3]), decision).all())
        self.assertIs(decision.gt_modified, False)
        self.assertIs(decision.artificial_mask_modified, False)

    def test_with_valid_detection_excludes_ransac_points_only(self) -> None:
        decision = decide_ransac_exclusion(
            condition="with_held_book", detected_indices=[3],
            detection_executed=True, detection_validated_for_exclusion=True,
        )
        self.assertEqual(decision.ransac_excluded_indices, (3,))
        self.assertEqual(exclude_ransac_points(np.array([1, 3, 4]), decision).tolist(), [True, False, True])
