from __future__ import annotations

import numpy as np
import unittest

from storage_roc.masks import generate_assigned_mask, in_assigned_bin
from storage_roc.plan import ERROR_TYPES, IOU_BINS


class MaskTests(unittest.TestCase):
    def test_all_error_types_reach_all_bins(self) -> None:
        gt = np.zeros((180, 220), dtype=bool)
        gt[25:155, 75:145] = True
        for error_index, error_type in enumerate(ERROR_TYPES):
            for bin_id in IOU_BINS:
                result = generate_assigned_mask(
                    gt, error_type=error_type, bin_id=bin_id,
                    seed=1000 + error_index * 10 + bin_id,
                )
                self.assertTrue(in_assigned_bin(result.actual_iou, bin_id))
                self.assertEqual(result.gt_mask.shape, result.artificial_mask.shape)

    def test_bin_boundaries(self) -> None:
        self.assertTrue(in_assigned_bin(0.30, 1))
        self.assertFalse(in_assigned_bin(0.45, 1))
        self.assertTrue(in_assigned_bin(0.45, 2))
        self.assertFalse(in_assigned_bin(0.90, 4))
        self.assertTrue(in_assigned_bin(0.90, 5))
        self.assertTrue(in_assigned_bin(1.00, 5))
