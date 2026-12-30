from __future__ import annotations

import unittest

import cv2
import numpy as np

import offline_100test_storage_space_sam3 as recognition
from detection.pro_handbook.thesis import storage_roi_spine_contact as target


def _polygon(shape: tuple[int, int], points: list[tuple[int, int]]) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.fillPoly(mask, [np.asarray(points, dtype=np.int32)], 1)
    return mask.astype(bool)


class SpineContactRoiTest(unittest.TestCase):
    def test_left_spine_side_corners_follow_tilt(self) -> None:
        mask = _polygon((240, 320), [(90, 30), (130, 30), (170, 210), (125, 210)])
        corners, details = target.spine_bookend_side_corners(
            mask, book_end_side="left"
        )
        self.assertLess(corners["top"]["point"][1], corners["bottom"]["point"][1])
        self.assertLess(corners["top"]["point"][0], corners["bottom"]["point"][0])
        self.assertGreater(details["aspect_ratio"], 2.0)

    def test_selects_upper_contact_for_left_bookend(self) -> None:
        spine = _polygon((240, 320), [(90, 30), (130, 30), (170, 210), (125, 210)])
        end = _polygon((240, 320), [(45, 20), (90, 30), (80, 150), (55, 150)])
        x, error, details = target.select_adjacent_spine_contact(
            np.asarray([spine]), end, side="left"
        )
        self.assertIsNone(error)
        self.assertEqual(details["selected_corner_name"], "top")
        self.assertEqual(x, details["selected_corner"]["point"][0])

    def test_selects_lower_contact_for_right_bookend(self) -> None:
        spine = _polygon((240, 320), [(140, 30), (180, 30), (215, 210), (170, 210)])
        end = _polygon((240, 320), [(245, 70), (270, 70), (270, 220), (215, 210)])
        x, error, details = target.select_adjacent_spine_contact(
            np.asarray([spine]), end, side="right"
        )
        self.assertIsNone(error)
        self.assertEqual(details["selected_corner_name"], "bottom")
        self.assertEqual(x, details["selected_corner"]["point"][0])

    def test_excluded_held_spine_is_not_selected(self) -> None:
        spine = _polygon((240, 320), [(90, 30), (130, 30), (170, 210), (125, 210)])
        end = _polygon((240, 320), [(45, 20), (90, 30), (80, 150), (55, 150)])
        x, error, details = target.select_adjacent_spine_contact(
            np.asarray([spine]), end, side="left", excluded_spine_indices={0}
        )
        self.assertIsNone(x)
        self.assertEqual(error, "no_nonheld_book_spine_masks")
        self.assertEqual(details["excluded_spine_indices"], [0])

    def test_validation_context_restores_default_after_exception(self) -> None:
        original = recognition.create_roi
        with self.assertRaisesRegex(RuntimeError, "test"):
            with target.validation_roi_mode({2}):
                self.assertIsNot(recognition.create_roi, original)
                raise RuntimeError("test")
        self.assertIs(recognition.create_roi, original)


if __name__ == "__main__":
    unittest.main()
