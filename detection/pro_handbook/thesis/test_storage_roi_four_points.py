#!/usr/bin/env python3
"""Tests for four-point book-end ROI boundaries and ROI-only book-end use."""

from __future__ import annotations

import unittest

import numpy as np

import offline_100test_storage_space_sam3 as recognition


def _trapezoid_mask(
    *,
    height: int,
    width: int,
    left_top: int,
    left_bottom: int,
    right_top: int,
    right_bottom: int,
) -> np.ndarray:
    mask = np.zeros((height, width), dtype=bool)
    for y in range(height):
        ratio = y / max(1, height - 1)
        left = int(round(left_top + ratio * (left_bottom - left_top)))
        right = int(round(right_top + ratio * (right_bottom - right_top)))
        mask[y, left:right] = True
    return mask


class BookEndFourPointRoiTest(unittest.TestCase):
    def test_left_uses_second_largest_representative_x(self) -> None:
        mask = _trapezoid_mask(
            height=100,
            width=50,
            left_top=2,
            left_bottom=2,
            right_top=30,
            right_bottom=12,
        )
        selected, details = recognition.book_end_four_point_roi_boundary(
            mask,
            side="left",
        )
        xs = [point["x"] for point in details["representative_points"]]
        self.assertEqual(selected, sorted(xs, reverse=True)[1])
        self.assertEqual(details["selection_rule"], "second_largest_x")
        self.assertEqual(len(details["representative_points"]), 4)

    def test_right_uses_second_smallest_representative_x(self) -> None:
        mask = _trapezoid_mask(
            height=100,
            width=50,
            left_top=8,
            left_bottom=25,
            right_top=45,
            right_bottom=45,
        )
        selected, details = recognition.book_end_four_point_roi_boundary(
            mask,
            side="right",
        )
        xs = [point["x"] for point in details["representative_points"]]
        self.assertEqual(selected, sorted(xs)[1])
        self.assertEqual(details["selection_rule"], "second_smallest_x")

    def test_isolated_mask_noise_is_removed_before_point_extraction(self) -> None:
        mask = _trapezoid_mask(
            height=100,
            width=60,
            left_top=10,
            left_bottom=10,
            right_top=40,
            right_bottom=30,
        )
        mask[0, 59] = True
        points, details = recognition.book_end_representative_four_points(mask)
        self.assertEqual(details["component_count"], 2)
        self.assertEqual(details["discarded_component_area_px"], 1)
        self.assertTrue(all(point["x"] < 59 for point in points))
        for point in points:
            band = details["bands"][point["band"]]
            boundary = band["boundaries"][point["boundary"]]
            self.assertNotIn(
                "values_before", boundary["outlier_filter"]
            )
            self.assertNotIn(
                "values_after", boundary["outlier_filter"]
            )

    def test_book_end_masks_are_not_candidate_obstacles(self) -> None:
        spine_masks = np.zeros((1, 20, 30), dtype=bool)
        spine_masks[0, 3:18, 14:16] = True
        obstacles, serializable = recognition.build_obstacle_sequence(
            spine_masks,
            [0],
            [4, 2, 26, 19],
        )
        self.assertEqual(
            [item["type"] for item in obstacles],
            ["roi_left_boundary", "book_spine", "roi_right_boundary"],
        )
        self.assertEqual(obstacles[0]["bbox_xyxy"], [4, 2, 5, 19])
        self.assertEqual(obstacles[-1]["bbox_xyxy"], [25, 2, 26, 19])
        self.assertNotIn("mask", serializable[0])

    def test_invalid_side_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            recognition.book_end_four_point_roi_boundary(
                np.ones((10, 10), dtype=bool),
                side="center",
            )


if __name__ == "__main__":
    unittest.main()
