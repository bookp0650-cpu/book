from __future__ import annotations

import sys
import unittest
from dataclasses import replace
from unittest import mock
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
COMMON = PROJECT_ROOT / "captures/thesis/ROC/stor/scripts/common"
if str(COMMON) not in sys.path:
    sys.path.insert(0, str(COMMON))

import offline_100test_storage_space_sam3 as recognition_module
from detection.pro_handbook.sam_py_demo.Storage_SAM3 import (
    _fix_gt_target_space_before_error_injection,
    _replace_selected_space_mask_and_metadata,
    run_saved_rgbd_without_held_book,
    selected_space_override_correspondence,
)
from storage.config import storage_geometry_run_kwargs
from storage_roc_pipeline import (
    _validate_condition_isolation,
    initial_with_views_require_view3,
)


def _recognition_fixture() -> recognition_module.StorageRecognitionResult:
    shape = (100, 120)
    labels = np.zeros(shape, dtype=np.int32)
    labels[10:85, 10:25] = 1
    labels[10:85, 45:80] = 2
    selected_mask = labels == 2
    selected = {
        "space_id": 2,
        "area_px": int(selected_mask.sum()),
        "bbox_xyxy": [45, 10, 80, 85],
        "selection_minimum_candidate_height_px": 50,
        "narrow_space_filter_enabled": False,
    }
    zeros = np.zeros(shape, dtype=bool)
    return recognition_module.StorageRecognitionResult(
        left_book_end=None,
        right_book_end=None,
        book_end_selection={},
        roi=[0, 0, 120, 100],
        roi_error=None,
        roi_determination={},
        residual=np.ones(shape, dtype=bool),
        obstacles=[],
        obstacle_order=[],
        spaces=[{"space_id": 1}, selected],
        rejected_spaces=[],
        final_labels=labels,
        obstacle_pairs=[],
        selected_space=selected,
        final_space_selection={"selected_space_id": 2},
        selected_space_id=2,
        selected_space_mask=selected_mask,
        held_book_front_mask=zeros.copy(),
        held_book_left_occlusion_band=zeros.copy(),
        held_book_occlusion_mask=zeros.copy(),
        held_pair_space_before_occlusion=zeros.copy(),
        held_pair_space_after_occlusion=zeros.copy(),
        held_book_occlusion_metadata={"enabled": False},
    )


class StorageRocAlignmentTest(unittest.TestCase):
    def test_view3_is_added_only_when_both_initial_views_are_unusable(self) -> None:
        usable = mock.Mock(usable=True)
        unusable = mock.Mock(usable=False)
        self.assertFalse(initial_with_views_require_view3([usable, usable]))
        self.assertFalse(initial_with_views_require_view3([usable, unusable]))
        self.assertFalse(initial_with_views_require_view3([unusable, usable]))
        self.assertTrue(initial_with_views_require_view3([unusable, unusable]))

    def test_shared_geometry_settings_match_normal_values(self) -> None:
        settings = storage_geometry_run_kwargs()
        self.assertEqual(settings["target_y_from_space_top_px"], 280)
        self.assertEqual(settings["target_3d_mode"], "depth_ref")
        self.assertFalse(settings["apply_legacy_depth_ignore"])
        self.assertEqual(settings["plane_ransac_threshold_m"], 0.01)
        self.assertEqual(settings["plane_ransac_max_iter"], 300)
        self.assertEqual(settings["plane_min_inliers"], 30)

    def test_gt_correspondence_and_mask_metadata_are_recomputed(self) -> None:
        recognition = _recognition_fixture()
        override = np.zeros_like(recognition.selected_space_mask)
        for y in range(10, 90):
            override[y, 45 : 80 - (y - 10) // 8] = True
        correspondence = selected_space_override_correspondence(
            recognition, override
        )
        self.assertTrue(correspondence["correspondence_verified"])
        updated = _replace_selected_space_mask_and_metadata(
            recognition,
            override,
            correspondence=correspondence,
            override_source="unit_test_artificial_mask",
        )
        self.assertTrue(np.array_equal(updated.selected_space_mask, override))
        self.assertEqual(
            updated.selected_space["area_px"], int(np.count_nonzero(override))
        )
        self.assertEqual(updated.selected_space["bbox_xyxy"], [45, 10, 80, 90])
        self.assertEqual(
            updated.selected_space["image_top_band_y_range"], [10, 26]
        )
        self.assertEqual(
            updated.selected_space["image_bottom_band_y_range"], [74, 90]
        )
        self.assertTrue(
            updated.selected_space["mask_derived_metadata_recomputed"]
        )
        self.assertFalse(
            updated.final_space_selection[
                "selection_recomputed_after_mask_override"
            ]
        )
        self.assertTrue(
            np.array_equal(updated.final_labels == 2, override)
        )

    def test_operator_gt_promotes_matching_internal_candidate_before_error(self) -> None:
        recognition = _recognition_fixture()
        gt = recognition.final_labels == 1
        prepared, mapping = _fix_gt_target_space_before_error_injection(
            recognition,
            gt,
        )
        self.assertEqual(mapping["automatic_selected_space_id_before_gt"], 2)
        self.assertEqual(mapping["gt_target_space_id"], 1)
        self.assertTrue(mapping["correspondence_verified"])
        self.assertTrue(mapping["gt_target_fixed_before_artificial_error"])
        self.assertEqual(prepared.selected_space_id, 1)
        self.assertTrue(np.array_equal(prepared.selected_space_mask, gt))

    def test_operator_gt_registers_internal_id_when_candidates_are_empty(self) -> None:
        recognition = _recognition_fixture()
        zeros = np.zeros_like(recognition.final_labels)
        empty = replace(
            recognition,
            spaces=[],
            final_labels=zeros,
            selected_space=None,
            selected_space_id=None,
            selected_space_mask=zeros.astype(bool),
        )
        gt = np.zeros_like(zeros, dtype=bool)
        gt[20:80, 30:60] = True
        prepared, mapping = _fix_gt_target_space_before_error_injection(
            empty,
            gt,
        )
        self.assertEqual(mapping["gt_target_fixation_mode"], "registered_explicit_gt_target")
        self.assertEqual(prepared.selected_space_id, 1)
        self.assertTrue(np.array_equal(prepared.final_labels == 1, gt))

    def test_without_condition_disables_all_held_book_effects(self) -> None:
        metadata = {
            "held_book_detection_config": {"enabled": False},
            "held_book_detection_summary": {"status": "disabled"},
            "held_book_spine_indices": [],
            "sam3_inference_metadata": {
                "held_book_occlusion": {
                    "enabled": False,
                    "held_book_occlusion_pixel_count": 0,
                }
            },
            "ransac_point_stats": {"held_book_spine_indices": []},
            "space_candidate_metadata": [
                {"narrow_space_filter_enabled": False}
            ],
        }
        result = _validate_condition_isolation(
            metadata, "without_held_book"
        )
        self.assertTrue(result["verified"])
        contaminated = dict(metadata)
        contaminated["held_book_spine_indices"] = [0]
        with self.assertRaises(AssertionError):
            _validate_condition_isolation(
                contaminated, "without_held_book"
            )

    def test_with_condition_requires_confirmed_gt_identity(self) -> None:
        metadata = {
            "held_book_detection_config": {"enabled": True},
            "held_book_detection_summary": {"status": "not_present"},
            "held_book_spine_indices": [],
            "sam3_inference_metadata": {"held_book_occlusion": {}},
            "ransac_point_stats": {},
            "space_candidate_metadata": [],
        }
        with self.assertRaises(RuntimeError):
            _validate_condition_isolation(metadata, "with_held_book")

    def test_with_condition_allows_only_matching_ransac_exclusion(self) -> None:
        metadata = {
            "held_book_detection_config": {"enabled": True},
            "held_book_detection_summary": {"status": "detected"},
            "held_book_spine_indices": [14],
            "sam3_inference_metadata": {
                "held_book_occlusion": {
                    "enabled": False,
                    "held_book_occlusion_pixel_count": 0,
                }
            },
            "ransac_point_stats": {"held_book_spine_indices": [14]},
            "space_candidate_metadata": [
                {"narrow_space_filter_enabled": False}
            ],
            "held_book_use_limited_to_ransac_exclusion": True,
        }
        result = _validate_condition_isolation(metadata, "with_held_book")
        self.assertTrue(result["verified"])
        self.assertTrue(result["held_book_use_limited_to_ransac_exclusion"])

    def test_normal_one_view_without_entry_uses_sam3_and_shared_config(self) -> None:
        fake_result = (0.0, np.zeros(3), {})
        module_name = (
            "detection.pro_handbook.sam_py_demo.Storage_SAM3.run_saved_rgbd"
        )
        with mock.patch(module_name, return_value=fake_result) as run_saved:
            result = run_saved_rgbd_without_held_book(
                "rgb.npy",
                "depth.npy",
                "camera.json",
                shot_dir="output",
            )
        kwargs = run_saved.call_args.kwargs
        self.assertFalse(kwargs["held_book_config"].enabled)
        self.assertEqual(kwargs["target_y_from_space_top_px"], 280)
        self.assertEqual(kwargs["target_3d_mode"], "depth_ref")
        self.assertNotIn("spine_instances", kwargs)
        self.assertNotIn("end_instances", kwargs)
        self.assertEqual(
            result[2]["recognition_route"],
            "normal_one_view_without_held_book_sam3_saved_rgbd",
        )
        self.assertFalse(result[2]["view_selection_performed"])


if __name__ == "__main__":
    unittest.main()
