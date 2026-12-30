#!/usr/bin/env python3
"""Offline validator using saved masks as fixtures, never as experiment GT.

This proves mask injection and downstream wiring without starting SAM3 or any
hardware.  The saved prediction masks are explicitly labelled as fixtures and
must not be recorded as ROC trial data.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import cv2
import numpy as np

from storage_roc_common import PROJECT_ROOT, generate_plan, validate_plan_balance
from storage_roc_pipeline import (
    load_view_manifest,
    process_trial,
    read_depth,
    read_mask,
    run_view_geometry,
)


def main() -> int:
    fixture = (
        PROJECT_ROOT
        / "captures/thesis/stor/held_book_method_e_live_regression_20261105_01"
        / "no_held_case001_method_e"
    )
    required = [
        fixture / "input_rgb.npy",
        fixture / "depth_u16_raw.npy",
        fixture / "camera_intrinsics.json",
        fixture / "book_spine_masks.npz",
        fixture / "book_end_masks.npz",
        fixture / "storage_masks.npz",
    ]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    held_fixture = (
        PROJECT_ROOT
        / "captures/thesis/stor/with_HeldBook/old/1/view1/20261008_163522"
    )
    held_gt = (
        PROJECT_ROOT
        / "captures/thesis/ROC/stor/test/saved_log_20261008_163522/gt_mask.png"
    )
    held_required = [
        held_fixture / "input.png",
        held_fixture / "depth_u16_raw.npy",
        held_fixture / "camera_intrinsics.json",
        held_fixture / "book_spine_masks.npz",
        held_fixture / "book_end_masks.npz",
        held_gt,
    ]
    for path in held_required:
        if not path.is_file():
            raise FileNotFoundError(path)

    plans = {
        condition: generate_plan(condition, 20261105)
        for condition in ("with_held_book", "without_held_book")
    }
    for rows in plans.values():
        balance = validate_plan_balance(rows)
        if not balance["valid"]:
            raise AssertionError(balance)

    with tempfile.TemporaryDirectory(prefix="storage-roc-offline-") as temporary:
        root = Path(temporary)
        with np.load(fixture / "storage_masks.npz", allow_pickle=False) as data:
            selected = data["selected_space_mask"].astype(bool)
        mask_path = root / "fixture_selected_space_mask.png"
        cv2.imwrite(str(mask_path), selected.astype(np.uint8) * 255)

        manifests: list[Path] = []
        for index in (1,):
            path = root / f"view{index}_manifest.json"
            path.write_text(json.dumps({
                "view_id": f"view{index}",
                "rgb_path": str(required[0]),
                "depth_path": str(required[1]),
                "camera_intrinsics_path": str(required[2]),
                "storage_space_gt_mask_path": str(mask_path),
                "book_spine_sam3_npz_path": str(required[3]),
                "book_end_sam3_npz_path": str(required[4]),
                "auxiliary_mask_source": "saved_sam3_fixture",
                "capture_tcp_pose_mm_rad": [
                    263.0, -450.0 - 70.0 * (index - 1), -141.0,
                    -3.12, 0.0, 3.14,
                ],
                "annotation_source": "offline_saved_prediction_fixture_not_gt",
                "apply_legacy_depth_ignore": False,
            }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            manifests.append(path)

        held_manifests: list[Path] = []
        for index in (1, 2):
            path = root / f"held_view{index}_manifest.json"
            path.write_text(json.dumps({
                "view_id": f"view{index}",
                "rgb_path": str(held_required[0]),
                "depth_path": str(held_required[1]),
                "camera_intrinsics_path": str(held_required[2]),
                "storage_space_gt_mask_path": str(held_required[5]),
                "book_spine_sam3_npz_path": str(held_required[3]),
                "book_end_sam3_npz_path": str(held_required[4]),
                "auxiliary_mask_source": "saved_sam3_fixture",
                "capture_tcp_pose_mm_rad": [
                    263.0, -450.0 - 70.0 * (index - 1), -141.0,
                    -3.12, 0.0, 3.14,
                ],
                "annotation_source": "manual_gt_saved_fixture",
                "apply_legacy_depth_ignore": False,
            }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            held_manifests.append(path)

        held_view = load_view_manifest(held_manifests[0])
        held_mask = read_mask(
            held_view.storage_space_gt_mask_path,
            read_depth(held_view.depth_path).shape,
        )
        held_on = run_view_geometry(
            held_view,
            held_mask,
            root / "held_policy_on",
            capture_index=1,
            label="held_policy_on",
            condition="with_held_book",
            mask_role="gt",
            book_width_mm=14.8,
        )
        held_off = run_view_geometry(
            held_view,
            held_mask,
            root / "held_policy_off",
            capture_index=1,
            label="held_policy_off",
            condition="without_held_book",
            mask_role="gt",
            book_width_mm=14.8,
        )
        if held_on.result is None or held_off.result is None:
            raise AssertionError("held-book ON/OFF policy validation failed")
        on_meta = held_on.result[2]
        off_meta = held_off.result[2]
        if not np.array_equal(
            on_meta["selected_space_mask"], off_meta["selected_space_mask"]
        ) or not np.array_equal(on_meta["selected_space_mask"], held_mask):
            raise AssertionError("held-book ON/OFF changed the storage-space GT")
        if on_meta["space_area"] != off_meta["space_area"]:
            raise AssertionError("held-book ON/OFF changed the GT area")
        if on_meta["ransac_point_stats"]["held_book_spine_indices"] != [14]:
            raise AssertionError(on_meta["ransac_point_stats"])
        if off_meta["ransac_point_stats"]["held_book_spine_indices"]:
            raise AssertionError(off_meta["ransac_point_stats"])
        if on_meta["ransac_point_count"] == off_meta["ransac_point_count"]:
            raise AssertionError("held-book ON/OFF did not change RANSAC input points")

        # Choose a high-IoU expansion row to keep the saved fixture well inside
        # the normal geometry envelope while still proving a changed mask is used.
        row = next(
            item for item in plans["without_held_book"]
            if int(item["target_iou_bin"]) == 5 and item["error_type"] == "expansion"
        )
        metadata, candidate = process_trial(
            condition="without_held_book",
            row=row,
            manifest_paths=manifests[:1],
            attempt_dir=root / "without",
            max_attempts=5000,
        )
        if metadata["selected_view"] != "view1":
            raise AssertionError(metadata)
        if not (0.90 <= float(metadata["actual_iou"]) <= 1.00):
            raise AssertionError(metadata["actual_iou"])
        if candidate is None:
            raise AssertionError("artificial candidate was not returned")
        used_mask = root / "without/view1/artificial_geometry/artificial_mask_used_for_geometry.png"
        if not used_mask.is_file():
            raise AssertionError("artificial mask did not reach Storage_SAM3 geometry")

        with_row = next(
            item for item in plans["with_held_book"]
            if int(item["target_iou_bin"]) == 5 and item["error_type"] == "expansion"
        )
        with_metadata, with_candidate = process_trial(
            condition="with_held_book",
            row=with_row,
            manifest_paths=held_manifests,
            attempt_dir=root / "with",
            max_attempts=5000,
        )
        if with_candidate is None or with_metadata["view3_added"]:
            raise AssertionError(with_metadata)
        if with_metadata["selected_view"] not in {"view1", "view2"}:
            raise AssertionError(with_metadata["selected_view"])
        if not with_metadata["selected_view_frozen_before_artificial_error"]:
            raise AssertionError("selected view was not frozen")
        if with_metadata["artificial_error_rescue_selection_performed"]:
            raise AssertionError("post-error rescue selection was performed")
        if metadata["shared_geometry_settings"]["target_y_from_space_top_px"] != 280:
            raise AssertionError(metadata["shared_geometry_settings"])
        if metadata["shared_geometry_settings"]["target_3d_mode"] != "depth_ref":
            raise AssertionError(metadata["shared_geometry_settings"])
        if not metadata["gt_geometry"]["condition_isolation"]["verified"]:
            raise AssertionError("Without condition isolation was not verified")
        if not with_metadata["gt_geometry"]["condition_isolation"]["verified"]:
            raise AssertionError("With held-book GT identity was not verified")
        if with_metadata["artificial_geometry"][
            "triangular_space_mask_correction"
        ]["applied"]:
            raise AssertionError("triangular correction changed artificial ROC mask")
        if not with_metadata["artificial_geometry"]["mask_override"][
            "mask_derived_candidate_metadata_recomputed"
        ]:
            raise AssertionError("artificial-mask candidate metadata stayed stale")
        if not metadata["artificial_geometry"][
            "candidate_selection_reused_from_gt"
        ]:
            raise AssertionError("Without candidate selection was rerun")
        if not with_metadata["artificial_geometry"][
            "candidate_selection_reused_from_gt"
        ]:
            raise AssertionError("With candidate selection was rerun")
        for trial_metadata in (metadata, with_metadata):
            gt_geometry = trial_metadata["gt_geometry"]
            artificial_geometry = trial_metadata["artificial_geometry"]
            if gt_geometry["ransac_point_count"] != artificial_geometry[
                "ransac_point_count"
            ]:
                raise AssertionError("RANSAC input changed after artificial error")
            if gt_geometry["ransac_point_stats"] != artificial_geometry[
                "ransac_point_stats"
            ]:
                raise AssertionError("RANSAC exclusion/source metadata changed")
            if gt_geometry["book_spine_mask_count"] != artificial_geometry[
                "book_spine_mask_count"
            ] or gt_geometry["book_end_mask_count"] != artificial_geometry[
                "book_end_mask_count"
            ]:
                raise AssertionError("SAM3 auxiliary masks changed after error")

        report = {
            "plan_balance": "PASS",
            "saved_rgbd_downstream": "PASS",
            "with_held_two_view_selection": "PASS",
            "with_held_gt_identity": "PASS",
            "without_held_isolation": "PASS",
            "held_book_on_off_gt_bit_exact": "PASS",
            "held_book_on_off_only_ransac_input_changed": "PASS",
            "saved_rgbd_policy_comparison": {
                "scope": (
                    "same RGB-D/GT/SAM3 fixtures with held-book detection ON "
                    "and OFF; this is a controlled behavioral comparison, not "
                    "a replay of an archived pre-patch executable"
                ),
                "held_on": {
                    "target_camera_m": np.asarray(held_on.result[1]).tolist(),
                    "physical_bottleneck_mm": held_on.physical_bottleneck_mm,
                    "selected_space_id": on_meta["selected_space_id"],
                    "space_candidate_count": on_meta["space_candidate_count"],
                    "storage_space_area_px": on_meta["space_area"],
                    "ransac_point_count": on_meta["ransac_point_count"],
                    "ransac_excluded_indices": on_meta["ransac_point_stats"][
                        "held_book_spine_indices"
                    ],
                },
                "held_off": {
                    "target_camera_m": np.asarray(held_off.result[1]).tolist(),
                    "physical_bottleneck_mm": held_off.physical_bottleneck_mm,
                    "selected_space_id": off_meta["selected_space_id"],
                    "space_candidate_count": off_meta["space_candidate_count"],
                    "storage_space_area_px": off_meta["space_area"],
                    "ransac_point_count": off_meta["ransac_point_count"],
                    "ransac_excluded_indices": off_meta["ransac_point_stats"][
                        "held_book_spine_indices"
                    ],
                },
            },
            "saved_rgbd_gt_vs_artificial_comparison": {
                "gt": {
                    "target_camera_m": metadata["gt_geometry"][
                        "target_camera_m"
                    ],
                    "physical_bottleneck_mm": metadata["gt_geometry"][
                        "physical_bottleneck_mm"
                    ],
                    "selected_space_id": metadata["gt_geometry"][
                        "selected_space_id"
                    ],
                },
                "artificial": {
                    "target_camera_m": metadata["artificial_geometry"][
                        "target_camera_m"
                    ],
                    "physical_bottleneck_mm": metadata[
                        "artificial_geometry"
                    ]["physical_bottleneck_mm"],
                    "selected_space_id": metadata["artificial_geometry"][
                        "selected_space_id"
                    ],
                },
            },
            "shared_geometry_settings": metadata["shared_geometry_settings"],
            "artificial_mask_metadata_recomputed": True,
            "triangular_correction_after_artificial_mask": False,
            "with_held_view3_added": with_metadata["view3_added"],
            "post_error_rescue_selection": False,
            "post_error_candidate_reselection": False,
            "gt_artificial_auxiliary_inputs_frozen": "PASS",
            "sam3_started": False,
            "robot_motion_executed": False,
            "selected_view": metadata["selected_view"],
            "actual_iou": metadata["actual_iou"],
            "geometry_succeeded": metadata["geometry_succeeded"],
            "artificial_mask_used_for_geometry": str(used_mask),
            "fixture_warning": (
                "saved prediction masks were used only as offline fixtures; "
                "they are not manual GT and were not recorded as trial data"
            ),
        }
        print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

