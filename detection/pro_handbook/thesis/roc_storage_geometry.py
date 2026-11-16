"""ROC storage geometry: artificial segmentation on a spine-only RANSAC plane."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from detection.pro_handbook.sam_py_demo import Storage_rev as legacy_geometry
from detection.pro_handbook.thesis import roc_storage_spine
from storage.analysis import (
    calculate_bottleneck_percentile_mm,
    estimate_contact_height_opening_mm,
    estimate_selected_space_row_widths_mm,
    evaluate_selected_space_vertical_width_check,
)
from storage.config import RECTANGULAR_BOTTLENECK_PERCENTILE
from storage.models import StorageCaptureCandidate
from storage.planner import classify_storage_space, plan_storage_spacer


CANDIDATE_SHAPE_BAND_RATIO = 0.20
TARGET_Y_FROM_SPACE_TOP_PX = 240


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    temporary.replace(path)


def _intrinsics_dict(
    intr: Any,
    *,
    depth_scale: float,
    width: int,
    height: int,
) -> dict[str, Any]:
    coeffs = [float(value) for value in getattr(intr, "coeffs", [])]
    return {
        "width": int(getattr(intr, "width", width)),
        "height": int(getattr(intr, "height", height)),
        "fx": float(intr.fx),
        "fy": float(intr.fy),
        "ppx": float(intr.ppx),
        "ppy": float(intr.ppy),
        "model": str(getattr(intr, "model", "unknown")),
        "coeffs": coeffs,
        "depth_scale": float(depth_scale),
        "legacy_depth_ignore_applied": False,
        "segmentation_source": "artificial_mask",
        "depth_plane_source": "sam3_non_held_book_spine_masks",
    }


def _maximum_contiguous_width(row: np.ndarray) -> int:
    indices = np.flatnonzero(row)
    if indices.size == 0:
        return 0
    breaks = np.flatnonzero(np.diff(indices) > 1)
    starts = np.r_[0, breaks + 1]
    ends = np.r_[breaks, indices.size - 1]
    return int(np.max(indices[ends] - indices[starts] + 1))


def _shape_width_features(mask: np.ndarray, roi: list[int]) -> dict[str, Any]:
    occupied_rows = np.flatnonzero(mask.any(axis=1))
    if occupied_rows.size == 0:
        raise RuntimeError("artificial storage mask is empty")
    y_min = int(occupied_rows.min())
    y_max = int(occupied_rows.max())
    height_px = y_max - y_min + 1
    band_height = max(1, int(np.ceil(height_px * CANDIDATE_SHAPE_BAND_RATIO)))
    top_range = [y_min, min(y_max + 1, y_min + band_height)]
    bottom_range = [max(y_min, y_max - band_height + 1), y_max + 1]
    top_width = float(
        np.median(
            [_maximum_contiguous_width(mask[y]) for y in range(*top_range)]
        )
    )
    bottom_width = float(
        np.median(
            [_maximum_contiguous_width(mask[y]) for y in range(*bottom_range)]
        )
    )
    return {
        "space_id": 1,
        "candidate_y_min": y_min,
        "candidate_y_max": y_max,
        "height_px": height_px,
        "candidate_height_px": height_px,
        "candidate_shape_band_ratio": CANDIDATE_SHAPE_BAND_RATIO,
        "image_band_height_px": band_height,
        "image_top_band_y_range": top_range,
        "image_bottom_band_y_range": bottom_range,
        "image_band_width_statistic": (
            "median of per-row maximum contiguous artificial-mask widths"
        ),
        "image_top_width_px": top_width,
        "image_bottom_width_px": bottom_width,
        "book_bottom_side_width_px": top_width,
        "book_top_side_width_px": bottom_width,
        "book_bottom_minus_top_width_px": top_width - bottom_width,
        "image_bottom_gap_px": int((roi[3] - 1) - y_max),
        "image_to_physical_vertical_mapping": {
            "image_top_small_y": "physical_book_bottom_side",
            "image_bottom_large_y": "physical_book_top_side",
        },
        "segmentation_source": "artificial_mask",
    }


def _json_metadata(result: dict[str, Any]) -> dict[str, Any]:
    excluded = {
        "selected_space_mask",
        "residual",
        "space_candidate_metadata",
        "guide_boundary_points",
        "real_world_left_neighbor_book_mask",
    }
    return {key: value for key, value in result.items() if key not in excluded}


def calculate_from_artificial_mask(
    rgb_bgr: np.ndarray,
    depth_u16: np.ndarray,
    intr: Any,
    depth_scale: float,
    artificial_mask: np.ndarray,
    *,
    spine_plane_result: dict[str, Any],
    shot_dir: Path,
    timing_sink: dict[str, float] | None = None,
) -> tuple[float, np.ndarray, dict[str, Any]]:
    """Use only the artificial mask plus the required non-held-spine plane."""
    started = time.perf_counter()
    image = np.asarray(rgb_bgr, dtype=np.uint8)
    depth = np.asarray(depth_u16, dtype=np.uint16)
    mask = np.asarray(artificial_mask, dtype=bool)
    if image.shape[:2] != depth.shape or mask.shape != depth.shape:
        raise ValueError(
            "RGB/Depth/artificial-mask shape mismatch: "
            f"rgb={image.shape[:2]}, depth={depth.shape}, mask={mask.shape}"
        )
    ys, xs = np.where(mask)
    if xs.size == 0:
        raise RuntimeError("artificial storage mask is empty")
    shot_dir.mkdir(parents=True, exist_ok=True)

    roi = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    shape_features = _shape_width_features(mask, roi)
    if shape_features["height_px"] <= TARGET_Y_FROM_SPACE_TOP_PX:
        raise RuntimeError(
            "artificial mask is too short for the storage target: "
            f"height={shape_features['height_px']} px, "
            f"required>{TARGET_Y_FROM_SPACE_TOP_PX} px"
        )

    np.save(shot_dir / "input_rgb.npy", image[..., ::-1].copy(), allow_pickle=False)
    np.save(shot_dir / "depth_u16_raw.npy", depth, allow_pickle=False)
    np.save(shot_dir / "depth_u16.npy", depth, allow_pickle=False)
    cv2.imwrite(str(shot_dir / "input.png"), image)
    cv2.imwrite(str(shot_dir / "final_space_mask.png"), mask.astype(np.uint8) * 255)
    intrinsics = _intrinsics_dict(
        intr,
        depth_scale=depth_scale,
        width=depth.shape[1],
        height=depth.shape[0],
    )
    _write_json(shot_dir / "camera_intrinsics.json", intrinsics)

    p0, p1, boundary_points, guide_side, guide_info = (
        legacy_geometry.extract_tilted_boundary_line(mask, default_side="left")
    )
    line_p0 = (int(round(float(p0[0]))), int(round(float(p0[1]))))
    line_p1 = (int(round(float(p1[0]))), int(round(float(p1[1]))))
    angle_rad = float(
        np.arctan2(line_p1[1] - line_p0[1], line_p1[0] - line_p0[0])
    )
    target_y = int(ys.min()) + TARGET_Y_FROM_SPACE_TOP_PX
    target_px = legacy_geometry.select_target_pixel_on_line_by_y(
        line_p0,
        line_p1,
        target_y_px=target_y,
        width=depth.shape[1],
        height=depth.shape[0],
    )
    plane = np.asarray(spine_plane_result.get("plane"), dtype=np.float64)
    if plane.shape != (4,) or not np.all(np.isfinite(plane)):
        raise RuntimeError("valid non-held book-spine RANSAC plane is required")
    if spine_plane_result.get("ransac_source") != "non_held_book_spine_masks":
        raise RuntimeError(
            "unexpected ROC RANSAC source: "
            f"{spine_plane_result.get('ransac_source')!r}"
        )
    target_cam = roc_storage_spine.intersect_pixel_ray_with_plane(
        target_px, intr, plane
    )
    guide_p0_cam = roc_storage_spine.intersect_pixel_ray_with_plane(
        line_p0, intr, plane
    )
    guide_p1_cam = roc_storage_spine.intersect_pixel_ray_with_plane(
        line_p1, intr, plane
    )
    guide_length_m = float(np.linalg.norm(guide_p1_cam - guide_p0_cam))
    guide_length_source = "artificial_mask_boundary_on_book_spine_ransac_plane"

    overlay = image.copy()
    tint = np.asarray([0, 0, 255], dtype=np.float32)
    overlay[mask] = (
        0.55 * overlay[mask].astype(np.float32) + 0.45 * tint
    ).astype(np.uint8)
    cv2.line(overlay, line_p0, line_p1, (255, 0, 255), 3, cv2.LINE_AA)
    cv2.circle(overlay, target_px, 8, (0, 255, 0), -1, cv2.LINE_AA)
    target_overlay = shot_dir / "final_space_target_point.png"
    cv2.imwrite(str(target_overlay), overlay)
    binary_overlay = shot_dir / "final_space_target_binary.png"
    legacy_geometry.save_binary_target_overlay(
        mask,
        line_p0=line_p0,
        line_p1=line_p1,
        target_px=target_px,
        save_path=binary_overlay,
    )

    result: dict[str, Any] = {
        "line_p0": line_p0,
        "line_p1": line_p1,
        "sub_line_p0": line_p0,
        "sub_line_p1": line_p1,
        "right_is_tilted": False,
        "is_right_half": False,
        "pair_indices": None,
        "centers": None,
        "guide_side": guide_side,
        "guide_info": guide_info,
        "guide_boundary_points": boundary_points,
        "left_tilt_from_vertical_deg": guide_info.get(
            "left_tilt_from_vertical_deg"
        ),
        "right_tilt_from_vertical_deg": guide_info.get(
            "right_tilt_from_vertical_deg"
        ),
        "angle_rad": angle_rad,
        "angle_deg": float(np.degrees(angle_rad)),
        "space_bbox": (roi[0], roi[1], roi[2] - roi[0], roi[3] - roi[1]),
        "space_center_px": (float(np.mean(xs)), float(np.mean(ys))),
        "space_area": int(mask.sum()),
        "space_aspect_w_h": float((roi[2] - roi[0]) / max(roi[3] - roi[1], 1)),
        "first_target_px": target_px,
        "first_target_px_selected": target_px,
        "first_target_px_projected": target_px,
        "first_target_cam_raw": target_cam.copy(),
        "first_target_cam": target_cam,
        "final_target_cam": target_cam.copy(),
        "depth_ref_method": "not_used_in_roc",
        "depth_ref_m": None,
        "depth_ref_valid_pixel_count": 0,
        "depth_ref_roi": None,
        "target_depth_m": float(target_cam[2]),
        "target_3d_mode": "ransac_plane",
        "target_3d_source": "artificial_target_ray_x_book_spine_ransac_plane",
        "target_pixel_source": "artificial_mask",
        "target_depth_source": "ransac_plane",
        "target_y_from_space_top_px": TARGET_Y_FROM_SPACE_TOP_PX,
        "target_y_reference": (
            "image_top_of_selected_space_equals_physical_book_bottom_side"
        ),
        "artificial_target_height_check": "passed",
        "plane": plane.tolist(),
        "plane_correction_used": True,
        "ransac_source": spine_plane_result["ransac_source"],
        "depth_plane_source": "sam3_non_held_book_spine_masks",
        "ransac_point_count": int(spine_plane_result["ransac_point_count"]),
        "ransac_inlier_count": int(spine_plane_result["ransac_inlier_count"]),
        "ransac_point_collection": spine_plane_result.get("point_collection", {}),
        "book_spine_mask_count": int(spine_plane_result["book_spine_mask_count"]),
        "book_end_mask_count": 0,
        "held_book_detection": spine_plane_result["held_book_detection"],
        "held_book_spine_indices": spine_plane_result["held_book_spine_indices"],
        "held_book_exclusion_enabled": bool(
            spine_plane_result["held_book_exclusion_enabled"]
        ),
        "guide_edge_length_m": float(guide_length_m),
        "guide_edge_length_mm": float(guide_length_m * 1000.0),
        "guide_edge_length_source": guide_length_source,
        "guide_edge_length_plane_source": "sam3_non_held_book_spine_ransac_plane",
        "guide_edge_p0_cam": np.asarray(guide_p0_cam).tolist(),
        "guide_edge_p1_cam": np.asarray(guide_p1_cam).tolist(),
        "selected_space_id": 1,
        "selected_space_mask": mask,
        "residual": mask,
        "space_candidate_count": 1,
        "space_candidate_metadata": [shape_features],
        "image_top_width_px": shape_features["image_top_width_px"],
        "image_bottom_width_px": shape_features["image_bottom_width_px"],
        "book_bottom_side_width_px": shape_features["book_bottom_side_width_px"],
        "book_top_side_width_px": shape_features["book_top_side_width_px"],
        "roi": roi,
        "segmentation_source": "artificial_mask",
        "classification_source_mask": "artificial_mask",
        "physical_width_source": "artificial_mask_plus_ransac_plane",
        "natural_prediction_status": "not_run",
        "natural_selected_space_used": False,
        "natural_classification_used": False,
        "sam3_status": "book_spine_only",
        "sam3_book_spine_inference": True,
        "sam3_book_end_inference": False,
        "ocr_executed": False,
        "sam3_service_started_by_trial": bool(
            spine_plane_result.get("sam3_service_started_by_trial", False)
        ),
        "sam3_service_reused": bool(spine_plane_result.get("sam3_service_reused", False)),
        "sam3_inference_metadata": spine_plane_result.get("sam3_inference_metadata", {}),
        "shot_dir": str(shot_dir),
        "final_space_target_point_path": str(target_overlay),
        "final_space_target_binary_path": str(binary_overlay),
    }
    _write_json(shot_dir / "geometry_metadata.json", _json_metadata(result))
    if timing_sink is not None:
        timing_sink["roc_artificial_geometry_time_s"] = time.perf_counter() - started
        timing_sink["ocr_count"] = 0
    return angle_rad, target_cam, result


def evaluate_candidate(
    *,
    label: str,
    capture_index: int,
    result: tuple[float, np.ndarray, dict[str, Any]],
    capture_tcp_pose: Any,
    book_width_mm: float,
) -> StorageCaptureCandidate:
    """Run normal classification/planning without SAM-derived upper-reach data."""
    held_book_width = float(book_width_mm)
    if not np.isfinite(held_book_width) or held_book_width <= 0.0:
        raise RuntimeError(f"invalid explicit ROC book width: {book_width_mm}")
    _, _, metadata = result
    metadata["held_book_width_mm"] = held_book_width
    metadata["held_book_width_source"] = "book_master_explicit_argument"
    pose = tuple(np.asarray(capture_tcp_pose, dtype=np.float64).reshape(6).tolist())
    decision = None
    spacer_plan = None
    rectangular_info = None
    width_info = None
    diagnostic_opening = None
    physical_bottleneck = None
    vertical_check = None
    planning_error = None
    valid_rows = 0
    selected_y = np.flatnonzero(np.any(metadata["selected_space_mask"], axis=1))
    selected_height = int(selected_y[-1] - selected_y[0] + 1)
    metadata.update(
        {
            "storage_space_upper_reach_valid": None,
            "storage_space_upper_reach_reason": (
                "not_run_roc_artificial_mask_has_no_neighbor_book_bottom_equivalent"
            ),
            "storage_space_upper_reach_sam3_dependency": False,
            "artificial_target_height_check": "passed",
        }
    )

    try:
        decision = classify_storage_space(
            metadata, book_width_mm=held_book_width,
        )
        if decision.supported:
            width_info = estimate_selected_space_row_widths_mm(metadata)
            physical_bottleneck = calculate_bottleneck_percentile_mm(
                width_info["row_widths_mm"]
            )
            valid_rows = int(width_info["valid_row_count"])
            vertical_check = evaluate_selected_space_vertical_width_check(
                metadata,
                width_info,
                minimum_space_width_mm=physical_bottleneck,
                held_book_width_mm=held_book_width,
            )
            metadata.update(vertical_check)
            if vertical_check["bottom_narrowing_width_reject"]:
                raise RuntimeError(
                    "physical-bottom-narrowing artificial mask is narrower "
                    "than the held book"
                )
            if decision.classification.startswith("triangular_"):
                try:
                    opening = estimate_contact_height_opening_mm(metadata)
                    diagnostic_opening = float(opening["current_opening_mm"])
                except RuntimeError as exc:
                    print("[ROC STORAGE] contact-height diagnostic unavailable:", exc)
                boundary_tilt = (
                    decision.left_boundary_tilt_deg
                    if decision.classification == "triangular_left_tilted"
                    else decision.right_boundary_tilt_deg
                )
                metadata.update(
                    {
                        "selected_space_row_widths_mm": list(width_info["row_widths_mm"]),
                        "selected_space_width_min_mm": float(width_info["row_width_min_mm"]),
                        "selected_space_width_median_mm": float(width_info["row_width_median_mm"]),
                        "selected_space_width_max_mm": float(width_info["row_width_max_mm"]),
                        "selected_space_width_valid_row_count": valid_rows,
                    }
                )
                spacer_plan = plan_storage_spacer(
                    classification=decision.classification,
                    book_width_mm=held_book_width,
                    triangular_boundary_tilt_deg=boundary_tilt,
                    triangular_max_space_width_mm=float(width_info["row_width_max_mm"]),
                )
            elif decision.classification in {"rectangular", "direct_insert"}:
                rectangular_info = {
                    **width_info,
                    "bottleneck_opening_mm": physical_bottleneck,
                    "bottleneck_percentile": float(RECTANGULAR_BOTTLENECK_PERCENTILE),
                }
                plan_kwargs: dict[str, Any] = {
                    "classification": decision.classification,
                    "book_width_mm": held_book_width,
                }
                if decision.classification == "rectangular":
                    plan_kwargs.update(
                        rectangular_bottleneck_mm=physical_bottleneck,
                        rectangular_valid_row_count=valid_rows,
                    )
                else:
                    plan_kwargs.update(
                        direct_insert_bottleneck_mm=physical_bottleneck,
                        direct_insert_valid_row_count=valid_rows,
                    )
                spacer_plan = plan_storage_spacer(**plan_kwargs)
            else:
                raise RuntimeError(
                    f"unsupported artificial-mask classification: {decision.classification}"
                )
    except RuntimeError as exc:
        planning_error = str(exc)

    _write_json(Path(metadata["shot_dir"]) / "geometry_metadata.json", _json_metadata(metadata))
    return StorageCaptureCandidate(
        label=label,
        capture_index=capture_index,
        result=result,
        capture_tcp_pose=pose,
        shot_dir=str(metadata["shot_dir"]),
        decision=decision,
        spacer_plan=spacer_plan,
        rectangular_bottleneck_info=rectangular_info,
        selected_space_width_info=width_info,
        diagnostic_current_opening_mm=diagnostic_opening,
        physical_bottleneck_mm=physical_bottleneck,
        selected_space_height_px=selected_height,
        valid_physical_row_count=valid_rows,
        physical_vertical_width_check=vertical_check,
        planning_error=planning_error,
    )


depth_filter_like_viewer = legacy_geometry.depth_filter_like_viewer
