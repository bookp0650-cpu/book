"""Validation-only ROI builder based on adjacent-spine contact corners.

This module is intentionally separate from the normal storage-recognition
implementation.  ``validation_roi_mode`` temporarily substitutes only the ROI
builder while an offline saved-data evaluation is running, then restores the
normal four-point builder even when evaluation raises an exception.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

import cv2
import numpy as np

import offline_100test_storage_space_sam3 as recognition


MIN_VERTICAL_OVERLAP_RATIO = 0.50
MIN_HEIGHT_TO_MEDIAN_RATIO = 0.50
MIN_AREA_TO_MEDIAN_RATIO = 0.25
MIN_SPINE_ASPECT_RATIO = 1.20
CONTACT_NEAR_LONG_SIDE_RATIO = 0.02
CONTACT_AMBIGUITY_LONG_SIDE_RATIO = 0.01
ADJACENCY_EDGE_TOLERANCE_WIDTH_RATIO = 0.05


def _largest_component(mask: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    binary = np.asarray(mask, dtype=np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    if count <= 1:
        raise ValueError("mask_has_no_pixels")
    areas = stats[1:, cv2.CC_STAT_AREA]
    label = 1 + int(np.argmax(areas))
    component = labels == label
    return component, {
        "component_count": int(count - 1),
        "selected_component_area_px": int(areas.max()),
        "discarded_component_area_px": int(areas.sum() - areas.max()),
    }


def _external_contour(mask: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    component, details = _largest_component(mask)
    contours, _ = cv2.findContours(
        component.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    if not contours:
        raise ValueError("largest_component_has_no_external_contour")
    contour = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
    if len(contour) < 4:
        raise ValueError("external_contour_has_fewer_than_four_points")
    details["contour_point_count"] = int(len(contour))
    return contour, details


def _snap_to_contour(point: np.ndarray, contour: np.ndarray) -> tuple[np.ndarray, float]:
    distances = np.linalg.norm(contour - point[None, :], axis=1)
    index = int(np.argmin(distances))
    return contour[index].copy(), float(distances[index])


def spine_bookend_side_corners(
    mask: np.ndarray, *, book_end_side: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return top/bottom endpoints of the spine's Bookend-facing long edge."""
    if book_end_side not in {"left", "right"}:
        raise ValueError(f"unsupported_book_end_side:{book_end_side}")
    contour, component_details = _external_contour(mask)
    rectangle = cv2.minAreaRect(contour.astype(np.float32).reshape(-1, 1, 2))
    box = cv2.boxPoints(rectangle).astype(np.float64)
    edges: list[dict[str, Any]] = []
    for index in range(4):
        first = box[index]
        second = box[(index + 1) % 4]
        edges.append(
            {
                "index": index,
                "first": first,
                "second": second,
                "length": float(np.linalg.norm(second - first)),
                "mid_x": float((first[0] + second[0]) / 2.0),
            }
        )
    ordered = sorted(edges, key=lambda item: item["length"], reverse=True)
    long_edges = ordered[:2]
    long_side = float(np.mean([item["length"] for item in long_edges]))
    short_side = float(np.mean([item["length"] for item in ordered[2:]]))
    aspect_ratio = long_side / max(short_side, 1e-9)
    if aspect_ratio < MIN_SPINE_ASPECT_RATIO:
        raise ValueError(
            f"spine_shape_not_elongated:aspect_ratio={aspect_ratio:.4f}"
        )
    selected_edge = (
        min(long_edges, key=lambda item: item["mid_x"])
        if book_end_side == "left"
        else max(long_edges, key=lambda item: item["mid_x"])
    )
    snapped: list[dict[str, Any]] = []
    for endpoint in (selected_edge["first"], selected_edge["second"]):
        point, snap_distance = _snap_to_contour(endpoint, contour)
        snapped.append(
            {
                "point": [int(round(point[0])), int(round(point[1]))],
                "rectangle_endpoint": [float(endpoint[0]), float(endpoint[1])],
                "snap_distance_px": snap_distance,
            }
        )
    snapped.sort(key=lambda item: (item["point"][1], item["point"][0]))
    top, bottom = snapped
    if top["point"] == bottom["point"]:
        raise ValueError("spine_side_endpoints_collapsed_after_contour_snap")
    corners = {
        "top": top,
        "bottom": bottom,
    }
    details = {
        **component_details,
        "method": "min_area_rectangle_long_edge_endpoints_snapped_to_contour",
        "book_end_side": book_end_side,
        "min_area_rectangle_points_xy": box.tolist(),
        "long_side_px": long_side,
        "short_side_px": short_side,
        "aspect_ratio": aspect_ratio,
        "selected_long_edge_index": int(selected_edge["index"]),
        "selected_long_edge_mid_x": float(selected_edge["mid_x"]),
        "selected_long_edge_length_px": float(selected_edge["length"]),
    }
    return corners, details


def book_end_inner_boundary(
    mask: np.ndarray, *, side: str
) -> tuple[np.ndarray, dict[str, Any]]:
    """Return one inner-boundary point per occupied row of the largest component."""
    if side not in {"left", "right"}:
        raise ValueError(f"unsupported_book_end_side:{side}")
    component, details = _largest_component(mask)
    rows = np.flatnonzero(component.any(axis=1))
    points: list[list[int]] = []
    for y_value in rows:
        xs = np.flatnonzero(component[int(y_value)])
        x = int(xs.max()) if side == "left" else int(xs.min())
        points.append([x, int(y_value)])
    if not points:
        raise ValueError("book_end_inner_boundary_has_no_points")
    boundary = np.asarray(points, dtype=np.float64)
    details.update(
        {
            "method": "largest_component_rowwise_inner_envelope",
            "side": side,
            "point_count": int(len(boundary)),
            "y_min": int(boundary[:, 1].min()),
            "y_max": int(boundary[:, 1].max()),
        }
    )
    return boundary, details


def _corner_contact(
    corner: dict[str, Any], boundary: np.ndarray, *, long_side_px: float
) -> dict[str, Any]:
    point = np.asarray(corner["point"], dtype=np.float64)
    distances = np.linalg.norm(boundary - point[None, :], axis=1)
    index = int(np.argmin(distances))
    distance = float(distances[index])
    near_threshold = max(np.sqrt(2.0), CONTACT_NEAR_LONG_SIDE_RATIO * long_side_px)
    support_radius_y = max(2, int(round(0.01 * long_side_px)))
    local = np.abs(boundary[:, 1] - boundary[index, 1]) <= support_radius_y
    supported = np.linalg.norm(boundary[local] - point[None, :], axis=1) <= near_threshold
    return {
        **corner,
        "nearest_book_end_boundary_point": [
            int(round(boundary[index, 0])),
            int(round(boundary[index, 1])),
        ],
        "distance_to_book_end_inner_boundary_px": distance,
        "contact_class": "contact" if distance <= np.sqrt(2.0) else (
            "near" if distance <= near_threshold else "separated"
        ),
        "near_threshold_px": float(near_threshold),
        "boundary_support_radius_y_px": int(support_radius_y),
        "near_boundary_support_count": int(np.count_nonzero(supported)),
    }


def _bbox_record(mask: np.ndarray, index: int) -> dict[str, Any] | None:
    bbox = recognition.bbox_xyxy_from_mask(mask)
    if bbox is None:
        return None
    x1, y1, x2, y2 = bbox
    return {
        "index": int(index),
        "bbox_xyxy": bbox,
        "center_x": float((x1 + x2 - 1) / 2.0),
        "height_px": int(y2 - y1),
        "width_px": int(x2 - x1),
        "area_px": int(np.count_nonzero(mask)),
    }


def select_adjacent_spine_contact(
    spine_masks: np.ndarray,
    book_end_mask: np.ndarray,
    *,
    side: str,
    excluded_spine_indices: set[int] | None = None,
) -> tuple[int | None, str | None, dict[str, Any]]:
    """Select a geometrically adjacent spine and one supported contact corner."""
    excluded = set() if excluded_spine_indices is None else set(excluded_spine_indices)
    end_bbox = recognition.bbox_xyxy_from_mask(book_end_mask)
    if end_bbox is None:
        return None, "selected_book_end_mask_has_no_pixels", {}
    records = [
        item
        for index, mask in enumerate(spine_masks)
        if index not in excluded
        for item in [_bbox_record(mask, index)]
        if item is not None
    ]
    details: dict[str, Any] = {
        "side": side,
        "excluded_spine_indices": sorted(excluded),
        "book_end_bbox_xyxy": end_bbox,
        "candidate_count_before_filter": len(records),
    }
    if not records:
        return None, "no_nonheld_book_spine_masks", details
    median_height = float(np.median([item["height_px"] for item in records]))
    median_area = float(np.median([item["area_px"] for item in records]))
    median_width = float(np.median([item["width_px"] for item in records]))
    ex1, ey1, ex2, ey2 = end_bbox
    candidates: list[dict[str, Any]] = []
    for item in records:
        x1, y1, x2, y2 = item["bbox_xyxy"]
        overlap = max(0, min(y2, ey2) - max(y1, ey1))
        overlap_ratio = overlap / max(1, min(y2 - y1, ey2 - ey1))
        on_inner_side = item["center_x"] >= ex1 if side == "left" else item["center_x"] < ex2
        reasons: list[str] = []
        if not on_inner_side:
            reasons.append("not_on_book_side")
        if overlap_ratio < MIN_VERTICAL_OVERLAP_RATIO:
            reasons.append("insufficient_vertical_overlap")
        if item["height_px"] < MIN_HEIGHT_TO_MEDIAN_RATIO * median_height:
            reasons.append("height_too_small")
        if item["area_px"] < MIN_AREA_TO_MEDIAN_RATIO * median_area:
            reasons.append("area_too_small")
        candidate = {
            **item,
            "vertical_overlap_px": int(overlap),
            "vertical_overlap_ratio": float(overlap_ratio),
            "filter_reasons": reasons,
        }
        details.setdefault("all_spines", []).append(candidate)
        if not reasons:
            candidates.append(candidate)
    if not candidates:
        return None, "no_geometrically_valid_adjacent_spine", details

    edge_key = "bbox_left_x" if side == "left" else "bbox_right_x"
    for item in candidates:
        item[edge_key] = int(item["bbox_xyxy"][0 if side == "left" else 2])
    extreme = (
        min(item[edge_key] for item in candidates)
        if side == "left"
        else max(item[edge_key] for item in candidates)
    )
    edge_tolerance = max(2.0, ADJACENCY_EDGE_TOLERANCE_WIDTH_RATIO * median_width)
    front = [
        item
        for item in candidates
        if abs(float(item[edge_key]) - float(extreme)) <= edge_tolerance
    ]
    boundary, boundary_details = book_end_inner_boundary(book_end_mask, side=side)
    evaluated: list[dict[str, Any]] = []
    for item in front:
        try:
            corners, extraction = spine_bookend_side_corners(
                spine_masks[item["index"]], book_end_side=side
            )
            long_side = float(extraction["long_side_px"])
            top = _corner_contact(corners["top"], boundary, long_side_px=long_side)
            bottom = _corner_contact(corners["bottom"], boundary, long_side_px=long_side)
            evaluated.append(
                {
                    **item,
                    "corner_extraction": extraction,
                    "top_corner": top,
                    "bottom_corner": bottom,
                    "minimum_contact_distance_px": min(
                        top["distance_to_book_end_inner_boundary_px"],
                        bottom["distance_to_book_end_inner_boundary_px"],
                    ),
                }
            )
        except ValueError as exc:
            evaluated.append({**item, "corner_error": str(exc)})
    valid = [item for item in evaluated if "corner_error" not in item]
    details.update(
        {
            "median_spine_height_px": median_height,
            "median_spine_area_px": median_area,
            "median_spine_width_px": median_width,
            "adjacency_edge_key": edge_key,
            "adjacency_extreme_x": int(extreme),
            "adjacency_edge_tolerance_px": float(edge_tolerance),
            "front_candidate_count": len(front),
            "front_candidates": evaluated,
            "book_end_inner_boundary": {
                **boundary_details,
                "points_xy": boundary.astype(np.int64).tolist(),
            },
        }
    )
    if not valid:
        return None, "adjacent_spine_corner_extraction_failed", details
    valid.sort(key=lambda item: (item["minimum_contact_distance_px"], item["index"]))
    selected_spine = valid[0]
    if len(valid) > 1:
        separation = float(
            valid[1]["minimum_contact_distance_px"]
            - selected_spine["minimum_contact_distance_px"]
        )
        ambiguity = max(
            1.0,
            CONTACT_AMBIGUITY_LONG_SIDE_RATIO
            * float(selected_spine["corner_extraction"]["long_side_px"]),
        )
        if separation <= ambiguity:
            details["candidate_ambiguity_px"] = ambiguity
            details["candidate_distance_separation_px"] = separation
            return None, "multiple_adjacent_spines_ambiguous", details

    top = selected_spine["top_corner"]
    bottom = selected_spine["bottom_corner"]
    top_distance = float(top["distance_to_book_end_inner_boundary_px"])
    bottom_distance = float(bottom["distance_to_book_end_inner_boundary_px"])
    long_side = float(selected_spine["corner_extraction"]["long_side_px"])
    ambiguity = max(1.0, CONTACT_AMBIGUITY_LONG_SIDE_RATIO * long_side)
    difference = abs(top_distance - bottom_distance)
    details["selected_spine"] = selected_spine
    details["corner_distance_difference_px"] = difference
    details["corner_ambiguity_threshold_px"] = ambiguity
    if difference <= ambiguity:
        return None, "top_bottom_contact_ambiguous", details
    selected_name, selected_corner = (
        ("top", top) if top_distance < bottom_distance else ("bottom", bottom)
    )
    if selected_corner["contact_class"] == "separated":
        return None, "adjacent_spine_not_in_contact_or_near", details
    if int(selected_corner["near_boundary_support_count"]) < 1:
        return None, "book_end_boundary_contact_has_no_local_support", details
    selected_x = int(selected_corner["point"][0])
    details.update(
        {
            "status": "success",
            "selected_spine_index": int(selected_spine["index"]),
            "selected_corner_name": selected_name,
            "selected_corner": selected_corner,
            "selected_x": selected_x,
            "confidence": (
                "high" if selected_corner["contact_class"] == "contact" else "medium"
            ),
        }
    )
    return selected_x, None, details


def _vertical_roi(
    spine_masks: np.ndarray,
    x1: int,
    x2: int,
    image_shape: tuple[int, int],
    details: dict[str, Any],
) -> tuple[list[int] | None, str | None, dict[str, Any]]:
    height, _ = image_shape
    selected, overlap = recognition.select_spines_for_vertical_roi(
        spine_masks, x1, x2
    )
    details["vertical_roi_spine_mask_count"] = len(selected)
    details["horizontal_roi_spine_candidate_count"] = len(selected)
    details["vertical_roi_spine_indices"] = selected
    details["book_spine_horizontal_overlap"] = overlap
    if not selected:
        return None, "no_book_spine_masks_sufficiently_overlap_horizontal_roi", details
    bounds = []
    for index in selected:
        bbox = recognition.bbox_xyxy_from_mask(spine_masks[index])
        if bbox is not None:
            bounds.append({"index": index, "y_top": bbox[1], "y_bottom": bbox[3]})
    if not bounds:
        return None, "selected_book_spine_masks_have_no_pixels", details
    top_inliers, top_stats = recognition.tukey_iqr_inliers(
        [item["y_top"] for item in bounds]
    )
    bottom_inliers, bottom_stats = recognition.tukey_iqr_inliers(
        [item["y_bottom"] for item in bounds]
    )
    top_excluded = [item["index"] for item, keep in zip(bounds, top_inliers, strict=True) if not keep]
    bottom_excluded = [item["index"] for item, keep in zip(bounds, bottom_inliers, strict=True) if not keep]
    excluded_union = sorted(set(top_excluded) | set(bottom_excluded))
    for position, item in enumerate(bounds):
        item["y_top_outlier"] = not bool(top_inliers[position])
        item["y_bottom_outlier"] = not bool(bottom_inliers[position])
    y1 = int(np.clip(np.rint(top_stats["mean_after"]), 0, height))
    y2 = int(np.clip(np.rint(bottom_stats["mean_after"]), 0, height))
    details.update(
        {
            "book_spine_vertical_bounds": bounds,
            "excluded_outlier_instances": {
                "y_top": top_excluded,
                "y_bottom": bottom_excluded,
                "union": excluded_union,
            },
            "outlier_filter_method": "tukey_iqr_independent_y_top_y_bottom",
            "outlier_filter_threshold": {
                "iqr_multiplier": recognition.VERTICAL_ROI_OUTLIER_IQR_MULTIPLIER
            },
            "outlier_filter_spine_count_before": len(bounds),
            "outlier_filter_spine_count_after": len(bounds) - len(excluded_union),
            "y_top_inlier_spine_count": int(np.count_nonzero(top_inliers)),
            "y_bottom_inlier_spine_count": int(np.count_nonzero(bottom_inliers)),
            "y_top_outlier_analysis": top_stats,
            "y_bottom_outlier_analysis": bottom_stats,
            "y_top_representative_before": top_stats["mean_before"],
            "y_bottom_representative_before": bottom_stats["mean_before"],
            "y_top_representative_after": top_stats["mean_after"],
            "y_bottom_representative_after": bottom_stats["mean_after"],
            "roi_y_top": y1,
            "roi_y_bottom": y2,
        }
    )
    if y2 <= y1:
        return None, f"invalid_vertical_extent:{y1}>={y2}", details
    roi = [x1, y1, x2, y2]
    details["final_roi_xyxy"] = roi
    return roi, None, details


def create_roi_spine_contact(
    spine_masks: np.ndarray,
    book_end_masks: np.ndarray,
    left_book_end: dict[str, Any] | None,
    right_book_end: dict[str, Any] | None,
    image_shape: tuple[int, int],
    *,
    excluded_spine_indices: set[int] | None = None,
) -> tuple[list[int] | None, str | None, dict[str, Any]]:
    """Build a rectangular ROI from adjacent-spine contact corners."""
    details: dict[str, Any] = {
        "horizontal_boundary_method": "adjacent_spine_bookend_contact_corner",
        "spine_corner_method": "rotated_rectangle_long_edge_snapped_to_contour",
        "contact_distance_method": "euclidean_to_rowwise_bookend_inner_boundary",
        "spine_overlap_method": "actual mask area fraction inside horizontal ROI",
        "spine_overlap_threshold": recognition.SPINE_MIN_MASK_AREA_FRACTION_INSIDE_HORIZONTAL_ROI,
        "vertical_boundary_method": "independent Tukey-IQR filtering of y_top and y_bottom, then mean",
        "coordinate_convention": "xyxy_half_open",
        "excluded_spine_indices": sorted(excluded_spine_indices or set()),
    }
    if left_book_end is None and right_book_end is None:
        return None, "left_or_right_book_end_not_selected", details
    if len(spine_masks) == 0:
        return None, "no_book_spine_masks", details
    _, width = image_shape
    if left_book_end is None:
        left_x = 0
        details["left_image_boundary"] = {"method": "image_left_edge", "selected_x": 0}
    else:
        left_index = int(left_book_end["index"])
        left_x, error, contact = select_adjacent_spine_contact(
            spine_masks,
            book_end_masks[left_index],
            side="left",
            excluded_spine_indices=excluded_spine_indices,
        )
        details["left_book_end_boundary"] = {
            "book_end_index": left_index,
            "bbox_xyxy": left_book_end["bbox_xyxy"],
            **contact,
        }
        if error is not None or left_x is None:
            return None, f"left_contact:{error}", details
    if right_book_end is None:
        right_x = width
        details["right_image_boundary"] = {"method": "image_right_edge", "selected_x": width}
    else:
        right_index = int(right_book_end["index"])
        right_x, error, contact = select_adjacent_spine_contact(
            spine_masks,
            book_end_masks[right_index],
            side="right",
            excluded_spine_indices=excluded_spine_indices,
        )
        details["right_book_end_boundary"] = {
            "book_end_index": right_index,
            "bbox_xyxy": right_book_end["bbox_xyxy"],
            **contact,
        }
        if error is not None or right_x is None:
            return None, f"right_contact:{error}", details
    x1 = int(np.clip(left_x, 0, width))
    x2 = int(np.clip(right_x, 0, width))
    details.update(
        {
            "horizontal_roi_x": [x1, x2],
            "x_left": x1,
            "x_right": x2,
            "left_book_end_x_boundary": x1 if left_book_end is not None else None,
            "right_book_end_x_boundary": x2 if right_book_end is not None else None,
        }
    )
    if left_book_end is None or right_book_end is None:
        details["horizontal_boundary_method"] = "single_book_end_spine_contact_to_opposite_image_edge"
        details["single_book_end_crop"] = {
            "book_end_count": 1,
            "side": "left" if left_book_end is not None else "right",
            "image_width": width,
            "crop_x_half_open": [x1, x2],
        }
    if x2 <= x1:
        return None, f"invalid_horizontal_extent:{x1}>={x2}", details
    return _vertical_roi(spine_masks, x1, x2, image_shape, details)


@contextmanager
def validation_roi_mode(
    excluded_spine_indices: set[int] | None = None,
) -> Iterator[None]:
    """Temporarily install the validation ROI builder; always restore default."""
    original = recognition.create_roi

    def validation_builder(
        spine_masks: np.ndarray,
        book_end_masks: np.ndarray,
        left_book_end: dict[str, Any] | None,
        right_book_end: dict[str, Any] | None,
        image_shape: tuple[int, int],
    ) -> tuple[list[int] | None, str | None, dict[str, Any]]:
        return create_roi_spine_contact(
            spine_masks,
            book_end_masks,
            left_book_end,
            right_book_end,
            image_shape,
            excluded_spine_indices=excluded_spine_indices,
        )

    recognition.create_roi = validation_builder
    try:
        yield
    finally:
        recognition.create_roi = original
