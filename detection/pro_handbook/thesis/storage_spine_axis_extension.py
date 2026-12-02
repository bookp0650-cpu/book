"""Offline-only obstacle extension along fitted spine sides, preserving SAM masks.

The context intercepts only residual/obstacle construction. ROI, held-book
occlusion, candidate generation and selection continue to use existing code.
"""
from __future__ import annotations

from contextlib import contextmanager
import cv2
import numpy as np
import offline_100test_storage_space_sam3 as recognition
from storage.front_edge_roi import roi_mask as exact_roi_mask

MAX_EXTENSION_HEIGHT_RATIO = 0.25
MAX_SIDE_ANGLE_DIFFERENCE_DEG = 10.0
MAX_AXIS_ANGLE_DIFFERENCE_DEG = 12.0
MAX_TILT_FROM_VERTICAL_DEG = 60.0
MIN_AXIS_EIGENVALUE_RATIO = 2.0


def _line_fit(ys, xs):
    points = np.column_stack([xs, ys]).astype(np.float32)
    vx, vy, x0, y0 = np.asarray(
        cv2.fitLine(points, cv2.DIST_HUBER, 0, .01, .01)
    ).ravel().astype(float)
    if abs(vy) < 1e-6:
        raise ValueError("side_near_horizontal")
    slope = vx / vy
    intercept = x0 - slope * y0
    errors = np.abs(xs - (slope * ys + intercept))
    return {"slope_dx_dy": slope, "intercept_x": intercept,
            "angle_from_vertical_deg": float(np.degrees(np.arctan(slope))),
            "median_abs_residual_px": float(np.median(errors)),
            "p95_abs_residual_px": float(np.percentile(errors, 95)),
            "fit_point_count": len(points)}


def extend_one(mask, roi):
    """Return input union two end polygons, ROI-clipped, plus complete diagnostics."""
    original = np.asarray(mask, dtype=bool)
    extended = original.copy()
    log = {"status": "SKIPPED", "warnings": [], "added_pixels": 0,
           "thresholds": {
               "max_extension_height_ratio": MAX_EXTENSION_HEIGHT_RATIO,
               "min_axis_eigenvalue_ratio": MIN_AXIS_EIGENVALUE_RATIO,
               "max_tilt_deg": MAX_TILT_FROM_VERTICAL_DEG,
               "max_side_angle_difference_deg": MAX_SIDE_ANGLE_DIFFERENCE_DEG,
               "max_axis_side_angle_difference_deg": MAX_AXIS_ANGLE_DIFFERENCE_DEG,
               "fit_y_band_fraction": [.15, .85],
               "long_extension_policy": "skip_direction_not_clamp",
           }}
    if roi is None:
        return extended, {**log, "reason": "roi_unavailable"}
    x1, y1, x2, y2 = roi
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        original.astype(np.uint8), connectivity=8
    )
    if count < 2:
        return extended, {**log, "reason": "empty_mask"}
    label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    stable = labels == label
    yy, xx = np.nonzero(stable)
    log.update(component_count=count - 1, fitted_component_area_px=len(xx),
               discarded_component_area_px=int(original.sum() - len(xx)))
    if not stable[y1:y2, x1:x2].any():
        return extended, {**log, "reason": "largest_component_outside_roi"}
    covariance = np.cov(np.column_stack([xx, yy]), rowvar=False)
    values, vectors = np.linalg.eigh(covariance)
    axis = vectors[:, -1]
    if axis[1] < 0:
        axis = -axis
    ratio = float(values[-1] / max(values[0], 1e-9))
    axis_angle = float(np.degrees(np.arctan2(axis[0], axis[1])))
    log.update(axis_unit_vector_xy=axis.tolist(), axis_angle_from_vertical_deg=axis_angle,
               axis_eigenvalue_ratio=ratio)
    if ratio < MIN_AXIS_EIGENVALUE_RATIO or abs(axis_angle) > MAX_TILT_FROM_VERTICAL_DEG:
        return extended, {**log, "reason": "unstable_long_axis", "warnings": ["unstable_long_axis"]}
    rows = np.flatnonzero(stable.any(axis=1))
    top, bottom = int(rows[0]), int(rows[-1])
    height = bottom - top + 1
    row_left = np.array([np.flatnonzero(stable[y])[0] for y in rows], dtype=float)
    row_right = np.array([np.flatnonzero(stable[y])[-1] for y in rows], dtype=float)
    fit = (rows >= top + .15 * height) & (rows <= top + .85 * height)
    if int(fit.sum()) < 20:
        return extended, {**log, "reason": "insufficient_side_fit_rows", "warnings": ["insufficient_side_fit_rows"]}
    left = _line_fit(rows[fit], row_left[fit])
    right = _line_fit(rows[fit], row_right[fit])
    width = float(np.median(row_right[fit] - row_left[fit] + 1))
    residual_limit = max(2.5, .10 * width)
    p95_limit = max(6.0, .30 * width)
    support_tolerance = max(2.5, .08 * width)
    log.update(mask_y_top=top, mask_y_bottom=bottom, mask_height_px=height,
               median_body_width_px=width, left_side=left, right_side=right,
               fit_y_range=[int(rows[fit][0]), int(rows[fit][-1])],
               median_fit_error_limit_px=residual_limit, p95_fit_error_limit_px=p95_limit,
               side_support_tolerance_px=support_tolerance)
    angles = [left["angle_from_vertical_deg"], right["angle_from_vertical_deg"]]
    if (abs(angles[0] - angles[1]) > MAX_SIDE_ANGLE_DIFFERENCE_DEG
            or any(abs(a - axis_angle) > MAX_AXIS_ANGLE_DIFFERENCE_DEG for a in angles)
            or any(abs(a) > MAX_TILT_FROM_VERTICAL_DEG for a in angles)
            or any(s["median_abs_residual_px"] > residual_limit
                   or s["p95_abs_residual_px"] > p95_limit for s in [left, right])):
        return extended, {**log, "reason": "unstable_side_fit", "warnings": ["unstable_side_fit"]}

    def at(side, y):
        return side["slope_dx_dy"] * y + side["intercept_x"]

    side_endpoints = []
    for side, observed in [(left, row_left), (right, row_right)]:
        supported = np.abs(observed - (side["slope_dx_dy"] * rows + side["intercept_x"])) <= support_tolerance
        support_rows = rows[supported]
        if not len(support_rows):
            return extended, {**log, "reason": "no_side_support", "warnings": ["no_side_support"]}
        side_endpoints.append([int(support_rows.min()), int(support_rows.max())])
    log["side_supported_y_ranges_left_right"] = side_endpoints
    directions = []
    roi_mask = exact_roi_mask(roi, original.shape)
    max_length = MAX_EXTENSION_HEIGHT_RATIO * min(height, y2-y1)
    for direction in ["top", "bottom"]:
        target = y1 if direction == "top" else y2 - 1
        endpoints = [r[0 if direction == "top" else 1] for r in side_endpoints]
        gaps = [max(0, e-target) if direction == "top" else max(0, target-e) for e in endpoints]
        info = {"direction": direction, "target_y": target, "side_endpoint_ys": endpoints,
                "extension_y_lengths_px": gaps, "max_allowed_y_length_px": max_length}
        if not any(gaps):
            directions.append({**info, "status": "NOT_NEEDED", "added_pixels": 0})
            continue
        if max(gaps) > max_length:
            log["warnings"].append(f"{direction}_extension_too_long")
            directions.append({**info, "status": "REJECTED_LONG_EXTENSION", "added_pixels": 0})
            continue
        anchors = [max(target, e) if direction == "top" else min(target, e) for e in endpoints]
        if any(at(right, y) <= at(left, y) for y in [target, *anchors]):
            log["warnings"].append(f"{direction}_side_lines_cross")
            directions.append({**info, "status": "REJECTED_CROSSING_LINES", "added_pixels": 0})
            continue
        polygon = np.array([[at(left, target), target], [at(right, target), target],
                            [at(right, anchors[1]), anchors[1]], [at(left, anchors[0]), anchors[0]]])
        # Avoid creating a degenerate or enormous raster outside the image.
        if not np.isfinite(polygon).all() or np.max(np.abs(polygon[:, 0])) > 2*original.shape[1]:
            directions.append({**info, "status": "REJECTED_EXTREME_X", "added_pixels": 0})
            log["warnings"].append(f"{direction}_extreme_x")
            continue
        addition = np.zeros(original.shape, np.uint8)
        cv2.fillPoly(addition, [np.rint(polygon).astype(np.int32)], 1)
        added = addition.astype(bool) & roi_mask & ~original
        # Reject a disconnected extrapolation instead of silently bridging a gap.
        candidate = stable | added
        n, labs = cv2.connectedComponents(candidate.astype(np.uint8), connectivity=8)
        base_label = int(labs[yy[len(yy)//2], xx[len(xx)//2]])
        if np.any(added & (labs != base_label)):
            log["warnings"].append(f"{direction}_extension_disconnected")
            directions.append({**info, "status": "REJECTED_DISCONNECTED", "added_pixels": 0,
                               "polygon_xy_float": polygon.tolist()})
            continue
        extended |= added
        directions.append({**info, "status": "EXTENDED", "polygon_xy_float": polygon.tolist(),
                           "added_pixels": int(added.sum()),
                           "added_within_original_bbox_y_px": int(added[top:bottom+1].sum())})
    added_all = extended & ~original
    assert not np.any(original & ~extended)
    assert not np.any(added_all & ~roi_mask)
    log.update(status="EXTENDED" if added_all.any() else "UNCHANGED",
               added_pixels=int(added_all.sum()), directions=directions,
               reason="side_end_polygons_only; original_pixels_preserved",
               end_cap_completion="side endpoints can differ in y; polygon joins those endpoints, without filling body interior")
    return extended, log


def extend_masks(masks, roi, held_indices=()):
    masks = np.asarray(masks, bool)
    output = masks.copy()
    logs = []
    for index, mask in enumerate(masks):
        if index in held_indices:
            log = {"status": "HELD_BOOK_EXCLUDED", "reason": "preserve_existing_policy_B_occlusion", "added_pixels": 0}
        else:
            output[index], log = extend_one(mask, roi)
        logs.append({"spine_index": index, **log})
    return output, logs


@contextmanager
def validation_obstacle_extension(held_indices=()):
    """Install only obstacle-specific inputs; preserve original order and IDs."""
    original_residual = recognition.residual_from_roi
    original_obstacles = recognition.build_obstacle_sequence
    cache = {}

    def residual(shape, roi, masks):
        effective, logs = extend_masks(masks, roi, held_indices)
        cache.update(roi=roi, effective_masks=effective, original_masks=masks, logs=logs)
        return original_residual(shape, roi, effective)

    def obstacles(masks, indices, roi):
        if cache.get("roi") != roi or cache.get("original_masks") is not masks:
            raise RuntimeError("extension residual/obstacle inputs differ")
        result, order = original_obstacles(masks, indices, roi)
        for item in result:
            if item["type"] == "book_spine":
                item["mask"] = cache["effective_masks"][item["instance_index"]]
        # Keep original ordering, pair IDs, and bbox metadata as ordering anchors.
        # Actual rowwise masks, not bboxes, drive the unchanged pair generator.
        cache["obstacle_order_preserved"] = True
        return result, order

    recognition.residual_from_roi = residual
    recognition.build_obstacle_sequence = obstacles
    try:
        yield cache
    finally:
        recognition.residual_from_roi = original_residual
        recognition.build_obstacle_sequence = original_obstacles
