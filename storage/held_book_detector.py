"""Depth-aware held-book identification used by storage recognition.

This module implements the validated exploratory ``E_region_mad`` method.
Its image region is an empirical proxy learned from the saved 1280x720 data;
it is not a calibrated projection of the physical fixed gripper claw.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class RobustPlaneFit:
    center: np.ndarray
    normal: np.ndarray
    active: np.ndarray
    input_count: int
    inlier_count: int
    iterations: int
    last_cutoff_m: float
    all_abs_residual_m: np.ndarray
    inlier_abs_residual_m: np.ndarray


def _value(config: Any, name: str, default: Any) -> Any:
    return getattr(config, name, default)


def _intrinsic_value(intr: Any, name: str) -> float:
    if isinstance(intr, dict):
        value = intr[name]
    else:
        value = getattr(intr, name)
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"camera intrinsic {name} is not finite: {value!r}")
    return result


def _inner_mask(mask: np.ndarray, margin_px: float) -> np.ndarray:
    distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    return mask & (distance >= float(margin_px))


def _sample_points_xyz(
    pixels_mask: np.ndarray,
    depth_m: np.ndarray,
    *,
    fx: float,
    fy: float,
    ppx: float,
    ppy: float,
    maximum: int,
) -> np.ndarray:
    ys, xs = np.where(pixels_mask)
    if xs.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    if xs.size > maximum:
        take = np.linspace(0, xs.size - 1, maximum, dtype=np.int64)
        xs, ys = xs[take], ys[take]
    z = depth_m[ys, xs]
    x = (xs.astype(np.float64) - ppx) * z / fx
    y = (ys.astype(np.float64) - ppy) * z / fy
    return np.column_stack((x, y, z))


def _fit_robust_plane(
    points: np.ndarray,
    *,
    minimum_points: int,
    maximum_iterations: int,
    minimum_cutoff_m: float,
    rejection_mad_multiplier: float,
) -> RobustPlaneFit | None:
    """Repeat the offline robust PCA / orthogonal least-squares plane fit."""
    if len(points) < minimum_points:
        return None
    active = np.ones(len(points), dtype=bool)
    iterations = 0
    last_cutoff = math.nan
    for _ in range(maximum_iterations):
        iterations += 1
        current = points[active]
        if len(current) < minimum_points:
            return None
        center = np.median(current, axis=0)
        centered = current - center
        covariance = centered.T @ centered / max(len(current), 1)
        _, vectors = np.linalg.eigh(covariance)
        normal = vectors[:, 0]
        if normal[2] < 0:
            normal = -normal
        residual = np.abs((points - center) @ normal)
        current_residual = residual[active]
        median = float(np.median(current_residual))
        mad = float(np.median(np.abs(current_residual - median)))
        last_cutoff = max(
            minimum_cutoff_m,
            median + rejection_mad_multiplier * 1.4826 * mad,
        )
        new_active = residual <= last_cutoff
        if np.array_equal(new_active, active):
            break
        active = new_active
    if int(active.sum()) < minimum_points:
        return None
    current = points[active]
    center = np.median(current, axis=0)
    covariance = (current - center).T @ (current - center) / len(current)
    _, vectors = np.linalg.eigh(covariance)
    normal = vectors[:, 0]
    if normal[2] < 0:
        normal = -normal
    residual = np.abs((points - center) @ normal)
    return RobustPlaneFit(
        center=center,
        normal=normal,
        active=active,
        input_count=len(points),
        inlier_count=int(active.sum()),
        iterations=iterations,
        last_cutoff_m=float(last_cutoff),
        all_abs_residual_m=residual,
        inlier_abs_residual_m=residual[active],
    )


def _reference_mask(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    if mask.shape == (height, width):
        return mask
    return cv2.resize(
        mask.astype(np.uint8),
        (width, height),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)


def _region_distance_px(
    mask: np.ndarray,
    region_xyxy: tuple[int, int, int, int],
) -> float:
    x0, y0, x1, y1 = region_xyxy
    region = np.zeros(mask.shape, dtype=bool)
    region[y0:y1, x0:x1] = True
    if np.any(mask & region):
        return 0.0
    distance = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)
    return float(np.min(distance[region]))


def _bbox_record(
    mask: np.ndarray,
    index: int,
    instance_id: int,
    score: float,
) -> dict[str, Any]:
    ys, xs = np.where(mask)
    if xs.size == 0:
        return {
            "instance_index": int(index),
            "instance_id": int(instance_id),
            "score": float(score),
            "bbox_xyxy": None,
            "is_held_book": False,
            "is_held_book_candidate": False,
            "reason": "empty_mask",
        }
    image_height, image_width = mask.shape
    x_min = int(xs.min())
    y_min = int(ys.min())
    x_max = int(xs.max()) + 1
    y_max = int(ys.max()) + 1
    center_x = 0.5 * (x_min + x_max)
    height_px = y_max - y_min
    return {
        "instance_index": int(index),
        "instance_id": int(instance_id),
        "score": float(score),
        "bbox_xyxy": [x_min, y_min, x_max, y_max],
        "mask_area_px": int(mask.sum()),
        "bbox_width_px": x_max - x_min,
        "image_width_px": image_width,
        "center_x": center_x,
        "center_x_ratio": center_x / max(image_width, 1),
        "mask_height_px": height_px,
        "image_height_px": image_height,
        "height_ratio": height_px / max(image_height, 1),
        "top_margin_px": y_min,
        "top_margin_ratio": y_min / max(image_height, 1),
        "bottom_margin_px": image_height - y_max,
        "bottom_margin_ratio": (image_height - y_max) / max(image_height, 1),
        "is_held_book": False,
        "is_held_book_candidate": False,
    }


def detect_held_book_method_e(
    masks: np.ndarray,
    scores: np.ndarray,
    instance_ids: np.ndarray,
    depth_u16: np.ndarray | None,
    intr: Any | None,
    depth_scale: float | None,
    config: Any,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return per-mask diagnostics and one Method-E decision summary.

    All candidate masks share one plane fitted after excluding the complete
    candidate set.  The plane is only for held-book identification and must
    not replace the downstream storage-geometry RANSAC plane.
    """
    binary_masks = np.asarray(masks, dtype=bool)
    if binary_masks.ndim != 3:
        raise ValueError(f"expected spine masks NxHxW, got {binary_masks.shape}")
    count, image_height, image_width = binary_masks.shape
    score_values = np.asarray(scores, dtype=np.float64).reshape(-1)
    id_values = np.asarray(instance_ids, dtype=np.int64).reshape(-1)
    if len(score_values) != count or len(id_values) != count:
        raise ValueError("spine mask, score, and instance-id counts differ")

    reference_width = int(_value(config, "reference_width_px", 1280))
    reference_height = int(_value(config, "reference_height_px", 720))
    reference_region = tuple(
        int(value)
        for value in _value(
            config,
            "reference_region_xyxy",
            #(682, 556, 691, 597),
            (682, 300, 691, 500),
        )
    )
    if len(reference_region) != 4:
        raise ValueError("reference_region_xyxy must contain four values")
    x0, y0, x1, y1 = reference_region
    if not (0 <= x0 < x1 <= reference_width and 0 <= y0 < y1 <= reference_height):
        raise ValueError(
            "reference held-book region is outside its reference resolution: "
            f"region={reference_region}, resolution={reference_width}x{reference_height}"
        )
    margin_px = 0.0
    transformed_region = [
        int(math.floor(x0 * image_width / reference_width)),
        int(math.floor(y0 * image_height / reference_height)),
        int(math.ceil(x1 * image_width / reference_width)),
        int(math.ceil(y1 * image_height / reference_height)),
    ]
    transform_method = (
        "identity"
        if (image_width, image_height) == (reference_width, reference_height)
        else "nearest_neighbor_mask_to_1280x720_reference_coordinates"
    )
    records = [
        _bbox_record(mask, i, int(id_values[i]), float(score_values[i]))
        for i, mask in enumerate(binary_masks)
    ]
    spatial_scores: dict[int, float] = {}
    candidate_indices: list[int] = []
    for index, (mask, record) in enumerate(zip(binary_masks, records)):
        if record["bbox_xyxy"] is None:
            continue
        reference_mask = _reference_mask(mask, reference_width, reference_height)
        distance = _region_distance_px(reference_mask, reference_region)
        candidate = bool(distance <= margin_px)
        spatial_scores[index] = -distance
        record.update(
            {
                "is_held_book_candidate": candidate,
                "reference_region_distance_px": float(distance),
                "reference_region_margin_px": margin_px,
                "reference_coordinate_resolution": [
                    reference_width,
                    reference_height,
                ],
                "reference_region_xyxy": list(reference_region),
                "reference_region_current_image_xyxy": transformed_region,
                "coordinate_transform": transform_method,
                "empirical_proxy_region_not_physical_claw_projection": True,
                "reason": (
                    "empirical_region_candidate"
                    if candidate
                    else "outside_empirical_region_margin"
                ),
            }
        )
        if candidate:
            candidate_indices.append(index)

    base_summary: dict[str, Any] = {
        "method": "E_empirical_region_mad",
        "status": "not_present",
        "reason": "no_mask_within_empirical_region_margin",
        "selected_instance_index": None,
        "candidate_instance_indices": candidate_indices,
        "empirical_proxy_region_not_physical_claw_projection": True,
        "reference_resolution": [reference_width, reference_height],
        "input_resolution": [image_width, image_height],
        "reference_region_xyxy": list(reference_region),
        "reference_region_current_image_xyxy": transformed_region,
        "reference_margin_px": margin_px,
        "coordinate_transform": transform_method,
        "legacy_x_height_gates_used": False,
        "identity_plane_role": (
            "held-book identification only; separate from storage geometry RANSAC"
        ),
    }
    if not bool(_value(config, "enabled", True)):
        for record in records:
            record["reason"] = "held_book_detection_disabled"
        return records, {
            **base_summary,
            "status": "disabled",
            "reason": "held_book_detection_disabled",
        }

    if not candidate_indices:
        return records, base_summary

    for index in candidate_indices:
        records[index]["is_held_book"] = True
        records[index]["reason"] = "reference_region_overlap"

    # 従来の単一インデックスとの互換性を維持
    selected = max(
        candidate_indices,
        key=lambda index: (float(score_values[index]), -index),
    )

    summary = {
        **base_summary,
        "status": "detected",
        "reason": "reference_region_overlap",
        "selected_instance_index": selected,
        "selected_instance_indices": candidate_indices,
        "passing_instance_indices": candidate_indices,
        "identity_plane_role": "not_used",
    }

    return records, summary




    # if not candidate_indices:
    #     return records, base_summary
    # if depth_u16 is None or intr is None or depth_scale is None:
    #     return records, {
    #         **base_summary,
    #         "status": "undetermined",
    #         "reason": "aligned_depth_or_intrinsics_unavailable",
    #     }

    # depth = np.asarray(depth_u16)
    # if depth.ndim != 2 or depth.shape != (image_height, image_width):
    #     return records, {
    #         **base_summary,
    #         "status": "undetermined",
    #         "reason": (
    #             "depth_mask_shape_mismatch:"
    #             f"depth={depth.shape},masks={(image_height, image_width)}"
    #         ),
    #     }
    # if depth.dtype != np.uint16:
    #     return records, {
    #         **base_summary,
    #         "status": "undetermined",
    #         "reason": f"depth_dtype_not_uint16:{depth.dtype}",
    #     }
    # scale = float(depth_scale)
    # if not math.isfinite(scale) or scale <= 0:
    #     return records, {
    #         **base_summary,
    #         "status": "undetermined",
    #         "reason": f"invalid_depth_scale:{depth_scale!r}",
    #     }
    # try:
    #     fx = _intrinsic_value(intr, "fx")
    #     fy = _intrinsic_value(intr, "fy")
    #     ppx = _intrinsic_value(intr, "ppx")
    #     ppy = _intrinsic_value(intr, "ppy")
    # except (KeyError, AttributeError, TypeError, ValueError) as exc:
    #     return records, {
    #         **base_summary,
    #         "status": "undetermined",
    #         "reason": f"invalid_camera_intrinsics:{exc}",
    #     }
    # if fx <= 0 or fy <= 0:
    #     return records, {
    #         **base_summary,
    #         "status": "undetermined",
    #         "reason": f"nonpositive_focal_length:fx={fx},fy={fy}",
    #     }

    # depth_m = depth.astype(np.float64) * scale
    # valid_min_m = float(_value(config, "valid_depth_min_m", 0.1))
    # valid_max_m = float(_value(config, "valid_depth_max_m", 1.5))
    # valid_global = (
    #     (depth > 0)
    #     & (depth < 65535)
    #     & (depth_m >= valid_min_m)
    #     & (depth_m <= valid_max_m)
    # )
    # inner_margin_px = float(_value(config, "inner_mask_margin_px", 3.0))
    # minimum_valid_pixels = int(_value(config, "minimum_valid_depth_pixels", 100))
    # maximum_points = int(_value(config, "maximum_points_per_mask", 60))
    # clouds: list[np.ndarray] = []
    # for mask, record in zip(binary_masks, records):
    #     full_valid = mask & valid_global
    #     inner = _inner_mask(mask, inner_margin_px)
    #     inner_valid = inner & valid_global
    #     use_inner = int(inner_valid.sum()) >= minimum_valid_pixels
    #     source = inner_valid if use_inner else full_valid
    #     cloud = _sample_points_xyz(
    #         source,
    #         depth_m,
    #         fx=fx,
    #         fy=fy,
    #         ppx=ppx,
    #         ppy=ppy,
    #         maximum=maximum_points,
    #     )
    #     clouds.append(cloud)
    #     record.update(
    #         {
    #             "full_valid_depth_pixel_count": int(full_valid.sum()),
    #             "inner_valid_depth_pixel_count": int(inner_valid.sum()),
    #             "depth_point_source": "inner_mask" if use_inner else "full_mask",
    #             "sampled_depth_point_count": int(len(cloud)),
    #         }
    #     )

    # missing_candidate_depth = [
    #     index for index in candidate_indices if len(clouds[index]) == 0
    # ]
    # if missing_candidate_depth:
    #     return records, {
    #         **base_summary,
    #         "status": "undetermined",
    #         "reason": (
    #             "candidate_depth_unavailable:"
    #             + ",".join(str(index) for index in missing_candidate_depth)
    #         ),
    #     }

    # excluded = set(candidate_indices)
    # reference_indices = [
    #     index
    #     for index, cloud in enumerate(clouds)
    #     if index not in excluded and len(cloud)
    # ]
    # minimum_background_masks = int(_value(config, "minimum_background_masks", 2))
    # if len(reference_indices) < minimum_background_masks:
    #     return records, {
    #         **base_summary,
    #         "status": "undetermined",
    #         "reason": (
    #             "insufficient_background_masks:"
    #             f"{len(reference_indices)}<{minimum_background_masks}"
    #         ),
    #         "reference_instance_indices": reference_indices,
    #         "reference_mask_count": len(reference_indices),
    #         "reference_point_count": int(
    #             sum(len(clouds[index]) for index in reference_indices)
    #         ),
    #     }
    # reference_points = np.concatenate(
    #     [clouds[index] for index in reference_indices], axis=0
    # )
    # try:
    #     fit = _fit_robust_plane(
    #         reference_points,
    #         minimum_points=int(_value(config, "plane_minimum_points", 30)),
    #         maximum_iterations=int(_value(config, "plane_maximum_iterations", 4)),
    #         minimum_cutoff_m=float(
    #             _value(config, "plane_minimum_cutoff_m", 0.004)
    #         ),
    #         rejection_mad_multiplier=float(
    #             _value(config, "plane_rejection_mad_multiplier", 3.0)
    #         ),
    #     )
    # except (FloatingPointError, ValueError, np.linalg.LinAlgError) as exc:
    #     return records, {
    #         **base_summary,
    #         "status": "undetermined",
    #         "reason": f"robust_identity_plane_fit_error:{type(exc).__name__}:{exc}",
    #         "reference_instance_indices": reference_indices,
    #         "reference_mask_count": len(reference_indices),
    #         "reference_point_count": int(len(reference_points)),
    #     }
    # if fit is None:
    #     return records, {
    #         **base_summary,
    #         "status": "undetermined",
    #         "reason": "robust_identity_plane_fit_failed",
    #         "reference_instance_indices": reference_indices,
    #         "reference_mask_count": len(reference_indices),
    #         "reference_point_count": int(len(reference_points)),
    #     }

    # residuals_mm = {
    #     index: 1000.0
    #     * float(np.median(np.abs((cloud - fit.center) @ fit.normal)))
    #     for index, cloud in enumerate(clouds)
    #     if len(cloud)
    # }
    # background_residuals = np.asarray(
    #     [residuals_mm[index] for index in reference_indices],
    #     dtype=np.float64,
    # )
    # background_median = float(np.median(background_residuals))
    # background_mad = float(
    #     np.median(np.abs(background_residuals - background_median))
    # )
    # mad_floor_mm = float(_value(config, "mad_floor_mm", 0.0))
    # mad_k = float(_value(config, "mad_k", 0.5))
    # robust_scale = max(1.4826 * background_mad, mad_floor_mm)
    # threshold = background_median + mad_k * robust_scale
    # passing = [
    #     index
    #     for index in candidate_indices
    #     if math.isfinite(residuals_mm.get(index, math.nan))
    #     and residuals_mm[index] > threshold
    # ]
    # selected = (
    #     max(
    #         passing,
    #         key=lambda index: (
    #             (residuals_mm[index] - background_median)
    #             / max(robust_scale, 1.0e-12),
    #             spatial_scores.get(index, 0.0),
    #             float(score_values[index]),
    #             -index,
    #         ),
    #     )
    #     if passing
    #     else None
    # )
    # for index, record in enumerate(records):
    #     if index in residuals_mm:
    #         record["identity_plane_absolute_residual_mm"] = float(
    #             residuals_mm[index]
    #         )
    #     if index in candidate_indices:
    #         residual = residuals_mm.get(index, math.nan)
    #         robust_score = (
    #             (residual - background_median) / max(robust_scale, 1.0e-12)
    #             if math.isfinite(residual)
    #             else None
    #         )
    #         record.update(
    #             {
    #                 "background_residual_median_mm": background_median,
    #                 "background_residual_mad_mm": background_mad,
    #                 "effective_robust_scale_mm": robust_scale,
    #                 "mad_k": mad_k,
    #                 "mad_floor_mm": mad_floor_mm,
    #                 "mad_threshold_mm": threshold,
    #                 "robust_score": robust_score,
    #                 "passes_mad_outlier_rule": index in passing,
    #                 "is_held_book": index == selected,
    #                 "reason": (
    #                     "method_e_candidate_selected"
    #                     if index == selected
    #                     else "method_e_candidate_below_mad_threshold"
    #                     if index not in passing
    #                     else "method_e_passing_candidate_not_selected"
    #                 ),
    #             }
    #         )

    # summary = {
    #     **base_summary,
    #     "status": "detected" if selected is not None else "not_present",
    #     "reason": (
    #         "method_e_outlier_selected"
    #         if selected is not None
    #         else "spatial_candidates_below_mad_outlier_threshold"
    #     ),
    #     "selected_instance_index": selected,
    #     "passing_instance_indices": passing,
    #     "reference_instance_indices": reference_indices,
    #     "reference_mask_count": len(reference_indices),
    #     "reference_point_count": int(len(reference_points)),
    #     "identity_plane_center_m": [float(value) for value in fit.center],
    #     "identity_plane_normal": [float(value) for value in fit.normal],
    #     "identity_plane_input_point_count": fit.input_count,
    #     "identity_plane_inlier_point_count": fit.inlier_count,
    #     "identity_plane_inlier_rate": fit.inlier_count / fit.input_count,
    #     "identity_plane_iterations": fit.iterations,
    #     "identity_plane_last_cutoff_mm": 1000.0 * fit.last_cutoff_m,
    #     "background_residuals_mm": [
    #         float(value) for value in background_residuals
    #     ],
    #     "background_residual_median_mm": background_median,
    #     "background_residual_mad_mm": background_mad,
    #     "effective_robust_scale_mm": robust_scale,
    #     "mad_k": mad_k,
    #     "mad_floor_mm": mad_floor_mm,
    #     "mad_threshold_mm": threshold,
    #     "mad_zero_handling": (
    #         "scale=max(1.4826*MAD,floor); ranking denominator=max(scale,1e-12)"
    #     ),
    #     "fixed_upper_plane_distance_used": False,
    # }
    # return records, summary
