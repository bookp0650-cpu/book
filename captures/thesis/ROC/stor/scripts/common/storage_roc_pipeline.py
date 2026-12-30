#!/usr/bin/env python3
"""Storage-space-GT ROC annotation and normal SAM3 auxiliary geometry path.

Only the target storage-space mask is manual GT.  Book-spine and book-end
instances come from the normal SAM3 models or explicitly saved SAM3 fixtures.
"""
from __future__ import annotations

import json
import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from detection.pro_handbook.thesis import roc_experiment
from storage.models import StorageCaptureCandidate
from storage.planner import evaluate_storage_capture_candidate, select_best_storage_capture
from storage.config import storage_geometry_run_kwargs

from storage_roc_common import (
    QuitRequested,
    iou_is_in_bin,
    now_iso,
    validate_trial_book_fields,
    write_json_atomic,
)


class AnnotationHeld(RuntimeError):
    """Operator cannot truthfully define the visible storage-space GT."""


@dataclass(frozen=True)
class ViewInput:
    view_id: str
    manifest_path: Path
    rgb_path: Path
    depth_path: Path
    camera_intrinsics_path: Path
    storage_space_gt_mask_path: Path
    book_spine_sam3_npz_path: Path | None
    book_end_sam3_npz_path: Path | None
    sam3_inference_metadata_path: Path | None
    capture_tcp_pose: tuple[float, ...]
    annotation_source: str
    auxiliary_mask_source: str
    apply_legacy_depth_ignore: bool


def _resolve(base: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return (base / path).resolve() if not path.is_absolute() else path.resolve()


def load_view_manifest(path: Path) -> ViewInput:
    manifest_path = path.resolve()
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    base = manifest_path.parent
    required = (
        "view_id", "rgb_path", "depth_path", "camera_intrinsics_path",
        "storage_space_gt_mask_path", "capture_tcp_pose_mm_rad",
        "annotation_source",
    )
    missing = [name for name in required if name not in payload]
    if missing:
        raise KeyError(f"{manifest_path} missing fields: {missing}")
    pose = tuple(float(value) for value in payload["capture_tcp_pose_mm_rad"])
    if len(pose) != 6 or not np.all(np.isfinite(pose)):
        raise ValueError("capture_tcp_pose_mm_rad must contain six finite values")
    spine_value = payload.get(
        "book_spine_sam3_npz_path",
        payload.get("book_spine_gt_npz_path"),
    )
    end_value = payload.get(
        "book_end_sam3_npz_path",
        payload.get("book_end_gt_npz_path"),
    )
    if (spine_value is None) != (end_value is None):
        raise ValueError(
            "saved SAM3 book-spine and book-end NPZ paths must be supplied together"
        )
    inference_value = payload.get("sam3_inference_metadata_path")
    view = ViewInput(
        view_id=str(payload["view_id"]),
        manifest_path=manifest_path,
        rgb_path=_resolve(base, payload["rgb_path"]),
        depth_path=_resolve(base, payload["depth_path"]),
        camera_intrinsics_path=_resolve(base, payload["camera_intrinsics_path"]),
        storage_space_gt_mask_path=_resolve(base, payload["storage_space_gt_mask_path"]),
        book_spine_sam3_npz_path=(
            _resolve(base, str(spine_value)) if spine_value is not None else None
        ),
        book_end_sam3_npz_path=(
            _resolve(base, str(end_value)) if end_value is not None else None
        ),
        sam3_inference_metadata_path=(
            _resolve(base, str(inference_value))
            if inference_value is not None
            else None
        ),
        capture_tcp_pose=pose,
        annotation_source=str(payload["annotation_source"]),
        auxiliary_mask_source=str(
            payload.get(
                "auxiliary_mask_source",
                "saved_sam3_fixture" if spine_value is not None else "sam3_inference",
            )
        ),
        apply_legacy_depth_ignore=bool(payload.get("apply_legacy_depth_ignore", False)),
    )
    for file_path in (
        view.rgb_path, view.depth_path, view.camera_intrinsics_path,
        view.storage_space_gt_mask_path,
    ):
        if not file_path.is_file():
            raise FileNotFoundError(file_path)
    for file_path in (
        view.book_spine_sam3_npz_path,
        view.book_end_sam3_npz_path,
        view.sam3_inference_metadata_path,
    ):
        if file_path is not None and not file_path.is_file():
            raise FileNotFoundError(file_path)
    return view


def read_rgb(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        image = np.load(path, allow_pickle=False)
    else:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is not None:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if image is None or image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError(f"expected RGB uint8 HxWx3 image: {path}")
    return np.asarray(image, dtype=np.uint8)


def read_bgr(path: Path) -> np.ndarray:
    """Read a display/artifact image while keeping SAM3 inputs explicitly RGB."""
    return cv2.cvtColor(read_rgb(path), cv2.COLOR_RGB2BGR)


def read_depth(path: Path) -> np.ndarray:
    if path.suffix.lower() != ".npy":
        raise ValueError("Depth must be a lossless uint16 .npy file")
    depth = np.load(path, allow_pickle=False)
    if depth.ndim != 2 or depth.dtype != np.uint16:
        raise ValueError(f"expected uint16 HxW Depth: {path}")
    return depth


def read_mask(path: Path, shape: tuple[int, int]) -> np.ndarray:
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(path)
    if mask.shape != shape:
        raise ValueError(f"mask shape mismatch: {mask.shape} / {shape} ({path})")
    result = mask > 0
    if not np.any(result):
        raise ValueError(f"GT mask is empty: {path}")
    return result


def _bbox_xywh(mask: np.ndarray) -> list[int]:
    ys, xs = np.where(mask)
    if xs.size == 0:
        raise ValueError("instance mask is empty")
    return [
        int(xs.min()), int(ys.min()),
        int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1),
    ]


def instance_set_from_masks(masks: list[np.ndarray]) -> Any:
    """Build the repository InstanceSet without inference or fixed masks."""
    from offline_100test_storage_space_sam3 import InstanceSet

    if not masks:
        raise ValueError("at least one manually annotated instance is required")
    shapes = {np.asarray(mask).shape for mask in masks}
    if len(shapes) != 1:
        raise ValueError(f"instance mask shapes differ: {shapes}")
    stack = np.asarray(masks, dtype=bool)
    return InstanceSet(
        masks=stack,
        scores=np.ones((len(masks),), dtype=np.float32),
        bboxes=np.asarray([_bbox_xywh(mask) for mask in stack], dtype=np.int32),
        instance_ids=np.arange(1, len(masks) + 1, dtype=np.int32),
        extra={"annotation_source": np.asarray(["manual_gt"] * len(masks))},
    )


def _draw_polygon_ui(rgb_bgr: np.ndarray, title: str) -> tuple[list[list[int]], np.ndarray]:
    """Reuse the retrieval ROC eight-point UI and source-pixel coordinates."""
    image = np.asarray(rgb_bgr, np.uint8)
    height, width = image.shape[:2]
    try:
        points = roc_experiment.annotate_polygon_8(image, title=title)
    except KeyboardInterrupt as exc:
        raise QuitRequested(f"GT annotation cancelled: {title}") from exc
    mask = roc_experiment.polygon_mask((height, width), points)
    if mask.shape != (height, width) or not np.any(mask):
        raise RuntimeError(f"invalid empty GT polygon mask: {title}")
    return points, mask


def annotate_view(
    *, view_id: str, rgb_path: Path, depth_path: Path,
    camera_intrinsics_path: Path, capture_tcp_pose: list[float],
    output_dir: Path,
) -> Path:
    """Create only the operator-approved target storage-space GT."""
    output_dir.mkdir(parents=True, exist_ok=False)
    rgb = read_bgr(rgb_path)
    depth = read_depth(depth_path)
    if rgb.shape[:2] != depth.shape:
        raise ValueError(f"RGB/Depth shape mismatch: {rgb.shape[:2]} / {depth.shape}")

    storage_points, storage_mask = _draw_polygon_ui(
        rgb, f"{view_id}: target storage-space GT",
    )
    storage_path = output_dir / "gt_storage_space_mask.png"
    cv2.imwrite(str(storage_path), storage_mask.astype(np.uint8) * 255)
    cv2.imwrite(
        str(output_dir / "gt_storage_space_overlay.png"),
        roc_experiment.overlay(rgb, storage_mask, (0, 255, 0)),
    )
    write_json_atomic(output_dir / "gt_polygon_points.json", {
        "view_id": view_id,
        "coordinate_system": "source_image_pixels_top_left_origin",
        "source_image_width": int(rgb.shape[1]),
        "source_image_height": int(rgb.shape[0]),
        "target_storage_space": storage_points,
        "operator_confirmed_overlay": str(
            (output_dir / "gt_storage_space_overlay.png").resolve()
        ),
    })
    manifest = output_dir / "view_manifest.json"
    write_json_atomic(manifest, {
        "view_id": view_id,
        "rgb_path": str(rgb_path.resolve()),
        "depth_path": str(depth_path.resolve()),
        "camera_intrinsics_path": str(camera_intrinsics_path.resolve()),
        "storage_space_gt_mask_path": str(storage_path.resolve()),
        "capture_tcp_pose_mm_rad": capture_tcp_pose,
        "annotation_source": "manual_gt",
        "auxiliary_mask_source": "sam3_inference",
        "sam3_used_for_gt_annotation": False,
        "operator_gt_roles": ["storage_space"],
        "coordinate_system": "source_image_pixels_top_left_origin",
        "created_at": now_iso(),
    })
    return manifest


def _candidate_summary(candidate: StorageCaptureCandidate) -> dict[str, Any]:
    result_metadata = candidate.result[2] if candidate.result is not None else {}
    width_info = candidate.selected_space_width_info or {}
    return {
        "label": candidate.label,
        "capture_index": candidate.capture_index,
        "usable": candidate.usable,
        "failure_reason": None if candidate.usable else candidate.failure_reason,
        "shot_dir": candidate.shot_dir,
        "capture_tcp_pose_mm_rad": candidate.capture_tcp_pose,
        "selected_space_id": result_metadata.get("selected_space_id"),
        "classification": (
            candidate.decision.classification if candidate.decision is not None else None
        ),
        "physical_bottleneck_mm": candidate.physical_bottleneck_mm,
        "storage_space_physical_width_mm": width_info.get("row_width_max_mm"),
        "held_book_width_mm": result_metadata.get("held_book_width_mm"),
        "held_book_width_source": result_metadata.get("held_book_width_source"),
        "selected_space_height_px": candidate.selected_space_height_px,
        "valid_physical_row_count": candidate.valid_physical_row_count,
        "decision": asdict(candidate.decision) if candidate.decision is not None else None,
        "spacer_plan": asdict(candidate.spacer_plan) if candidate.spacer_plan is not None else None,
        "planning_error": candidate.planning_error,
        "target_camera_m": (
            np.asarray(candidate.result[1]).tolist() if candidate.result is not None else None
        ),
        "geometry_settings": result_metadata.get("geometry_settings"),
        "book_spine_mask_count": result_metadata.get("book_spine_mask_count"),
        "book_end_mask_count": result_metadata.get("book_end_mask_count"),
        "space_candidate_count": result_metadata.get("space_candidate_count"),
        "ransac_point_count": result_metadata.get("ransac_point_count"),
        "ransac_inlier_count": result_metadata.get("ransac_inlier_count"),
        "ransac_point_stats": result_metadata.get("ransac_point_stats"),
        "sam3_model_configuration": result_metadata.get(
            "sam3_inference_metadata", {}
        ).get("model_configuration"),
        "mask_override": (
            result_metadata.get("sam3_inference_metadata", {}).get(
                "selected_space_mask_override"
            )
        ),
        "condition_isolation": result_metadata.get("condition_isolation"),
        "auxiliary_segmentation_source": result_metadata.get(
            "auxiliary_segmentation_source"
        ),
        "sam3_inference_executed": result_metadata.get(
            "sam3_inference_executed", False
        ),
        "sam3_inference_metadata": result_metadata.get(
            "sam3_inference_metadata"
        ),
        "saved_sam3_inference_metadata": result_metadata.get(
            "saved_sam3_inference_metadata"
        ),
        "injected_mask_integrity": result_metadata.get(
            "injected_mask_integrity"
        ),
        "triangular_space_mask_correction": result_metadata.get(
            "triangular_space_mask_correction"
        ),
        "candidate_selection_reused_from_gt": result_metadata.get(
            "candidate_selection_reused_from_gt", False
        ),
        "candidate_selection_executed_after_artificial_error": (
            result_metadata.get(
                "candidate_selection_executed_after_artificial_error"
            )
        ),
    }


def _validate_condition_isolation(
    result_metadata: dict[str, Any],
    condition: str,
) -> dict[str, Any]:
    """Fail closed if condition-specific held-book behavior leaks across arms."""
    config = result_metadata.get("held_book_detection_config", {})
    summary = result_metadata.get("held_book_detection_summary", {})
    held_indices = list(result_metadata.get("held_book_spine_indices", []))
    occlusion = result_metadata.get("sam3_inference_metadata", {}).get(
        "held_book_occlusion", {}
    )
    ransac_indices = list(
        result_metadata.get("ransac_point_stats", {}).get(
            "held_book_spine_indices", held_indices
        )
    )
    narrow_filter_records = [
        bool(space.get("narrow_space_filter_enabled", False))
        for space in result_metadata.get("space_candidate_metadata", [])
    ]
    if condition == "without_held_book":
        violations: list[str] = []
        if bool(config.get("enabled", True)):
            violations.append("held_book_detection_config_enabled")
        if summary.get("status") != "disabled":
            violations.append("held_book_detection_status_not_disabled")
        if held_indices:
            violations.append("held_book_indices_not_empty")
        if bool(occlusion.get("enabled", False)) or int(
            occlusion.get("held_book_occlusion_pixel_count", 0) or 0
        ):
            violations.append("held_book_occlusion_applied")
        if ransac_indices:
            violations.append("ransac_excluded_held_book_points")
        if any(narrow_filter_records):
            violations.append("held_book_narrow_space_filter_enabled")
        if violations:
            raise AssertionError(
                "Without Held Book isolation violation: " + ", ".join(violations)
            )
        return {
            "condition": condition,
            "verified": True,
            "held_book_detection_disabled": True,
            "held_book_occlusion_disabled": True,
            "held_book_ransac_exclusion_disabled": True,
            "held_book_candidate_filter_disabled": True,
        }
    if condition != "with_held_book":
        raise ValueError(f"unsupported storage ROC condition: {condition!r}")
    if not bool(config.get("enabled", False)):
        raise AssertionError("With Held Book detection was not enabled")
    if summary.get("status") != "detected" or not held_indices:
        raise RuntimeError(
            "With Held Book GT did not produce a confirmed held-book identity: "
            f"status={summary.get('status')}, indices={held_indices}"
        )
    violations = []
    if bool(occlusion.get("enabled", False)) or int(
        occlusion.get("held_book_occlusion_pixel_count", 0) or 0
    ):
        violations.append("held_book_occlusion_changed_roc_candidate")
    if any(narrow_filter_records):
        violations.append("held_book_narrow_space_filter_enabled")
    if sorted(ransac_indices) != sorted(held_indices):
        violations.append("ransac_exclusion_does_not_match_detected_held_book")
    if not result_metadata.get(
        "held_book_use_limited_to_ransac_exclusion", False
    ):
        violations.append("held_book_application_not_limited_to_ransac")
    if violations:
        raise AssertionError(
            "With Held Book ROC application-policy violation: "
            + ", ".join(violations)
        )
    return {
        "condition": condition,
        "verified": True,
        "held_book_detection_enabled": True,
        "held_book_detection_status": summary.get("status"),
        "held_book_spine_indices": held_indices,
        "held_book_occlusion_pixel_count": int(
            occlusion.get("held_book_occlusion_pixel_count", 0) or 0
        ),
        "ransac_excluded_held_book_spine_indices": ransac_indices,
        "held_book_candidate_filter_enabled": False,
        "held_book_occlusion_disabled_for_roc": True,
        "held_book_use_limited_to_ransac_exclusion": True,
    }


def run_view_geometry(
    view: ViewInput, selected_mask: np.ndarray, output_dir: Path,
    *, capture_index: int, label: str, condition: str, mask_role: str,
    book_width_mm: float,
    expected_selected_space_id: int | None = None,
    frozen_gt_result: tuple[float, np.ndarray, dict[str, Any]] | None = None,
) -> StorageCaptureCandidate:
    """Run the normal SAM3-assisted downstream with one injected space mask."""
    from offline_100test_storage_space_sam3 import load_npz
    from detection.pro_handbook.sam_py_demo.Storage_SAM3 import (
        HeldBookDetectionConfig,
        intrinsics_from_camera_params,
        run_from_rgbd,
    )

    rgb = read_rgb(view.rgb_path)
    depth = read_depth(view.depth_path)
    if rgb.shape[:2] != depth.shape or selected_mask.shape != depth.shape:
        raise ValueError("RGB, Depth, and selected mask must share source coordinates")
    params = json.loads(view.camera_intrinsics_path.read_text(encoding="utf-8"))
    intr = intrinsics_from_camera_params(params)
    saved_auxiliary_metadata: dict[str, Any] | None = None
    if frozen_gt_result is None and view.book_spine_sam3_npz_path is not None:
        spine_instances = load_npz(view.book_spine_sam3_npz_path)
        end_instances = load_npz(view.book_end_sam3_npz_path)
        for role, instances in (("book spine", spine_instances), ("book end", end_instances)):
            if instances.masks.shape[1:] != depth.shape:
                raise ValueError(f"saved SAM3 {role} coordinates do not match RGB-D")
        if view.sam3_inference_metadata_path is not None:
            saved_auxiliary_metadata = json.loads(
                view.sam3_inference_metadata_path.read_text(encoding="utf-8")
            )
    else:
        spine_instances = None
        end_instances = None
    geometry_kwargs = storage_geometry_run_kwargs()
    if view.apply_legacy_depth_ignore != bool(
        geometry_kwargs["apply_legacy_depth_ignore"]
    ):
        raise ValueError(
            "view manifest legacy Depth-ignore setting conflicts with the shared "
            "normal/ROC geometry configuration"
        )
    held_book_config = HeldBookDetectionConfig(
        enabled=condition == "with_held_book"
    )
    precomputed_recognition = None
    precomputed_inference_metadata = None
    if frozen_gt_result is not None:
        frozen_metadata = frozen_gt_result[2]
        precomputed_recognition = frozen_metadata.get(
            "_storage_recognition_result"
        )
        precomputed_inference_metadata = frozen_metadata.get(
            "sam3_inference_metadata"
        )
        spine_instances = frozen_metadata.get("_spine_instances")
        end_instances = frozen_metadata.get("_end_instances")
        if precomputed_recognition is None or precomputed_inference_metadata is None:
            raise ValueError(
                "frozen GT result does not contain reusable recognition state"
            )
    result = run_from_rgbd(
        rgb,
        depth,
        intr,
        float(params["depth_scale"]),
        shot_dir=output_dir,
        spine_instances=spine_instances,
        end_instances=end_instances,
        precomputed_recognition=precomputed_recognition,
        precomputed_inference_metadata=precomputed_inference_metadata,
        selected_space_mask_override=np.asarray(selected_mask, dtype=bool),
        selected_space_mask_override_source=(
            "roc_gt_storage_space"
            if mask_role == "gt"
            else "roc_artificial_mask"
        ),
        selected_space_mask_override_require_correspondence=mask_role == "gt",
        selected_space_mask_override_expected_space_id=(
            expected_selected_space_id
        ),
        held_book_config=held_book_config,
        held_book_effects_for_space_candidates=False,
        **geometry_kwargs,
    )
    result[2]["segmentation_source"] = "manual_storage_space_gt"
    result[2]["auxiliary_segmentation_source"] = view.auxiliary_mask_source
    result[2]["sam3_inference_executed"] = bool(
        frozen_gt_result is None
        and view.book_spine_sam3_npz_path is None
    )
    if saved_auxiliary_metadata is not None:
        result[2]["saved_sam3_inference_metadata"] = saved_auxiliary_metadata
    result[2]["view_manifest_path"] = str(view.manifest_path)
    result[2]["candidate_selection_reused_from_gt"] = bool(
        frozen_gt_result is not None
    )
    result[2]["candidate_selection_executed_after_artificial_error"] = False
    result[2]["condition_isolation"] = _validate_condition_isolation(
        result[2], condition
    )
    result[2]["triangular_space_mask_correction"] = {
        "applied": False,
        "policy": "disabled_for_storage_roc_after_gt_or_artificial_mask_injection",
        "reason": (
            "the correction reconstructs held-book-occluded triangular space and "
            "would alter or erase the controlled segmentation error"
        ),
        "view_and_space_selection_frozen": True,
    }
    injected = np.asarray(result[2]["selected_space_mask"], dtype=bool)
    requested = np.asarray(selected_mask, dtype=bool)
    if not np.array_equal(injected, requested):
        raise AssertionError("GT/artificial mask changed before downstream geometry")
    result[2]["injected_mask_integrity"] = {
        "verified_bit_exact": True,
        "area_px": int(np.count_nonzero(requested)),
        "sha256": hashlib.sha256(
            np.ascontiguousarray(requested.astype(np.uint8)).tobytes()
        ).hexdigest(),
        "held_book_mask_subtraction_applied": False,
        "automatic_candidate_replacement_applied": False,
        "shape_correction_applied": False,
    }
    candidate = evaluate_storage_capture_candidate(
        label=label,
        capture_index=capture_index,
        result=result,
        capture_tcp_pose=view.capture_tcp_pose,
        book_width_mm=book_width_mm,
    )
    write_json_atomic(output_dir / "roc_candidate_summary.json", _candidate_summary(candidate))
    return candidate


def _safe_candidate(
    view: ViewInput, mask: np.ndarray, output_dir: Path,
    *, capture_index: int, label: str, condition: str, mask_role: str,
    book_width_mm: float,
    expected_selected_space_id: int | None = None,
    frozen_gt_result: tuple[float, np.ndarray, dict[str, Any]] | None = None,
) -> StorageCaptureCandidate:
    try:
        return run_view_geometry(
            view, mask, output_dir, capture_index=capture_index, label=label,
            condition=condition, mask_role=mask_role,
            book_width_mm=book_width_mm,
            expected_selected_space_id=expected_selected_space_id,
            frozen_gt_result=frozen_gt_result,
        )
    except Exception as exc:
        output_dir.mkdir(parents=True, exist_ok=True)
        write_json_atomic(output_dir / "roc_candidate_failure.json", {
            "exception_type": type(exc).__name__,
            "message": str(exc),
            "view_manifest_path": str(view.manifest_path),
        })
        return StorageCaptureCandidate(
            label=label,
            capture_index=capture_index,
            capture_tcp_pose=view.capture_tcp_pose,
            shot_dir=str(output_dir),
            recognition_error=f"{type(exc).__name__}: {exc}",
        )


def initial_with_views_require_view3(
    candidates: list[StorageCaptureCandidate],
) -> bool:
    """Return true only when both required With GT views are unusable."""
    if len(candidates) < 2:
        raise ValueError("With Held Book view3 decision requires view1 and view2")
    return not any(candidate.usable for candidate in candidates[:2])


def process_trial(
    *, condition: str, row: dict[str, Any], manifest_paths: list[Path],
    attempt_dir: Path, max_attempts: int = 5000,
    severity_config: dict[str, Any] | None = None,
    precomputed_gt_candidates: list[StorageCaptureCandidate] | None = None,
) -> tuple[dict[str, Any], StorageCaptureCandidate | None]:
    """Process GT selection then freeze the target and inject one artificial mask."""
    book = validate_trial_book_fields(row)
    book_width_mm = float(book.book_width_mm)
    views = [load_view_manifest(path) for path in manifest_paths]
    expected = 1 if condition == "without_held_book" else 2
    if len(views) < expected:
        raise ValueError(f"{condition} requires at least {expected} view manifest(s)")
    if condition == "without_held_book" and len(views) != 1:
        raise ValueError("Without Held Book must use exactly one view")
    if condition == "with_held_book" and len(views) > 3:
        raise ValueError("With Held Book accepts view1, view2, and optional view3 only")
    for index, view in enumerate(views, 1):
        expected_view_id = f"view{index}"
        if view.view_id != expected_view_id:
            raise ValueError(f"manifest order mismatch: expected {expected_view_id}, got {view.view_id}")

    attempt_dir.mkdir(parents=True, exist_ok=False)
    started_at = now_iso()
    gt_masks = [read_mask(view.storage_space_gt_mask_path, read_depth(view.depth_path).shape) for view in views]
    candidate_count = 1 if condition == "without_held_book" else 2
    candidates: list[StorageCaptureCandidate] = []
    if precomputed_gt_candidates is not None:
        candidates = list(precomputed_gt_candidates[:candidate_count])
        if len(candidates) != candidate_count:
            raise ValueError(
                "precomputed GT candidates do not cover the required initial views"
            )
    else:
        for index in range(candidate_count):
            candidates.append(_safe_candidate(
                views[index], gt_masks[index], attempt_dir / views[index].view_id / "gt_geometry",
                capture_index=index + 1, label=views[index].view_id,
                condition=condition, mask_role="gt",
                book_width_mm=book_width_mm,
            ))
    for candidate in candidates:
        if candidate.result is None:
            continue
        evaluated_width = candidate.result[2].get("held_book_width_mm")
        if evaluated_width is None or not np.isclose(
            float(evaluated_width), book_width_mm, rtol=0.0, atol=1.0e-12
        ):
            raise AssertionError(
                "pre-error candidate was not evaluated with the trial book width: "
                f"{evaluated_width!r} / {book_width_mm!r}"
            )

    view3_added = False
    view3_reason = ""
    selected: StorageCaptureCandidate | None = None
    selection_reason = ""
    if condition == "without_held_book":
        if candidates[0].usable:
            selected, selection_reason = candidates[0], "single required view"
    elif not initial_with_views_require_view3(candidates):
        selected, selection_reason = select_best_storage_capture(candidates)
    else:
        view3_added = True
        view3_reason = "view1 and view2 have no usable GT candidate"
        if len(views) >= 3:
            if precomputed_gt_candidates is not None and len(
                precomputed_gt_candidates
            ) >= 3:
                view3_candidate = precomputed_gt_candidates[2]
                if view3_candidate.result is not None and not np.isclose(
                    float(view3_candidate.result[2].get("held_book_width_mm")),
                    book_width_mm,
                    rtol=0.0,
                    atol=1.0e-12,
                ):
                    raise AssertionError(
                        "view3 candidate book width differs from the trial width"
                    )
                candidates.append(view3_candidate)
            else:
                candidates.append(_safe_candidate(
                    views[2], gt_masks[2], attempt_dir / "view3" / "gt_geometry",
                    capture_index=3, label="view3",
                    condition=condition, mask_role="gt",
                    book_width_mm=book_width_mm,
                ))
            if any(candidate.usable for candidate in candidates):
                selected, selection_reason = select_best_storage_capture(candidates)

    base_metadata: dict[str, Any] = {
        "trial_id": row["trial_id"],
        "scene_id": row.get("scene_id", row["trial_id"]),
        "condition": condition,
        "target_iou_bin": int(row["target_iou_bin"]),
        "error_type": row["error_type"],
        "random_seed": int(row["random_seed"]),
        "trial_number": int(row["trial_id"]),
        **book.as_plan_fields(),
        "book_width_hardware_compatibility": {
            "registered_range_mm": [10.7, 23.9],
            "planner_accepts_positive_finite_mm": True,
            "gripper_physical_width_range_verified": False,
            "spacer_physical_book_width_range_verified": False,
            "overall_hardware_safety": "unverified_requires_pre_experiment_confirmation",
            "note": (
                "step ranges and width calibration coefficients exist, but the "
                "repository does not define a validated physical book-thickness "
                "range for this storage gripper/spacer assembly"
            ),
        },
        "started_at": started_at,
        "attempt_directory": str(attempt_dir),
        "robot_motion_executed": False,
        "sam3_inference_executed": any(
            bool(
                candidate.result is not None
                and candidate.result[2].get("sam3_inference_executed", False)
            )
            for candidate in candidates
        ),
        "view_annotation_sources": {
            view.view_id: view.annotation_source for view in views
        },
        "view_auxiliary_mask_sources": {
            view.view_id: view.auxiliary_mask_source for view in views
        },
        "view3_added": view3_added,
        "view3_reason": view3_reason,
        "selection_reason": selection_reason,
        "shared_geometry_settings": storage_geometry_run_kwargs(),
        "triangular_space_mask_correction_policy": (
            "disabled after GT/artificial mask injection to preserve controlled error"
        ),
    }
    candidate_summaries = [_candidate_summary(candidate) for candidate in candidates]
    usable_nonselected_rank = 2
    for candidate, summary in zip(candidates, candidate_summaries):
        if selected is not None and candidate.capture_index == selected.capture_index:
            summary["selection_rank"] = 1
        elif candidate.usable:
            summary["selection_rank"] = usable_nonselected_rank
            usable_nonselected_rank += 1
        else:
            summary["selection_rank"] = None
    base_metadata["view_candidates"] = candidate_summaries
    if selected is None:
        metadata = {
            **base_metadata,
            "status": "held",
            "valid_for_roc": False,
            "reason": (
                "GT candidate was unusable before artificial error; view3 is required"
                if view3_added and len(views) < 3
                else "no usable GT candidate after all permitted views"
            ),
            "selected_view": None,
            "selected_space_id": None,
            "geometry_succeeded": False,
            "finished_at": now_iso(),
        }
        write_json_atomic(attempt_dir / "trial_metadata.json", metadata)
        return metadata, None

    selected_index = selected.capture_index - 1
    selected_view = views[selected_index]
    selected_gt = gt_masks[selected_index]
    selected_override_metadata = selected.result[2].get(
        "sam3_inference_metadata", {}
    ).get("selected_space_mask_override", {})
    selected_correspondence = selected_override_metadata.get(
        "correspondence", {}
    )
    if not selected_correspondence.get("correspondence_verified", False):
        raise AssertionError(
            "GT storage-space mask was not verified against selected_space_id "
            "before artificial-error generation"
        )
    gt_space_id = selected.result[2].get("selected_space_id")
    if gt_space_id is None:
        raise AssertionError("selected GT candidate has no selected_space_id")
    generated = roc_experiment.generate_for_bin(
        selected_gt,
        str(row["error_type"]),
        int(row["target_iou_bin"]),
        int(row["random_seed"]),
        severity_ranges=severity_config,
        max_attempts=int(max_attempts),
    )
    actual_iou = roc_experiment.mask_iou(selected_gt, generated.mask)
    if not iou_is_in_bin(actual_iou, int(row["target_iou_bin"])):
        raise AssertionError("generated mask escaped the assigned IoU bin")
    artifact_dir = attempt_dir / selected_view.view_id / "artificial_mask"
    paths = roc_experiment.save_mask_artifacts(
        artifact_dir,
        read_bgr(selected_view.rgb_path),
        selected_gt,
        generated.mask,
        points=[],
        result=generated,
    )
    # save_mask_artifacts describes an 8-point polygon.  This GT may have come
    # from a raster manifest, so replace that sidecar with truthful provenance.
    write_json_atomic(artifact_dir / "gt_polygon_points.json", {
        "source": "view_manifest_raster_gt",
        "view_manifest_path": str(selected_view.manifest_path),
        "coordinate_system": "source_image_pixels_top_left_origin",
    })

    artificial_candidate = _safe_candidate(
        selected_view,
        generated.mask,
        attempt_dir / selected_view.view_id / "artificial_geometry",
        capture_index=selected.capture_index,
        label=selected.label,
        condition=condition,
        mask_role="artificial",
        book_width_mm=book_width_mm,
        expected_selected_space_id=int(gt_space_id),
        frozen_gt_result=selected.result,
    )
    artificial_space_id = (
        artificial_candidate.result[2].get("selected_space_id")
        if artificial_candidate.result is not None else None
    )
    if artificial_space_id is not None and artificial_space_id != gt_space_id:
        raise AssertionError("helper-mask selected_space_id changed after mask injection")

    geometry_succeeded = artificial_candidate.usable
    metadata = {
        **base_metadata,
        "status": "computed" if geometry_succeeded else "failure",
        "valid_for_roc": not geometry_succeeded,
        "reason": "" if geometry_succeeded else (
            "artificial-mask geometry/planning failure: "
            + artificial_candidate.failure_reason
        ),
        "selected_view": selected_view.view_id,
        "selected_capture_index": selected.capture_index,
        "selected_space_id": gt_space_id,
        "gt_selected_space_correspondence": selected_correspondence,
        "selected_view_frozen_before_artificial_error": True,
        "selected_space_frozen_before_artificial_error": True,
        "artificial_error_rescue_selection_performed": False,
        "actual_iou": actual_iou,
        "artificial_mask_attempts": generated.attempts,
        "artificial_mask_parameters": generated.parameters,
        "mask_artifacts": paths,
        "geometry_succeeded": geometry_succeeded,
        "gt_geometry": _candidate_summary(selected),
        "artificial_geometry": _candidate_summary(artificial_candidate),
        "storage_space_physical_width_mm": (
            (artificial_candidate.selected_space_width_info or {}).get(
                "row_width_max_mm"
            )
        ),
        "storage_space_bottleneck_width_mm": (
            artificial_candidate.physical_bottleneck_mm
        ),
        "clearance_mm": (
            artificial_candidate.spacer_plan.clearance_mm
            if artificial_candidate.spacer_plan is not None else None
        ),
        "spacer_plan": (
            asdict(artificial_candidate.spacer_plan)
            if artificial_candidate.spacer_plan is not None else None
        ),
        "gt_vs_artificial_target_camera_m": {
            "gt": np.asarray(selected.result[1]).tolist() if selected.result else None,
            "artificial": (
                np.asarray(artificial_candidate.result[1]).tolist()
                if artificial_candidate.result else None
            ),
        },
        "calculated_storage_target_offline": {
            "camera_m": (
                np.asarray(artificial_candidate.result[1]).tolist()
                if artificial_candidate.result else None
            ),
            "capture_tcp_pose_mm_rad": artificial_candidate.capture_tcp_pose,
            "classification": (
                artificial_candidate.decision.classification
                if artificial_candidate.decision is not None else None
            ),
            "image_guide_angle_deg": (
                artificial_candidate.decision.image_guide_angle_deg
                if artificial_candidate.decision is not None else None
            ),
            "xarm_d_roll_rad": (
                artificial_candidate.decision.xarm_d_roll_rad
                if artificial_candidate.decision is not None else None
            ),
            "note": (
                "camera-frame target and frozen capture pose only; the live motion "
                "bridge records robot-frame reach targets immediately before motion"
            ),
        },
        "finished_at": now_iso(),
    }
    metadata_path = attempt_dir / "trial_metadata.json"
    metadata["metadata_path"] = str(metadata_path)
    write_json_atomic(metadata_path, metadata)
    return metadata, artificial_candidate

