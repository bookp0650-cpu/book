#!/usr/bin/env python3
"""Diagnose every stage of the saved-data spine-contact ROI evaluation.

This is a validation-only, offline instrument.  It reuses saved RGB-D and SAM
masks, temporarily installs the already evaluated spine-contact ROI builder,
and writes only to a new diagnostics directory.  No recognition threshold or
decision rule is changed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np
from PIL import Image, ImageDraw

import offline_100test_storage_space_sam3 as recognition
from detection.pro_handbook.thesis import evaluate_occlusion_policy_b as base
from detection.pro_handbook.thesis import evaluate_storage_roi_inner_boundary as previous
from detection.pro_handbook.thesis import evaluate_storage_roi_spine_contact as phase1
from detection.pro_handbook.thesis import storage_roi_spine_contact as contact


PROJECT_ROOT = Path(__file__).resolve().parents[3]
STORAGE_ROOT = PROJECT_ROOT / "captures" / "thesis" / "stor"
PRIOR_ROOT = STORAGE_ROOT / "investigations" / "roi_spine_contact_phase1_20261112_164759"
CONDITIONS = ("with_HeldBook", "without_HeldBook")
VIEWS = ("view1", "view2", "view3")
REQUIRED_IMAGE_NAMES = (
    "book_end_overlay.png",
    "book_spine_overlay.png",
    "held_book_spine_overlay.png",
    "all_space_candidates_overlay.png",
    "final_space_overlay.png",
    "final_space_target_point.png",
    "bookend_spine_contact_overlay.png",
    "spine_corner_candidates.png",
    "roi_boundary_overlay.png",
    "roi_obstacle_overlay.png",
    "space_candidates_before_filter.png",
    "space_candidates_after_filter.png",
    "space_candidate_rejection_overlay.png",
    "space_candidate_metrics.png",
    "diagnostic_contact_sheet.png",
)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: Any) -> None:
    base._write_json(path, value)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    base._write_csv(path, rows, tuple(rows[0].keys()) if rows else ("status",))


def _save(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(array, dtype=np.uint8), mode="RGB").save(path)


def _load(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def _text_overlay(image: np.ndarray, lines: list[str], *, color=(255, 255, 255)) -> np.ndarray:
    output = image.copy()
    height = min(output.shape[0], 20 + 22 * len(lines))
    overlay = output.copy()
    cv2.rectangle(overlay, (0, 0), (output.shape[1], height), (0, 0, 0), -1)
    output[:height] = (0.72 * overlay[:height] + 0.28 * output[:height]).astype(np.uint8)
    for index, line in enumerate(lines):
        cv2.putText(output, str(line)[:170], (10, 20 + 22 * index), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)
    return output


def _mask_hash(mask: np.ndarray | None) -> str | None:
    if mask is None:
        return None
    return hashlib.sha256(np.asarray(mask, dtype=np.uint8).tobytes()).hexdigest()


def _hash_tree(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): base._sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


@contextmanager
def _capture_recognition_result() -> Iterator[list[Any]]:
    captured: list[Any] = []
    original = recognition.recognize_storage_space

    def wrapper(*args: Any, **kwargs: Any) -> Any:
        result = original(*args, **kwargs)
        captured.append(result)
        return result

    recognition.recognize_storage_space = wrapper
    try:
        yield captured
    finally:
        recognition.recognize_storage_space = original


def _replay_candidate_trace(
    result: Any,
    held_indices: set[int],
) -> dict[str, Any]:
    """Run the unchanged extractor again and capture its real CC labels."""
    calls: list[dict[str, Any]] = []
    original = cv2.connectedComponentsWithStats

    def traced(image: np.ndarray, *args: Any, **kwargs: Any) -> Any:
        output = original(image, *args, **kwargs)
        count, labels, stats, centroids = output
        calls.append(
            {
                "input_mask": np.asarray(image, dtype=bool).copy(),
                "count": int(count),
                "labels": np.asarray(labels).copy(),
                "stats": np.asarray(stats).copy(),
                "centroids": np.asarray(centroids).copy(),
            }
        )
        return output

    cv2.connectedComponentsWithStats = traced
    try:
        spaces, rejected, labels, pairs, held_debug = (
            recognition.extract_space_candidates_by_obstacle_pairs(
                result.residual,
                result.roi,
                result.obstacles,
                blocked_book_spine_indices=held_indices,
                held_book_occlusion_mask=result.held_book_occlusion_mask,
                held_book_occlusion_policy=(
                    recognition.HELD_BOOK_OCCLUSION_POLICY_ADJACENT_PAIRS
                ),
            )
        )
    finally:
        cv2.connectedComponentsWithStats = original

    selected, final_selection = recognition.select_final_space(
        spaces, labels, result.roi
    )
    if not np.array_equal(labels, result.final_labels):
        raise RuntimeError("diagnostic replay final_labels mismatch")
    if rejected != result.rejected_spaces:
        raise RuntimeError("diagnostic replay rejected_spaces mismatch")
    if pairs != result.obstacle_pairs:
        raise RuntimeError("diagnostic replay obstacle_pairs mismatch")
    if spaces != result.spaces:
        raise RuntimeError("diagnostic replay spaces mismatch")
    if selected != result.selected_space or final_selection != result.final_space_selection:
        raise RuntimeError("diagnostic replay final selection mismatch")
    if not np.array_equal(
        held_debug["pair_space_before_occlusion"],
        result.held_pair_space_before_occlusion,
    ):
        raise RuntimeError("diagnostic replay held pre-occlusion mask mismatch")
    if not np.array_equal(
        held_debug["pair_space_after_occlusion"],
        result.held_pair_space_after_occlusion,
    ):
        raise RuntimeError("diagnostic replay held post-occlusion mask mismatch")

    records_by_component = {
        (int(record["obstacle_pair_id"]), int(record["source_component_label"])): (
            "rejected",
            record,
        )
        for record in rejected
    }
    records_by_component.update(
        {
            (int(record["obstacle_pair_id"]), int(record["source_component_label"])): (
                "retained",
                record,
            )
            for record in spaces
        }
    )
    call_index = 0
    components: list[dict[str, Any]] = []
    for pair in pairs:
        if pair["status"] == "no_positive_rowwise_gap":
            continue
        if call_index >= len(calls):
            raise RuntimeError("diagnostic replay CC call count underflow")
        call = calls[call_index]
        call_index += 1
        for component_label in range(1, call["count"]):
            key = (int(pair["pair_id"]), component_label)
            status, record = records_by_component.get(key, ("unrecorded", {}))
            components.append(
                {
                    "pair_id": int(pair["pair_id"]),
                    "component_label": component_label,
                    "status": status,
                    "record": record,
                    "mask": call["labels"] == component_label,
                }
            )
    if call_index != len(calls):
        raise RuntimeError("diagnostic replay CC call count overflow")
    return {
        "components": components,
        "raw_component_count": len(components),
        "retained_component_count": len(spaces),
        "rejected_component_count": len(rejected),
        "replay_exact_match": True,
    }


def _prior_view(condition: str, scene_id: int, view: str) -> dict[str, Any]:
    return _read_json(
        PRIOR_ROOT / "view_results" / condition / f"scene_{scene_id:04d}" / f"{view}.json"
    )


def _prior_scene(condition: str, scene_id: int) -> dict[str, Any]:
    return _read_json(
        PRIOR_ROOT / "scene_results" / condition / f"scene_{scene_id:04d}.json"
    )


def _compare_prior_view(
    condition: str,
    scene_id: int,
    view: str,
    result: Any,
    summary: dict[str, Any],
) -> dict[str, Any]:
    prior = _prior_view(condition, scene_id, view)
    prior_mask_path = (
        PRIOR_ROOT / "views" / condition / f"scene_{scene_id:04d}" / view / "new_selected_space_mask.npz"
    )
    prior_mask = None
    if prior_mask_path.is_file():
        with np.load(prior_mask_path, allow_pickle=False) as archive:
            prior_mask = np.asarray(archive["selected_space_mask"], dtype=bool)
    current_mask = None if result is None else np.asarray(result.selected_space_mask, bool)
    roi = None if result is None else result.roi
    count = None if result is None else len(result.spaces)
    # The phase-1 evaluator returned ``result_2d=None`` when a later geometry
    # exception occurred because its broad exception handler discarded the
    # already completed 2-D result.  Diagnostics intentionally capture that
    # real intermediate result before the exception so it can be visualized.
    # In that one case the prior ROI/candidate/mask fields are unavailable, not
    # evidence of a changed recognition result.  Compare the exact observable
    # phase-1 outcome and mark the recovered 2-D fields as non-comparable.
    prior_has_2d_result = any(
        (
            prior.get("new_roi") is not None,
            prior.get("new_candidate_count") is not None,
            prior_mask is not None,
        )
    )
    usable_match = bool(prior.get("new_usable")) == bool(summary.get("usable"))
    failure_reason_match = prior.get("new_failure_reason") == summary.get("failure_reason")
    if prior_has_2d_result:
        roi_match: bool | None = prior.get("new_roi") == roi
        candidate_count_match: bool | None = prior.get("new_candidate_count") == count
        selected_mask_match: bool | None = (
            prior_mask is None and current_mask is None
            or prior_mask is not None
            and current_mask is not None
            and np.array_equal(prior_mask, current_mask)
        )
        comparison_status = "fully_comparable"
        all_match = bool(
            roi_match
            and candidate_count_match
            and usable_match
            and failure_reason_match
            and selected_mask_match
        )
    else:
        roi_match = None
        candidate_count_match = None
        selected_mask_match = None
        comparison_status = "prior_phase1_2d_result_unavailable_after_downstream_exception"
        all_match = usable_match and failure_reason_match
    checks = {
        "roi_match": roi_match,
        "candidate_count_match": candidate_count_match,
        "usable_match": usable_match,
        "failure_reason_match": failure_reason_match,
        "selected_mask_match": selected_mask_match,
    }
    return {
        **checks,
        "all_match": all_match,
        "comparison_status": comparison_status,
        "prior_roi": prior.get("new_roi"),
        "current_roi": roi,
        "prior_candidate_count": prior.get("new_candidate_count"),
        "current_candidate_count": count,
        "prior_usable": prior.get("new_usable"),
        "current_usable": bool(summary.get("usable")),
        "prior_selected_mask_sha256": _mask_hash(prior_mask),
        "current_selected_mask_sha256": _mask_hash(current_mask),
    }


def _roi_mask(shape: tuple[int, int], roi: list[int] | None) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    if roi is not None:
        x1, y1, x2, y2 = (int(value) for value in roi)
        mask[y1:y2, x1:x2] = True
    return mask


def _blend(image: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float = 0.45) -> None:
    if not np.any(mask):
        return
    image[mask] = (
        (1.0 - alpha) * image[mask].astype(np.float32)
        + alpha * np.asarray(color, dtype=np.float32)
    ).astype(np.uint8)


def _draw_candidate_bboxes(image: np.ndarray, details: dict[str, Any]) -> np.ndarray:
    output = image.copy()
    for key, color in (("left_book_end_boundary", (255, 210, 0)), ("right_book_end_boundary", (255, 80, 255))):
        side = details.get(key, {})
        selected_index = side.get("selected_spine_index")
        for item in side.get("all_spines", []):
            x1, y1, x2, y2 = (int(v) for v in item["bbox_xyxy"])
            valid = not item.get("filter_reasons")
            line_color = (80, 220, 80) if valid else (120, 120, 120)
            cv2.rectangle(output, (x1, y1), (x2 - 1, y2 - 1), line_color, 1)
            cv2.putText(output, f"S{item['index']}", (x1, max(15, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, line_color, 1, cv2.LINE_AA)
        selected = side.get("selected_spine", {})
        if selected:
            x1, y1, x2, y2 = (int(v) for v in selected["bbox_xyxy"])
            cv2.rectangle(output, (x1, y1), (x2 - 1, y2 - 1), color, 3)
            cv2.putText(output, f"SELECTED S{selected.get('index', selected_index)}", (x1, min(output.shape[0] - 8, y2 + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2, cv2.LINE_AA)
    return output


def _contact_overlay(rgb: np.ndarray, result: Any) -> np.ndarray:
    base_image = rgb.copy()
    details = {} if result is None else dict(result.roi_determination)
    if result is not None:
        details["failure_reason"] = result.roi_error
    output = _draw_candidate_bboxes(base_image, details)
    output = phase1._draw_contact_details(output, details, distances=True)
    for key, side in (("L", details.get("left_book_end_boundary", {})), ("R", details.get("right_book_end_boundary", {}))):
        text = f"{key}: {side.get('selected_corner_name') or 'REJECTED'}"
        cv2.putText(output, text, (10 if key == "L" else output.shape[1] - 220, output.shape[0] - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2, cv2.LINE_AA)
    return output


def _roi_boundary_overlay(rgb: np.ndarray, result: Any) -> np.ndarray:
    output = rgb.copy()
    if result is not None and result.roi is not None:
        x1, y1, x2, y2 = result.roi
        cv2.rectangle(output, (x1, y1), (x2 - 1, y2 - 1), (255, 255, 0), 3)
        status = f"ROI VALID [{x1},{y1},{x2},{y2}]"
        color = (80, 255, 80)
    else:
        details = {} if result is None else result.roi_determination
        for key in ("left_book_end_boundary", "right_book_end_boundary"):
            x = details.get(key, {}).get("selected_x")
            if x is not None:
                cv2.line(output, (int(x), 0), (int(x), output.shape[0] - 1), (255, 255, 0), 3)
        status = f"ROI INVALID: {None if result is None else result.roi_error}"
        color = (255, 80, 80)
    return _text_overlay(output, [status], color=color)


def _roi_obstacle_overlay(
    rgb: np.ndarray,
    result: Any,
    end_masks: np.ndarray,
) -> tuple[np.ndarray, dict[str, int]]:
    output = rgb.copy()
    shape = rgb.shape[:2]
    roi_mask = _roi_mask(shape, None if result is None else result.roi)
    end_union = np.any(end_masks, axis=0) if len(end_masks) else np.zeros(shape, bool)
    obstacle_union = np.zeros(shape, bool)
    if result is not None:
        for obstacle in result.obstacles:
            obstacle_union |= np.asarray(obstacle["mask"], bool)
    end_inside = end_union & roi_mask
    end_not_obstacle = end_inside & ~obstacle_union
    _blend(output, obstacle_union & roi_mask, (80, 80, 255), 0.50)
    _blend(output, end_inside, (255, 80, 80), 0.42)
    _blend(output, end_not_obstacle, (255, 220, 0), 0.35)
    selected_overlap = np.zeros(shape, bool)
    if result is not None:
        selected_overlap = result.selected_space_mask & end_union
        _blend(output, selected_overlap, (255, 0, 255), 0.80)
    lines = [
        "blue=actual candidate obstacles; red=Bookend inside ROI",
        "yellow=Bookend pixels NOT in obstacles; magenta=selected-space overlap",
        f"Bookend in ROI={int(end_inside.sum())}, not obstacle={int(end_not_obstacle.sum())}, selected overlap={int(selected_overlap.sum())}",
    ]
    return _text_overlay(output, lines), {
        "bookend_inside_roi_px": int(end_inside.sum()),
        "bookend_inside_roi_not_obstacle_px": int(end_not_obstacle.sum()),
        "selected_space_bookend_overlap_px": int(selected_overlap.sum()),
        "obstacle_union_inside_roi_px": int(np.count_nonzero(obstacle_union & roi_mask)),
    }


def _raw_candidate_overlay(rgb: np.ndarray, trace: dict[str, Any]) -> np.ndarray:
    output = rgb.copy()
    colors = ((255, 120, 80), (80, 220, 120), (80, 150, 255), (220, 100, 255))
    for index, item in enumerate(trace.get("components", [])):
        mask = item["mask"]
        color = colors[index % len(colors)]
        _blend(output, mask, color, 0.38)
        ys, xs = np.where(mask)
        if len(xs):
            cv2.putText(output, f"P{item['pair_id']}C{item['component_label']}", (int(xs.min()), max(18, int(ys.min()) + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
    return _text_overlay(output, [f"Actual connected components before component filters: {trace.get('raw_component_count', 0)}"])


def _rejection_overlay(rgb: np.ndarray, trace: dict[str, Any]) -> np.ndarray:
    output = rgb.copy()
    for item in trace.get("components", []):
        retained = item["status"] == "retained"
        color = (80, 255, 80) if retained else (255, 70, 70)
        _blend(output, item["mask"], color, 0.42)
        ys, xs = np.where(item["mask"])
        if len(xs):
            reasons = item["record"].get("rejection_reasons", [])
            label = "RETAIN" if retained else "/".join(reasons) or item["status"]
            cv2.putText(output, f"P{item['pair_id']}C{item['component_label']} {label}"[:90], (int(xs.min()), max(18, int(ys.min()) + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)
    return _text_overlay(output, ["green=retained after component filters; red=rejected"])


def _metrics_image(shape: tuple[int, int], result: Any, trace: dict[str, Any]) -> np.ndarray:
    height, width = shape
    output = np.full((height, width, 3), 28, dtype=np.uint8)
    lines = [
        f"ROI: {None if result is None else result.roi} error={None if result is None else result.roi_error}",
        f"raw={trace.get('raw_component_count', 0)} retained={trace.get('retained_component_count', 0)} rejected={trace.get('rejected_component_count', 0)}",
    ]
    if result is not None:
        lines.append(f"final selection: {result.final_space_selection}")
        for component in trace.get("components", []):
            record = component["record"]
            lines.append(
                f"P{component['pair_id']}C{component['component_label']} {component['status']} area={record.get('area_px')} bbox={record.get('bbox_xyxy')} bottomW={record.get('book_bottom_side_width_px')} reasons={record.get('rejection_reasons', [])}"
            )
    y = 24
    for line in lines[:31]:
        cv2.putText(output, str(line)[:190], (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 235), 1, cv2.LINE_AA)
        y += 22
    return output


def _contact_sheet(images: list[tuple[str, np.ndarray]]) -> np.ndarray:
    cell_w, cell_h = 420, 236
    rows = 2
    columns = 3
    sheet = np.zeros((rows * (cell_h + 30), columns * cell_w, 3), dtype=np.uint8)
    for index, (label, image) in enumerate(images[:6]):
        row, column = divmod(index, columns)
        resized = cv2.resize(image, (cell_w, cell_h), interpolation=cv2.INTER_AREA)
        y0 = row * (cell_h + 30)
        x0 = column * cell_w
        sheet[y0 : y0 + cell_h, x0 : x0 + cell_w] = resized
        cv2.putText(sheet, label, (x0 + 8, y0 + cell_h + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    return sheet


def _reason_code(result: Any, summary: dict[str, Any], trace: dict[str, Any]) -> tuple[int | None, str, str]:
    if result is None:
        return 1, "PIPELINE_EXCEPTION", str(summary.get("failure_reason"))
    error = result.roi_error or ""
    if error:
        if "book_end" in error and "not_selected" in error:
            return 2, "BOOKEND_NOT_FOUND", error
        if "no_geometrically_valid_adjacent_spine" in error or "no_nonheld" in error:
            return 2, "ADJACENT_SPINE_NOT_FOUND", error
        if "corner_extraction_failed" in error:
            return 3, "SPINE_CORNER_EXTRACTION_FAILED", error
        if "not_in_contact_or_near" in error:
            return 3, "CONTACT_DISTANCE_TOO_LARGE", error
        if "ambiguous" in error:
            return 3, "CONTACT_AMBIGUOUS", error
        return 4, "ROI_INVALID", error
    if trace.get("raw_component_count", 0) == 0:
        return 5, "NO_SPACE_CANDIDATES", "no connected component was produced by any obstacle pair"
    if not result.spaces:
        return 5, "ALL_COMPONENTS_REJECTED", "all connected components failed component filters"
    if result.selected_space_id is None:
        return 6, "ALL_CANDIDATES_REJECTED", str(result.final_space_selection)
    if not summary.get("recognition_success"):
        return 6, "GEOMETRY_FAILURE", str(summary.get("failure_reason"))
    if summary.get("upper_reach_valid") is False:
        return 6, "UPPER_REACH_FAILED", str(summary.get("failure_reason"))
    if summary.get("plan_decision") == "no_storage_space":
        return 6, "PHYSICAL_WIDTH_FAILED", str(summary.get("failure_reason"))
    if summary.get("classification") in (None, "unsupported"):
        return 6, "CLASSIFICATION_FAILED", str(summary.get("failure_reason"))
    if not summary.get("plan_feasible"):
        return 6, "PLANNING_FAILED", str(summary.get("failure_reason"))
    if not summary.get("usable"):
        return 6, "VIEW_NOT_USABLE", str(summary.get("failure_reason"))
    return None, "SUCCESS", ""


def _stage_records(
    shot: Path,
    rgb: np.ndarray,
    depth: np.ndarray,
    spine: Any,
    ends: Any,
    held: set[int],
    result: Any,
    summary: dict[str, Any],
    trace: dict[str, Any],
    first_stage: int | None,
    reason_code: str,
    reason_detail: str,
) -> dict[str, Any]:
    def status(stage: int) -> str:
        if first_stage is None or stage < first_stage:
            return "SUCCESS"
        if stage == first_stage:
            return "FAILED"
        return "NOT_EXECUTED"

    shape_ok = rgb.shape[:2] == depth.shape == spine.masks.shape[1:] == ends.masks.shape[1:]
    roi = None if result is None else result.roi
    roi_pixels = int(np.count_nonzero(_roi_mask(rgb.shape[:2], roi)))
    obstacle_pixels = 0
    if result is not None:
        obstacle_union = np.zeros(rgb.shape[:2], bool)
        for obstacle in result.obstacles:
            obstacle_union |= obstacle["mask"]
        obstacle_pixels = int(np.count_nonzero(obstacle_union & _roi_mask(rgb.shape[:2], roi)))
    return {
        "first_failed_stage": first_stage,
        "reason_code": reason_code,
        "reason_detail": reason_detail,
        "stages": {
            "stage1_input_masks": {
                "status": "SUCCESS" if shape_ok else "FAILED",
                "rgb_exists": (shot / "input_rgb.npy").is_file(),
                "depth_exists": (shot / "depth_u16_raw.npy").is_file(),
                "spine_mask_exists": (shot / "book_spine_masks.npz").is_file(),
                "book_end_mask_exists": (shot / "book_end_masks.npz").is_file(),
                "rgb_shape": list(rgb.shape),
                "depth_shape": list(depth.shape),
                "spine_mask_shape": list(spine.masks.shape),
                "book_end_mask_shape": list(ends.masks.shape),
                "shape_consistent": shape_ok,
                "spine_count": int(spine.count),
                "book_end_count": int(ends.count),
                "held_book_spine_indices": sorted(held),
            },
            "stage2_bookend_adjacent_spine": {
                "status": status(2),
                "book_end_selection": None if result is None else result.book_end_selection,
                "left_book_end": None if result is None else result.left_book_end,
                "right_book_end": None if result is None else result.right_book_end,
                "left_contact_search": None if result is None else result.roi_determination.get("left_book_end_boundary"),
                "right_contact_search": None if result is None else result.roi_determination.get("right_book_end_boundary"),
            },
            "stage3_contact_corner": {
                "status": status(3),
                "left": None if result is None else result.roi_determination.get("left_book_end_boundary"),
                "right": None if result is None else result.roi_determination.get("right_book_end_boundary"),
                "roi_error": None if result is None else result.roi_error,
            },
            "stage4_roi": {
                "status": status(4),
                "roi_xyxy": roi,
                "roi_error": None if result is None else result.roi_error,
                "roi_pixel_count": roi_pixels,
                "fallback_used": bool(result is not None and result.roi_determination.get("single_book_end_crop")),
            },
            "stage5_candidates": {
                "status": status(5),
                "roi_pixel_count": roi_pixels,
                "obstacle_union_inside_roi_px": obstacle_pixels,
                "residual_pixel_count": None if result is None else int(np.count_nonzero(result.residual)),
                "raw_component_count": trace.get("raw_component_count", 0),
                "retained_component_count": trace.get("retained_component_count", 0),
                "rejected_component_count": trace.get("rejected_component_count", 0),
                "spaces": [] if result is None else result.spaces,
                "rejected_spaces": [] if result is None else result.rejected_spaces,
                "obstacle_pairs": [] if result is None else result.obstacle_pairs,
                "replay_exact_match": trace.get("replay_exact_match", False),
            },
            "stage6_candidate_evaluation": {
                "status": status(6),
                "final_space_selection": None if result is None else result.final_space_selection,
                "selected_space_id": None if result is None else result.selected_space_id,
                "recognition_success": summary.get("recognition_success"),
                "upper_reach_valid": summary.get("upper_reach_valid"),
                "physical_bottleneck_mm": summary.get("physical_bottleneck_mm"),
                "classification": summary.get("classification"),
                "plan_feasible": summary.get("plan_feasible"),
                "plan_decision": summary.get("plan_decision"),
                "usable": summary.get("usable"),
                "failure_reason": summary.get("failure_reason"),
            },
            "stage7_view_selection": {"status": "PENDING_SCENE_SELECTION"},
        },
    }


def _save_view_diagnostics(
    folder: Path,
    *,
    condition: str,
    rgb: np.ndarray,
    spine: Any,
    ends: Any,
    held: set[int],
    result: Any,
    trace: dict[str, Any],
    temp_view: Path,
    reason_code: str,
    reason_detail: str,
) -> dict[str, Any]:
    folder.mkdir(parents=True, exist_ok=True)
    if result is not None:
        book_spine = recognition.overlay_masks(rgb, spine.masks)
        book_end = recognition.draw_book_end_overlay(
            rgb, ends, result.left_book_end, result.right_book_end
        )
        all_candidates = recognition.draw_all_space_candidates(
            rgb, result.spaces, result.final_labels, result.roi
        )
        final_space = recognition.draw_selected_space(
            rgb, result.selected_space, result.final_labels, result.roi
        )
    else:
        book_spine = recognition.overlay_masks(rgb, spine.masks)
        book_end = recognition.overlay_masks(rgb, ends.masks)
        all_candidates = rgb.copy()
        final_space = rgb.copy()
    if result is None or result.selected_space_id is None:
        final_space = _text_overlay(
            final_space,
            ["NO FINAL SPACE", f"reason={reason_code}: {reason_detail}"],
            color=(255, 80, 80),
        )
    held_union = (
        np.any(spine.masks[sorted(held)], axis=0)
        if held
        else np.zeros(rgb.shape[:2], bool)
    )
    held_overlay = recognition.overlay_masks(rgb, held_union[None, ...])
    if condition == "without_HeldBook":
        held_overlay = _text_overlay(held_overlay, ["HELD BOOK: NOT APPLICABLE"])
    elif not held:
        held_overlay = _text_overlay(
            held_overlay, ["HELD BOOK: NONE DETECTED IN SAVED METADATA"], color=(255, 180, 80)
        )
    else:
        held_overlay = _text_overlay(held_overlay, [f"HELD BOOK SPINE INDICES: {sorted(held)}"])

    contact_overlay = _contact_overlay(rgb, result)
    corner_overlay = contact_overlay.copy()
    roi_boundary = _roi_boundary_overlay(rgb, result)
    roi_obstacle, overlap_metrics = _roi_obstacle_overlay(rgb, result, ends.masks)
    before_filter = _raw_candidate_overlay(rgb, trace)
    after_filter = all_candidates.copy()
    rejection = _rejection_overlay(rgb, trace)
    metrics = _metrics_image(rgb.shape[:2], result, trace)

    target_path = temp_view / "final_space_target_point.png"
    if target_path.is_file():
        final_target = _load(target_path)
    else:
        final_target = _text_overlay(
            final_space,
            [
                "TARGET POINT NOT AVAILABLE",
                "2D final space missing" if result is None or result.selected_space_id is None else "geometry/target stage did not produce an artifact",
            ],
            color=(255, 80, 80),
        )
    images = {
        "book_end_overlay.png": book_end,
        "book_spine_overlay.png": book_spine,
        "held_book_spine_overlay.png": held_overlay,
        "all_space_candidates_overlay.png": all_candidates,
        "final_space_overlay.png": final_space,
        "final_space_target_point.png": final_target,
        "bookend_spine_contact_overlay.png": contact_overlay,
        "spine_corner_candidates.png": corner_overlay,
        "roi_boundary_overlay.png": roi_boundary,
        "roi_obstacle_overlay.png": roi_obstacle,
        "space_candidates_before_filter.png": before_filter,
        "space_candidates_after_filter.png": after_filter,
        "space_candidate_rejection_overlay.png": rejection,
        "space_candidate_metrics.png": metrics,
    }
    for name, image in images.items():
        _save(folder / name, image)
    sheet = _contact_sheet(
        [
            ("1 SAM masks", phase1._blend_masks(rgb, spine.masks, ends.masks)),
            ("2 contact corners", contact_overlay),
            ("3 ROI / obstacles", roi_obstacle),
            ("4 raw components", before_filter),
            ("5 filter result", rejection),
            ("6 final space", final_space),
        ]
    )
    _save(folder / "diagnostic_contact_sheet.png", sheet)
    missing = [name for name in REQUIRED_IMAGE_NAMES if not (folder / name).is_file()]
    if missing:
        raise RuntimeError(f"diagnostic images missing: {folder}: {missing}")
    return overlap_metrics


def _contact_failure_row(
    condition: str,
    scene_id: int,
    view: str,
    result: Any,
) -> dict[str, Any] | None:
    if result is None or not result.roi_error or "contact:" not in result.roi_error:
        return None
    side_name = "left" if result.roi_error.startswith("left_contact:") else "right"
    item = result.roi_determination.get(f"{side_name}_book_end_boundary", {})
    selected = item.get("selected_spine", {})
    top = selected.get("top_corner", {})
    bottom = selected.get("bottom_corner", {})
    top_distance = top.get("distance_to_book_end_inner_boundary_px")
    bottom_distance = bottom.get("distance_to_book_end_inner_boundary_px")
    minimum = None
    threshold = None
    if top_distance is not None and bottom_distance is not None:
        minimum = min(float(top_distance), float(bottom_distance))
        threshold = float(
            top.get("near_threshold_px", bottom.get("near_threshold_px", 0.0))
        )
    long_side = selected.get("corner_extraction", {}).get("long_side_px")
    return {
        "condition": condition,
        "scene_id": scene_id,
        "view": view,
        "side": side_name,
        "roi_error": result.roi_error,
        "selected_spine_index": item.get("selected_spine_index", selected.get("index")),
        "top_point": top.get("point"),
        "bottom_point": bottom.get("point"),
        "top_distance_px": top_distance,
        "bottom_distance_px": bottom_distance,
        "minimum_distance_px": minimum,
        "near_threshold_px": threshold,
        "distance_minus_threshold_px": None if minimum is None or threshold is None else minimum - threshold,
        "spine_long_side_px": long_side,
        "minimum_distance_to_long_side_ratio": None if minimum is None or not long_side else minimum / float(long_side),
        "corner_distance_difference_px": item.get("corner_distance_difference_px"),
        "corner_ambiguity_threshold_px": item.get("corner_ambiguity_threshold_px"),
        "front_candidate_count": item.get("front_candidate_count"),
        "failure_category": (
            "CONTACT_DISTANCE_TOO_LARGE"
            if "not_in_contact_or_near" in result.roi_error
            else "CONTACT_AMBIGUOUS"
            if "ambiguous" in result.roi_error
            else "OTHER_CONTACT_FAILURE"
        ),
    }


def _candidate_rejection_rows(
    condition: str,
    scene_id: int,
    view: str,
    trace: dict[str, Any],
) -> list[dict[str, Any]]:
    rows = []
    for item in trace.get("components", []):
        record = item["record"]
        rows.append(
            {
                "condition": condition,
                "scene_id": scene_id,
                "view": view,
                "pair_id": item["pair_id"],
                "component_label": item["component_label"],
                "status": item["status"],
                "area_px": record.get("area_px"),
                "bbox_xyxy": record.get("bbox_xyxy"),
                "height_px": record.get("mask_height_px"),
                "width_px": record.get("mask_width_px"),
                "book_bottom_side_width_px": record.get("book_bottom_side_width_px"),
                "selection_eligible": record.get("selection_eligible"),
                "component_rejection_reasons": record.get("rejection_reasons", []),
                "final_selection_ineligibility_reasons": record.get("selection_ineligibility_reasons", []),
                "final_selection_rank": record.get("final_selection_rank"),
            }
        )
    return rows


def run(output: Path) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(output)
    if not PRIOR_ROOT.is_dir():
        raise FileNotFoundError(PRIOR_ROOT)
    output.mkdir(parents=True)
    official_before = previous._official_hashes()
    prior_before = _hash_tree(PRIOR_ROOT)
    normal_create_roi = recognition.create_roi
    normal_recognize = recognition.recognize_storage_space
    scenes = [
        (condition, int(scene.name.split("_")[1]), scene)
        for condition in CONDITIONS
        for scene in sorted((STORAGE_ROOT / condition).glob("scene_[0-9][0-9][0-9][0-9]"))
    ]
    view_rows: list[dict[str, Any]] = []
    scene_rows: list[dict[str, Any]] = []
    contact_rows: list[dict[str, Any]] = []
    rejection_rows: list[dict[str, Any]] = []
    overlap_rows: list[dict[str, Any]] = []
    no_selected_rows: list[dict[str, Any]] = []
    stage_json_paths: dict[tuple[str, int, str], Path] = {}
    candidate_objects: dict[tuple[str, int, str], Any] = {}
    view_stage_payloads: dict[tuple[str, int, str], dict[str, Any]] = {}

    for scene_number, (condition, scene_id, scene) in enumerate(scenes, 1):
        print(f"[DIAGNOSTICS {scene_number}/{len(scenes)}] {condition} scene_{scene_id:04d}", flush=True)
        metadata_path = scene / "scene_metadata.json"
        scene_metadata = _read_json(metadata_path) if metadata_path.is_file() else None
        candidates: dict[str, Any] = {}
        scene_view_rows: list[dict[str, Any]] = []
        with tempfile.TemporaryDirectory(prefix=f"spine-contact-diagnostics-{condition}-{scene_id:04d}-") as temporary:
            temp_root = Path(temporary)
            for view in VIEWS:
                shot = previous._shot(scene, view)
                if shot is None:
                    continue
                saved = _read_json(shot / "storage_recognition_metadata.json")
                held = base._held_indices(saved, condition)
                rgb = np.load(shot / "input_rgb.npy", allow_pickle=False)
                depth = np.load(shot / "depth_u16_raw.npy", allow_pickle=False)
                spine = recognition.load_npz(shot / "book_spine_masks.npz")
                ends = recognition.load_npz(shot / "book_end_masks.npz")
                with _capture_recognition_result() as captured:
                    with contact.validation_roi_mode(held):
                        candidate, candidate_summary, returned_result = base._evaluate_view(
                            condition=condition,
                            view=view,
                            shot=shot,
                            policy_name="B_spine_contact_roi_diagnostics",
                            policy_value=base.POLICIES["B"],
                            temp_root=temp_root,
                            scene_metadata=scene_metadata,
                        )
                if recognition.create_roi is not normal_create_roi:
                    raise RuntimeError("validation ROI context did not restore create_roi")
                if recognition.recognize_storage_space is not normal_recognize:
                    raise RuntimeError("recognition capture context did not restore function")
                result = captured[0] if captured else returned_result
                trace = (
                    _replay_candidate_trace(result, held)
                    if result is not None
                    else {"components": [], "raw_component_count": 0, "retained_component_count": 0, "rejected_component_count": 0, "replay_exact_match": False}
                )
                first_stage, reason_code, reason_detail = _reason_code(
                    result, candidate_summary, trace
                )
                stages = _stage_records(
                    shot,
                    rgb,
                    depth,
                    spine,
                    ends,
                    held,
                    result,
                    candidate_summary,
                    trace,
                    first_stage,
                    reason_code,
                    reason_detail,
                )
                prior_match = _compare_prior_view(
                    condition, scene_id, view, result, candidate_summary
                )
                view_folder = output / "scenes" / condition / f"scene_{scene_id:04d}" / view
                overlap = _save_view_diagnostics(
                    view_folder,
                    condition=condition,
                    rgb=rgb,
                    spine=spine,
                    ends=ends,
                    held=held,
                    result=result,
                    trace=trace,
                    temp_view=temp_root / view,
                    reason_code=reason_code,
                    reason_detail=reason_detail,
                )
                end_union = np.any(ends.masks, axis=0) if len(ends.masks) else np.zeros(rgb.shape[:2], bool)
                raw_union = np.zeros(rgb.shape[:2], bool)
                for component in trace.get("components", []):
                    raw_union |= component["mask"]
                accepted_union = np.zeros(rgb.shape[:2], bool) if result is None else result.final_labels > 0
                overlap.update(
                    {
                        "residual_bookend_overlap_px": 0 if result is None else int(np.count_nonzero(result.residual & end_union)),
                        "raw_component_bookend_overlap_px": int(np.count_nonzero(raw_union & end_union)),
                        "accepted_candidate_bookend_overlap_px": int(np.count_nonzero(accepted_union & end_union)),
                    }
                )
                stage_path = view_folder / "stage_diagnostics.json"
                payload = {
                    "condition": condition,
                    "scene_id": scene_id,
                    "view": view,
                    "source_shot": str(shot.relative_to(PROJECT_ROOT)),
                    **stages,
                    "bookend_overlap": overlap,
                    "prior_phase1_match": prior_match,
                    "stage7": None,
                    "image_files": list(REQUIRED_IMAGE_NAMES),
                }
                _write_json(stage_path, payload)
                key = (condition, scene_id, view)
                stage_json_paths[key] = stage_path
                view_stage_payloads[key] = payload
                candidate_objects[key] = candidate
                candidates[view] = candidate
                row = {
                    "condition": condition,
                    "scene_id": scene_id,
                    "view": view,
                    "first_failed_stage": first_stage,
                    "reason_code": reason_code,
                    "reason_detail": reason_detail,
                    "roi": None if result is None else result.roi,
                    "roi_error": None if result is None else result.roi_error,
                    "raw_component_count": trace.get("raw_component_count", 0),
                    "retained_candidate_count": trace.get("retained_component_count", 0),
                    "rejected_component_count": trace.get("rejected_component_count", 0),
                    "selected_space_id": None if result is None else result.selected_space_id,
                    "upper_reach_valid": candidate_summary.get("upper_reach_valid"),
                    "physical_bottleneck_mm": candidate_summary.get("physical_bottleneck_mm"),
                    "classification": candidate_summary.get("classification"),
                    "plan_decision": candidate_summary.get("plan_decision"),
                    "usable": candidate_summary.get("usable"),
                    "failure_reason": candidate_summary.get("failure_reason"),
                    "bookend_inside_roi_px": overlap["bookend_inside_roi_px"],
                    "bookend_not_obstacle_px": overlap["bookend_inside_roi_not_obstacle_px"],
                    "raw_component_bookend_overlap_px": overlap["raw_component_bookend_overlap_px"],
                    "accepted_candidate_bookend_overlap_px": overlap["accepted_candidate_bookend_overlap_px"],
                    "selected_space_bookend_overlap_px": overlap["selected_space_bookend_overlap_px"],
                    "prior_phase1_all_match": prior_match["all_match"],
                    "prior_phase1_comparison_status": prior_match["comparison_status"],
                    "diagnostic_dir": str(view_folder.relative_to(PROJECT_ROOT)),
                }
                view_rows.append(row)
                scene_view_rows.append(row)
                contact_row = _contact_failure_row(condition, scene_id, view, result)
                if contact_row:
                    contact_rows.append(contact_row)
                rejection_rows.extend(
                    _candidate_rejection_rows(condition, scene_id, view, trace)
                )
                if overlap["selected_space_bookend_overlap_px"] > 0:
                    overlap_rows.append(
                        {
                            "condition": condition,
                            "scene_id": scene_id,
                            "view": view,
                            **overlap,
                            "first_overlap_stage": (
                                "ROI_RESIDUAL"
                                if overlap["residual_bookend_overlap_px"] > 0
                                else "RAW_COMPONENT"
                                if overlap["raw_component_bookend_overlap_px"] > 0
                                else "ACCEPTED_CANDIDATE"
                            ),
                            "diagnostic_dir": str(view_folder.relative_to(PROJECT_ROOT)),
                        }
                    )

            first_two = [candidates[view] for view in ("view1", "view2") if view in candidates]
            selected, selection_reason = base._select(first_two)
            view3_required = selected is None
            if view3_required and "view3" in candidates:
                selected, selection_reason = base._select(first_two + [candidates["view3"]])
            selected_view = None if selected is None else selected.label
            view3_available = "view3" in candidates
            prior_scene = _prior_scene(condition, scene_id)
            scene_match = {
                "selected_view_match": prior_scene.get("new_selected_view") == selected_view,
                "view3_required_match": bool(prior_scene.get("new_view3_required")) == view3_required,
                "status_match": prior_scene.get("new_status") == ("success" if selected else "failure"),
            }
            scene_match["all_match"] = all(scene_match.values())
            for view in candidates:
                key = (condition, scene_id, view)
                payload = view_stage_payloads[key]
                view_candidate = candidate_objects[key]
                stage7 = {
                    "status": "SUCCESS" if selected_view else "FAILED",
                    "view1_usable": bool(candidates.get("view1") and candidates["view1"].usable),
                    "view1_failure_reason": None if candidates.get("view1") is None or candidates["view1"].usable else candidates["view1"].failure_reason,
                    "view2_usable": bool(candidates.get("view2") and candidates["view2"].usable),
                    "view2_failure_reason": None if candidates.get("view2") is None or candidates["view2"].usable else candidates["view2"].failure_reason,
                    "view3_available": view3_available,
                    "view3_required": view3_required,
                    "selected_view": selected_view,
                    "selection_reason": selection_reason,
                    "this_view_usable": bool(view_candidate.usable),
                    "missing_required_view3": bool(view3_required and not view3_available),
                }
                payload["stage7"] = stage7
                payload["stages"]["stage7_view_selection"] = stage7
                _write_json(stage_json_paths[key], payload)
            if selected_view is None:
                for view in ("view1", "view2"):
                    if view in candidates:
                        item = next(row for row in scene_view_rows if row["view"] == view)
                        no_selected_rows.append(
                            {
                                "condition": condition,
                                "scene_id": scene_id,
                                "view": view,
                                "first_failed_stage": item["first_failed_stage"],
                                "reason_code": item["reason_code"],
                                "reason_detail": item["reason_detail"],
                                "roi_generated": item["roi"] is not None,
                                "raw_component_count": item["raw_component_count"],
                                "retained_candidate_count": item["retained_candidate_count"],
                                "selected_space_id": item["selected_space_id"],
                                "usable": item["usable"],
                                "view3_available": view3_available,
                                "view3_required": view3_required,
                                "final_no_selected_reason": (
                                    "view1_and_view2_unusable_and_required_view3_missing"
                                    if not view3_available
                                    else selection_reason
                                ),
                                "diagnostic_dir": item["diagnostic_dir"],
                            }
                        )
            scene_row = {
                "condition": condition,
                "scene_id": scene_id,
                "view_count": len(candidates),
                "view1_reason_code": next((row["reason_code"] for row in scene_view_rows if row["view"] == "view1"), "MISSING_INPUT"),
                "view2_reason_code": next((row["reason_code"] for row in scene_view_rows if row["view"] == "view2"), "MISSING_INPUT"),
                "view3_available": view3_available,
                "view3_required": view3_required,
                "selected_view": selected_view,
                "selection_reason": selection_reason,
                "missing_required_view3": bool(view3_required and not view3_available),
                "prior_phase1_selected_view": prior_scene.get("new_selected_view"),
                "prior_phase1_view3_required": prior_scene.get("new_view3_required"),
                "prior_phase1_match": scene_match["all_match"],
                "failure_view_count": sum(row["reason_code"] != "SUCCESS" for row in scene_view_rows),
                "bookend_overlap_view_count": sum(int(row["selected_space_bookend_overlap_px"]) > 0 for row in scene_view_rows),
                "scene_dir": str((output / "scenes" / condition / f"scene_{scene_id:04d}").relative_to(PROJECT_ROOT)),
            }
            scene_rows.append(scene_row)
            _write_json(
                output / "scenes" / condition / f"scene_{scene_id:04d}" / "scene_diagnostics.json",
                {**scene_row, "views": scene_view_rows, "prior_phase1_comparison": scene_match},
            )
        _write_json(
            output / "progress.json",
            {
                "status": "running",
                "completed_scene_count": scene_number,
                "total_scene_count": len(scenes),
                "updated_at": datetime.now().astimezone().isoformat(),
            },
        )

    return _finalize(
        output,
        official_before,
        prior_before,
        view_rows,
        scene_rows,
        contact_rows,
        rejection_rows,
        overlap_rows,
        no_selected_rows,
        normal_create_roi,
        normal_recognize,
    )


def _finalize(
    output: Path,
    official_before: dict[str, str],
    prior_before: dict[str, str],
    view_rows: list[dict[str, Any]],
    scene_rows: list[dict[str, Any]],
    contact_rows: list[dict[str, Any]],
    rejection_rows: list[dict[str, Any]],
    overlap_rows: list[dict[str, Any]],
    no_selected_rows: list[dict[str, Any]],
    normal_create_roi: Any,
    normal_recognize: Any,
) -> dict[str, Any]:
    _write_csv(output / "failure_views.csv", [row for row in view_rows if row["reason_code"] != "SUCCESS"])
    _write_csv(output / "failure_cases.csv", [row for row in scene_rows if row["failure_view_count"] or not row["selected_view"]])
    _write_csv(output / "contact_failure_details.csv", contact_rows)
    _write_csv(output / "candidate_rejection_details.csv", rejection_rows)
    _write_csv(output / "no_selected_view_analysis.csv", no_selected_rows)
    _write_csv(output / "bookend_overlap_analysis.csv", overlap_rows)
    _write_csv(output / "view_diagnostics.csv", view_rows)
    _write_csv(output / "scene_diagnostics.csv", scene_rows)

    reason_counts: dict[tuple[str, str], int] = {}
    for row in view_rows:
        key = (str(row["condition"]), str(row["reason_code"]))
        reason_counts[key] = reason_counts.get(key, 0) + 1
    stage_rows = [
        {"condition": condition, "reason_code": reason, "view_count": count}
        for (condition, reason), count in sorted(reason_counts.items())
    ]
    _write_csv(output / "stage_failure_counts.csv", stage_rows)

    official_after = previous._official_hashes()
    prior_after = _hash_tree(PRIOR_ROOT)
    changed_official = sorted(
        key
        for key in set(official_before) | set(official_after)
        if official_before.get(key) != official_after.get(key)
    )
    changed_prior = sorted(
        key
        for key in set(prior_before) | set(prior_after)
        if prior_before.get(key) != prior_after.get(key)
    )
    prior_view_mismatches = [
        f"{row['condition']}:scene_{int(row['scene_id']):04d}/{row['view']}"
        for row in view_rows
        if not row["prior_phase1_all_match"]
    ]
    prior_scene_mismatches = [
        f"{row['condition']}:scene_{int(row['scene_id']):04d}"
        for row in scene_rows
        if not row["prior_phase1_match"]
    ]
    prior_intermediate_unavailable = [
        f"{row['condition']}:scene_{int(row['scene_id']):04d}/{row['view']}"
        for row in view_rows
        if row["prior_phase1_comparison_status"]
        != "fully_comparable"
    ]
    contact_categories: dict[str, int] = {}
    for row in contact_rows:
        key = str(row["failure_category"])
        contact_categories[key] = contact_categories.get(key, 0) + 1
    no_selected_scenes = [row for row in scene_rows if not row["selected_view"]]
    views_with_generated_candidates_but_not_usable = sum(
        int(row["retained_candidate_count"]) > 0 and not bool(row["usable"])
        for row in view_rows
    )
    roi_stage_stops = sum(row["reason_code"] in {"BOOKEND_NOT_FOUND", "ADJACENT_SPINE_NOT_FOUND", "SPINE_CORNER_EXTRACTION_FAILED", "CONTACT_DISTANCE_TOO_LARGE", "CONTACT_AMBIGUOUS", "ROI_INVALID"} for row in view_rows)
    downstream_stops = sum(row["reason_code"] in {"NO_SPACE_CANDIDATES", "ALL_COMPONENTS_REJECTED", "ALL_CANDIDATES_REJECTED", "GEOMETRY_FAILURE", "UPPER_REACH_FAILED", "PHYSICAL_WIDTH_FAILED", "CLASSIFICATION_FAILED", "PLANNING_FAILED", "VIEW_NOT_USABLE"} for row in view_rows)
    output_image_count = sum(
        1
        for condition in CONDITIONS
        for folder in (output / "scenes" / condition).glob("scene_[0-9][0-9][0-9][0-9]/view*")
        for name in REQUIRED_IMAGE_NAMES
        if (folder / name).is_file()
    )
    expected_image_count = len(view_rows) * len(REQUIRED_IMAGE_NAMES)
    summary = {
        "generated_at": datetime.now().astimezone().isoformat(),
        "phase": "diagnostics_only",
        "scene_count": len(scene_rows),
        "view_count": len(view_rows),
        "required_images_per_view": len(REQUIRED_IMAGE_NAMES),
        "diagnostic_image_count": output_image_count,
        "expected_diagnostic_image_count": expected_image_count,
        "all_required_images_present": output_image_count == expected_image_count,
        "view_reason_counts": {
            condition: {
                reason: sum(row["condition"] == condition and row["reason_code"] == reason for row in view_rows)
                for reason in sorted({str(item["reason_code"]) for item in view_rows})
            }
            for condition in CONDITIONS
        },
        "contact_failure_view_count": len(contact_rows),
        "contact_failure_categories": contact_categories,
        "no_selected_scene_count": len(no_selected_scenes),
        "no_selected_scenes": [f"{row['condition']}:scene_{int(row['scene_id']):04d}" for row in no_selected_scenes],
        "roi_stage_stop_view_count": roi_stage_stops,
        "downstream_stop_view_count": downstream_stops,
        "generated_candidates_but_not_usable_view_count": views_with_generated_candidates_but_not_usable,
        "bookend_overlap_view_count": len(overlap_rows),
        "bookend_overlap_scene_count": len({(row["condition"], row["scene_id"]) for row in overlap_rows}),
        "prior_phase1_view_mismatch_count": len(prior_view_mismatches),
        "prior_phase1_view_mismatches": prior_view_mismatches,
        "prior_phase1_scene_mismatch_count": len(prior_scene_mismatches),
        "prior_phase1_scene_mismatches": prior_scene_mismatches,
        "prior_phase1_intermediate_unavailable_count": len(prior_intermediate_unavailable),
        "prior_phase1_intermediate_unavailable": prior_intermediate_unavailable,
        "official_file_count": len(official_before),
        "official_changed_file_count": len(changed_official),
        "official_changed_files": changed_official,
        "prior_evaluation_file_count": len(prior_before),
        "prior_evaluation_changed_file_count": len(changed_prior),
        "prior_evaluation_changed_files": changed_prior,
        "normal_create_roi_restored": recognition.create_roi is normal_create_roi,
        "normal_recognize_restored": recognition.recognize_storage_space is normal_recognize,
        "candidate_replay_exact_match_for_all_recognized_views": all(
            row["reason_code"] == "PIPELINE_EXCEPTION"
            or _read_json(
                output / "scenes" / row["condition"] / f"scene_{int(row['scene_id']):04d}" / row["view"] / "stage_diagnostics.json"
            )["stages"]["stage5_candidates"]["replay_exact_match"]
            for row in view_rows
        ),
        "hardware_executed": False,
        "realsense_executed": False,
        "ros_executed": False,
        "xarm_executed": False,
        "dynamixel_executed": False,
        "live_sam3_executed": False,
        "algorithm_changed": False,
        "formal_replacement_executed": False,
    }
    _write_json(output / "summary.json", summary)
    _write_json(
        output / "provenance.json",
        {
            "code_sha256": {
                str(Path(__file__).relative_to(PROJECT_ROOT)): base._sha256(Path(__file__)),
                str(Path(contact.__file__).relative_to(PROJECT_ROOT)): base._sha256(Path(contact.__file__)),
                str((PROJECT_ROOT / "offline_100test_storage_space_sam3.py").relative_to(PROJECT_ROOT)): base._sha256(PROJECT_ROOT / "offline_100test_storage_space_sam3.py"),
                str((PROJECT_ROOT / "detection/pro_handbook/thesis/evaluate_occlusion_policy_b.py").relative_to(PROJECT_ROOT)): base._sha256(PROJECT_ROOT / "detection/pro_handbook/thesis/evaluate_occlusion_policy_b.py"),
            },
            "source_phase1": str(PRIOR_ROOT.relative_to(PROJECT_ROOT)),
            "official_hash_manifest_before": official_before,
            "official_hash_manifest_after": official_after,
            "prior_phase1_hash_manifest_before": prior_before,
            "prior_phase1_hash_manifest_after": prior_after,
        },
    )

    _write_reports(output, summary, view_rows, scene_rows, contact_rows, overlap_rows, no_selected_rows)
    _copy_comparison_examples(output, view_rows)
    _write_json(
        output / "progress.json",
        {
            "status": "completed",
            "completed_scene_count": len(scene_rows),
            "total_scene_count": len(scene_rows),
            "updated_at": datetime.now().astimezone().isoformat(),
        },
    )
    if changed_official or changed_prior:
        raise RuntimeError(
            f"protected files changed: official={changed_official}, prior={changed_prior}"
        )
    if prior_view_mismatches or prior_scene_mismatches:
        raise RuntimeError(
            f"diagnostics changed results: views={prior_view_mismatches}, scenes={prior_scene_mismatches}"
        )
    if output_image_count != expected_image_count:
        raise RuntimeError(
            f"missing diagnostic images: {output_image_count}/{expected_image_count}"
        )
    return summary


def _copy_comparison_examples(output: Path, view_rows: list[dict[str, Any]]) -> None:
    successful = [row for row in view_rows if row["reason_code"] == "SUCCESS"][:6]
    failed = [row for row in view_rows if row["reason_code"] != "SUCCESS"][:12]
    for group, rows in (("successful_cases", successful), ("failed_cases", failed)):
        folder = output / "comparisons" / group
        folder.mkdir(parents=True, exist_ok=True)
        for row in rows:
            source = PROJECT_ROOT / row["diagnostic_dir"] / "diagnostic_contact_sheet.png"
            name = f"{row['condition']}_scene_{int(row['scene_id']):04d}_{row['view']}.png"
            shutil.copy2(source, folder / name)


def _write_reports(
    output: Path,
    summary: dict[str, Any],
    view_rows: list[dict[str, Any]],
    scene_rows: list[dict[str, Any]],
    contact_rows: list[dict[str, Any]],
    overlap_rows: list[dict[str, Any]],
    no_selected_rows: list[dict[str, Any]],
) -> None:
    count_by_reason: dict[str, int] = {}
    for row in view_rows:
        reason = str(row["reason_code"])
        count_by_reason[reason] = count_by_reason.get(reason, 0) + 1
    report = [
        "# Spine-contact ROI failure diagnostics",
        "",
        f"- Scenes/views: {len(scene_rows)}/{len(view_rows)}",
        f"- Required diagnostic images: {summary['diagnostic_image_count']}/{summary['expected_diagnostic_image_count']}",
        f"- Prior phase-1 mismatches: views={summary['prior_phase1_view_mismatch_count']}, scenes={summary['prior_phase1_scene_mismatch_count']}",
        f"- Protected-file changes: official={summary['official_changed_file_count']}, prior evaluation={summary['prior_evaluation_changed_file_count']}",
        "- Hardware / live SAM3: not executed",
        "",
        "## First failed stage / reason",
        "",
        "| reason code | views |",
        "|---|---:|",
    ]
    for reason, count in sorted(count_by_reason.items()):
        report.append(f"| {reason} | {count} |")
    report += [
        "",
        "## Key results",
        "",
        f"- Contact failures: {len(contact_rows)} views; {summary['contact_failure_categories']}",
        f"- ROI/contact-stage stops: {summary['roi_stage_stop_view_count']} views",
        f"- Downstream stops: {summary['downstream_stop_view_count']} views",
        f"- Candidates generated but view not usable: {summary['generated_candidates_but_not_usable_view_count']} views",
        f"- No selected view: {summary['no_selected_scene_count']} scenes",
        f"- Bookend overlap: {summary['bookend_overlap_view_count']} views / {summary['bookend_overlap_scene_count']} scenes",
        "",
        "## Interpretation",
        "",
        "- The candidate-before-filter images use connected-component labels captured from a replay of the unchanged production extractor. Replay spaces, rejected spaces, labels, pairs, held-band masks, and final selection must exactly match the real evaluation.",
        "- A downstream `NOT_EXECUTED` status is not counted as an independent failure. `first_failed_stage` identifies the root stage.",
        "- Bookend masks remain absent from the actual obstacle union. Yellow pixels in roi_obstacle_overlay.png are Bookend pixels inside the ROI that the existing candidate generator treats as free residual unless covered by a spine.",
        "",
    ]
    (output / "report.md").write_text("\n".join(report), encoding="utf-8")

    failure = [
        "# Failure summary",
        "",
        "## Contact failures",
        "",
        f"All {len(contact_rows)} contact failures are listed in contact_failure_details.csv.",
        "",
        "## No selected view",
        "",
    ]
    for scene in [row for row in scene_rows if not row["selected_view"]]:
        items = [row for row in no_selected_rows if row["condition"] == scene["condition"] and row["scene_id"] == scene["scene_id"]]
        failure.append(
            f"- {scene['condition']}/scene_{int(scene['scene_id']):04d}: "
            + "; ".join(f"{item['view']}={item['reason_code']} (stage {item['first_failed_stage']})" for item in items)
            + "; required view3 is missing"
        )
    failure += ["", "## Bookend overlap", ""]
    for row in overlap_rows:
        failure.append(
            f"- {row['condition']}/scene_{int(row['scene_id']):04d}/{row['view']}: ROI residual={row['residual_bookend_overlap_px']} px, raw={row['raw_component_bookend_overlap_px']} px, accepted={row['accepted_candidate_bookend_overlap_px']} px, selected={row['selected_space_bookend_overlap_px']} px"
        )
    (output / "failure_summary.md").write_text("\n".join(failure) + "\n", encoding="utf-8")

    manual = [
        "# Manual review",
        "",
        "Open `diagnostic_contact_sheet.png` first, then the linked stage image and `stage_diagnostics.json`.",
        "",
        "## No selected view (highest priority)",
        "",
    ]
    for scene in [row for row in scene_rows if not row["selected_view"]]:
        manual.append(f"### {scene['condition']}/scene_{int(scene['scene_id']):04d}")
        manual.append("")
        for view in ("view1", "view2"):
            item = next((row for row in view_rows if row["condition"] == scene["condition"] and row["scene_id"] == scene["scene_id"] and row["view"] == view), None)
            if item is None:
                continue
            relative = Path("scenes") / item["condition"] / f"scene_{int(item['scene_id']):04d}" / view
            manual.append(
                f"- {view}: first stage={item['first_failed_stage']}, reason={item['reason_code']}; raw/retained/final={item['raw_component_count']}/{item['retained_candidate_count']}/{item['selected_space_id']}; usable={item['usable']}; [sheet]({relative / 'diagnostic_contact_sheet.png'}), [JSON]({relative / 'stage_diagnostics.json'})"
            )
        manual.append("")
    manual += ["## Contact/ROI failures", ""]
    for row in view_rows:
        if row["reason_code"] not in {"CONTACT_DISTANCE_TOO_LARGE", "CONTACT_AMBIGUOUS", "ADJACENT_SPINE_NOT_FOUND", "ROI_INVALID"}:
            continue
        relative = Path("scenes") / row["condition"] / f"scene_{int(row['scene_id']):04d}" / row["view"]
        manual.append(f"- {row['condition']}/scene_{int(row['scene_id']):04d}/{row['view']}: {row['reason_code']}; [contact]({relative / 'bookend_spine_contact_overlay.png'}), [JSON]({relative / 'stage_diagnostics.json'})")
    manual += ["", "## Bookend overlap", ""]
    for row in overlap_rows:
        relative = Path("scenes") / row["condition"] / f"scene_{int(row['scene_id']):04d}" / row["view"]
        manual.append(f"- {row['condition']}/scene_{int(row['scene_id']):04d}/{row['view']}: selected overlap={row['selected_space_bookend_overlap_px']} px; [obstacles]({relative / 'roi_obstacle_overlay.png'}), [rejections]({relative / 'space_candidate_rejection_overlay.png'})")
    (output / "manual_review.md").write_text("\n".join(manual) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    summary = run(args.output_dir.resolve())
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
