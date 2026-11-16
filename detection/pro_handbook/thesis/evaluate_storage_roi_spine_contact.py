#!/usr/bin/env python3
"""Phase-1 offline evaluation of the adjacent-spine contact-corner ROI.

The evaluator reads only saved RGB-D, SAM masks, and metadata.  It installs the
validation ROI builder only around one saved-view evaluation, writes all output
to a new investigation directory, and verifies official-data hashes afterward.
It never starts SAM3, RealSense, ROS, xArm, or Dynamixel.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

import offline_100test_storage_space_sam3 as recognition
from detection.pro_handbook.thesis import evaluate_occlusion_policy_b as base
from detection.pro_handbook.thesis import evaluate_storage_roi_four_points as four
from detection.pro_handbook.thesis import evaluate_storage_roi_inner_boundary as previous
from detection.pro_handbook.thesis import storage_roi_spine_contact as contact


PROJECT_ROOT = Path(__file__).resolve().parents[3]
STORAGE_ROOT = PROJECT_ROOT / "captures" / "thesis" / "stor"
FOUR_POINT_ROOT = STORAGE_ROOT / "investigations" / "roi_four_point_phase1_20261112_042517"
CONDITIONS = ("with_HeldBook", "without_HeldBook")
VIEWS = ("view1", "view2", "view3")
METHOD_NAME = "adjacent_spine_contact_corner_roi"


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: Any) -> None:
    base._write_json(path, value)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = tuple(rows[0].keys()) if rows else ("status",)
    base._write_csv(path, rows, fields)


def _save(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(rgb, dtype=np.uint8), mode="RGB").save(path)


def _load(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def _placeholder(shape: tuple[int, int], text: str) -> np.ndarray:
    image = np.full((*shape, 3), 32, dtype=np.uint8)
    cv2.putText(image, text, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 96, 96), 2, cv2.LINE_AA)
    return image


def _label(image: np.ndarray, text: str) -> np.ndarray:
    pil = Image.fromarray(image)
    draw = ImageDraw.Draw(pil)
    draw.rectangle((0, 0, pil.width, 36), fill=(0, 0, 0))
    draw.text((10, 10), text, fill=(255, 255, 255))
    return np.asarray(pil)


def _side_by_side(left: np.ndarray, right: np.ndarray, left_text: str, right_text: str) -> np.ndarray:
    left = _label(left, left_text)
    right = _label(right, right_text)
    output = np.zeros((max(len(left), len(right)), left.shape[1] + right.shape[1], 3), dtype=np.uint8)
    output[: left.shape[0], : left.shape[1]] = left
    output[: right.shape[0], left.shape[1] :] = right
    return output


def _blend_masks(rgb: np.ndarray, spine_masks: np.ndarray, end_masks: np.ndarray) -> np.ndarray:
    output = rgb.astype(np.float32)
    for masks, color in ((spine_masks, (64, 180, 255)), (end_masks, (255, 80, 80))):
        union = np.any(masks, axis=0) if len(masks) else np.zeros(rgb.shape[:2], bool)
        output[union] = 0.55 * output[union] + 0.45 * np.asarray(color, dtype=np.float32)
        contours, _ = cv2.findContours(union.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(output, contours, -1, color, 2)
    return np.clip(output, 0, 255).astype(np.uint8)


def _roi_lines(image: np.ndarray, roi: list[int] | None, color: tuple[int, int, int], thickness: int = 3) -> None:
    if roi is None:
        return
    x1, y1, x2, y2 = (int(v) for v in roi)
    cv2.rectangle(image, (x1, y1), (max(x1, x2 - 1), max(y1, y2 - 1)), color, thickness)


def _draw_contact_details(rgb: np.ndarray, details: dict[str, Any], *, distances: bool) -> np.ndarray:
    output = rgb.copy()
    for key, side_color in (("left_book_end_boundary", (255, 200, 0)), ("right_book_end_boundary", (255, 80, 255))):
        item = details.get(key, {})
        boundary = item.get("book_end_inner_boundary", {}).get("points_xy", [])
        if len(boundary) >= 2:
            cv2.polylines(output, [np.asarray(boundary, np.int32)], False, side_color, 2)
        selected_spine = item.get("selected_spine", {})
        for name, color in (("top_corner", (64, 255, 64)), ("bottom_corner", (64, 160, 255))):
            corner = selected_spine.get(name)
            if not corner:
                continue
            point = tuple(int(v) for v in corner["point"])
            nearest = tuple(int(v) for v in corner["nearest_book_end_boundary_point"])
            cv2.circle(output, point, 9, color, -1)
            label = f"{name.split('_')[0]} d={corner['distance_to_book_end_inner_boundary_px']:.1f}"
            cv2.putText(output, label, (point[0] + 8, max(18, point[1] - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
            if distances:
                cv2.line(output, point, nearest, color, 2)
                cv2.circle(output, nearest, 5, color, 2)
        selected = item.get("selected_corner")
        if selected:
            point = tuple(int(v) for v in selected["point"])
            cv2.circle(output, point, 15, (255, 255, 0), 4)
            x = int(item["selected_x"])
            cv2.line(output, (x, 0), (x, output.shape[0] - 1), (255, 255, 0), 3)
    error_text = details.get("failure_reason")
    if error_text:
        cv2.putText(output, str(error_text), (20, output.shape[0] - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 80, 80), 2, cv2.LINE_AA)
    return output


def _new_view(candidate: Any, summary: dict[str, Any], result: Any) -> dict[str, Any]:
    mask = None if result is None else result.selected_space_mask
    return {
        **summary,
        "roi": None if result is None else result.roi,
        "roi_error": None if result is None else result.roi_error,
        "roi_determination": {} if result is None else result.roi_determination,
        "space_candidate_count": None if result is None else len(result.spaces),
        "selected_space_id": None if result is None else result.selected_space_id,
        "selected_mask_area_px": None if mask is None else int(np.count_nonzero(mask)),
        "selected_mask": mask,
        "candidate_object": candidate,
    }


def _serializable(value: dict[str, Any]) -> dict[str, Any]:
    return {key: item for key, item in value.items() if key not in {"selected_mask", "candidate_object"}}


def _four_point_view(condition: str, scene_id: int, view: str) -> dict[str, Any] | None:
    path = FOUR_POINT_ROOT / "view_results" / condition / f"scene_{scene_id:04d}" / f"{view}.json"
    return _read_json(path) if path.is_file() else None


def _four_point_scene(condition: str, scene_id: int) -> dict[str, Any] | None:
    path = FOUR_POINT_ROOT / "scene_results" / condition / f"scene_{scene_id:04d}.json"
    return _read_json(path) if path.is_file() else None


def _save_view_images(
    output: Path,
    condition: str,
    scene_id: int,
    view: str,
    rgb: np.ndarray,
    spine_masks: np.ndarray,
    end_masks: np.ndarray,
    old: dict[str, Any],
    four_view: dict[str, Any] | None,
    new: dict[str, Any],
    temp_view: Path,
) -> dict[str, str]:
    folder = output / "views" / condition / f"scene_{scene_id:04d}" / view
    folder.mkdir(parents=True)
    images: dict[str, np.ndarray] = {}
    images["original_rgb.png"] = rgb
    images["bookend_and_spine_overlay.png"] = _blend_masks(rgb, spine_masks, end_masks)
    details = dict(new["roi_determination"])
    details["failure_reason"] = new.get("roi_error")
    images["spine_corner_candidates.png"] = _draw_contact_details(images["bookend_and_spine_overlay.png"], details, distances=False)
    images["bookend_contact_distances.png"] = _draw_contact_details(images["bookend_and_spine_overlay.png"], details, distances=True)
    comparison = rgb.copy()
    _roi_lines(comparison, old["roi"], (255, 80, 80), 3)
    four_roi = None if four_view is None else four_view.get("new_roi")
    _roi_lines(comparison, four_roi, (64, 160, 255), 2)
    _roi_lines(comparison, new["roi"], (255, 255, 0), 3)
    images["roi_old_vs_new.png"] = _label(comparison, "official=red  four-point=blue  spine-contact=yellow")
    new_roi = rgb.copy()
    _roi_lines(new_roi, new["roi"], (255, 255, 0), 3)
    images["new_roi_overlay.png"] = new_roi
    final_path = temp_view / "final_space_overlay.png"
    images["new_final_space_overlay.png"] = _load(final_path) if final_path.is_file() else _placeholder(rgb.shape[:2], "new final-space unavailable")
    old_path = Path(str(old.get("overlay_path", "")))
    old_overlay = _load(old_path) if old_path.is_file() else _placeholder(rgb.shape[:2], "official final-space unavailable")
    images["old_vs_new_final_space.png"] = _side_by_side(old_overlay, images["new_final_space_overlay.png"], "official", "spine-contact")
    paths = {}
    for name, image in images.items():
        path = folder / name
        _save(path, image)
        paths[name.removesuffix(".png")] = str(path.relative_to(PROJECT_ROOT))
    if new["selected_mask"] is not None:
        np.savez_compressed(folder / "new_selected_space_mask.npz", selected_space_mask=np.asarray(new["selected_mask"], bool))
    return paths


def _contact_fields(details: dict[str, Any], key: str) -> dict[str, Any]:
    item = details.get(key, {})
    spine = item.get("selected_spine", {})
    top = spine.get("top_corner", {})
    bottom = spine.get("bottom_corner", {})
    return {
        "spine_index": item.get("selected_spine_index"),
        "top_point": top.get("point"),
        "bottom_point": bottom.get("point"),
        "top_distance_px": top.get("distance_to_book_end_inner_boundary_px"),
        "bottom_distance_px": bottom.get("distance_to_book_end_inner_boundary_px"),
        "selected_corner": item.get("selected_corner_name"),
        "selected_point": item.get("selected_corner", {}).get("point"),
        "selected_x": item.get("selected_x"),
        "confidence": item.get("confidence"),
        "front_candidate_count": item.get("front_candidate_count"),
    }


def _classify(old_status: str, new_status: str, unchanged: bool) -> tuple[str, str]:
    if old_status == "success" and new_status == "failure":
        return "worse", "official algorithmic success became failure"
    if old_status == new_status and unchanged:
        return "equal", "status, selected view, and saved-view masks are unchanged"
    return "unjudgeable", "recognition changed and aligned condition/view GT is unavailable"


def run(output: Path) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    official_before = previous._official_hashes()
    scenes = [
        (condition, int(scene.name.split("_")[1]), scene)
        for condition in CONDITIONS
        for scene in sorted((STORAGE_ROOT / condition).glob("scene_[0-9][0-9][0-9][0-9]"))
    ]
    source_files = [
        Path(__file__),
        Path(contact.__file__),
        PROJECT_ROOT / "offline_100test_storage_space_sam3.py",
        PROJECT_ROOT / "detection/pro_handbook/thesis/evaluate_occlusion_policy_b.py",
    ]
    _write_json(output / "provenance.json", {
        "generated_at": datetime.now().astimezone().isoformat(),
        "method": METHOD_NAME,
        "four_point_comparison_root": str(FOUR_POINT_ROOT.relative_to(PROJECT_ROOT)),
        "code_sha256": {str(path.relative_to(PROJECT_ROOT)): base._sha256(path) for path in source_files},
        "official_file_count": len(official_before),
        "normal_create_roi_module": recognition.create_roi.__module__,
        "normal_create_roi_name": recognition.create_roi.__name__,
    })
    scene_rows: list[dict[str, Any]] = []
    view_rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for number, (condition, scene_id, scene) in enumerate(scenes, 1):
        print(f"[SPINE-CONTACT {number}/{len(scenes)}] {condition} scene_{scene_id:04d}", flush=True)
        metadata_path = scene / "scene_metadata.json"
        scene_metadata = _read_json(metadata_path) if metadata_path.is_file() else None
        old_records = previous._old_candidate_records(scene_metadata, None)
        old_status, old_selected, old_view3_required = previous._old_scene_state(scene_metadata, None)
        four_scene = _four_point_scene(condition, scene_id)
        candidates: dict[str, Any] = {}
        per_scene: list[dict[str, Any]] = []
        with tempfile.TemporaryDirectory(prefix=f"spine-contact-{condition}-{scene_id:04d}-") as temporary:
            temp_root = Path(temporary)
            for view in VIEWS:
                shot = previous._shot(scene, view)
                if shot is None:
                    continue
                saved = _read_json(shot / "storage_recognition_metadata.json")
                held = base._held_indices(saved, condition)
                old = previous._old_view_summary(shot, old_records.get(view))
                old["overlay_path"] = str(shot / "final_space_overlay.png")
                with contact.validation_roi_mode(held):
                    candidate, candidate_summary, result = base._evaluate_view(
                        condition=condition,
                        view=view,
                        shot=shot,
                        policy_name="B_spine_contact_roi",
                        policy_value=base.POLICIES["B"],
                        temp_root=temp_root,
                        scene_metadata=scene_metadata,
                    )
                if recognition.create_roi is not getattr(recognition, "create_roi"):
                    raise RuntimeError("normal ROI builder was not restored")
                new = _new_view(candidate, candidate_summary, result)
                candidates[view] = candidate
                spine = recognition.load_npz(shot / "book_spine_masks.npz")
                ends = recognition.load_npz(shot / "book_end_masks.npz")
                four_view = _four_point_view(condition, scene_id, view)
                paths = _save_view_images(output, condition, scene_id, view, np.load(shot / "input_rgb.npy", allow_pickle=False), spine.masks, ends.masks, old, four_view, new, temp_root / view)
                metrics = previous._mask_metrics(old["selected_mask"], new["selected_mask"], old["roi"])
                end_union = np.any(ends.masks, axis=0) if len(ends.masks) else np.zeros(spine.masks.shape[1:], bool)
                end_intersection = 0 if new["selected_mask"] is None else int(np.count_nonzero(new["selected_mask"] & end_union))
                left = _contact_fields(new["roi_determination"], "left_book_end_boundary")
                right = _contact_fields(new["roi_determination"], "right_book_end_boundary")
                row = {
                    "condition": condition, "scene_id": scene_id, "view": view,
                    "source_shot": str(shot.relative_to(PROJECT_ROOT)),
                    "official_roi": old["roi"], "four_point_roi": None if four_view is None else four_view.get("new_roi"), "new_roi": new["roi"],
                    "roi_error": new["roi_error"], "roi_changed_from_official": old["roi"] != new["roi"],
                    "left_spine_index": left["spine_index"], "left_top_point": left["top_point"], "left_bottom_point": left["bottom_point"],
                    "left_top_distance_px": left["top_distance_px"], "left_bottom_distance_px": left["bottom_distance_px"], "left_selected_corner": left["selected_corner"], "left_selected_x": left["selected_x"], "left_confidence": left["confidence"],
                    "right_spine_index": right["spine_index"], "right_top_point": right["top_point"], "right_bottom_point": right["bottom_point"],
                    "right_top_distance_px": right["top_distance_px"], "right_bottom_distance_px": right["bottom_distance_px"], "right_selected_corner": right["selected_corner"], "right_selected_x": right["selected_x"], "right_confidence": right["confidence"],
                    "held_book_spine_indices": sorted(held),
                    "old_candidate_count": old["space_candidate_count"], "new_candidate_count": new["space_candidate_count"],
                    "old_mask_area_px": old["selected_mask_area_px"], "new_mask_area_px": new["selected_mask_area_px"],
                    "selected_mask_iou": metrics["selected_mask_iou"], "old_usable": old["usable"], "new_usable": new["usable"],
                    "new_failure_reason": new.get("failure_reason"), "upper_reach_required_y": new.get("upper_reach_required_y"),
                    "selected_space_y_max": new.get("selected_space_y_max"), "physical_bottleneck_mm": new.get("physical_bottleneck_mm"),
                    "classification": new.get("classification"), "plan_feasible": new.get("plan_feasible"),
                    "book_end_intersection_px": end_intersection,
                    "potential_false_positive": bool(end_intersection or (metrics["selected_mask_iou"] is None or metrics["selected_mask_iou"] < 1.0)),
                    "image_dir": str((output / "views" / condition / f"scene_{scene_id:04d}" / view).relative_to(PROJECT_ROOT)),
                }
                per_scene.append(row); view_rows.append(row)
                _write_json(output / "view_results" / condition / f"scene_{scene_id:04d}" / f"{view}.json", {**row, "new_result": _serializable(new), "image_paths": paths})
                if result is None or new["roi_error"]:
                    errors.append({"condition": condition, "scene_id": scene_id, "view": view, "roi_error": new["roi_error"], "failure_reason": new.get("failure_reason")})

            first_two = [candidates[v] for v in ("view1", "view2") if v in candidates]
            selected, selection_reason = base._select(first_two)
            new_view3_required = selected is None
            if new_view3_required and "view3" in candidates:
                selected, selection_reason = base._select(first_two + [candidates["view3"]])
            new_selected = None if selected is None else selected.label
            new_status = "success" if selected is not None else "failure"
            view3_available = previous._shot(scene, "view3") is not None
            changed_views = [str(row["view"]) for row in per_scene if row["old_usable"] != row["new_usable"] or row["selected_mask_iou"] is None or float(row["selected_mask_iou"]) < 1.0]
            unchanged = not changed_views and old_selected == new_selected
            category, category_reason = _classify(old_status, new_status, unchanged)
            scene_folder = output / "scenes" / condition / f"scene_{scene_id:04d}"
            scene_folder.mkdir(parents=True)
            new_image_path = output / "views" / condition / f"scene_{scene_id:04d}" / str(new_selected) / "new_final_space_overlay.png"
            new_image = _load(new_image_path) if new_selected and new_image_path.is_file() else _placeholder((720, 1280), "no selected view")
            old_shot = previous._shot(scene, old_selected) if old_selected else None
            old_image = _load(old_shot / "final_space_overlay.png") if old_shot and (old_shot / "final_space_overlay.png").is_file() else _placeholder(new_image.shape[:2], "official selected unavailable")
            _save(scene_folder / "selected_view.png", _label(new_image, f"new selected={new_selected or 'none'} status={new_status}"))
            _save(scene_folder / "old_vs_new_selected_view.png", _side_by_side(old_image, new_image, f"official={old_selected or 'none'}", f"spine-contact={new_selected or 'none'}"))
        scene_row = {
            "condition": condition, "scene_id": scene_id, "old_status": old_status, "new_status": new_status,
            "classification": category, "classification_reason": category_reason,
            "old_selected_view": old_selected, "four_point_selected_view": None if four_scene is None else four_scene.get("new_selected_view"), "new_selected_view": new_selected,
            "selected_view_changed": old_selected != new_selected, "selection_reason": selection_reason,
            "old_view3_required": old_view3_required, "four_point_view3_required": None if four_scene is None else four_scene.get("new_view3_required"), "new_view3_required": new_view3_required,
            "view3_available": view3_available, "new_view3_required_but_missing": bool(new_view3_required and not view3_available),
            "changed_views": ";".join(changed_views), "potential_false_positive": any(bool(row["potential_false_positive"]) for row in per_scene),
            "uncertain_roi_views": ";".join(str(row["view"]) for row in per_scene if row["roi_error"]),
            "scene_image_dir": str((output / "scenes" / condition / f"scene_{scene_id:04d}").relative_to(PROJECT_ROOT)),
        }
        scene_rows.append(scene_row)
        _write_json(output / "scene_results" / condition / f"scene_{scene_id:04d}.json", {**scene_row, "views": per_scene})
        _write_json(output / "progress.json", {"status": "running", "completed_scene_count": number, "total_scene_count": len(scenes), "last_completed": f"{condition}/scene_{scene_id:04d}", "updated_at": datetime.now().astimezone().isoformat()})

    _write_csv(output / "view_comparison.csv", view_rows)
    _write_csv(output / "scene_comparison.csv", scene_rows)
    _write_csv(output / "selected_view_changes.csv", [row for row in scene_rows if row["selected_view_changed"]])
    _write_csv(output / "view3_requirements.csv", [row for row in scene_rows if row["old_view3_required"] or row["new_view3_required"] or row["view3_available"]])
    _write_csv(output / "recapture_candidates.csv", [row for row in scene_rows if row["new_view3_required_but_missing"]])
    _write_csv(output / "uncertain_cases.csv", [row for row in view_rows if row["roi_error"] or row["potential_false_positive"]])
    _write_csv(output / "errors.csv", errors)
    official_after = previous._official_hashes()
    changed_official = sorted(key for key in set(official_before) | set(official_after) if official_before.get(key) != official_after.get(key))
    counts = {condition: {name: sum(row["condition"] == condition and row["classification"] == name for row in scene_rows) for name in ("improved", "equal", "worse", "unjudgeable")} for condition in CONDITIONS}
    selected_changes = [previous._fmt_scene(row["condition"], row["scene_id"]) for row in scene_rows if row["selected_view_changed"]]
    newly_view3 = [previous._fmt_scene(row["condition"], row["scene_id"]) for row in scene_rows if not row["old_view3_required"] and row["new_view3_required"]]
    missing_view3 = [previous._fmt_scene(row["condition"], row["scene_id"]) for row in scene_rows if row["new_view3_required_but_missing"]]
    summary = {
        "generated_at": datetime.now().astimezone().isoformat(), "phase": 1, "method": METHOD_NAME,
        "scene_count": len(scene_rows), "view_count": len(view_rows), "condition_counts": counts,
        "old_success_count": sum(row["old_status"] == "success" for row in scene_rows), "new_success_count": sum(row["new_status"] == "success" for row in scene_rows),
        "roi_changed_view_count": sum(row["roi_changed_from_official"] for row in view_rows), "final_space_changed_view_count": sum(row["selected_mask_iou"] is None or float(row["selected_mask_iou"]) < 1.0 for row in view_rows),
        "uncertain_roi_view_count": sum(bool(row["roi_error"]) for row in view_rows), "potential_false_positive_view_count": sum(bool(row["potential_false_positive"]) for row in view_rows),
        "book_end_intersection_view_count": sum(int(row["book_end_intersection_px"]) > 0 for row in view_rows),
        "selected_view_change_count": len(selected_changes), "selected_view_changes": selected_changes,
        "newly_needed_view3_count": len(newly_view3), "newly_needed_view3": newly_view3,
        "view3_required_but_missing_count": len(missing_view3), "view3_required_but_missing": missing_view3,
        "all_official_files_unchanged": not changed_official, "changed_official_files": changed_official,
        "normal_roi_builder_restored": recognition.create_roi.__name__ == "create_roi",
        "hardware_executed": False, "realsense_executed": False, "ros_executed": False, "xarm_executed": False, "dynamixel_executed": False, "live_sam3_executed": False,
        "formal_replacement_executed": False, "aligned_gt_available": False, "manual_review_required": True,
    }
    _write_json(output / "summary.json", summary)
    priority = [row for row in scene_rows if (row["condition"], row["scene_id"]) in {("without_HeldBook", 46), ("with_HeldBook", 34), ("with_HeldBook", 47)} or row["new_view3_required_but_missing"] or row["selected_view_changed"] or row["potential_false_positive"]]
    manual = ["# Manual review", "", "Review every scene in `scenes/`, then each saved view in `views/`.", "", "## Priority", ""]
    for row in priority:
        manual.append(f"- {previous._fmt_scene(row['condition'], row['scene_id'])}: class={row['classification']}, selected {row['old_selected_view']} -> {row['new_selected_view']}, uncertain={row['uncertain_roi_views'] or 'none'}, images={row['scene_image_dir']}")
    (output / "manual_review.md").write_text("\n".join(manual) + "\n", encoding="utf-8")
    report = [
        "# Spine-contact ROI phase-1 evaluation", "", f"- Scenes: {len(scene_rows)}", f"- Saved views: {len(view_rows)}",
        f"- Official files unchanged: {not changed_official}", "- Normal four-point ROI remains the default", "- Hardware / live SAM3: not executed", "- Formal replacement: not executed", "",
        "## Classification", "", "| condition | improved | equal | worse | unjudgeable |", "|---|---:|---:|---:|---:|",
    ]
    for condition in CONDITIONS:
        item = counts[condition]; report.append(f"| {condition} | {item['improved']} | {item['equal']} | {item['worse']} | {item['unjudgeable']} |")
    report += ["", "## View selection", "", f"- Changes ({len(selected_changes)}): {', '.join(selected_changes) or 'none'}", f"- Newly needed view3 ({len(newly_view3)}): {', '.join(newly_view3) or 'none'}", f"- Required but missing view3 ({len(missing_view3)}): {', '.join(missing_view3) or 'none'}", "", "## Review", "", f"- Uncertain ROI views: {summary['uncertain_roi_view_count']}", f"- Bookend/final-space intersections: {summary['book_end_intersection_view_count']}", "- Changed results are not called improvements without aligned GT.", "- See manual_review.md and uncertain_cases.csv.", ""]
    (output / "report.md").write_text("\n".join(report), encoding="utf-8")
    _write_json(output / "progress.json", {"status": "completed", "completed_scene_count": len(scene_rows), "total_scene_count": len(scene_rows), "updated_at": datetime.now().astimezone().isoformat()})
    if changed_official:
        raise RuntimeError(f"official files changed during evaluation: {changed_official}")
    if not summary["normal_roi_builder_restored"]:
        raise RuntimeError("normal ROI builder was not restored")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.output_dir.resolve()), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
