#!/usr/bin/env python3
"""Phase-1 saved-data evaluation for the four-point book-end ROI.

Only saved RGB-D, SAM instance masks, and metadata are read.  Outputs are
written below a new investigation directory.  This module never starts SAM3,
RealSense, ROS, xArm, or Dynamixel and never writes official scene/RGB/CVAT/GT
or ROC data.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

import offline_100test_storage_space_sam3 as recognition
from detection.pro_handbook.thesis import evaluate_occlusion_policy_b as base
from detection.pro_handbook.thesis import (
    evaluate_storage_roi_inner_boundary as previous,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
STORAGE_ROOT = PROJECT_ROOT / "captures" / "thesis" / "stor"
CONDITIONS = ("with_HeldBook", "without_HeldBook")
VIEWS = ("view1", "view2", "view3")
METHOD_NAME = "four_point_second_x_bookend_roi"


def _write_json(path: Path, value: Any) -> None:
    base._write_json(path, value)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = tuple(rows[0].keys()) if rows else ("status",)
    base._write_csv(path, rows, fields)


def _save_rgb(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(array, dtype=np.uint8), mode="RGB").save(path)


def _read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def _placeholder(shape: tuple[int, int], message: str) -> np.ndarray:
    height, width = shape
    image = np.full((height, width, 3), 32, dtype=np.uint8)
    cv2.putText(
        image,
        message,
        (24, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 96, 96),
        2,
        cv2.LINE_AA,
    )
    return image


def _label_image(array: np.ndarray, label: str) -> np.ndarray:
    image = Image.fromarray(np.asarray(array, dtype=np.uint8), mode="RGB")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, image.width, 34), fill=(0, 0, 0))
    draw.text((10, 9), label, fill=(255, 255, 255))
    return np.asarray(image, dtype=np.uint8)


def _side_by_side(
    left: np.ndarray,
    right: np.ndarray,
    left_label: str,
    right_label: str,
) -> np.ndarray:
    left_labeled = _label_image(left, left_label)
    right_labeled = _label_image(right, right_label)
    height = max(left_labeled.shape[0], right_labeled.shape[0])
    width = left_labeled.shape[1] + right_labeled.shape[1]
    output = np.zeros((height, width, 3), dtype=np.uint8)
    output[: left_labeled.shape[0], : left_labeled.shape[1]] = left_labeled
    output[
        : right_labeled.shape[0], left_labeled.shape[1] :
    ] = right_labeled
    return output


def _draw_roi_points(rgb: np.ndarray, result: Any) -> np.ndarray:
    output = recognition.draw_roi(rgb, None if result is None else result.roi)
    if result is None:
        return output
    height, width = output.shape[:2]
    for key, color in (
        ("left_book_end_boundary", (64, 255, 64)),
        ("right_book_end_boundary", (64, 192, 255)),
    ):
        details = result.roi_determination.get(key, {})
        for point in details.get("representative_points", []):
            x = int(np.clip(int(point["x"]), 0, width - 1))
            y = int(np.clip(int(point["y"]), 0, height - 1))
            cv2.circle(output, (x, y), 7, color, -1)
            cv2.putText(
                output,
                str(point["name"]),
                (min(width - 160, x + 8), max(18, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )
        selected = details.get("selected_point")
        if selected:
            x = int(np.clip(int(selected["x"]), 0, width - 1))
            y = int(np.clip(int(selected["y"]), 0, height - 1))
            cv2.circle(output, (x, y), 12, (255, 64, 64), 3)
    return output


def _copy_or_placeholder(
    source: Path,
    destination: Path,
    shape: tuple[int, int],
    message: str,
) -> np.ndarray:
    if source.is_file():
        array = _read_rgb(source)
    else:
        array = _placeholder(shape, message)
    _save_rgb(destination, array)
    return array


def _new_view_summary(candidate: Any, summary: dict[str, Any], result: Any) -> dict[str, Any]:
    selected_mask = None if result is None else result.selected_space_mask
    return {
        **summary,
        "roi": None if result is None else result.roi,
        "roi_error": None if result is None else result.roi_error,
        "roi_determination": {} if result is None else result.roi_determination,
        "space_candidate_count": None if result is None else len(result.spaces),
        "selected_space_id": None if result is None else result.selected_space_id,
        "selected_mask_area_px": (
            None if selected_mask is None else int(np.count_nonzero(selected_mask))
        ),
        "selected_mask": selected_mask,
        "candidate_object": candidate,
    }


def _serializable_view(value: dict[str, Any]) -> dict[str, Any]:
    return {
        key: item
        for key, item in value.items()
        if key not in {"candidate_object", "selected_mask"}
    }


def _persist_view_images(
    *,
    output_dir: Path,
    condition: str,
    scene_id: int,
    view: str,
    shot: Path,
    temp_view: Path,
    rgb: np.ndarray,
    result: Any,
) -> dict[str, str]:
    view_dir = (
        output_dir / "views" / condition / f"scene_{scene_id:04d}" / view
    )
    view_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    if result is not None and not (temp_view / "book_spine_overlay.png").is_file():
        spine = recognition.load_npz(shot / "book_spine_masks.npz")
        ends = recognition.load_npz(shot / "book_end_masks.npz")
        recognition.save_storage_recognition_debug(
            temp_view,
            rgb,
            spine,
            ends,
            result,
        )

    original_path = view_dir / "original_rgb.png"
    _save_rgb(original_path, rgb)
    paths["original_rgb"] = str(original_path.relative_to(PROJECT_ROOT))

    for name in ("book_spine_overlay.png", "book_end_overlay.png"):
        destination = view_dir / name
        _copy_or_placeholder(
            temp_view / name,
            destination,
            rgb.shape[:2],
            f"{name} unavailable",
        )
        paths[name.removesuffix(".png")] = str(
            destination.relative_to(PROJECT_ROOT)
        )

    roi_path = view_dir / "roi_four_points.png"
    _save_rgb(roi_path, _draw_roi_points(rgb, result))
    paths["roi_four_points"] = str(roi_path.relative_to(PROJECT_ROOT))

    new_overlay_path = view_dir / "final_space_overlay.png"
    new_overlay = _copy_or_placeholder(
        temp_view / "final_space_overlay.png",
        new_overlay_path,
        rgb.shape[:2],
        "new final-space overlay unavailable",
    )
    paths["final_space_overlay"] = str(
        new_overlay_path.relative_to(PROJECT_ROOT)
    )

    old_overlay_path = shot / "final_space_overlay.png"
    old_overlay = (
        _read_rgb(old_overlay_path)
        if old_overlay_path.is_file()
        else _placeholder(rgb.shape[:2], "old final-space overlay unavailable")
    )
    comparison_path = view_dir / "old_vs_new_final_space.png"
    _save_rgb(
        comparison_path,
        _side_by_side(
            old_overlay,
            new_overlay,
            "official current result",
            "phase-1 four-point ROI result",
        ),
    )
    paths["old_vs_new_final_space"] = str(
        comparison_path.relative_to(PROJECT_ROOT)
    )
    if result is not None:
        np.savez_compressed(
            view_dir / "new_selected_space_mask.npz",
            selected_space_mask=np.asarray(result.selected_space_mask, dtype=bool),
        )
    return paths


def _old_selected_overlay(
    scene: Path,
    selected_view: str | None,
    shape: tuple[int, int],
) -> np.ndarray:
    if not selected_view:
        return _placeholder(shape, "official selected view unavailable")
    shot = previous._shot(scene, selected_view)
    if shot is None or not (shot / "final_space_overlay.png").is_file():
        return _placeholder(shape, "official selected overlay unavailable")
    return _read_rgb(shot / "final_space_overlay.png")


def _scene_classification(
    old_status: str,
    new_status: str,
    old_selected: str | None,
    new_selected: str | None,
    changed_views: list[str],
) -> tuple[str, str]:
    if old_status == "success" and new_status == "failure":
        return "worse", "official success became failure"
    if old_status == "failure" and new_status == "success":
        return "improved", "official failure became success"
    if old_status == "success" and new_status == "success":
        if not changed_views and old_selected == new_selected:
            return "equal", "view results and selected view are unchanged"
        return (
            "unjudgeable",
            "recognition changed; aligned condition/view GT is unavailable",
        )
    if old_status == "failure" and new_status == "failure":
        return "equal", "scene remains unsuccessful"
    return "unjudgeable", "official scene-level result is unavailable"


def run(output_dir: Path, legacy_scene46_manifest: Path | None) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(output_dir)
    output_dir.mkdir(parents=True)
    official_before = previous._official_hashes()
    legacy46 = previous._legacy_scene46(legacy_scene46_manifest)
    scenes: list[tuple[str, int, Path]] = []
    for condition in CONDITIONS:
        for scene in sorted(
            (STORAGE_ROOT / condition).glob("scene_[0-9][0-9][0-9][0-9]")
        ):
            scenes.append((condition, int(scene.name.split("_")[1]), scene))
    inventory = {
        "generated_at": datetime.now().astimezone().isoformat(),
        "method": METHOD_NAME,
        "scene_count": len(scenes),
        "scenes": [
            {
                "condition": condition,
                "scene_id": scene_id,
                "views": {
                    view: (
                        None
                        if previous._shot(scene, view) is None
                        else str(previous._shot(scene, view).relative_to(PROJECT_ROOT))
                    )
                    for view in VIEWS
                },
            }
            for condition, scene_id, scene in scenes
        ],
    }
    _write_json(output_dir / "inventory.json", inventory)

    scene_rows: list[dict[str, Any]] = []
    view_rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for number, (condition, scene_id, scene) in enumerate(scenes, start=1):
        print(f"[FOUR-POINT ROI {number}/{len(scenes)}] {condition} scene_{scene_id:04d}", flush=True)
        metadata_path = scene / "scene_metadata.json"
        scene_metadata = (
            previous._read_json(metadata_path) if metadata_path.is_file() else None
        )
        this_legacy = (
            legacy46
            if condition == "without_HeldBook" and scene_id == 46
            else None
        )
        old_records = previous._old_candidate_records(scene_metadata, this_legacy)
        old_status, old_selected, old_view3_required = previous._old_scene_state(
            scene_metadata,
            this_legacy,
        )
        candidates: dict[str, Any] = {}
        new_by_view: dict[str, dict[str, Any]] = {}
        scene_view_rows: list[dict[str, Any]] = []
        with tempfile.TemporaryDirectory(
            prefix=f"four-point-{condition}-{scene_id:04d}-"
        ) as temporary:
            temp_root = Path(temporary)
            for view in VIEWS:
                shot = previous._shot(scene, view)
                if shot is None:
                    continue
                old = previous._old_view_summary(shot, old_records.get(view))
                candidate, candidate_summary, result = base._evaluate_view(
                    condition=condition,
                    view=view,
                    shot=shot,
                    policy_name="B_four_point_roi",
                    policy_value=base.POLICIES["B"],
                    temp_root=temp_root,
                    scene_metadata=scene_metadata,
                )
                new = _new_view_summary(candidate, candidate_summary, result)
                candidates[view] = candidate
                new_by_view[view] = new
                rgb = np.load(shot / "input_rgb.npy", allow_pickle=False)
                image_paths = _persist_view_images(
                    output_dir=output_dir,
                    condition=condition,
                    scene_id=scene_id,
                    view=view,
                    shot=shot,
                    temp_view=temp_root / view,
                    rgb=rgb,
                    result=result,
                )
                mask_metrics = previous._mask_metrics(
                    old["selected_mask"],
                    new["selected_mask"],
                    old["roi"],
                )
                row = {
                    "condition": condition,
                    "scene_id": scene_id,
                    "view": view,
                    "source_shot": str(shot.relative_to(PROJECT_ROOT)),
                    "old_roi": old["roi"],
                    "new_roi": new["roi"],
                    "roi_changed": old["roi"] != new["roi"],
                    "old_space_candidate_count": old["space_candidate_count"],
                    "new_space_candidate_count": new["space_candidate_count"],
                    "old_selected_space_id": old["selected_space_id"],
                    "new_selected_space_id": new["selected_space_id"],
                    "old_selected_mask_area_px": old["selected_mask_area_px"],
                    "new_selected_mask_area_px": new["selected_mask_area_px"],
                    "selected_mask_iou": mask_metrics["selected_mask_iou"],
                    "new_selected_pixels_outside_old_roi": mask_metrics[
                        "new_selected_pixels_outside_old_roi"
                    ],
                    "old_usable": old["usable"],
                    "new_usable": new["usable"],
                    "old_failure_reason": old["failure_reason"],
                    "new_failure_reason": new["failure_reason"],
                    "representative_points_left": new["roi_determination"].get(
                        "left_book_end_boundary", {}
                    ).get("representative_points"),
                    "representative_points_right": new["roi_determination"].get(
                        "right_book_end_boundary", {}
                    ).get("representative_points"),
                    "book_end_used_as_candidate_obstacle": any(
                        item.get("type") in {"left_book_end", "right_book_end"}
                        for item in (() if result is None else result.obstacle_order)
                    ),
                    "image_dir": str(
                        (
                            output_dir
                            / "views"
                            / condition
                            / f"scene_{scene_id:04d}"
                            / view
                        ).relative_to(PROJECT_ROOT)
                    ),
                }
                scene_view_rows.append(row)
                view_rows.append(row)
                view_json = {
                    **row,
                    "new_result": _serializable_view(new),
                    "image_paths": image_paths,
                }
                _write_json(
                    output_dir
                    / "view_results"
                    / condition
                    / f"scene_{scene_id:04d}"
                    / f"{view}.json",
                    view_json,
                )
                if result is None:
                    errors.append(
                        {
                            "condition": condition,
                            "scene_id": scene_id,
                            "view": view,
                            "error": new.get("failure_reason"),
                        }
                    )

            first_two = [
                candidate
                for candidate in (candidates.get("view1"), candidates.get("view2"))
                if candidate is not None
            ]
            selected, selection_reason = base._select(first_two)
            new_view3_required = selected is None
            if new_view3_required and candidates.get("view3") is not None:
                selected, selection_reason = base._select(
                    first_two + [candidates["view3"]]
                )
            new_status = "success" if selected is not None else "failure"
            new_selected = None if selected is None else selected.label
            view3_available = previous._shot(scene, "view3") is not None
            new_view3_missing = bool(new_view3_required and not view3_available)

            scene_image_dir = output_dir / "scenes" / condition / f"scene_{scene_id:04d}"
            scene_image_dir.mkdir(parents=True, exist_ok=True)
            shape = (720, 1280)
            if new_selected:
                selected_path = (
                    output_dir
                    / "views"
                    / condition
                    / f"scene_{scene_id:04d}"
                    / new_selected
                    / "final_space_overlay.png"
                )
                selected_image = _read_rgb(selected_path)
                shape = selected_image.shape[:2]
            else:
                selected_image = _placeholder(shape, "new selected view unavailable")
            selected_labeled = _label_image(
                selected_image,
                f"NEW SELECTED VIEW: {new_selected or 'none'} / {new_status}",
            )
            _save_rgb(scene_image_dir / "selected_view.png", selected_labeled)
            old_selected_image = _old_selected_overlay(scene, old_selected, shape)
            _save_rgb(
                scene_image_dir / "old_vs_new_selected_view.png",
                _side_by_side(
                    old_selected_image,
                    selected_image,
                    f"official selected: {old_selected or 'none'}",
                    f"four-point selected: {new_selected or 'none'}",
                ),
            )

        changed_views: list[str] = []
        potential_false_positive = False
        for row in scene_view_rows:
            mask_changed = (
                row["selected_mask_iou"] is None
                or float(row["selected_mask_iou"]) < 1.0
            )
            changed = any(
                (
                    mask_changed,
                    row["old_space_candidate_count"]
                    != row["new_space_candidate_count"],
                    row["old_selected_space_id"] != row["new_selected_space_id"],
                    row["old_usable"] != row["new_usable"],
                )
            )
            if changed:
                changed_views.append(str(row["view"]))
            old_count = row["old_space_candidate_count"]
            new_count = row["new_space_candidate_count"]
            if mask_changed or (
                old_count is not None
                and new_count is not None
                and int(new_count) > int(old_count)
            ):
                potential_false_positive = True
        classification, classification_reason = _scene_classification(
            old_status,
            new_status,
            old_selected,
            new_selected,
            changed_views,
        )
        scene_row = {
            "condition": condition,
            "scene_id": scene_id,
            "old_status": old_status,
            "new_status": new_status,
            "classification": classification,
            "classification_reason": classification_reason,
            "old_selected_view": old_selected,
            "new_selected_view": new_selected,
            "selected_view_changed": old_selected != new_selected,
            "selection_reason": selection_reason,
            "old_view3_required": old_view3_required,
            "new_view3_required": new_view3_required,
            "view3_available": view3_available,
            "new_view3_required_but_missing": new_view3_missing,
            "changed_views": ";".join(changed_views),
            "potential_new_false_positive_without_gt": potential_false_positive,
            "scene_image_dir": str(
                (
                    output_dir / "scenes" / condition / f"scene_{scene_id:04d}"
                ).relative_to(PROJECT_ROOT)
            ),
        }
        scene_rows.append(scene_row)
        _write_json(
            output_dir / "scene_results" / condition / f"scene_{scene_id:04d}.json",
            {**scene_row, "views": scene_view_rows},
        )
        _write_json(
            output_dir / "progress.json",
            {
                "status": "running",
                "completed_scene_count": number,
                "total_scene_count": len(scenes),
                "last_completed": {
                    "condition": condition,
                    "scene_id": scene_id,
                },
                "error_count": len(errors),
                "updated_at": datetime.now().astimezone().isoformat(),
            },
        )

    _write_csv(output_dir / "view_comparison.csv", view_rows)
    _write_csv(output_dir / "scene_comparison.csv", scene_rows)
    _write_csv(output_dir / "errors.csv", errors)
    _write_csv(
        output_dir / "selected_view_changes.csv",
        [
            row
            for row in scene_rows
            if row["selected_view_changed"]
        ],
    )
    view3_rows = [
        row
        for row in scene_rows
        if row["old_view3_required"]
        or row["new_view3_required"]
        or row["view3_available"]
    ]
    _write_csv(output_dir / "view3_requirements.csv", view3_rows)

    counts = {
        condition: {
            name: sum(
                row["condition"] == condition and row["classification"] == name
                for row in scene_rows
            )
            for name in ("improved", "equal", "worse", "unjudgeable")
        }
        for condition in CONDITIONS
    }
    selected_changes = [
        previous._fmt_scene(str(row["condition"]), int(row["scene_id"]))
        for row in scene_rows
        if row["selected_view_changed"]
    ]
    newly_needed_view3 = [
        previous._fmt_scene(str(row["condition"]), int(row["scene_id"]))
        for row in scene_rows
        if not row["old_view3_required"] and row["new_view3_required"]
    ]
    missing_view3 = [
        previous._fmt_scene(str(row["condition"]), int(row["scene_id"]))
        for row in scene_rows
        if row["new_view3_required_but_missing"]
    ]
    official_after = previous._official_hashes()
    changed_official = sorted(
        key
        for key in set(official_before) | set(official_after)
        if official_before.get(key) != official_after.get(key)
    )
    summary = {
        "generated_at": datetime.now().astimezone().isoformat(),
        "phase": 1,
        "method": METHOD_NAME,
        "scene_count": len(scene_rows),
        "view_count": len(view_rows),
        "condition_counts": counts,
        "selected_view_change_count": len(selected_changes),
        "selected_view_changes": selected_changes,
        "newly_needed_view3_count": len(newly_needed_view3),
        "newly_needed_view3": newly_needed_view3,
        "view3_required_but_missing_count": len(missing_view3),
        "view3_required_but_missing": missing_view3,
        "processing_error_count": len(errors),
        "view_evaluation_failure_count": len(errors),
        "book_end_candidate_obstacle_violation_count": sum(
            bool(row["book_end_used_as_candidate_obstacle"]) for row in view_rows
        ),
        "aligned_gt_available": False,
        "all_official_files_unchanged": not changed_official,
        "changed_official_files": changed_official,
        "hardware_executed": False,
        "realsense_executed": False,
        "live_sam3_executed": False,
        "formal_replacement_executed": False,
        "manual_review_required": True,
    }
    _write_json(output_dir / "summary.json", summary)

    lines = [
        "# Four-point book-end ROI phase-1 evaluation",
        "",
        f"- Scenes: {len(scene_rows)}",
        f"- Saved views: {len(view_rows)}",
        f"- Official files unchanged: {not changed_official}",
        "- Hardware / RealSense / ROS / xArm / Dynamixel / live SAM3: not executed",
        "- Formal replacement: not executed",
        "",
        "## Classification",
        "",
        "| condition | improved | equal | worse | unjudgeable |",
        "|---|---:|---:|---:|---:|",
    ]
    for condition in CONDITIONS:
        item = counts[condition]
        lines.append(
            f"| {condition} | {item['improved']} | {item['equal']} | "
            f"{item['worse']} | {item['unjudgeable']} |"
        )
    lines.extend(
        [
            "",
            "## View selection",
            "",
            f"- Selected-view changes: {', '.join(selected_changes) or 'none'}",
            f"- Selected-view change count: {len(selected_changes)}",
            f"- Newly needed view3: {', '.join(newly_needed_view3) or 'none'}",
            f"- Required but missing view3: {', '.join(missing_view3) or 'none'}",
            "",
            "## Review notes",
            "",
            "- Book-end masks are used only for ROI boundary selection; candidate obstacles are virtual ROI edges and book-spine masks.",
            "- An aligned condition/view GT is unavailable. Changed recognition is therefore unjudgeable rather than automatically improved.",
            "- Inspect scenes/<condition>/scene_NNNN/old_vs_new_selected_view.png and views/.../old_vs_new_final_space.png before approval.",
            f"- View-level recognition/geometry failures: {len(errors)}; see errors.csv.",
            "",
        ]
    )
    (output_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    _write_json(
        output_dir / "progress.json",
        {
            "status": "completed",
            "completed_scene_count": len(scene_rows),
            "total_scene_count": len(scene_rows),
            "error_count": len(errors),
            "updated_at": datetime.now().astimezone().isoformat(),
        },
    )
    if changed_official:
        raise RuntimeError(f"official files changed during evaluation: {changed_official}")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--legacy-scene46-manifest", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = run(
        args.output_dir.resolve(),
        None
        if args.legacy_scene46_manifest is None
        else args.legacy_scene46_manifest.resolve(),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
