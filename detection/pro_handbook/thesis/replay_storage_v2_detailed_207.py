#!/usr/bin/env python3
"""Offline replay of every saved storage view with live-path diagnostic artifacts.

Only saved RGB-D and SAM3 instance masks are read. This program never creates
camera/robot sessions. Each view is rerun through the current E_noD pipeline;
selection and selected-view correction use the same production functions.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import traceback
from datetime import datetime
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image

from offline_100test_storage_space_sam3 import load_npz, render_final_space_overlay
from storage.front_edge_roi import roi_mask
from storage.planner import StorageCaptureCandidate, evaluate_storage_capture_candidate, select_best_storage_capture
from detection.pro_handbook.sam_py_demo.Storage_SAM3 import (
    apply_selected_triangular_space_mask_correction,
    intrinsics_from_camera_params,
    recognize_storage_space,
    run_from_rgbd,
    storage_geometry_run_kwargs,
)
from detection.pro_handbook.thesis.evaluate_storage_front_edge_roi import _edge_overlay, _outline, _tint
from detection.pro_handbook.thesis.evaluate_storage_v2_new_gt import compose

ROOT = Path(__file__).resolve().parents[3] / "captures/thesis/stor"
OFFICIAL = ROOT / "iou_evaluation/run_20261126_200326_v2_new_gt"
PREVIOUS = ROOT / "front_edge_parallel_v2_evaluation"
CONDITIONS = ("with_HeldBook", "without_HeldBook")
REQUIRED_BASE = (
    "all_space_candidates_overlay.png", "book_end_masks.npz", "book_end_overlay.png",
    "book_spine_masks.npz", "book_spine_overlay.png", "camera_intrinsics.json",
    "depth_u16.npy", "depth_u16_raw.npy", "final_space_overlay.png",
    "held_book_detection.json", "held_book_spine_overlay.png", "input_rgb.npy",
    "storage_masks.npz", "storage_recognition_metadata.json",
)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def png(path: Path, array: np.ndarray) -> None:
    Image.fromarray(np.asarray(array, dtype=np.uint8)).save(path)


def source_view(scene: Path, view: str) -> Path:
    matches = list((scene / view).glob("*/storage_recognition_metadata.json"))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one capture for {scene}/{view}, found {len(matches)}")
    return matches[0].parent


def run_saved(source: Path, shot: Path):
    rgb = np.load(source / "input_rgb.npy", allow_pickle=False)
    depth = np.load(source / "depth_u16_raw.npy", allow_pickle=False)
    params = json.loads((source / "camera_intrinsics.json").read_text())
    intr = intrinsics_from_camera_params(params)
    spines = load_npz(source / "book_spine_masks.npz")
    ends = load_npz(source / "book_end_masks.npz")
    if rgb.shape != (720, 1280, 3) or depth.shape != rgb.shape[:2]:
        raise ValueError(f"Invalid saved input shape: {source}")
    result = None
    geometry_error = None
    try:
        result = run_from_rgbd(
            rgb, depth, intr, params["depth_scale"], shot_dir=shot,
            spine_instances=spines, end_instances=ends,
            recognition_profile="E_noD", roi_boundary_mode="front_edge_parallel_v2",
            apply_legacy_depth_ignore=False, target_3d_mode="depth_ref",
        )
        recognition = result[2]["_storage_recognition_result"]
    except Exception as exc:
        # The normal path can fail after perception (for example, no candidate
        # or insufficient geometry height). Capture the actual perception state
        # with the same held-book detector and ROI mode, retaining that error.
        geometry_error = f"{type(exc).__name__}: {exc}"
        recognition, _, _, _ = recognize_storage_space(
            rgb, depth_u16=depth, intr=intr, depth_scale=params["depth_scale"],
            spine_instances=spines, end_instances=ends, output_dir=shot,
            allow_missing_selected_space=True, recognition_profile="E_noD",
            roi_boundary_mode="front_edge_parallel_v2",
            enod_geometry_kwargs=storage_geometry_run_kwargs(),
        )
    return rgb, depth, recognition, result, geometry_error


def save_diagnostics(shot: Path, rgb: np.ndarray, recognition, *, selected: bool = False) -> dict:
    """Export arrays held by the actual replay result, never from a final mask."""
    shape = rgb.shape[:2]
    details = recognition.roi_determination
    new_roi = roi_mask(recognition.roi, shape)
    vertical_rect = details.get("legacy_vertical_roi_xyxy")
    if vertical_rect is None:
        raise RuntimeError(f"Current replay lacks vertical ROI provenance: {shot}")
    old_roi = roi_mask(vertical_rect, shape)
    png(shot / "front_edge_v2_roi_mask.png", new_roi.astype(np.uint8) * 255)
    png(shot / "vertical_roi_mask.png", old_roi.astype(np.uint8) * 255)
    old_image = _tint(rgb, old_roi, (255, 230, 0), .2)
    _outline(old_image, vertical_rect, (255, 255, 255), True)
    png(shot / "vertical_roi.png", old_image)
    png(shot / "front_edge_v2_roi.png", _edge_overlay(rgb, details, recognition.roi, vertical_rect))
    png(shot / "bookend_front_edges.png", _edge_overlay(rgb, details))
    atomic_json(shot / "front_edge_diagnostics.json", {
        "roi_boundary_mode": "front_edge_parallel_v2",
        "legacy_vertical_roi_xyxy": vertical_rect,
        "new_roi_enclosing_bbox_xyxy": list(recognition.roi) if recognition.roi else None,
        "left_reference_point": details.get("left_book_end_boundary", {}).get("selected_point"),
        "right_reference_point": details.get("right_book_end_boundary", {}).get("selected_point"),
        "front_edge_estimation": details.get("front_edge_estimation"),
        "roi_row_y_start": details.get("roi_row_y_start"),
        "roi_mask_area_px": int(new_roi.sum()),
    })
    y0 = int(details.get("roi_row_y_start", recognition.roi[1]))
    left_rows = details.get("roi_row_left_x", [])
    right_rows = details.get("roi_row_right_x_exclusive", [])
    if len(left_rows) != len(right_rows) or len(left_rows) != recognition.roi[3] - recognition.roi[1]:
        raise RuntimeError(f"ROI row bounds missing or inconsistent: {shot}")
    with (shot / "roi_row_boundaries.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("y", "left_x_inclusive", "right_x_exclusive", "width_px"))
        for i, (left, right) in enumerate(zip(left_rows, right_rows)):
            writer.writerow((y0 + i, left, right, int(right) - int(left)))

    raw = np.asarray(load_npz(shot / "book_spine_masks.npz").masks, bool)
    effective = np.asarray(getattr(recognition, "_enod_effective_spine_masks"), bool)
    if effective.shape != raw.shape:
        raise RuntimeError(f"Actual extension masks unavailable: {shot}")
    left_virtual = np.zeros(shape, bool)
    right_virtual = np.zeros(shape, bool)
    obstacle_union = np.zeros(shape, bool)
    obstacle_masks = {}
    for obstacle in recognition.obstacles:
        actual = np.asarray(obstacle["mask"], bool)
        obstacle_union |= actual
        obstacle_masks[f"obstacle_{int(obstacle['obstacle_id']):02d}_{obstacle['type']}"] = actual
        if obstacle["type"] == "roi_left_boundary":
            left_virtual |= actual
        if obstacle["type"] == "roi_right_boundary":
            right_virtual |= actual
    png(shot / "left_virtual_obstacle_mask.png", left_virtual.astype(np.uint8) * 255)
    png(shot / "right_virtual_obstacle_mask.png", right_virtual.astype(np.uint8) * 255)
    raw_union = np.any(raw, axis=0) if len(raw) else np.zeros(shape, bool)
    effective_union = np.any(effective, axis=0) if len(effective) else np.zeros(shape, bool)
    png(shot / "obstacle_before_extension.png", raw_union.astype(np.uint8) * 255)
    png(shot / "obstacle_after_extension.png", effective_union.astype(np.uint8) * 255)
    np.savez_compressed(shot / "obstacle_stages.npz", raw_spine_masks=raw,
                        effective_spine_masks=effective, left_virtual_boundary=left_virtual,
                        right_virtual_boundary=right_virtual, actual_obstacle_union=obstacle_union,
                        **obstacle_masks)
    atomic_json(shot / "obstacle_extension_diagnostics.json", {
        "extension_logs": getattr(recognition, "_enod_extension_logs", []),
        "boundary_components": getattr(recognition, "_enod_boundary_components", []),
        "raw_spine_area_px": int(raw.sum()), "effective_spine_area_px": int(effective.sum()),
        "extension_added_px": int(np.count_nonzero(effective & ~raw)),
        "obstacle_mask_keys": list(obstacle_masks),
    })

    raw_depth = np.load(shot / "depth_u16_raw.npy", allow_pickle=False)
    used_depth = np.load(shot / "depth_u16.npy", allow_pickle=False)
    depth_before = raw_depth > 0
    depth_after = used_depth > 0
    ransac_input = np.zeros(shape, bool)
    ransac_inliers = np.zeros(shape, bool)
    ransac_path = shot / "book_spine_ransac_points.npz"
    if ransac_path.exists():
        with np.load(ransac_path, allow_pickle=False) as data:
            pixels = data["pixels_xy"]
            inliers = data["inlier_mask"]
            if len(pixels):
                ransac_input[pixels[:, 1], pixels[:, 0]] = True
                ransac_inliers[pixels[inliers, 1], pixels[inliers, 0]] = True
    np.savez_compressed(shot / "depth_processing_masks.npz",
                        raw_valid_depth=depth_before, used_valid_depth=depth_after,
                        ransac_input_pixels=ransac_input, ransac_inlier_pixels=ransac_inliers)
    atomic_json(shot / "depth_processing_stages.json", {
        "raw_valid_depth_area_px": int(depth_before.sum()),
        "used_valid_depth_area_px": int(depth_after.sum()),
        "legacy_depth_ignore_applied": False,
        "depth_before_after_identical": bool(np.array_equal(raw_depth, used_depth)),
        "ransac_input_pixel_count": int(ransac_input.sum()),
        "ransac_inlier_pixel_count": int(ransac_inliers.sum()),
        "no_separate_depth_filtered_segmentation_mask_in_this_pipeline": True,
    })
    with np.load(shot / "storage_masks.npz", allow_pickle=False) as saved:
        labels = saved["final_labels"]
        candidate_ids = saved["candidate_ids"]
        residual = saved["residual_mask"]
        if not np.array_equal(residual, recognition.residual) or not np.array_equal(labels, recognition.final_labels):
            raise RuntimeError(f"Stored candidate intermediates differ from replay object: {shot}")
    np.savez_compressed(shot / "candidate_masks.npz", **{
        f"space_{int(space_id)}": labels == int(space_id) for space_id in candidate_ids
    })
    metadata = json.loads((shot / "storage_recognition_metadata.json").read_text())
    atomic_json(shot / "candidate_decisions.json", {
        "spaces": metadata["spaces"], "rejected_spaces": metadata["rejected_spaces"],
        "final_space_selection": metadata["final_space_selection"],
        "selected_space_id": metadata["selected_space_id"],
        "candidate_mask_source": "actual storage_masks.npz final_labels == space_id",
    })
    return {
        "roi_area_px": int(new_roi.sum()), "vertical_roi_area_px": int(old_roi.sum()),
        "left_virtual_area_px": int(left_virtual.sum()), "right_virtual_area_px": int(right_virtual.sum()),
        "extension_added_px": int(np.count_nonzero(effective & ~raw)),
        "candidate_count": len(recognition.spaces), "selected_space_id": recognition.selected_space_id,
        "selected_view_postcorrection": selected,
    }


def capture_view(condition: str, sid: str, view: str, source: Path, shot: Path, pose):
    shot.mkdir(parents=True, exist_ok=True)
    rgb, depth, recognition, result, geometry_error = run_saved(source, shot)
    diagnostic = save_diagnostics(shot, rgb, recognition)
    pre = np.asarray(recognition.selected_space_mask, bool)
    png(shot / "pre_selection_space_mask.png", pre.astype(np.uint8) * 255)
    png(shot / "final_space_mask.png", pre.astype(np.uint8) * 255)
    if result is not None:
        candidate = evaluate_storage_capture_candidate(
            label=view, capture_index=int(view[-1]), result=result,
            capture_tcp_pose=pose if pose is not None else [0.0] * 6,
        )
        status = "ok"
    else:
        candidate = StorageCaptureCandidate(label=view, capture_index=int(view[-1]),
                                            capture_tcp_pose=pose, recognition_error=geometry_error)
        status = "perception_only_geometry_unavailable"
    row = {
        "condition": condition, "scene_id": sid, "view_id": view,
        "capture_timestamp": shot.name, "source_dir": str(source),
        "recognition_profile": "E_noD", "roi_boundary_mode": "front_edge_parallel_v2",
        "candidate_bottom_extrapolation": "original_ON",
        "status": status, "geometry_error": geometry_error,
        "usable": bool(candidate.usable), "candidate_failure_reason": candidate.failure_reason,
        "physical_bottleneck_mm": candidate.physical_bottleneck_mm,
        "capture_tcp_pose": pose, "capture_tcp_pose_source": "saved_scene_metadata",
        "pre_selection_mask_area_px": int(pre.sum()), **diagnostic,
        "source_sha256": {name: sha(source / name) for name in (
            "input_rgb.npy", "depth_u16_raw.npy", "camera_intrinsics.json",
            "book_spine_masks.npz", "book_end_masks.npz")},
    }
    atomic_json(shot / "view_replay.json", row)
    return candidate, row


def selected_postcorrection(source: Path, shot: Path, pose) -> dict:
    pre_saved = np.asarray(Image.open(shot / "pre_selection_space_mask.png")) > 0
    rgb, depth, recognition, result, error = run_saved(source, shot)
    if result is None:
        raise RuntimeError(f"Selected view unexpectedly lacks geometry: {shot}: {error}")
    pre = np.asarray(result[2]["selected_space_mask"], bool)
    if not np.array_equal(pre, pre_saved):
        raise RuntimeError(f"Selected-view second replay changed pre-correction mask: {shot}")
    candidate = evaluate_storage_capture_candidate(
        label="selected", capture_index=1, result=result,
        capture_tcp_pose=pose if pose is not None else [0.0] * 6,
    )
    if candidate.decision is None:
        raise RuntimeError(f"Selected view has no classification: {shot}")
    _, updated = apply_selected_triangular_space_mask_correction(
        result[2], result[1], space_type=candidate.decision.classification,
    )
    after = np.asarray(updated["selected_space_mask"], bool)
    diagnostic = save_diagnostics(shot, rgb, recognition, selected=True)
    np.savez_compressed(shot / "selected_postcorrection_masks.npz",
                        selected_space_mask_before=pre, selected_space_mask_after=after)
    png(shot / "triangular_mask_before.png", pre.astype(np.uint8) * 255)
    png(shot / "triangular_mask_after.png", after.astype(np.uint8) * 255)
    png(shot / "final_space_mask.png", after.astype(np.uint8) * 255)
    xy = updated.get("first_target_px_selected") or updated.get("first_target_px")
    final_overlay = render_final_space_overlay(
        rgb, after, xy, alpha=.55, target_radius=12, target_ring=True
    )
    png(shot / "final_space_overlay.png", final_overlay)
    target_image = _tint(rgb, after, (255, 0, 0), .55)
    if xy is not None:
        point = tuple(int(round(float(v))) for v in xy)
        cv2.circle(target_image, point, 12, (255, 0, 255), -1)
        cv2.circle(target_image, point, 12, (255, 255, 255), 2)
    png(shot / "final_space_target_point.png", target_image)
    atomic_json(shot / "selected_postcorrection.json", {
        "classification": candidate.decision.classification,
        "before_area_px": int(pre.sum()), "after_area_px": int(after.sum()),
        "triangular_correction": updated.get("triangular_space_mask_correction"),
        "final_target_point_xy": xy,
        "final_target_point_camera": updated.get("first_target_cam"),
        "final_mask_stage": "after_selected_triangular_space_mask_correction",
        **diagnostic,
    })
    return {"rgb": rgb, "after": after, "before": pre, "target_xy": xy,
            "classification": candidate.decision.classification}


def gt_compare(condition: str, sid: str, view: str, rgb: np.ndarray, pred: np.ndarray,
               shot: Path) -> dict:
    archive = ROOT / ("w.zip" if condition == "with_HeldBook" else "wo.zip")
    with ZipFile(archive) as z:
        gt_rgb = np.asarray(Image.open(BytesIO(z.read(f"JPEGImages/{sid}.png"))).convert("RGB"))
        gt_color = np.asarray(Image.open(BytesIO(z.read(f"SegmentationClass/{sid}.png"))).convert("RGB"))
    if not np.array_equal(rgb, gt_rgb) or rgb.shape != gt_color.shape:
        return {"status": "rgb_mismatch", "iou": None}
    gt = np.all(gt_color == (189, 233, 64), axis=2)
    intersection = int(np.count_nonzero(gt & pred))
    union = int(np.count_nonzero(gt | pred))
    score = intersection / union if union else 1.0
    png(shot / "new_gt_mask.png", gt.astype(np.uint8) * 255)
    composed = compose(rgb, gt, pred, f"{condition} scene_{sid} {view} | new GT IoU={score:.6f}")
    composed.save(shot / "new_gt_comparison.png")
    diff = np.zeros_like(rgb)
    diff[gt & pred] = (0, 255, 0)
    diff[gt & ~pred] = (255, 0, 0)
    diff[~gt & pred] = (0, 0, 255)
    png(shot / "new_gt_difference.png", diff)
    return {"status": "evaluated", "iou": score, "intersection_px": intersection,
            "union_px": union, "gt_area_px": int(gt.sum()), "prediction_area_px": int(pred.sum())}


def process_scene(condition: str, sid: str, output: Path) -> dict:
    scene = ROOT / condition / f"scene_{sid}"
    target_scene = output / condition / f"scene_{sid}"
    meta = json.loads((scene / "scene_metadata.json").read_text())
    poses = {r["view_id"]: r["capture_tcp_pose"] for r in meta["views"]}
    source_dirs = {view: source_view(scene, view) for view in ("view1", "view2", "view3") if (scene / view).is_dir()}
    rows = {}; candidates = {}
    for view, source in source_dirs.items():
        shot = target_scene / view / source.name
        try:
            candidates[view], rows[view] = capture_view(condition, sid, view, source, shot, poses.get(view))
            print(f"VIEW {condition} {sid} {view}: {rows[view]['status']}", flush=True)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            rows[view] = {"condition": condition, "scene_id": sid, "view_id": view,
                          "capture_timestamp": source.name, "status": "error", "error": error,
                          "traceback": traceback.format_exc(), "source_dir": str(source)}
            shot.mkdir(parents=True, exist_ok=True)
            atomic_json(shot / "view_replay.json", rows[view])
            candidates[view] = StorageCaptureCandidate(label=view, capture_index=int(view[-1]),
                                                       capture_tcp_pose=poses.get(view), recognition_error=error)
            print(f"ERROR {condition} {sid} {view}: {error}", flush=True)
    first = [candidates[v] for v in ("view1", "view2") if v in candidates]
    needs_view3 = not any(c.usable for c in first)
    pool = first + ([candidates["view3"]] if needs_view3 and "view3" in candidates else [])
    selected = None; reason = None
    if needs_view3 and "view3" not in candidates:
        reason = "view1/view2 unusable; saved view3 unavailable"
    else:
        try:
            choice, reason = select_best_storage_capture(pool)
            selected = choice.label
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
    comparison = None
    if selected is not None:
        shot = target_scene / selected / source_dirs[selected].name
        try:
            corrected = selected_postcorrection(source_dirs[selected], shot, poses.get(selected))
            official_scene = json.loads((PREVIOUS / condition / f"scene_{sid}" / "complete.json").read_text())
            official_view = official_scene["new_selected_view"]
            official_mask_path = OFFICIAL / "predicted_masks" / condition / f"scene_{sid}.png"
            official_mask = np.asarray(Image.open(official_mask_path)) > 0
            exact = bool(selected == official_view and np.array_equal(corrected["after"], official_mask))
            gt = gt_compare(condition, sid, selected, corrected["rgb"], corrected["after"], shot)
            official_iou = next(float(r["v2_iou"]) for r in csv.DictReader((OFFICIAL / "per_scene_iou.csv").open())
                                if r["condition"] == condition and r["scene_id"] == sid)
            comparison = {"official_selected_view": official_view, "replay_selected_view": selected,
                          "final_mask_pixel_exact": exact,
                          "final_mask_different_pixels": int(np.count_nonzero(corrected["after"] != official_mask)),
                          "new_gt": gt, "official_iou": official_iou,
                          "iou_exact_to_official": gt["iou"] is not None and abs(gt["iou"] - official_iou) < 1e-12}
            atomic_json(shot / "formal_result_reproduction.json", comparison)
            rows[selected]["postcorrection_status"] = "ok"
            rows[selected]["final_mask_pixel_exact_to_official"] = exact
            atomic_json(shot / "view_replay.json", rows[selected])
        except Exception as exc:
            comparison = {"status": "postcorrection_error", "error": f"{type(exc).__name__}: {exc}",
                          "traceback": traceback.format_exc()}
            atomic_json(shot / "formal_result_reproduction.json", comparison)
    for view, source in source_dirs.items():
        if view != selected:
            atomic_json(target_scene / view / source.name / "postcorrection_status.json", {
                "applied": False, "reason": "view_not_selected_by_current_multiview_algorithm"})
    summary = {"condition": condition, "scene_id": sid, "source_scene": str(scene),
               "view_count": len(source_dirs), "view3_required": needs_view3,
               "selected_view": selected, "selection_reason": reason,
               "views": rows, "formal_comparison": comparison,
               "completed_at": datetime.now().isoformat()}
    atomic_json(target_scene / "complete.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "front_edge_parallel_v2_detailed_evaluation")
    parser.add_argument("--case", action="append", help="condition:scene_id (repeatable)")
    args = parser.parse_args()
    output = args.output.resolve()
    if output in (ROOT, PREVIOUS, OFFICIAL) or output.is_relative_to(PREVIOUS) or output.is_relative_to(OFFICIAL):
        parser.error("Output must be a distinct new directory")
    cases = [tuple(value.split(":")) for value in args.case] if args.case else [
        (condition, f"{i:04d}") for condition in CONDITIONS for i in range(1, 51)]
    output.mkdir(parents=True, exist_ok=True)
    run_manifest = output / "run_manifest.json"
    if not run_manifest.exists():
        atomic_json(run_manifest, {
            "created_at": datetime.now().isoformat(), "code": str(Path(__file__).resolve()),
            "code_sha256": sha(Path(__file__)), "source_root": str(ROOT),
            "prior_v2_root": str(PREVIOUS), "official_new_gt_root": str(OFFICIAL),
            "recognition_profile": "E_noD", "roi_boundary_mode": "front_edge_parallel_v2",
            "candidate_bottom_extrapolation": "original_ON",
            "saved_sam_masks_reused": True, "hardware_used": False,
            "gt_zip_sha256": {name: sha(ROOT / name) for name in ("w.zip", "wo.zip")},
            "reference_capture_files": sorted(p.name for p in (ROOT / "with_HeldBook/scene_0001/view1/20261112_003424").iterdir() if p.is_file()),
            "reference_live_files": sorted(p.name for p in (Path(__file__).resolve().parents[3] / "captures/strage/cycle_0001_20261118_154005_1794984005560113152/1st/20261118_154021").iterdir() if p.is_file()),
        })
    for condition, sid in cases:
        if condition not in CONDITIONS or not sid.isdigit() or len(sid) != 4:
            parser.error(f"Invalid case {condition}:{sid}")
        marker = output / condition / f"scene_{sid}" / "complete.json"
        if marker.exists():
            print(f"SKIP {condition} {sid}", flush=True)
            continue
        summary = process_scene(condition, sid, output)
        print(f"SCENE {condition} {sid}: {summary['selected_view']} exact={summary['formal_comparison'].get('final_mask_pixel_exact') if summary['formal_comparison'] else None}", flush=True)
    if not args.case:
        summaries = [json.loads(p.read_text()) for condition in CONDITIONS for p in sorted((output / condition).glob("scene_*/complete.json"))]
        if len(summaries) != 100:
            raise RuntimeError(f"Expected 100 completed scenes; found {len(summaries)}")
        views = sum(row["view_count"] for row in summaries)
        exact = sum(row.get("formal_comparison", {}).get("final_mask_pixel_exact") is True for row in summaries)
        iou_exact = sum(row.get("formal_comparison", {}).get("iou_exact_to_official") is True for row in summaries)
        errors = [{"condition": row["condition"], "scene_id": row["scene_id"], "view_id": view,
                   "error": item.get("error")} for row in summaries for view, item in row["views"].items()
                  if item["status"] == "error"]
        report = {"scenes": len(summaries), "views": views, "formal_mask_pixel_exact": exact,
                  "new_gt_iou_exact_to_formal": iou_exact, "view_errors": errors,
                  "perception_only_views": sum(item["status"].startswith("perception_only")
                                               for row in summaries for item in row["views"].values()),
                  "selected_views": {condition: {view: sum(row["condition"] == condition and row["selected_view"] == view for row in summaries)
                                                 for view in ("view1", "view2", "view3")} for condition in CONDITIONS},
                  "mismatches": [{"condition": row["condition"], "scene_id": row["scene_id"],
                                  "details": row.get("formal_comparison")} for row in summaries
                                 if not row.get("formal_comparison", {}).get("final_mask_pixel_exact")],
                  "code_sha256": sha(Path(__file__))}
        atomic_json(output / "summary.json", report)
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
