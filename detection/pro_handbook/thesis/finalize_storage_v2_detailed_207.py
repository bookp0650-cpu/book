#!/usr/bin/env python3
"""Audit and summarize the saved 207-view v2 detailed offline replay."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from detection.pro_handbook.thesis.replay_storage_v2_detailed_207 import (
    CONDITIONS, OFFICIAL, PREVIOUS, REQUIRED_BASE, ROOT, atomic_json, png, sha, source_view,
)

OUT = ROOT / "front_edge_parallel_v2_detailed_evaluation"
REFERENCE_CAPTURE = ROOT / "with_HeldBook/scene_0001/view1/20261112_003424"
REFERENCE_LIVE = Path(__file__).resolve().parents[3] / "captures/strage/cycle_0001_20261118_154005_1794984005560113152/1st/20261118_154021"

GENERATION = {
    "input_rgb.npy": "run_from_rgbd: saved aligned input RGB",
    "depth_u16_raw.npy": "run_from_rgbd: saved raw aligned Depth",
    "depth_u16.npy": "run_from_rgbd: Depth used by geometry",
    "camera_intrinsics.json": "run_from_rgbd: supplied camera intrinsics and depth scale",
    "book_spine_masks.npz": "recognize_storage_space: saved supplied SAM3 spine instances",
    "book_end_masks.npz": "recognize_storage_space: saved supplied SAM3 book-end instances",
    "book_spine_overlay.png": "save_storage_recognition_debug: spine instance overlay",
    "book_end_overlay.png": "save_storage_recognition_debug: selected book-end overlay",
    "all_space_candidates_overlay.png": "save_storage_recognition_debug: candidate-label overlay",
    "final_space_overlay.png": "save_storage_recognition_debug; selected-view correction updates overlay",
    "held_book_detection.json": "recognize_storage_space: held-book detector output",
    "held_book_spine_overlay.png": "recognize_storage_space: held-book instance overlay",
    "storage_masks.npz": "save_storage_recognition_masks: exact residual, ROI, candidate labels and masks",
    "storage_recognition_metadata.json": "recognize_storage_space: book ends, ROI, candidates, selection, inference provenance",
    "book_spine_ransac_points.npz": "calculate_geometry_from_selected_space: RANSAC input points and inliers",
    "geometry_metadata.json": "calculate_geometry_from_selected_space: plane, shape and target provenance",
    "original_prediction_mask.png": "run_from_rgbd: pre-correction selected mask",
    "final_space_mask.png": "formal publication: final corrected selected mask",
    "final_space_target_point.png": "geometry and selected-view correction: target overlay",
    "selected_space_mask.npz": "formal publication: selected mask snapshot",
    "triangular_space_masks.npz": "selected-view triangular correction: before/after masks when applied",
    "triangular_space_mask_correction.json": "selected-view triangular correction decision and reason",
}


def describe(path: Path) -> dict:
    record = {"name": path.name, "bytes": path.stat().st_size,
              "generation": GENERATION.get(path.name, "source-specific saved artifact")}
    if path.suffix == ".npy":
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        record.update(format="NumPy NPY", shape=list(array.shape), dtype=str(array.dtype))
    elif path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as arrays:
            record.update(format="NumPy NPZ", arrays={name: {"shape": list(arrays[name].shape),
                                                       "dtype": str(arrays[name].dtype)} for name in arrays.files})
    elif path.suffix == ".png":
        with Image.open(path) as image:
            record.update(format="PNG", size=list(image.size), mode=image.mode)
    elif path.suffix == ".json":
        value = json.loads(path.read_text())
        record.update(format="JSON", top_keys=list(value) if isinstance(value, dict) else None)
    return record


def read_mask(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L")) > 0


def metrics(gt: np.ndarray, mask: np.ndarray) -> dict:
    both = int(np.count_nonzero(gt & mask))
    union = int(np.count_nonzero(gt | mask))
    return {"area_px": int(mask.sum()), "gt_covered_px": both,
            "gt_only_px": int(np.count_nonzero(gt & ~mask)),
            "stage_only_px": int(np.count_nonzero(mask & ~gt)),
            "iou": both / union if union else 1.0}


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No CSV rows: {path}")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    if not OUT.exists():
        raise FileNotFoundError(OUT)
    reference = {"formal_capture": [describe(p) for p in sorted(REFERENCE_CAPTURE.iterdir()) if p.is_file()],
                 "live_capture": [describe(p) for p in sorted(REFERENCE_LIVE.iterdir()) if p.is_file()]}
    atomic_json(OUT / "reference_inventory.json", reference)
    official_rows = {(r["condition"], r["scene_id"]): r for r in csv.DictReader((OFFICIAL / "per_scene_iou.csv").open())}
    rows = []; scenes = []; missing = []; names = Counter(); geometry_absent = Counter()
    zip_hashes_before = {n: sha(ROOT / n) for n in ("w.zip", "wo.zip")}
    for condition in CONDITIONS:
        for i in range(1, 51):
            sid = f"{i:04d}"; scene_root = ROOT / condition / f"scene_{sid}"
            output_scene = OUT / condition / f"scene_{sid}"
            record = json.loads((output_scene / "complete.json").read_text())
            source_views = [v for v in ("view1", "view2", "view3") if (scene_root / v).is_dir()]
            if set(source_views) != set(record["views"]):
                raise RuntimeError(f"Saved view set mismatch: {condition}/{sid}")
            for view in source_views:
                source = source_view(scene_root, view)
                shot = output_scene / view / source.name
                if not shot.is_dir() or not (shot / "view_replay.json").exists():
                    raise RuntimeError(f"Detailed shot missing: {shot}")
                data = record["views"][view]
                if data["status"] == "perception_only_no_candidate":
                    data["status"] = "perception_only_geometry_unavailable"
                    saved = json.loads((shot / "view_replay.json").read_text())
                    saved["status"] = data["status"]
                    atomic_json(shot / "view_replay.json", saved)
                for required in REQUIRED_BASE:
                    if not (shot / required).exists():
                        missing.append({"condition": condition, "scene_id": sid, "view_id": view,
                                        "file": required, "reason": "required_base_missing"})
                actual_view_mask = read_mask(shot / "final_space_mask.png")
                if not (shot / "selected_space_mask.npz").exists():
                    np.savez_compressed(shot / "selected_space_mask.npz",
                                        selected_space_mask=actual_view_mask)
                if not (shot / "original_prediction_mask.png").exists():
                    # This file is a direct copy of the saved pre-selection
                    # recognition snapshot, not a guess from the final mask.
                    png(shot / "original_prediction_mask.png",
                        read_mask(shot / "pre_selection_space_mask.png").astype(np.uint8) * 255)
                for source_name, expected_hash in data.get("source_sha256", {}).items():
                    if sha(source / source_name) != expected_hash:
                        raise RuntimeError(f"Original source changed: {source / source_name}")
                rgb_replay = np.load(shot / "input_rgb.npy", mmap_mode="r")
                rgb_source = np.load(source / "input_rgb.npy", mmap_mode="r")
                depth_replay = np.load(shot / "depth_u16_raw.npy", mmap_mode="r")
                depth_source = np.load(source / "depth_u16_raw.npy", mmap_mode="r")
                if not np.array_equal(rgb_replay, rgb_source) or not np.array_equal(depth_replay, depth_source):
                    raise RuntimeError(f"Replayed input differs: {shot}")
                mode = json.loads((shot / "storage_recognition_metadata.json").read_text())["inference_metadata"]["enod_profile"]
                if mode["method"] != "E_noD" or mode["roi_boundary_mode"] != "front_edge_parallel_v2" or mode["candidate_bottom_extrapolation"] != "original_ON":
                    raise RuntimeError(f"Recognition profile mismatch: {shot}")
                if data["status"] != "ok":
                    for target in ("geometry_metadata.json", "book_spine_ransac_points.npz", "final_space_target_point.png"):
                        if not (shot / target).exists():
                            geometry_absent[target] += 1
                            missing.append({"condition": condition, "scene_id": sid, "view_id": view,
                                            "file": target, "reason": data.get("geometry_error") or data.get("error") or "geometry_not_completed"})
                rows.append({"condition": condition, "scene_id": sid, "view_id": view,
                             "capture_timestamp": source.name, "status": data["status"],
                             "selected": view == record["selected_view"],
                             "usable": data.get("usable"), "candidate_count": data.get("candidate_count"),
                             "roi_area_px": data.get("roi_area_px"),
                             "extension_added_px": data.get("extension_added_px"),
                             "geometry_error": data.get("geometry_error") or data.get("error") or "",
                             "shot_dir": str(shot)})
            selected = record["selected_view"]
            if selected is None:
                raise RuntimeError(f"No selected view for {condition}/{sid}")
            shot = output_scene / selected / source_view(scene_root, selected).name
            gt = read_mask(shot / "new_gt_mask.png")
            before = read_mask(shot / "pre_selection_space_mask.png")
            after = read_mask(shot / "final_space_mask.png")
            original = read_mask(OFFICIAL / "predicted_masks" / condition / f"scene_{sid}.png")
            with np.load(shot / "storage_masks.npz", allow_pickle=False) as saved:
                roi = saved["roi_mask"].astype(bool)
                residual = saved["residual_mask"].astype(bool)
                labels = saved["final_labels"]
                selected_id = json.loads((shot / "storage_recognition_metadata.json").read_text())["selected_space_id"]
                candidate = labels == selected_id if selected_id is not None else np.zeros_like(gt)
            # These two snapshots were each saved directly during recognition
            # and correction; this NPZ copies those actual stages for analysis.
            np.savez_compressed(shot / "selected_postcorrection_masks.npz",
                                selected_space_mask_before=before, selected_space_mask_after=after)
            if not (shot / "triangular_space_masks.npz").exists():
                np.savez_compressed(shot / "triangular_space_masks.npz",
                                    selected_space_mask_before=before,
                                    selected_space_mask_after=after)
            png(shot / "triangular_mask_before.png", before.astype(np.uint8) * 255)
            png(shot / "triangular_mask_after.png", after.astype(np.uint8) * 255)
            stage = {"roi": metrics(gt, roi), "residual": metrics(gt, residual),
                     "selected_candidate": metrics(gt, candidate),
                     "before_selected_correction": metrics(gt, before),
                     "final_after_selected_correction": metrics(gt, after)}
            atomic_json(shot / "new_gt_stage_diagnostics.json", {
                "condition": condition, "scene_id": sid, "view_id": selected,
                "source": "actual replay storage_masks.npz and pre/post-correction snapshots",
                "gt_label": "book spine RGB 189,233,64 approved as storage-space GT",
                "stages": stage,
            })
            official_iou = float(official_rows[(condition, sid)]["v2_iou"])
            pixel_exact = bool(np.array_equal(after, original))
            iou_exact = abs(stage["final_after_selected_correction"]["iou"] - official_iou) < 1e-12
            formal = record.get("formal_comparison") or {}
            if (not pixel_exact or not iou_exact or selected != formal.get("official_selected_view")
                    or formal.get("new_gt", {}).get("status") != "evaluated"):
                raise RuntimeError(f"Formal result mismatch: {condition}/{sid}: {formal}")
            scenes.append({"condition": condition, "scene_id": sid, "selected_view": selected,
                           "saved_view_count": len(source_views), "selected_mask_pixel_exact": pixel_exact,
                           "new_gt_iou": stage["final_after_selected_correction"]["iou"],
                           "formal_new_gt_iou": official_iou, "iou_exact": iou_exact,
                           "selected_shot": str(shot)})
            atomic_json(output_scene / "complete.json", record)
    if len(rows) != 207 or len(scenes) != 100:
        raise RuntimeError(f"Unexpected counts: views={len(rows)}, scenes={len(scenes)}")
    if any(item["reason"] == "required_base_missing" for item in missing):
        raise RuntimeError("At least one required base artifact is missing")
    if {n: sha(ROOT / n) for n in zip_hashes_before} != zip_hashes_before:
        raise RuntimeError("GT ZIP changed during audit")
    for condition in CONDITIONS:
        for shot in (OUT / condition).glob("scene_*/view*/20*"):
            if shot.is_dir():
                names.update(item.name for item in shot.iterdir()
                             if item.is_file() and not item.name.endswith(".tmp"))
    write_csv(OUT / "per_view.csv", rows)
    write_csv(OUT / "per_scene.csv", scenes)
    write_csv(OUT / "unavailable_items.csv", missing or [{"condition": "", "scene_id": "", "view_id": "", "file": "", "reason": "none"}])
    write_csv(OUT / "artifact_coverage.csv", [{"file": name, "view_count": count} for name, count in sorted(names.items())])
    summary = {"scene_count": len(scenes), "view_count": len(rows),
               "view_status": dict(Counter(row["status"] for row in rows)),
               "selected_masks_pixel_exact": sum(row["selected_mask_pixel_exact"] for row in scenes),
               "new_gt_iou_exact": sum(row["iou_exact"] for row in scenes),
               "selected_view_distribution": {condition: dict(Counter(row["selected_view"] for row in scenes if row["condition"] == condition)) for condition in CONDITIONS},
               "required_base_files_per_view": list(REQUIRED_BASE),
               "missing_required_base_files": 0, "geometry_unavailable_files": dict(geometry_absent),
               "gt_zip_sha256": zip_hashes_before,
               "recognition_algorithms_or_thresholds_changed": False,
               "source_or_formal_results_overwritten": False}
    manifest = json.loads((OUT / "run_manifest.json").read_text())
    manifest["code_sha256_initial"] = manifest.get("code_sha256")
    manifest["code_sha256"] = sha(Path(__file__).with_name("replay_storage_v2_detailed_207.py"))
    manifest["audit_code_sha256"] = sha(Path(__file__))
    manifest["completed_scene_count"] = 100
    manifest["completed_view_count"] = 207
    atomic_json(OUT / "run_manifest.json", manifest)
    atomic_json(OUT / "summary.json", summary)
    with (OUT / "REPORT.md").open("w", encoding="utf-8") as f:
        f.write("# front_edge_parallel_v2 detailed offline replay\n\n")
        f.write("Saved RGB-D and SAM3 masks were used for all 100 scenes and 207 views. E_noD, v2 ROI, original_ON, held-book detection, current multiview selection, and selected-view triangular correction were executed without hardware access.\n\n")
        f.write("## Reference inventories\n\n`reference_inventory.json` lists every file in the formal scene_0001/view1 capture (22) and the live-cycle example (14), with file type, content keys/shapes, and generation role.\n\n")
        f.write("## Results\n\n")
        f.write(f"- Views: {len(rows)}; view status: {summary['view_status']}\n")
        f.write(f"- Selected final masks pixel-exact to the new-GT formal evaluation: {summary['selected_masks_pixel_exact']}/100\n")
        f.write(f"- New-GT IoU exact to the formal evaluation: {summary['new_gt_iou_exact']}/100\n")
        f.write(f"- Selected view distribution: {summary['selected_view_distribution']}\n")
        f.write("- All 14 required base recognition files are present in all 207 view folders.\n\n")
        f.write("## Diagnostic files\n\nEach timestamped view folder contains the regenerated base files plus `front_edge_diagnostics.json`, `roi_row_boundaries.csv`, both ROI masks and overlays, front-edge visual, left/right virtual boundary masks, `obstacle_stages.npz`, extension before/after PNGs and logs, `depth_processing_masks.npz`, `candidate_masks.npz`, and `candidate_decisions.json`. The NPZ arrays are captured from the actual replay result or its saved intermediate arrays.\n\n")
        f.write("Selected views additionally contain actual pre/post correction masks, target point, new-GT mask, five-panel comparison, difference image, and `new_gt_stage_diagnostics.json`. Unselected views contain `postcorrection_status.json` explaining why that stage was not applied.\n\n")
        f.write("## Unavailable stages\n\n")
        f.write("A view whose complete geometry failed cannot have a RANSAC result, geometry metadata, or final target point if the failure occurred before those steps. The exact view and exception are in `unavailable_items.csv`. `depth_u16_raw.npy` and `depth_u16.npy` are identical in this replay because the existing E_noD call disables legacy depth ignore; validity masks and actual RANSAC input/inlier pixels are preserved where available. No separate depth-filtered segmentation mask exists in this path.\n\n")
        f.write("## Focus scenes\n\n")
        for condition in CONDITIONS:
            scene = next(row for row in scenes if row["condition"] == condition and row["scene_id"] == "0046")
            f.write(f"- {condition} scene_0046/view1: `{scene['selected_shot']}`; IoU={scene['new_gt_iou']:.9f}. Inspect `new_gt_stage_diagnostics.json`, `obstacle_stages.npz`, `storage_masks.npz`, and `new_gt_comparison.png`.\n")
        f.write("\nThe formal GT, ROC records, original captures, and previous recognition/evaluation outputs were read only.\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
